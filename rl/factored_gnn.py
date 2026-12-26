"""Context-Factored GNN Policy (38 trainable parameters) with frozen Graph Attention backbone."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

from hierarchical_model import HierarchicalDivisionAgent

N_FACTORED_PARAMS = 38

# Parameter layout (38 float32 params total):
#   [ 0..10] Gate 1A: Double-Track Enter Loop (10 params: w0..w9)
#   [10..17] Gate 1B: Double-Track Hold in Loop (7 params: v0..v6)
#   [17..24] Gate 2 : Single-Line Token Priority (7 params: u0..u6)
#   [24..30] Gate 3 : Converging-Junction Merge Ordering (6 params: q0..q5)
#   [30..38] Gate 4 : Level-1 Macro Coordinator Residual (8 params: r0..r7)

PARAM_NAMES = [
    # Gate 1A (0..10)
    "w0_enter_bias", "w1_enter_prio_diff", "w2_enter_gap", "w3_enter_platoon",
    "w4_enter_catchup", "w5_enter_eff_spd", "w6_enter_restart_cost", "w7_enter_delay",
    "w8_enter_g0", "w9_enter_g1",
    # Gate 1B (10..17)
    "v0_hold_bias", "v1_hold_prio_diff", "v2_hold_gap", "v3_hold_dur",
    "v4_hold_platoon", "v5_hold_eff_spd", "v6_hold_g1",
    # Gate 2 (17..24)
    "u0_sl_bias", "u1_sl_opp_prio", "u2_sl_hold", "u3_sl_platoon",
    "u4_sl_eff_spd", "u5_sl_delay", "u6_sl_g0",
    # Gate 3 (24..30)
    "q0_mrg_bias", "q1_mrg_opp_prio", "q2_mrg_hold", "q3_mrg_platoon",
    "q4_mrg_eff_spd", "q5_mrg_g0",
    # Gate 4 (30..38)
    "r0_coord_bias", "r1_coord_outage", "r2_coord_hard", "r3_coord_rem",
    "r4_coord_min_mps", "r5_coord_merge_q", "r6_main_hard", "r7_main_min_mps",
]


def default_init_theta() -> np.ndarray:
    """Gen-0 initialization: exact Heuristic-Priority parity on double-track, priority-aware SL/Merge, zero coord residual."""
    theta = np.zeros(N_FACTORED_PARAMS, dtype=np.float32)
    # Gate 1A: w0=0.45, w2=-1.0 -> RouteLoop iff gap_norm < 0.45 (when faster_prio > prio + 0.01)
    theta[0] = 0.45
    theta[2] = -1.0
    # Gate 1B: v0=0.25, v2=-1.0, v3=-0.1
    theta[10] = 0.25
    theta[12] = -1.0
    theta[13] = -0.1
    # Gate 2 (SL Token): u0=-0.15, u1=+1.0, u2=-0.3 -> yield to strictly higher-priority opposing train
    theta[17] = -0.15
    theta[18] = 1.0
    theta[19] = -0.3
    # Gate 3 (Converging Merge): q0=-0.15, q1=+1.0, q2=-0.3
    theta[24] = -0.15
    theta[25] = 1.0
    theta[26] = -0.3
    # Gate 4 (Coordinator Residual): all 0.0 (preserves proven DKAE Outage 3h rerouter)
    return theta


class FactoredGnnPolicy(nn.Module):
    """Frozen HierarchicalDivisionAgent GNN backbone + 38 physics-structured context-factored gate parameters."""

    def __init__(
        self,
        backbone_ckpt_path: str | Path | None = None,
        coord_dim: int = 20,
        node_dim: int = 16,
        focal_dim: int = 18,
        theta: np.ndarray | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.device = device or torch.device("cpu")
        self.backbone = HierarchicalDivisionAgent(
            coord_dim=coord_dim, node_dim=node_dim, focal_dim=focal_dim
        ).to(self.device)
        if backbone_ckpt_path is not None:
            ckpt = torch.load(backbone_ckpt_path, map_location=self.device, weights_only=False)
            self.backbone.load_state_dict_compat(ckpt["agent_state_dict"])
        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad_(False)

        init_vec = default_init_theta() if theta is None else np.asarray(theta, dtype=np.float32)
        assert init_vec.shape == (N_FACTORED_PARAMS,)
        self.theta = nn.Parameter(torch.from_numpy(init_vec.copy()).to(self.device), requires_grad=False)

    def set_theta(self, theta: np.ndarray) -> None:
        arr = np.asarray(theta, dtype=np.float32)
        assert arr.shape == (N_FACTORED_PARAMS,)
        self.theta.data.copy_(torch.from_numpy(arr).to(self.device))

    def get_theta_np(self) -> np.ndarray:
        return self.theta.detach().cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def act_batch_population(
        self, obs: dict, thetas: np.ndarray, active_mask: np.ndarray | None = None
    ) -> np.ndarray:
        """
        Fast vectorized inference for a batch of P environments, where env `i` uses parameter vector `thetas[i]` `[P, 38]`.
        Skips frozen GNN forward passes whenever an env is finished (`active_mask[i] == False`), has a forced
        single-action mask, or hits a deterministic no-faster-follower branch (~3x speedup, bit-exact actions).
        """
        levels = obs["decision_level"]
        P = int(levels.shape[0])
        acts = np.zeros(P, dtype=np.int64)

        cm = obs["coord_mask"]      # [P, 2]
        cf = obs["coord_feats"]     # [P, 20]
        mk = obs["action_mask"]     # [P, 5]
        ff = obs["focal_feats"]     # [P, 18]

        # 1. Level-1 Coordinator decisions (Gate 4)
        coord_need_nn: list[int] = []
        for i in range(P):
            if active_mask is not None and not active_mask[i]:
                continue
            if levels[i] == 1:
                c0, c1 = bool(cm[i, 0]), bool(cm[i, 1])
                if c0 and c1:
                    coord_need_nn.append(i)
                elif c0:
                    acts[i] = 0
                else:
                    acts[i] = 1

        if coord_need_nn:
            idx = np.array(coord_need_nn, dtype=np.int64)
            cf_t = torch.as_tensor(cf[idx], dtype=torch.float32, device=self.device)
            cm_t = torch.as_tensor(cm[idx], dtype=torch.bool, device=self.device)
            base_logits, _ = self.backbone.coordinator(cf_t, cm_t)
            base_np = base_logits.cpu().numpy()  # [K, 2]
            r = thetas[idx, 30:38]               # [K, 8]
            cfi = cf[idx]
            delta = (
                r[:, 0]
                + r[:, 1] * cfi[:, 3]
                + r[:, 2] * cfi[:, 4]
                + r[:, 3] * cfi[:, 5]
                + r[:, 4] * cfi[:, 6]
                + r[:, 5] * cfi[:, 7]
                + r[:, 6] * cfi[:, 12]
                + r[:, 7] * cfi[:, 14]
            )
            base_np[:, 1] += delta
            acts[idx] = np.where(base_np[:, 1] > base_np[:, 0], 1, 0)

        # 2. Level-2 Local decisions (Gates 1A, 1B, 2, 3)
        # Collect ONLY indices that actually have a 2-way gated choice needing (g0, g1)
        gate_1a_idx: list[int] = []
        gate_1b_idx: list[int] = []
        gate_2_home_idx: list[int] = []
        gate_2_loop_idx: list[int] = []
        gate_3_idx: list[int] = []

        for i in range(P):
            if active_mask is not None and not active_mask[i]:
                continue
            if levels[i] != 2:
                continue
            m = mk[i]
            ctx = float(ff[i, 17])

            if ctx < 0.25:
                # Double-track overtake / loop
                if m[0] and m[1]:
                    if float(ff[i, 4]) > float(ff[i, 0]) + 0.01:
                        gate_1a_idx.append(i)
                    else:
                        acts[i] = 0
                elif m[3] and m[4]:
                    if float(ff[i, 4]) > float(ff[i, 0]) + 0.01 and float(ff[i, 6]) < 0.85:
                        gate_1b_idx.append(i)
                    else:
                        acts[i] = 3
                else:
                    # Strict EI mask fallback
                    if m[0]:
                        acts[i] = 0
                    elif m[3]:
                        acts[i] = 3
                    elif m[1]:
                        acts[i] = 1
                    elif m[4]:
                        acts[i] = 4
                    else:
                        acts[i] = 2
            elif ctx > 0.75:
                # Single-line token priority (Gate 2)
                if m[0] and m[2]:
                    gate_2_home_idx.append(i)
                elif m[3] and m[4]:
                    gate_2_loop_idx.append(i)
                elif m[0]:
                    acts[i] = 0
                elif m[3]:
                    acts[i] = 3
                elif m[1]:
                    acts[i] = 1
                elif m[4]:
                    acts[i] = 4
                else:
                    acts[i] = 2
            else:
                # Converging-junction merge ordering (Gate 3)
                if m[0] and m[2]:
                    gate_3_idx.append(i)
                elif m[0]:
                    acts[i] = 0
                elif m[3]:
                    acts[i] = 3
                elif m[1]:
                    acts[i] = 1
                elif m[4]:
                    acts[i] = 4
                else:
                    acts[i] = 2

        need_gnn = gate_1a_idx + gate_1b_idx + gate_2_home_idx + gate_2_loop_idx + gate_3_idx
        if not need_gnn:
            return acts

        # Run frozen local_gnn ONCE on ONLY the active gated subset
        gnn_idx = np.array(need_gnn, dtype=np.int64)
        nf_t = torch.as_tensor(obs["node_feats"][gnn_idx], dtype=torch.float32, device=self.device)
        am_t = torch.as_tensor(obs["adj_mask"][gnn_idx], dtype=torch.float32, device=self.device)
        ff_t = torch.as_tensor(ff[gnn_idx], dtype=torch.float32, device=self.device)
        # Use unmasked raw logits from local_gnn so g0, g1 are always well-defined finite numbers
        z = self.backbone.local_gnn.encode(nf_t, am_t, ff_t)
        raw_logits = self.backbone.local_gnn.actor_head(torch.cat([z, ff_t], dim=-1)).cpu().numpy()

        g0_all = np.tanh((raw_logits[:, 1] - raw_logits[:, 0]) * 0.5)
        g1_all = np.tanh((raw_logits[:, 4] - raw_logits[:, 3]) * 0.5)

        pos = 0
        if gate_1a_idx:
            k = len(gate_1a_idx)
            idx = gnn_idx[pos : pos + k]
            g0 = g0_all[pos : pos + k]
            g1 = g1_all[pos : pos + k]
            pos += k
            w = thetas[idx, 0:10]
            f = ff[idx]
            s = (
                w[:, 0]
                + w[:, 1] * (f[:, 4] - f[:, 0])
                + w[:, 2] * f[:, 3]
                + w[:, 3] * f[:, 12]
                + w[:, 4] * f[:, 13]
                + w[:, 5] * f[:, 14]
                + w[:, 6] * f[:, 15]
                + w[:, 7] * f[:, 2]
                + w[:, 8] * g0
                + w[:, 9] * g1
            )
            acts[idx] = np.where(s > 0.0, 1, 0)

        if gate_1b_idx:
            k = len(gate_1b_idx)
            idx = gnn_idx[pos : pos + k]
            g1 = g1_all[pos : pos + k]
            pos += k
            v = thetas[idx, 10:17]
            f = ff[idx]
            s = (
                v[:, 0]
                + v[:, 1] * (f[:, 4] - f[:, 0])
                + v[:, 2] * f[:, 3]
                + v[:, 3] * f[:, 6]
                + v[:, 4] * f[:, 12]
                + v[:, 5] * f[:, 14]
                + v[:, 6] * g1
            )
            acts[idx] = np.where(s > 0.0, 4, 3)

        if gate_2_home_idx:
            k = len(gate_2_home_idx)
            idx = gnn_idx[pos : pos + k]
            g0 = g0_all[pos : pos + k]
            pos += k
            u = thetas[idx, 17:24]
            f = ff[idx]
            s = (
                u[:, 0]
                + u[:, 1] * f[:, 16]
                + u[:, 2] * f[:, 6]
                + u[:, 3] * f[:, 12]
                + u[:, 4] * f[:, 14]
                + u[:, 5] * f[:, 2]
                + u[:, 6] * g0
            )
            acts[idx] = np.where(s > 0.0, 2, 0)

        if gate_2_loop_idx:
            k = len(gate_2_loop_idx)
            idx = gnn_idx[pos : pos + k]
            g0 = g0_all[pos : pos + k]
            pos += k
            u = thetas[idx, 17:24]
            f = ff[idx]
            s = (
                u[:, 0]
                + u[:, 1] * f[:, 16]
                + u[:, 2] * f[:, 6]
                + u[:, 3] * f[:, 12]
                + u[:, 4] * f[:, 14]
                + u[:, 5] * f[:, 2]
                + u[:, 6] * g0
            )
            acts[idx] = np.where(s > 0.0, 4, 3)

        if gate_3_idx:
            k = len(gate_3_idx)
            idx = gnn_idx[pos : pos + k]
            g0 = g0_all[pos : pos + k]
            pos += k
            q = thetas[idx, 24:30]
            f = ff[idx]
            s = (
                q[:, 0]
                + q[:, 1] * f[:, 16]
                + q[:, 2] * f[:, 6]
                + q[:, 3] * f[:, 12]
                + q[:, 4] * f[:, 14]
                + q[:, 5] * g0
            )
            acts[idx] = np.where(s > 0.0, 2, 0)

        return acts

    @torch.no_grad()
    def act_batch(
        self, obs: dict, deterministic: bool = True, active_mask: np.ndarray | None = None
    ) -> np.ndarray:
        """Evaluates the stored `self.theta` across all envs in `obs`."""
        P = int(obs["decision_level"].shape[0])
        thetas = np.broadcast_to(self.get_theta_np()[None, :], (P, N_FACTORED_PARAMS))
        return self.act_batch_population(obs, thetas, active_mask=active_mask)

    def save_checkpoint(self, out_path: str | Path, extra: dict | None = None) -> None:
        payload = {
            "policy_type": "factored_gnn",
            "theta": self.get_theta_np(),
            "param_names": PARAM_NAMES,
            "backbone_state_dict": self.backbone.state_dict(),
            "focal_dim": int(self.backbone.local_gnn.actor_head.in_features - 128),
        }
        if extra:
            payload.update(extra)
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, out_path)

    @classmethod
    def from_checkpoint(
        cls, ckpt_path: str | Path, device: torch.device | None = None
    ) -> "FactoredGnnPolicy":
        dev = device or torch.device("cpu")
        ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
        focal_dim = int(ckpt.get("focal_dim", 18))
        policy = cls(backbone_ckpt_path=None, focal_dim=focal_dim, theta=ckpt["theta"], device=dev)
        policy.backbone.load_state_dict_compat(ckpt["backbone_state_dict"])
        policy.backbone.eval()
        return policy
