"""Delay-Aware Context-Factored GNN Policy (26 trainable parameters) with frozen Graph Attention backbone."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

from hierarchical_model import HierarchicalDivisionAgent

N_FACTORED_PARAMS = 26

# Parameter layout (26 float32 params total):
#   [ 0..11] Block 1: Delay-Aware Enter-Loop Gate (11 params: e0..e10)
#   [11..18] Block 2: Delay-Aware Hold-in-Loop Gate (7 params: h0..h6)
#   [18..26] Block 3: Level-1 Macro Coordinator Residual (8 params: r0..r7)

PARAM_NAMES = [
    # Block 1: Enter-Loop Gate (0..11)
    "e0_early_fast_thr",
    "e1_early_focal_thr",
    "e2_frt_gap_thr",
    "e3_emu_gap_thr",
    "e4_enter_fast_delay",
    "e5_enter_focal_delay",
    "e6_enter_platoon",
    "e7_enter_fog_slow",
    "e8_enter_g0",
    "e9_enter_g1",
    "e10_enter_prio_diff",
    # Block 2: Hold-in-Loop Gate (11..18)
    "h0_hold_gap_thr",
    "h1_hold_fast_delay",
    "h2_hold_focal_delay",
    "h3_hold_platoon",
    "h4_hold_fog_slow",
    "h5_hold_g1",
    "h6_hold_max_dur",
    # Block 3: Level-1 Coordinator Residual (18..26)
    "r0_coord_bias",
    "r1_coord_outage",
    "r2_coord_hard",
    "r3_coord_rem",
    "r4_coord_min_mps",
    "r5_coord_merge_q",
    "r6_main_hard",
    "r7_main_min_mps",
]


def default_init_theta() -> np.ndarray:
    """Gen-0 initialization: 100% bit-for-bit identical to H1_DelayAware."""
    theta = np.zeros(N_FACTORED_PARAMS, dtype=np.float32)
    # Block 1: early-Express suppression & class-specific enter-loop thresholds
    theta[0] = -0.05  # e0: faster_delay < -0.05 (>90s early)
    theta[1] = -0.10  # e1: focal_delay > -0.10 (on-time or late)
    theta[2] = 0.45   # e2: freight gap threshold
    theta[3] = 0.45   # e3: EMU/passenger gap threshold
    # Block 2: hold-in-loop gate
    theta[11] = 0.25  # h0: hold gap threshold
    theta[17] = 0.60  # h6: max hold duration norm
    # Block 3: Level-1 Coordinator residual (all 0.0 -> exact frozen Multi-Div ES Coordinator)
    return theta


class FactoredGnnPolicy(nn.Module):
    """Frozen HierarchicalDivisionAgent GNN backbone + 26 delay-aware context-factored gate parameters."""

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
        Fast vectorized inference for a batch of P environments, where env `i` uses parameter vector `thetas[i]` `[P, 26]`.
        Skips frozen GNN forward passes whenever an env is finished, forced, has no faster follower, is early-suppressed,
        or has zero GNN weights (e8=e9=h5=0), giving ~4x speedup with 100% bit-exact actions.
        """
        levels = obs["decision_level"]
        P = int(levels.shape[0])
        acts = np.zeros(P, dtype=np.int64)

        cm = obs["coord_mask"]   # [P, 2]
        cf = obs["coord_feats"]  # [P, 20]
        mk = obs["action_mask"]  # [P, 5]
        ff = obs["focal_feats"]  # [P, 18]

        # 1. Block 3 — Level-1 Macro Coordinator Residual (decision_level == 1)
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
            r = thetas[idx, 18:26]               # [K, 8]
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

        # 2. Blocks 1 & 2 — Level-2 Local Decisions (decision_level == 2)
        enter_idx: list[int] = []
        hold_idx: list[int] = []
        need_gnn_enter = False
        need_gnn_hold = False

        for i in range(P):
            if active_mask is not None and not active_mask[i]:
                continue
            if levels[i] != 2:
                continue
            m = mk[i]
            prio = float(ff[i, 0])
            focal_delay = float(ff[i, 2])
            faster_prio = float(ff[i, 4])
            faster_delay = float(ff[i, 11])
            has_faster = faster_prio > prio + 0.05

            if m[0] or m[1]:
                if m[0] and m[1] and has_faster:
                    e0 = float(thetas[i, 0])
                    e1 = float(thetas[i, 1])
                    early_suppress = (prio >= 0.25) and (faster_delay < e0) and (focal_delay > e1)
                    if early_suppress:
                        acts[i] = 0
                    else:
                        enter_idx.append(i)
                        if thetas[i, 8] != 0.0 or thetas[i, 9] != 0.0:
                            need_gnn_enter = True
                elif m[0]:
                    acts[i] = 0
                elif m[1]:
                    acts[i] = 1
                else:
                    acts[i] = 2
            else:
                if m[3] and m[4] and has_faster:
                    e0 = float(thetas[i, 0])
                    e1 = float(thetas[i, 1])
                    early_suppress = (prio >= 0.25) and (faster_delay < e0) and (focal_delay > e1)
                    if early_suppress:
                        acts[i] = 3
                    else:
                        hold_idx.append(i)
                        if thetas[i, 16] != 0.0:
                            need_gnn_hold = True
                elif m[3]:
                    acts[i] = 3
                else:
                    acts[i] = 4

        if not enter_idx and not hold_idx:
            return acts

        # Compute frozen GNN (g0, g1) ONLY for active gated indices when GNN weights are non-zero
        g0_enter = np.zeros(len(enter_idx), dtype=np.float32)
        g1_enter = np.zeros(len(enter_idx), dtype=np.float32)
        g1_hold = np.zeros(len(hold_idx), dtype=np.float32)

        gnn_list: list[int] = []
        if need_gnn_enter:
            gnn_list.extend(enter_idx)
        if need_gnn_hold:
            gnn_list.extend(hold_idx)

        if gnn_list:
            gnn_idx = np.array(gnn_list, dtype=np.int64)
            nf_t = torch.as_tensor(obs["node_feats"][gnn_idx], dtype=torch.float32, device=self.device)
            am_t = torch.as_tensor(obs["adj_mask"][gnn_idx], dtype=torch.float32, device=self.device)
            ff_t = torch.as_tensor(ff[gnn_idx], dtype=torch.float32, device=self.device)
            z = self.backbone.local_gnn.encode(nf_t, am_t, ff_t)
            raw_logits = self.backbone.local_gnn.actor_head(torch.cat([z, ff_t], dim=-1)).cpu().numpy()
            g0_all = np.tanh((raw_logits[:, 1] - raw_logits[:, 0]) * 0.5)
            g1_all = np.tanh((raw_logits[:, 4] - raw_logits[:, 3]) * 0.5)
            pos = 0
            if need_gnn_enter:
                k = len(enter_idx)
                g0_enter = g0_all[pos : pos + k]
                g1_enter = g1_all[pos : pos + k]
                pos += k
            if need_gnn_hold:
                k = len(hold_idx)
                g1_hold = g1_all[pos : pos + k]

        # Vectorized Block 1: Enter-Loop Gate
        if enter_idx:
            idx = np.array(enter_idx, dtype=np.int64)
            e = thetas[idx, 0:11]
            f = ff[idx]
            base_thr = np.where(f[:, 0] < 0.25, e[:, 2], e[:, 3])
            thresh = (
                base_thr
                + e[:, 4] * f[:, 11]
                + e[:, 5] * f[:, 2]
                + e[:, 6] * f[:, 12]
                + e[:, 7] * (1.0 - f[:, 14])
                + e[:, 8] * g0_enter
                + e[:, 9] * g1_enter
                + e[:, 10] * (f[:, 4] - f[:, 0])
            )
            acts[idx] = np.where(f[:, 3] < thresh, 1, 0)

        # Vectorized Block 2: Hold-in-Loop Gate
        if hold_idx:
            idx = np.array(hold_idx, dtype=np.int64)
            h = thetas[idx, 11:18]
            f = ff[idx]
            hold_gap_thr = (
                h[:, 0]
                + h[:, 1] * f[:, 11]
                + h[:, 2] * f[:, 2]
                + h[:, 3] * f[:, 12]
                + h[:, 4] * (1.0 - f[:, 14])
                + h[:, 5] * g1_hold
            )
            max_hold = h[:, 6]
            acts[idx] = np.where((f[:, 3] < hold_gap_thr) & (f[:, 6] < max_hold), 4, 3)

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
            "policy_type": "delay_aware_factored_gnn",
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
