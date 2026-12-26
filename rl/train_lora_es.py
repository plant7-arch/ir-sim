#!/usr/bin/env python3
"""
5-Bucket Minimax Hinge Rank-4 LoRA-ES Fine-Tuning (`rl/checkpoints/best_lora_gnn.pt`).

Evolves rank-4 LoRA adapters on `gnn1.{w_self, w_neigh}`, `gnn2.{w_self, w_neigh}`, `trunk[0]`,
and `trunk[3]` jointly with `coordinator.actor_head` and `local_gnn.actor_head` (~5,073 params)
using full-episode Antithetic ES with Common Random Numbers across 5 balanced division buckets:
  1. ER Howrah (Normal + TSRs, 80 freight)
  2. ER Howrah (chord_outage_3h, 80 freight)
  3. ER Sealdah (Normal + TSRs, 30 freight)
  4. SER Kharagpur (Normal + TSRs, 90 freight)
  5. ER Howrah + SER Kharagpur (Winter Fog)

Fast execution without quality compromise:
  - Pre-merges `W_eff = W_0 + B @ A` once per generation and uses BLAS `torch.bmm` (zero per-step einsum overhead).
  - Precomputes `min(FCFS, Heuristic-Priority)` baselines once in parallel across the training seed pool.
  - Uses separate step sizes for LoRA adapters (`lr_lora`) vs. actor heads (`lr_head`) with Adam warmup
    to prevent Gen-1 jump across 5,073 parameters.
  - Strictly holds out `greater_kolkata_mega.bin`, never overwrites `best_hierarchical_gnn.pt` or
    `best_multidiv_gnn.pt`, and merges LoRA weights directly into `nn.Linear` layers on save.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

import ir_py
from eval_division import div_fcfs_policy, div_heuristic_priority_policy
from hierarchical_model import HierarchicalDivisionAgent

ROOT = Path(__file__).resolve().parent.parent
DELAY_PROFILE = str(ROOT / "data" / "corridors" / "hwh_bwn_delay_profile.json")
INIT_CKPT = ROOT / "rl" / "checkpoints" / "best_multidiv_gnn.pt"
OUT_CKPT = ROOT / "rl" / "checkpoints" / "best_lora_gnn.pt"
METRICS_OUT = ROOT / "rl" / "runs" / "lora_es_metrics.json"

LORA_RANK = 4

CORE_BUCKETS = [
    ("howrah_normal", str(ROOT / "data" / "corridors" / "howrah_division_full.bin"), 80, "normal", "none", False),
    ("howrah_outage", str(ROOT / "data" / "corridors" / "howrah_division_full.bin"), 80, "normal", "chord_outage_3h", True),
    ("sealdah_normal", str(ROOT / "data" / "corridors" / "sealdah_division.bin"), 30, "normal", "none", False),
    ("kharagpur_normal", str(ROOT / "data" / "corridors" / "kharagpur_division.bin"), 90, "normal", "none", False),
]
FOG_BUCKETS = [
    ("howrah_fog", str(ROOT / "data" / "corridors" / "howrah_division_full.bin"), 80, "winter_fog", "none", False),
    ("kharagpur_fog", str(ROOT / "data" / "corridors" / "kharagpur_division.bin"), 90, "winter_fog", "none", False),
]

TRAIN_SEED_POOL = [118, 219, 320, 421, 522, 623]


def get_lora_target_layers(agent: HierarchicalDivisionAgent) -> list[tuple[str, torch.nn.Linear]]:
    return [
        ("gnn1_self", agent.local_gnn.gnn1.w_self),
        ("gnn1_neigh", agent.local_gnn.gnn1.w_neigh),
        ("gnn2_self", agent.local_gnn.gnn2.w_self),
        ("gnn2_neigh", agent.local_gnn.gnn2.w_neigh),
        ("trunk0", agent.local_gnn.trunk[0]),
        ("trunk3", agent.local_gnn.trunk[3]),
    ]


class LoraEsPacker:
    """Packs/unpacks rank-4 LoRA (A, B) factors + actor heads into a single flat vector."""

    def __init__(self, agent: HierarchicalDivisionAgent, rank: int = LORA_RANK) -> None:
        self.rank = rank
        self.specs: list[tuple[str, tuple[int, ...], bool]] = []  # (name, shape, is_lora)
        for name, lin in get_lora_target_layers(agent):
            out_f, in_f = lin.weight.shape
            self.specs.append((f"{name}_A", (rank, in_f), True))
            self.specs.append((f"{name}_B", (out_f, rank), True))
        self.specs.append(("coord_W", tuple(agent.coordinator.actor_head.weight.shape), False))
        self.specs.append(("coord_b", tuple(agent.coordinator.actor_head.bias.shape), False))
        self.specs.append(("local_W", tuple(agent.local_gnn.actor_head.weight.shape), False))
        self.specs.append(("local_b", tuple(agent.local_gnn.actor_head.bias.shape), False))

        self.slices: dict[str, tuple[int, int, tuple[int, ...]]] = {}
        offset = 0
        lora_mask = []
        for k, shape, is_lora in self.specs:
            n = int(np.prod(shape))
            self.slices[k] = (offset, offset + n, shape)
            lora_mask.append(np.full(n, is_lora, dtype=bool))
            offset += n
        self.dim = offset
        self.is_lora_mask = np.concatenate(lora_mask)

    def init_theta(self, agent: HierarchicalDivisionAgent, rng: np.random.Generator) -> np.ndarray:
        """Initializes A ~ N(0, 0.12/sqrt(in_f)), B = 0 (exact Gen-0 zero-regression, O(sigma) Gen-1 signal)."""
        theta = np.zeros(self.dim, dtype=np.float32)
        for name, lin in get_lora_target_layers(agent):
            _out_f, in_f = lin.weight.shape
            s0, s1, shape = self.slices[f"{name}_A"]
            theta[s0:s1] = rng.normal(0.0, 0.12 / np.sqrt(in_f), size=shape).astype(np.float32).ravel()
        for k, tensor in [
            ("coord_W", agent.coordinator.actor_head.weight),
            ("coord_b", agent.coordinator.actor_head.bias),
            ("local_W", agent.local_gnn.actor_head.weight),
            ("local_b", agent.local_gnn.actor_head.bias),
        ]:
            s0, s1, _ = self.slices[k]
            theta[s0:s1] = tensor.detach().cpu().numpy().astype(np.float32).ravel()
        return theta

    def premerge_batched(
        self, base_agent: HierarchicalDivisionAgent, thetas: np.ndarray, device: torch.device
    ) -> dict[str, torch.Tensor]:
        """Pre-merges W_eff = (W_0 + B @ A)^T [P, in, out] ONCE per generation for fast BLAS bmm."""
        P = thetas.shape[0]
        out: dict[str, torch.Tensor] = {}
        for name, lin in get_lora_target_layers(base_agent):
            a0, a1, a_shape = self.slices[f"{name}_A"]
            b0, b1, b_shape = self.slices[f"{name}_B"]
            A = torch.from_numpy(thetas[:, a0:a1].reshape(P, *a_shape)).to(device)  # [P, R, I]
            B = torch.from_numpy(thetas[:, b0:b1].reshape(P, *b_shape)).to(device)  # [P, O, R]
            W_eff = lin.weight.unsqueeze(0) + torch.bmm(B, A)  # [P, O, I]
            out[f"{name}_WT"] = W_eff.transpose(1, 2).contiguous()  # [P, I, O]
            out[f"{name}_b"] = lin.bias.unsqueeze(0).expand(P, -1).contiguous()
        for k in ("coord_W", "local_W"):
            s0, s1, shape = self.slices[k]
            W = torch.from_numpy(thetas[:, s0:s1].reshape(P, *shape)).to(device)  # [P, O, I]
            out[f"{k}T"] = W.transpose(1, 2).contiguous()  # [P, I, O]
        for k in ("coord_b", "local_b"):
            s0, s1, shape = self.slices[k]
            out[k] = torch.from_numpy(thetas[:, s0:s1].reshape(P, *shape)).to(device)
        return out

    def build_merged_agent(
        self, base_agent: HierarchicalDivisionAgent, theta: np.ndarray
    ) -> HierarchicalDivisionAgent:
        """Merges W_eff = W_0 + B @ A directly into base nn.Linear layers (zero inference overhead)."""
        merged = copy.deepcopy(base_agent)
        for name, lin in get_lora_target_layers(merged):
            a0, a1, a_shape = self.slices[f"{name}_A"]
            b0, b1, b_shape = self.slices[f"{name}_B"]
            A = torch.from_numpy(theta[a0:a1].reshape(a_shape))
            B = torch.from_numpy(theta[b0:b1].reshape(b_shape))
            lin.weight.data.add_(B @ A)
        for k, param in [
            ("coord_W", merged.coordinator.actor_head.weight),
            ("coord_b", merged.coordinator.actor_head.bias),
            ("local_W", merged.local_gnn.actor_head.weight),
            ("local_b", merged.local_gnn.actor_head.bias),
        ]:
            s0, s1, shape = self.slices[k]
            param.data.copy_(torch.from_numpy(theta[s0:s1].reshape(shape)))
        merged.eval()
        return merged


@torch.no_grad()
def _bmm_gat_layer(
    x: torch.Tensor,
    adj_mask: torch.Tensor,
    layer,
    WT_self: torch.Tensor,
    b_self: torch.Tensor,
    WT_neigh: torch.Tensor,
    b_neigh: torch.Tensor,
) -> torch.Tensor:
    # x: [B, N, I], WT: [B, I, O]
    h_self = torch.bmm(x, WT_self) + b_self.unsqueeze(1)
    h_neigh = torch.bmm(x, WT_neigh) + b_neigh.unsqueeze(1)

    e_src = layer.attn_src(h_neigh)
    e_dst = layer.attn_dst(h_neigh).transpose(1, 2)
    e = F.leaky_relu(e_src + e_dst, negative_slope=0.2)

    has_edge = adj_mask > 0.5
    eye = torch.eye(x.size(1), device=x.device, dtype=torch.bool).unsqueeze(0)
    safe_mask = has_edge | eye
    e_masked = torch.where(safe_mask, e, torch.full_like(e, -1e9))
    alpha = torch.softmax(e_masked, dim=-1) * has_edge.to(x.dtype)

    agg = torch.bmm(alpha, h_neigh)
    return layer.norm(x + F.silu(h_self + agg))


@torch.no_grad()
def act_batched_bmm_candidates(
    base_agent: HierarchicalDivisionAgent,
    merged_w: dict[str, torch.Tensor],
    obs: dict,
    device: torch.device,
) -> np.ndarray:
    """Runs all P pre-merged candidates in one fast BLAS-backed bmm forward pass."""
    levels = obs["decision_level"]
    P = levels.shape[0]
    acts = torch.zeros(P, dtype=torch.long, device=device)

    is_c = torch.as_tensor(levels == 1, dtype=torch.bool, device=device)
    if is_c.any():
        c_idx = torch.nonzero(is_c, as_tuple=False).squeeze(-1)
        cf = torch.as_tensor(obs["coord_feats"], dtype=torch.float32, device=device)[c_idx]
        cm = torch.as_tensor(obs["coord_mask"], dtype=torch.bool, device=device)[c_idx]
        h = base_agent.coordinator.encode(cf)
        hf = torch.cat([h, cf], dim=-1)
        logits = torch.bmm(hf.unsqueeze(1), merged_w["coord_WT"][c_idx]).squeeze(1) + merged_w["coord_b"][c_idx]
        masked = torch.where(cm, logits, torch.full_like(logits, -1e9))
        acts[c_idx] = masked.argmax(dim=-1)

    is_l = ~is_c
    if is_l.any():
        l_idx = torch.nonzero(is_l, as_tuple=False).squeeze(-1)
        nf = torch.as_tensor(obs["node_feats"], dtype=torch.float32, device=device)[l_idx]
        am = torch.as_tensor(obs["adj_mask"], dtype=torch.float32, device=device)[l_idx]
        ff = torch.as_tensor(obs["focal_feats"], dtype=torch.float32, device=device)[l_idx]
        mk = torch.as_tensor(obs["action_mask"], dtype=torch.bool, device=device)[l_idx]

        gnn = base_agent.local_gnn
        h = gnn.node_in(nf)
        h = _bmm_gat_layer(
            h, am, gnn.gnn1,
            merged_w["gnn1_self_WT"][l_idx], merged_w["gnn1_self_b"][l_idx],
            merged_w["gnn1_neigh_WT"][l_idx], merged_w["gnn1_neigh_b"][l_idx],
        )
        h = _bmm_gat_layer(
            h, am, gnn.gnn2,
            merged_w["gnn2_self_WT"][l_idx], merged_w["gnn2_self_b"][l_idx],
            merged_w["gnn2_neigh_WT"][l_idx], merged_w["gnn2_neigh_b"][l_idx],
        )
        focal_node = h[:, 0, :]
        valid_nodes = (am.diagonal(dim1=1, dim2=2) > 0.5).to(h.dtype).unsqueeze(-1)
        pool = (h * valid_nodes).sum(dim=1) / valid_nodes.sum(dim=1).clamp(min=1.0)
        z = torch.cat([focal_node, pool, ff], dim=-1)

        z = torch.bmm(z.unsqueeze(1), merged_w["trunk0_WT"][l_idx]).squeeze(1) + merged_w["trunk0_b"][l_idx]
        z = F.silu(gnn.trunk[1](z))
        z = torch.bmm(z.unsqueeze(1), merged_w["trunk3_WT"][l_idx]).squeeze(1) + merged_w["trunk3_b"][l_idx]
        z = F.silu(gnn.trunk[4](z))

        zf = torch.cat([z, ff], dim=-1)
        logits = torch.bmm(zf.unsqueeze(1), merged_w["local_WT"][l_idx]).squeeze(1) + merged_w["local_b"][l_idx]
        masked = torch.where(mk, logits, torch.full_like(logits, -1e9))
        acts[l_idx] = masked.argmax(dim=-1)

    return acts.cpu().numpy().astype(np.int64)


@torch.no_grad()
def eval_candidates_on_bucket(
    env: ir_py.IrDivisionVecEnv,
    base_agent: HierarchicalDivisionAgent,
    merged_w: dict[str, torch.Tensor],
    seed: int,
    device: torch.device,
) -> list[dict]:
    P = merged_w["coord_WT"].shape[0]
    obs = env.reset(seeds=[seed] * P)
    done = np.zeros(P, dtype=bool)
    summaries = [None] * P
    while not done.all():
        acts = act_batched_bmm_candidates(base_agent, merged_w, obs, device)
        obs, _rew, term, _trunc, infos = env.step(acts)
        for i in range(P):
            if term[i] and not done[i] and infos[i] is not None:
                done[i] = True
                summaries[i] = infos[i]
    return summaries


@torch.no_grad()
def eval_single_policy_seeds(
    bin_path: str,
    freight_per_day: int,
    regime: str,
    stress_preset: str,
    enable_disruptions: bool,
    policy_fn,
    seeds: list[int],
) -> list[dict]:
    env = ir_py.IrDivisionVecEnv(
        bin_path,
        DELAY_PROFILE,
        num_envs=len(seeds),
        regime=regime,
        enable_freight=True,
        freight_per_day=freight_per_day,
        enable_tsrs=True,
        enable_disruptions=enable_disruptions,
        stress_preset=stress_preset,
        base_seed=seeds[0],
        auto_reset=True,
    )
    obs = env.reset(seeds=seeds)
    done = np.zeros(len(seeds), dtype=bool)
    summaries = [None] * len(seeds)
    while not done.all():
        acts = policy_fn(obs)
        obs, _rew, term, _trunc, infos = env.step(acts)
        for i in range(len(seeds)):
            if term[i] and not done[i] and infos[i] is not None:
                done[i] = True
                summaries[i] = infos[i]
    return summaries


def summarize_episodes(summaries: list[dict]) -> dict:
    return {
        "pwd": float(np.mean([s["priority_weighted_delay_s"] for s in summaries])),
        "comp": float(np.mean([s["completion_rate"] for s in summaries])),
        "spads": int(sum(s["spads"] for s in summaries)),
        "collisions": int(sum(s["collisions"] for s in summaries)),
        "handoff_viol": int(sum(s["handoff_violations"] for s in summaries)),
        "sl_token": float(np.mean([s["sl_token_decisions"] for s in summaries])),
        "merge": float(np.mean([s["merge_decisions"] for s in summaries])),
    }


def minimax_hinge(delta: float) -> float:
    return float(delta + 3.0 * max(0.0, delta))


@torch.no_grad()
def run_validation(
    agent: HierarchicalDivisionAgent,
    device: torch.device,
    best_base_pwds: dict[str, float],
    val_seeds: list[int],
) -> tuple[float, float, dict, bool]:
    agent.eval()

    def policy_fn(obs: dict) -> np.ndarray:
        return agent.act_batch(obs, device, deterministic=True)

    res: dict[str, dict] = {}
    safe = True
    bucket_deltas: list[float] = []

    for name, bpath, frt, reg, preset, disr in CORE_BUCKETS:
        r = summarize_episodes(eval_single_policy_seeds(bpath, frt, reg, preset, disr, policy_fn, val_seeds))
        delta = (r["pwd"] - best_base_pwds[name]) / max(best_base_pwds[name], 1e-6)
        r["vs_best_base"] = delta
        res[name] = r
        bucket_deltas.append(delta)
        if r["spads"] > 0 or r["collisions"] > 0 or r["handoff_viol"] > 0 or r["comp"] < 0.9999:
            safe = False

    fog_deltas = []
    for name, bpath, frt, reg, preset, disr in FOG_BUCKETS:
        r = summarize_episodes(eval_single_policy_seeds(bpath, frt, reg, preset, disr, policy_fn, val_seeds))
        delta = (r["pwd"] - best_base_pwds[name]) / max(best_base_pwds[name], 1e-6)
        r["vs_best_base"] = delta
        res[name] = r
        fog_deltas.append(delta)
        if r["spads"] > 0 or r["collisions"] > 0 or r["handoff_viol"] > 0 or r["comp"] < 0.9999:
            safe = False
    bucket_deltas.append(float(np.mean(fog_deltas)))

    mean_delta = float(np.mean(bucket_deltas))
    hinge_loss = float(np.mean([minimax_hinge(d) for d in bucket_deltas]))
    return hinge_loss, mean_delta, res, safe


def centered_ranks(x: np.ndarray) -> np.ndarray:
    ranks = np.empty(len(x), dtype=np.float32)
    ranks[np.argsort(x)] = np.arange(len(x), dtype=np.float32)
    return ranks / (len(x) - 1.0) - 0.5


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generations", type=int, default=18)
    parser.add_argument("--num-pairs", type=int, default=3)
    parser.add_argument("--sigma", type=float, default=0.015)
    parser.add_argument("--lr-head", type=float, default=0.003)
    parser.add_argument("--lr-lora", type=float, default=0.0008)
    parser.add_argument("--val-every", type=int, default=3)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()

    torch.set_num_threads(1)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cpu")

    # 1. Warm-start from best_multidiv_gnn.pt with 12 -> 18 zero-padded compat
    base_agent = HierarchicalDivisionAgent(
        coord_dim=ir_py.F_COORD,
        node_dim=ir_py.F_NODE,
        focal_dim=ir_py.F_FOCAL,
    ).to(device)
    ckpt = torch.load(INIT_CKPT, map_location=device, weights_only=False)
    base_agent.load_state_dict_compat(ckpt["agent_state_dict"])
    base_agent.eval()

    packer = LoraEsPacker(base_agent, rank=LORA_RANK)
    theta = packer.init_theta(base_agent, rng)
    D = packer.dim
    P = 2 * args.num_pairs
    lr_vec = np.where(packer.is_lora_mask, args.lr_lora, args.lr_head).astype(np.float32)
    print(
        f"[lora-es] Optimizing {D} LoRA-r{LORA_RANK}+head params | gens={args.generations} | "
        f"pairs={args.num_pairs} (P={P} envs) | sigma={args.sigma} | lr_head={args.lr_head} lr_lora={args.lr_lora}",
        flush=True,
    )

    # 2. Precompute min(FCFS, Heuristic-Priority) baselines in parallel for validation (3000..3003) & train pool
    val_seeds = list(range(3000, 3004))
    best_base_val_pwds: dict[str, float] = {}
    best_base_train_pwds: dict[str, dict[int, float]] = {}

    t_pre = time.perf_counter()
    print("[lora-es] Precomputing parallel FCFS/Heuristic baselines (val 3000..3003 + 6-seed train pool) ...", flush=True)
    for name, bpath, frt, reg, preset, disr in CORE_BUCKETS + FOG_BUCKETS:
        all_seeds = val_seeds + TRAIN_SEED_POOL
        sf = eval_single_policy_seeds(bpath, frt, reg, preset, disr, div_fcfs_policy, all_seeds)
        sh = eval_single_policy_seeds(bpath, frt, reg, preset, disr, div_heuristic_priority_policy, all_seeds)
        rf = summarize_episodes(sf[: len(val_seeds)])
        rh = summarize_episodes(sh[: len(val_seeds)])
        best_val = min(rf["pwd"], rh["pwd"])
        best_base_val_pwds[name] = best_val
        best_base_train_pwds[name] = {}
        for idx, s in enumerate(TRAIN_SEED_POOL):
            j = len(val_seeds) + idx
            best_base_train_pwds[name][s] = min(
                float(sf[j]["priority_weighted_delay_s"]),
                float(sh[j]["priority_weighted_delay_s"]),
            )
        winner = "FCFS" if rf["pwd"] <= rh["pwd"] else "Heur"
        print(
            f"  [base] {name:<17s}: val_FCFS={rf['pwd']:9.0f}s | val_Heur={rh['pwd']:9.0f}s | "
            f"best={best_val:9.0f}s ({winner}) | sl_tok={rh['sl_token']:.0f}",
            flush=True,
        )
    print(f"[lora-es] Baseline precomputation finished in {time.perf_counter() - t_pre:.1f}s", flush=True)

    init_merged = packer.build_merged_agent(base_agent, theta)
    base_hinge, base_mean, base_buckets, base_safe = run_validation(
        init_merged, device, best_base_val_pwds, val_seeds
    )
    print(
        f"[lora-es] Gen 00 (Multi-Div ES warm-start): hinge={base_hinge*100:+.3f}% mean={base_mean*100:+.3f}% "
        f"(safe={base_safe}) | "
        + " | ".join(f"{k}={v['vs_best_base']*100:+.2f}%" for k, v in base_buckets.items()),
        flush=True,
    )
    best_hinge = base_hinge
    best_gen = 0
    promoted = False

    # 3. Persistent P-env training VecEnvs (zero baseline recomputation inside the loop!)
    train_envs = {}
    for name, bpath, frt, reg, preset, disr in CORE_BUCKETS + FOG_BUCKETS:
        train_envs[name] = ir_py.IrDivisionVecEnv(
            bpath,
            DELAY_PROFILE,
            num_envs=P,
            regime=reg,
            enable_freight=True,
            freight_per_day=frt,
            enable_tsrs=True,
            enable_disruptions=disr,
            stress_preset=preset,
            base_seed=0,
            auto_reset=True,
        )

    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    beta1, beta2, adam_eps = 0.9, 0.999, 1e-8

    t0 = time.perf_counter()
    history = {
        "dim": int(D),
        "lora_rank": LORA_RANK,
        "base_val_hinge": base_hinge,
        "base_val_mean": base_mean,
        "best_base_val_pwds": best_base_val_pwds,
        "generations": [],
    }

    for gen in range(1, args.generations + 1):
        tg0 = time.perf_counter()
        train_seed = TRAIN_SEED_POOL[(gen - 1) % len(TRAIN_SEED_POOL)]
        fog_spec = FOG_BUCKETS[0] if (gen % 2 == 1) else FOG_BUCKETS[1]
        active_buckets = CORE_BUCKETS + [fog_spec]

        eps_half = rng.standard_normal((args.num_pairs, D)).astype(np.float32)
        eps = np.concatenate([eps_half, -eps_half], axis=0)
        thetas = theta[None, :] + args.sigma * eps
        merged_w = packer.premerge_batched(base_agent, thetas, device)

        bucket_hinges = np.zeros((len(active_buckets), P), dtype=np.float32)
        bucket_deltas = np.zeros((len(active_buckets), P), dtype=np.float32)
        penalties = np.zeros(P, dtype=np.float32)

        for b_idx, (bname, *_rest) in enumerate(active_buckets):
            best_b = best_base_train_pwds[bname][train_seed]
            sums = eval_candidates_on_bucket(train_envs[bname], base_agent, merged_w, train_seed, device)
            for i, s in enumerate(sums):
                delta = (float(s["priority_weighted_delay_s"]) - best_b) / max(best_b, 1e-6)
                bucket_deltas[b_idx, i] = delta
                bucket_hinges[b_idx, i] = delta + 3.0 * max(0.0, delta)
                if s["spads"] > 0 or s["collisions"] > 0 or s["handoff_violations"] > 0:
                    penalties[i] += 10.0
                if s["completion_rate"] < 0.9999:
                    penalties[i] += 5.0 * (1.0 - float(s["completion_rate"]))

        mean_hinge = bucket_hinges.mean(axis=0)
        mean_delta = bucket_deltas.mean(axis=0)
        fitness = -mean_hinge - penalties
        shaped = centered_ranks(fitness)

        grad = (shaped[:, None] * eps).mean(axis=0) / args.sigma
        m = beta1 * m + (1.0 - beta1) * grad
        v = beta2 * v + (1.0 - beta2) * (grad * grad)
        m_hat = m / (1.0 - beta1 ** gen)
        v_hat = v / (1.0 - beta2 ** gen)
        # Linear warmup over first 3 gens prevents Gen-1 overshoot across 5,073 params
        warmup = min(1.0, gen / 3.0)
        theta = theta + (warmup * lr_vec) * m_hat / (np.sqrt(v_hat) + adam_eps)

        gen_wall = time.perf_counter() - tg0
        rec = {
            "gen": gen,
            "train_seed": train_seed,
            "fog_bucket": fog_spec[0],
            "wall_s": round(gen_wall, 2),
            "train_best_hinge": float(mean_hinge.min()),
            "train_mean_delta": float(mean_delta.mean()),
            "grad_norm": float(np.linalg.norm(grad)),
        }

        if gen % args.val_every == 0 or gen == args.generations:
            merged_agent = packer.build_merged_agent(base_agent, theta)
            val_hinge, val_mean, val_buckets, val_safe = run_validation(
                merged_agent, device, best_base_val_pwds, val_seeds
            )
            rec["val_hinge"] = val_hinge
            rec["val_mean"] = val_mean
            rec["val_safe"] = val_safe
            rec["val_buckets"] = val_buckets
            improved = val_safe and (val_hinge < best_hinge)
            if improved:
                best_hinge = val_hinge
                best_gen = gen
                promoted = True
                OUT_CKPT.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "agent_state_dict": copy.deepcopy(merged_agent.state_dict()),
                        "generation": gen,
                        "val_hinge": best_hinge,
                        "val_mean": val_mean,
                        "val_buckets": val_buckets,
                        "focal_dim": ir_py.F_FOCAL,
                    },
                    OUT_CKPT,
                )
            tag = " *NEW BEST*" if improved else ""
            print(
                f"[lora-es] Gen {gen:02d}/{args.generations} (s={train_seed:4d}, {fog_spec[0]}) | wall={gen_wall:5.1f}s | "
                f"tr_hinge={mean_hinge.min()*100:+.3f}% | VAL_hinge={val_hinge*100:+.3f}% mean={val_mean*100:+.3f}% (safe={val_safe}) | "
                + " | ".join(f"{k}={v['vs_best_base']*100:+.2f}%" for k, v in val_buckets.items())
                + tag,
                flush=True,
            )
        else:
            print(
                f"[lora-es] Gen {gen:02d}/{args.generations} (s={train_seed:4d}, {fog_spec[0]}) | wall={gen_wall:5.1f}s | "
                f"tr_hinge={mean_hinge.min()*100:+.3f}% tr_delta={mean_delta.mean()*100:+.3f}% | gnorm={rec['grad_norm']:.2f}",
                flush=True,
            )
        history["generations"].append(rec)

    total_wall = time.perf_counter() - t0
    history["total_wall_s"] = round(total_wall, 2)
    history["best_gen"] = best_gen
    history["promoted"] = promoted
    history["best_val_hinge"] = best_hinge
    METRICS_OUT.parent.mkdir(parents=True, exist_ok=True)
    METRICS_OUT.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(
        f"\n[lora-es] Training complete in {total_wall/60.0:.2f} min | best_gen={best_gen} (promoted={promoted}) | "
        f"Val hinge: {base_hinge*100:+.3f}% -> {best_hinge*100:+.3f}% | metrics -> {METRICS_OUT}",
        flush=True,
    )


if __name__ == "__main__":
    main()
