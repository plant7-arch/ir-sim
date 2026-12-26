#!/usr/bin/env python3
"""
Full-Episode Antithetic Evolution Strategies (ES) Fine-Tuning (`best_multidiv_gnn.pt`).

Optimizes true 24-hour composite `-PWD` directly with zero horizon truncation using:
  - Direct warm-start from `rl/checkpoints/best_hierarchical_gnn.pt` (never overwritten)
  - Perturbation of compact decision heads (`coordinator.actor_head` + `local_gnn.actor_head`, 875 params)
  - Batched Rayon evaluation of all `2 * num_pairs` antithetic candidates simultaneously with Common Random Numbers
  - 4 balanced division buckets (Howrah Normal, Howrah Stress Outage/Fog, Sealdah Normal, Kharagpur Normal)
  - Centered rank-normalized fitness + Adam (`lr = 0.01`, `sigma = 0.02`)
  - Validation every 4 generations on seeds 3000..3003; strict holdout of `greater_kolkata_mega.bin`
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
import numpy as np
import torch

import ir_py
from eval_division import div_heuristic_priority_policy
from hierarchical_model import HierarchicalDivisionAgent

ROOT = Path(__file__).resolve().parent.parent
DELAY_PROFILE = str(ROOT / "data" / "corridors" / "hwh_bwn_delay_profile.json")
P5_CKPT = ROOT / "rl" / "checkpoints" / "best_hierarchical_gnn.pt"
OUT_CKPT = ROOT / "rl" / "checkpoints" / "best_multidiv_gnn.pt"
METRICS_OUT = ROOT / "rl" / "runs" / "multidiv_es_metrics.json"

VAL_BUCKETS = [
    ("howrah_normal", str(ROOT / "data" / "corridors" / "howrah_division_full.bin"), 80, "normal", "none", False),
    ("howrah_outage", str(ROOT / "data" / "corridors" / "howrah_division_full.bin"), 80, "normal", "chord_outage_3h", True),
    ("sealdah_normal", str(ROOT / "data" / "corridors" / "sealdah_division.bin"), 30, "normal", "none", False),
    ("kharagpur_normal", str(ROOT / "data" / "corridors" / "kharagpur_division.bin"), 90, "normal", "none", False),
]


def get_head_params(agent: HierarchicalDivisionAgent) -> list[torch.nn.Parameter]:
    return [
        agent.coordinator.actor_head.weight,
        agent.coordinator.actor_head.bias,
        agent.local_gnn.actor_head.weight,
        agent.local_gnn.actor_head.bias,
    ]


def flatten_params(params: list[torch.nn.Parameter]) -> np.ndarray:
    return np.concatenate([p.detach().cpu().numpy().ravel() for p in params]).astype(np.float32)


def load_flat_params(agent: HierarchicalDivisionAgent, theta: np.ndarray) -> None:
    offset = 0
    for p in get_head_params(agent):
        n = p.numel()
        arr = theta[offset : offset + n].reshape(p.shape)
        p.data.copy_(torch.from_numpy(arr))
        offset += n


def unpack_batched_heads(
    thetas: np.ndarray, agent: HierarchicalDivisionAgent, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpacks `[P, D]` flat head vectors into batched `(W_c, b_c, W_l, b_l)` tensors."""
    P = thetas.shape[0]
    cw_shape = agent.coordinator.actor_head.weight.shape
    cb_shape = agent.coordinator.actor_head.bias.shape
    lw_shape = agent.local_gnn.actor_head.weight.shape
    lb_shape = agent.local_gnn.actor_head.bias.shape

    n_cw = int(np.prod(cw_shape))
    n_cb = int(np.prod(cb_shape))
    n_lw = int(np.prod(lw_shape))
    n_lb = int(np.prod(lb_shape))

    i0 = 0
    i1 = i0 + n_cw
    i2 = i1 + n_cb
    i3 = i2 + n_lw
    i4 = i3 + n_lb

    W_c = torch.from_numpy(thetas[:, i0:i1].reshape(P, *cw_shape)).to(device)
    b_c = torch.from_numpy(thetas[:, i1:i2].reshape(P, *cb_shape)).to(device)
    W_l = torch.from_numpy(thetas[:, i2:i3].reshape(P, *lw_shape)).to(device)
    b_l = torch.from_numpy(thetas[:, i3:i4].reshape(P, *lb_shape)).to(device)
    return W_c, b_c, W_l, b_l


@torch.no_grad()
def act_batched_candidates(
    agent: HierarchicalDivisionAgent,
    W_c: torch.Tensor,
    b_c: torch.Tensor,
    W_l: torch.Tensor,
    b_l: torch.Tensor,
    obs: dict,
    device: torch.device,
) -> np.ndarray:
    """Runs all P candidate head perturbations in one vectorized forward pass."""
    levels = obs["decision_level"]
    P = levels.shape[0]
    acts = torch.zeros(P, dtype=torch.long, device=device)

    is_c = torch.as_tensor(levels == 1, dtype=torch.bool, device=device)
    if is_c.any():
        c_idx = torch.nonzero(is_c, as_tuple=False).squeeze(-1)
        cf = torch.as_tensor(obs["coord_feats"], dtype=torch.float32, device=device)[c_idx]
        cm = torch.as_tensor(obs["coord_mask"], dtype=torch.bool, device=device)[c_idx]
        h = agent.coordinator.encode(cf)
        hf = torch.cat([h, cf], dim=-1)
        logits = torch.einsum("bi,boi->bo", hf, W_c[c_idx]) + b_c[c_idx]
        masked = torch.where(cm, logits, torch.full_like(logits, -1e9))
        acts[c_idx] = masked.argmax(dim=-1)

    is_l = ~is_c
    if is_l.any():
        l_idx = torch.nonzero(is_l, as_tuple=False).squeeze(-1)
        nf = torch.as_tensor(obs["node_feats"], dtype=torch.float32, device=device)[l_idx]
        am = torch.as_tensor(obs["adj_mask"], dtype=torch.float32, device=device)[l_idx]
        ff = torch.as_tensor(obs["focal_feats"], dtype=torch.float32, device=device)[l_idx]
        mk = torch.as_tensor(obs["action_mask"], dtype=torch.bool, device=device)[l_idx]
        z = agent.local_gnn.encode(nf, am, ff)
        zf = torch.cat([z, ff], dim=-1)
        logits = torch.einsum("bi,boi->bo", zf, W_l[l_idx]) + b_l[l_idx]
        masked = torch.where(mk, logits, torch.full_like(logits, -1e9))
        acts[l_idx] = masked.argmax(dim=-1)

    return acts.cpu().numpy().astype(np.int64)


@torch.no_grad()
def eval_candidates_on_bucket(
    env: ir_py.IrDivisionVecEnv,
    agent: HierarchicalDivisionAgent,
    W_c: torch.Tensor,
    b_c: torch.Tensor,
    W_l: torch.Tensor,
    b_l: torch.Tensor,
    seed: int,
    device: torch.device,
) -> list[dict]:
    """Evaluates all P candidates on the EXACT same seed (Common Random Numbers) in parallel."""
    P = W_c.shape[0]
    obs = env.reset(seeds=[seed] * P)
    done = np.zeros(P, dtype=bool)
    summaries = [None] * P
    while not done.all():
        acts = act_batched_candidates(agent, W_c, b_c, W_l, b_l, obs, device)
        obs, _rew, term, _trunc, infos = env.step(acts)
        for i in range(P):
            if term[i] and not done[i] and infos[i] is not None:
                done[i] = True
                summaries[i] = infos[i]
    return summaries


@torch.no_grad()
def eval_single_policy_bucket(
    bin_path: str,
    freight_per_day: int,
    regime: str,
    stress_preset: str,
    enable_disruptions: bool,
    policy_fn,
    seeds: list[int],
) -> dict:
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
    return {
        "pwd": float(np.mean([s["priority_weighted_delay_s"] for s in summaries])),
        "comp": float(np.mean([s["completion_rate"] for s in summaries])),
        "spads": int(sum(s["spads"] for s in summaries)),
        "collisions": int(sum(s["collisions"] for s in summaries)),
        "handoff_viol": int(sum(s["handoff_violations"] for s in summaries)),
    }


@torch.no_grad()
def run_validation(
    agent: HierarchicalDivisionAgent,
    device: torch.device,
    heur_pwds: dict[str, float],
    val_seeds: list[int],
) -> tuple[float, dict, bool]:
    agent.eval()

    def policy_fn(obs: dict) -> np.ndarray:
        return agent.act_batch(obs, device, deterministic=True)

    res = {}
    rels = []
    safe = True
    for name, bpath, frt, reg, preset, disr in VAL_BUCKETS:
        r = eval_single_policy_bucket(bpath, frt, reg, preset, disr, policy_fn, val_seeds)
        rel = (r["pwd"] - heur_pwds[name]) / max(heur_pwds[name], 1e-6)
        r["vs_heur"] = rel
        res[name] = r
        rels.append(rel)
        if r["spads"] > 0 or r["collisions"] > 0 or r["handoff_viol"] > 0 or r["comp"] < 0.9999:
            safe = False
    return float(np.mean(rels)), res, safe


def centered_ranks(x: np.ndarray) -> np.ndarray:
    ranks = np.empty(len(x), dtype=np.float32)
    ranks[np.argsort(x)] = np.arange(len(x), dtype=np.float32)
    return ranks / (len(x) - 1.0) - 0.5


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generations", type=int, default=20)
    parser.add_argument("--num-pairs", type=int, default=6)
    parser.add_argument("--sigma", type=float, default=0.02)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--val-every", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    torch.set_num_threads(1)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cpu")

    agent = HierarchicalDivisionAgent(
        coord_dim=ir_py.F_COORD,
        node_dim=ir_py.F_NODE,
        focal_dim=ir_py.F_FOCAL,
    ).to(device)
    ckpt = torch.load(P5_CKPT, map_location=device, weights_only=False)
    agent.load_state_dict_compat(ckpt["agent_state_dict"])
    agent.eval()

    theta = flatten_params(get_head_params(agent))
    D = theta.size
    P = 2 * args.num_pairs
    print(f"[multidiv-es] Optimizing {D} decision-head parameters | gens={args.generations} | pairs={args.num_pairs} (P={P} envs) | sigma={args.sigma} | lr={args.lr}")

    # 1. Precompute Heuristic-Priority validation baselines (seeds 3000..3003)
    val_seeds = list(range(3000, 3004))
    heur_val_pwds: dict[str, float] = {}
    print("[multidiv-es] Computing Heuristic-Priority validation baselines (seeds 3000..3003) ...")
    for name, bpath, frt, reg, preset, disr in VAL_BUCKETS:
        r = eval_single_policy_bucket(bpath, frt, reg, preset, disr, div_heuristic_priority_policy, val_seeds)
        heur_val_pwds[name] = r["pwd"]
        print(f"  [val-heur] {name:<18s}: PWD={r['pwd']:9.0f}s | comp={r['comp']*100:.1f}% | S/C/H={r['spads']}/{r['collisions']}/{r['handoff_viol']}")

    base_score, base_buckets, base_safe = run_validation(agent, device, heur_val_pwds, val_seeds)
    print(
        f"[multidiv-es] Gen 00 (Core-Trained baseline): composite_vs_heur={base_score*100:+.3f}% | safe={base_safe} | "
        + " | ".join(f"{k}={v['vs_heur']*100:+.2f}%" for k, v in base_buckets.items())
    )
    best_score = base_score
    best_gen = 0
    promoted = False

    # 2. Create 4 persistent P-env training VecEnvs (one per bucket, seeds strictly in 0..1999)
    train_envs = {}
    for name, bpath, frt, reg, preset, disr in VAL_BUCKETS:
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

    # Also 1-env heuristic evaluators per bucket for exact CRN baseline on each training seed
    heur_envs = {}
    for name, bpath, frt, reg, preset, disr in VAL_BUCKETS:
        heur_envs[name] = ir_py.IrDivisionVecEnv(
            bpath,
            DELAY_PROFILE,
            num_envs=1,
            regime=reg,
            enable_freight=True,
            freight_per_day=frt,
            enable_tsrs=True,
            enable_disruptions=disr,
            stress_preset=preset,
            base_seed=0,
            auto_reset=True,
        )

    # Adam state for ES theta
    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    beta1, beta2, adam_eps = 0.9, 0.999, 1e-8

    t0 = time.perf_counter()
    history = {
        "dim": int(D),
        "base_composite_vs_heur": base_score,
        "heur_val_pwds": heur_val_pwds,
        "generations": [],
    }

    for gen in range(1, args.generations + 1):
        tg0 = time.perf_counter()
        # Pick training seed strictly inside 0..1999 (Common Random Numbers across all P candidates)
        train_seed = int((gen * 97 + 13) % 2000)

        # Sample antithetic perturbations eps ~ N(0, I)
        eps_half = rng.standard_normal((args.num_pairs, D)).astype(np.float32)
        eps = np.concatenate([eps_half, -eps_half], axis=0)  # [P, D]
        thetas = theta[None, :] + args.sigma * eps  # [P, D]
        W_c, b_c, W_l, b_l = unpack_batched_heads(thetas, agent, device)

        # Evaluate all P candidates across all 4 buckets on `train_seed`
        bucket_rel = np.zeros((len(VAL_BUCKETS), P), dtype=np.float32)
        penalties = np.zeros(P, dtype=np.float32)

        for b_idx, (bname, *_rest) in enumerate(VAL_BUCKETS):
            # Compute Heuristic-Priority PWD on this exact train_seed
            henv = heur_envs[bname]
            h_obs = henv.reset(seeds=[train_seed])
            while True:
                h_acts = div_heuristic_priority_policy(h_obs)
                h_obs, _, h_term, _, h_infos = henv.step(h_acts)
                if h_term[0] and h_infos[0] is not None:
                    h_pwd = float(h_infos[0]["priority_weighted_delay_s"])
                    break

            sums = eval_candidates_on_bucket(train_envs[bname], agent, W_c, b_c, W_l, b_l, train_seed, device)
            for i, s in enumerate(sums):
                rel = (float(s["priority_weighted_delay_s"]) - h_pwd) / max(h_pwd, 1e-6)
                bucket_rel[b_idx, i] = rel
                if s["spads"] > 0 or s["collisions"] > 0 or s["handoff_violations"] > 0:
                    penalties[i] += 10.0
                if s["completion_rate"] < 0.9999:
                    penalties[i] += 5.0 * (1.0 - float(s["completion_rate"]))

        # Higher fitness = better (more negative relative PWD vs Heuristic-Priority)
        mean_rel = bucket_rel.mean(axis=0)  # [P]
        fitness = -mean_rel - penalties
        shaped = centered_ranks(fitness)

        # Antithetic ES gradient estimate (for ascent on fitness)
        grad = (shaped[:, None] * eps).mean(axis=0) / args.sigma

        # Adam ascent step on theta
        m = beta1 * m + (1.0 - beta1) * grad
        v = beta2 * v + (1.0 - beta2) * (grad * grad)
        m_hat = m / (1.0 - beta1 ** gen)
        v_hat = v / (1.0 - beta2 ** gen)
        theta = theta + args.lr * m_hat / (np.sqrt(v_hat) + adam_eps)
        load_flat_params(agent, theta)

        gen_wall = time.perf_counter() - tg0
        rec = {
            "gen": gen,
            "train_seed": train_seed,
            "wall_s": round(gen_wall, 2),
            "train_best_rel_vs_heur": float(mean_rel.min()),
            "train_mean_rel_vs_heur": float(mean_rel.mean()),
            "grad_norm": float(np.linalg.norm(grad)),
        }

        if gen % args.val_every == 0 or gen == args.generations:
            val_score, val_buckets, val_safe = run_validation(agent, device, heur_val_pwds, val_seeds)
            rec["val_composite_vs_heur"] = val_score
            rec["val_safe"] = val_safe
            rec["val_buckets"] = val_buckets
            improved = val_safe and (val_score < best_score)
            if improved:
                best_score = val_score
                best_gen = gen
                promoted = True
                OUT_CKPT.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "agent_state_dict": copy.deepcopy(agent.state_dict()),
                        "generation": gen,
                        "composite_vs_heur": best_score,
                        "val_buckets": val_buckets,
                    },
                    OUT_CKPT,
                )
            tag = " *NEW BEST*" if improved else ""
            print(
                f"[multidiv-es] Gen {gen:02d}/{args.generations} (s={train_seed:4d}) | wall={gen_wall:5.1f}s | "
                f"tr_best={mean_rel.min()*100:+.3f}% tr_mean={mean_rel.mean()*100:+.3f}% | "
                f"VAL={val_score*100:+.3f}% (safe={val_safe}) | "
                + " | ".join(f"{k}={v['vs_heur']*100:+.2f}%" for k, v in val_buckets.items())
                + tag
            )
        else:
            print(
                f"[multidiv-es] Gen {gen:02d}/{args.generations} (s={train_seed:4d}) | wall={gen_wall:5.1f}s | "
                f"tr_best={mean_rel.min()*100:+.3f}% tr_mean={mean_rel.mean()*100:+.3f}% | gnorm={rec['grad_norm']:.2f}"
            )
        history["generations"].append(rec)

    total_wall = time.perf_counter() - t0
    history["total_wall_s"] = round(total_wall, 2)
    history["best_gen"] = best_gen
    history["promoted"] = promoted
    history["best_composite_vs_heur"] = best_score
    METRICS_OUT.parent.mkdir(parents=True, exist_ok=True)
    METRICS_OUT.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(
        f"\n[multidiv-es] ES complete in {total_wall/60.0:.2f} min | best_gen={best_gen} (promoted={promoted}) | "
        f"Composite val vs Heur: {base_score*100:+.3f}% -> {best_score*100:+.3f}% | metrics -> {METRICS_OUT}"
    )


if __name__ == "__main__":
    main()
