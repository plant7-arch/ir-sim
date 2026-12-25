#!/usr/bin/env python3
"""Phase 6A Zero-Shot Cross-Scale GNN Benchmark on the Complete ~1,000 km Howrah Division (Seeds 5000..5009)."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

import ir_py
from eval_division import (
    div_fcfs_policy,
    div_heuristic_priority_policy,
)
from hierarchical_model import HierarchicalDivisionAgent

ROOT = Path(__file__).resolve().parent.parent
FULL_DIV_BIN = str(ROOT / "data" / "corridors" / "howrah_division_full.bin")
DELAY_PROFILE = str(ROOT / "data" / "corridors" / "hwh_bwn_delay_profile.json")
P5_CKPT = ROOT / "rl" / "checkpoints" / "best_hierarchical_gnn.pt"
FULL_TRACE_OUT = str(ROOT / "viewer" / "data" / "howrah_division_full_24h.json")


def load_p5_zeroshot_policy():
    device = torch.device("cpu")
    agent = HierarchicalDivisionAgent(
        coord_dim=ir_py.F_COORD,
        node_dim=ir_py.F_NODE,
        focal_dim=ir_py.F_FOCAL,
    ).to(device)
    ckpt = torch.load(P5_CKPT, map_location=device, weights_only=False)
    agent.load_state_dict(ckpt["agent_state_dict"])
    agent.eval()

    def policy_fn(obs: dict) -> np.ndarray:
        return agent.act_batch(obs, device, deterministic=True)

    return policy_fn


@torch.no_grad()
def evaluate_full_division(policy_fn, seeds: list[int]) -> dict:
    env = ir_py.IrDivisionVecEnv(
        FULL_DIV_BIN,
        DELAY_PROFILE,
        num_envs=len(seeds),
        regime="normal",
        enable_freight=True,
        freight_per_day=80,
        enable_tsrs=True,
        enable_disruptions=False,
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
        "exp_p50": float(np.mean([s["express_p50_delay_s"] for s in summaries])),
        "exp_p90": float(np.mean([s["express_p90_delay_s"] for s in summaries])),
        "emu_p50": float(np.mean([s["emu_p50_delay_s"] for s in summaries])),
        "frt_p50": float(np.mean([s["freight_p50_delay_s"] for s in summaries])),
        "overtakes": float(np.mean([s["loop_overtakes"] for s in summaries])),
        "comp": float(np.mean([s["completion_rate"] for s in summaries])),
        "spads": int(sum(s["spads"] for s in summaries)),
        "collisions": int(sum(s["collisions"] for s in summaries)),
        "handoff_viol": int(sum(s["handoff_violations"] for s in summaries)),
    }


@torch.no_grad()
def export_full_division_trace(policy_fn, seed: int = 5000) -> None:
    env = ir_py.IrDivisionVecEnv(
        FULL_DIV_BIN,
        DELAY_PROFILE,
        num_envs=1,
        regime="normal",
        enable_freight=True,
        freight_per_day=80,
        enable_tsrs=True,
        enable_disruptions=False,
        base_seed=seed,
        auto_reset=False,
        trace_interval_s=10.0,
    )
    obs = env.reset(seeds=[seed], record_trace_env0=True, trace_label="Zero-Shot Phase 5 GNN (~1,000 km)")
    while True:
        acts = policy_fn(obs)
        obs, _rew, term, _trunc, _infos = env.step(acts)
        if term[0]:
            break
    env.export_episode_trace(0, FULL_TRACE_OUT)
    size_mb = Path(FULL_TRACE_OUT).stat().st_size / (1024 * 1024)
    print(f"[phase6a] Exported full ~1,000 km division trace -> {FULL_TRACE_OUT} ({size_mb:.2f} MiB)")


def main() -> None:
    torch.set_num_threads(1)
    zeroshot_gnn = load_p5_zeroshot_policy()
    test_seeds = list(range(5000, 5010))

    print("\n=== Phase 6A: 10-Seed Zero-Shot Cross-Scale GNN Benchmark (~1,000 km Howrah Division, Seeds 5000..5009, +80 Freight) ===")
    header = (
        f"{'Policy':<28} | {'PWD':>10} | {'vs FCFS':>8} | {'vs Heur':>8} | "
        f"{'Exp p50/p90':>13} | {'EMU p50':>7} | {'Frt p50':>7} | {'Ovtk':>6} | {'Comp':>6} | {'S/C/H':>5}"
    )
    print(header)
    print("-" * len(header))

    r_fcfs = evaluate_full_division(div_fcfs_policy, test_seeds)
    r_heur = evaluate_full_division(div_heuristic_priority_policy, test_seeds)
    r_gnn = evaluate_full_division(zeroshot_gnn, test_seeds)

    for pname, r in [
        ("FCFS", r_fcfs),
        ("Heuristic-Priority", r_heur),
        ("Zero-Shot Phase 5 GNN", r_gnn),
    ]:
        d_fcfs = (r["pwd"] - r_fcfs["pwd"]) / max(1.0, r_fcfs["pwd"]) * 100.0
        d_heur = (r["pwd"] - r_heur["pwd"]) / max(1.0, r_heur["pwd"]) * 100.0
        print(
            f"{pname:<28} | {r['pwd']:9.0f}s | {d_fcfs:+7.2f}% | {d_heur:+7.2f}% | "
            f"{r['exp_p50']:5.0f}s/{r['exp_p90']:5.0f}s | {r['emu_p50']:6.0f}s | "
            f"{r['frt_p50']:6.0f}s | {r['overtakes']:6.1f} | {r['comp']*100:5.1f}% | "
            f"{r['spads']}/{r['collisions']}/{r['handoff_viol']}"
        )

    export_full_division_trace(zeroshot_gnn, seed=5000)


if __name__ == "__main__":
    main()
