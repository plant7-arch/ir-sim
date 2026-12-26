#!/usr/bin/env python3
"""Cross-Division (ER Sealdah) & Cross-Zone (SER Kharagpur) Zero-Shot GNN Benchmark (Seeds 5000..5009)."""

from __future__ import annotations

import time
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
DELAY_PROFILE = str(ROOT / "data" / "corridors" / "hwh_bwn_delay_profile.json")
P5_CKPT = ROOT / "rl" / "checkpoints" / "best_hierarchical_gnn.pt"

DIVISIONS = [
    (
        "ER Howrah (968 km, 12 corr)",
        str(ROOT / "data" / "corridors" / "howrah_division_full.bin"),
        80,
        str(ROOT / "viewer" / "data" / "howrah_division_full_24h.json"),
    ),
    (
        "ER Sealdah (674 km, 12 corr)",
        str(ROOT / "data" / "corridors" / "sealdah_division.bin"),
        30,
        str(ROOT / "viewer" / "data" / "sealdah_division_24h.json"),
    ),
    (
        "SER Kharagpur (730 km, 9 corr)",
        str(ROOT / "data" / "corridors" / "kharagpur_division.bin"),
        90,
        str(ROOT / "viewer" / "data" / "kharagpur_division_24h.json"),
    ),
]


def load_p5_zeroshot_policy():
    device = torch.device("cpu")
    agent = HierarchicalDivisionAgent(
        coord_dim=ir_py.F_COORD,
        node_dim=ir_py.F_NODE,
        focal_dim=ir_py.F_FOCAL,
    ).to(device)
    ckpt = torch.load(P5_CKPT, map_location=device, weights_only=False)
    agent.load_state_dict_compat(ckpt["agent_state_dict"])
    agent.eval()

    def policy_fn(obs: dict) -> np.ndarray:
        return agent.act_batch(obs, device, deterministic=True)

    return policy_fn


@torch.no_grad()
def evaluate_division(bin_path: str, freight_per_day: int, policy_fn, seeds: list[int]) -> dict:
    env = ir_py.IrDivisionVecEnv(
        bin_path,
        DELAY_PROFILE,
        num_envs=len(seeds),
        regime="normal",
        enable_freight=True,
        freight_per_day=freight_per_day,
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
def benchmark_1thread_and_export(
    label: str,
    bin_path: str,
    freight_per_day: int,
    policy_fn,
    trace_out: str | None,
    seed: int = 5000,
) -> tuple[float, float, float | None]:
    env = ir_py.IrDivisionVecEnv(
        bin_path,
        DELAY_PROFILE,
        num_envs=1,
        regime="normal",
        enable_freight=True,
        freight_per_day=freight_per_day,
        enable_tsrs=True,
        enable_disruptions=False,
        base_seed=seed,
        auto_reset=False,
        trace_interval_s=10.0,
    )
    t0 = time.perf_counter()
    obs = env.reset(
        seeds=[seed],
        record_trace_env0=(trace_out is not None),
        trace_label=f"Zero-Shot Core-Trained GNN ({label})",
    )
    while True:
        acts = policy_fn(obs)
        obs, _rew, term, _trunc, infos = env.step(acts)
        if term[0]:
            summary = infos[0]
            break
    wall_s = time.perf_counter() - t0
    th_per_s = summary["sim_train_hours"] / max(wall_s, 1e-6)
    size_mb = None
    if trace_out is not None:
        env.export_episode_trace(0, trace_out)
        size_mb = Path(trace_out).stat().st_size / (1024 * 1024)
    return wall_s, th_per_s, size_mb


def main() -> None:
    torch.set_num_threads(1)
    zeroshot_gnn = load_p5_zeroshot_policy()
    test_seeds = list(range(5000, 5010))

    print("\n=== Cross-Division & Cross-Zone Zero-Shot GNN Benchmark (Frozen Core-Trained GNN, Seeds 5000..5009) ===")
    header = (
        f"{'Division':<30} | {'Policy':<22} | {'PWD':>10} | {'vs FCFS':>8} | {'vs Heur':>8} | "
        f"{'Exp p50/p90':>13} | {'EMU p50':>7} | {'Frt p50':>7} | {'Ovtk':>6} | {'Comp':>6} | {'S/C/H':>5}"
    )
    print(header)
    print("-" * len(header))

    for label, bin_path, freight_per_day, trace_out in DIVISIONS:
        r_fcfs = evaluate_division(bin_path, freight_per_day, div_fcfs_policy, test_seeds)
        r_heur = evaluate_division(bin_path, freight_per_day, div_heuristic_priority_policy, test_seeds)
        r_gnn = evaluate_division(bin_path, freight_per_day, zeroshot_gnn, test_seeds)

        for name, r in [
            ("FCFS", r_fcfs),
            ("Heuristic-Priority", r_heur),
            ("Zero-Shot Core-Trained GNN", r_gnn),
        ]:
            vs_fcfs = (r["pwd"] - r_fcfs["pwd"]) / max(r_fcfs["pwd"], 1e-6) * 100.0
            vs_heur = (r["pwd"] - r_heur["pwd"]) / max(r_heur["pwd"], 1e-6) * 100.0
            print(
                f"{label:<30} | {name:<22} | {r['pwd']:9.0f}s | {vs_fcfs:+7.2f}% | {vs_heur:+7.2f}% | "
                f"{r['exp_p50']:5.0f}s/{r['exp_p90']:5.0f}s | {r['emu_p50']:6.0f}s | {r['frt_p50']:6.0f}s | "
                f"{r['overtakes']:6.1f} | {r['comp']*100:5.1f}% | "
                f"{r['spads']}/{r['collisions']}/{r['handoff_viol']}"
            )
        wall_s, th_s, size_mb = benchmark_1thread_and_export(
            label, bin_path, freight_per_day, zeroshot_gnn, trace_out
        )
        extra = f" | trace={size_mb:.2f} MiB -> {trace_out}" if size_mb is not None else ""
        print(f"  -> [1-thread GNN 24h] wall={wall_s:.2f}s ({th_s:.1f} train-hr/s){extra}")
        print("-" * len(header))


if __name__ == "__main__":
    main()
