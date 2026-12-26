#!/usr/bin/env python3
"""Cross-Zone Cascade Benchmark on the Unified Greater Kolkata Mega-Network (2,394 km, 34 Corridors, 3 Divisions, 2 Zones)."""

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
MEGA_BIN = str(ROOT / "data" / "corridors" / "greater_kolkata_mega.bin")
DELAY_PROFILE = str(ROOT / "data" / "corridors" / "hwh_bwn_delay_profile.json")
P5_CKPT = ROOT / "rl" / "checkpoints" / "best_hierarchical_gnn.pt"
MEGA_TRACE_OUT = str(ROOT / "viewer" / "data" / "greater_kolkata_mega_24h.json")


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
def evaluate_mega(policy_fn, seeds: list[int], stress_preset: str) -> dict:
    env = ir_py.IrDivisionVecEnv(
        MEGA_BIN,
        DELAY_PROFILE,
        num_envs=len(seeds),
        regime="normal",
        enable_freight=True,
        freight_per_day=200,
        enable_tsrs=True,
        enable_disruptions=(stress_preset != "none"),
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
        "exp_p50": float(np.mean([s["express_p50_delay_s"] for s in summaries])),
        "exp_p90": float(np.mean([s["express_p90_delay_s"] for s in summaries])),
        "emu_p50": float(np.mean([s["emu_p50_delay_s"] for s in summaries])),
        "frt_p50": float(np.mean([s["freight_p50_delay_s"] for s in summaries])),
        "reroutes": float(np.mean([s["dynamic_reroutes"] for s in summaries])),
        "overtakes": float(np.mean([s["loop_overtakes"] for s in summaries])),
        "handoffs": float(np.mean([s["handoffs_logged"] for s in summaries])),
        "comp": float(np.mean([s["completion_rate"] for s in summaries])),
        "spads": int(sum(s["spads"] for s in summaries)),
        "collisions": int(sum(s["collisions"] for s in summaries)),
        "handoff_viol": int(sum(s["handoff_violations"] for s in summaries)),
    }


@torch.no_grad()
def export_mega_trace(policy_fn, seed: int = 6000) -> tuple[float, float, float]:
    env = ir_py.IrDivisionVecEnv(
        MEGA_BIN,
        DELAY_PROFILE,
        num_envs=1,
        regime="normal",
        enable_freight=True,
        freight_per_day=200,
        enable_tsrs=True,
        enable_disruptions=False,
        base_seed=seed,
        auto_reset=False,
        trace_interval_s=60.0,
    )
    t0 = time.perf_counter()
    obs = env.reset(
        seeds=[seed],
        record_trace_env0=True,
        trace_label="Zero-Shot Core-Trained GNN (Greater Kolkata Mega-Network, 2,394 km)",
    )
    while True:
        acts = policy_fn(obs)
        obs, _rew, term, _trunc, infos = env.step(acts)
        if term[0]:
            summary = infos[0]
            break
    wall_s = time.perf_counter() - t0
    th_per_s = summary["sim_train_hours"] / max(wall_s, 1e-6)
    env.export_episode_trace(0, MEGA_TRACE_OUT)
    size_mb = Path(MEGA_TRACE_OUT).stat().st_size / (1024 * 1024)
    return wall_s, th_per_s, size_mb


def main() -> None:
    torch.set_num_threads(1)
    zeroshot_gnn = load_p5_zeroshot_policy()
    seeds = list(range(6000, 6005))

    print("\n=== Unified Greater Kolkata Mega-Network Benchmark (2,394 km, 34 Corridors, 3 Divisions, 2 Zones, Seeds 6000..6004) ===")
    header = (
        f"{'Scenario':<22} | {'Policy':<22} | {'PWD':>10} | {'vs FCFS':>8} | {'vs Heur':>8} | "
        f"{'Exp p50/p90':>13} | {'EMU p50':>7} | {'Frt p50':>7} | {'Rert':>5} | {'Ovtk':>6} | {'Hndf':>6} | {'Comp':>6} | {'S/C/H':>5}"
    )
    print(header)
    print("-" * len(header))

    for sc_label, preset in [
        ("Normal + TSRs", "none"),
        ("DKAE Outage 3h", "chord_outage_3h"),
    ]:
        r_fcfs = evaluate_mega(div_fcfs_policy, seeds, preset)
        r_heur = evaluate_mega(div_heuristic_priority_policy, seeds, preset)
        r_gnn = evaluate_mega(zeroshot_gnn, seeds, preset)

        for name, r in [
            ("FCFS", r_fcfs),
            ("Heuristic-Priority", r_heur),
            ("Zero-Shot Core-Trained GNN", r_gnn),
        ]:
            vs_fcfs = (r["pwd"] - r_fcfs["pwd"]) / max(r_fcfs["pwd"], 1e-6) * 100.0
            vs_heur = (r["pwd"] - r_heur["pwd"]) / max(r_heur["pwd"], 1e-6) * 100.0
            print(
                f"{sc_label:<22} | {name:<22} | {r['pwd']:9.0f}s | {vs_fcfs:+7.2f}% | {vs_heur:+7.2f}% | "
                f"{r['exp_p50']:5.0f}s/{r['exp_p90']:5.0f}s | {r['emu_p50']:6.0f}s | {r['frt_p50']:6.0f}s | "
                f"{r['reroutes']:5.1f} | {r['overtakes']:6.1f} | {r['handoffs']:6.1f} | {r['comp']*100:5.1f}% | "
                f"{r['spads']}/{r['collisions']}/{r['handoff_viol']}"
            )
        print("-" * len(header))

    wall_s, th_s, size_mb = export_mega_trace(zeroshot_gnn, seed=6000)
    print(
        f"[mega-net] 1-thread Python GNN 24h replay: wall={wall_s:.2f}s ({th_s:.1f} train-hr/s) | "
        f"Exported mega trace -> {MEGA_TRACE_OUT} ({size_mb:.2f} MiB)"
    )


if __name__ == "__main__":
    main()
