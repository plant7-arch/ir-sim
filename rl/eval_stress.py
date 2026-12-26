#!/usr/bin/env python3
"""Severe Disruption Stress-Test Benchmark: 5 Policies x 3 Severe Disruption Scenarios on Held-Out Seeds 4000..4019."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

import ir_py
from eval_division import (
    div_fcfs_policy,
    div_heuristic_priority_policy,
    div_heuristic_static_reroute_policy,
)
from hierarchical_model import HierarchicalDivisionAgent

ROOT = Path(__file__).resolve().parent.parent
DIV_BIN = str(ROOT / "data" / "corridors" / "howrah_division.bin")
DELAY_PROFILE = str(ROOT / "data" / "corridors" / "hwh_bwn_delay_profile.json")
P5_CKPT = ROOT / "rl" / "checkpoints" / "best_hierarchical_gnn.pt"
STRESS_CKPT = ROOT / "rl" / "checkpoints" / "best_hierarchical_gnn_stress.pt"
STRESS_RL_TRACE = str(ROOT / "viewer" / "data" / "howrah_division_stress_rl.json")
STRESS_HEUR_TRACE = str(ROOT / "viewer" / "data" / "howrah_division_stress_heur.json")


def load_ckpt_policy(ckpt_path: Path):
    device = torch.device("cpu")
    agent = HierarchicalDivisionAgent(
        coord_dim=ir_py.F_COORD,
        node_dim=ir_py.F_NODE,
        focal_dim=ir_py.F_FOCAL,
    ).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    agent.load_state_dict_compat(ckpt["agent_state_dict"])
    agent.eval()

    def policy_fn(obs: dict) -> np.ndarray:
        return agent.act_batch(obs, device, deterministic=True)

    return policy_fn


@torch.no_grad()
def evaluate_stress_scenario(policy_fn, seeds: list[int], stress_preset: str) -> dict:
    env = ir_py.IrDivisionVecEnv(
        DIV_BIN,
        DELAY_PROFILE,
        num_envs=len(seeds),
        regime="normal",
        enable_freight=True,
        freight_per_day=60,
        enable_tsrs=True,
        enable_disruptions=True,
        base_seed=seeds[0],
        auto_reset=True,
        stress_preset=stress_preset,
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
        "frt_p50": float(np.mean([s["freight_p50_delay_s"] for s in summaries])),
        "reroutes": float(np.mean([s["dynamic_reroutes"] for s in summaries])),
        "comp": float(np.mean([s["completion_rate"] for s in summaries])),
        "spads": int(sum(s["spads"] for s in summaries)),
        "collisions": int(sum(s["collisions"] for s in summaries)),
        "handoff_viol": int(sum(s["handoff_violations"] for s in summaries)),
    }


@torch.no_grad()
def export_stress_trace(policy_fn, out_path: str, label: str, seed: int = 4000) -> None:
    env = ir_py.IrDivisionVecEnv(
        DIV_BIN,
        DELAY_PROFILE,
        num_envs=1,
        regime="normal",
        enable_freight=True,
        freight_per_day=60,
        enable_tsrs=True,
        enable_disruptions=True,
        base_seed=seed,
        auto_reset=False,
        stress_preset="chord_outage_3h",
    )
    obs = env.reset(seeds=[seed], record_trace_env0=True, trace_label=label)
    while True:
        acts = policy_fn(obs)
        obs, _rew, term, _trunc, _infos = env.step(acts)
        if term[0]:
            break
    env.export_episode_trace(0, out_path)
    size_mb = Path(out_path).stat().st_size / (1024 * 1024)
    print(f"[stress] Exported stress replay -> {out_path} ({size_mb:.2f} MiB)")


def main() -> None:
    torch.set_num_threads(1)
    p5_policy = load_ckpt_policy(P5_CKPT)
    stress_policy = load_ckpt_policy(STRESS_CKPT)

    test_seeds = list(range(4000, 4020))
    scenarios = ("chord_outage_3h", "chord_severe_tsr_4h", "fog_compound_stress")

    print("\n=== 20-Seed Severe Disruption Stress Benchmark (Seeds 4000..4019, +60 Freight) ===")
    header = (
        f"{'Scenario':<20} | {'Policy':<30} | {'PWD':>10} | {'vs FCFS':>8} | {'vs Heur':>8} | "
        f"{'vs Stat':>8} | {'Exp p50/p90':>13} | {'Frt p50':>7} | {'Rerout':>6} | {'Comp':>6} | {'S/C/H':>5}"
    )
    print(header)
    print("-" * len(header))

    for scn in scenarios:
        r_fcfs = evaluate_stress_scenario(div_fcfs_policy, test_seeds, scn)
        r_heur = evaluate_stress_scenario(div_heuristic_priority_policy, test_seeds, scn)
        r_stat = evaluate_stress_scenario(div_heuristic_static_reroute_policy, test_seeds, scn)
        r_zero = evaluate_stress_scenario(p5_policy, test_seeds, scn)
        r_str = evaluate_stress_scenario(stress_policy, test_seeds, scn)

        for pname, r in [
            ("FCFS", r_fcfs),
            ("Heuristic-Priority", r_heur),
            ("Heuristic-StaticReroute", r_stat),
            ("Hier-GNN+RL (P5 zero-shot)", r_zero),
            ("Hier-GNN+RL (Stress-trained)", r_str),
        ]:
            d_fcfs = (r["pwd"] - r_fcfs["pwd"]) / max(1.0, r_fcfs["pwd"]) * 100.0
            d_heur = (r["pwd"] - r_heur["pwd"]) / max(1.0, r_heur["pwd"]) * 100.0
            d_stat = (r["pwd"] - r_stat["pwd"]) / max(1.0, r_stat["pwd"]) * 100.0
            print(
                f"{scn:<20} | {pname:<30} | {r['pwd']:9.0f}s | {d_fcfs:+7.2f}% | "
                f"{d_heur:+7.2f}% | {d_stat:+7.2f}% | {r['exp_p50']:5.0f}s/{r['exp_p90']:5.0f}s | "
                f"{r['frt_p50']:6.0f}s | {r['reroutes']:6.1f} | {r['comp']*100:5.1f}% | "
                f"{r['spads']}/{r['collisions']}/{r['handoff_viol']}"
            )

    export_stress_trace(stress_policy, STRESS_RL_TRACE, "Hier-GNN+RL Stress (3h Chord Outage)", seed=4000)
    export_stress_trace(div_heuristic_priority_policy, STRESS_HEUR_TRACE, "Heuristic-Priority (3h Chord Outage)", seed=4000)


if __name__ == "__main__":
    main()
