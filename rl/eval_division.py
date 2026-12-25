#!/usr/bin/env python3
"""Evaluate FCFS vs Heuristic-Priority vs Heuristic-StaticReroute vs Hierarchical GNN+RL on 20 held-out seeds (3000..3019)."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

import ir_py
from eval_compare import fcfs_policy as local_fcfs_policy
from eval_compare import heuristic_priority_policy as local_heuristic_policy
from hierarchical_model import HierarchicalDivisionAgent

ROOT = Path(__file__).resolve().parent.parent
DIV_BIN = str(ROOT / "data" / "corridors" / "howrah_division.bin")
DELAY_PROFILE = str(ROOT / "data" / "corridors" / "hwh_bwn_delay_profile.json")
HIER_CKPT = ROOT / "rl" / "checkpoints" / "best_hierarchical_gnn.pt"
DIV_TRACE_OUT = str(ROOT / "viewer" / "data" / "howrah_division_24h_rl.json")


def div_fcfs_policy(obs: dict) -> np.ndarray:
    """Fixed scheduled corridor (Chord=0 default when available), no proactive overtaking."""
    levels = obs["decision_level"]
    cm = obs["coord_mask"]
    local_acts = local_fcfs_policy(obs)
    acts = local_acts.copy()
    for i in range(len(levels)):
        if levels[i] == 1:
            acts[i] = 0 if cm[i, 0] else 1
    return acts


def div_heuristic_priority_policy(obs: dict) -> np.ndarray:
    """Phase 3/4 priority overtaking heuristic, keeping trains on their scheduled corridor (Chord=0)."""
    levels = obs["decision_level"]
    cm = obs["coord_mask"]
    local_acts = local_heuristic_policy(obs)
    acts = local_acts.copy()
    for i in range(len(levels)):
        if levels[i] == 1:
            acts[i] = 0 if cm[i, 0] else 1
    return acts


def div_heuristic_static_reroute_policy(obs: dict) -> np.ndarray:
    """Priority overtaking + static rerouting ONLY when a hard block outage is active on Chord."""
    levels = obs["decision_level"]
    cf = obs["coord_feats"]
    cm = obs["coord_mask"]
    local_acts = local_heuristic_policy(obs)
    acts = local_acts.copy()
    for i in range(len(levels)):
        if levels[i] == 1:
            chord_hard_outage = cf[i, 4] > 0.5
            main_hard_outage = cf[i, 12] > 0.5
            if chord_hard_outage and not main_hard_outage and cm[i, 1]:
                acts[i] = 1  # Reroute to Main
            elif cm[i, 0]:
                acts[i] = 0
            else:
                acts[i] = 1
    return acts


def load_hierarchical_policy(device: torch.device | None = None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agent = HierarchicalDivisionAgent(
        coord_dim=ir_py.F_COORD,
        node_dim=ir_py.F_NODE,
        focal_dim=ir_py.F_FOCAL,
    ).to(device)
    ckpt = torch.load(HIER_CKPT, map_location=device, weights_only=False)
    agent.load_state_dict(ckpt["agent_state_dict"])
    agent.eval()

    def policy_fn(obs: dict) -> np.ndarray:
        return agent.act_batch(obs, device, deterministic=True)

    return policy_fn


@torch.no_grad()
def evaluate_division_policy(policy_fn, seeds: list[int], regime: str) -> dict:
    env = ir_py.IrDivisionVecEnv(
        DIV_BIN,
        DELAY_PROFILE,
        num_envs=len(seeds),
        regime=regime,
        enable_freight=True,
        freight_per_day=40,
        enable_tsrs=True,
        enable_disruptions=True,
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
        "comp": float(np.mean([s["completion_rate"] for s in summaries])),
        "spads": int(sum(s["spads"] for s in summaries)),
        "collisions": int(sum(s["collisions"] for s in summaries)),
        "handoff_viol": int(sum(s["handoff_violations"] for s in summaries)),
    }


@torch.no_grad()
def export_division_rl_trace(policy_fn, seed: int = 3000, regime: str = "normal") -> None:
    env = ir_py.IrDivisionVecEnv(
        DIV_BIN,
        DELAY_PROFILE,
        num_envs=1,
        regime=regime,
        enable_freight=True,
        freight_per_day=40,
        enable_tsrs=True,
        enable_disruptions=True,
        base_seed=seed,
        auto_reset=False,
    )
    obs = env.reset(seeds=[seed], record_trace_env0=True, trace_label="Hierarchical-GNN+RL")
    while True:
        acts = policy_fn(obs)
        obs, _rew, term, _trunc, _infos = env.step(acts)
        if term[0]:
            break
    env.export_episode_trace(0, DIV_TRACE_OUT)
    size_mb = Path(DIV_TRACE_OUT).stat().st_size / (1024 * 1024)
    print(f"[eval-div] Exported 3-corridor Division RL trace -> {DIV_TRACE_OUT} ({size_mb:.2f} MiB)")


def main() -> None:
    torch.set_num_threads(1)
    hier_policy = load_hierarchical_policy()
    test_seeds = list(range(3000, 3020))

    print("\n=== Phase 5: 20-Seed Held-Out Howrah Division Evaluation (Seeds 3000..3019, +40 Freight + Disruptions) ===")
    header = (
        f"{'Regime':<9} | {'Policy':<23} | {'PrioW-Delay':>11} | {'vs Heur':>8} | "
        f"{'Exp p50/p90':>13} | {'EMU p50':>7} | {'Frt p50':>7} | {'Rerout':>6} | {'Comp':>6} | {'SPAD/Col':>8}"
    )
    print(header)
    print("-" * len(header))

    for regime in ("normal", "monsoon", "fog"):
        r_fcfs = evaluate_division_policy(div_fcfs_policy, test_seeds, regime)
        r_heur = evaluate_division_policy(div_heuristic_priority_policy, test_seeds, regime)
        r_stat = evaluate_division_policy(div_heuristic_static_reroute_policy, test_seeds, regime)
        r_hier = evaluate_division_policy(hier_policy, test_seeds, regime)

        for pname, r in [
            ("FCFS", r_fcfs),
            ("Heuristic-Priority", r_heur),
            ("Heuristic-StaticReroute", r_stat),
            ("Hierarchical-GNN+RL", r_hier),
        ]:
            delta = (r["pwd"] - r_heur["pwd"]) / max(1.0, r_heur["pwd"]) * 100.0
            dstr = f"{delta:+6.2f}%" if pname != "Heuristic-Priority" else "   base"
            print(
                f"{regime:<9} | {pname:<23} | {r['pwd']:10.0f}s | {dstr:>8} | "
                f"{r['exp_p50']:5.0f}s/{r['exp_p90']:5.0f}s | {r['emu_p50']:6.0f}s | "
                f"{r['frt_p50']:6.0f}s | {r['reroutes']:6.1f} | {r['comp']*100:5.1f}% | "
                f"{r['spads']:3d}/{r['collisions']:<3d}"
            )

    export_division_rl_trace(hier_policy, seed=3000, regime="normal")


if __name__ == "__main__":
    main()
