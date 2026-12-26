#!/usr/bin/env python3
"""
Unified 8-Benchmark Held-Out Evaluation:
  1. FCFS
  2. Heuristic-Priority
  3. Heuristic-StaticReroute
  4. Core-Trained GNN (`best_hierarchical_gnn.pt`, zero-shot baseline)
  5. Distilled GNN + Rollout (`best_multidiv_gnn.pt` + Selective 30-min Counterfactual Rollout Verification
     on both Level-1 Coordinator reroutes and Level-2 Loop entries)

Suite A: 3 Uncapped Divisions (ER Howrah, ER Sealdah, SER Kharagpur), 10 held-out seeds 5000..5009.
Suite B: Strictly Held-Out 2,393.71 km Greater Kolkata Mega-Network, 5 held-out seeds 6000..6004:
  - Normal + TSRs
  - DKAE Outage 3h
  - Winter Fog
  - Severe TSR 4h (`chord_severe_tsr_4h`)
  - Fog + Compound (`fog_compound_stress`)
"""

from __future__ import annotations

import argparse
import time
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
DELAY_PROFILE = str(ROOT / "data" / "corridors" / "hwh_bwn_delay_profile.json")
CORE_CKPT = ROOT / "rl" / "checkpoints" / "best_hierarchical_gnn.pt"
DISTILL_CKPT = ROOT / "rl" / "checkpoints" / "best_multidiv_gnn.pt"
MEGA_BIN = str(ROOT / "data" / "corridors" / "greater_kolkata_mega.bin")

SUITE_A = [
    ("ER Howrah (968 km, 1,153/day)", str(ROOT / "data" / "corridors" / "howrah_division_full.bin"), 80),
    ("ER Sealdah (674 km, 1,499/day)", str(ROOT / "data" / "corridors" / "sealdah_division.bin"), 30),
    ("SER Kharagpur (730 km, 519/day)", str(ROOT / "data" / "corridors" / "kharagpur_division.bin"), 90),
]

SUITE_B = [
    ("Mega: Normal + TSRs", "normal", "none", False),
    ("Mega: DKAE Outage 3h", "normal", "chord_outage_3h", True),
    ("Mega: Winter Fog", "winter_fog", "none", False),
    ("Mega: Severe TSR 4h", "normal", "chord_severe_tsr_4h", True),
    ("Mega: Fog + Compound", "winter_fog", "fog_compound_stress", True),
]


def load_gnn_agent(ckpt_path: Path, device: torch.device) -> HierarchicalDivisionAgent:
    agent = HierarchicalDivisionAgent(
        coord_dim=ir_py.F_COORD,
        node_dim=ir_py.F_NODE,
        focal_dim=ir_py.F_FOCAL,
    ).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    agent.load_state_dict_compat(ckpt["agent_state_dict"])
    agent.eval()
    return agent


@torch.no_grad()
def run_eval(
    bin_path: str,
    freight_per_day: int,
    policy_kind: str,
    seeds: list[int],
    agent: HierarchicalDivisionAgent | None = None,
    device: torch.device | None = None,
    regime: str = "normal",
    stress_preset: str = "none",
    enable_disruptions: bool = False,
) -> dict:
    t0 = time.perf_counter()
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
        auto_reset=False,
    )
    obs = env.reset(seeds=seeds)
    done = np.zeros(len(seeds), dtype=bool)
    summaries = [None] * len(seeds)
    vetoes = np.zeros(len(seeds), dtype=np.int64)

    while not done.all():
        if policy_kind == "fcfs":
            acts = div_fcfs_policy(obs)
        elif policy_kind == "heur":
            acts = div_heuristic_priority_policy(obs)
        elif policy_kind == "statr":
            acts = div_heuristic_static_reroute_policy(obs)
        elif policy_kind == "gnn":
            acts = agent.act_batch(obs, device, deterministic=True)
        elif policy_kind == "gnn_rollout":
            acts = agent.act_batch(obs, device, deterministic=True)
            # Selective Counterfactual Rollout Verification (general across all divisions):
            # 1) Level-1 Coordinator (cm[0] & cm[1]): compare Main (1) vs Chord (0) over 1800s;
            #    pick strictly lower 30-min weighted delay (keep GNN on ties).
            # 2) Level-2 Loop Entry (ctx < 0.25, m[0] & m[1], GNN picked RouteLoop=1):
            #    trigger 1800s rollout ONLY under traffic-density cascade risk:
            #    trailing platoon (ff[12] > 0.30) OR tight traffic ahead (0.0 < ff[10] < 0.35),
            #    with strict 0.0 s margin (veto to 0 if pwd_loop >= pwd_main).
            lv = obs["decision_level"]
            cm = obs["coord_mask"]
            mk = obs["action_mask"]
            ff = obs["focal_feats"]
            verify_envs = []
            verify_kind = []  # 1 = coord, 2 = density_gated_loop (margin 0.0)
            for i in range(len(seeds)):
                if done[i]:
                    continue
                if lv[i] == 1 and cm[i, 0] and cm[i, 1]:
                    verify_envs.append(i)
                    verify_kind.append(1)
                elif (
                    lv[i] == 2
                    and float(ff[i, 17]) < 0.25
                    and mk[i, 0]
                    and mk[i, 1]
                    and acts[i] == 1
                ):
                    platoon_w = float(ff[i, 12])
                    ahead_gap = float(ff[i, 10])
                    if platoon_w > 0.30 or (0.0 < ahead_gap < 0.35):
                        verify_envs.append(i)
                        verify_kind.append(2)
            if verify_envs:
                k = len(verify_envs)
                pairs = env.rollout_verify_batch(verify_envs, [1] * k, [0] * k, 1800.0)
                for ei, kind, (pwd_1, pwd_0) in zip(verify_envs, verify_kind, pairs):
                    if kind == 1:
                        if pwd_1 < pwd_0:
                            if acts[ei] != 1:
                                vetoes[ei] += 1
                            acts[ei] = 1
                        elif pwd_0 < pwd_1:
                            if acts[ei] != 0:
                                vetoes[ei] += 1
                            acts[ei] = 0
                    else:
                        if pwd_1 >= pwd_0:
                            acts[ei] = 0
                            vetoes[ei] += 1
        else:
            raise ValueError(f"unknown policy_kind {policy_kind}")

        obs, _rew, term, _trunc, infos = env.step(acts)
        for i in range(len(seeds)):
            if term[i] and not done[i] and infos[i] is not None:
                done[i] = True
                summaries[i] = infos[i]

    wall_s = time.perf_counter() - t0
    return {
        "pwd": float(np.mean([s["priority_weighted_delay_s"] for s in summaries])),
        "exp_p50": float(np.mean([s["express_p50_delay_s"] for s in summaries])),
        "exp_p90": float(np.mean([s["express_p90_delay_s"] for s in summaries])),
        "emu_p50": float(np.mean([s["emu_p50_delay_s"] for s in summaries])),
        "frt_p50": float(np.mean([s["freight_p50_delay_s"] for s in summaries])),
        "reroutes": float(np.mean([s["dynamic_reroutes"] for s in summaries])),
        "overtakes": float(np.mean([s["loop_overtakes"] for s in summaries])),
        "sl_yield": float(np.mean([s["sl_yields"] for s in summaries])),
        "mrg_yield": float(np.mean([s["merge_yields"] for s in summaries])),
        "vetoes": float(np.mean(vetoes)),
        "comp": float(np.mean([s["completion_rate"] for s in summaries])),
        "spads": int(sum(s["spads"] for s in summaries)),
        "collisions": int(sum(s["collisions"] for s in summaries)),
        "handoff_viol": int(sum(s["handoff_violations"] for s in summaries)),
        "wall_s": wall_s,
    }


def print_block(title: str, rows: list[tuple[str, dict]]) -> bool:
    r_fcfs = rows[0][1]
    r_heur = rows[1][1]
    r_stat = rows[2][1]
    for pname, r in rows:
        vs_f = (r["pwd"] - r_fcfs["pwd"]) / max(r_fcfs["pwd"], 1e-6) * 100.0
        vs_h = (r["pwd"] - r_heur["pwd"]) / max(r_heur["pwd"], 1e-6) * 100.0
        vs_s = (r["pwd"] - r_stat["pwd"]) / max(r_stat["pwd"], 1e-6) * 100.0
        print(
            f"{title:<31} | {pname:<23} | {r['pwd']:9.0f}s | {vs_f:+7.2f}% | {vs_h:+7.2f}% | {vs_s:+7.2f}% | "
            f"{r['exp_p50']:5.0f}s/{r['exp_p90']:5.0f}s | {r['reroutes']:4.1f} | {r['overtakes']:5.1f} | "
            f"{r['sl_yield']:4.1f}/{r['mrg_yield']:3.1f} | {r['vetoes']:5.1f} | "
            f"{r['comp']*100:5.1f}% | {r['spads']}/{r['collisions']}/{r['handoff_viol']} | {r['wall_s']:5.1f}s",
            flush=True,
        )
        assert r["spads"] == 0, f"{title} {pname} SPADs={r['spads']}"
        assert r["collisions"] == 0, f"{title} {pname} Collisions={r['collisions']}"
        assert r["handoff_viol"] == 0, f"{title} {pname} HandoffViol={r['handoff_viol']}"
        assert r["comp"] >= 0.9999, f"{title} {pname} Completion={r['comp']*100:.2f}% < 100.0%"

    r_dist = rows[4][1]
    return (
        (r_dist["pwd"] < r_fcfs["pwd"])
        and (r_dist["pwd"] < r_heur["pwd"])
        and (r_dist["pwd"] < r_stat["pwd"])
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--start-suite-b",
        type=int,
        default=None,
        help="Skip Suite A and start Suite B at this 0-based scenario index (e.g., 1 = DKAE Outage 3h).",
    )
    args = parser.parse_args()

    t_all = time.perf_counter()
    torch.set_num_threads(1)
    device = torch.device("cpu")
    core_agent = load_gnn_agent(CORE_CKPT, device)
    distill_agent = load_gnn_agent(DISTILL_CKPT, device)

    policy_specs = [
        ("FCFS", "fcfs", None),
        ("Heuristic-Priority", "heur", None),
        ("Heuristic-StaticReroute", "statr", None),
        ("Core-Trained GNN", "gnn", core_agent),
        ("Distilled GNN + Rollout", "gnn_rollout", distill_agent),
    ]

    header = (
        f"{'Suite / Scenario':<31} | {'Policy':<23} | {'PWD':>10} | {'vs FCFS':>8} | {'vs Heur':>8} | {'vs StatR':>8} | "
        f"{'Exp p50/p90':>13} | {'Rert':>4} | {'Ovtk':>5} | {'SLy/Mrgy':>8} | {'Vetoe':>5} | {'Comp':>6} | {'S/C/H':>5} | {'Wall':>6}"
    )

    wins = 0
    total = 0

    if args.start_suite_b is None:
        print("\n=== SUITE A: 3 Uncapped Divisions (10 Held-Out Seeds 5000..5009, Normal + TSRs) ===", flush=True)
        print(header, flush=True)
        print("-" * len(header), flush=True)
        seeds_a = list(range(5000, 5010))
        for label, bin_path, frt in SUITE_A:
            rows = [
                (pname, run_eval(bin_path, frt, pkind, seeds_a, agent=ag, device=device))
                for pname, pkind, ag in policy_specs
            ]
            passed = print_block(label, rows)
            total += 1
            print("-" * len(header), flush=True)
            if not passed:
                print(
                    f"\n[FAIL-FAST] `{label}` failed strict < 0.00% vs all 3 baselines — stopping immediately.",
                    flush=True,
                )
                raise SystemExit(1)
            wins += 1
        print(f"\n[SUITE-A GATE PASSED] 3/3 Suite A divisions strictly beat all 3 baselines — proceeding to Suite B.", flush=True)
        b_start = 0
    else:
        b_start = max(0, args.start_suite_b)

    print("\n=== SUITE B: Strictly Held-Out 2,394 km Greater Kolkata Mega-Network (5 Seeds 6000..6004, +200 Freight) ===", flush=True)
    print(header, flush=True)
    print("-" * len(header), flush=True)
    seeds_b = list(range(6000, 6005))
    for label, regime, preset, disr in SUITE_B[b_start:]:
        rows = [
            (
                pname,
                run_eval(
                    MEGA_BIN,
                    200,
                    pkind,
                    seeds_b,
                    agent=ag,
                    device=device,
                    regime=regime,
                    stress_preset=preset,
                    enable_disruptions=disr,
                ),
            )
            for pname, pkind, ag in policy_specs
        ]
        passed = print_block(label, rows)
        total += 1
        print("-" * len(header), flush=True)
        if not passed:
            print(
                f"\n[FAIL-FAST] `{label}` failed strict < 0.00% vs all 3 baselines — stopping immediately.",
                flush=True,
            )
            raise SystemExit(2)
        wins += 1

    print(
        f"\n[GATE A] Distilled GNN + Rollout strictly beats ALL 3 baselines (FCFS, Heuristic-Priority, Heuristic-StaticReroute) "
        f"on {wins}/{total} evaluated benchmarks (100.0% comp, 0/0/0 S/C/H across every seed; total wall: {time.perf_counter() - t_all:.1f}s).",
        flush=True,
    )
    print(f"[GATE A] PASSED ({wins}/{total} strict wins).", flush=True)


if __name__ == "__main__":
    main()
