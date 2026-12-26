#!/usr/bin/env python3
"""
Multi-Division Head-to-Head Held-Out Benchmark (`FCFS` vs `Heuristic-Priority` vs `Multi-Div ES GNN` vs `Delay-Aware Factored GNN`).

Suite A: 3 Uncapped Divisions (ER Howrah, ER Sealdah, SER Kharagpur), 10 held-out seeds 5000..5009.
Suite B: Strictly Held-Out 2,393.71 km Greater Kolkata Mega-Network, 5 held-out seeds 6000..6004:
  - Normal + TSRs
  - DKAE Outage 3h
  - Winter Fog
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

import ir_py
from eval_division import div_fcfs_policy, div_heuristic_priority_policy
from factored_gnn import FactoredGnnPolicy
from hierarchical_model import HierarchicalDivisionAgent

ROOT = Path(__file__).resolve().parent.parent
DELAY_PROFILE = str(ROOT / "data" / "corridors" / "hwh_bwn_delay_profile.json")
MULTIDIV_CKPT = ROOT / "rl" / "checkpoints" / "best_multidiv_gnn.pt"
FACTORED_CKPT = ROOT / "rl" / "checkpoints" / "best_factored_gnn.pt"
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
]


def load_gnn_policy(ckpt_path: Path):
    device = torch.device("cpu")
    agent = HierarchicalDivisionAgent(
        coord_dim=ir_py.F_COORD,
        node_dim=ir_py.F_NODE,
        focal_dim=ir_py.F_FOCAL,
    ).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    agent.load_state_dict_compat(ckpt["agent_state_dict"])
    agent.eval()

    def policy_fn(obs: dict, active_mask: np.ndarray | None = None) -> np.ndarray:
        return agent.act_batch(obs, device, deterministic=True)

    return policy_fn


def load_factored_policy(ckpt_path: Path):
    device = torch.device("cpu")
    pol = FactoredGnnPolicy.from_checkpoint(ckpt_path, device=device)

    def policy_fn(obs: dict, active_mask: np.ndarray | None = None) -> np.ndarray:
        return pol.act_batch(obs, deterministic=True, active_mask=active_mask)

    return policy_fn


@torch.no_grad()
def run_eval(
    bin_path: str,
    freight_per_day: int,
    policy_fn,
    seeds: list[int],
    regime: str = "normal",
    stress_preset: str = "none",
    enable_disruptions: bool = False,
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
        auto_reset=False,
    )
    obs = env.reset(seeds=seeds)
    done = np.zeros(len(seeds), dtype=bool)
    summaries = [None] * len(seeds)
    sl_yields = np.zeros(len(seeds), dtype=np.int64)
    mrg_yields = np.zeros(len(seeds), dtype=np.int64)

    while not done.all():
        try:
            acts = policy_fn(obs, active_mask=~done)
        except TypeError:
            acts = policy_fn(obs)

        # Count actual SL yields (ctx > 0.75, act in {2, 4}) and Merge yields (0.25 <= ctx <= 0.75, act == 2)
        lv = obs["decision_level"]
        ff = obs["focal_feats"]
        for i in range(len(seeds)):
            if done[i] or lv[i] != 2:
                continue
            ctx = float(ff[i, 17])
            if ctx > 0.75 and acts[i] in (2, 4):
                sl_yields[i] += 1
            elif 0.25 <= ctx <= 0.75 and acts[i] == 2:
                mrg_yields[i] += 1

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
        "sl_token": float(np.mean([s["sl_token_decisions"] for s in summaries])),
        "merge": float(np.mean([s["merge_decisions"] for s in summaries])),
        "sl_yield": float(np.mean(sl_yields)),
        "mrg_yield": float(np.mean(mrg_yields)),
        "comp": float(np.mean([s["completion_rate"] for s in summaries])),
        "spads": int(sum(s["spads"] for s in summaries)),
        "collisions": int(sum(s["collisions"] for s in summaries)),
        "handoff_viol": int(sum(s["handoff_violations"] for s in summaries)),
    }


def print_block(title: str, rows: list[tuple[str, dict]]) -> None:
    r_fcfs = rows[0][1]
    r_heur = rows[1][1]
    r_prev = rows[2][1]
    for pname, r in rows:
        vs_f = (r["pwd"] - r_fcfs["pwd"]) / max(r_fcfs["pwd"], 1e-6) * 100.0
        vs_h = (r["pwd"] - r_heur["pwd"]) / max(r_heur["pwd"], 1e-6) * 100.0
        vs_prev = (r["pwd"] - r_prev["pwd"]) / max(r_prev["pwd"], 1e-6) * 100.0
        print(
            f"{title:<31} | {pname:<22} | {r['pwd']:9.0f}s | {vs_f:+7.2f}% | {vs_h:+7.2f}% | {vs_prev:+7.2f}% | "
            f"{r['exp_p50']:5.0f}s/{r['exp_p90']:5.0f}s | {r['emu_p50']:6.0f}s | {r['frt_p50']:6.0f}s | "
            f"{r['reroutes']:5.1f} | {r['overtakes']:6.1f} | {r['sl_yield']:4.0f}/{r['mrg_yield']:3.0f} | "
            f"{r['comp']*100:5.1f}% | {r['spads']}/{r['collisions']}/{r['handoff_viol']}"
        )
        assert r["spads"] == 0, f"{title} {pname} SPADs={r['spads']}"
        assert r["collisions"] == 0, f"{title} {pname} Collisions={r['collisions']}"
        assert r["handoff_viol"] == 0, f"{title} {pname} HandoffViol={r['handoff_viol']}"
        assert r["comp"] >= 0.9999, f"{title} {pname} Completion={r['comp']*100:.2f}% < 100.0%"


def main() -> None:
    torch.set_num_threads(1)
    multidiv_gnn = load_gnn_policy(MULTIDIV_CKPT)
    factored_gnn = load_factored_policy(FACTORED_CKPT)

    policies = [
        ("FCFS", div_fcfs_policy),
        ("Heuristic-Priority", div_heuristic_priority_policy),
        ("Multi-Div ES GNN", multidiv_gnn),
        ("Delay-Aware Factored GNN", factored_gnn),
    ]

    header = (
        f"{'Suite / Scenario':<31} | {'Policy':<22} | {'PWD':>10} | {'vs FCFS':>8} | {'vs Heur':>8} | {'vs Prev':>8} | "
        f"{'Exp p50/p90':>13} | {'EMU p50':>7} | {'Frt p50':>7} | {'Rert':>5} | {'Ovtk':>6} | {'SLy/Mrgy':>8} | {'Comp':>6} | {'S/C/H':>5}"
    )

    print("\n=== SUITE A: 3 Uncapped Divisions (10 Held-Out Seeds 5000..5009, Normal + TSRs) ===")
    print(header)
    print("-" * len(header))
    seeds_a = list(range(5000, 5010))
    for label, bin_path, frt in SUITE_A:
        rows = [(pname, run_eval(bin_path, frt, pfn, seeds_a)) for pname, pfn in policies]
        print_block(label, rows)
        print("-" * len(header))

    print("\n=== SUITE B: Strictly Held-Out 2,394 km Greater Kolkata Mega-Network (5 Seeds 6000..6004, +200 Freight) ===")
    print(header)
    print("-" * len(header))
    seeds_b = list(range(6000, 6005))
    for label, regime, preset, disr in SUITE_B:
        rows = [
            (pname, run_eval(MEGA_BIN, 200, pfn, seeds_b, regime=regime, stress_preset=preset, enable_disruptions=disr))
            for pname, pfn in policies
        ]
        print_block(label, rows)
        print("-" * len(header))

    print("\n[multidiv-eval] ALL Suite A & Suite B safety/completion assertions PASSED (100.0% completion, 0/0/0 S/C/H).")


if __name__ == "__main__":
    main()
