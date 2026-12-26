#!/usr/bin/env python3
"""Evaluate FCFS vs. Heuristic Priority vs. Trained Masked-PPO + Local GNN on 20 held-out seeds."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

import ir_py
from model import LocalGnnActorCritic

ROOT = Path(__file__).resolve().parent.parent
CORRIDOR_BIN = str(ROOT / "data" / "corridors" / "hwh_bwn_chord.bin")
DELAY_PROFILE = str(ROOT / "data" / "corridors" / "hwh_bwn_delay_profile.json")
CKPT_PATH = ROOT / "rl" / "checkpoints" / "best_ppo_gnn.pt"
VIEWER_DATA_DIR = ROOT / "viewer" / "data"


def fcfs_policy(obs: dict) -> np.ndarray:
    """Pure FCFS baseline: always clear RouteMain / ReleaseLoop immediately, never proactively diverts/holds."""
    masks = obs["action_mask"]
    n = masks.shape[0]
    acts = np.zeros(n, dtype=np.int64)
    for i in range(n):
        m = masks[i]
        if m[0]:
            acts[i] = 0  # RouteMain
        elif m[3]:
            acts[i] = 3  # ReleaseLoop
        elif m[1]:
            acts[i] = 1  # RouteLoop (fallback if Main occupied)
        elif m[4]:
            acts[i] = 4  # HoldInLoop
        else:
            acts[i] = 2  # HoldAtHome
    return acts


def heuristic_priority_policy(obs: dict) -> np.ndarray:
    """Rule-based priority baseline matching the simulator overtaking heuristic."""
    masks = obs["action_mask"]
    ff = obs["focal_feats"]
    n = masks.shape[0]
    acts = np.zeros(n, dtype=np.int64)
    for i in range(n):
        m = masks[i]
        prio = ff[i, 0]
        gap_norm = ff[i, 3]
        faster_prio = ff[i, 4]
        hold_norm = ff[i, 6]
        faster_close = faster_prio > prio + 0.05 and gap_norm < 0.45

        if m[0] or m[1]:
            if faster_close and m[1]:
                acts[i] = 1  # Divert to Loop
            elif m[0]:
                acts[i] = 0  # RouteMain
            elif m[1]:
                acts[i] = 1
            else:
                acts[i] = 2
        else:
            if faster_prio > prio + 0.05 and gap_norm < 0.25 and hold_norm < 0.6 and m[4]:
                acts[i] = 4  # HoldInLoop while faster train passes
            elif m[3]:
                acts[i] = 3  # ReleaseLoop
            else:
                acts[i] = 4
    return acts


@torch.no_grad()
def evaluate_policy_on_seeds(
    policy_fn,
    seeds: list[int],
    regime: str,
) -> dict:
    env = ir_py.IrVecEnv(
        CORRIDOR_BIN,
        DELAY_PROFILE,
        num_envs=len(seeds),
        regime=regime,
        enable_freight=True,
        enable_tsrs=True,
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
        "emu_p90": float(np.mean([s["emu_p90_delay_s"] for s in summaries])),
        "frt_done": float(np.mean([s["freight_completed"] for s in summaries])),
        "frt_sch": float(np.mean([s["freight_scheduled"] for s in summaries])),
        "overtakes": float(np.mean([s["loop_overtakes"] for s in summaries])),
        "comp": float(np.mean([s["completion_rate"] for s in summaries])),
        "spads": int(sum(s["spads"] for s in summaries)),
        "collisions": int(sum(s["collisions"] for s in summaries)),
    }


@torch.no_grad()
def export_policy_trace(
    policy_fn,
    seed: int,
    regime: str,
    out_path: str,
    trace_label: str,
) -> None:
    env = ir_py.IrVecEnv(
        CORRIDOR_BIN,
        DELAY_PROFILE,
        num_envs=1,
        regime=regime,
        enable_freight=True,
        enable_tsrs=True,
        base_seed=seed,
        auto_reset=False,
    )
    obs = env.reset(seeds=[seed], record_trace_env0=True, trace_label=trace_label)
    while True:
        acts = policy_fn(obs)
        obs, _rew, term, _trunc, _infos = env.step(acts)
        if term[0]:
            break
    env.export_episode_trace(0, out_path)
    size_mb = Path(out_path).stat().st_size / (1024 * 1024)
    print(f"[eval] Exported trace -> {out_path} ({size_mb:.2f} MiB)")


def load_ppo_policy(device: torch.device | None = None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LocalGnnActorCritic(
        node_dim=ir_py.F_NODE,
        focal_dim=ir_py.F_FOCAL,
        action_dim=ir_py.N_ACTIONS,
    ).to(device)
    ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
    model.load_state_dict_compat(ckpt["model_state_dict"])
    model.eval()

    @torch.no_grad()
    def ppo_policy(obs: dict) -> np.ndarray:
        nf = torch.as_tensor(obs["node_feats"], dtype=torch.float32, device=device)
        am = torch.as_tensor(obs["adj_mask"], dtype=torch.float32, device=device)
        ff = torch.as_tensor(obs["focal_feats"], dtype=torch.float32, device=device)
        mk = torch.as_tensor(obs["action_mask"], dtype=torch.bool, device=device)
        acts, _, _, _ = model.get_action_and_value(nf, am, ff, mk, deterministic=True)
        return acts.cpu().numpy().astype(np.int64)

    return ppo_policy


def main() -> None:
    ppo_policy = load_ppo_policy()

    test_seeds = list(range(2000, 2020))
    print("\n=== 20-Seed Held-Out Evaluation (Seeds 2000..2019, +20 Freight + TSRs) ===")
    header = (
        f"{'Regime':<10} | {'Policy':<18} | {'PrioW-Delay':>11} | {'vs Heur':>8} | "
        f"{'Exp p50/p90':>13} | {'EMU p50/p90':>13} | {'Frt':>7} | {'Ovtk':>5} | {'Comp':>6} | {'SPAD/Col':>8}"
    )
    print(header)
    print("-" * len(header))

    for regime in ("normal", "monsoon", "fog"):
        res_fcfs = evaluate_policy_on_seeds(fcfs_policy, test_seeds, regime)
        res_heur = evaluate_policy_on_seeds(heuristic_priority_policy, test_seeds, regime)
        res_ppo = evaluate_policy_on_seeds(ppo_policy, test_seeds, regime)

        for pname, r in [
            ("FCFS", res_fcfs),
            ("Heuristic-Priority", res_heur),
            ("Masked-PPO+GNN", res_ppo),
        ]:
            delta_heur = (r["pwd"] - res_heur["pwd"]) / max(1.0, res_heur["pwd"]) * 100.0
            delta_str = f"{delta_heur:+6.2f}%" if pname != "Heuristic-Priority" else "   base"
            print(
                f"{regime:<10} | {pname:<18} | {r['pwd']:10.0f}s | {delta_str:>8} | "
                f"{r['exp_p50']:5.0f}s/{r['exp_p90']:5.0f}s | "
                f"{r['emu_p50']:5.0f}s/{r['emu_p90']:5.0f}s | "
                f"{r['frt_done']:3.1f}/{r['frt_sch']:2.0f} | "
                f"{r['overtakes']:5.1f} | {r['comp']*100:5.1f}% | "
                f"{r['spads']:3d}/{r['collisions']:<3d}"
            )

    VIEWER_DATA_DIR.mkdir(parents=True, exist_ok=True)
    export_policy_trace(
        fcfs_policy,
        seed=2000,
        regime="normal",
        out_path=str(VIEWER_DATA_DIR / "hwh_bwn_24h_fcfs_seed2000.json"),
        trace_label="FCFS",
    )
    export_policy_trace(
        heuristic_priority_policy,
        seed=2000,
        regime="normal",
        out_path=str(VIEWER_DATA_DIR / "hwh_bwn_24h_heuristic_seed2000.json"),
        trace_label="Heuristic-Priority",
    )
    export_policy_trace(
        ppo_policy,
        seed=2000,
        regime="normal",
        out_path=str(VIEWER_DATA_DIR / "hwh_bwn_24h_rl_seed2000.json"),
        trace_label="Masked-PPO+GNN",
    )
    export_policy_trace(
        ppo_policy,
        seed=2000,
        regime="fog",
        out_path=str(VIEWER_DATA_DIR / "hwh_bwn_24h_rl_fog_seed2000.json"),
        trace_label="Masked-PPO+GNN",
    )


if __name__ == "__main__":
    main()
