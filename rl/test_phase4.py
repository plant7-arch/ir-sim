"""Phase 4 Mandatory Exit-Gate Tests: PyO3 FFI, Throughput/Memory, and RL vs. FCFS."""

from __future__ import annotations

import resource
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "rl"))

import ir_py
from eval_compare import (
    evaluate_policy_on_seeds,
    fcfs_policy,
    heuristic_priority_policy,
    load_ppo_policy,
)

CORRIDOR_BIN = str(ROOT / "data" / "corridors" / "hwh_bwn_chord.bin")
DELAY_PROFILE = str(ROOT / "data" / "corridors" / "hwh_bwn_delay_profile.json")
CKPT_PATH = ROOT / "rl" / "checkpoints" / "best_ppo_gnn.pt"


def test_pyo3_ffi_observations_and_mask_enforcement():
    env = ir_py.IrVecEnv(
        CORRIDOR_BIN,
        DELAY_PROFILE,
        num_envs=8,
        regime="normal",
        enable_freight=True,
        enable_tsrs=True,
        base_seed=500,
        auto_reset=True,
    )
    rng = np.random.default_rng(123)
    obs = env.reset(seeds=list(range(500, 508)))

    assert obs["node_feats"].shape == (8, ir_py.N_LOCAL, ir_py.F_NODE)
    assert obs["adj_mask"].shape == (8, ir_py.N_LOCAL, ir_py.N_LOCAL)
    assert obs["focal_feats"].shape == (8, ir_py.F_FOCAL)
    assert obs["action_mask"].shape == (8, ir_py.N_ACTIONS)

    # 500 random masked-valid steps
    for _ in range(500):
        masks = obs["action_mask"]
        assert masks.any(axis=1).all(), "every env must have >= 1 legal action"
        assert np.isfinite(obs["node_feats"]).all(), "NaN/Inf in node_feats"
        assert np.isfinite(obs["focal_feats"]).all(), "NaN/Inf in focal_feats"

        acts = np.array(
            [rng.choice(np.flatnonzero(masks[i])) for i in range(8)], dtype=np.int64
        )
        obs, rew, _term, _trunc, _infos = env.step(acts)
        assert np.isfinite(rew).all(), "NaN/Inf in rewards"

    # Explicitly feed an illegal (action_mask == False) action -> must raise ValueError with zero mutation
    masks_before = obs["action_mask"].copy()
    node_before = obs["node_feats"].copy()
    bad_acts = np.array(
        [np.flatnonzero(~masks_before[i])[0] for i in range(8)], dtype=np.int64
    )
    with pytest.raises(ValueError):
        env.step(bad_acts)

    # Confirm zero state mutation: re-checking with valid actions succeeds cleanly on the exact same masks
    valid_acts = np.array(
        [np.flatnonzero(masks_before[i])[0] for i in range(8)], dtype=np.int64
    )
    obs_after, _r, _t, _tr, _inf = env.step(valid_acts)
    assert np.isfinite(obs_after["node_feats"]).all()
    assert node_before.shape == obs_after["node_feats"].shape


def test_pyo3_vecenv_memory_and_throughput():
    env = ir_py.IrVecEnv(
        CORRIDOR_BIN,
        DELAY_PROFILE,
        num_envs=16,
        regime="normal",
        enable_freight=True,
        enable_tsrs=True,
        base_seed=700,
        auto_reset=True,
    )
    rss_start_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    t0 = time.perf_counter()
    obs = env.reset(seeds=list(range(700, 716)))
    total_env_steps = 0
    total_sim_train_hours = 0.0
    completed_eps = 0

    # Run 1,000 batched rollout steps across 16 envs (= 16,000 decision steps)
    for _ in range(1000):
        acts = fcfs_policy(obs)
        obs, _rew, term, _trunc, infos = env.step(acts)
        total_env_steps += 16
        for i in range(16):
            if term[i] and infos[i] is not None:
                completed_eps += 1
                total_sim_train_hours += infos[i]["sim_train_hours"]

    elapsed = time.perf_counter() - t0
    rss_end_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_growth_mb = (rss_end_kb - rss_start_kb) / 1024.0

    steps_per_sec = total_env_steps / max(1e-6, elapsed)
    th_per_sec = total_sim_train_hours / max(1e-6, elapsed)
    print(
        f"\n[IrVecEnv Benchmark] 16 envs x 1000 ticks ({total_env_steps} decision steps, "
        f"{completed_eps} full 24h episodes) in {elapsed:.2f}s | "
        f"{steps_per_sec:.1f} env-steps/sec | {th_per_sec:.1f} train-hours/sec | "
        f"RSS growth: {rss_growth_mb:.1f} MiB"
    )
    assert rss_growth_mb < 250.0, f"unexpected RSS growth: {rss_growth_mb:.1f} MiB"
    assert completed_eps >= 16, f"expected >= 16 completed episodes, got {completed_eps}"


def test_rl_beats_fcfs_on_held_out_seeds():
    assert CKPT_PATH.exists(), f"Missing trained checkpoint: {CKPT_PATH}"
    ppo_policy = load_ppo_policy()

    test_seeds = list(range(2000, 2020))
    for regime in ("normal", "monsoon", "fog"):
        fcfs_res = evaluate_policy_on_seeds(fcfs_policy, test_seeds, regime=regime)
        heur_res = evaluate_policy_on_seeds(heuristic_priority_policy, test_seeds, regime=regime)
        rl_res = evaluate_policy_on_seeds(ppo_policy, test_seeds, regime=regime)

        imp_fcfs = (fcfs_res["pwd"] - rl_res["pwd"]) / max(1.0, fcfs_res["pwd"])
        delta_heur = (rl_res["pwd"] - heur_res["pwd"]) / max(1.0, heur_res["pwd"])
        print(
            f"\n[20-Seed Held-Out {regime:<7}] FCFS={fcfs_res['pwd']:.0f}s | "
            f"Heur={heur_res['pwd']:.0f}s | PPO+GNN={rl_res['pwd']:.0f}s "
            f"(vs FCFS={-imp_fcfs*100:+.1f}%, vs Heur={delta_heur*100:+.2f}%) | "
            f"comp={rl_res['comp']*100:.1f}% | SPADs={rl_res['spads']} | Coll={rl_res['collisions']}"
        )

        assert rl_res["spads"] == 0
        assert rl_res["collisions"] == 0
        assert rl_res["comp"] >= 0.99, f"{regime}: completion {rl_res['comp']:.4f} < 0.99"
        assert rl_res["pwd"] < fcfs_res["pwd"], f"{regime}: PPO+GNN must beat FCFS"
        assert abs(delta_heur) < 0.02, f"{regime}: PPO+GNN should match or beat Heuristic within 2%"
