"""Mandatory Hierarchical RL Exit-Gate Tests on the Howrah Division."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "rl"))

import ir_py
from eval_division import (
    div_fcfs_policy,
    div_heuristic_priority_policy,
    div_heuristic_static_reroute_policy,
    evaluate_division_policy,
    load_hierarchical_policy,
)

DIV_BIN = str(ROOT / "data" / "corridors" / "howrah_division.bin")
DELAY_PROFILE = str(ROOT / "data" / "corridors" / "hwh_bwn_delay_profile.json")
HIER_CKPT = ROOT / "rl" / "checkpoints" / "best_hierarchical_gnn.pt"


def test_division_vecenv_ffi_and_mask():
    env = ir_py.IrDivisionVecEnv(
        DIV_BIN,
        DELAY_PROFILE,
        num_envs=8,
        regime="mixed",
        enable_freight=True,
        freight_per_day=40,
        enable_tsrs=True,
        enable_disruptions=True,
        base_seed=800,
        auto_reset=True,
    )
    rng = np.random.default_rng(99)
    obs = env.reset(seeds=list(range(800, 808)))

    assert obs["coord_feats"].shape == (8, ir_py.F_COORD)
    assert obs["coord_mask"].shape == (8, ir_py.N_COORD_ACTIONS)
    assert obs["node_feats"].shape == (8, ir_py.N_LOCAL, ir_py.F_NODE)
    assert obs["focal_feats"].shape == (8, ir_py.F_FOCAL)
    assert obs["action_mask"].shape == (8, ir_py.N_ACTIONS)

    t0 = time.perf_counter()
    coord_seen = 0
    local_seen = 0
    for _ in range(300):
        levels = obs["decision_level"]
        assert np.isfinite(obs["coord_feats"]).all()
        assert np.isfinite(obs["node_feats"]).all()
        assert np.isfinite(obs["focal_feats"]).all()

        acts = np.zeros(8, dtype=np.int64)
        for i in range(8):
            if levels[i] == 1:
                coord_seen += 1
                legal = np.flatnonzero(obs["coord_mask"][i])
            else:
                local_seen += 1
                legal = np.flatnonzero(obs["action_mask"][i])
            assert len(legal) >= 1
            acts[i] = int(rng.choice(legal))

        obs, rew, _term, _trunc, _infos = env.step(acts)
        assert np.isfinite(rew).all()

    elapsed = time.perf_counter() - t0
    print(
        f"\n[IrDivisionVecEnv FFI] 8 envs x 300 ticks (2400 steps: {coord_seen} coord, "
        f"{local_seen} local) in {elapsed:.2f}s | {2400/elapsed:.1f} env-steps/sec"
    )
    assert coord_seen > 0 and local_seen > 0

    # Illegal action must raise ValueError with zero state mutation
    levels = obs["decision_level"]
    bad_acts = np.full(8, 99, dtype=np.int64)
    with pytest.raises(ValueError):
        env.step(bad_acts)

    # Confirm valid step succeeds cleanly immediately after rejected illegal step
    valid_acts = np.array(
        [
            int(np.flatnonzero(obs["coord_mask"][i])[0])
            if levels[i] == 1
            else int(np.flatnonzero(obs["action_mask"][i])[0])
            for i in range(8)
        ],
        dtype=np.int64,
    )
    obs2, _, _, _, _ = env.step(valid_acts)
    assert np.isfinite(obs2["focal_feats"]).all()


def test_checkpoint_compat_loading_12_and_18_dim():
    """Gate: both legacy 12-dim and current 18-dim checkpoints load cleanly against F_FOCAL=18."""
    from hierarchical_model import HierarchicalDivisionAgent

    device = torch.device("cpu")
    _ = load_hierarchical_policy(device)
    ckpts = [
        ROOT / "rl" / "checkpoints" / "best_hierarchical_gnn.pt",
        ROOT / "rl" / "checkpoints" / "best_multidiv_gnn.pt",
    ]
    for ckpt_path in ckpts:
        if not ckpt_path.exists():
            continue
        agent = HierarchicalDivisionAgent(
            coord_dim=ir_py.F_COORD,
            node_dim=ir_py.F_NODE,
            focal_dim=ir_py.F_FOCAL,
        ).to(device)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        agent.load_state_dict_compat(ckpt["agent_state_dict"])
        agent.eval()
        nf = torch.zeros((2, ir_py.N_LOCAL, ir_py.F_NODE), dtype=torch.float32)
        adj = torch.eye(ir_py.N_LOCAL, dtype=torch.float32).unsqueeze(0).repeat(2, 1, 1)
        ff = torch.zeros((2, ir_py.F_FOCAL), dtype=torch.float32)
        mask = torch.ones((2, ir_py.N_ACTIONS), dtype=torch.bool)
        cf = torch.zeros((2, ir_py.F_COORD), dtype=torch.float32)
        cm = torch.ones((2, ir_py.N_COORD_ACTIONS), dtype=torch.bool)
        with torch.no_grad():
            l_logits, l_val = agent.local_gnn(nf, adj, ff, mask)
            c_logits, c_val = agent.coordinator(cf, cm)
        assert l_logits.shape == (2, ir_py.N_ACTIONS) and torch.isfinite(l_logits).all()
        assert l_val.shape == (2,) and torch.isfinite(l_val).all()
        assert c_logits.shape == (2, ir_py.N_COORD_ACTIONS) and torch.isfinite(c_logits).all()
        assert c_val.shape == (2,) and torch.isfinite(c_val).all()


def test_hierarchical_rl_beats_heuristic_on_division():
    assert HIER_CKPT.exists(), f"Missing trained hierarchical checkpoint: {HIER_CKPT}"
    hier_policy = load_hierarchical_policy()
    test_seeds = list(range(3000, 3020))

    fcfs_pwds, heur_pwds, hier_pwds = [], [], []
    for regime in ("normal", "monsoon", "fog"):
        r_fcfs = evaluate_division_policy(div_fcfs_policy, test_seeds, regime)
        r_heur = evaluate_division_policy(div_heuristic_priority_policy, test_seeds, regime)
        r_stat = evaluate_division_policy(div_heuristic_static_reroute_policy, test_seeds, regime)
        r_hier = evaluate_division_policy(hier_policy, test_seeds, regime)

        fcfs_pwds.append(r_fcfs["pwd"])
        heur_pwds.append(r_heur["pwd"])
        hier_pwds.append(r_hier["pwd"])

        d_fcfs = (r_hier["pwd"] - r_fcfs["pwd"]) / max(1.0, r_fcfs["pwd"]) * 100.0
        d_heur = (r_hier["pwd"] - r_heur["pwd"]) / max(1.0, r_heur["pwd"]) * 100.0
        d_stat = (r_hier["pwd"] - r_stat["pwd"]) / max(1.0, r_stat["pwd"]) * 100.0
        print(
            f"\n[Division 20-Seed {regime:<7}] FCFS={r_fcfs['pwd']:.0f}s | Heur={r_heur['pwd']:.0f}s | "
            f"StaticReroute={r_stat['pwd']:.0f}s | Hier-GNN+RL={r_hier['pwd']:.0f}s "
            f"(vs FCFS={d_fcfs:+.1f}%, vs Heur={d_heur:+.2f}%, vs Static={d_stat:+.2f}%) | "
            f"reroutes={r_hier['reroutes']:.1f} | comp={r_hier['comp']*100:.1f}% | "
            f"SPAD={r_hier['spads']} Coll={r_hier['collisions']}"
        )

        assert r_hier["spads"] == 0
        assert r_hier["collisions"] == 0
        assert r_hier["handoff_viol"] == 0
        assert r_hier["comp"] >= 0.98
        assert r_hier["pwd"] < r_fcfs["pwd"], f"{regime}: Hierarchical RL must beat FCFS"

    assert float(np.mean(hier_pwds)) < float(np.mean(heur_pwds)), (
        "Hierarchical GNN+RL must achieve strictly lower mean 3-regime PWD than Heuristic-Priority"
    )
