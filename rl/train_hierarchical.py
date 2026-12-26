#!/usr/bin/env python3
"""Train Two-Level Hierarchical GNN+RL (Coordinator + Local GNN) on Howrah Division."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

import ir_py
from hierarchical_model import HierarchicalDivisionAgent

ROOT = Path(__file__).resolve().parent.parent
DIV_BIN = str(ROOT / "data" / "corridors" / "howrah_division.bin")
DELAY_PROFILE = str(ROOT / "data" / "corridors" / "hwh_bwn_delay_profile.json")
LOCAL_PRETRAIN_CKPT = ROOT / "rl" / "checkpoints" / "best_ppo_gnn.pt"
HIER_CKPT_PATH = ROOT / "rl" / "checkpoints" / "best_hierarchical_gnn.pt"
STRESS_CKPT_PATH = ROOT / "rl" / "checkpoints" / "best_hierarchical_gnn_stress.pt"
METRICS_PATH = ROOT / "rl" / "runs" / "core_training_metrics.json"


@torch.no_grad()
def evaluate_agent_on_env(
    agent: HierarchicalDivisionAgent,
    device: torch.device,
    env: ir_py.IrDivisionVecEnv,
    seeds: list[int],
) -> dict:
    agent.eval()
    obs = env.reset(seeds=seeds)
    done = np.zeros(len(seeds), dtype=bool)
    summaries = [None] * len(seeds)

    while not done.all():
        acts_np = agent.act_batch(obs, device, deterministic=True)
        obs, _rew, term, _trunc, infos = env.step(acts_np)
        for i in range(len(seeds)):
            if term[i] and not done[i] and infos[i] is not None:
                done[i] = True
                summaries[i] = infos[i]

    return {
        "mean_pwd": float(np.mean([s["priority_weighted_delay_s"] for s in summaries])),
        "mean_exp_p50": float(np.mean([s["express_p50_delay_s"] for s in summaries])),
        "mean_exp_p90": float(np.mean([s["express_p90_delay_s"] for s in summaries])),
        "mean_reroutes": float(np.mean([s["dynamic_reroutes"] for s in summaries])),
        "mean_overtakes": float(np.mean([s["loop_overtakes"] for s in summaries])),
        "mean_comp": float(np.mean([s["completion_rate"] for s in summaries])),
        "total_spads": int(sum(s["spads"] for s in summaries)),
        "total_collisions": int(sum(s["collisions"] for s in summaries)),
    }


def train(args: argparse.Namespace) -> None:
    torch.set_num_threads(1)
    HIER_CKPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    agent = HierarchicalDivisionAgent(
        coord_dim=ir_py.F_COORD,
        node_dim=ir_py.F_NODE,
        focal_dim=ir_py.F_FOCAL,
    ).to(device)

    ckpt_out = STRESS_CKPT_PATH if args.stress_mix else HIER_CKPT_PATH

    # Transfer-initialize from hierarchical checkpoint in --stress-mix mode, else pretrained Level-2 Local GNN
    if args.stress_mix and HIER_CKPT_PATH.exists():
        p5_ckpt = torch.load(HIER_CKPT_PATH, map_location=device, weights_only=False)
        agent.load_state_dict_compat(p5_ckpt["agent_state_dict"])
        print(f"[Hier-RL] Loaded Core-Trained Hierarchical weights from {HIER_CKPT_PATH.name}")
    elif LOCAL_PRETRAIN_CKPT.exists():
        p4_ckpt = torch.load(LOCAL_PRETRAIN_CKPT, map_location=device, weights_only=False)
        agent.local_gnn.load_state_dict_compat(p4_ckpt["model_state_dict"])
        print(f"[Hier-RL] Loaded pretrained Level-2 Local GNN weights from {LOCAL_PRETRAIN_CKPT.name}")

    # 1-second warm-start for Level 1 Coordinator so ES starts in the non-congested basin
    rng_ws = np.random.default_rng(args.seed)
    ws_x = np.zeros((4096, ir_py.F_COORD), dtype=np.float32)
    ws_x[:, 0] = rng_ws.uniform(0.0, 1.5, 4096)   # chord_active
    ws_x[:, 1] = rng_ws.uniform(0.0, 1.2, 4096)   # chord_slow
    ws_x[:, 2] = rng_ws.uniform(0.2, 1.0, 4096)   # chord_spd
    ws_x[:, 3] = (rng_ws.random(4096) < 0.35).astype(np.float32)  # chord_outage
    ws_x[:, 4] = ws_x[:, 3] * (rng_ws.random(4096) < 0.5).astype(np.float32)  # chord_hard
    ws_x[:, 5] = ws_x[:, 3] * rng_ws.uniform(0.05, 1.8, 4096)  # chord_outage_rem_norm (/7200s)
    ws_x[:, 6] = np.where(ws_x[:, 3] > 0.5, rng_ws.uniform(0.15, 0.30, 4096), rng_ws.uniform(0.65, 1.0, 4096))  # min_mps_norm
    ws_x[:, 7] = rng_ws.uniform(0.0, 1.5, 4096)   # chord_merge_q
    ws_x[:, 8] = rng_ws.uniform(0.0, 1.5, 4096)   # main_active
    ws_x[:, 9] = rng_ws.uniform(0.0, 1.2, 4096)   # main_slow
    ws_x[:, 10] = rng_ws.uniform(0.2, 1.0, 4096)  # main_spd
    ws_x[:, 11] = (rng_ws.random(4096) < 0.25).astype(np.float32)  # main_outage
    ws_x[:, 12] = ws_x[:, 11] * (rng_ws.random(4096) < 0.5).astype(np.float32)
    ws_x[:, 13] = ws_x[:, 11] * rng_ws.uniform(0.05, 1.5, 4096)
    ws_x[:, 14] = np.where(ws_x[:, 11] > 0.5, rng_ws.uniform(0.15, 0.30, 4096), rng_ws.uniform(0.65, 1.0, 4096))
    ws_x[:, 15] = rng_ws.uniform(0.0, 1.5, 4096)
    ws_x[:, 16] = rng_ws.choice([0.15, 0.75, 1.0], 4096)
    ws_x[:, 17] = rng_ws.uniform(-0.2, 2.0, 4096)
    ws_x[:, 18] = rng_ws.choice([0.0, 1.0], 4096)
    ws_x[:, 19] = rng_ws.choice([0.0, 0.5, 1.0], 4096)
    if args.stress_mix:
        # Reroute to Main when Chord has a hard outage (>=25 min left) OR severe <=35 km/h TSR (>=35 min left)
        # and Main is free of hard outages.
        chord_hard_long = (ws_x[:, 4] > 0.5) & (ws_x[:, 5] > 0.20)
        chord_severe_tsr = (ws_x[:, 6] < 0.28) & (ws_x[:, 5] > 0.25)
        main_clear = (ws_x[:, 12] < 0.5) & (ws_x[:, 14] > 0.35)
        ws_y = ((chord_hard_long | chord_severe_tsr) & main_clear).astype(np.int64)
    else:
        is_frt = (ws_x[:, 16] < 0.25).astype(np.float32)
        base_main_pen = np.where(is_frt > 0.5, 0.85, 1.75)
        chord_cost = 2.5 * ws_x[:, 3] + 3.0 * ws_x[:, 4] + 0.6 * ws_x[:, 7] + 0.4 * ws_x[:, 6]
        main_cost = base_main_pen + 2.5 * ws_x[:, 11] + 3.0 * ws_x[:, 12] + 0.6 * ws_x[:, 15] + 0.4 * ws_x[:, 14]
        ws_y = (main_cost < chord_cost).astype(np.int64)
    tx = torch.as_tensor(ws_x, device=device)
    ty = torch.as_tensor(ws_y, device=device)
    tm = torch.ones((4096, 2), dtype=torch.bool, device=device)
    ws_opt = torch.optim.Adam(agent.coordinator.parameters(), lr=3e-3)
    for _ in range(30):
        logits, _ = agent.coordinator.forward(tx, tm)
        loss = torch.nn.functional.cross_entropy(logits, ty)
        ws_opt.zero_grad()
        loss.backward()
        ws_opt.step()
    print(f"[Hier-RL] Coordinator warm-start complete (reroute rate={ws_y.mean()*100:.1f}%)")

    n_envs = args.num_envs
    n_pairs = n_envs // 2
    assert n_pairs * 2 == n_envs

    env = ir_py.IrDivisionVecEnv(
        DIV_BIN,
        DELAY_PROFILE,
        num_envs=n_envs,
        regime="mixed",
        enable_freight=True,
        freight_per_day=60 if args.stress_mix else 40,
        enable_tsrs=True,
        enable_disruptions=True,
        base_seed=0,
        auto_reset=True,
        stress_preset="stress_mix" if args.stress_mix else None,
    )

    val_seeds = list(range(1000, 1006))
    if args.stress_mix:
        val_keys = ("chord_outage_3h", "chord_severe_tsr_4h", "fog_compound_stress")
        val_envs = {
            k: ir_py.IrDivisionVecEnv(
                DIV_BIN,
                DELAY_PROFILE,
                num_envs=len(val_seeds),
                regime="normal",
                enable_freight=True,
                freight_per_day=60,
                enable_tsrs=True,
                enable_disruptions=True,
                base_seed=val_seeds[0],
                auto_reset=True,
                stress_preset=k,
            )
            for k in val_keys
        }
    else:
        val_keys = ("normal", "monsoon", "fog")
        val_envs = {
            reg: ir_py.IrDivisionVecEnv(
                DIV_BIN,
                DELAY_PROFILE,
                num_envs=len(val_seeds),
                regime=reg,
                enable_freight=True,
                freight_per_day=40,
                enable_tsrs=True,
                enable_disruptions=True,
                base_seed=val_seeds[0],
                auto_reset=True,
            )
            for reg in val_keys
        }

    # Level 1 Coordinator parameters to optimize directly on exact 3-regime division PWD
    # via Antithetic Common-Random-Numbers ES (zero multi-train credit-assignment bias!)
    coord_params = list(agent.coordinator.actor_head.parameters())
    theta = torch.cat([p.data.view(-1) for p in coord_params]).clone()
    w_numel = coord_params[0].numel()
    w_shape = coord_params[0].shape
    b_shape = coord_params[1].shape

    def set_theta(vec: torch.Tensor) -> None:
        coord_params[0].data.copy_(vec[:w_numel].view(w_shape))
        coord_params[1].data.copy_(vec[w_numel:].view(b_shape))

    t_start = time.time()
    global_steps = 0
    history = []

    # Initial baseline validation (before Level 1 Coordinator training)
    val_init = {k: evaluate_agent_on_env(agent, device, val_envs[k], val_seeds) for k in val_keys}
    best_3reg = float(np.mean([v["mean_pwd"] for v in val_init.values()]))
    print(
        f"[Hier-RL] Init 3-scn val PWD={best_3reg:.0f} "
        f"({val_keys[0]}={val_init[val_keys[0]]['mean_pwd']:.0f} "
        f"{val_keys[1]}={val_init[val_keys[1]]['mean_pwd']:.0f} "
        f"{val_keys[2]}={val_init[val_keys[2]]['mean_pwd']:.0f}) | "
        f"reroutes={val_init[val_keys[0]]['mean_reroutes']:.1f}"
    )
    torch.save(
        {
            "agent_state_dict": agent.state_dict(),
            "val_metrics": val_init,
            "val_3reg_mean_pwd": best_3reg,
            "global_steps": 0,
        },
        ckpt_out,
    )

    rng = np.random.default_rng(args.seed)
    print(
        f"[Hier-RL] Training Level-1 Coordinator ({args.es_iters} antithetic CRN iterations, "
        f"n_pairs={n_pairs}, sigma={args.es_sigma}, lr={args.es_lr})..."
    )

    for it in range(1, args.es_iters + 1):
        eps = torch.randn((n_pairs, theta.numel()), device=device)
        thetas = torch.empty((n_envs, theta.numel()), device=device)
        for k in range(n_pairs):
            thetas[2 * k] = theta + args.es_sigma * eps[k]
            thetas[2 * k + 1] = theta - args.es_sigma * eps[k]
        w_batch = thetas[:, :w_numel].view(n_envs, w_shape[0], w_shape[1])
        b_batch = thetas[:, w_numel:].view(n_envs, b_shape[0])

        # Paired identical training seeds from 0..999 across mixed regimes + disruptions
        pair_seeds = [int(rng.integers(0, 1000)) for _ in range(n_pairs)]
        seeds = []
        for s in pair_seeds:
            seeds.extend([s, s])

        obs = env.reset(seeds=seeds)
        done = np.zeros(n_envs, dtype=bool)
        summaries = [None] * n_envs

        agent.eval()
        with torch.no_grad():
            while not done.all():
                levels = obs["decision_level"]
                acts = torch.zeros(n_envs, dtype=torch.long, device=device)

                is_coord = torch.as_tensor(levels == 1, dtype=torch.bool, device=device)
                if is_coord.any():
                    cf = torch.as_tensor(obs["coord_feats"], dtype=torch.float32, device=device)
                    cm = torch.as_tensor(obs["coord_mask"], dtype=torch.bool, device=device)
                    h = agent.coordinator.encode(cf)
                    hf = torch.cat([h, cf], dim=-1)
                    logits = torch.bmm(w_batch, hf.unsqueeze(-1)).squeeze(-1) + b_batch
                    masked = torch.where(cm, logits, torch.full_like(logits, -1e9))
                    acts[is_coord] = masked.argmax(dim=-1)[is_coord]

                is_local = ~is_coord
                if is_local.any():
                    nf = torch.as_tensor(obs["node_feats"], dtype=torch.float32, device=device)[is_local]
                    am = torch.as_tensor(obs["adj_mask"], dtype=torch.float32, device=device)[is_local]
                    ff = torch.as_tensor(obs["focal_feats"], dtype=torch.float32, device=device)[is_local]
                    mk = torch.as_tensor(obs["action_mask"], dtype=torch.bool, device=device)[is_local]
                    l_acts, _, _, _ = agent.local_gnn.get_action_and_value(
                        nf, am, ff, mk, deterministic=True
                    )
                    acts[is_local] = l_acts

                obs, _rew, term, _trunc, infos = env.step(acts.cpu().numpy().astype(np.int64))
                global_steps += int((~done).sum())
                for i in range(n_envs):
                    if term[i] and not done[i] and infos[i] is not None:
                        done[i] = True
                        summaries[i] = infos[i]

        diffs = torch.zeros(n_pairs, device=device)
        for k in range(n_pairs):
            sp = summaries[2 * k]
            sm = summaries[2 * k + 1]
            fp = -sp["priority_weighted_delay_s"] - 1_000_000.0 * max(0.0, 0.99 - sp["completion_rate"])
            fm = -sm["priority_weighted_delay_s"] - 1_000_000.0 * max(0.0, 0.99 - sm["completion_rate"])
            diffs[k] = fp - fm

        std = diffs.std()
        if std > 1e-6:
            norm_diffs = diffs / std
            grad = (norm_diffs.unsqueeze(-1) * eps).mean(dim=0) / args.es_sigma
            lr_now = args.es_lr * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * (it - 1) / max(1, args.es_iters - 1))))
            theta = theta + lr_now * grad
            set_theta(theta)

        if it % args.eval_every == 0 or it == args.es_iters:
            set_theta(theta)
            val_by_reg = {
                k: evaluate_agent_on_env(agent, device, val_envs[k], val_seeds)
                for k in val_keys
            }
            mean_3reg = float(np.mean([v["mean_pwd"] for v in val_by_reg.values()]))
            min_comp = float(min(v["mean_comp"] for v in val_by_reg.values()))
            elapsed = time.time() - t_start
            rec = {
                "iter": it,
                "global_steps": global_steps,
                "elapsed_s": round(elapsed, 2),
                "val_3scn_pwd": round(mean_3reg, 1),
                "val_min_comp": round(min_comp, 4),
            }
            history.append(rec)
            print(
                f"Iter {it:2d}/{args.es_iters} | steps={global_steps:7d} | {elapsed:5.0f}s | "
                f"3scn={mean_3reg:7.0f} ({val_keys[0]}={val_by_reg[val_keys[0]]['mean_pwd']:6.0f} "
                f"{val_keys[1]}={val_by_reg[val_keys[1]]['mean_pwd']:6.0f} "
                f"{val_keys[2]}={val_by_reg[val_keys[2]]['mean_pwd']:6.0f}) | "
                f"rerout={val_by_reg[val_keys[0]]['mean_reroutes']:4.1f} | comp={min_comp*100:.1f}%"
            )
            if mean_3reg < best_3reg and min_comp >= 0.985:
                best_3reg = mean_3reg
                torch.save(
                    {
                        "agent_state_dict": agent.state_dict(),
                        "val_metrics": val_by_reg,
                        "val_3reg_mean_pwd": best_3reg,
                        "global_steps": global_steps,
                    },
                    ckpt_out,
                )

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "device": str(device),
                "stress_mix": args.stress_mix,
                "total_steps": global_steps,
                "wall_time_s": round(time.time() - t_start, 2),
                "best_val_3reg_pwd": round(best_3reg, 1),
                "history": history,
            },
            f,
            indent=2,
        )
    print(f"[Hier-RL] Done in {time.time() - t_start:.1f}s | Best 3-scn val PWD={best_3reg:.1f} | Saved {ckpt_out}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--num-envs", type=int, default=16)
    p.add_argument("--es-iters", type=int, default=20)
    p.add_argument("--es-sigma", type=float, default=0.05)
    p.add_argument("--es-lr", type=float, default=0.008)
    p.add_argument("--eval-every", type=int, default=4)
    p.add_argument("--stress-mix", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    train(p.parse_args())


if __name__ == "__main__":
    main()
