#!/usr/bin/env python3
"""Train Masked PPO + Local GNN on HWH-BWN Chord via GIL-free Rayon IrVecEnv."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import ir_py
from eval_compare import heuristic_priority_policy
from model import LocalGnnActorCritic

ROOT = Path(__file__).resolve().parent.parent
CORRIDOR_BIN = str(ROOT / "data" / "corridors" / "hwh_bwn_chord.bin")
DELAY_PROFILE = str(ROOT / "data" / "corridors" / "hwh_bwn_delay_profile.json")
CKPT_PATH = ROOT / "rl" / "checkpoints" / "best_ppo_gnn.pt"
METRICS_PATH = ROOT / "rl" / "runs" / "training_metrics.json"


def obs_to_tensors(obs: dict, device: torch.device) -> tuple[torch.Tensor, ...]:
    return (
        torch.as_tensor(obs["node_feats"], dtype=torch.float32, device=device),
        torch.as_tensor(obs["adj_mask"], dtype=torch.float32, device=device),
        torch.as_tensor(obs["focal_feats"], dtype=torch.float32, device=device),
        torch.as_tensor(obs["action_mask"], dtype=torch.bool, device=device),
    )


@torch.no_grad()
def evaluate_on_env(
    model: LocalGnnActorCritic,
    device: torch.device,
    env: ir_py.IrVecEnv,
    seeds: list[int],
) -> dict:
    model.eval()
    obs = env.reset(seeds=seeds)
    done = np.zeros(len(seeds), dtype=bool)
    summaries = [None] * len(seeds)

    while not done.all():
        nf, am, ff, mk = obs_to_tensors(obs, device)
        acts, _, _, _ = model.get_action_and_value(nf, am, ff, mk, deterministic=True)
        acts_np = acts.cpu().numpy().astype(np.int64)
        obs, _rew, term, _trunc, infos = env.step(acts_np)
        for i in range(len(seeds)):
            if term[i] and not done[i] and infos[i] is not None:
                done[i] = True
                summaries[i] = infos[i]

    model.train()
    return {
        "mean_pwd": float(np.mean([s["priority_weighted_delay_s"] for s in summaries])),
        "mean_exp_p50": float(np.mean([s["express_p50_delay_s"] for s in summaries])),
        "mean_exp_p90": float(np.mean([s["express_p90_delay_s"] for s in summaries])),
        "mean_comp": float(np.mean([s["completion_rate"] for s in summaries])),
        "mean_overtakes": float(np.mean([s["loop_overtakes"] for s in summaries])),
        "total_spads": int(sum(s["spads"] for s in summaries)),
        "total_collisions": int(sum(s["collisions"] for s in summaries)),
    }


def es_finetune_actor_head(
    model: LocalGnnActorCritic,
    device: torch.device,
    env: ir_py.IrVecEnv,
    val_envs: dict[str, ir_py.IrVecEnv],
    val_seeds: list[int],
    best_mean_3reg_pwd: float,
    iters: int,
    sigma: float,
    es_lr: float,
    t_start: float,
    global_step: int,
    history: list[dict],
) -> tuple[float, int]:
    """Antithetic Common-Random-Numbers ES fine-tuning of actor_head on exact 3-regime PWD."""
    n_envs = env.num_envs
    n_pairs = n_envs // 2
    assert n_pairs * 2 == n_envs, "num_envs must be even for antithetic ES"

    # Flatten actor_head parameters (weight + bias)
    params = list(model.actor_head.parameters())
    theta = torch.cat([p.data.view(-1) for p in params]).clone()
    w_numel = params[0].numel()
    w_shape = params[0].shape
    b_shape = params[1].shape

    def set_theta(vec: torch.Tensor) -> None:
        params[0].data.copy_(vec[:w_numel].view(w_shape))
        params[1].data.copy_(vec[w_numel:].view(b_shape))

    rng = np.random.default_rng(12345)
    print(f"[ES-Finetune] Starting {iters} antithetic CRN iterations (n_pairs={n_pairs}, sigma={sigma}, lr={es_lr})")

    for it in range(1, iters + 1):
        eps = torch.randn((n_pairs, theta.numel()), device=device)
        # Build paired weight matrices for batched forward pass: [2*n_pairs, out, in] and [2*n_pairs, out]
        thetas = torch.empty((n_envs, theta.numel()), device=device)
        for k in range(n_pairs):
            thetas[2 * k] = theta + sigma * eps[k]
            thetas[2 * k + 1] = theta - sigma * eps[k]
        w_batch = thetas[:, :w_numel].view(n_envs, w_shape[0], w_shape[1])
        b_batch = thetas[:, w_numel:].view(n_envs, b_shape[0])

        # Common random numbers: each pair shares an identical training seed from 0..999
        pair_seeds = [int(rng.integers(0, 1000)) for _ in range(n_pairs)]
        seeds = []
        for s in pair_seeds:
            seeds.extend([s, s])

        obs = env.reset(seeds=seeds)
        done = np.zeros(n_envs, dtype=bool)
        summaries = [None] * n_envs

        model.eval()
        with torch.no_grad():
            while not done.all():
                nf, am, ff, mk = obs_to_tensors(obs, device)
                z = model.encode(nf, am, ff)
                zf = torch.cat([z, ff], dim=-1)  # [B, D]
                logits = torch.bmm(w_batch, zf.unsqueeze(-1)).squeeze(-1) + b_batch
                masked_logits = torch.where(mk, logits, torch.full_like(logits, -1e9))
                acts_np = masked_logits.argmax(dim=-1).cpu().numpy().astype(np.int64)
                obs, _rew, term, _trunc, infos = env.step(acts_np)
                global_step += int((~done).sum())
                for i in range(n_envs):
                    if term[i] and not done[i] and infos[i] is not None:
                        done[i] = True
                        summaries[i] = infos[i]

        diffs = torch.zeros(n_pairs, device=device)
        for k in range(n_pairs):
            sp = summaries[2 * k]
            sm = summaries[2 * k + 1]
            # Higher score = lower PWD and 100% completion
            fp = -sp["priority_weighted_delay_s"] - 500_000.0 * max(0.0, 0.995 - sp["completion_rate"])
            fm = -sm["priority_weighted_delay_s"] - 500_000.0 * max(0.0, 0.995 - sm["completion_rate"])
            diffs[k] = fp - fm

        std = diffs.std()
        if std > 1e-6:
            norm_diffs = diffs / std
            grad = (norm_diffs.unsqueeze(-1) * eps).mean(dim=0) / sigma
            lr_now = es_lr * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * (it - 1) / max(1, iters - 1))))
            theta = theta + lr_now * grad
            set_theta(theta)

        if it % 4 == 0 or it == iters:
            set_theta(theta)
            val_by_reg = {
                reg: evaluate_on_env(model, device, val_envs[reg], val_seeds)
                for reg in ("normal", "monsoon", "fog")
            }
            mean_3reg_pwd = float(np.mean([v["mean_pwd"] for v in val_by_reg.values()]))
            min_comp = float(min(v["mean_comp"] for v in val_by_reg.values()))
            elapsed = time.time() - t_start
            rec = {
                "es_iter": it,
                "global_step": global_step,
                "elapsed_s": round(elapsed, 2),
                "val_3reg_mean_pwd": round(mean_3reg_pwd, 1),
                "val_normal_pwd": round(val_by_reg["normal"]["mean_pwd"], 1),
                "val_monsoon_pwd": round(val_by_reg["monsoon"]["mean_pwd"], 1),
                "val_fog_pwd": round(val_by_reg["fog"]["mean_pwd"], 1),
                "val_normal_ovtk": round(val_by_reg["normal"]["mean_overtakes"], 1),
                "val_min_comp": round(min_comp, 4),
            }
            history.append(rec)
            print(
                f"ES {it:2d}/{iters} | step={global_step:6d} | 3reg={mean_3reg_pwd:7.0f} "
                f"(N={val_by_reg['normal']['mean_pwd']:6.0f} M={val_by_reg['monsoon']['mean_pwd']:6.0f} "
                f"F={val_by_reg['fog']['mean_pwd']:6.0f}) | ovtk={val_by_reg['normal']['mean_overtakes']:4.1f} | "
                f"comp={min_comp*100:.1f}%"
            )
            if mean_3reg_pwd < best_mean_3reg_pwd and min_comp >= 0.99:
                best_mean_3reg_pwd = mean_3reg_pwd
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "focal_dim": ir_py.F_FOCAL,
                        "val_metrics": val_by_reg,
                        "val_3reg_mean_pwd": mean_3reg_pwd,
                        "global_step": global_step,
                    },
                    CKPT_PATH,
                )

    return best_mean_3reg_pwd, global_step


def train(args: argparse.Namespace) -> None:
    CKPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print(
        f"[PPO-GNN 4.1] Device: {device} | regime={args.regime} | num_envs={args.num_envs} | "
        f"total_steps={args.total_steps} | gamma={args.gamma} | gae={args.gae_lambda}"
    )
    env = ir_py.IrVecEnv(
        CORRIDOR_BIN,
        DELAY_PROFILE,
        num_envs=args.num_envs,
        regime=args.regime,
        enable_freight=True,
        enable_tsrs=True,
        base_seed=0,
        auto_reset=True,
    )

    # Pre-allocate reusable 3-regime validation envs (held-out seeds 1000..1009)
    val_seeds = list(range(1000, 1010))
    val_envs = {
        reg: ir_py.IrVecEnv(
            CORRIDOR_BIN,
            DELAY_PROFILE,
            num_envs=len(val_seeds),
            regime=reg,
            enable_freight=True,
            enable_tsrs=True,
            base_seed=val_seeds[0],
            auto_reset=True,
        )
        for reg in ("normal", "monsoon", "fog")
    }

    n_envs = args.num_envs
    rollout_len = args.rollout_len
    batch_size = n_envs * rollout_len
    minibatch_size = args.minibatch_size
    num_updates = args.total_steps // batch_size

    model = LocalGnnActorCritic(
        node_dim=ir_py.F_NODE,
        focal_dim=ir_py.F_FOCAL,
        action_dim=ir_py.N_ACTIONS,
    ).to(device)

    best_mean_3reg_pwd = float("inf")
    if args.resume and CKPT_PATH.exists():
        ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
        model.load_state_dict_compat(ckpt["model_state_dict"])
        best_mean_3reg_pwd = float(ckpt.get("val_3reg_mean_pwd", float("inf")))
        print(f"[PPO-GNN 4.1] Resumed from {CKPT_PATH} (best_3reg_val={best_mean_3reg_pwd:.1f})")

    # Brief Behavior Cloning warm-start from Heuristic-Priority so PPO starts in the
    # safe 100%-completion overtaking basin before optimizing exact 3-regime PWD.
    if args.bc_steps > 0:
        t_bc = time.time()
        bc_obs_n, bc_obs_a, bc_obs_f, bc_obs_m, bc_acts = [], [], [], [], []
        obs_bc = env.reset(seeds=list(range(n_envs)))
        for _ in range(args.bc_steps // n_envs):
            h_acts = heuristic_priority_policy(obs_bc)
            bc_obs_n.append(obs_bc["node_feats"].copy())
            bc_obs_a.append(obs_bc["adj_mask"].copy())
            bc_obs_f.append(obs_bc["focal_feats"].copy())
            bc_obs_m.append(obs_bc["action_mask"].copy())
            bc_acts.append(h_acts.copy())
            obs_bc, _, _, _, _ = env.step(h_acts)
        tn = torch.as_tensor(np.concatenate(bc_obs_n, axis=0), dtype=torch.float32, device=device)
        ta = torch.as_tensor(np.concatenate(bc_obs_a, axis=0), dtype=torch.float32, device=device)
        tf = torch.as_tensor(np.concatenate(bc_obs_f, axis=0), dtype=torch.float32, device=device)
        tm = torch.as_tensor(np.concatenate(bc_obs_m, axis=0), dtype=torch.bool, device=device)
        ty = torch.as_tensor(np.concatenate(bc_acts, axis=0), dtype=torch.long, device=device)
        bc_opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        model.train()
        n_bc = tn.shape[0]
        for _ in range(5):
            perm = torch.randperm(n_bc, device=device)
            for s in range(0, n_bc, 256):
                mb = perm[s : s + 256]
                logits, _ = model.forward(tn[mb], ta[mb], tf[mb], tm[mb])
                loss = nn.functional.cross_entropy(logits, ty[mb])
                bc_opt.zero_grad()
                loss.backward()
                bc_opt.step()
        with torch.no_grad():
            logits, _ = model.forward(tn, ta, tf, tm)
            acc = (logits.argmax(dim=-1) == ty).float().mean().item()
        print(f"[PPO-GNN 4.1] BC warm-start ({n_bc} samples) in {time.time() - t_bc:.1f}s | acc={acc*100:.1f}%")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)

    buf_node = torch.zeros((rollout_len, n_envs, ir_py.N_LOCAL, ir_py.F_NODE), dtype=torch.float32, device=device)
    buf_adj = torch.zeros((rollout_len, n_envs, ir_py.N_LOCAL, ir_py.N_LOCAL), dtype=torch.float32, device=device)
    buf_focal = torch.zeros((rollout_len, n_envs, ir_py.F_FOCAL), dtype=torch.float32, device=device)
    buf_mask = torch.zeros((rollout_len, n_envs, ir_py.N_ACTIONS), dtype=torch.bool, device=device)
    buf_act = torch.zeros((rollout_len, n_envs), dtype=torch.long, device=device)
    buf_logp = torch.zeros((rollout_len, n_envs), dtype=torch.float32, device=device)
    buf_rew = torch.zeros((rollout_len, n_envs), dtype=torch.float32, device=device)
    buf_done = torch.zeros((rollout_len, n_envs), dtype=torch.float32, device=device)
    buf_val = torch.zeros((rollout_len, n_envs), dtype=torch.float32, device=device)

    obs = env.reset(seeds=list(range(n_envs)))
    next_done = torch.zeros(n_envs, dtype=torch.float32, device=device)

    history = []
    ep_pwds = []
    t_start = time.time()
    global_step = 0

    for update in range(1, num_updates + 1):
        frac = (update - 1) / max(1, num_updates - 1)
        # Cosine LR decay: lr -> lr * 0.1 (3e-4 -> 3e-5)
        lr_now = args.lr_end + (args.lr - args.lr_end) * 0.5 * (1.0 + math.cos(math.pi * frac))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now
        # Linear entropy annealing: 0.015 -> 0.003
        ent_coef_now = args.ent_coef_start + (args.ent_coef_end - args.ent_coef_start) * frac

        model.eval()
        for step in range(rollout_len):
            global_step += n_envs
            nf, am, ff, mk = obs_to_tensors(obs, device)
            buf_node[step] = nf
            buf_adj[step] = am
            buf_focal[step] = ff
            buf_mask[step] = mk
            buf_done[step] = next_done

            with torch.no_grad():
                act, logp, _ent, val = model.get_action_and_value(nf, am, ff, mk)
            buf_act[step] = act
            buf_logp[step] = logp
            buf_val[step] = val

            obs, rew, term, trunc, infos = env.step(act.cpu().numpy().astype(np.int64))
            buf_rew[step] = torch.as_tensor(rew, dtype=torch.float32, device=device)
            next_done = torch.as_tensor(term | trunc, dtype=torch.float32, device=device)

            for info in infos:
                if info is not None:
                    ep_pwds.append(info["priority_weighted_delay_s"])

        with torch.no_grad():
            nf, am, ff, mk = obs_to_tensors(obs, device)
            _, next_val = model.forward(nf, am, ff, mk)
            advantages = torch.zeros_like(buf_rew)
            last_gae = torch.zeros(n_envs, dtype=torch.float32, device=device)
            for t in reversed(range(rollout_len)):
                if t == rollout_len - 1:
                    next_nonterm = 1.0 - next_done
                    next_v = next_val
                else:
                    next_nonterm = 1.0 - buf_done[t + 1]
                    next_v = buf_val[t + 1]
                delta = buf_rew[t] + args.gamma * next_v * next_nonterm - buf_val[t]
                last_gae = delta + args.gamma * args.gae_lambda * next_nonterm * last_gae
                advantages[t] = last_gae
            returns = advantages + buf_val

        b_node = buf_node.reshape(batch_size, ir_py.N_LOCAL, ir_py.F_NODE)
        b_adj = buf_adj.reshape(batch_size, ir_py.N_LOCAL, ir_py.N_LOCAL)
        b_focal = buf_focal.reshape(batch_size, ir_py.F_FOCAL)
        b_mask = buf_mask.reshape(batch_size, ir_py.N_ACTIONS)
        b_act = buf_act.reshape(batch_size)
        b_logp = buf_logp.reshape(batch_size)
        b_adv = advantages.reshape(batch_size)
        b_ret = returns.reshape(batch_size)

        model.train()
        approx_kl = 0.0
        for _epoch in range(args.update_epochs):
            perm = torch.randperm(batch_size, device=device)
            for start in range(0, batch_size, minibatch_size):
                mb = perm[start : start + minibatch_size]
                _, new_logp, entropy, new_val = model.get_action_and_value(
                    b_node[mb], b_adj[mb], b_focal[mb], b_mask[mb], action=b_act[mb]
                )
                logratio = new_logp - b_logp[mb]
                ratio = logratio.exp()
                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - logratio).mean().item()

                mb_adv = b_adv[mb]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()
                v_loss = 0.5 * ((new_val - b_ret[mb]) ** 2).mean()
                ent_loss = entropy.mean()
                if update <= args.critic_warmup:
                    loss = args.vf_coef * v_loss
                else:
                    loss = pg_loss - ent_coef_now * ent_loss + args.vf_coef * v_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()

            if update > args.critic_warmup and approx_kl > args.target_kl:
                break

        mean_rew = float(buf_rew.mean().item())
        if update == 1 or update % args.eval_every == 0 or update == num_updates:
            val_by_reg = {
                reg: evaluate_on_env(model, device, val_envs[reg], val_seeds)
                for reg in ("normal", "monsoon", "fog")
            }
            mean_3reg_pwd = float(np.mean([v["mean_pwd"] for v in val_by_reg.values()]))
            min_comp = float(min(v["mean_comp"] for v in val_by_reg.values()))
            elapsed = time.time() - t_start
            sps = global_step / max(1e-6, elapsed)
            rec = {
                "update": update,
                "global_step": global_step,
                "elapsed_s": round(elapsed, 2),
                "sps": round(sps, 1),
                "lr": round(lr_now, 6),
                "ent_coef": round(ent_coef_now, 5),
                "mean_step_reward": round(mean_rew, 4),
                "val_3reg_mean_pwd": round(mean_3reg_pwd, 1),
                "val_normal_pwd": round(val_by_reg["normal"]["mean_pwd"], 1),
                "val_monsoon_pwd": round(val_by_reg["monsoon"]["mean_pwd"], 1),
                "val_fog_pwd": round(val_by_reg["fog"]["mean_pwd"], 1),
                "val_normal_ovtk": round(val_by_reg["normal"]["mean_overtakes"], 1),
                "val_min_comp": round(min_comp, 4),
                "approx_kl": round(approx_kl, 5),
            }
            history.append(rec)
            print(
                f"Upd {update:3d}/{num_updates} | step={global_step:6d} | {sps:5.0f} sps | "
                f"rew={mean_rew:+.3f} | 3reg={mean_3reg_pwd:7.0f} "
                f"(N={val_by_reg['normal']['mean_pwd']:6.0f} M={val_by_reg['monsoon']['mean_pwd']:6.0f} "
                f"F={val_by_reg['fog']['mean_pwd']:6.0f}) | ovtk={val_by_reg['normal']['mean_overtakes']:4.1f} | "
                f"comp={min_comp*100:.1f}%"
            )
            if mean_3reg_pwd < best_mean_3reg_pwd and min_comp >= 0.98:
                best_mean_3reg_pwd = mean_3reg_pwd
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "focal_dim": ir_py.F_FOCAL,
                        "val_metrics": val_by_reg,
                        "val_3reg_mean_pwd": mean_3reg_pwd,
                        "global_step": global_step,
                    },
                    CKPT_PATH,
                )

    if args.es_iters > 0:
        if CKPT_PATH.exists():
            ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
            model.load_state_dict_compat(ckpt["model_state_dict"])
            best_mean_3reg_pwd = float(ckpt.get("val_3reg_mean_pwd", best_mean_3reg_pwd))
        best_mean_3reg_pwd, global_step = es_finetune_actor_head(
            model,
            device,
            env,
            val_envs,
            val_seeds,
            best_mean_3reg_pwd,
            iters=args.es_iters,
            sigma=args.es_sigma,
            es_lr=args.es_lr,
            t_start=t_start,
            global_step=global_step,
            history=history,
        )

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "device": str(device),
                "regime": args.regime,
                "total_steps": global_step,
                "wall_time_s": round(time.time() - t_start, 2),
                "best_val_3reg_mean_pwd": round(best_mean_3reg_pwd, 1),
                "history": history,
            },
            f,
            indent=2,
        )
    print(
        f"[PPO-GNN 4.1] Done in {time.time() - t_start:.1f}s | "
        f"Best 3-regime val PWD: {best_mean_3reg_pwd:.1f} | Saved {CKPT_PATH}"
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--num-envs", type=int, default=16)
    p.add_argument("--rollout-len", type=int, default=128)
    p.add_argument("--total-steps", type=int, default=262_144)
    p.add_argument("--minibatch-size", type=int, default=256)
    p.add_argument("--update-epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-end", type=float, default=3e-5)
    p.add_argument("--gamma", type=float, default=0.97)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-coef", type=float, default=0.2)
    p.add_argument("--ent-coef-start", type=float, default=0.015)
    p.add_argument("--ent-coef-end", type=float, default=0.003)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--target-kl", type=float, default=0.02)
    p.add_argument("--eval-every", type=int, default=8)
    p.add_argument("--bc-steps", type=int, default=8192)
    p.add_argument("--critic-warmup", type=int, default=4)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--es-iters", type=int, default=0)
    p.add_argument("--es-sigma", type=float, default=0.04)
    p.add_argument("--es-lr", type=float, default=0.015)
    p.add_argument("--regime", type=str, default="mixed")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    train(p.parse_args())


if __name__ == "__main__":
    main()
