#!/usr/bin/env python3
"""
Multi-Division KL-Anchored Masked-PPO Fine-Tuning (`best_multidiv_gnn.pt`).

Fine-tunes `HierarchicalDivisionAgent` from `rl/checkpoints/best_hierarchical_gnn.pt`
across all 3 uncapped divisions (ER Howrah, ER Sealdah, SER Kharagpur) with:
  - Per-division GAE & per-(division, level) advantage normalization
  - KL anchor to frozen Core-Trained GNN reference policy (`beta_kl = 0.02`)
  - Composite 4-bucket validation on seeds 3000..3003
  - Strict holdout of `greater_kolkata_mega.bin` (never touched during training)
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical

import ir_py
from eval_division import div_heuristic_priority_policy
from hierarchical_model import HierarchicalDivisionAgent

ROOT = Path(__file__).resolve().parent.parent
DELAY_PROFILE = str(ROOT / "data" / "corridors" / "hwh_bwn_delay_profile.json")
P5_CKPT = ROOT / "rl" / "checkpoints" / "best_hierarchical_gnn.pt"
OUT_CKPT = ROOT / "rl" / "checkpoints" / "best_multidiv_gnn.pt"
METRICS_OUT = ROOT / "rl" / "runs" / "multidiv_ppo_metrics.json"

TRAIN_DIVS = [
    ("howrah", str(ROOT / "data" / "corridors" / "howrah_division_full.bin"), 80, "stress_mix"),
    ("sealdah", str(ROOT / "data" / "corridors" / "sealdah_division.bin"), 30, "none"),
    ("kharagpur", str(ROOT / "data" / "corridors" / "kharagpur_division.bin"), 90, "none"),
]

VAL_BUCKETS = [
    ("howrah_normal", str(ROOT / "data" / "corridors" / "howrah_division_full.bin"), 80, "none", False),
    ("howrah_outage", str(ROOT / "data" / "corridors" / "howrah_division_full.bin"), 80, "chord_outage_3h", True),
    ("sealdah_normal", str(ROOT / "data" / "corridors" / "sealdah_division.bin"), 30, "none", False),
    ("kharagpur_normal", str(ROOT / "data" / "corridors" / "kharagpur_division.bin"), 90, "none", False),
]


def masked_kl(logits: torch.Tensor, ref_logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    log_p = F.log_softmax(logits, dim=-1)
    log_ref = F.log_softmax(ref_logits, dim=-1)
    p = log_p.exp()
    kl_elem = torch.where(mask.bool(), p * (log_p - log_ref), torch.zeros_like(p))
    return kl_elem.sum(dim=-1).mean()


@torch.no_grad()
def evaluate_bucket(
    bin_path: str,
    freight_per_day: int,
    stress_preset: str,
    enable_disruptions: bool,
    policy_fn,
    seeds: list[int],
) -> dict:
    env = ir_py.IrDivisionVecEnv(
        bin_path,
        DELAY_PROFILE,
        num_envs=len(seeds),
        regime="normal",
        enable_freight=True,
        freight_per_day=freight_per_day,
        enable_tsrs=True,
        enable_disruptions=enable_disruptions,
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
        "comp": float(np.mean([s["completion_rate"] for s in summaries])),
        "spads": int(sum(s["spads"] for s in summaries)),
        "collisions": int(sum(s["collisions"] for s in summaries)),
        "handoff_viol": int(sum(s["handoff_violations"] for s in summaries)),
    }


@torch.no_grad()
def run_composite_validation(
    agent: HierarchicalDivisionAgent,
    device: torch.device,
    heur_pwds: dict[str, float],
    val_seeds: list[int],
) -> tuple[float, dict, bool]:
    agent.eval()

    def policy_fn(obs: dict) -> np.ndarray:
        return agent.act_batch(obs, device, deterministic=True)

    bucket_res = {}
    rel_deltas = []
    all_safe = True
    for name, bin_path, frt, preset, disr in VAL_BUCKETS:
        r = evaluate_bucket(bin_path, frt, preset, disr, policy_fn, val_seeds)
        rel = (r["pwd"] - heur_pwds[name]) / max(heur_pwds[name], 1e-6)
        r["vs_heur"] = rel
        bucket_res[name] = r
        rel_deltas.append(rel)
        if r["spads"] > 0 or r["collisions"] > 0 or r["handoff_viol"] > 0 or r["comp"] < 0.9999:
            all_safe = False
    comp_score = float(np.mean(rel_deltas))
    return comp_score, bucket_res, all_safe


@torch.no_grad()
def step_batch_policy(
    agent: HierarchicalDivisionAgent, obs: dict, device: torch.device
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    levels = obs["decision_level"]
    n = levels.shape[0]
    acts = torch.zeros(n, dtype=torch.long, device=device)
    logps = torch.zeros(n, dtype=torch.float32, device=device)
    vals = torch.zeros(n, dtype=torch.float32, device=device)

    is_c = torch.as_tensor(levels == 1, dtype=torch.bool, device=device)
    if is_c.any():
        cf = torch.as_tensor(obs["coord_feats"], dtype=torch.float32, device=device)[is_c]
        cm = torch.as_tensor(obs["coord_mask"], dtype=torch.bool, device=device)[is_c]
        a, lp, _, v = agent.coordinator.get_action_and_value(cf, cm, deterministic=False)
        acts[is_c] = a
        logps[is_c] = lp
        vals[is_c] = v

    is_l = ~is_c
    if is_l.any():
        nf = torch.as_tensor(obs["node_feats"], dtype=torch.float32, device=device)[is_l]
        am = torch.as_tensor(obs["adj_mask"], dtype=torch.float32, device=device)[is_l]
        ff = torch.as_tensor(obs["focal_feats"], dtype=torch.float32, device=device)[is_l]
        mk = torch.as_tensor(obs["action_mask"], dtype=torch.bool, device=device)[is_l]
        a, lp, _, v = agent.local_gnn.get_action_and_value(nf, am, ff, mk, deterministic=False)
        acts[is_l] = a
        logps[is_l] = lp
        vals[is_l] = v

    return (
        acts.cpu().numpy().astype(np.int64),
        logps.cpu().numpy().astype(np.float32),
        vals.cpu().numpy().astype(np.float32),
    )


def compute_gae(
    rewards: np.ndarray,
    dones: np.ndarray,
    values: np.ndarray,
    next_value: np.ndarray,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> tuple[np.ndarray, np.ndarray]:
    t_steps, n_envs = rewards.shape
    adv = np.zeros_like(rewards, dtype=np.float32)
    last_gae = np.zeros(n_envs, dtype=np.float32)
    for t in reversed(range(t_steps)):
        if t == t_steps - 1:
            next_nonterminal = 1.0 - dones[t]
            next_val = next_value
        else:
            next_nonterminal = 1.0 - dones[t]
            next_val = values[t + 1]
        delta = rewards[t] + gamma * next_val * next_nonterminal - values[t]
        last_gae = delta + gamma * gae_lambda * next_nonterminal * last_gae
        adv[t] = last_gae
    returns = adv + values
    return adv, returns


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--updates", type=int, default=30)
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--rollout-steps", type=int, default=256)
    parser.add_argument("--val-every", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--beta-kl", type=float, default=0.02)
    parser.add_argument("--clip-coef", type=float, default=0.15)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--ent-coef", type=float, default=0.005)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--minibatch-size", type=int, default=256)
    parser.add_argument("--critic-warmup", type=int, default=4)
    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument("--target-kl", type=float, default=0.025)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cpu")

    # 1. Warm-start directly from frozen Core-Trained GNN checkpoint (no synthetic coordinator re-init)
    agent = HierarchicalDivisionAgent(
        coord_dim=ir_py.F_COORD,
        node_dim=ir_py.F_NODE,
        focal_dim=ir_py.F_FOCAL,
    ).to(device)
    ckpt = torch.load(P5_CKPT, map_location=device, weights_only=False)
    agent.load_state_dict_compat(ckpt["agent_state_dict"])

    ref_agent = copy.deepcopy(agent).to(device)
    ref_agent.eval()
    for p in ref_agent.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.AdamW(agent.parameters(), lr=args.lr, eps=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.updates, eta_min=args.min_lr
    )

    # 2. Precompute Heuristic-Priority baseline on 4 validation buckets (seeds 3000..3003)
    val_seeds = list(range(3000, 3004))
    print("[multidiv-ppo] Computing Heuristic-Priority validation baselines (seeds 3000..3003) ...")
    heur_pwds: dict[str, float] = {}
    for name, bin_path, frt, preset, disr in VAL_BUCKETS:
        r = evaluate_bucket(bin_path, frt, preset, disr, div_heuristic_priority_policy, val_seeds)
        heur_pwds[name] = r["pwd"]
        print(f"  [val-heur] {name:<18s}: PWD={r['pwd']:9.0f}s | comp={r['comp']*100:.1f}% | S/C/H={r['spads']}/{r['collisions']}/{r['handoff_viol']}")

    # Evaluate Update 0 (frozen Core-Trained GNN baseline)
    base_score, base_buckets, base_safe = run_composite_validation(agent, device, heur_pwds, val_seeds)
    print(
        f"[multidiv-ppo] Update 00 (Core-Trained baseline): composite_vs_heur={base_score*100:+.3f}% | safe={base_safe} | "
        + " | ".join(f"{k}={v['vs_heur']*100:+.2f}%" for k, v in base_buckets.items())
    )
    best_score = base_score
    best_update = 0
    OUT_CKPT.parent.mkdir(parents=True, exist_ok=True)
    if base_safe:
        torch.save(
            {
                "agent_state_dict": copy.deepcopy(agent.state_dict()),
                "update": 0,
                "composite_vs_heur": best_score,
                "val_buckets": base_buckets,
            },
            OUT_CKPT,
        )

    # 3. Create 3 parallel division VecEnvs (training seeds strictly in 0..1999)
    envs = {}
    obs_by_div = {}
    for idx, (div_name, bin_path, frt, preset) in enumerate(TRAIN_DIVS):
        base_s = idx * 600  # 0..599, 600..1199, 1200..1799 (strictly inside 0..1999)
        env = ir_py.IrDivisionVecEnv(
            bin_path,
            DELAY_PROFILE,
            num_envs=args.num_envs,
            regime="mixed",
            enable_freight=True,
            freight_per_day=frt,
            enable_tsrs=True,
            enable_disruptions=True,
            stress_preset=preset,
            base_seed=base_s,
            auto_reset=True,
        )
        init_seeds = [base_s + i for i in range(args.num_envs)]
        envs[div_name] = env
        obs_by_div[div_name] = env.reset(seeds=init_seeds)

    t_train_start = time.perf_counter()
    history = {
        "base_composite_vs_heur": base_score,
        "heur_val_pwds": heur_pwds,
        "updates": [],
    }

    for upd in range(1, args.updates + 1):
        t_u0 = time.perf_counter()
        agent.eval()

        # Pooled level-1 and level-2 training tensors across all 3 divisions
        c_feats_list, c_masks_list, c_acts_list, c_lps_list, c_advs_list, c_rets_list = [], [], [], [], [], []
        l_nf_list, l_am_list, l_ff_list, l_mk_list, l_acts_list, l_lps_list, l_advs_list, l_rets_list = [], [], [], [], [], [], [], []

        for div_name, _, _, _ in TRAIN_DIVS:
            env = envs[div_name]
            obs = obs_by_div[div_name]
            T, N = args.rollout_steps, args.num_envs

            levels_buf = np.zeros((T, N), dtype=np.int64)
            cf_buf = np.zeros((T, N, ir_py.F_COORD), dtype=np.float32)
            cm_buf = np.zeros((T, N, ir_py.N_COORD_ACTIONS), dtype=bool)
            nf_buf = np.zeros((T, N, ir_py.N_LOCAL, ir_py.F_NODE), dtype=np.float32)
            am_buf = np.zeros((T, N, ir_py.N_LOCAL, ir_py.N_LOCAL), dtype=np.float32)
            ff_buf = np.zeros((T, N, ir_py.F_FOCAL), dtype=np.float32)
            mk_buf = np.zeros((T, N, ir_py.N_ACTIONS), dtype=bool)

            act_buf = np.zeros((T, N), dtype=np.int64)
            lp_buf = np.zeros((T, N), dtype=np.float32)
            val_buf = np.zeros((T, N), dtype=np.float32)
            rew_buf = np.zeros((T, N), dtype=np.float32)
            done_buf = np.zeros((T, N), dtype=np.float32)

            for t in range(T):
                levels_buf[t] = obs["decision_level"]
                cf_buf[t] = obs["coord_feats"]
                cm_buf[t] = obs["coord_mask"]
                nf_buf[t] = obs["node_feats"]
                am_buf[t] = obs["adj_mask"]
                ff_buf[t] = obs["focal_feats"]
                mk_buf[t] = obs["action_mask"]

                acts, lps, vals = step_batch_policy(agent, obs, device)
                act_buf[t] = acts
                lp_buf[t] = lps
                val_buf[t] = vals

                obs, rews, terms, truncs, _infos = env.step(acts)
                rew_buf[t] = rews
                done_buf[t] = np.logical_or(terms, truncs).astype(np.float32)

            obs_by_div[div_name] = obs
            _, _, next_val = step_batch_policy(agent, obs, device)

            # Per-division GAE
            adv, ret = compute_gae(rew_buf, done_buf, val_buf, next_val, gamma=args.gamma, gae_lambda=0.95)

            # Split by level and normalize advantages PER (DIVISION, LEVEL)
            c_sel = levels_buf == 1
            if np.any(c_sel):
                c_adv = adv[c_sel]
                if c_adv.size >= 2:
                    c_adv = (c_adv - c_adv.mean()) / (c_adv.std() + 1e-8)
                c_feats_list.append(cf_buf[c_sel])
                c_masks_list.append(cm_buf[c_sel])
                c_acts_list.append(act_buf[c_sel])
                c_lps_list.append(lp_buf[c_sel])
                c_advs_list.append(c_adv)
                c_rets_list.append(ret[c_sel])

            l_sel = levels_buf == 2
            if np.any(l_sel):
                l_adv = adv[l_sel]
                if l_adv.size >= 2:
                    l_adv = (l_adv - l_adv.mean()) / (l_adv.std() + 1e-8)
                l_nf_list.append(nf_buf[l_sel])
                l_am_list.append(am_buf[l_sel])
                l_ff_list.append(ff_buf[l_sel])
                l_mk_list.append(mk_buf[l_sel])
                l_acts_list.append(act_buf[l_sel])
                l_lps_list.append(lp_buf[l_sel])
                l_advs_list.append(l_adv)
                l_rets_list.append(ret[l_sel])

        # PPO Optimization (Level 1 + Level 2 with KL Anchor)
        agent.train()
        kl_logs, ent_logs, loss_logs = [], [], []

        has_c = len(c_acts_list) > 0
        if has_c:
            t_cf = torch.as_tensor(np.concatenate(c_feats_list), dtype=torch.float32, device=device)
            t_cm = torch.as_tensor(np.concatenate(c_masks_list), dtype=torch.bool, device=device)
            t_ca = torch.as_tensor(np.concatenate(c_acts_list), dtype=torch.long, device=device)
            t_clp = torch.as_tensor(np.concatenate(c_lps_list), dtype=torch.float32, device=device)
            t_cadv = torch.as_tensor(np.concatenate(c_advs_list), dtype=torch.float32, device=device)
            t_cret = torch.as_tensor(np.concatenate(c_rets_list), dtype=torch.float32, device=device)
            with torch.no_grad():
                ref_c_logits, _ = ref_agent.coordinator(t_cf, t_cm)

        has_l = len(l_acts_list) > 0
        if has_l:
            t_nf = torch.as_tensor(np.concatenate(l_nf_list), dtype=torch.float32, device=device)
            t_am = torch.as_tensor(np.concatenate(l_am_list), dtype=torch.float32, device=device)
            t_ff = torch.as_tensor(np.concatenate(l_ff_list), dtype=torch.float32, device=device)
            t_mk = torch.as_tensor(np.concatenate(l_mk_list), dtype=torch.bool, device=device)
            t_la = torch.as_tensor(np.concatenate(l_acts_list), dtype=torch.long, device=device)
            t_llp = torch.as_tensor(np.concatenate(l_lps_list), dtype=torch.float32, device=device)
            t_ladv = torch.as_tensor(np.concatenate(l_advs_list), dtype=torch.float32, device=device)
            t_lret = torch.as_tensor(np.concatenate(l_rets_list), dtype=torch.float32, device=device)
            with torch.no_grad():
                ref_l_logits, _ = ref_agent.local_gnn(t_nf, t_am, t_ff, t_mk)

        critic_only = upd <= args.critic_warmup
        early_stop_l = False
        for _epoch in range(args.epochs):
            # Level 1 Coordinator update
            if has_c and t_ca.numel() >= 4:
                c_perm = torch.randperm(t_ca.numel(), device=device)
                mb = min(args.minibatch_size, t_ca.numel())
                for start in range(0, t_ca.numel(), mb):
                    idx = c_perm[start : start + mb]
                    if critic_only:
                        with torch.no_grad():
                            h = agent.coordinator.encode(t_cf[idx])
                        hf = torch.cat([h, t_cf[idx]], dim=-1)
                        val = agent.coordinator.critic_head(hf).squeeze(-1)
                        loss = 0.5 * F.mse_loss(val, t_cret[idx])
                        optimizer.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(agent.coordinator.critic_head.parameters(), 0.5)
                        optimizer.step()
                        kl_logs.append(0.0)
                        ent_logs.append(0.0)
                        loss_logs.append(float(loss.item()))
                        continue
                    h = agent.coordinator.encode(t_cf[idx])
                    hf = torch.cat([h, t_cf[idx]], dim=-1)
                    logits_raw = agent.coordinator.actor_head(hf)
                    logits = torch.where(t_cm[idx], logits_raw, torch.full_like(logits_raw, -1e9))
                    val = agent.coordinator.critic_head(hf.detach()).squeeze(-1)
                    dist = Categorical(logits=logits)
                    new_lp = dist.log_prob(t_ca[idx])
                    ent = dist.entropy().mean()
                    ratio = (new_lp - t_clp[idx]).exp()
                    pg1 = -t_cadv[idx] * ratio
                    pg2 = -t_cadv[idx] * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
                    pg_loss = torch.max(pg1, pg2).mean()
                    v_loss = 0.5 * F.mse_loss(val, t_cret[idx])
                    kl = masked_kl(logits, ref_c_logits[idx], t_cm[idx])
                    loss = pg_loss + args.vf_coef * v_loss - args.ent_coef * ent + args.beta_kl * kl
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                    optimizer.step()
                    kl_logs.append(float(kl.item()))
                    ent_logs.append(float(ent.item()))
                    loss_logs.append(float(loss.item()))

            # Level 2 Local GNN update
            if has_l and t_la.numel() >= 4 and not early_stop_l:
                l_perm = torch.randperm(t_la.numel(), device=device)
                mb = min(args.minibatch_size, t_la.numel())
                for start in range(0, t_la.numel(), mb):
                    idx = l_perm[start : start + mb]
                    if critic_only:
                        with torch.no_grad():
                            z = agent.local_gnn.encode(t_nf[idx], t_am[idx], t_ff[idx])
                        zf = torch.cat([z, t_ff[idx]], dim=-1)
                        val = agent.local_gnn.critic_head(zf).squeeze(-1)
                        loss = 0.5 * F.mse_loss(val, t_lret[idx])
                        optimizer.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(agent.local_gnn.critic_head.parameters(), 0.5)
                        optimizer.step()
                        kl_logs.append(0.0)
                        ent_logs.append(0.0)
                        loss_logs.append(float(loss.item()))
                        continue
                    z = agent.local_gnn.encode(t_nf[idx], t_am[idx], t_ff[idx])
                    zf = torch.cat([z, t_ff[idx]], dim=-1)
                    logits_raw = agent.local_gnn.actor_head(zf)
                    logits = torch.where(t_mk[idx], logits_raw, torch.full_like(logits_raw, -1e9))
                    val = agent.local_gnn.critic_head(zf.detach()).squeeze(-1)
                    dist = Categorical(logits=logits)
                    new_lp = dist.log_prob(t_la[idx])
                    approx_kl = float((t_llp[idx] - new_lp).mean().abs().item())
                    if approx_kl > args.target_kl:
                        early_stop_l = True
                        break
                    ent = dist.entropy().mean()
                    ratio = (new_lp - t_llp[idx]).exp()
                    pg1 = -t_ladv[idx] * ratio
                    pg2 = -t_ladv[idx] * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
                    pg_loss = torch.max(pg1, pg2).mean()
                    v_loss = 0.5 * F.mse_loss(val, t_lret[idx])
                    kl = masked_kl(logits, ref_l_logits[idx], t_mk[idx])
                    loss = pg_loss + args.vf_coef * v_loss - args.ent_coef * ent + args.beta_kl * kl
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                    optimizer.step()
                    kl_logs.append(float(kl.item()))
                    ent_logs.append(float(ent.item()))
                    loss_logs.append(float(loss.item()))

        scheduler.step()
        upd_wall = time.perf_counter() - t_u0
        mean_kl = float(np.mean(kl_logs)) if kl_logs else 0.0
        mean_ent = float(np.mean(ent_logs)) if ent_logs else 0.0
        cur_lr = scheduler.get_last_lr()[0]

        rec = {
            "update": upd,
            "wall_s": round(upd_wall, 2),
            "lr": cur_lr,
            "kl": round(mean_kl, 5),
            "entropy": round(mean_ent, 4),
            "coord_samples": int(t_ca.numel()) if has_c else 0,
            "local_samples": int(t_la.numel()) if has_l else 0,
        }

        if upd % args.val_every == 0 or upd == args.updates:
            val_score, val_buckets, val_safe = run_composite_validation(agent, device, heur_pwds, val_seeds)
            rec["val_composite_vs_heur"] = val_score
            rec["val_safe"] = val_safe
            rec["val_buckets"] = val_buckets
            improved = val_safe and (val_score < best_score)
            if improved:
                best_score = val_score
                best_update = upd
                torch.save(
                    {
                        "agent_state_dict": copy.deepcopy(agent.state_dict()),
                        "update": upd,
                        "composite_vs_heur": best_score,
                        "val_buckets": val_buckets,
                    },
                    OUT_CKPT,
                )
            tag = " *NEW BEST*" if improved else ""
            print(
                f"[multidiv-ppo] Upd {upd:02d}/{args.updates} | wall={upd_wall:5.1f}s | lr={cur_lr:.1e} | kl={mean_kl:.4f} | ent={mean_ent:.3f} | "
                f"VAL={val_score*100:+.3f}% (safe={val_safe}) | "
                + " | ".join(f"{k}={v['vs_heur']*100:+.2f}%" for k, v in val_buckets.items())
                + tag
            )
        else:
            print(
                f"[multidiv-ppo] Upd {upd:02d}/{args.updates} | wall={upd_wall:5.1f}s | lr={cur_lr:.1e} | kl={mean_kl:.4f} | ent={mean_ent:.3f} | "
                f"n_coord={rec['coord_samples']} n_local={rec['local_samples']}"
            )

        history["updates"].append(rec)

    total_wall = time.perf_counter() - t_train_start
    history["total_wall_s"] = round(total_wall, 2)
    history["best_update"] = best_update
    history["best_composite_vs_heur"] = best_score
    METRICS_OUT.parent.mkdir(parents=True, exist_ok=True)
    METRICS_OUT.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(
        f"\n[multidiv-ppo] Training complete in {total_wall/60.0:.2f} min | Best update={best_update} | "
        f"Composite val vs Heur: {base_score*100:+.3f}% -> {best_score*100:+.3f}% | "
        f"Saved -> {OUT_CKPT} & {METRICS_OUT}"
    )


if __name__ == "__main__":
    main()
