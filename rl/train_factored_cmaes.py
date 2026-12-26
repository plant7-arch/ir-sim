#!/usr/bin/env python3
"""
Full-Covariance Hansen CMA-ES Trainer for the 26-Parameter Delay-Aware Factored GNN (`best_factored_gnn.pt`).

Warm-starts bit-for-bit at the verified H1_DelayAware baseline (asserted to 0.0s PWD parity before Gen 1)
and optimizes 26 physics-structured delay/platoon/fog/GNN parameters via pure-NumPy Hansen CMA-ES
(lambda=8, mu=4, sigma_0=0.08) across 5 balanced division buckets under a strict minimax hinge objective
against `min(FCFS, Heuristic-Priority)`:
  1. ER Howrah (Normal + TSRs, 80 freight)
  2. ER Howrah (chord_outage_3h, 80 freight)
  3. ER Sealdah (Normal + TSRs, 30 freight)
  4. SER Kharagpur (Normal + TSRs, 90 freight)
  5. ER Howrah + SER Kharagpur (Winter Fog)

`data/corridors/greater_kolkata_mega.bin` is strictly held out (never touched during training).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch

import ir_py
from eval_division import div_fcfs_policy, div_heuristic_priority_policy
from factored_gnn import FactoredGnnPolicy, N_FACTORED_PARAMS, PARAM_NAMES, default_init_theta

ROOT = Path(__file__).resolve().parent.parent
DELAY_PROFILE = str(ROOT / "data" / "corridors" / "hwh_bwn_delay_profile.json")
BACKBONE_CKPT = ROOT / "rl" / "checkpoints" / "best_multidiv_gnn.pt"
OUT_CKPT = ROOT / "rl" / "checkpoints" / "best_factored_gnn.pt"
METRICS_OUT = ROOT / "rl" / "runs" / "factored_cmaes_metrics.json"
BASE_CACHE = ROOT / "rl" / "runs" / "cmaes_base_cache.json"

CORE_BUCKETS = [
    ("howrah_normal", str(ROOT / "data" / "corridors" / "howrah_division_full.bin"), 80, "normal", "none", False),
    ("howrah_outage", str(ROOT / "data" / "corridors" / "howrah_division_full.bin"), 80, "normal", "chord_outage_3h", True),
    ("sealdah_normal", str(ROOT / "data" / "corridors" / "sealdah_division.bin"), 30, "normal", "none", False),
    ("kharagpur_normal", str(ROOT / "data" / "corridors" / "kharagpur_division.bin"), 90, "normal", "none", False),
]
FOG_BUCKETS = [
    ("howrah_fog", str(ROOT / "data" / "corridors" / "howrah_division_full.bin"), 80, "winter_fog", "none", False),
    ("kharagpur_fog", str(ROOT / "data" / "corridors" / "kharagpur_division.bin"), 90, "winter_fog", "none", False),
]

VAL_SEEDS = [3000, 3001, 3002, 3003]
TRAIN_SEED_POOL = [101, 202, 303, 404, 505, 606, 707, 808]


class HansenCMAES:
    """Dependency-free pure-NumPy Full-Covariance Hansen CMA-ES optimizer."""

    def __init__(
        self,
        mean: np.ndarray,
        sigma: float = 0.08,
        popsize: int = 8,
        seed: int = 2026,
    ) -> None:
        self.n = int(mean.size)
        self.mean = mean.astype(np.float64).copy()
        self.sigma = float(sigma)
        self.lam = int(popsize)
        self.mu = self.lam // 2
        self.rng = np.random.default_rng(seed)

        raw_w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1, dtype=np.float64))
        self.weights = raw_w / np.sum(raw_w)
        self.mueff = float(1.0 / np.sum(self.weights ** 2))

        n = self.n
        self.cc = (4.0 + self.mueff / n) / (n + 4.0 + 2.0 * self.mueff / n)
        self.cs = (self.mueff + 2.0) / (n + self.mueff + 5.0)
        self.c1 = 2.0 / ((n + 1.3) ** 2 + self.mueff)
        self.cmu = min(
            1.0 - self.c1,
            2.0 * (self.mueff - 2.0 + 1.0 / self.mueff) / ((n + 2.0) ** 2 + self.mueff),
        )
        self.damps = 1.0 + 2.0 * max(0.0, np.sqrt((self.mueff - 1.0) / (n + 1.0)) - 1.0) + self.cs
        self.chiN = np.sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n))

        self.pc = np.zeros(n, dtype=np.float64)
        self.ps = np.zeros(n, dtype=np.float64)
        self.B = np.eye(n, dtype=np.float64)
        self.D = np.ones(n, dtype=np.float64)
        self.C = np.eye(n, dtype=np.float64)
        self.invsqrtC = np.eye(n, dtype=np.float64)
        self.gen = 0

    def ask(self) -> tuple[np.ndarray, np.ndarray]:
        z = self.rng.standard_normal((self.lam, self.n))
        half = self.lam // 2
        z[half : 2 * half] = -z[:half]
        y = (z * self.D[None, :]) @ self.B.T
        x = self.mean[None, :] + self.sigma * y
        return x.astype(np.float32), z

    def tell(self, candidates: np.ndarray, losses: np.ndarray) -> None:
        self.gen += 1
        order = np.argsort(losses)
        x_sel = candidates[order[: self.mu]].astype(np.float64)
        old_mean = self.mean.copy()
        self.mean = self.weights @ x_sel

        y_w = (self.mean - old_mean) / max(self.sigma, 1e-12)
        self.ps = (1.0 - self.cs) * self.ps + np.sqrt(self.cs * (2.0 - self.cs) * self.mueff) * (
            self.invsqrtC @ y_w
        )
        norm_ps = float(np.linalg.norm(self.ps))
        hsig = float(
            norm_ps / np.sqrt(1.0 - (1.0 - self.cs) ** (2 * self.gen))
            < (1.4 + 2.0 / (self.n + 1.0)) * self.chiN
        )
        self.pc = (1.0 - self.cc) * self.pc + hsig * np.sqrt(
            self.cc * (2.0 - self.cc) * self.mueff
        ) * y_w

        artmp = (x_sel - old_mean[None, :]) / max(self.sigma, 1e-12)
        c1a = self.c1 * (1.0 - (1.0 - hsig * hsig) * self.cc * (2.0 - self.cc))
        self.C = (
            (1.0 - c1a - self.cmu) * self.C
            + self.c1 * np.outer(self.pc, self.pc)
            + self.cmu * ((artmp * self.weights[:, None]).T @ artmp)
        )
        self.C = 0.5 * (self.C + self.C.T)

        self.sigma *= float(np.exp((self.cs / self.damps) * (norm_ps / self.chiN - 1.0)))
        self.sigma = float(np.clip(self.sigma, 1e-4, 1.0))

        eigvals, eigvecs = np.linalg.eigh(self.C)
        eigvals = np.maximum(eigvals, 1e-12)
        self.D = np.sqrt(eigvals)
        self.B = eigvecs
        self.invsqrtC = (self.B * (1.0 / self.D)[None, :]) @ self.B.T


def minimax_loss(deltas: list[float] | np.ndarray) -> float:
    d = np.asarray(deltas, dtype=np.float64)
    hinge = d + 6.0 * np.maximum(0.0, d)
    worst = float(np.max(np.maximum(0.0, d)))
    return float(np.mean(hinge) + 3.0 * worst)


@torch.no_grad()
def eval_policy_seeds(
    bin_path: str,
    freight_per_day: int,
    regime: str,
    stress_preset: str,
    enable_disruptions: bool,
    policy_fn,
    seeds: list[int],
) -> list[dict]:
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
    while not done.all():
        try:
            acts = policy_fn(obs, ~done)
        except TypeError:
            acts = policy_fn(obs)
        obs, _rew, term, _trunc, infos = env.step(acts)
        for i in range(len(seeds)):
            if term[i] and not done[i] and infos[i] is not None:
                done[i] = True
                summaries[i] = infos[i]
    return summaries


@torch.no_grad()
def verify_gen0_h1_parity(policy: FactoredGnnPolicy) -> None:
    """Asserts that theta_init matches H1_DelayAware to exact 0.0 s PWD before Gen 1."""
    test_bin = str(ROOT / "data" / "corridors" / "kharagpur_division.bin")
    env = ir_py.IrDivisionVecEnv(
        test_bin,
        DELAY_PROFILE,
        num_envs=1,
        regime="normal",
        enable_freight=True,
        freight_per_day=90,
        enable_tsrs=True,
        enable_disruptions=False,
        base_seed=5000,
        auto_reset=False,
    )

    # 1. Run FactoredGnnPolicy at default_init_theta()
    policy.set_theta(default_init_theta())
    obs = env.reset(seeds=[5000])
    while True:
        acts = policy.act_batch(obs)
        obs, _, term, _, infos = env.step(acts)
        if term[0] and infos[0] is not None:
            pwd_factored = float(infos[0]["priority_weighted_delay_s"])
            break

    # 2. Run explicit H1_DelayAware reference on exact same seed
    obs = env.reset(seeds=[5000])
    while True:
        lv = obs["decision_level"][0]
        if lv == 1:
            cf = torch.as_tensor(obs["coord_feats"], dtype=torch.float32, device=policy.device)
            cm = torch.as_tensor(obs["coord_mask"], dtype=torch.bool, device=policy.device)
            a, _, _, _ = policy.backbone.coordinator.get_action_and_value(cf, cm, deterministic=True)
            act = int(a[0].item())
        else:
            m = obs["action_mask"][0]
            ff = obs["focal_feats"][0]
            prio, fdel, gap, fprio, hnorm, fastdel = (
                float(ff[0]), float(ff[2]), float(ff[3]), float(ff[4]), float(ff[6]), float(ff[11])
            )
            suppress = (prio >= 0.25) and (fastdel < -0.05) and (fdel > -0.10)
            faster_close = (fprio > prio + 0.05) and (gap < 0.45) and (not suppress)
            if m[0] or m[1]:
                act = 1 if (faster_close and m[1]) else (0 if m[0] else (1 if m[1] else 2))
            else:
                act = 4 if ((not suppress) and fprio > prio + 0.05 and gap < 0.25 and hnorm < 0.6 and m[4]) else (3 if m[3] else 4)
        obs, _, term, _, infos = env.step(np.array([act], dtype=np.int64))
        if term[0] and infos[0] is not None:
            pwd_h1 = float(infos[0]["priority_weighted_delay_s"])
            break

    diff = abs(pwd_factored - pwd_h1)
    assert diff == 0.0, f"Gen-0 parity FAILED: factored={pwd_factored} vs H1={pwd_h1} (diff={diff})"
    print(f"[cma-es] Gen-0 H1_DelayAware parity PASSED (KGP seed 5000: {pwd_factored:.1f}s == {pwd_h1:.1f}s, diff=0.0s)", flush=True)


def load_or_compute_baselines() -> tuple[dict[str, float], dict[str, dict[int, float]]]:
    all_seeds = VAL_SEEDS + TRAIN_SEED_POOL
    if BASE_CACHE.exists():
        cached = json.loads(BASE_CACHE.read_text(encoding="utf-8"))
        if cached.get("val_seeds") == VAL_SEEDS and cached.get("train_seeds") == TRAIN_SEED_POOL:
            print(f"[cma-es] Loaded cached FCFS/Heuristic baselines from {BASE_CACHE.name}", flush=True)
            val_b = {k: float(v) for k, v in cached["val_best"].items()}
            tr_b = {k: {int(sk): float(sv) for sk, sv in d.items()} for k, d in cached["train_best"].items()}
            return val_b, tr_b

    t0 = time.perf_counter()
    print(
        f"[cma-es] Precomputing parallel FCFS & Heuristic baselines across {len(all_seeds)} seeds ...",
        flush=True,
    )
    val_best: dict[str, float] = {}
    train_best: dict[str, dict[int, float]] = {}
    for name, bpath, frt, reg, preset, disr in CORE_BUCKETS + FOG_BUCKETS:
        sf = eval_policy_seeds(bpath, frt, reg, preset, disr, div_fcfs_policy, all_seeds)
        sh = eval_policy_seeds(bpath, frt, reg, preset, disr, div_heuristic_priority_policy, all_seeds)
        vf = float(np.mean([s["priority_weighted_delay_s"] for s in sf[: len(VAL_SEEDS)]]))
        vh = float(np.mean([s["priority_weighted_delay_s"] for s in sh[: len(VAL_SEEDS)]]))
        val_best[name] = min(vf, vh)
        train_best[name] = {}
        for idx, s in enumerate(TRAIN_SEED_POOL):
            j = len(VAL_SEEDS) + idx
            train_best[name][s] = min(
                float(sf[j]["priority_weighted_delay_s"]),
                float(sh[j]["priority_weighted_delay_s"]),
            )
        winner = "FCFS" if vf <= vh else "Heur"
        print(
            f"  [base] {name:<17s}: val_FCFS={vf:9.0f}s | val_Heur={vh:9.0f}s | best={val_best[name]:9.0f}s ({winner})",
            flush=True,
        )
    BASE_CACHE.parent.mkdir(parents=True, exist_ok=True)
    BASE_CACHE.write_text(
        json.dumps(
            {
                "val_seeds": VAL_SEEDS,
                "train_seeds": TRAIN_SEED_POOL,
                "val_best": val_best,
                "train_best": {k: {str(sk): sv for sk, sv in d.items()} for k, d in train_best.items()},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[cma-es] Baselines cached in {time.perf_counter() - t0:.1f}s -> {BASE_CACHE.name}", flush=True)
    return val_best, train_best


@torch.no_grad()
def eval_population_on_bucket(
    env: ir_py.IrDivisionVecEnv,
    policy: FactoredGnnPolicy,
    thetas: np.ndarray,
    seed: int,
) -> list[dict]:
    P = thetas.shape[0]
    obs = env.reset(seeds=[seed] * P)
    done = np.zeros(P, dtype=bool)
    summaries = [None] * P
    while not done.all():
        acts = policy.act_batch_population(obs, thetas, active_mask=~done)
        obs, _rew, term, _trunc, infos = env.step(acts)
        for i in range(P):
            if term[i] and not done[i] and infos[i] is not None:
                done[i] = True
                summaries[i] = infos[i]
    return summaries


@torch.no_grad()
def run_validation(
    policy: FactoredGnnPolicy,
    theta: np.ndarray,
    val_envs: dict[str, ir_py.IrDivisionVecEnv],
    val_best: dict[str, float],
) -> tuple[float, float, dict[str, dict], bool]:
    policy.set_theta(theta)
    res: dict[str, dict] = {}
    safe = True
    bucket_deltas: list[float] = []

    def _eval_one(name: str) -> tuple[float, dict]:
        env = val_envs[name]
        obs = env.reset(seeds=VAL_SEEDS)
        n = len(VAL_SEEDS)
        done = np.zeros(n, dtype=bool)
        sums = [None] * n
        while not done.all():
            acts = policy.act_batch(obs, active_mask=~done)
            obs, _rew, term, _trunc, infos = env.step(acts)
            for i in range(n):
                if term[i] and not done[i] and infos[i] is not None:
                    done[i] = True
                    sums[i] = infos[i]
        pwd = float(np.mean([s["priority_weighted_delay_s"] for s in sums]))
        comp = float(np.mean([s["completion_rate"] for s in sums]))
        spads = int(sum(s["spads"] for s in sums))
        colls = int(sum(s["collisions"] for s in sums))
        hviol = int(sum(s["handoff_violations"] for s in sums))
        delta = (pwd - val_best[name]) / max(val_best[name], 1e-6)
        return delta, {
            "pwd": pwd,
            "vs_best_base": delta,
            "comp": comp,
            "spads": spads,
            "collisions": colls,
            "handoff_viol": hviol,
        }

    for name, *_ in CORE_BUCKETS:
        d, r = _eval_one(name)
        res[name] = r
        bucket_deltas.append(d)
        if r["spads"] > 0 or r["collisions"] > 0 or r["handoff_viol"] > 0 or r["comp"] < 0.9999:
            safe = False

    fog_ds = []
    for name, *_ in FOG_BUCKETS:
        d, r = _eval_one(name)
        res[name] = r
        fog_ds.append(d)
        if r["spads"] > 0 or r["collisions"] > 0 or r["handoff_viol"] > 0 or r["comp"] < 0.9999:
            safe = False
    bucket_deltas.append(float(np.mean(fog_ds)))

    return minimax_loss(bucket_deltas), float(np.mean(bucket_deltas)), res, safe


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generations", type=int, default=28)
    parser.add_argument("--popsize", type=int, default=8)
    parser.add_argument("--sigma", type=float, default=0.08)
    parser.add_argument("--val-every", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2028)
    args = parser.parse_args()

    torch.set_num_threads(1)
    device = torch.device("cpu")

    policy = FactoredGnnPolicy(
        backbone_ckpt_path=BACKBONE_CKPT,
        coord_dim=ir_py.F_COORD,
        node_dim=ir_py.F_NODE,
        focal_dim=ir_py.F_FOCAL,
        theta=default_init_theta(),
        device=device,
    )
    print(
        f"[cma-es] Delay-Aware Factored GNN ({N_FACTORED_PARAMS} params) | gens={args.generations} | "
        f"lambda={args.popsize} (mu={args.popsize//2}) | sigma0={args.sigma} | val_every={args.val_every}",
        flush=True,
    )

    verify_gen0_h1_parity(policy)
    val_best, train_best = load_or_compute_baselines()

    train_envs = {}
    val_envs = {}
    for name, bpath, frt, reg, preset, disr in CORE_BUCKETS + FOG_BUCKETS:
        train_envs[name] = ir_py.IrDivisionVecEnv(
            bpath,
            DELAY_PROFILE,
            num_envs=args.popsize,
            regime=reg,
            enable_freight=True,
            freight_per_day=frt,
            enable_tsrs=True,
            enable_disruptions=disr,
            stress_preset=preset,
            base_seed=0,
            auto_reset=False,
        )
        val_envs[name] = ir_py.IrDivisionVecEnv(
            bpath,
            DELAY_PROFILE,
            num_envs=len(VAL_SEEDS),
            regime=reg,
            enable_freight=True,
            freight_per_day=frt,
            enable_tsrs=True,
            enable_disruptions=disr,
            stress_preset=preset,
            base_seed=VAL_SEEDS[0],
            auto_reset=False,
        )

    init_theta = default_init_theta()
    base_loss, base_mean, base_buckets, base_safe = run_validation(policy, init_theta, val_envs, val_best)
    print(
        f"[cma-es] Gen 00 (H1_DelayAware init): VAL_loss={base_loss*100:+.3f}% mean={base_mean*100:+.3f}% "
        f"(safe={base_safe}) | "
        + " | ".join(f"{k}={v['vs_best_base']*100:+.2f}%" for k, v in base_buckets.items()),
        flush=True,
    )

    best_val_loss = base_loss
    best_theta = init_theta.copy()
    best_gen = 0
    if base_safe:
        policy.set_theta(best_theta)
        policy.save_checkpoint(
            OUT_CKPT,
            extra={"generation": 0, "val_loss": best_val_loss, "val_mean": base_mean, "val_buckets": base_buckets},
        )

    es = HansenCMAES(init_theta, sigma=args.sigma, popsize=args.popsize, seed=args.seed)
    t0 = time.perf_counter()
    history = {
        "n_params": N_FACTORED_PARAMS,
        "popsize": args.popsize,
        "sigma0": args.sigma,
        "base_val_loss": base_loss,
        "base_val_mean": base_mean,
        "val_best_pwds": val_best,
        "generations": [],
    }

    for gen in range(1, args.generations + 1):
        tg0 = time.perf_counter()
        train_seed = TRAIN_SEED_POOL[(gen - 1) % len(TRAIN_SEED_POOL)]
        fog_spec = FOG_BUCKETS[0] if (gen % 2 == 1) else FOG_BUCKETS[1]
        active_buckets = CORE_BUCKETS + [fog_spec]

        thetas, _z = es.ask()
        bucket_deltas = np.zeros((len(active_buckets), args.popsize), dtype=np.float64)
        penalties = np.zeros(args.popsize, dtype=np.float64)

        for b_idx, (bname, *_rest) in enumerate(active_buckets):
            best_b = train_best[bname][train_seed]
            sums = eval_population_on_bucket(train_envs[bname], policy, thetas, train_seed)
            for i, s in enumerate(sums):
                bucket_deltas[b_idx, i] = (float(s["priority_weighted_delay_s"]) - best_b) / max(best_b, 1e-6)
                if s["spads"] > 0 or s["collisions"] > 0 or s["handoff_violations"] > 0:
                    penalties[i] += 10.0
                if s["completion_rate"] < 0.9999:
                    penalties[i] += 10.0 * (1.0 - float(s["completion_rate"]))

        losses = np.array(
            [minimax_loss(bucket_deltas[:, i]) + penalties[i] for i in range(args.popsize)],
            dtype=np.float64,
        )
        best_cand_idx = int(np.argmin(losses))
        best_cand_theta = thetas[best_cand_idx].copy()
        es.tell(thetas, losses)

        gen_wall = time.perf_counter() - tg0
        rec = {
            "gen": gen,
            "train_seed": train_seed,
            "fog_bucket": fog_spec[0],
            "wall_s": round(gen_wall, 2),
            "sigma": round(es.sigma, 4),
            "tr_best_loss": float(losses[best_cand_idx]),
            "tr_mean_loss": float(np.mean(losses)),
            "tr_best_delta": float(np.mean(bucket_deltas[:, best_cand_idx])),
        }

        if gen % args.val_every == 0 or gen == args.generations:
            v_theta = es.mean.astype(np.float32)
            v_loss, v_mean, v_buckets, v_safe = run_validation(policy, v_theta, val_envs, val_best)
            src = "mean"
            if gen == args.generations:
                c_loss, c_mean, c_buckets, c_safe = run_validation(policy, best_cand_theta, val_envs, val_best)
                if c_safe and (not v_safe or c_loss < v_loss):
                    v_loss, v_mean, v_buckets, v_safe, v_theta, src = (
                        c_loss, c_mean, c_buckets, c_safe, best_cand_theta, "cand"
                    )

            rec["val_loss"] = v_loss
            rec["val_mean"] = v_mean
            rec["val_safe"] = v_safe
            rec["val_src"] = src
            rec["val_buckets"] = v_buckets

            improved = v_safe and (v_loss < best_val_loss)
            if improved:
                best_val_loss = v_loss
                best_theta = v_theta.copy()
                best_gen = gen
                policy.set_theta(best_theta)
                policy.save_checkpoint(
                    OUT_CKPT,
                    extra={
                        "generation": gen,
                        "val_loss": best_val_loss,
                        "val_mean": v_mean,
                        "val_buckets": v_buckets,
                        "val_src": src,
                    },
                )
            tag = " *NEW BEST*" if improved else ""
            print(
                f"[cma-es] Gen {gen:02d}/{args.generations} (s={train_seed:3d}, {fog_spec[0]:<13s}) | "
                f"wall={gen_wall:5.1f}s | sig={es.sigma:.3f} | tr={losses[best_cand_idx]*100:+.2f}% | "
                f"VAL({src})={v_loss*100:+.3f}% mean={v_mean*100:+.3f}% (safe={v_safe}) | "
                + " | ".join(f"{k}={v['vs_best_base']*100:+.2f}%" for k, v in v_buckets.items())
                + tag,
                flush=True,
            )
        else:
            print(
                f"[cma-es] Gen {gen:02d}/{args.generations} (s={train_seed:3d}, {fog_spec[0]:<13s}) | "
                f"wall={gen_wall:5.1f}s | sig={es.sigma:.3f} | tr_best={losses[best_cand_idx]*100:+.3f}% "
                f"tr_mean={np.mean(losses)*100:+.3f}% | best_d={np.mean(bucket_deltas[:, best_cand_idx])*100:+.2f}%",
                flush=True,
            )
        history["generations"].append(rec)

    total_wall = time.perf_counter() - t0
    history["total_wall_s"] = round(total_wall, 2)
    history["best_gen"] = best_gen
    history["best_val_loss"] = best_val_loss
    history["best_theta"] = {n: round(float(v), 4) for n, v in zip(PARAM_NAMES, best_theta)}
    METRICS_OUT.parent.mkdir(parents=True, exist_ok=True)
    METRICS_OUT.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(
        f"\n[cma-es] Complete in {total_wall/60.0:.2f} min | best_gen={best_gen} | "
        f"VAL_loss: {base_loss*100:+.3f}% -> {best_val_loss*100:+.3f}% | ckpt -> {OUT_CKPT}",
        flush=True,
    )


if __name__ == "__main__":
    main()
