#!/usr/bin/env python3
"""
Supervised Distillation + 1-Round DAgger Training for `HierarchicalDivisionAgent` (`best_multidiv_gnn.pt`).

Trains strictly on the 3 standalone divisions (ER Howrah, ER Sealdah, SER Kharagpur; seeds 1000..1099 & 1100..1119)
with `greater_kolkata_mega.bin` strictly held out. Warm-starts from `best_multidiv_gnn.pt` (12->18 compat),
unfreezes both CoordinatorPolicy and LocalGnnActorCritic, and distills:
  - Level 1: Outage-Aware Coordinator
  - Level 2 (SL Token / Converging Merge): Yield (2/4) when `conflict_opponent_priority_diff > 0.05`
  - Level 2 (Loop Junction): Delay-Aware Freight-vs-EMU `T2` rule
"""

from __future__ import annotations

import copy
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

import ir_py
from hierarchical_model import HierarchicalDivisionAgent

ROOT = Path(__file__).resolve().parent.parent
DELAY_PROFILE = str(ROOT / "data" / "corridors" / "hwh_bwn_delay_profile.json")
INIT_CKPT = ROOT / "rl" / "checkpoints" / "best_multidiv_gnn.pt"
OUT_CKPT = ROOT / "rl" / "checkpoints" / "best_multidiv_gnn.pt"

HOWRAH_BIN = str(ROOT / "data" / "corridors" / "howrah_division_full.bin")
SEALDAH_BIN = str(ROOT / "data" / "corridors" / "sealdah_division.bin")
KGP_BIN = str(ROOT / "data" / "corridors" / "kharagpur_division.bin")

# (name, bin_path, freight, regime, stress_preset, enable_disruptions, train_seeds, dagger_seeds)
TRAIN_BUCKETS = [
    ("howrah_normal", HOWRAH_BIN, 80, "normal", "none", False, [1000, 1001, 1002, 1003], [1100, 1101]),
    ("howrah_outage", HOWRAH_BIN, 80, "normal", "chord_outage_3h", True, [1004, 1005, 1006, 1007], [1102, 1103]),
    ("howrah_fog", HOWRAH_BIN, 80, "winter_fog", "none", False, [1008, 1009, 1010, 1011], [1104, 1105]),
    ("sealdah_normal", SEALDAH_BIN, 30, "normal", "none", False, [1020, 1021, 1022, 1023], [1106, 1107]),
    ("sealdah_fog", SEALDAH_BIN, 30, "winter_fog", "none", False, [1024, 1025], [1108, 1109]),
    ("kgp_normal", KGP_BIN, 90, "normal", "none", False, [1030, 1031, 1032, 1033], [1110, 1111]),
    ("kgp_fog", KGP_BIN, 90, "winter_fog", "none", False, [1034, 1035, 1036, 1037], [1112, 1113]),
]


def teacher_actions_batch(obs: dict, active_mask: np.ndarray) -> np.ndarray:
    """Computes exact Teacher actions (Outage-Aware Coord + SL/Merge Yield + T2 Loop Rule)."""
    levels = obs["decision_level"]
    cm = obs["coord_mask"]
    cf = obs["coord_feats"]
    mk = obs["action_mask"]
    ff = obs["focal_feats"]
    n = len(levels)
    acts = np.zeros(n, dtype=np.int64)

    for i in range(n):
        if not active_mask[i]:
            continue
        if levels[i] == 1:
            if cf[i, 4] > 0.5 and cf[i, 12] <= 0.5 and cm[i, 1]:
                acts[i] = 1
            elif cm[i, 0]:
                acts[i] = 0
            else:
                acts[i] = 1
            continue

        m = mk[i]
        ctx = float(ff[i, 17])
        if ctx > 0.25:
            # Contested Single-Line Token (1.0) or Converging Merge (0.5)
            opp_diff = float(ff[i, 16])
            if m[0] and m[2]:
                acts[i] = 2 if opp_diff > 0.05 else 0
            elif m[3] and m[4]:
                acts[i] = 4 if opp_diff > 0.05 else 3
            elif m[0]:
                acts[i] = 0
            elif m[3]:
                acts[i] = 3
            elif m[1]:
                acts[i] = 1
            elif m[4]:
                acts[i] = 4
            else:
                acts[i] = 2
            continue

        # Loop Junction (ctx == 0.0): exact T2 rule
        prio = float(ff[i, 0])
        focal_delay = float(ff[i, 2])
        gap_norm = float(ff[i, 3])
        faster_prio = float(ff[i, 4])
        hold_norm = float(ff[i, 6])
        faster_delay = float(ff[i, 11])

        if prio < 0.25:
            allow = faster_delay >= -0.15
        else:
            allow = (faster_delay > 0.03) and (focal_delay < faster_delay + 0.05)

        faster_close = allow and (faster_prio > prio + 0.05) and (gap_norm < 0.45)
        if m[0] or m[1]:
            if faster_close and m[1]:
                acts[i] = 1
            elif m[0]:
                acts[i] = 0
            elif m[1]:
                acts[i] = 1
            else:
                acts[i] = 2
        else:
            if allow and (faster_prio > prio + 0.05) and (gap_norm < 0.25) and (hold_norm < 0.6) and m[4]:
                acts[i] = 4
            elif m[3]:
                acts[i] = 3
            else:
                acts[i] = 4

    return acts


@torch.no_grad()
def collect_bucket_transitions(
    bin_path: str,
    freight: int,
    regime: str,
    preset: str,
    disruptions: bool,
    seeds: list[int],
    rollout_agent: HierarchicalDivisionAgent | None = None,
    device: torch.device | None = None,
) -> tuple[dict[str, list], dict[str, list]]:
    """Rolls out either Teacher (if rollout_agent is None) or Student (DAgger), always labeling with Teacher."""
    env = ir_py.IrDivisionVecEnv(
        bin_path,
        DELAY_PROFILE,
        num_envs=len(seeds),
        regime=regime,
        enable_freight=True,
        freight_per_day=freight,
        enable_tsrs=True,
        enable_disruptions=disruptions,
        stress_preset=preset,
        base_seed=seeds[0],
        auto_reset=False,
    )
    obs = env.reset(seeds=seeds)
    done = np.zeros(len(seeds), dtype=bool)

    coord_buf = {"cf": [], "cm": [], "y": []}
    local_buf = {"nf": [], "am": [], "ff": [], "mk": [], "y": [], "head_tag": []}
    # head_tag: 0 = Loop Entry (m0 & m1), 1 = Loop Hold (m3 & m4, ctx<=0.25), 2 = SL/Merge (ctx>0.25)

    while not done.all():
        active = ~done
        t_acts = teacher_actions_batch(obs, active)

        levels = obs["decision_level"]
        cm = obs["coord_mask"]
        mk = obs["action_mask"]
        ff = obs["focal_feats"]

        for i in range(len(seeds)):
            if done[i]:
                continue
            if levels[i] == 1:
                if int(cm[i].sum()) >= 2:
                    coord_buf["cf"].append(obs["coord_feats"][i].copy())
                    coord_buf["cm"].append(cm[i].copy())
                    coord_buf["y"].append(int(t_acts[i]))
            else:
                if int(mk[i].sum()) >= 2:
                    ctx = float(ff[i, 17])
                    if ctx > 0.25:
                        tag = 2
                    elif mk[i, 0] and mk[i, 1]:
                        tag = 0
                    else:
                        tag = 1
                    local_buf["nf"].append(obs["node_feats"][i].copy())
                    local_buf["am"].append(obs["adj_mask"][i].copy())
                    local_buf["ff"].append(ff[i].copy())
                    local_buf["mk"].append(mk[i].copy())
                    local_buf["y"].append(int(t_acts[i]))
                    local_buf["head_tag"].append(tag)

        if rollout_agent is not None:
            step_acts = rollout_agent.act_batch(obs, device, deterministic=True)
        else:
            step_acts = t_acts

        obs, _rew, term, _trunc, infos = env.step(step_acts)
        for i in range(len(seeds)):
            if term[i] and not done[i] and infos[i] is not None:
                done[i] = True

    return coord_buf, local_buf


def merge_buffers(buf_list: list[dict[str, list]]) -> dict[str, np.ndarray]:
    out = {}
    keys = buf_list[0].keys()
    for k in keys:
        items = []
        for b in buf_list:
            items.extend(b[k])
        out[k] = np.asarray(items)
    return out


def compute_sample_weights(y: np.ndarray, head_tag: np.ndarray | None = None) -> np.ndarray:
    """Inverse-frequency weighting per (head_tag, class) so rare critical actions achieve >=98% accuracy."""
    n = len(y)
    w = np.ones(n, dtype=np.float32)
    if head_tag is None:
        # Coordinator (actions 0, 1)
        for c in np.unique(y):
            cnt = int(np.sum(y == c))
            w[y == c] = float(n) / (2.0 * max(cnt, 1))
    else:
        # Weight each (head_tag, action) pair inversely to its count, capped to avoid extreme gradients
        pairs = head_tag * 10 + y
        uniq = np.unique(pairs)
        for p in uniq:
            cnt = int(np.sum(pairs == p))
            w[pairs == p] = np.clip(float(n) / (len(uniq) * max(cnt, 1)), 0.25, 25.0)
    return w / np.mean(w)


def train_supervised(
    agent: HierarchicalDivisionAgent,
    coord_data: dict[str, np.ndarray],
    local_data: dict[str, np.ndarray],
    device: torch.device,
    epochs: int,
    lr: float,
    batch_size: int = 256,
    label: str = "Round 0",
) -> None:
    agent.train()
    for p in agent.parameters():
        p.requires_grad_(True)

    # 90/10 train/val split
    rng = np.random.default_rng(42)
    nc = len(coord_data["y"])
    nl = len(local_data["y"])
    c_perm = rng.permutation(nc)
    l_perm = rng.permutation(nl)
    c_val_n = max(1, nc // 10)
    l_val_n = max(1, nl // 10)
    c_tr, c_va = c_perm[c_val_n:], c_perm[:c_val_n]
    l_tr, l_va = l_perm[l_val_n:], l_perm[:l_val_n]

    c_w = compute_sample_weights(coord_data["y"][c_tr])
    l_w = compute_sample_weights(local_data["y"][l_tr], local_data["head_tag"][l_tr])

    # Pre-move tensors to device
    cf_tr = torch.as_tensor(coord_data["cf"][c_tr], dtype=torch.float32, device=device)
    cm_tr = torch.as_tensor(coord_data["cm"][c_tr], dtype=torch.bool, device=device)
    cy_tr = torch.as_tensor(coord_data["y"][c_tr], dtype=torch.long, device=device)
    cw_tr = torch.as_tensor(c_w, dtype=torch.float32, device=device)

    nf_tr = torch.as_tensor(local_data["nf"][l_tr], dtype=torch.float32, device=device)
    am_tr = torch.as_tensor(local_data["am"][l_tr], dtype=torch.float32, device=device)
    ff_tr = torch.as_tensor(local_data["ff"][l_tr], dtype=torch.float32, device=device)
    mk_tr = torch.as_tensor(local_data["mk"][l_tr], dtype=torch.bool, device=device)
    ly_tr = torch.as_tensor(local_data["y"][l_tr], dtype=torch.long, device=device)
    lw_tr = torch.as_tensor(l_w, dtype=torch.float32, device=device)

    opt = torch.optim.AdamW(agent.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    for ep in range(1, epochs + 1):
        agent.train()
        # Coordinator steps
        perm_c = torch.randperm(len(c_tr), device=device)
        for s in range(0, len(c_tr), batch_size):
            idx = perm_c[s : s + batch_size]
            logits, _ = agent.coordinator(cf_tr[idx], cm_tr[idx])
            loss = (F.cross_entropy(logits, cy_tr[idx], reduction="none") * cw_tr[idx]).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.coordinator.parameters(), 2.0)
            opt.step()

        # Local GNN steps
        perm_l = torch.randperm(len(l_tr), device=device)
        for s in range(0, len(l_tr), batch_size):
            idx = perm_l[s : s + batch_size]
            logits, _ = agent.local_gnn(nf_tr[idx], am_tr[idx], ff_tr[idx], mk_tr[idx])
            loss = (F.cross_entropy(logits, ly_tr[idx], reduction="none") * lw_tr[idx]).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.local_gnn.parameters(), 2.0)
            opt.step()

        sched.step()

    # Evaluate per-head validation accuracy
    agent.eval()
    with torch.no_grad():
        cf_va = torch.as_tensor(coord_data["cf"][c_va], dtype=torch.float32, device=device)
        cm_va = torch.as_tensor(coord_data["cm"][c_va], dtype=torch.bool, device=device)
        cy_va = coord_data["y"][c_va]
        c_pred = agent.coordinator(cf_va, cm_va)[0].argmax(dim=-1).cpu().numpy()
        c_acc = float(np.mean(c_pred == cy_va)) * 100.0
        c_reroute_mask = cy_va == 1
        c_rr_acc = (
            float(np.mean(c_pred[c_reroute_mask] == 1)) * 100.0
            if c_reroute_mask.any()
            else 100.0
        )

        # Batched local val
        l_preds = []
        for s in range(0, len(l_va), 512):
            sl = l_va[s : s + 512]
            nf_b = torch.as_tensor(local_data["nf"][sl], dtype=torch.float32, device=device)
            am_b = torch.as_tensor(local_data["am"][sl], dtype=torch.float32, device=device)
            ff_b = torch.as_tensor(local_data["ff"][sl], dtype=torch.float32, device=device)
            mk_b = torch.as_tensor(local_data["mk"][sl], dtype=torch.bool, device=device)
            l_preds.append(agent.local_gnn(nf_b, am_b, ff_b, mk_b)[0].argmax(dim=-1).cpu().numpy())
        l_pred = np.concatenate(l_preds)
        ly_va = local_data["y"][l_va]
        ht_va = local_data["head_tag"][l_va]

        def acc_for(mask: np.ndarray) -> tuple[float, int]:
            cnt = int(mask.sum())
            return (float(np.mean(l_pred[mask] == ly_va[mask])) * 100.0 if cnt > 0 else 100.0), cnt

        le_acc, le_n = acc_for(ht_va == 0)
        lh_acc, lh_n = acc_for(ht_va == 1)
        sl_acc, sl_n = acc_for(ht_va == 2)
        print(
            f"[distill] {label} val accuracy | Coord={c_acc:.2f}% (reroute={c_rr_acc:.2f}%, n={len(c_va)}) | "
            f"LoopEntry={le_acc:.2f}% (n={le_n}) | LoopHold={lh_acc:.2f}% (n={lh_n}) | "
            f"SL/Merge={sl_acc:.2f}% (n={sl_n})",
            flush=True,
        )


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[distill] Device={device} | Collecting Round-0 teacher dataset across 3 standalone divisions ...", flush=True)

    torch.set_num_threads(1)
    coord_bufs, local_bufs = [], []
    for name, bpath, frt, reg, preset, disr, tr_seeds, _dg_seeds in TRAIN_BUCKETS:
        cb, lb = collect_bucket_transitions(bpath, frt, reg, preset, disr, tr_seeds)
        coord_bufs.append(cb)
        local_bufs.append(lb)
        print(
            f"  [collect-r0] {name:<15s}: coord={len(cb['y']):4d} | local={len(lb['y']):5d}",
            flush=True,
        )

    coord_data = merge_buffers(coord_bufs)
    local_data = merge_buffers(local_bufs)
    print(
        f"[distill] Round-0 dataset: coord={len(coord_data['y'])} | local={len(local_data['y'])} "
        f"(SL/Merge={(local_data['head_tag']==2).sum()}) in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    # Warm-start from best_multidiv_gnn.pt (12->18 compat)
    agent = HierarchicalDivisionAgent(
        coord_dim=ir_py.F_COORD,
        node_dim=ir_py.F_NODE,
        focal_dim=ir_py.F_FOCAL,
    ).to(device)
    ckpt = torch.load(INIT_CKPT, map_location=device, weights_only=False)
    agent.load_state_dict_compat(ckpt["agent_state_dict"])

    if device.type == "cpu":
        torch.set_num_threads(6)
    train_supervised(agent, coord_data, local_data, device, epochs=25, lr=1e-3, label="Round 0 (25 ep)")

    # 1 DAgger round on fresh seeds 1100..1119
    print("[distill] Running DAgger Round 1 rollout (fresh seeds 1100..1113) ...", flush=True)
    if device.type == "cpu":
        torch.set_num_threads(1)
    agent.eval()
    for name, bpath, frt, reg, preset, disr, _tr_seeds, dg_seeds in TRAIN_BUCKETS:
        cb, lb = collect_bucket_transitions(
            bpath, frt, reg, preset, disr, dg_seeds, rollout_agent=agent, device=device
        )
        coord_bufs.append(cb)
        local_bufs.append(lb)
        print(
            f"  [dagger-r1]  {name:<15s}: coord={len(cb['y']):4d} | local={len(lb['y']):5d}",
            flush=True,
        )

    coord_all = merge_buffers(coord_bufs)
    local_all = merge_buffers(local_bufs)
    print(
        f"[distill] Combined DAgger dataset: coord={len(coord_all['y'])} | local={len(local_all['y'])}",
        flush=True,
    )

    if device.type == "cpu":
        torch.set_num_threads(6)
    train_supervised(agent, coord_all, local_all, device, epochs=10, lr=3e-4, label="DAgger R1 (10 ep)")

    OUT_CKPT.parent.mkdir(parents=True, exist_ok=True)
    agent_cpu = copy.deepcopy(agent).to(torch.device("cpu"))
    agent_cpu.eval()
    torch.save(
        {
            "agent_state_dict": agent_cpu.state_dict(),
            "focal_dim": ir_py.F_FOCAL,
            "method": "supervised_distillation_dagger",
        },
        OUT_CKPT,
    )
    size_kib = OUT_CKPT.stat().st_size / 1024.0
    print(
        f"[distill] Saved distilled checkpoint -> {OUT_CKPT} ({size_kib:.1f} KiB) in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
