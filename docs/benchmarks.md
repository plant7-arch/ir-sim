# Benchmarks, Policy Architecture & Runtime

Full 5-policy evaluation results, learned dispatcher details, and Rust runtime measurements for `ir-sim`.

## Policy overview

| Policy | Checkpoint / implementation | Training scope |
| :--- | :--- | :--- |
| `FCFS` | Rust baseline (`crates/ir-sim`) | First-come, first-served route clearing |
| `Heuristic-Priority` | Rust baseline (`crates/ir-sim`) | Priority-weighted overtaking and loop-entry heuristic |
| `Heuristic-StaticReroute` | Rust baseline (`crates/ir-sim`) | Priority heuristic plus static outage rerouting |
| `Core-Trained GNN` | `rl/checkpoints/best_hierarchical_gnn.pt` (252 KiB) | Trained only on 240.45 km (3 Howrah corridors), evaluated zero-shot |
| `Distilled GNN + Rollout` | `rl/checkpoints/best_multidiv_gnn.pt` (254 KiB) | Trained strictly on the 3 standalone divisions (Mega-Network held out) via supervised distillation + 1-round DAgger (`rl/train_distill_gnn.py`, >= 99.5% per-head accuracy) |

At inference time, `Distilled GNN + Rollout` pairs the unified `HierarchicalDivisionAgent` (`F_FOCAL = 18`, explicit Single-Line Token Priority and Converging-Junction Merge control) with a division-agnostic 30-minute counterfactual rollout verifier (`IrDivisionVecEnv.rollout_verify_batch`) on Level-1 Coordinator reroutes and density-gated Level-2 loop entries (`platoon_behind_weight > 0.30` or `0 < ahead_gap_norm < 0.35`).

## Evaluation protocol

- **Suite A (3 standalone uncapped divisions)**: 10 held-out seeds (`5000..5009`), Normal + TSRs.
- **Suite B (strictly held-out 2,393.71 km Greater Kolkata Mega-Network)**: 5 held-out seeds (`6000..6004`) across 5 stress scenarios.
- **Metrics**:
  - `PWD`: Priority-Weighted Delay (seconds, lower is better).
  - `Exp p50 / p90`: Median and 90th-percentile Express train delay.
  - `Rert` / `Ovtk`: Reroutes and loop overtakes executed per 24h replay.
  - `SLy / Mrgy`: Single-Line token yields and Converging-Junction merge yields.
  - `Comp`: Train completion rate (`100.0%` across every policy and seed).
  - `S/C/H`: SPADs / Collisions / Handoff violations (`0/0/0` across every policy and seed).

## Suite A: 3 Uncapped Divisions (10 Held-Out Seeds `5000..5009`, Normal + TSRs)

| Division | Policy | PWD | vs FCFS | vs Heur | vs StatR | Exp p50 / p90 | SLy / Mrgy | Comp | S/C/H |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ER Howrah | FCFS | 2,572,178 s | +0.00% | +1.42% | +1.42% | -247 s / 4,502 s | 0.0 / 0.0 | 100.0% | 0/0/0 |
| ER Howrah | Heuristic-Priority | 2,536,201 s | -1.40% | +0.00% | +0.00% | -319 s / 4,077 s | 0.0 / 0.0 | 100.0% | 0/0/0 |
| ER Howrah | Heuristic-StaticReroute | 2,536,201 s | -1.40% | +0.00% | +0.00% | -319 s / 4,077 s | 0.0 / 0.0 | 100.0% | 0/0/0 |
| ER Howrah | Core-Trained GNN | 2,537,066 s | -1.37% | +0.03% | +0.03% | -337 s / 4,031 s | 0.0 / 0.0 | 100.0% | 0/0/0 |
| ER Howrah | **Distilled GNN + Rollout** | **2,420,740 s** | **-5.89%** | **-4.55%** | **-4.55%** | -343 s / 3,838 s | 2.7 / 0.0 | 100.0% | 0/0/0 |
| ER Sealdah | FCFS | 4,030,219 s | +0.00% | -0.64% | -0.64% | -781 s / 2,739 s | 0.0 / 0.0 | 100.0% | 0/0/0 |
| ER Sealdah | Heuristic-Priority | 4,056,144 s | +0.64% | +0.00% | +0.00% | -765 s / 2,695 s | 0.0 / 0.0 | 100.0% | 0/0/0 |
| ER Sealdah | Heuristic-StaticReroute | 4,056,144 s | +0.64% | +0.00% | +0.00% | -765 s / 2,695 s | 0.0 / 0.0 | 100.0% | 0/0/0 |
| ER Sealdah | Core-Trained GNN | 4,037,270 s | +0.17% | -0.47% | -0.47% | -746 s / 2,608 s | 0.0 / 0.0 | 100.0% | 0/0/0 |
| ER Sealdah | **Distilled GNN + Rollout** | **4,017,737 s** | **-0.31%** | **-0.95%** | **-0.95%** | -781 s / 2,653 s | 0.0 / 0.0 | 100.0% | 0/0/0 |
| SER Kharagpur | FCFS | 516,875 s | +0.00% | +3.10% | +3.10% | -656 s / 3,255 s | 0.0 / 0.0 | 100.0% | 0/0/0 |
| SER Kharagpur | Heuristic-Priority | 501,341 s | -3.01% | +0.00% | +0.00% | -732 s / 3,118 s | 0.0 / 0.0 | 100.0% | 0/0/0 |
| SER Kharagpur | Heuristic-StaticReroute | 501,341 s | -3.01% | +0.00% | +0.00% | -732 s / 3,118 s | 0.0 / 0.0 | 100.0% | 0/0/0 |
| SER Kharagpur | Core-Trained GNN | 503,013 s | -2.68% | +0.33% | +0.33% | -730 s / 3,123 s | 0.0 / 0.0 | 100.0% | 0/0/0 |
| SER Kharagpur | **Distilled GNN + Rollout** | **498,648 s** | **-3.53%** | **-0.54%** | **-0.54%** | -709 s / 3,152 s | 18.7 / 0.0 | 100.0% | 0/0/0 |

## Suite B: Strictly Held-Out 2,393.71 km Greater Kolkata Network (Seeds `6000..6004`)

| Scenario | Policy | PWD | vs FCFS | vs Heur | vs StatR | Exp p50 / p90 | Rert | Ovtk | SLy / Mrgy | Comp | S/C/H |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Mega: Normal + TSRs | FCFS | 6,683,592 s | +0.00% | +0.92% | +0.92% | -509 s / 4,075 s | 36.4 | 492.8 | 0.0 / 0.0 | 100.0% | 0/0/0 |
| Mega: Normal + TSRs | Heuristic-Priority | 6,622,446 s | -0.91% | +0.00% | +0.00% | -595 s / 3,499 s | 36.4 | 846.2 | 0.0 / 0.0 | 100.0% | 0/0/0 |
| Mega: Normal + TSRs | Heuristic-StaticReroute | 6,622,446 s | -0.91% | +0.00% | +0.00% | -595 s / 3,499 s | 36.4 | 846.2 | 0.0 / 0.0 | 100.0% | 0/0/0 |
| Mega: Normal + TSRs | Core-Trained GNN | 6,624,637 s | -0.88% | +0.03% | +0.03% | -601 s / 3,471 s | 36.4 | 820.2 | 0.0 / 0.0 | 100.0% | 0/0/0 |
| Mega: Normal + TSRs | **Distilled GNN + Rollout** | **6,347,256 s** | **-5.03%** | **-4.16%** | **-4.16%** | -600 s / 2,973 s | 31.4 | 640.8 | 16.8 / 104.8 | 100.0% | 0/0/0 |
| Mega: DKAE Outage 3h | FCFS | 7,384,760 s | +0.00% | +0.67% | +2.80% | -475 s / 4,228 s | 37.6 | 496.4 | 0.0 / 0.0 | 100.0% | 0/0/0 |
| Mega: DKAE Outage 3h | Heuristic-Priority | 7,335,780 s | -0.66% | +0.00% | +2.12% | -577 s / 3,690 s | 37.8 | 860.8 | 0.0 / 0.0 | 100.0% | 0/0/0 |
| Mega: DKAE Outage 3h | Heuristic-StaticReroute | 7,183,745 s | -2.72% | -2.07% | +0.00% | -585 s / 3,586 s | 38.4 | 856.8 | 0.0 / 0.0 | 100.0% | 0/0/0 |
| Mega: DKAE Outage 3h | Core-Trained GNN | 7,208,113 s | -2.39% | -1.74% | +0.34% | -580 s / 3,591 s | 39.6 | 829.0 | 0.0 / 0.0 | 100.0% | 0/0/0 |
| Mega: DKAE Outage 3h | **Distilled GNN + Rollout** | **6,713,135 s** | **-9.09%** | **-8.49%** | **-6.55%** | -603 s / 3,215 s | 31.4 | 644.0 | 16.8 / 140.2 | 100.0% | 0/0/0 |
| Mega: Winter Fog | FCFS | 12,677,068 s | +0.00% | +0.42% | +0.42% | 165 s / 5,861 s | 38.4 | 553.6 | 0.0 / 0.0 | 100.0% | 0/0/0 |
| Mega: Winter Fog | Heuristic-Priority | 12,624,020 s | -0.42% | +0.00% | +0.00% | 32 s / 5,211 s | 38.4 | 940.0 | 0.0 / 0.0 | 100.0% | 0/0/0 |
| Mega: Winter Fog | Heuristic-StaticReroute | 12,624,020 s | -0.42% | +0.00% | +0.00% | 32 s / 5,211 s | 38.4 | 940.0 | 0.0 / 0.0 | 100.0% | 0/0/0 |
| Mega: Winter Fog | Core-Trained GNN | 12,649,804 s | -0.22% | +0.20% | +0.20% | 16 s / 5,214 s | 38.4 | 919.2 | 0.0 / 2.4 | 100.0% | 0/0/0 |
| Mega: Winter Fog | **Distilled GNN + Rollout** | **12,253,442 s** | **-3.34%** | **-2.94%** | **-2.94%** | 7 s / 4,762 s | 33.0 | 706.4 | 20.0 / 82.0 | 100.0% | 0/0/0 |
| Mega: Severe TSR 4h | FCFS | 8,994,497 s | +0.00% | +0.09% | +0.09% | -554 s / 3,732 s | 36.8 | 513.2 | 0.0 / 0.0 | 100.0% | 0/0/0 |
| Mega: Severe TSR 4h | Heuristic-Priority | 8,985,996 s | -0.09% | +0.00% | +0.00% | -618 s / 3,287 s | 36.8 | 869.8 | 0.0 / 0.0 | 100.0% | 0/0/0 |
| Mega: Severe TSR 4h | Heuristic-StaticReroute | 8,985,996 s | -0.09% | +0.00% | +0.00% | -618 s / 3,287 s | 36.8 | 869.8 | 0.0 / 0.0 | 100.0% | 0/0/0 |
| Mega: Severe TSR 4h | Core-Trained GNN | 8,950,345 s | -0.49% | -0.40% | -0.40% | -614 s / 3,108 s | 38.6 | 850.4 | 0.0 / 0.8 | 100.0% | 0/0/0 |
| Mega: Severe TSR 4h | **Distilled GNN + Rollout** | **8,595,601 s** | **-4.43%** | **-4.34%** | **-4.34%** | -684 s / 2,470 s | 32.2 | 658.4 | 17.2 / 101.6 | 100.0% | 0/0/0 |
| Mega: Fog + Compound | FCFS | 12,733,714 s | +0.00% | +0.54% | +0.67% | 181 s / 5,930 s | 38.4 | 560.2 | 0.0 / 0.0 | 100.0% | 0/0/0 |
| Mega: Fog + Compound | Heuristic-Priority | 12,665,758 s | -0.53% | +0.00% | +0.14% | 37 s / 5,254 s | 38.4 | 945.2 | 0.0 / 0.0 | 100.0% | 0/0/0 |
| Mega: Fog + Compound | Heuristic-StaticReroute | 12,648,356 s | -0.67% | -0.14% | +0.00% | 32 s / 5,240 s | 38.8 | 945.2 | 0.0 / 0.0 | 100.0% | 0/0/0 |
| Mega: Fog + Compound | Core-Trained GNN | 12,695,656 s | -0.30% | +0.24% | +0.37% | 34 s / 5,257 s | 39.4 | 926.0 | 0.0 / 2.4 | 100.0% | 0/0/0 |
| Mega: Fog + Compound | **Distilled GNN + Rollout** | **12,304,799 s** | **-3.37%** | **-2.85%** | **-2.72%** | 13 s / 4,815 s | 34.0 | 715.2 | 20.0 / 78.4 | 100.0% | 0/0/0 |

## Single-threaded Rust runtime

| Network | Scope | 24-hour replay wall time |
| :--- | :--- | :---: |
| Greater Kolkata Mega-Network | 2,393.71 km, 34 corridors, 3,013 trains/day | **32.1 s** (118.1 train-hr/s) |
| ER Howrah | 968.33 km, 12 corridors, 1,153 trains/day | **5.75 s** |
| ER Sealdah + SER Kharagpur (combined) | 1,403.38 km, 21 corridors, 2,018 trains/day | **7.21 s** |

## Reproducing benchmarks & distillation

```bash
# Run the unified 8-benchmark, 5-policy Suite A & Suite B evaluation
python3 rl/eval_multidiv_final.py

# Optional: standalone zero-shot Core-Trained GNN evaluation scripts
python3 rl/eval_cross_division_zeroshot.py
python3 rl/eval_mega_network.py

# Retrain distilled GNN on the 3 standalone divisions (optional)
python3 rl/train_distill_gnn.py

# Export weights for the Rust WASM browser console (optional)
python3 rl/export_wasm_weights.py
```
