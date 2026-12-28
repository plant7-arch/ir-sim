# IR-Sim — Indian Railways Digital Twin & Hierarchical GNN+RL Signal Controller

[![CI](https://github.com/plant7-arch/ir-sim/actions/workflows/ci.yml/badge.svg)](https://github.com/plant7-arch/ir-sim/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

<img src="viewer/assets/hero.webp" alt="IR-Sim live Greater Kolkata railway digital twin" width="100%">

**IR-Sim** is a pure-Rust + PyO3 physics-accurate digital twin, Electronic Interlocking (EI) safety kernel, and Hierarchical Graph Neural Network + Masked-PPO signal controller for Indian Railways, built independently from scratch on 100% real public railway, elevation, and timetable datasets.

### Key Highlights
- **RDSO TC-27 Multi-Block Physics (`ir-physics`):** Continuous train length spanning multiple track circuits (`288 m` 12-car EMU, `597 m` 24-coach LHB + WAP-7, `380 m` 16-car Vande Bharat, `698 m` / `4,846 t` WAG-9H + 58 BOXN freight), rotational inertia, tail-to-head governing MPS, and grade-stall detection.
- **IRSEM / MACLS Electronic Interlocking & Kavach ATP (`ir-interlocking`):** Hard-constrained 4-aspect MACLS cascading, 120 m signal / 180 m block overlaps, point/flank locking, sequential sub-route release, Absolute Block single-line directional tokens with 2-berth crossing anti-deadlock, and consist-specific Kavach continuous braking supervision.
- **Unified Greater Kolkata Network (`2,393.71 km`, 34 Corridors, 3 Divisions, 2 Zones):** ER Howrah, ER Sealdah, SER Kharagpur, and the Andul–Calcutta Chord Link (`ACCL`) stitched into one connected `TrackGraph` with `576` unique stations, `5,776` track circuits, `2,190` signals, `108` single-line sections, quadruple-track Fast/Slow suburban trunks, and `3,013` daily trains (`2,813` uncapped real GTFS + `200` heavy freight).
- **Distilled Hierarchical GNN + Selective Counterfactual Rollout (8/8 Strict Sweep):** A unified `254 KiB` `HierarchicalDivisionAgent` (`rl/checkpoints/best_multidiv_gnn.pt`, trained strictly on the 3 standalone divisions via supervised distillation + 1-round DAgger, keeping the `2,394 km` Mega-Network strictly held out) paired with a division-agnostic 30-min counterfactual rollout verifier (`IrDivisionVecEnv.rollout_verify_batch`) strictly beats **all three baselines** (`FCFS`, `Heuristic-Priority`, and `Heuristic-StaticReroute`) on **8/8 benchmarks**, including **-9.09% vs. FCFS / -6.55% vs. StaticReroute** on `Mega: DKAE Outage 3h` and **-5.03% / -4.16%** on `Mega: Normal + TSRs`, with **100.0% completion** and **0 SPADs / 0 collisions / 0 handoff violations**.
- **Live WebAssembly Browser Console (`crates/ir-wasm` + `viewer/`):** Runs the full pure-Rust physics, MACLS Electronic Interlocking, Kavach ATP, and distilled GNN dispatcher (`crates/ir-sim/src/gnn_infer.rs`) live in-browser via a dedicated Web Worker (`viewer/sim_worker.js`). Includes real-time Policy A ⇄ Policy B shadow comparison, station-targeted fault injection (outages, severe TSRs, winter fog), interactive `Dark Geo` / `Terrain` MapLibre GL basemaps with Survey of India state boundaries, an official 36-state India locator inset, EI track-circuit schematic, COA time-distance stringline, live Station & Train Inspector, and resizable panels.
- **High-Throughput Rust Simulation Engine:** Full 24-hour single-threaded replay of the `2,393.71 km`, `3,013`-train Greater Kolkata Network completes in **`32.1 s`** (`118 train-hours/sec`), and individual divisions in **`3.0–7.7 s`**.

---

## Architecture

```mermaid
flowchart LR
    subgraph Data["Real Public Data Sources"]
        OSM["Geofabrik Eastern Zone OSM (.osm.pbf)"]
        DEM["Copernicus DEM GLO-30 (1°×1° COG)"]
        GTFS["India_GTFS (National + Kolkata Suburban)"]
        DLY["HF pjay-in/indian-railways-delays"]
    end

    subgraph ETL["Config-Driven ETL (Python)"]
        YAML["etl/configs/*.yaml"]
        AUTO["etl/build_division_auto.py"]
        YAML --> AUTO
    end

    subgraph Rust["Pure-Rust Simulation & Safety Kernel"]
        CORE["ir-core<br/>TrackGraph & MultiBlockTrain"]
        PHYS["ir-physics<br/>RDSO TC-27 Integrator"]
        EI["ir-interlocking<br/>MACLS EI + Kavach ATP"]
        SIM["ir-sim<br/>DivisionRlEnv + Rayon VecEnv"]
        CORE --> PHYS --> EI --> SIM
    end

    subgraph Control["PyO3 & Hierarchical GNN+RL"]
        PYO3["ir-py (PyO3 Extension)"]
        GNN["HierarchicalDivisionAgent<br/>Macro Rerouter + Local GNN"]
        PYO3 <--> GNN
    end

    subgraph UI["Live Browser Console (WASM + Web Worker)"]
        WASM["ir-wasm<br/>Pure-Rust GNN + Sim Engine"]
        VDU["viewer/ (Canvas + MapLibre GL)<br/>Map + EI VDU + COA Stringline"]
        WASM <--> VDU
    end

    OSM & DEM & GTFS & DLY --> AUTO
    AUTO -->|"compile_corridor (.bin / .bin.gz)"| SIM
    SIM <--> PYO3
    SIM --> WASM
```

---

## Verified Data Provenance

| Layer | Source | Usage in `ir-sim` |
|---|---|---|
| **Track Geometry & Stations** | Geofabrik India Eastern Zone OpenStreetMap (`eastern-zone-latest.osm.pbf`) | Broad-gauge (`1676 mm`) rail centerlines, multi-candidate anchor snapping, station/halt nodes |
| **Elevation & Gradients** | Copernicus DEM GLO-30 (`copernicus-dem-30m.s3.amazonaws.com`, 12 tiles `N21–N25 × E086–E088`) | 30 m elevation sampling, bridge/tunnel masking, Savitzky–Golay smoothing, `±0.0060` non-ghat ruling gradient & `±0.0025` yard clamp |
| **Timetables** | `reclaimchennai/India_GTFS` (`indian-railways.zip` + `kolkata-suburban-rail.zip`) | Uncapped Wednesday-active national + suburban passenger schedules (`< 90 s` duplicate-feed filter only) |
| **Empirical Delays** | Hugging Face `pjay-in/indian-railways-delays` | Calibrated seasonal entry-delay distributions (`Normal`, `Monsoon`, `WinterFog`) |
| **Train Resistance & Traction** | RDSO Technical Circular `TC-27` | Consist-specific Davis/TC-27 running & breakaway resistance, tractive effort curves, rotational inertia |
| **Signalling & ATP** | IRSEM / IRISET MACLS & Kavach Specifications | 4-aspect MACLS cascading, 120 m / 180 m overlaps, route/point/flank locking, Kavach braking supervision |

---

## Verified Benchmarks

All results below compare **5 policies** on identical held-out seeds across **8 benchmarks** (3 standalone uncapped divisions + 5 strictly held-out `2,393.71 km` Greater Kolkata Network scenarios), achieving `100.0%` completion and `0/0/0` SPAD / Collision / Handoff Violations on every single seed:
- **Core-Trained GNN** (`rl/checkpoints/best_hierarchical_gnn.pt`, `252 KiB`): Trained only on `240.45 km` (3 Howrah corridors), evaluated zero-shot.
- **Distilled GNN + Rollout** (`rl/checkpoints/best_multidiv_gnn.pt`, `254 KiB`): Unified `HierarchicalDivisionAgent` (`F_FOCAL = 18`, explicit Single-Line Token Priority & Converging-Junction Merge control) trained strictly on the 3 standalone divisions via supervised distillation + 1-round DAgger (`rl/train_distill_gnn.py`, `>= 99.5%` per-head accuracy), paired with a single division-agnostic 30-min counterfactual rollout verifier (`IrDivisionVecEnv.rollout_verify_batch`) on Level-1 Coordinator reroutes and density-gated Level-2 loop entries (`platoon_behind_weight > 0.30` or `0 < ahead_gap_norm < 0.35`). The `2,393.71 km` Mega-Network is **strictly held out** from all training data.
- **8/8 Strict Sweep**: `Distilled GNN + Rollout` strictly beats **all three baselines** (`FCFS`, `Heuristic-Priority`, and `Heuristic-StaticReroute`) on **8/8 benchmarks**, including **`-9.09%` vs. FCFS / `-6.55%` vs. StaticReroute** on `Mega: DKAE Outage 3h`, **`-5.03%` / `-4.16%`** on `Mega: Normal + TSRs`, **`-4.43%` / `-4.34%`** on `Mega: Severe TSR 4h`, **`-3.34%` / `-2.94%`** on `Mega: Winter Fog`, and **`-3.37%` / `-2.72%`** on `Mega: Fog + Compound`.

### 1. Suite A — 3 Uncapped Divisions (10 Held-Out Seeds `5000..5009`, Normal + TSRs)

| Division | Network & Traffic | Policy | PWD | vs FCFS | vs Heur | vs StatR | Exp p50 / p90 | SLy / Mrgy | Comp | S/C/H |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **ER Howrah** | `968.33 km`, 12 corr, 44 SL, `1,153`/day | FCFS | 2,572,178 s | +0.00% | +1.42% | +1.42% | -247 s / 4,502 s | 0.0 / 0.0 | 100.0% | 0/0/0 |
| | | Heuristic-Priority | 2,536,201 s | -1.40% | +0.00% | +0.00% | -319 s / 4,077 s | 0.0 / 0.0 | 100.0% | 0/0/0 |
| | | Heuristic-StaticReroute | 2,536,201 s | -1.40% | +0.00% | +0.00% | -319 s / 4,077 s | 0.0 / 0.0 | 100.0% | 0/0/0 |
| | | Core-Trained GNN | 2,537,066 s | -1.37% | +0.03% | +0.03% | -337 s / 4,031 s | 0.0 / 0.0 | 100.0% | 0/0/0 |
| | | **Distilled GNN + Rollout** | **2,420,740 s** | **-5.89%** | **-4.55%** | **-4.55%** | **-343 s / 3,838 s** | 2.7 / 0.0 | **100.0%** | **0/0/0** |
| **ER Sealdah** | `673.51 km`, 12 corr, 34 SL, `1,499`/day | FCFS | 4,030,219 s | +0.00% | -0.64% | -0.64% | -781 s / 2,739 s | 0.0 / 0.0 | 100.0% | 0/0/0 |
| | | Heuristic-Priority | 4,056,144 s | +0.64% | +0.00% | +0.00% | -765 s / 2,695 s | 0.0 / 0.0 | 100.0% | 0/0/0 |
| | | Heuristic-StaticReroute | 4,056,144 s | +0.64% | +0.00% | +0.00% | -765 s / 2,695 s | 0.0 / 0.0 | 100.0% | 0/0/0 |
| | | Core-Trained GNN | 4,037,270 s | +0.17% | -0.47% | -0.47% | -746 s / **2,608 s** | 0.0 / 0.0 | 100.0% | 0/0/0 |
| | | **Distilled GNN + Rollout** | **4,017,737 s** | **-0.31%** | **-0.95%** | **-0.95%** | **-781 s** / 2,653 s | 0.0 / 0.0 | **100.0%** | **0/0/0** |
| **SER Kharagpur** | `729.87 km`, 9 corr, 30 SL, `519`/day | FCFS | 516,875 s | +0.00% | +3.10% | +3.10% | -656 s / 3,255 s | 0.0 / 0.0 | 100.0% | 0/0/0 |
| | | Heuristic-Priority | 501,341 s | -3.01% | +0.00% | +0.00% | -732 s / **3,118 s** | 0.0 / 0.0 | 100.0% | 0/0/0 |
| | | Heuristic-StaticReroute | 501,341 s | -3.01% | +0.00% | +0.00% | -732 s / **3,118 s** | 0.0 / 0.0 | 100.0% | 0/0/0 |
| | | Core-Trained GNN | 503,013 s | -2.68% | +0.33% | +0.33% | -730 s / 3,123 s | 0.0 / 0.0 | 100.0% | 0/0/0 |
| | | **Distilled GNN + Rollout** | **498,648 s** | **-3.53%** | **-0.54%** | **-0.54%** | -709 s / 3,152 s | 18.7 / 0.0 | **100.0%** | **0/0/0** |

### 2. Suite B — Strictly Held-Out 2,393.71 km Greater Kolkata Network (`34` Corridors, `576` Stations, `3,013` Trains/Day, Seeds `6000..6004`)

Includes 4 physical interchanges (`HWH` 23-platform complex, `BDC–NH` Sampreeti Bridge, `DKAE–DDJ` Vivekananda Setu, `ADL–DKAE` Andul–Calcutta Chord Link), `32` stitched cross-division GTFS through-trains, `40` cross-zone freight rakes/day (out of `200` total), and `649` audited section handoffs/day.

| Scenario | Policy | PWD | vs FCFS | vs Heur | vs StatR | Exp p50 / p90 | Rert | Ovtk | SLy / Mrgy | Comp | S/C/H |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Mega: Normal + TSRs** | FCFS | 6,683,592 s | +0.00% | +0.92% | +0.92% | -509 s / 4,075 s | 36.4 | 492.8 | 0.0 / 0.0 | 100.0% | 0/0/0 |
| | Heuristic-Priority | 6,622,446 s | -0.91% | +0.00% | +0.00% | -595 s / 3,499 s | 36.4 | 846.2 | 0.0 / 0.0 | 100.0% | 0/0/0 |
| | Heuristic-StaticReroute | 6,622,446 s | -0.91% | +0.00% | +0.00% | -595 s / 3,499 s | 36.4 | 846.2 | 0.0 / 0.0 | 100.0% | 0/0/0 |
| | Core-Trained GNN | 6,624,637 s | -0.88% | +0.03% | +0.03% | **-601 s** / 3,471 s | 36.4 | 820.2 | 0.0 / 0.0 | 100.0% | 0/0/0 |
| | **Distilled GNN + Rollout** | **6,347,256 s** | **-5.03%** | **-4.16%** | **-4.16%** | -600 s / **2,973 s** | 31.4 | 640.8 | 16.8 / 104.8 | **100.0%** | **0/0/0** |
| **Mega: DKAE Outage 3h** | FCFS | 7,384,760 s | +0.00% | +0.67% | +2.80% | -475 s / 4,228 s | 37.6 | 496.4 | 0.0 / 0.0 | 100.0% | 0/0/0 |
| *(Dankuni 3h peak blockage)* | Heuristic-Priority | 7,335,780 s | -0.66% | +0.00% | +2.12% | -577 s / 3,690 s | 37.8 | 860.8 | 0.0 / 0.0 | 100.0% | 0/0/0 |
| | Heuristic-StaticReroute | 7,183,745 s | -2.72% | -2.07% | +0.00% | -585 s / 3,586 s | 38.4 | 856.8 | 0.0 / 0.0 | 100.0% | 0/0/0 |
| | Core-Trained GNN | 7,208,113 s | -2.39% | -1.74% | +0.34% | -580 s / 3,591 s | 39.6 | 829.0 | 0.0 / 0.0 | 100.0% | 0/0/0 |
| | **Distilled GNN + Rollout** | **6,713,135 s** | **-9.09%** | **-8.49%** | **-6.55%** | **-603 s / 3,215 s** | 31.4 | 644.0 | 16.8 / 140.2 | **100.0%** | **0/0/0** |
| **Mega: Winter Fog** | FCFS | 12,677,068 s | +0.00% | +0.42% | +0.42% | 165 s / 5,861 s | 38.4 | 553.6 | 0.0 / 0.0 | 100.0% | 0/0/0 |
| *(75 km/h fog cap across 34 corr)* | Heuristic-Priority | 12,624,020 s | -0.42% | +0.00% | +0.00% | 32 s / 5,211 s | 38.4 | 940.0 | 0.0 / 0.0 | 100.0% | 0/0/0 |
| | Heuristic-StaticReroute | 12,624,020 s | -0.42% | +0.00% | +0.00% | 32 s / 5,211 s | 38.4 | 940.0 | 0.0 / 0.0 | 100.0% | 0/0/0 |
| | Core-Trained GNN | 12,649,804 s | -0.22% | +0.20% | +0.20% | 16 s / 5,214 s | 38.4 | 919.2 | 0.0 / 2.4 | 100.0% | 0/0/0 |
| | **Distilled GNN + Rollout** | **12,253,442 s** | **-3.34%** | **-2.94%** | **-2.94%** | **7 s / 4,762 s** | 33.0 | 706.4 | 20.0 / 82.0 | **100.0%** | **0/0/0** |
| **Mega: Severe TSR 4h** | FCFS | 8,994,497 s | +0.00% | +0.09% | +0.09% | -554 s / 3,732 s | 36.8 | 513.2 | 0.0 / 0.0 | 100.0% | 0/0/0 |
| *(Chord 4h 25 km/h severe TSR)* | Heuristic-Priority | 8,985,996 s | -0.09% | +0.00% | +0.00% | -618 s / 3,287 s | 36.8 | 869.8 | 0.0 / 0.0 | 100.0% | 0/0/0 |
| | Heuristic-StaticReroute | 8,985,996 s | -0.09% | +0.00% | +0.00% | -618 s / 3,287 s | 36.8 | 869.8 | 0.0 / 0.0 | 100.0% | 0/0/0 |
| | Core-Trained GNN | 8,950,345 s | -0.49% | -0.40% | -0.40% | -614 s / 3,108 s | 38.6 | 850.4 | 0.0 / 0.8 | 100.0% | 0/0/0 |
| | **Distilled GNN + Rollout** | **8,595,601 s** | **-4.43%** | **-4.34%** | **-4.34%** | **-684 s / 2,470 s** | 32.2 | 658.4 | 17.2 / 101.6 | **100.0%** | **0/0/0** |
| **Mega: Fog + Compound** | FCFS | 12,733,714 s | +0.00% | +0.54% | +0.67% | 181 s / 5,930 s | 38.4 | 560.2 | 0.0 / 0.0 | 100.0% | 0/0/0 |
| *(Winter Fog + 2h blockage + 3h HWH platform outage)* | Heuristic-Priority | 12,665,758 s | -0.53% | +0.00% | +0.14% | 37 s / 5,254 s | 38.4 | 945.2 | 0.0 / 0.0 | 100.0% | 0/0/0 |
| | Heuristic-StaticReroute | 12,648,356 s | -0.67% | -0.14% | +0.00% | 32 s / 5,240 s | 38.8 | 945.2 | 0.0 / 0.0 | 100.0% | 0/0/0 |
| | Core-Trained GNN | 12,695,656 s | -0.30% | +0.24% | +0.37% | 34 s / 5,257 s | 39.4 | 926.0 | 0.0 / 2.4 | 100.0% | 0/0/0 |
| | **Distilled GNN + Rollout** | **12,304,799 s** | **-3.37%** | **-2.85%** | **-2.72%** | **13 s / 4,815 s** | 34.0 | 715.2 | 20.0 / 78.4 | **100.0%** | **0/0/0** |

- **Single-threaded 24h pure-Rust runtime:** `32.1 s` (`118.1 train-hr/s`) for the full `2,393.71 km` Mega-Network; `5.75 s` (ER Howrah), `7.21 s` (ER Sealdah + SER Kharagpur combined).

---

## Honest Scope & Limitations

- **Abstracted Station Throats:** Major junctions (`HWH`, `SDAH`, `KGP`, `BWN`, `BDC`, `DKAE`) are modeled with platform capacities, 750 m passing loops, dedicated point track circuits, and converging-junction EI merge signals rather than full turnout-by-turnout Signal Interlocking Plans (SIPs) with shunting yards.
- **No Physical Rake-Linking or Crew Coupling Yet:** Terminating EMU/Express trains despawn cleanly after dwell without physically reversing as the next paired service or sharing crew/locomotive pools.
- **Stochastic Freight Schedule:** Because Indian Railways freight timetables are non-public/unscheduled, daily heavy freight (`WAG-9H + 58 BOXN` rakes) is injected stochastically along real freight-bearing trunks and cross-zone links (`HWH–KGP–RHE`, `KGP–BHC`, `HWH–BWN–BHW`, `KGP–ADL–DKAE–BWN/RHA`).

---

## Reproducible Quickstart

### 1. Run Pure-Rust Physics, Interlocking & Safety Tests
```bash
cargo test --release --workspace
cargo clippy --workspace --all-targets -- -D warnings
```
*(External corridor `.bin` replay tests automatically run when compiled snapshots are present in `data/corridors/` and skip cleanly on a fresh clone.)*

### 2. Set Up Python Environment & Build PyO3 Extension
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install pyyaml numpy scipy rasterio osmium requests torch pytest maturin
maturin develop --release -m crates/ir-py/Cargo.toml
```

### 3. Rebuild Divisions & Mega-Network from Declarative YAML
Place Geofabrik `eastern-zone-latest.osm.pbf` in `data/raw/` and `India_GTFS` archives (`indian-railways.zip`, `kolkata-suburban-rail.zip`) in `data/raw/gtfs/` (Copernicus DEM tiles auto-download to `data/raw/dem/`):
```bash
python3 etl/build_division_auto.py --config etl/configs/howrah_division_full.yaml --out-prefix data/corridors/howrah_division_full
python3 etl/build_division_auto.py --config etl/configs/sealdah_division.yaml --out-prefix data/corridors/sealdah_division
python3 etl/build_division_auto.py --config etl/configs/kharagpur_division.yaml --out-prefix data/corridors/kharagpur_division
python3 etl/build_division_auto.py --config etl/configs/greater_kolkata_mega.yaml --out-prefix data/corridors/greater_kolkata_mega
pytest etl/test_division_auto.py -v
```

### 4. Run Zero-Shot GNN Benchmarks & Export Local Viewer Traces
```bash
python3 rl/eval_cross_division_zeroshot.py
python3 rl/eval_mega_network.py
```

### 5. Build WASM & Launch the Live Browser Console
```bash
# Build the WebAssembly package into viewer/pkg/ (requires wasm-pack)
wasm-pack build crates/ir-wasm --target web --release --out-dir ../../viewer/pkg

# Serve the console locally
python3 -m http.server 8000 --directory viewer
# Open http://localhost:8000 in your browser
```

---

## Roadmap
- **v1.2:** Turnout-level yard SIP modeling at major terminals (`HWH`, `SDAH`, `KGP`) and physical EMU rake-linking / crew-turnback constraints.

---

## Author & Citation

**Author:** Rupam Neogi ([@plant7-arch](https://github.com/plant7-arch))

If you use `ir-sim` in research or engineering work, please cite it using [CITATION.cff](CITATION.cff):

```bibtex
@software{neogi2026irsim,
  author  = {Neogi, Rupam},
  title   = {IR-Sim: Indian Railways Digital Twin and Hierarchical GNN+RL Signal Controller},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/plant7-arch/ir-sim},
  license = {MIT}
}
```
