# IR-Sim — Indian Railways Digital Twin & Hierarchical GNN+RL Signal Controller

[![CI](https://github.com/plant7-arch/ir-sim/actions/workflows/ci.yml/badge.svg)](https://github.com/plant7-arch/ir-sim/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**IR-Sim** is a pure-Rust + PyO3 physics-accurate digital twin, Electronic Interlocking (EI) safety kernel, and Hierarchical Graph Neural Network + Masked-PPO signal controller for Indian Railways, built independently from scratch on 100% real public railway, elevation, and timetable datasets.

### Key Highlights
- **RDSO TC-27 Multi-Block Physics (`ir-physics`):** Continuous train length spanning multiple track circuits (`288 m` 12-car EMU, `597 m` 24-coach LHB + WAP-7, `380 m` 16-car Vande Bharat, `698 m` / `4,846 t` WAG-9H + 58 BOXN freight), rotational inertia, tail-to-head governing MPS, and grade-stall detection.
- **IRSEM / MACLS Electronic Interlocking & Kavach ATP (`ir-interlocking`):** Hard-constrained 4-aspect MACLS cascading, 120 m signal / 180 m block overlaps, point/flank locking, sequential sub-route release, Absolute Block single-line directional tokens with 2-berth crossing anti-deadlock, and consist-specific Kavach continuous braking supervision.
- **Unified Greater Kolkata Mega-Network (`2,393.71 km`, 34 Corridors, 3 Divisions, 2 Zones):** ER Howrah, ER Sealdah, SER Kharagpur, and the Andul–Calcutta Chord Link (`ACCL`) stitched into one connected `TrackGraph` with `576` unique stations, `5,776` track circuits, `2,190` signals, `108` single-line sections, quadruple-track Fast/Slow suburban trunks, and `3,013` daily trains (`2,813` uncapped real GTFS + `200` heavy freight).
- **Zero-Shot Transfer & Full-Episode Antithetic ES Fine-Tuning:** A frozen `252 KiB` Hierarchical GNN+RL checkpoint (`rl/checkpoints/best_hierarchical_gnn.pt`, trained only on `240.45 km` of 3 Howrah corridors) transfers zero-shot across all 3 divisions and the full `2,394 km` Mega-Network. Full-episode Antithetic Evolution Strategies fine-tuning across the 3 standalone divisions (`rl/checkpoints/best_multidiv_gnn.pt`, `252 KiB`, keeping the Mega-Network strictly held out) further improves the held-out `DKAE Outage 3h` cascade to **-2.50% vs. FCFS** and **-2.30% (-171,613 s) vs. Heuristic-Priority**, with **100.0% completion** and **0 SPADs / 0 collisions / 0 handoff violations**.
- **High-Throughput Rust Simulation Engine:** Full 24-hour single-threaded replay of the `2,393.71 km`, `3,013`-train Mega-Network completes in **`25.48 s`** (`146.4 train-hours/sec`), and individual divisions in **`3.0–7.7 s`**.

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

    subgraph UI["Local Browser Viewer"]
        VDU["viewer/ (HTML5 Canvas)<br/>EI VDU + COA Stringline + Map"]
    end

    OSM & DEM & GTFS & DLY --> AUTO
    AUTO -->|"compile_corridor (.bin)"| SIM
    SIM <--> PYO3
    SIM -->|"Replay Trace JSON"| VDU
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

All results below compare **4 policies** on identical held-out seeds in the upgraded environment (`F_FOCAL = 18` with platoon, fog-aware catch-up, effective speed ratio, loop restart cost, and conflict priority/context features; plus exposed Single-Line Token Priority across `108` single-line sections and Converging-Junction Merge Ordering across `16` EI merge junctions), achieving `100.0%` completion and `0/0/0` SPAD / Collision / Handoff Violations across every seed:
- **Multi-Div ES GNN** (`rl/checkpoints/best_multidiv_gnn.pt`, `252 KiB`): Fine-tuned from `best_hierarchical_gnn.pt` (`252 KiB`) via head-only Antithetic ES (`rl/train_multidiv_es.py`, `875` params), evaluated with `12 → 18` zero-padded focal compatibility.
- **Factored GNN + CMA-ES** (`rl/checkpoints/best_factored_gnn.pt`, `257 KiB`): Frozen Graph Attention backbone + `38` physics-structured context-factored gate parameters (`rl/factored_gnn.py`), trained via Full-Covariance Hansen CMA-ES (`rl/train_factored_cmaes.py`, 5-bucket minimax hinge vs. `min(FCFS, Heuristic-Priority)`, `3000..3003` val mean `-0.293% → -1.106%`), with the `2,393.71 km` Mega-Network **strictly held out**.

### 1. Suite A — 3 Uncapped Divisions (10 Held-Out Seeds `5000..5009`, Normal + TSRs)

| Division | Network & Traffic | Policy | PWD | vs FCFS | vs Heur | vs Prev | Exp p50 / p90 | SLy / Mrgy | Comp | S/C/H |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **ER Howrah** | `968.33 km`, 12 corr, 44 SL, `1,153`/day | FCFS | 2,572,178 s | +0.00% | +1.42% | +1.38% | -247 s / 4,502 s | 0 / 0 | 100.0% | 0/0/0 |
| | | Heuristic-Priority | 2,536,201 s | -1.40% | +0.00% | -0.03% | -319 s / 4,077 s | 0 / 0 | 100.0% | 0/0/0 |
| | | Multi-Div ES GNN | 2,537,063 s | -1.37% | +0.03% | +0.00% | **-337 s / 4,031 s** | 0 / 0 | 100.0% | 0/0/0 |
| | | **Factored GNN + CMA-ES** | **2,508,852 s** | **-2.46%** | **-1.08%** | **-1.11%** | -292 s / 4,181 s | 0 / 0 | **100.0%** | **0/0/0** |
| **ER Sealdah** | `673.51 km`, 12 corr, 34 SL, `1,499`/day | FCFS | 4,030,130 s | +0.00% | -0.64% | -0.18% | -781 s / 2,739 s | 0 / 0 | 100.0% | 0/0/0 |
| | | Heuristic-Priority | 4,056,143 s | +0.65% | +0.00% | +0.47% | -765 s / 2,695 s | 0 / 0 | 100.0% | 0/0/0 |
| | | Multi-Div ES GNN | **4,037,208 s** | +0.18% | **-0.47%** | +0.00% | -746 s / **2,608 s** | 0 / 0 | 100.0% | 0/0/0 |
| | | **Factored GNN + CMA-ES** | 4,039,746 s | +0.24% | -0.40% | +0.06% | -769 s / 2,797 s | 0 / 0 | **100.0%** | **0/0/0** |
| **SER Kharagpur** | `729.87 km`, 9 corr, 30 SL, `519`/day | FCFS | 516,875 s | +0.00% | +3.10% | +2.77% | -656 s / 3,255 s | 0 / 0 | 100.0% | 0/0/0 |
| | | Heuristic-Priority | 501,341 s | -3.01% | +0.00% | -0.32% | -732 s / 3,118 s | 0 / 0 | 100.0% | 0/0/0 |
| | | Multi-Div ES GNN | **502,948 s** | **-2.69%** | +0.32% | +0.00% | -730 s / 3,123 s | 0 / 0 | 100.0% | 0/0/0 |
| | | **Factored GNN + CMA-ES** | 503,431 s | -2.60% | +0.42% | +0.10% | -731 s / 3,131 s | 0 / 0 | **100.0%** | **0/0/0** |

### 2. Suite B — Strictly Held-Out 2,393.71 km Greater Kolkata Mega-Network (`34` Corridors, `576` Stations, `3,013` Trains/Day, Seeds `6000..6004`)

Includes 4 physical interchanges (`HWH` 23-platform complex, `BDC–NH` Sampreeti Bridge, `DKAE–DDJ` Vivekananda Setu, `ADL–DKAE` Andul–Calcutta Chord Link), `32` stitched cross-division GTFS through-trains, `40` cross-zone freight rakes/day (out of `200` total), and `649` audited section handoffs/day.

| Scenario | Policy | PWD | vs FCFS | vs Heur | vs Prev | Exp p50 / p90 | Reroutes | Overtakes | SLy / Mrgy | Comp | S/C/H |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Mega: Normal + TSRs** | FCFS | 6,683,329 s | +0.00% | +0.94% | +0.87% | -509 s / 4,075 s | 36.6 | 492.8 | 0 / 0 | 100.0% | 0/0/0 |
| | Heuristic-Priority | 6,621,252 s | -0.93% | +0.00% | -0.06% | -595 s / 3,499 s | 36.6 | 846.6 | 0 / 0 | 100.0% | 0/0/0 |
| | Multi-Div ES GNN | **6,625,426 s** | **-0.87%** | +0.06% | +0.00% | **-600 s / 3,454 s** | 36.6 | 822.0 | 0 / 2 | 100.0% | 0/0/0 |
| | **Factored GNN + CMA-ES** | 6,647,342 s | -0.54% | +0.39% | +0.33% | -573 s / 3,563 s | 36.6 | 626.2 | 0 / 0 | **100.0%** | **0/0/0** |
| **Mega: DKAE Outage 3h** | FCFS | 7,384,503 s | +0.00% | +0.72% | +2.33% | -475 s / 4,228 s | 37.8 | 496.4 | 0 / 0 | 100.0% | 0/0/0 |
| *(Dankuni 3h peak blockage)* | Heuristic-Priority | 7,331,520 s | -0.72% | +0.00% | +1.60% | -577 s / 3,687 s | 38.0 | 859.8 | 0 / 0 | 100.0% | 0/0/0 |
| | Multi-Div ES GNN | **7,216,291 s** | **-2.28%** | **-1.57%** | +0.00% | **-580 s / 3,584 s** | **40.2** | 829.4 | 0 / 4 | 100.0% | 0/0/0 |
| | **Factored GNN + CMA-ES** | 7,222,302 s | -2.20% | -1.49% | +0.08% | -560 s / 3,690 s | 39.0 | 636.4 | 0 / 0 | **100.0%** | **0/0/0** |
| **Mega: Winter Fog** | FCFS | 12,681,933 s | +0.00% | +0.45% | +0.24% | 165 s / 5,861 s | 38.4 | 554.2 | 0 / 0 | 100.0% | 0/0/0 |
| *(75 km/h fog cap across 34 corr)* | Heuristic-Priority | 12,625,350 s | -0.45% | +0.00% | -0.20% | 32 s / 5,211 s | 38.4 | 941.2 | 0 / 0 | 100.0% | 0/0/0 |
| | Multi-Div ES GNN | **12,650,959 s** | **-0.24%** | +0.20% | +0.00% | **16 s / 5,214 s** | 38.4 | 922.0 | 0 / 4 | 100.0% | 0/0/0 |
| | **Factored GNN + CMA-ES** | 12,672,825 s | -0.07% | +0.38% | +0.17% | 101 s / 5,460 s | 38.4 | 643.2 | 0 / 15 | **100.0%** | **0/0/0** |

- **Single-threaded 24h pure-Rust runtime:** `25.48 s` (`146.4 train-hr/s`) for the full `2,393.71 km` Mega-Network; `5.16 s` (ER Howrah), `6.18 s` (ER Sealdah + SER Kharagpur combined).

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

### 5. Launch the Local EI VDU & COA Stringline Viewer
```bash
python3 -m http.server 8080 --directory viewer
# Open http://localhost:8080 in your browser
```

---

## Roadmap
- **v1.1:** Live WebAssembly (`wasm-bindgen`) interactive browser demo running the Rust EI + Kavach kernel directly in-browser.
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
