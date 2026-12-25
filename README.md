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

All results below compare **4 policies** on identical held-out seeds (`100.0%` completion and `0/0/0` SPAD / Collision / Handoff Violations across every seed):
- **Core-Trained GNN** (`rl/checkpoints/best_hierarchical_gnn.pt`, `252 KiB`): Trained only on `240.45 km` (3 Howrah corridors), evaluated zero-shot.
- **Multi-Div ES GNN** (`rl/checkpoints/best_multidiv_gnn.pt`, `252 KiB`): Fine-tuned from the Core-Trained GNN via full-episode Antithetic ES (`rl/train_multidiv_es.py`, `875` decision-head params) on the 3 standalone divisions (`0..1999` train seeds, `3000..3003` val seeds: `-0.569% → -0.641%`), with the `2,393.71 km` Mega-Network **strictly held out**. *(Note: truncated-rollout multi-division PPO plateaued at `-0.547%` due to 8,000–12,000-decision episode horizons; full-episode ES resolved credit assignment directly.)*

### 1. Suite A — 3 Uncapped Divisions (10 Held-Out Seeds `5000..5009`, Normal + TSRs)

| Division | Network & Traffic | Policy | PWD | vs FCFS | vs Heur | vs Core | Exp p50 / p90 | Comp | S/C/H |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **ER Howrah** | `968.33 km`, 12 corr, 44 SL, `1,153`/day | FCFS | 2,573,148 s | +0.00% | +1.46% | +1.45% | -247 s / 4,502 s | 100.0% | 0/0/0 |
| | | Heuristic-Priority | 2,536,201 s | -1.44% | +0.00% | -0.00% | -319 s / 4,077 s | 100.0% | 0/0/0 |
| | | Core-Trained GNN | 2,536,316 s | -1.43% | +0.00% | +0.00% | **-337 s / 4,031 s** | 100.0% | 0/0/0 |
| | | **Multi-Div ES GNN** | 2,536,318 s | -1.43% | +0.00% | +0.00% | **-337 s / 4,031 s** | **100.0%** | **0/0/0** |
| **ER Sealdah** | `673.51 km`, 12 corr, 34 SL, `1,499`/day | FCFS | 4,032,368 s | +0.00% | -0.65% | -0.35% | -781 s / 2,739 s | 100.0% | 0/0/0 |
| | | Heuristic-Priority | 4,058,882 s | +0.66% | +0.00% | +0.31% | -765 s / 2,695 s | 100.0% | 0/0/0 |
| | | Core-Trained GNN | 4,046,403 s | +0.35% | -0.31% | +0.00% | -751 s / **2,608 s** | 100.0% | 0/0/0 |
| | | **Multi-Div ES GNN** | **4,046,342 s** | +0.35% | **-0.31%** | **-0.00%** | -751 s / **2,608 s** | **100.0%** | **0/0/0** |
| **SER Kharagpur** | `729.87 km`, 9 corr, 30 SL, `519`/day | FCFS | 516,875 s | +0.00% | +3.10% | +2.76% | -656 s / 3,255 s | 100.0% | 0/0/0 |
| | | Heuristic-Priority | 501,341 s | -3.01% | +0.00% | -0.33% | -732 s / 3,118 s | 100.0% | 0/0/0 |
| | | Core-Trained GNN | 503,013 s | -2.68% | +0.33% | +0.00% | -730 s / 3,123 s | 100.0% | 0/0/0 |
| | | **Multi-Div ES GNN** | **502,948 s** | **-2.69%** | +0.32% | **-0.01%** | -730 s / 3,123 s | **100.0%** | **0/0/0** |

### 2. Suite B — Strictly Held-Out 2,393.71 km Greater Kolkata Mega-Network (`34` Corridors, `576` Stations, `3,013` Trains/Day, Seeds `6000..6004`)

Includes 4 physical interchanges (`HWH` 23-platform complex, `BDC–NH` Sampreeti Bridge, `DKAE–DDJ` Vivekananda Setu, `ADL–DKAE` Andul–Calcutta Chord Link), `32` stitched cross-division GTFS through-trains, `40` cross-zone freight rakes/day (out of `200` total), and `649` audited section handoffs/day.

| Scenario | Policy | PWD | vs FCFS | vs Heur | vs Core | Exp p50 / p90 | Reroutes | Overtakes | Comp | S/C/H |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Mega: Normal + TSRs** | FCFS | 6,720,079 s | +0.00% | +0.76% | +0.74% | -502 s / 4,069 s | 36.6 | 492.2 | 100.0% | 0/0/0 |
| | Heuristic-Priority | 6,669,289 s | -0.76% | +0.00% | -0.02% | -588 s / 3,516 s | 36.6 | 849.6 | 100.0% | 0/0/0 |
| | Core-Trained GNN | 6,670,649 s | -0.74% | +0.02% | +0.00% | -594 s / 3,478 s | 36.6 | 821.6 | 100.0% | 0/0/0 |
| | **Multi-Div ES GNN** | **6,669,552 s** | **-0.75%** | **+0.00%** | **-0.02%** | **-594 s / 3,474 s** | 36.6 | 821.6 | **100.0%** | **0/0/0** |
| **Mega: DKAE Outage 3h** | FCFS | 7,461,057 s | +0.00% | +0.20% | +2.47% | -474 s / 4,204 s | 38.0 | 493.0 | 100.0% | 0/0/0 |
| *(Dankuni 3h peak blockage)* | Heuristic-Priority | 7,446,223 s | -0.20% | +0.00% | +2.27% | -573 s / 3,814 s | 38.0 | 854.4 | 100.0% | 0/0/0 |
| | Core-Trained GNN | 7,281,164 s | -2.41% | -2.22% | +0.00% | -591 s / **3,592 s** | 39.8 | 832.6 | 100.0% | 0/0/0 |
| | **Multi-Div ES GNN** | **7,274,610 s** | **-2.50%** | **-2.30%** | **-0.09%** | **-591 s** / 3,647 s | **40.2** | 833.4 | **100.0%** | **0/0/0** |
| **Mega: Winter Fog** | FCFS | 12,750,252 s | +0.00% | +0.65% | +0.43% | 163 s / 5,977 s | 38.4 | 556.6 | 100.0% | 0/0/0 |
| *(75 km/h fog cap across 34 corr)* | Heuristic-Priority | 12,668,006 s | -0.65% | +0.00% | -0.22% | 41 s / 5,336 s | 38.4 | 935.6 | 100.0% | 0/0/0 |
| | Core-Trained GNN | 12,695,445 s | -0.43% | +0.22% | +0.00% | **30 s / 5,259 s** | 38.4 | 923.6 | 100.0% | 0/0/0 |
| | **Multi-Div ES GNN** | 12,697,334 s | -0.42% | +0.23% | +0.01% | **30 s / 5,259 s** | 38.4 | 923.2 | **100.0%** | **0/0/0** |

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
