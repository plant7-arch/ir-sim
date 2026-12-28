<div align="center">

<!-- Uncomment once a project logo is added to viewer/assets/logo.png -->
<!-- <h1><img src="viewer/assets/logo.png" height="44" alt="IR-Sim logo" valign="middle">&nbsp;IR-Sim</h1> -->
<h1>IR-Sim</h1>

<h3>Pure Rust Indian Railways digital twin and hierarchical GNN signal controller</h3>

<p>
<a href="https://plant7-arch.github.io/ir-sim/"><img src="https://img.shields.io/badge/Live_Console-Try_in_Browser-c724c4?style=flat&logo=googlechrome&logoColor=white" alt="Live Console"></a>
<a href="https://github.com/plant7-arch/ir-sim#benchmarks"><img src="https://img.shields.io/badge/Benchmarks-8%2F8_Swept-22c55e?style=flat&logo=checkmarx&logoColor=white" alt="8/8 Benchmarks Swept"></a>
<a href="https://github.com/plant7-arch/ir-sim#benchmarks"><img src="https://img.shields.io/badge/Safety-0_SPADs\_%7C_0_Collisions-005CED?style=flat" alt="Zero Safety Violations"></a>
<a href="https://github.com/plant7-arch/ir-sim#try-it-in-your-browser"><img src="https://img.shields.io/badge/Browser-WebAssembly-654FF0?style=flat&logo=webassembly&logoColor=white" alt="WebAssembly Console"></a>
</p>

<p>
<a href="https://github.com/plant7-arch/ir-sim/tree/main/crates"><img src="https://img.shields.io/badge/Engine-Pure_Rust\_%2B_PyO3-E65100?style=flat&logo=rust&logoColor=white" alt="Pure Rust + PyO3"></a>
<a href="https://github.com/plant7-arch/ir-sim/tree/main/rl"><img src="https://img.shields.io/badge/Policy-Hierarchical_GNN\_%2B_Rollout-8B5CF6?style=flat&logo=pytorch&logoColor=white" alt="Hierarchical GNN + Rollout"></a>
<a href="https://github.com/plant7-arch/ir-sim/blob/main/LICENSE"><img src="https://img.shields.io/github/license/plant7-arch/ir-sim" alt="License: MIT"></a>
<a href="https://github.com/plant7-arch/ir-sim/actions/workflows/ci.yml"><img src="https://github.com/plant7-arch/ir-sim/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
</p>

<a href="https://plant7-arch.github.io/ir-sim/">
<img src="viewer/assets/hero.webp" width="720" alt="IR-Sim live Greater Kolkata railway digital twin">
</a>

<p><em>2,393.71 km Greater Kolkata railway digital twin with pure Rust physics, MACLS interlocking, Kavach ATP, and live GNN dispatching.</em></p>

</div>

IR-Sim is a pure Rust and PyO3 physics digital twin, Electronic Interlocking (EI) safety kernel, and Hierarchical Graph Neural Network plus Masked-PPO signal controller for Indian Railways. It is built from scratch on public OpenStreetMap, Copernicus DEM, and GTFS timetable datasets.

The unified Greater Kolkata network stitches ER Howrah, ER Sealdah, SER Kharagpur, and the Andul to Calcutta Chord Link (ACCL) into one connected TrackGraph covering 2,393.71 km, 34 corridors, 576 unique stations, 5,776 track circuits, 2,190 signals, 108 single-line sections, quadruple-track Fast/Slow suburban trunks, and 3,013 daily trains (2,813 uncapped real GTFS plus 200 heavy freight). A full 24-hour single-threaded Rust replay finishes in 32.1 s (118.1 train-hours/s), and the same engine compiles to WebAssembly to run live in the browser.

## Benchmarks

All 5 policies are evaluated on identical held-out seeds across 3 standalone uncapped divisions (Suite A, 10 seeds `5000..5009`) and 5 strictly held-out 2,393.71 km Greater Kolkata Mega-Network scenarios (Suite B, 5 seeds `6000..6004`). Every policy achieves 100.0% completion and 0 SPADs, 0 collisions, and 0 handoff violations on every seed.

`Distilled GNN + Rollout` (`rl/checkpoints/best_multidiv_gnn.pt`, 254 KiB) is trained strictly on the 3 standalone divisions via supervised distillation plus 1-round DAgger (`rl/train_distill_gnn.py`, >= 99.5% per-head accuracy), keeping the 2,393.71 km Mega-Network held out from all training data. At inference time it pairs the unified `HierarchicalDivisionAgent` (`F_FOCAL = 18`, explicit Single-Line Token Priority and Converging-Junction Merge control) with a division-agnostic 30-minute counterfactual rollout verifier (`IrDivisionVecEnv.rollout_verify_batch`) on Level-1 Coordinator reroutes and density-gated Level-2 loop entries (`platoon_behind_weight > 0.30` or `0 < ahead_gap_norm < 0.35`). It beats all three baselines (FCFS, Heuristic-Priority, and Heuristic-StaticReroute) on 8/8 benchmarks:

| Benchmark | Network / scenario | Distilled GNN + Rollout PWD | vs FCFS | vs Heuristic-Priority | vs StaticReroute | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| Suite A: ER Howrah | 968.33 km, 12 corr, 44 SL, 1,153 trains/day | 2,420,740 s | \-5.89% | \-4.55% | \-4.55% | 
| Suite A: ER Sealdah | 673.51 km, 12 corr, 34 SL, 1,499 trains/day | 4,017,737 s | \-0.31% | \-0.95% | \-0.95% | 
| Suite A: SER Kharagpur | 729.87 km, 9 corr, 30 SL, 519 trains/day | 498,648 s | \-3.53% | \-0.54% | \-0.54% | 
| Suite B: Mega Normal + TSRs | 2,393.71 km, 34 corr, 3,013 trains/day | 6,347,256 s | \-5.03% | \-4.16% | \-4.16% | 
| Suite B: Mega DKAE Outage 3h | Dankuni 3h peak blockage | 6,713,135 s | \-9.09% | \-8.49% | \-6.55% | 
| Suite B: Mega Winter Fog | 75 km/h fog cap across 34 corridors | 12,253,442 s | \-3.34% | \-2.94% | \-2.94% | 
| Suite B: Mega Severe TSR 4h | Chord 4h 25 km/h severe TSR | 8,595,601 s | \-4.43% | \-4.34% | \-4.34% | 
| Suite B: Mega Fog + Compound | Winter Fog + 2h blockage + 3h HWH outage | 12,304,799 s | \-3.37% | \-2.85% | \-2.72% | 

Single-threaded 24-hour pure Rust runtime is 32.1 s (118.1 train-hr/s) for the full 2,393.71 km Mega-Network, 5.75 s for ER Howrah, and 7.21 s for ER Sealdah and SER Kharagpur combined.

<details>
<summary>Full 5-policy benchmark tables (Suite A and Suite B, including Core-Trained GNN)</summary>

`Core-Trained GNN` (`rl/checkpoints/best_hierarchical_gnn.pt`, 252 KiB) is trained only on 240.45 km (3 Howrah corridors) and evaluated zero-shot.

#### Suite A: 3 Uncapped Divisions (10 Held-Out Seeds `5000..5009`, Normal + TSRs)

| Division | Policy | PWD | vs FCFS | vs Heur | vs StatR | Exp p50 / p90 | SLy / Mrgy | Comp | S/C/H | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| ER Howrah | FCFS | 2,572,178 s | +0.00% | +1.42% | +1.42% | \-247 s / 4,502 s | 0.0 / 0.0 | 100.0% | 0/0/0 | 
| ER Howrah | Heuristic-Priority | 2,536,201 s | \-1.40% | +0.00% | +0.00% | \-319 s / 4,077 s | 0.0 / 0.0 | 100.0% | 0/0/0 | 
| ER Howrah | Heuristic-StaticReroute | 2,536,201 s | \-1.40% | +0.00% | +0.00% | \-319 s / 4,077 s | 0.0 / 0.0 | 100.0% | 0/0/0 | 
| ER Howrah | Core-Trained GNN | 2,537,066 s | \-1.37% | +0.03% | +0.03% | \-337 s / 4,031 s | 0.0 / 0.0 | 100.0% | 0/0/0 | 
| ER Howrah | Distilled GNN + Rollout | 2,420,740 s | \-5.89% | \-4.55% | \-4.55% | \-343 s / 3,838 s | 2.7 / 0.0 | 100.0% | 0/0/0 | 
| ER Sealdah | FCFS | 4,030,219 s | +0.00% | \-0.64% | \-0.64% | \-781 s / 2,739 s | 0.0 / 0.0 | 100.0% | 0/0/0 | 
| ER Sealdah | Heuristic-Priority | 4,056,144 s | +0.64% | +0.00% | +0.00% | \-765 s / 2,695 s | 0.0 / 0.0 | 100.0% | 0/0/0 | 
| ER Sealdah | Heuristic-StaticReroute | 4,056,144 s | +0.64% | +0.00% | +0.00% | \-765 s / 2,695 s | 0.0 / 0.0 | 100.0% | 0/0/0 | 
| ER Sealdah | Core-Trained GNN | 4,037,270 s | +0.17% | \-0.47% | \-0.47% | \-746 s / 2,608 s | 0.0 / 0.0 | 100.0% | 0/0/0 | 
| ER Sealdah | Distilled GNN + Rollout | 4,017,737 s | \-0.31% | \-0.95% | \-0.95% | \-781 s / 2,653 s | 0.0 / 0.0 | 100.0% | 0/0/0 | 
| SER Kharagpur | FCFS | 516,875 s | +0.00% | +3.10% | +3.10% | \-656 s / 3,255 s | 0.0 / 0.0 | 100.0% | 0/0/0 | 
| SER Kharagpur | Heuristic-Priority | 501,341 s | \-3.01% | +0.00% | +0.00% | \-732 s / 3,118 s | 0.0 / 0.0 | 100.0% | 0/0/0 | 
| SER Kharagpur | Heuristic-StaticReroute | 501,341 s | \-3.01% | +0.00% | +0.00% | \-732 s / 3,118 s | 0.0 / 0.0 | 100.0% | 0/0/0 | 
| SER Kharagpur | Core-Trained GNN | 503,013 s | \-2.68% | +0.33% | +0.33% | \-730 s / 3,123 s | 0.0 / 0.0 | 100.0% | 0/0/0 | 
| SER Kharagpur | Distilled GNN + Rollout | 498,648 s | \-3.53% | \-0.54% | \-0.54% | \-709 s / 3,152 s | 18.7 / 0.0 | 100.0% | 0/0/0 | 

#### Suite B: Strictly Held-Out 2,393.71 km Greater Kolkata Network (Seeds `6000..6004`)

| Scenario | Policy | PWD | vs FCFS | vs Heur | vs StatR | Exp p50 / p90 | Rert | Ovtk | SLy / Mrgy | Comp | S/C/H | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| Mega: Normal + TSRs | FCFS | 6,683,592 s | +0.00% | +0.92% | +0.92% | \-509 s / 4,075 s | 36.4 | 492.8 | 0.0 / 0.0 | 100.0% | 0/0/0 | 
| Mega: Normal + TSRs | Heuristic-Priority | 6,622,446 s | \-0.91% | +0.00% | +0.00% | \-595 s / 3,499 s | 36.4 | 846.2 | 0.0 / 0.0 | 100.0% | 0/0/0 | 
| Mega: Normal + TSRs | Heuristic-StaticReroute | 6,622,446 s | \-0.91% | +0.00% | +0.00% | \-595 s / 3,499 s | 36.4 | 846.2 | 0.0 / 0.0 | 100.0% | 0/0/0 | 
| Mega: Normal + TSRs | Core-Trained GNN | 6,624,637 s | \-0.88% | +0.03% | +0.03% | \-601 s / 3,471 s | 36.4 | 820.2 | 0.0 / 0.0 | 100.0% | 0/0/0 | 
| Mega: Normal + TSRs | Distilled GNN + Rollout | 6,347,256 s | \-5.03% | \-4.16% | \-4.16% | \-600 s / 2,973 s | 31.4 | 640.8 | 16.8 / 104.8 | 100.0% | 0/0/0 | 
| Mega: DKAE Outage 3h | FCFS | 7,384,760 s | +0.00% | +0.67% | +2.80% | \-475 s / 4,228 s | 37.6 | 496.4 | 0.0 / 0.0 | 100.0% | 0/0/0 | 
| Mega: DKAE Outage 3h | Heuristic-Priority | 7,335,780 s | \-0.66% | +0.00% | +2.12% | \-577 s / 3,690 s | 37.8 | 860.8 | 0.0 / 0.0 | 100.0% | 0/0/0 | 
| Mega: DKAE Outage 3h | Heuristic-StaticReroute | 7,183,745 s | \-2.72% | \-2.07% | +0.00% | \-585 s / 3,586 s | 38.4 | 856.8 | 0.0 / 0.0 | 100.0% | 0/0/0 | 
| Mega: DKAE Outage 3h | Core-Trained GNN | 7,208,113 s | \-2.39% | \-1.74% | +0.34% | \-580 s / 3,591 s | 39.6 | 829.0 | 0.0 / 0.0 | 100.0% | 0/0/0 | 
| Mega: DKAE Outage 3h | Distilled GNN + Rollout | 6,713,135 s | \-9.09% | \-8.49% | \-6.55% | \-603 s / 3,215 s | 31.4 | 644.0 | 16.8 / 140.2 | 100.0% | 0/0/0 | 
| Mega: Winter Fog | FCFS | 12,677,068 s | +0.00% | +0.42% | +0.42% | 165 s / 5,861 s | 38.4 | 553.6 | 0.0 / 0.0 | 100.0% | 0/0/0 | 
| Mega: Winter Fog | Heuristic-Priority | 12,624,020 s | \-0.42% | +0.00% | +0.00% | 32 s / 5,211 s | 38.4 | 940.0 | 0.0 / 0.0 | 100.0% | 0/0/0 | 
| Mega: Winter Fog | Heuristic-StaticReroute | 12,624,020 s | \-0.42% | +0.00% | +0.00% | 32 s / 5,211 s | 38.4 | 940.0 | 0.0 / 0.0 | 100.0% | 0/0/0 | 
| Mega: Winter Fog | Core-Trained GNN | 12,649,804 s | \-0.22% | +0.20% | +0.20% | 16 s / 5,214 s | 38.4 | 919.2 | 0.0 / 2.4 | 100.0% | 0/0/0 | 
| Mega: Winter Fog | Distilled GNN + Rollout | 12,253,442 s | \-3.34% | \-2.94% | \-2.94% | 7 s / 4,762 s | 33.0 | 706.4 | 20.0 / 82.0 | 100.0% | 0/0/0 | 
| Mega: Severe TSR 4h | FCFS | 8,994,497 s | +0.00% | +0.09% | +0.09% | \-554 s / 3,732 s | 36.8 | 513.2 | 0.0 / 0.0 | 100.0% | 0/0/0 | 
| Mega: Severe TSR 4h | Heuristic-Priority | 8,985,996 s | \-0.09% | +0.00% | +0.00% | \-618 s / 3,287 s | 36.8 | 869.8 | 0.0 / 0.0 | 100.0% | 0/0/0 | 
| Mega: Severe TSR 4h | Heuristic-StaticReroute | 8,985,996 s | \-0.09% | +0.00% | +0.00% | \-618 s / 3,287 s | 36.8 | 869.8 | 0.0 / 0.0 | 100.0% | 0/0/0 | 
| Mega: Severe TSR 4h | Core-Trained GNN | 8,950,345 s | \-0.49% | \-0.40% | \-0.40% | \-614 s / 3,108 s | 38.6 | 850.4 | 0.0 / 0.8 | 100.0% | 0/0/0 | 
| Mega: Severe TSR 4h | Distilled GNN + Rollout | 8,595,601 s | \-4.43% | \-4.34% | \-4.34% | \-684 s / 2,470 s | 32.2 | 658.4 | 17.2 / 101.6 | 100.0% | 0/0/0 | 
| Mega: Fog + Compound | FCFS | 12,733,714 s | +0.00% | +0.54% | +0.67% | 181 s / 5,930 s | 38.4 | 560.2 | 0.0 / 0.0 | 100.0% | 0/0/0 | 
| Mega: Fog + Compound | Heuristic-Priority | 12,665,758 s | \-0.53% | +0.00% | +0.14% | 37 s / 5,254 s | 38.4 | 945.2 | 0.0 / 0.0 | 100.0% | 0/0/0 | 
| Mega: Fog + Compound | Heuristic-StaticReroute | 12,648,356 s | \-0.67% | \-0.14% | +0.00% | 32 s / 5,240 s | 38.8 | 945.2 | 0.0 / 0.0 | 100.0% | 0/0/0 | 
| Mega: Fog + Compound | Core-Trained GNN | 12,695,656 s | \-0.30% | +0.24% | +0.37% | 34 s / 5,257 s | 39.4 | 926.0 | 0.0 / 2.4 | 100.0% | 0/0/0 | 
| Mega: Fog + Compound | Distilled GNN + Rollout | 12,304,799 s | \-3.37% | \-2.85% | \-2.72% | 13 s / 4,815 s | 34.0 | 715.2 | 20.0 / 78.4 | 100.0% | 0/0/0 | 

</details>

## Quick start

### Try it in your browser

[Live Console](https://www.google.com/search?q=https%3A%2F%2Fplant7-arch.github.io%2Fir-sim%2F)

Run the pure Rust physics engine, MACLS Electronic Interlocking, Kavach ATP, and distilled GNN dispatcher (`crates/ir-sim/src/gnn_infer.rs`) live in a Web Worker (`viewer/sim_worker.js`). Compare Policy A against Policy B in shadow mode, inject station-targeted faults (outages, severe TSRs, winter fog), switch between Dark Geo and Terrain MapLibre GL basemaps with Survey of India state boundaries and an official 36-state India locator inset, and inspect the EI track-circuit schematic, COA time-distance stringline, and live Station and Train Inspector.

To build and serve the WebAssembly console locally (requires `wasm-pack`):

```
wasm-pack build crates/ir-wasm --target web --release --out-dir ../../viewer/pkg
python3 -m http.server 8000 --directory viewer
# Open http://localhost:8000 in your browser

```

### Run Rust physics, interlocking, and safety tests

```
git clone https://github.com/plant7-arch/ir-sim.git && cd ir-sim
cargo test --release --workspace
cargo clippy --workspace --all-targets -- -D warnings

```

External corridor `.bin` replay tests run automatically when compiled snapshots are present in `data/corridors/` and skip cleanly on a fresh clone.

### Python environment, PyO3 build, and benchmarks

```
python3 -m venv .venv
source .venv/bin/activate
pip install pyyaml numpy scipy rasterio osmium requests torch pytest maturin
maturin develop --release -m crates/ir-py/Cargo.toml

python3 rl/eval_cross_division_zeroshot.py
python3 rl/eval_mega_network.py

```

### Rebuild divisions from raw public data (optional)

Place Geofabrik `eastern-zone-latest.osm.pbf` in `data/raw/` and the `India_GTFS` archives (`indian-railways.zip`, `kolkata-suburban-rail.zip`) in `data/raw/gtfs/`. Copernicus DEM tiles download automatically to `data/raw/dem/`.

```
python3 etl/build_division_auto.py --config etl/configs/howrah_division_full.yaml --out-prefix data/corridors/howrah_division_full
python3 etl/build_division_auto.py --config etl/configs/sealdah_division.yaml --out-prefix data/corridors/sealdah_division
python3 etl/build_division_auto.py --config etl/configs/kharagpur_division.yaml --out-prefix data/corridors/kharagpur_division
python3 etl/build_division_auto.py --config etl/configs/greater_kolkata_mega.yaml --out-prefix data/corridors/greater_kolkata_mega
pytest etl/test_division_auto.py -v

```

## Architecture and data provenance

The simulation separates physics, safety interlocking, learned dispatching, and browser visualization across dedicated crates and pipelines:

* Multi-block train physics (`crates/ir-physics`) follows RDSO TC-27 with continuous train lengths spanning multiple track circuits (288 m 12-car EMU, 597 m 24-coach LHB + WAP-7, 380 m 16-car Vande Bharat, 698 m / 4,846 t WAG-9H + 58 BOXN freight), rotational inertia, tail-to-head governing MPS, and grade-stall detection.

* Electronic Interlocking and Kavach ATP (`crates/ir-interlocking`) enforce hard-constrained 4-aspect MACLS cascading, 120 m signal and 180 m block overlaps, point and flank locking, sequential sub-route release, Absolute Block single-line directional tokens with 2-berth crossing anti-deadlock, and consist-specific Kavach continuous braking supervision.

* The Python ETL pipeline (`etl/`) builds declarative YAML division and mega-network snapshots directly from public OpenStreetMap, Copernicus DEM, and GTFS archives.

* PyO3 bindings (`crates/ir-py`) expose vectorized division rollouts to the PyTorch GNN distillation and evaluation scripts (`rl/`), while `crates/ir-wasm` compiles the core simulator and GNN inference engine for the browser console (`viewer/`).

```
flowchart LR
  subgraph Data["Real Public Data Sources"]
    OSM["Geofabrik Eastern India OSM"]
    DEM["Copernicus DEM GLO-30"]
    GTFS["India_GTFS Timetables"]
    DEL["Empirical Seasonal Delays"]
  end

  subgraph ETL["Config-Driven ETL (Python)"]
    YAML["etl/configs/*.yaml"]
    BUILD["etl/build_division_auto.py"]
    SNAP["Compiled Corridor Snapshots (.bin)"]
  end

  subgraph Core["Pure-Rust Simulation & Safety Kernel"]
    PHYS["ir-physics (RDSO TC-27)"]
    EI["ir-interlocking (MACLS + Kavach)"]
    SIM["ir-sim (TrackGraph + gnn_infer.rs)"]
  end

  subgraph RL["PyO3 & Hierarchical GNN+RL"]
    PYO3["ir-py (IrDivisionVecEnv)"]
    GNN["HierarchicalDivisionAgent + Rollout"]
  end

  subgraph Web["Live Browser Console (WASM + Web Worker)"]
    WASM["ir-wasm (WebAssembly)"]
    UI["viewer/ (MapLibre GL + EI + COA)"]
  end

  OSM & DEM & GTFS & DEL --> BUILD
  YAML --> BUILD --> SNAP
  SNAP --> SIM
  PHYS & EI --> SIM
  SIM --> PYO3 --> GNN
  GNN --> SIM
  SIM --> WASM --> UI

```

| Layer | Source | Usage in `ir-sim` | 
| ----- | ----- | ----- | 
| Track geometry and stations | Geofabrik India Eastern Zone OpenStreetMap (`eastern-zone-latest.osm.pbf`) | Broad-gauge (1676 mm) rail centerlines, multi-candidate anchor snapping, station and halt nodes | 
| Elevation and gradients | Copernicus DEM GLO-30 (`copernicus-dem-30m.s3.amazonaws.com`, 12 tiles N21-N25 x E086-E088) | 30 m elevation sampling, bridge/tunnel masking, Savitzky-Golay smoothing, +/-0.0060 non-ghat ruling gradient and +/-0.0025 yard clamp | 
| Timetables | `reclaimchennai/India_GTFS` (`indian-railways.zip`, `kolkata-suburban-rail.zip`) | Uncapped Wednesday-active national and suburban passenger schedules (< 90 s duplicate-feed filter only) | 
| Empirical delays | Hugging Face `pjay-in/indian-railways-delays` | Calibrated seasonal entry-delay distributions (Normal, Monsoon, WinterFog) | 
| Train resistance and traction | RDSO Technical Circular TC-27 | Consist-specific Davis/TC-27 running and breakaway resistance, tractive effort curves, rotational inertia | 
| Signalling and ATP | IRSEM / IRISET MACLS and Kavach Specifications | 4-aspect MACLS cascading, 120 m / 180 m overlaps, route/point/flank locking, Kavach braking supervision | 

## Scope, limitations, and roadmap

* Major junctions (HWH, SDAH, KGP, BWN, BDC, DKAE) are modeled with platform capacities, 750 m passing loops, dedicated point track circuits, and converging-junction EI merge signals rather than full turnout-by-turnout Signal Interlocking Plans (SIPs) with shunting yards.

* Terminating EMU and Express trains despawn cleanly after dwell without physically reversing as the next paired service or sharing crew and locomotive pools.

* Because Indian Railways freight timetables are non-public, daily heavy freight (WAG-9H + 58 BOXN rakes) is injected stochastically along real freight-bearing trunks and cross-zone links (HWH-KGP-RHE, KGP-BHC, HWH-BWN-BHW, KGP-ADL-DKAE-BWN/RHA).

* Planned for v1.2: turnout-level yard SIP modeling at major terminals (HWH, SDAH, KGP) and physical EMU rake-linking with crew-turnback constraints.

## Project layout

```
crates/
  ir-physics/       RDSO TC-27 multi-block train dynamics, resistance, and grade-stall detection
  ir-interlocking/  IRSEM/MACLS 4-aspect interlocking, route/flank locking, and Kavach ATP
  ir-sim/           TrackGraph simulator and Rust distilled GNN inference (gnn_infer.rs)
  ir-py/            PyO3 bindings and vectorized rollout verifier (IrDivisionVecEnv)
  ir-wasm/          WebAssembly package for live in-browser simulation and fault injection
etl/                Declarative YAML division configs, build_division_auto.py, and ETL tests
rl/                 GNN distillation, zero-shot and mega-network eval scripts, and checkpoints
viewer/             Live browser console (MapLibre GL, sim_worker.js, EI schematic, COA stringline)
data/               Raw public inputs (data/raw/) and compiled corridor snapshots (data/corridors/)
CITATION.cff        Machine-readable citation metadata

```

## Credits, citation, and license

Released under the MIT License by Rupam Neogi (`@plant7-arch`).

If you use `ir-sim` in research or engineering work, please cite it using `CITATION.cff`:

```
@software{neogi2026irsim,
  author  = {Neogi, Rupam},
  title   = {IR-Sim: Indian Railways Digital Twin and Hierarchical GNN+RL Signal Controller},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/plant7-arch/ir-sim},
  license = {MIT}
}

```