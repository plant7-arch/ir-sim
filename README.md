<h1 align="center">
  <img src="viewer/assets/logo.png" height="48" align="absmiddle" alt="IR-Sim Greater Kolkata network logo" />&nbsp; IR-Sim
</h1>

<h3 align="center">Pure Rust Indian Railways digital twin &amp; hierarchical GNN signal controller</h3>

<p align="center">
  <a href="https://plant7-arch.github.io/ir-sim/"><img src="https://img.shields.io/badge/Live_Console-Try_in_Browser-c724c4?style=flat&logo=googlechrome&logoColor=white" alt="Live Console" /></a>
  <a href="#benchmarks"><img src="https://img.shields.io/badge/Benchmarks-8%2F8_Swept-22c55e?style=flat&logo=checkmarx&logoColor=white" alt="8/8 Benchmarks Swept" /></a>
  <a href="#benchmarks"><img src="https://img.shields.io/badge/Safety-0_SPADs_%7C_0_Collisions-005CED?style=flat" alt="Zero Safety Violations" /></a>
  <a href="#try-it-in-your-browser"><img src="https://img.shields.io/badge/Browser-WebAssembly-654FF0?style=flat&logo=webassembly&logoColor=white" alt="WebAssembly Console" /></a>
</p>

<p align="center">
  <a href="crates/"><img src="https://img.shields.io/badge/Engine-Pure_Rust_%2B_PyO3-E65100?style=flat&logo=rust&logoColor=white" alt="Pure Rust + PyO3" /></a>
  <a href="rl/"><img src="https://img.shields.io/badge/Policy-Hierarchical_GNN_%2B_Rollout-8B5CF6?style=flat&logo=pytorch&logoColor=white" alt="Hierarchical GNN + Rollout" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/plant7-arch/ir-sim" alt="License: MIT" /></a>
  <a href="https://github.com/plant7-arch/ir-sim/actions/workflows/ci.yml"><img src="https://github.com/plant7-arch/ir-sim/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
</p>

<div align="center">
  <a href="https://plant7-arch.github.io/ir-sim/">
    <img width="720" height="405" alt="IR-Sim live Greater Kolkata railway digital twin" src="viewer/assets/hero.webp" />
  </a>
</div>

<p align="center">
  <em>2,393.71 km Greater Kolkata railway digital twin with pure Rust physics, MACLS interlocking, Kavach ATP, and live GNN dispatching. <a href="https://plant7-arch.github.io/ir-sim/">Try the live console in your browser.</a></em>
</p>

<br />

IR-Sim is a pure Rust and PyO3 railway physics digital twin, Electronic Interlocking (EI) safety kernel, and Hierarchical Graph Neural Network plus counterfactual rollout signal controller for Indian Railways. It is built from scratch on public OpenStreetMap, Copernicus DEM, and GTFS timetable datasets.

The unified Greater Kolkata network stitches ER Howrah, ER Sealdah, SER Kharagpur, and the Andul–Calcutta Chord Link (ACCL) into one connected `TrackGraph` covering **2,393.71 km**, 34 corridors, 576 unique stations, 5,776 track circuits, 2,190 signals, 108 single-line sections, quadruple-track Fast/Slow suburban trunks, and **3,013 daily trains** (2,813 uncapped real GTFS plus 200 heavy freight). A full 24-hour single-threaded Rust replay finishes in **32.1 s** (**118.1 train-hours/s**), and the same engine compiles to WebAssembly to run live in the browser.

## Benchmarks

Evaluated on identical held-out seeds across 3 standalone uncapped divisions (Suite A, 10 seeds `5000..5009`) and 5 strictly held-out 2,393.71 km Greater Kolkata Mega-Network scenarios (Suite B, 5 seeds `6000..6004`). Every policy achieves **100.0% completion** and **0 SPADs, 0 collisions, and 0 handoff violations** on every seed.

`Distilled GNN + Rollout` (`rl/checkpoints/best_multidiv_gnn.pt`, 254 KiB) is trained strictly on the 3 standalone divisions (keeping the Mega-Network held out) and beats FCFS, Heuristic-Priority, and Heuristic-StaticReroute on **8/8 benchmarks**:

| Benchmark | Network / scenario | Distilled GNN + Rollout PWD | vs FCFS | vs Heuristic-Priority | vs StaticReroute |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Suite A: ER Howrah | 968.33 km, 12 corr, 44 SL, 1,153 trains/day | 2,420,740 s | **-5.89%** | **-4.55%** | **-4.55%** |
| Suite A: ER Sealdah | 673.51 km, 12 corr, 34 SL, 1,499 trains/day | 4,017,737 s | **-0.31%** | **-0.95%** | **-0.95%** |
| Suite A: SER Kharagpur | 729.87 km, 9 corr, 30 SL, 519 trains/day | 498,648 s | **-3.53%** | **-0.54%** | **-0.54%** |
| Suite B: Mega Normal + TSRs | 2,393.71 km, 34 corr, 3,013 trains/day | 6,347,256 s | **-5.03%** | **-4.16%** | **-4.16%** |
| Suite B: Mega DKAE Outage 3h | Dankuni 3h peak blockage | 6,713,135 s | **-9.09%** | **-8.49%** | **-6.55%** |
| Suite B: Mega Winter Fog | 75 km/h fog cap across 34 corridors | 12,253,442 s | **-3.34%** | **-2.94%** | **-2.94%** |
| Suite B: Mega Severe TSR 4h | Chord 4h 25 km/h severe TSR | 8,595,601 s | **-4.43%** | **-4.34%** | **-4.34%** |
| Suite B: Mega Fog + Compound | Winter Fog + 2h blockage + 3h HWH outage | 12,304,799 s | **-3.37%** | **-2.85%** | **-2.72%** |

Full 5-policy tables (including zero-shot `Core-Trained GNN`, express p50/p90 delays, reroutes, overtakes, and yield counts) and distillation details are in [docs/benchmarks.md](docs/benchmarks.md).

## Quick start

### Try it in your browser

<a href="https://plant7-arch.github.io/ir-sim/"><img src="https://img.shields.io/badge/Live_Console-Try_in_Browser-c724c4?style=flat&logo=googlechrome&logoColor=white" alt="Live Console" /></a>

Run the pure Rust physics engine, MACLS Electronic Interlocking, Kavach ATP, and distilled GNN dispatcher live in a Web Worker (`viewer/sim_worker.js`) with nothing to install. Compare any two policies side-by-side in shadow mode, inject station-targeted faults (outages, severe TSRs, winter fog), toggle Dark Geo and Terrain MapLibre GL basemaps, and inspect the EI track-circuit schematic, COA time–distance stringline, and live Train/Station Inspector.

### Run Rust tests & local WebAssembly console

```bash
git clone https://github.com/plant7-arch/ir-sim.git && cd ir-sim

# Run Rust physics, interlocking, and safety tests
cargo test --release --workspace
cargo clippy --workspace --all-targets -- -D warnings

# Build and serve the live browser console locally (requires wasm-pack)
wasm-pack build crates/ir-wasm --target web --release --out-dir ../../viewer/pkg
python3 -m http.server 8000 --directory viewer   # open http://localhost:8000
```

External corridor `.bin` replay tests run automatically when compiled snapshots are present in `data/corridors/` and skip cleanly on a fresh clone.

### Python environment, PyO3 build & benchmarks

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install pyyaml numpy scipy rasterio osmium requests torch pytest maturin
maturin develop --release -m crates/ir-py/Cargo.toml

python3 rl/eval_multidiv_final.py
```

To rebuild divisions and the Greater Kolkata Mega-Network from raw OSM, Copernicus DEM, and GTFS archives, see [docs/etl.md](docs/etl.md).

## Documentation

| Guide | What it covers |
| :--- | :--- |
| [docs/architecture.md](docs/architecture.md) | System architecture diagram, RDSO TC-27 multi-block physics, MACLS interlocking & Kavach ATP, Rust GNN inference, WASM/PyO3 crates, and scope/roadmap |
| [docs/benchmarks.md](docs/benchmarks.md) | Full 5-policy Suite A & Suite B benchmark tables, `HierarchicalDivisionAgent` (`F_FOCAL = 18`) + counterfactual rollout verifier, distillation/DAgger recipe, and runtime breakdown |
| [docs/etl.md](docs/etl.md) | Public data provenance (OSM, Copernicus DEM GLO-30, India_GTFS, seasonal delays), raw dataset setup, and division/Mega-Network rebuild commands |

## Project layout

```text
crates/
  ir-core/          TrackGraph topology, station/circuit/switch primitives, and train state
  ir-physics/       RDSO TC-27 multi-block train dynamics, resistance, and grade-stall detection
  ir-interlocking/  IRSEM/MACLS 4-aspect interlocking, route/flank locking, and Kavach ATP
  ir-sim/           Discrete-time simulator, corridor snapshots, and Rust GNN inference (gnn_infer.rs)
  ir-py/            PyO3 bindings and vectorized rollout verifier (IrDivisionVecEnv)
  ir-wasm/          WebAssembly package for live in-browser simulation and fault injection
docs/               Architecture, full benchmark tables, and ETL/data provenance guides
etl/                Declarative YAML division configs, build_division_auto.py, WASM asset exporter, and tests
rl/                 Hierarchical GNN distillation, zero-shot & mega-network eval scripts, and checkpoints
viewer/             Live browser console (MapLibre GL, sim_worker.js, EI schematic, COA stringline, assets)
data/               Raw public inputs (data/raw/) and compiled corridor snapshots (data/corridors/)
CITATION.cff        Machine-readable citation metadata
```

## Credits and license

Released under the [MIT License](LICENSE) by Rupam Neogi (`@plant7-arch`).

If you use `ir-sim` in research or engineering work, please cite it using [`CITATION.cff`](CITATION.cff):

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