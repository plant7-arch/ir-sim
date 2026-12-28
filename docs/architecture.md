# Architecture & Simulation Kernel

Technical reference for `ir-sim`: physics, Electronic Interlocking (EI), Kavach ATP, learned dispatching, browser WebAssembly deployment, and current modeling scope.

## System overview

The simulation separates physics, safety interlocking, learned dispatching, and browser visualization across dedicated Rust crates and Python pipelines:

```mermaid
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

## Crate breakdown

| Crate / module | Responsibility |
| :--- | :--- |
| `crates/ir-core` | Core `TrackGraph` data structures: stations, track circuits, facing/trailing switches, rolling stock definitions, and train kinematics state. |
| `crates/ir-physics` | RDSO TC-27 multi-block longitudinal train dynamics with continuous train lengths spanning multiple track circuits, rotational inertia, tail-to-head governing maximum permissible speed (MPS), and grade-stall detection. |
| `crates/ir-interlocking` | Hard-constrained IRSEM / IRISET Electronic Interlocking (EI) safety kernel and consist-specific Kavach ATP continuous braking supervision. |
| `crates/ir-sim` | Discrete-time simulation engine, bincode/JSON `CorridorSnapshot` loader, disruption & fault injection, stochastic freight generation, baseline dispatchers, and zero-dependency Rust distilled GNN inference (`gnn_infer.rs`). |
| `crates/ir-py` | PyO3 bindings exposing vectorized division environments and counterfactual rollout verification (`IrDivisionVecEnv.rollout_verify_batch`) to PyTorch training and evaluation scripts in `rl/`. |
| `crates/ir-wasm` | WebAssembly target compiling the exact same Rust physics, EI safety kernel, and distilled GNN dispatcher for live in-browser execution inside `viewer/sim_worker.js`. |

## Multi-block train physics (`ir-physics`)

- Follows **RDSO Technical Circular TC-27** for consist-specific running resistance, breakaway resistance, tractive effort curves, and rotational inertia.
- Models continuous physical train lengths spanning multiple track circuits simultaneously:
  - **288 m / 520 t** 12-car AC Traction Suburban EMU
  - **384 m / 820 t** 16-car Vande Bharat
  - **597 m / 1,179 t** WAP-7 + 24-coach LHB Express (596.56 m)
  - **642 m / 4,846 t** WAG-9H + 58 loaded BOXN heavy freight (641.74 m)
- Enforces tail-to-head governing MPS across all occupied track circuits and detects grade stalls on steep rulings.

## Electronic Interlocking & Kavach ATP (`ir-interlocking`)

Every dispatcher action (heuristic or learned GNN) is filtered through the hard safety kernel, guaranteeing **0 SPADs, 0 collisions, and 0 handoff violations**:

- **4-aspect MACLS cascading**: Red / Yellow / Double Yellow / Green aspect propagation tied to ahead route clearance.
- **Overlaps & locking**: 120 m signal overlaps, 180 m block overlaps, point locking, flank protection locking, and sequential sub-route release.
- **Single-line Absolute Block**: Directional token control across all 108 single-line sections with 2-berth crossing anti-deadlock logic.
- **Kavach ATP**: Consist-specific continuous braking curve supervision (End-of-Authority / EoA) preventing overspeed and signal passed at danger (SPAD) events.

## Browser console (`ir-wasm` & `viewer/`)

The browser console runs the full Rust engine and distilled GNN weights (`viewer/assets/best_multidiv_gnn.bin`) locally inside a Web Worker (`viewer/sim_worker.js`):

- **Shadow-mode policy comparison**: Run Policy A alongside Policy B on the identical network, seed, and disruption profile.
- **Interactive fault injection**: Trigger station-targeted outages, severe Temporary Speed Restrictions (TSRs), and regional Winter Fog live.
- **Geospatial & signalling views**: Switch between Dark Geo and Terrain MapLibre GL basemaps with Survey of India state boundaries and an official 36-state/UT India locator inset, alongside the EI track-circuit schematic, COA time–distance stringline, and live Train/Station Inspector.

## Scope, limitations, and roadmap

- **Junction granularity**: Major junctions (`HWH`, `SDAH`, `KGP`, `BWN`, `BDC`, `DKAE`) are modeled with platform capacities, 750 m passing loops, dedicated point track circuits, and converging-junction EI merge signals rather than full turnout-by-turnout Signal Interlocking Plans (SIPs) with shunting yards.
- **Rake turnaround**: Terminating EMU and Express trains despawn cleanly after dwell without physically reversing as the next paired service or sharing crew and locomotive pools.
- **Freight timetables**: Because Indian Railways freight timetables are non-public, daily heavy freight (WAG-9H + 58 BOXN rakes, 200 trains/day on the Mega-Network) is injected stochastically along real freight-bearing trunks and cross-zone links (`HWH–KGP–RHE`, `KGP–BHC`, `HWH–BWN–BHW`, `KGP–ADL–DKAE–BWN/RHA`).
- **Planned for v1.2**: Turnout-level yard SIP modeling at major terminals (`HWH`, `SDAH`, `KGP`) and physical EMU rake-linking with crew-turnback constraints.
