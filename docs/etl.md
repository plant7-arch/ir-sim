# Data Provenance & ETL Pipeline

Reference for all public datasets used by `ir-sim` and instructions for rebuilding compiled division and Greater Kolkata Mega-Network snapshots from raw inputs.

## Data provenance

| Layer | Source | Usage in `ir-sim` |
| :--- | :--- | :--- |
| Track geometry and stations | Geofabrik India Eastern Zone OpenStreetMap (`eastern-zone-latest.osm.pbf`) | Broad-gauge (1,676 mm) rail centerlines, multi-candidate anchor snapping, station and halt nodes |
| Elevation and gradients | Copernicus DEM GLO-30 (`copernicus-dem-30m.s3.amazonaws.com`, 12 tiles: N21–N22 × E086–E088 and N23–N25 × E087–E088) | 30 m elevation sampling, bridge/tunnel masking, Savitzky-Golay smoothing, ±0.0060 non-ghat ruling gradient and ±0.0025 yard clamp |
| Timetables | `reclaimchennai/India_GTFS` (`indian-railways.zip`, `kolkata-suburban-rail.zip`) | Uncapped Wednesday-active national and suburban passenger schedules (< 90 s duplicate-feed filter only) |
| Empirical delays | Hugging Face `pjay-in/indian-railways-delays` | Calibrated seasonal entry-delay distributions (Normal, Monsoon, WinterFog) |
| Train resistance and traction | RDSO Technical Circular TC-27 | Consist-specific Davis/TC-27 running and breakaway resistance, tractive effort curves, rotational inertia |
| Signalling and ATP | IRSEM / IRISET MACLS and Kavach Specifications | 4-aspect MACLS cascading, 120 m / 180 m overlaps, route/point/flank locking, Kavach braking supervision |

## Rebuilding divisions from raw public data

1. Download the raw Geofabrik OSM extract (`data/raw/eastern-zone-latest.osm.pbf`) and `India_GTFS` archives (`data/raw/gtfs/indian-railways.zip`, `data/raw/gtfs/kolkata-suburban-rail.zip`) automatically with `python3 etl/download_data.py` (or place them manually).
2. Any remaining Copernicus DEM GLO-30 tiles download automatically into `data/raw/dem/` during the build.
3. Optional: regenerate `data/corridors/hwh_bwn_delay_profile.json` from Hugging Face with `python3 etl/calibrate_delays.py`.

Run the declarative YAML division builder for each standalone division and the unified Mega-Network:

```bash
python3 etl/build_division_auto.py --config etl/configs/howrah_division_full.yaml --out-prefix data/corridors/howrah_division_full
python3 etl/build_division_auto.py --config etl/configs/sealdah_division.yaml --out-prefix data/corridors/sealdah_division
python3 etl/build_division_auto.py --config etl/configs/kharagpur_division.yaml --out-prefix data/corridors/kharagpur_division
python3 etl/build_division_auto.py --config etl/configs/greater_kolkata_mega.yaml --out-prefix data/corridors/greater_kolkata_mega

# Verify ETL geometry, gradients, switches, and timetable invariants
pytest etl/test_division_auto.py -v
```

## Exporting browser WASM assets

After rebuilding snapshots in `data/corridors/`, package gzipped `.bin.gz` snapshots and the calibrated delay profile into `viewer/assets/` for the WebAssembly console:

```bash
python3 etl/export_wasm_assets.py
```
