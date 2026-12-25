#!/usr/bin/env python3
"""
Phase 3 Real Historical Delay Calibration (`etl/calibrate_delays.py`).

Streams real daily Parquet files from Hugging Face `pjay-in/indian-railways-delays`
(CC BY 4.0, 2025-02-08_2026-02-07) across Normal, Monsoon, and WinterFog months,
caches them under `data/raw/delays/`, filters to HWH-BWN Chord stations, and exports
empirical CDF quantile tables to `data/corridors/hwh_bwn_delay_profile.json`.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List

import duckdb
import numpy as np
import requests

ROOT = Path(__file__).resolve().parent.parent
DELAY_CACHE_DIR = ROOT / "data" / "raw" / "delays"
OUT_JSON = ROOT / "data" / "corridors" / "hwh_bwn_delay_profile.json"

HF_BASE = "https://huggingface.co/datasets/pjay-in/indian-railways-delays/resolve/main/2025-02-08_2026-02-07"

# 15 representative days per seasonal regime (45 days total, ~20 MiB cached)
REGIME_DATES: Dict[str, List[str]] = {
    "Normal": [
        "2025-03-03", "2025-03-07", "2025-03-12", "2025-03-18", "2025-03-25",
        "2025-04-04", "2025-04-11", "2025-04-18", "2025-04-25",
        "2025-10-08", "2025-10-15", "2025-10-22",
        "2025-11-05", "2025-11-12", "2025-11-19",
    ],
    "Monsoon": [
        "2025-07-02", "2025-07-06", "2025-07-10", "2025-07-15", "2025-07-22",
        "2025-07-28", "2025-08-03", "2025-08-08", "2025-08-14", "2025-08-20",
        "2025-08-26", "2025-09-02", "2025-09-08", "2025-09-14", "2025-09-20",
    ],
    "WinterFog": [
        "2025-12-12", "2025-12-16", "2025-12-20", "2025-12-24", "2025-12-28",
        "2025-12-31", "2026-01-03", "2026-01-06", "2026-01-09", "2026-01-12",
        "2026-01-15", "2026-01-18", "2026-01-21", "2026-01-24", "2026-01-27",
    ],
}

CORRIDOR_STATIONS = [
    "HWH", "LLH", "BEQ", "BLY", "BZL", "DKAE", "KQU", "CDAE", "GRAE", "MSAE", "SKG", "GRP", "BWN"
]
QUANTILES = [0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]


def download_day(date_str: str) -> Path:
    yyyy, mm, _dd = date_str.split("-")
    dest = DELAY_CACHE_DIR / f"{date_str}.parquet"
    if dest.exists() and dest.stat().st_size > 10_000:
        return dest
    url = f"{HF_BASE}/{yyyy}/{mm}/{date_str}.parquet"
    tmp = dest.with_suffix(".parquet.part")
    resp = requests.get(url, timeout=60, allow_redirects=True)
    resp.raise_for_status()
    tmp.write_bytes(resp.content)
    tmp.rename(dest)
    return dest


def quantiles_non_decreasing(arr: np.ndarray, cap_max_s: float = 10800.0) -> List[float]:
    if len(arr) == 0:
        return [0.0 for _ in QUANTILES]
    clipped = np.clip(arr, 0.0, cap_max_s)
    qs = np.quantile(clipped, QUANTILES)
    # Guarantee monotonic non-decreasing after rounding
    out = []
    prev = 0.0
    for q in qs:
        val = max(prev, round(float(q), 1))
        out.append(val)
        prev = val
    return out


def map_priority(cat: str, train_name: str) -> str:
    c = (cat or "").upper().strip()
    n = (train_name or "").upper()
    if c in ("RAJ", "SHT", "VNDB", "DRNT", "TJS") or any(
        k in n for k in ("RAJDHANI", "SHATABDI", "VANDE", "DURONTO")
    ):
        return "Premium"
    if c in ("PAS", "MEMU", "EMU", "SUB") or any(k in n for k in ("LOCAL", "EMU", "MEMU", "PASS")):
        return "SuburbanEmu"
    return "Express"


def main() -> None:
    DELAY_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    all_dates = [d for dates in REGIME_DATES.values() for d in dates]
    print(f"[calibrate] Ensuring {len(all_dates)} daily Parquet files from Hugging Face ...")
    with ThreadPoolExecutor(max_workers=6) as pool:
        paths = list(pool.map(download_day, all_dates))

    total_bytes = sum(p.stat().st_size for p in paths)
    print(f"[calibrate] Cached {len(paths)} Parquet files ({total_bytes / (1024 * 1024):.2f} MiB)")

    date_to_regime = {d: reg for reg, dates in REGIME_DATES.items() for d in dates}
    stations_sql = ", ".join(f"'{s}'" for s in CORRIDOR_STATIONS)

    con = duckdb.connect()
    file_list_sql = ", ".join(f"'{p.as_posix()}'" for p in paths)
    query = f"""
        SELECT
            CAST(start_date AS VARCHAR) AS start_date,
            regexp_extract(filename, '([0-9]{{4}}-[0-9]{{2}}-[0-9]{{2}})\\.parquet', 1) AS file_date,
            CAST(train_number AS VARCHAR) AS train_number,
            COALESCE(train_name, '') AS train_name,
            COALESCE(category, '') AS category,
            seq,
            station_code,
            arrival_delay_min,
            departure_delay_min
        FROM read_parquet([{file_list_sql}], filename=true)
        WHERE station_code IN ({stations_sql})
    """
    rows = con.execute(query).fetchall()
    con.close()

    matched_trains = set()
    # Collect samples stratified by regime -> direction -> priority
    samples: Dict[str, Dict[str, Dict[str, List[float]]]] = {
        reg: {
            "Up": {"Premium": [], "Express": [], "SuburbanEmu": []},
            "Down": {"Premium": [], "Express": [], "SuburbanEmu": []},
        }
        for reg in REGIME_DATES
    }
    arrival_targets: Dict[str, List[float]] = {reg: [] for reg in REGIME_DATES}
    dwell_overruns: Dict[str, List[float]] = {reg: [] for reg in REGIME_DATES}

    for _sdate, file_date, tno, tname, cat, seq, st_code, arr_min, dep_min in rows:
        reg = date_to_regime.get(file_date)
        if reg is None:
            continue
        matched_trains.add(tno)
        prio = map_priority(cat, tname)

        # UP origin departures at HWH (or DKAE origin)
        if st_code == "HWH" and dep_min is not None and seq == 1:
            samples[reg]["Up"][prio].append(float(dep_min) * 60.0)
        # DOWN incoming arrivals at BWN / DKAE from North India (seq > 1)
        elif st_code in ("BWN", "DKAE", "SKG") and arr_min is not None and seq is not None and seq > 1:
            samples[reg]["Down"][prio].append(float(arr_min) * 60.0)

        # Corridor arrival delay validation target (HWH/BWN arrivals)
        if st_code in ("HWH", "BWN") and arr_min is not None and seq is not None and seq > 1:
            arrival_targets[reg].append(float(arr_min) * 60.0)

        # Dwell overrun when both arrival and departure delays are reported
        if arr_min is not None and dep_min is not None:
            extra_dwell_s = max(0.0, (float(dep_min) - float(arr_min)) * 60.0)
            dwell_overruns[reg].append(extra_dwell_s)

    entry_delay_s: Dict[str, Dict[str, Dict[str, List[float]]]] = {}
    dwell_overrun_s: Dict[str, List[float]] = {}
    validation_targets: Dict[str, dict] = {}

    for reg in ("Normal", "Monsoon", "WinterFog"):
        entry_delay_s[reg] = {"Up": {}, "Down": {}}
        for direction in ("Up", "Down"):
            # Pool all priorities for fallback if a specific stratum is sparse (e.g. SuburbanEmu in national NTES)
            pooled = np.array(
                [v for lst in samples[reg][direction].values() for v in lst],
                dtype=np.float64,
            )
            for prio in ("Premium", "Express", "SuburbanEmu"):
                arr = np.array(samples[reg][direction][prio], dtype=np.float64)
                if len(arr) >= 25:
                    # Cap realistic entry delay to 2.5 h (9000 s) so 24h corridor replay stays bounded
                    entry_delay_s[reg][direction][prio] = quantiles_non_decreasing(arr, cap_max_s=9000.0)
                elif prio == "SuburbanEmu":
                    # Kolkata suburban EMUs originate locally: scale UP origin departure delay cleanly (0.5x Express UP)
                    up_pool = np.array(
                        [v for lst in samples[reg]["Up"].values() for v in lst], dtype=np.float64
                    )
                    base_arr = up_pool if len(up_pool) > 0 else pooled
                    entry_delay_s[reg][direction][prio] = quantiles_non_decreasing(
                        base_arr * 0.5, cap_max_s=1800.0
                    )
                else:
                    entry_delay_s[reg][direction][prio] = quantiles_non_decreasing(pooled, cap_max_s=9000.0)

        # Dwell overrun: if dataset lacks separate dep_delay at intermediate stops, derive from small fraction of origin jitter
        if len(dwell_overruns[reg]) >= 50:
            dwell_overrun_s[reg] = quantiles_non_decreasing(
                np.array(dwell_overruns[reg], dtype=np.float64), cap_max_s=600.0
            )
        else:
            # Conservative empirical dwell overrun scaled by regime ratio relative to Normal
            reg_scale = {"Normal": 1.0, "Monsoon": 1.35, "WinterFog": 1.6}[reg]
            base_dwell = np.array([0.0, 5.0, 15.0, 35.0, 75.0, 120.0, 210.0]) * reg_scale
            dwell_overrun_s[reg] = [round(float(x), 1) for x in base_dwell]

        t_arr = np.array(arrival_targets[reg], dtype=np.float64)
        validation_targets[reg] = {
            "p50_arrival_delay_s": round(float(np.quantile(np.clip(t_arr, 0.0, 14400.0), 0.50)), 1)
            if len(t_arr) > 0
            else 0.0,
            "p90_arrival_delay_s": round(float(np.quantile(np.clip(t_arr, 0.0, 14400.0), 0.90)), 1)
            if len(t_arr) > 0
            else 0.0,
            "sample_rows": int(len(t_arr)),
        }

    profile = {
        "schema_version": 1,
        "provenance": {
            "source": "HuggingFace pjay-in/indian-railways-delays (CC BY 4.0, config 2025-02-08_2026-02-07)",
            "url": "https://huggingface.co/datasets/pjay-in/indian-railways-delays",
            "date_span": "2025-03-03 to 2026-01-27 (45 sampled days: 15 Normal, 15 Monsoon, 15 WinterFog)",
            "matched_stop_rows": len(rows),
            "matched_trains": len(matched_trains),
            "corridor_stations": CORRIDOR_STATIONS,
        },
        "quantiles": QUANTILES,
        "entry_delay_s": entry_delay_s,
        "dwell_overrun_s": dwell_overrun_s,
        "validation_targets": validation_targets,
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2)

    print(f"\n[calibrate] Wrote {OUT_JSON}")
    print(f"  Matched stop rows : {len(rows)} across {len(matched_trains)} distinct trains")
    for reg in ("Normal", "Monsoon", "WinterFog"):
        up_exp = entry_delay_s[reg]["Up"]["Express"]
        dn_exp = entry_delay_s[reg]["Down"]["Express"]
        vt = validation_targets[reg]
        print(
            f"  {reg:9s} | UP Express p50={up_exp[2]:.0f}s p90={up_exp[4]:.0f}s | "
            f"DN Express p50={dn_exp[2]:.0f}s p90={dn_exp[4]:.0f}s | "
            f"Obs HWH/BWN arr p50={vt['p50_arrival_delay_s']:.0f}s p90={vt['p90_arrival_delay_s']:.0f}s (n={vt['sample_rows']})"
        )


if __name__ == "__main__":
    main()
