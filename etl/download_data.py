#!/usr/bin/env python3
"""Download and cache real OSM, Copernicus DEM GLO-30, and India_GTFS raw data."""

import os
import sys
from pathlib import Path
import requests

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

DOWNLOADS = [
    (
        "eastern-zone-latest.osm.pbf",
        "https://download.geofabrik.de/asia/india/eastern-zone-latest.osm.pbf",
    ),
    (
        "dem/Copernicus_DSM_COG_10_N22_00_E087_00_DEM.tif",
        "https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N22_00_E087_00_DEM/Copernicus_DSM_COG_10_N22_00_E087_00_DEM.tif",
    ),
    (
        "dem/Copernicus_DSM_COG_10_N22_00_E088_00_DEM.tif",
        "https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N22_00_E088_00_DEM/Copernicus_DSM_COG_10_N22_00_E088_00_DEM.tif",
    ),
    (
        "dem/Copernicus_DSM_COG_10_N23_00_E087_00_DEM.tif",
        "https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N23_00_E087_00_DEM/Copernicus_DSM_COG_10_N23_00_E087_00_DEM.tif",
    ),
    (
        "dem/Copernicus_DSM_COG_10_N23_00_E088_00_DEM.tif",
        "https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N23_00_E088_00_DEM/Copernicus_DSM_COG_10_N23_00_E088_00_DEM.tif",
    ),
    (
        "gtfs/indian-railways.zip",
        "https://github.com/reclaimchennai/India_GTFS/raw/main/india/indian-railways.zip",
    ),
    (
        "gtfs/kolkata-suburban-rail.zip",
        "https://github.com/reclaimchennai/India_GTFS/raw/main/west-bengal/kolkata/suburban-rail.zip",
    ),
]


def download_file(rel_path: str, url: str) -> None:
    dest = RAW_DIR / rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 10_000:
        print(f"[cached] {rel_path} ({dest.stat().st_size / (1024 * 1024):.2f} MiB)")
        return

    print(f"[downloading] {url} -> {rel_path}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=60, allow_redirects=True) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        written = 0
        with open(tmp, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    written += len(chunk)
        tmp.rename(dest)
        print(f"[done] {rel_path} ({written / (1024 * 1024):.2f} MiB, expected {total / (1024 * 1024):.2f} MiB)")


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    failures = []
    for rel_path, url in DOWNLOADS:
        try:
            download_file(rel_path, url)
        except Exception as exc:
            print(f"[ERROR] {rel_path} ({url}): {exc}", file=sys.stderr)
            failures.append((rel_path, url, str(exc)))
    if failures:
        print("\nFailed downloads:", file=sys.stderr)
        for rel_path, url, err in failures:
            print(f"  - {rel_path}: {url} -> {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
