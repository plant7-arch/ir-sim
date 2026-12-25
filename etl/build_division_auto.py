#!/usr/bin/env python3
"""
Phase 6A Generic YAML-Driven Automated Indian Railways Division ETL.

Builds any Indian Railways division from a declarative YAML config using:
  1. Cached Geofabrik OSM (.osm.pbf) rail ways + station/halt nodes
  2. Copernicus DEM GLO-30 COG tiles (auto-downloading missing tiles)
  3. reclaimchennai/India_GTFS (national + suburban)

CLI:
  python3 etl/build_division_auto.py \
      --config etl/configs/howrah_division_full.yaml \
      --out-prefix data/corridors/howrah_division_full
"""

from __future__ import annotations

import argparse
import csv
import heapq
import io
import json
import math
import re
import subprocess
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import osmium
import rasterio
import requests
import yaml
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
DEM_DIR = RAW_DIR / "dem"
OSM_PBF = RAW_DIR / "eastern-zone-latest.osm.pbf"
GTFS_NATIONAL = RAW_DIR / "gtfs" / "indian-railways.zip"
GTFS_SUBURBAN = RAW_DIR / "gtfs" / "kolkata-suburban-rail.zip"


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6_371_000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def parse_maxspeed_kmh(val: Optional[str]) -> Optional[float]:
    if not val:
        return None
    m = re.search(r"(\d+(?:\.\d+)?)", val)
    if not m:
        return None
    v = float(m.group(1))
    return v if 15.0 <= v <= 160.0 else None


def parse_gtfs_time_s(t_str: str) -> Optional[float]:
    if not t_str or ":" not in t_str:
        return None
    parts = t_str.strip().split(":")
    if len(parts) != 3:
        return None
    try:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
    except ValueError:
        return None


def ensure_dem_tiles(dem_cfg: dict) -> List[Path]:
    DEM_DIR.mkdir(parents=True, exist_ok=True)
    s3_base = dem_cfg.get("s3_base", "https://copernicus-dem-30m.s3.amazonaws.com")
    if "tiles" in dem_cfg:
        tile_coords = [(int(lat), int(lon)) for lat, lon in dem_cfg["tiles"]]
    else:
        lat_lo, lat_hi = dem_cfg["lat_range"]
        lon_lo, lon_hi = dem_cfg["lon_range"]
        tile_coords = [
            (lat, lon)
            for lat in range(lat_lo, lat_hi + 1)
            for lon in range(lon_lo, lon_hi + 1)
        ]
    paths = []
    for lat, lon in tile_coords:
        name = f"Copernicus_DSM_COG_10_N{lat:02d}_00_E{lon:03d}_00_DEM"
        out = DEM_DIR / f"{name}.tif"
        if not (out.exists() and out.stat().st_size > 1_000_000):
            url = f"{s3_base}/{name}/{name}.tif"
            print(f"[dem] Downloading missing tile {out.name} ...")
            r = requests.get(url, stream=True, timeout=60)
            r.raise_for_status()
            with open(out, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    f.write(chunk)
        if not (out.exists() and out.stat().st_size > 1_000_000):
            raise RuntimeError(f"Required DEM tile missing or corrupt: {out}")
        paths.append(out)
    return paths


class DivisionOsmWayCollector(osmium.SimpleHandler):
    def __init__(self) -> None:
        super().__init__()
        self.ways: List[Tuple[List[int], bool, bool, Optional[float], bool]] = []
        self.needed_nodes: set[int] = set()

    def way(self, w) -> None:
        tags = w.tags
        if tags.get("railway") != "rail":
            return
        if tags.get("gauge") and tags.get("gauge") not in ("1676", "1676;1435"):
            return
        nids = [n.ref for n in w.nodes]
        if len(nids) < 2:
            return
        is_bridge = tags.get("bridge") not in (None, "no")
        is_tunnel = tags.get("tunnel") not in (None, "no")
        maxspeed = parse_maxspeed_kmh(tags.get("maxspeed"))
        is_service = tags.get("service") in ("siding", "yard", "spur", "crossover")
        self.ways.append((nids, is_bridge, is_tunnel, maxspeed, is_service))
        self.needed_nodes.update(nids)


class DivisionOsmNodeCollector(osmium.SimpleHandler):
    def __init__(self, needed_nodes: set[int], bbox: Tuple[float, float, float, float]) -> None:
        super().__init__()
        self.needed_nodes = needed_nodes
        self.lon_min, self.lat_min, self.lon_max, self.lat_max = bbox
        self.coords: Dict[int, Tuple[float, float]] = {}
        self.osm_stations: List[Tuple[str, str, float, float]] = []

    def node(self, n) -> None:
        if not n.location.valid():
            return
        lat, lon = n.location.lat, n.location.lon
        if not (self.lat_min <= lat <= self.lat_max and self.lon_min <= lon <= self.lon_max):
            return
        if n.id in self.needed_nodes:
            self.coords[n.id] = (lat, lon)
        rw = n.tags.get("railway")
        if rw in ("station", "halt"):
            ref = (n.tags.get("ref") or "").strip().upper()
            name = (n.tags.get("name") or ref or f"OSM_{n.id}").strip()
            self.osm_stations.append((ref, name, lat, lon))


def load_or_build_osm_graph(slug: str, bbox: Tuple[float, float, float, float]):
    cache_file = RAW_DIR / f"osm_cache_{slug}.json"
    if cache_file.exists():
        print(f"[osm] Loading cached division OSM rail graph from {cache_file.name} ...")
        with open(cache_file, "r", encoding="utf-8") as f:
            cached = json.load(f)
        coords = {int(k): (v[0], v[1]) for k, v in cached["coords"].items()}
        ways_data = cached["ways"]
        osm_stations = cached["osm_stations"]
    else:
        print(f"[osm] Scanning {OSM_PBF.name} for bbox {bbox} ...")
        wh = DivisionOsmWayCollector()
        wh.apply_file(str(OSM_PBF), locations=False)
        nh = DivisionOsmNodeCollector(wh.needed_nodes, bbox)
        nh.apply_file(str(OSM_PBF), locations=False)
        coords = nh.coords
        ways_data = [
            [nids, is_b, is_t, mspd, is_srv]
            for (nids, is_b, is_t, mspd, is_srv) in wh.ways
            if sum(1 for nid in nids if nid in coords) >= 2
        ]
        osm_stations = nh.osm_stations
        used_nids = {nid for w in ways_data for nid in w[0] if nid in coords}
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "coords": {str(nid): list(coords[nid]) for nid in used_nids},
                    "ways": ways_data,
                    "osm_stations": osm_stations,
                },
                f,
            )

    adj: Dict[int, List[Tuple[int, float, bool, Optional[float]]]] = {}
    mainline_nodes: set[int] = set()
    for nids, is_bridge, is_tunnel, maxspeed, is_service in ways_data:
        masked = is_bridge or is_tunnel
        weight_mult = 2.5 if is_service else 1.0
        for u, v in zip(nids[:-1], nids[1:]):
            if u in coords and v in coords:
                d = haversine_m(coords[u][0], coords[u][1], coords[v][0], coords[v][1])
                if not is_service:
                    mainline_nodes.add(u)
                    mainline_nodes.add(v)
                adj.setdefault(u, []).append((v, d * weight_mult, masked, maxspeed))
                adj.setdefault(v, []).append((u, d * weight_mult, masked, maxspeed))

    snap_nodes = list(mainline_nodes) if mainline_nodes else list(adj.keys())
    all_lats = np.array([coords[nid][0] for nid in snap_nodes])
    all_lons = np.array([coords[nid][1] for nid in snap_nodes])
    print(f"[osm] Division graph: ways={len(ways_data)}, nodes={len(adj)}, osm_stations={len(osm_stations)}")
    return coords, adj, snap_nodes, all_lats, all_lons, osm_stations


def load_gtfs_stops_in_bbox(bbox: Tuple[float, float, float, float]) -> Tuple[Dict[str, Tuple[str, float, float]], Dict[str, Tuple[str, float, float]]]:
    """Returns (nat_stops: code -> (name, lat, lon), sub_stops: stop_id -> (name, lat, lon)) inside bbox."""
    lon_min, lat_min, lon_max, lat_max = bbox
    nat_stops: Dict[str, Tuple[str, float, float]] = {}
    with zipfile.ZipFile(GTFS_NATIONAL) as z:
        for r in csv.DictReader(io.TextIOWrapper(z.open("stops.txt"), encoding="utf-8-sig")):
            if r.get("stop_lat") and r.get("stop_lon"):
                lat, lon = float(r["stop_lat"]), float(r["stop_lon"])
                if lat_min <= lat <= lat_max and lon_min <= lon <= lon_max:
                    nat_stops[r["stop_id"].strip()] = (r["stop_name"].strip(), lat, lon)

    sub_stops: Dict[str, Tuple[str, float, float]] = {}
    with zipfile.ZipFile(GTFS_SUBURBAN) as z:
        for r in csv.DictReader(io.TextIOWrapper(z.open("stops.txt"), encoding="utf-8-sig")):
            if r.get("stop_lat") and r.get("stop_lon"):
                lat, lon = float(r["stop_lat"]), float(r["stop_lon"])
                if lat_min <= lat <= lat_max and lon_min <= lon <= lon_max:
                    sub_stops[r["stop_id"].strip()] = (r["stop_name"].strip(), lat, lon)

    # Known suburban fallback/precise coords for anchors missing or slightly offset in national GTFS
    sub_aliases = {
        "SRP": "rail_shrirampur",
        "PDA": "rail_pundooah",
        "PLT": "rail_palsit",
        "DRA": "rail_diara",
        "BRMH": "rail_belur_math",
    }
    for code, sub_id in sub_aliases.items():
        if sub_id in sub_stops and (code not in nat_stops or code == "BRMH"):
            nat_stops[code] = sub_stops[sub_id]

    return nat_stops, sub_stops


def extract_corridor_polyline(
    anchor_codes: List[str],
    nat_stops: Dict[str, Tuple[str, float, float]],
    osm_data,
) -> List[Tuple[float, float, bool, Optional[float]]]:
    coords, adj, snap_nodes, all_lats, all_lons, _ = osm_data

    def candidate_rail_nodes(lat: float, lon: float, k: int = 12, radius_m: float = 400.0) -> List[int]:
        dlat = (all_lats - lat) * 111_320.0
        dlon = (all_lons - lon) * 111_320.0 * math.cos(math.radians(lat))
        d2 = dlat * dlat + dlon * dlon
        k_eff = min(k, len(snap_nodes))
        part = np.argpartition(d2, k_eff - 1)[:k_eff]
        part = part[np.argsort(d2[part])]
        cands = [snap_nodes[int(i)] for i in part if d2[int(i)] <= radius_m * radius_m]
        if not cands:
            cands = [snap_nodes[int(part[0])]]
        return cands

    def dijkstra_multi(srcs: List[int], dsts: set[int]) -> Tuple[int, List[Tuple[int, bool, Optional[float]]]]:
        pq: List[Tuple[float, int]] = [(0.0, s) for s in srcs]
        heapq.heapify(pq)
        dist: Dict[int, float] = {s: 0.0 for s in srcs}
        prev: Dict[int, Tuple[int, bool, Optional[float]]] = {}
        hit: Optional[int] = None
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist.get(u, 1e18):
                continue
            if u in dsts:
                hit = u
                break
            for v, w, masked, mspd in adj.get(u, []):
                nd = d + w
                if nd < dist.get(v, 1e18):
                    dist[v] = nd
                    prev[v] = (u, masked, mspd)
                    heapq.heappush(pq, (nd, v))
        if hit is None:
            raise RuntimeError(f"OSM rail graph disconnected between {srcs[0]} and {next(iter(dsts))}")
        path = []
        cur = hit
        while cur in prev:
            u, masked, mspd = prev[cur]
            path.append((cur, masked, mspd))
            cur = u
        path.append((cur, False, None))
        path.reverse()
        return hit, path

    anchor_cands: List[List[int]] = []
    for c in anchor_codes:
        assert c in nat_stops, f"Anchor station '{c}' not found in in-bbox GTFS stops!"
        _, lat, lon = nat_stops[c]
        anchor_cands.append(candidate_rail_nodes(lat, lon))

    full_poly: List[Tuple[float, float, bool, Optional[float]]] = []
    cur_srcs = anchor_cands[0]
    for i in range(len(anchor_cands) - 1):
        hit, seg = dijkstra_multi(cur_srcs, set(anchor_cands[i + 1]))
        start_idx = 0 if i == 0 else 1
        for nid, masked, mspd in seg[start_idx:]:
            lat, lon = coords[nid]
            full_poly.append((lat, lon, masked, mspd))
        cur_srcs = [hit]
    return full_poly


def sample_dem_gradients(
    polyline: List[Tuple[float, float, bool, Optional[float]]],
    dem_paths: List[Path],
    step_m: float = 30.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    raw_s = [0.0]
    for i in range(1, len(polyline)):
        raw_s.append(raw_s[-1] + haversine_m(polyline[i - 1][0], polyline[i - 1][1], polyline[i][0], polyline[i][1]))
    total_len = raw_s[-1]
    raw_s_arr = np.array(raw_s)
    raw_lat = np.array([p[0] for p in polyline])
    raw_lon = np.array([p[1] for p in polyline])
    raw_mask = np.array([1.0 if p[2] else 0.0 for p in polyline])

    num_samples = max(10, int(math.ceil(total_len / step_m)) + 1)
    s_grid = np.linspace(0.0, total_len, num_samples)
    lat_grid = np.interp(s_grid, raw_s_arr, raw_lat)
    lon_grid = np.interp(s_grid, raw_s_arr, raw_lon)
    mask_grid = np.interp(s_grid, raw_s_arr, raw_mask) > 0.05

    expanded_mask = mask_grid.copy()
    for shift in (-2, -1, 1, 2):
        expanded_mask |= np.roll(mask_grid, shift)
    expanded_mask[0] = False
    expanded_mask[-1] = False

    elev = np.full(num_samples, np.nan, dtype=np.float64)
    for tif in dem_paths:
        with rasterio.open(tif) as ds:
            b = ds.bounds
            in_tile = (lon_grid >= b.left) & (lon_grid <= b.right) & (lat_grid >= b.bottom) & (lat_grid <= b.top)
            idxs = np.where(in_tile)[0]
            if len(idxs) == 0:
                continue
            pts = list(zip(lon_grid[idxs], lat_grid[idxs]))
            elev[idxs] = np.array([v[0] for v in ds.sample(pts)], dtype=np.float64)

    finite_frac = float(np.mean(np.isfinite(elev)))
    if finite_frac < 0.5:
        raise RuntimeError(f"DEM coverage too low ({finite_frac:.1%}); missing required DEM tiles!")
    valid = np.isfinite(elev) & (~expanded_mask) & (elev > -10.0) & (elev < 1500.0)
    if int(np.sum(valid)) <= 20:
        raise RuntimeError(f"Too few valid DEM samples ({int(np.sum(valid))})")
    if float(np.std(elev[valid])) < 0.05:
        raise RuntimeError(f"DEM elevation is flat (std={float(np.std(elev[valid])):.4f} m); refusing flat fallback!")
    elev_interp = np.interp(s_grid, s_grid[valid], elev[valid])
    win = 25 if len(elev_interp) >= 25 else (len(elev_interp) | 1)
    elev_smooth = savgol_filter(elev_interp, window_length=win, polyorder=2)
    grade = np.gradient(elev_smooth, s_grid[1] - s_grid[0])
    grade = np.clip(grade, -0.02, 0.02)
    return s_grid, lat_grid, lon_grid, grade


def snap_stations_to_corridor(
    corr_cfg: dict,
    s_grid: np.ndarray,
    lat_grid: np.ndarray,
    lon_grid: np.ndarray,
    nat_stops: Dict[str, Tuple[str, float, float]],
    sub_stops: Dict[str, Tuple[str, float, float]],
    osm_stations: List[Tuple[str, str, float, float]],
) -> List[dict]:
    """Auto-snaps all real GTFS + OSM stations within 1.0 km of the corridor centerline."""
    anchors = set(corr_cfg["via_anchors"])
    loops = set(corr_cfg.get("loop_stations", [])) | set(corr_cfg.get("crossing_stations", []))
    must_keep = anchors | loops

    # Coarse grid for fast snapping (every 150 m)
    stride = 5
    slat = lat_grid[::stride]
    slon = lon_grid[::stride]
    ss = s_grid[::stride]

    def project_pt(lat: float, lon: float) -> Tuple[float, float]:
        dlat = (slat - lat) * 111_320.0
        dlon = (slon - lon) * 111_320.0 * math.cos(math.radians(lat))
        d2 = dlat * dlat + dlon * dlon
        bi = int(np.argmin(d2))
        return float(ss[bi]), math.sqrt(float(d2[bi]))

    candidates: List[Tuple[float, str, str, float, float, int]] = []
    # 1. National GTFS stations (highest priority=0)
    for code, (name, lat, lon) in nat_stops.items():
        ch, dist = project_pt(lat, lon)
        if dist <= 1_000.0 or code in must_keep:
            candidates.append((ch, code, name, lat, lon, 0))

    # 2. Suburban GTFS stations (priority=1)
    for sid, (name, lat, lon) in sub_stops.items():
        ch, dist = project_pt(lat, lon)
        if dist <= 800.0:
            candidates.append((ch, sid.upper(), name, lat, lon, 1))

    # 3. OSM railway=station / halt nodes (priority=2)
    for ref, name, lat, lon in osm_stations:
        ch, dist = project_pt(lat, lon)
        if dist <= 500.0:
            code = ref if ref else re.sub(r"[^A-Z0-9]", "", name.upper())[:8]
            if code:
                candidates.append((ch, code, name, lat, lon, 2))

    # Sort by chainage and deduplicate stations within 700 m (preferring GTFS national > suburban > OSM)
    candidates.sort(key=lambda x: (x[0], x[5]))
    snapped: List[dict] = []
    for ch, code, name, lat, lon, prio in candidates:
        if snapped and abs(ch - snapped[-1]["chainage_m"]) < 700.0:
            # Replace if new candidate is must_keep or strictly higher priority
            if code in must_keep and snapped[-1]["code"] not in must_keep:
                snapped[-1] = {
                    "code": code,
                    "name": name,
                    "chainage_m": round(ch, 2),
                    "lat": lat,
                    "lon": lon,
                    "has_overtaking_loop": code in loops,
                    "prio": prio,
                }
            elif prio < snapped[-1]["prio"] and snapped[-1]["code"] not in must_keep:
                snapped[-1] = {
                    "code": code,
                    "name": name,
                    "chainage_m": round(ch, 2),
                    "lat": lat,
                    "lon": lon,
                    "has_overtaking_loop": code in loops,
                    "prio": prio,
                }
            continue
        snapped.append(
            {
                "code": code,
                "name": name,
                "chainage_m": round(ch, 2),
                "lat": lat,
                "lon": lon,
                "has_overtaking_loop": code in loops,
                "prio": prio,
            }
        )

    # Trim any stray halts outside [first_anchor, last_anchor] and pin endpoints cleanly
    first_code = corr_cfg["via_anchors"][0]
    last_code = corr_cfg["via_anchors"][-1]
    first_idx = next((i for i, s in enumerate(snapped) if s["code"] == first_code), 0)
    last_idx = next((i for i, s in enumerate(snapped) if s["code"] == last_code), len(snapped) - 1)
    if first_idx < last_idx:
        snapped = snapped[first_idx : last_idx + 1]
    if snapped:
        snapped[0]["chainage_m"] = 0.0
        snapped[-1]["chainage_m"] = round(float(s_grid[-1]), 2)

    # Strictly enforce monotonic chainages
    prev_ch = -1.0
    for idx_s, st in enumerate(snapped):
        if idx_s == 0:
            st["chainage_m"] = 0.0
        elif idx_s == len(snapped) - 1:
            st["chainage_m"] = round(float(s_grid[-1]), 2)
        else:
            st["chainage_m"] = round(max(prev_ch + 150.0, st["chainage_m"]), 2)
        prev_ch = st["chainage_m"]
        st.pop("prio", None)
    return snapped


def mean_grade(s_grid: np.ndarray, grade_grid: np.ndarray, s0: float, s1: float, is_yard: bool, invert: bool) -> float:
    lo, hi = min(s0, s1), max(s0, s1)
    mask = (s_grid >= lo) & (s_grid <= hi)
    g = float(np.mean(grade_grid[mask])) if np.any(mask) else float(np.interp(0.5 * (lo + hi), s_grid, grade_grid))
    if invert:
        g = -g
    if is_yard:
        g = max(-0.0025, min(0.0025, g))
    else:
        # Indian Railways BG Group A/B non-ghat ruling gradient (~1 in 167) to filter 30m DEM
        # embankment/canopy spikes that would otherwise stall a 4,846 t WAG-9H + 58 BOXN rake.
        g = max(-0.0060, min(0.0060, g))
    return round(g, 6)


class AutoDivisionBuilder:
    """Generic multi-corridor TrackGraph + IRSEM InterlockingState synthesizer."""

    def __init__(self) -> None:
        self.stations: List[dict] = []
        self.station_id_by_code: Dict[str, int] = {}
        self.circuits: List[dict] = []
        self.links: List[Tuple[int, int]] = []
        self.facing_switches: List[dict] = []
        self.trailing_switches: List[dict] = []
        self.signals: List[dict] = []
        self.routes: List[dict] = []
        self.single_line_sections: List[dict] = []
        self.corridor_routes: Dict[str, List[int]] = {}
        self.terminal_platforms: Dict[str, List[int]] = {}

    def register_station(self, st: dict) -> int:
        code = st["code"]
        if code in self.station_id_by_code:
            sid = self.station_id_by_code[code]
            if st["has_overtaking_loop"]:
                self.stations[sid]["has_overtaking_loop"] = True
            return sid
        sid = len(self.stations)
        self.station_id_by_code[code] = sid
        self.stations.append(
            {
                "id": sid,
                "code": code,
                "name": st["name"],
                "chainage_m": st["chainage_m"],
                "lat": st["lat"],
                "lon": st["lon"],
                "has_overtaking_loop": st["has_overtaking_loop"],
            }
        )
        return sid

    def add_tc(self, length_m: float, grade: float, mps_kmh: float, kind: str, ch_start: float, direction: str, station_id: Optional[int], section_id: str, curve_deg: float = 0.0) -> int:
        cid = len(self.circuits)
        is_yard = station_id is not None or kind in ("Loop", "SwitchZone")
        g = max(-0.0025, min(0.0025, grade)) if is_yard else max(-0.0060, min(0.0060, grade))
        self.circuits.append(
            {
                "length_m": round(length_m, 3),
                "grade": round(g, 6),
                "curve_deg": curve_deg,
                "mps_m_s": round(mps_kmh / 3.6, 4),
                "kind": kind,
                "chainage_start_m": round(ch_start, 3),
                "direction": direction,
                "station_id": station_id,
                "section_id": section_id,
            }
        )
        return cid

    def add_signal(self, name: str, signal_type: str, block_system: str, circuit_id: int, offset_m: float, direction: str = "Forward", is_div: bool = False) -> int:
        sid = len(self.signals)
        self.signals.append(
            {
                "id": sid,
                "name": name,
                "signal_type": signal_type,
                "block_system": block_system,
                "circuit_id": circuit_id,
                "offset_m": round(offset_m, 3),
                "dir": direction,
                "is_diverging_capable": is_div,
                "next_signal_straight": None,
            }
        )
        return sid

    def add_route(self, name: str, entry_sig: int, exit_sig: Optional[int], app_tc: Optional[int], app_lock: List[int], path: List[int], sig_ov: List[int], blk_ov: List[int], req_pts: List[Tuple[int, str]], flank_pts: List[Tuple[int, str]], is_div: bool = False, sl_sec: Optional[Tuple[int, str]] = None) -> int:
        rid = len(self.routes)
        self.routes.append(
            {
                "id": rid,
                "name": name,
                "entry_signal": entry_sig,
                "exit_signal": exit_sig,
                "approach_circuit": app_tc,
                "approach_locking_circuits": app_lock,
                "path_circuits": path,
                "signal_overlap_circuits": sig_ov,
                "block_overlap_circuits": blk_ov,
                "required_points": req_pts,
                "flank_points": flank_pts,
                "is_diverging": is_div,
                "single_line_section": sl_sec,
            }
        )
        return rid

    def build_double_line(self, corr_id: str, section_id: str, direction_name: str, corr_len: float, stations: List[dict], s_grid: np.ndarray, grade_grid: np.ndarray, mps_kmh: float, seg_m: float, loop_codes: set[str]) -> Tuple[int, List[int]]:
        is_up = direction_name == "Up"
        dir_str = "Up" if is_up else "Down"
        pfx = f"{corr_id.upper()}_{'UP' if is_up else 'DN'}"

        dir_sts = sorted([(st["chainage_m"] if is_up else (corr_len - st["chainage_m"]), st) for st in stations], key=lambda x: x[0])
        overtake_sts = [(ch, st) for ch, st in dir_sts[1:-1] if st["code"] in loop_codes]

        def g_for(s0: float, s1: float, yard: bool) -> float:
            d0, d1 = (s0, s1) if is_up else (corr_len - s1, corr_len - s0)
            return mean_grade(s_grid, grade_grid, d0, d1, yard, not is_up)

        cursor_s = 0.0
        prev_tc: Optional[int] = None
        main_chain: List[Tuple[int, float, float]] = []
        yards = []

        def append_mid(target_s: float) -> None:
            nonlocal cursor_s, prev_tc
            span = target_s - cursor_s
            if span <= 1.0:
                return
            n_segs = max(1, int(round(span / seg_m)))
            slen = span / n_segs
            for _ in range(n_segs):
                cid = self.add_tc(slen, g_for(cursor_s, cursor_s + slen, False), mps_kmh, "Main", cursor_s, dir_str, None, section_id)
                if prev_tc is not None:
                    self.links.append((prev_tc, cid))
                prev_tc = cid
                main_chain.append((cid, cursor_s, slen))
                cursor_s += slen

        orig_sid = self.station_id_by_code[dir_sts[0][1]["code"]]
        for _ in range(4):
            cid = self.add_tc(250.0, g_for(cursor_s, cursor_s + 250.0, True), mps_kmh, "Main", cursor_s, dir_str, orig_sid, "HwhTerminal" if dir_sts[0][1]["code"] == "HWH" else section_id)
            if prev_tc is not None:
                self.links.append((prev_tc, cid))
            prev_tc = cid
            main_chain.append((cid, cursor_s, 250.0))
            cursor_s += 250.0

        for st_ch, st in overtake_sts:
            if st_ch - 605.0 <= cursor_s + 150.0 or st_ch + 605.0 >= corr_len - 1100.0:
                continue
            append_mid(st_ch - 605.0)
            st_id = self.station_id_by_code[st["code"]]

            home_app = self.add_tc(180.0, g_for(cursor_s, cursor_s + 180.0, True), mps_kmh, "OverlapZone", cursor_s, dir_str, st_id, section_id)
            self.links.append((prev_tc, home_app)); main_chain.append((home_app, cursor_s, 180.0)); cursor_s += 180.0

            entry_pt = self.add_tc(50.0, g_for(cursor_s, cursor_s + 50.0, True), mps_kmh, "SwitchZone", cursor_s, dir_str, st_id, section_id)
            self.links.append((home_app, entry_pt)); main_chain.append((entry_pt, cursor_s, 50.0)); cursor_s += 50.0

            b_main = [self.add_tc(250.0, g_for(cursor_s + i * 250.0, cursor_s + (i + 1) * 250.0, True), mps_kmh, "Main", cursor_s + i * 250.0, dir_str, st_id, section_id) for i in range(3)]
            for i, c in enumerate(b_main):
                main_chain.append((c, cursor_s + i * 250.0, 250.0))
            self.links.extend([(b_main[0], b_main[1]), (b_main[1], b_main[2])])

            b_loop = [self.add_tc(250.0, g_for(cursor_s + i * 250.0, cursor_s + (i + 1) * 250.0, True), 30.0, "Loop", cursor_s + i * 250.0, dir_str, st_id, section_id, 2.0 if i in (0, 2) else 0.0) for i in range(3)]
            self.links.extend([(b_loop[0], b_loop[1]), (b_loop[1], b_loop[2])])
            cursor_s += 750.0

            f_sw = len(self.facing_switches)
            self.facing_switches.append({"from": entry_pt, "normal_to": b_main[0], "reverse_to": b_loop[0], "point_tc": entry_pt})

            exit_pt = self.add_tc(50.0, g_for(cursor_s, cursor_s + 50.0, True), mps_kmh, "SwitchZone", cursor_s, dir_str, st_id, section_id)
            main_chain.append((exit_pt, cursor_s, 50.0)); cursor_s += 50.0

            t_sw = len(self.trailing_switches)
            self.trailing_switches.append({"normal_from": b_main[2], "reverse_from": b_loop[2], "to": exit_pt, "point_tc": exit_pt})

            sig_ov = self.add_tc(120.0, g_for(cursor_s, cursor_s + 120.0, True), mps_kmh, "OverlapZone", cursor_s, dir_str, st_id, section_id)
            self.links.append((exit_pt, sig_ov)); main_chain.append((sig_ov, cursor_s, 120.0)); cursor_s += 120.0

            blk_ov = self.add_tc(60.0, g_for(cursor_s, cursor_s + 60.0, True), mps_kmh, "OverlapZone", cursor_s, dir_str, st_id, section_id)
            self.links.append((sig_ov, blk_ov)); main_chain.append((blk_ov, cursor_s, 60.0)); cursor_s += 60.0

            prev_tc = blk_ov
            yards.append({"code": st["code"], "home_app": home_app, "entry_pt": entry_pt, "b_main": b_main, "b_loop": b_loop, "exit_pt": exit_pt, "sig_ov": sig_ov, "blk_ov": blk_ov, "f_sw": f_sw, "t_sw": t_sw})

        dest_sid = self.station_id_by_code[dir_sts[-1][1]["code"]]
        append_mid(corr_len - 1000.0)
        tlen = max(100.0, (corr_len - cursor_s) / 4.0)
        for _ in range(4):
            cid = self.add_tc(tlen, g_for(cursor_s, cursor_s + tlen, True), mps_kmh, "Main", cursor_s, dir_str, dest_sid, "BwnTerminal" if dir_sts[-1][1]["code"] == "BWN" else section_id)
            self.links.append((prev_tc, cid)); prev_tc = cid; main_chain.append((cid, cursor_s, tlen)); cursor_s += tlen

        yard_by_home = {y["home_app"]: y for y in yards}
        yard_interior = {c for y in yards for c in (y["entry_pt"], *y["b_main"], y["exit_pt"], y["sig_ov"], y["blk_ov"])}
        stop_anchors: List[Tuple[int, int, str]] = []
        for idx, (cid, _, _) in enumerate(main_chain):
            if cid in yard_by_home:
                y = yard_by_home[cid]
                y["home_sig"] = self.add_signal(f"{pfx}_{y['code']}_HOME", "Home", "AbsoluteBlockMacls", cid, 0.0, "Forward", True)
                y["main_st"] = self.add_signal(f"{pfx}_{y['code']}_MAIN_STR", "Starter", "AbsoluteBlockMacls", y["b_main"][2], 250.0, "Forward")
                y["loop_st"] = self.add_signal(f"{pfx}_{y['code']}_LOOP_STR", "Starter", "AbsoluteBlockMacls", y["b_loop"][2], 250.0, "Forward")
                stop_anchors.append((idx, y["home_sig"], "yard_home"))
                b2_idx = next(i for i, m in enumerate(main_chain) if m[0] == y["b_main"][2])
                stop_anchors.append((b2_idx, y["main_st"], "yard_main_st"))
            elif cid not in yard_interior and 3 <= idx < len(main_chain) - 3:
                if idx == 3 or (idx % 2 == 1 and main_chain[idx + 1][0] not in yard_by_home):
                    auto_sig = self.add_signal(f"{pfx}_AUTO_{idx}", "AutomaticStop", "AutomaticBlock", cid, 0.0, "Forward")
                    stop_anchors.append((idx, auto_sig, "auto"))

        for i in range(len(stop_anchors) - 1):
            self.signals[stop_anchors[i][1]]["next_signal_straight"] = stop_anchors[i + 1][1]
        for y in yards:
            m_pos = next(i for i, a in enumerate(stop_anchors) if a[1] == y["main_st"])
            if m_pos + 1 < len(stop_anchors):
                self.signals[y["loop_st"]]["next_signal_straight"] = stop_anchors[m_pos + 1][1]

        for i, (m_idx, sig_id, kind) in enumerate(stop_anchors):
            app_tc = main_chain[m_idx - 1][0] if m_idx > 0 else None
            app_lock = [main_chain[m_idx - 1][0]] if m_idx > 0 else []
            if kind == "yard_home":
                y = yard_by_home[main_chain[m_idx][0]]
                # HOME_MAIN / HOME_LOOP lock ONLY entry switch f_sw, keeping t_sw free for parallel overtaking!
                self.add_route(f"{pfx}_{y['code']}_HOME_MAIN", y["home_sig"], y["main_st"], app_tc, app_lock, [y["home_app"], y["entry_pt"], *y["b_main"]], [y["exit_pt"], y["sig_ov"]], [y["exit_pt"], y["sig_ov"], y["blk_ov"]], [(y["f_sw"], "Normal")], [], False)
                self.add_route(f"{pfx}_{y['code']}_HOME_LOOP", y["home_sig"], y["loop_st"], app_tc, app_lock, [y["home_app"], y["entry_pt"], *y["b_loop"]], [y["exit_pt"], y["sig_ov"]], [y["exit_pt"], y["sig_ov"], y["blk_ov"]], [(y["f_sw"], "Reverse")], [], True)
            elif kind == "yard_main_st":
                y = next(yy for yy in yards if yy["main_st"] == sig_id)
                exit_sig = stop_anchors[i + 1][1] if i + 1 < len(stop_anchors) else None
                end_m_idx = stop_anchors[i + 1][0] if i + 1 < len(stop_anchors) else len(main_chain)
                path = [main_chain[k][0] for k in range(m_idx + 1, end_m_idx)] or [y["exit_pt"], y["sig_ov"]]
                ov = [main_chain[end_m_idx][0]] if end_m_idx < len(main_chain) else []
                self.add_route(f"{pfx}_{y['code']}_MAIN_OUT", y["main_st"], exit_sig, y["b_main"][2], [y["b_main"][2]], path, ov, ov, [(-(y["t_sw"] + 1), "Normal")], [], False)
                self.add_route(f"{pfx}_{y['code']}_LOOP_OUT", y["loop_st"], exit_sig, y["b_loop"][2], [y["b_loop"][2]], path, ov, ov, [(-(y["t_sw"] + 1), "Reverse")], [], True)
            else:
                exit_sig = stop_anchors[i + 1][1] if i + 1 < len(stop_anchors) else None
                end_m_idx = stop_anchors[i + 1][0] if i + 1 < len(stop_anchors) else len(main_chain)
                path = [main_chain[k][0] for k in range(m_idx, end_m_idx)]
                ov = [main_chain[end_m_idx][0]] if end_m_idx < len(main_chain) else []
                self.add_route(f"{pfx}_AUTO_{sig_id}", sig_id, exit_sig, app_tc, app_lock, path, ov, [], [], [], False)

        route_cids = [m[0] for m in main_chain]
        return route_cids[0], route_cids

    def build_single_line(self, corr_id: str, section_id: str, corr_len: float, stations: List[dict], s_grid: np.ndarray, grade_grid: np.ndarray, mps_kmh: float, seg_m: float, crossing_codes: set[str]) -> Tuple[List[int], List[int]]:
        pfx = corr_id.upper()
        # Station-to-station single-line crossing loops (Phase 7.1):
        # Always include YAML crossing_stations, plus auto-select intermediate stations so
        # consecutive crossing blocks are ~4.5-8.0 km apart (short < 6 km spurs stay 1 block).
        if corr_len < 6_000.0 or len(stations) <= 2:
            crossings = []
        else:
            min_gap_m = 4_200.0
            max_gap_m = 7_500.0
            chosen: List[dict] = []
            # First lock in explicit YAML crossing stations that fit safely inside corridor bounds
            explicit = [
                st for st in stations[1:-1]
                if st["code"] in crossing_codes
                and 1_800.0 <= st["chainage_m"] <= corr_len - 1_800.0
            ]
            # Walk all intermediate stations in chainage order and pick stations whenever gap >= min_gap_m
            # (always preferring explicit crossing stations when within window).
            anchor_pts = [0.0] + [st["chainage_m"] for st in explicit] + [corr_len]
            explicit_by_ch = {st["chainage_m"]: st for st in explicit}
            for seg_i in range(len(anchor_pts) - 1):
                lo_ch, hi_ch = anchor_pts[seg_i], anchor_pts[seg_i + 1]
                if seg_i > 0 and lo_ch in explicit_by_ch:
                    if not chosen or lo_ch - chosen[-1]["chainage_m"] >= 2_000.0:
                        chosen.append(explicit_by_ch[lo_ch])
                if hi_ch - lo_ch > max_gap_m:
                    cur = lo_ch
                    cands = [
                        st for st in stations[1:-1]
                        if lo_ch + min_gap_m <= st["chainage_m"] <= hi_ch - min_gap_m
                        and st["code"] not in crossing_codes
                    ]
                    for st in cands:
                        if st["chainage_m"] - cur >= min_gap_m and hi_ch - st["chainage_m"] >= min_gap_m:
                            chosen.append(st)
                            cur = st["chainage_m"]
            crossings = sorted(chosen, key=lambda s: s["chainage_m"])
            if not crossings and corr_len > 10_000.0:
                mid_st = min(stations[1:-1], key=lambda s: abs(s["chainage_m"] - 0.5 * corr_len))
                if 1_800.0 <= mid_st["chainage_m"] <= corr_len - 1_800.0:
                    crossings = [mid_st]

        cursor_s = 0.0
        prev_tc: Optional[int] = None
        main_chain: List[Tuple[int, float, float]] = []
        yards = []
        sl_segments: List[Tuple[str, List[int]]] = []

        def g_for(s0: float, s1: float, yard: bool) -> float:
            return mean_grade(s_grid, grade_grid, s0, s1, yard, False)

        def append_sl(name: str, target_s: float) -> List[int]:
            nonlocal cursor_s, prev_tc
            span = target_s - cursor_s
            n_segs = max(2, int(round(span / seg_m)))
            slen = span / n_segs
            cids = []
            for _ in range(n_segs):
                cid = self.add_tc(slen, g_for(cursor_s, cursor_s + slen, False), mps_kmh, "Main", cursor_s, "Bidirectional", None, section_id)
                if prev_tc is not None:
                    self.links.append((prev_tc, cid))
                prev_tc = cid; main_chain.append((cid, cursor_s, slen)); cids.append(cid); cursor_s += slen
            sl_segments.append((name, cids))
            return cids

        orig_sid = self.station_id_by_code[stations[0]["code"]]
        n_term_tcs = 2 if corr_len < 6_000.0 else 4
        term_block_m = n_term_tcs * 250.0
        orig_cids = []
        for _ in range(n_term_tcs):
            cid = self.add_tc(250.0, g_for(cursor_s, cursor_s + 250.0, True), 60.0, "Main", cursor_s, "Bidirectional", orig_sid, section_id)
            if prev_tc is not None:
                self.links.append((prev_tc, cid))
            prev_tc = cid; main_chain.append((cid, cursor_s, 250.0)); orig_cids.append(cid); cursor_s += 250.0

        prev_lbl = stations[0]["code"]
        for st in crossings:
            st_ch = st["chainage_m"]
            if st_ch - 605.0 <= cursor_s + 400.0 or st_ch + 605.0 >= corr_len - 1200.0:
                continue
            st_id = self.station_id_by_code[st["code"]]
            append_sl(f"{pfx}_SL_{prev_lbl}_{st['code']}", st_ch - 605.0)
            prev_lbl = st["code"]

            home_app_up = self.add_tc(180.0, g_for(cursor_s, cursor_s + 180.0, True), 80.0, "OverlapZone", cursor_s, "Bidirectional", st_id, section_id)
            self.links.append((prev_tc, home_app_up)); main_chain.append((home_app_up, cursor_s, 180.0)); cursor_s += 180.0

            entry_pt = self.add_tc(50.0, g_for(cursor_s, cursor_s + 50.0, True), 80.0, "SwitchZone", cursor_s, "Bidirectional", st_id, section_id)
            self.links.append((home_app_up, entry_pt)); main_chain.append((entry_pt, cursor_s, 50.0)); cursor_s += 50.0

            b_main = [self.add_tc(250.0, g_for(cursor_s + i * 250.0, cursor_s + (i + 1) * 250.0, True), 80.0, "Main", cursor_s + i * 250.0, "Bidirectional", st_id, section_id) for i in range(3)]
            for i, c in enumerate(b_main):
                main_chain.append((c, cursor_s + i * 250.0, 250.0))
            self.links.extend([(b_main[0], b_main[1]), (b_main[1], b_main[2])])

            b_loop = [self.add_tc(250.0, g_for(cursor_s + i * 250.0, cursor_s + (i + 1) * 250.0, True), 30.0, "Loop", cursor_s + i * 250.0, "Bidirectional", st_id, section_id, 2.0 if i in (0, 2) else 0.0) for i in range(3)]
            self.links.extend([(b_loop[0], b_loop[1]), (b_loop[1], b_loop[2])])
            cursor_s += 750.0

            f_sw = len(self.facing_switches)
            self.facing_switches.append({"from": entry_pt, "normal_to": b_main[0], "reverse_to": b_loop[0], "point_tc": entry_pt})

            exit_pt = self.add_tc(50.0, g_for(cursor_s, cursor_s + 50.0, True), 80.0, "SwitchZone", cursor_s, "Bidirectional", st_id, section_id)
            main_chain.append((exit_pt, cursor_s, 50.0)); cursor_s += 50.0

            t_sw = len(self.trailing_switches)
            self.trailing_switches.append({"normal_from": b_main[2], "reverse_from": b_loop[2], "to": exit_pt, "point_tc": exit_pt})

            sig_ov = self.add_tc(120.0, g_for(cursor_s, cursor_s + 120.0, True), 80.0, "OverlapZone", cursor_s, "Bidirectional", st_id, section_id)
            self.links.append((exit_pt, sig_ov)); main_chain.append((sig_ov, cursor_s, 120.0)); cursor_s += 120.0

            blk_ov = self.add_tc(60.0, g_for(cursor_s, cursor_s + 60.0, True), 80.0, "OverlapZone", cursor_s, "Bidirectional", st_id, section_id)
            self.links.append((sig_ov, blk_ov)); main_chain.append((blk_ov, cursor_s, 60.0)); cursor_s += 60.0

            prev_tc = blk_ov
            yards.append({"code": st["code"], "home_app_up": home_app_up, "entry_pt": entry_pt, "b_main": b_main, "b_loop": b_loop, "exit_pt": exit_pt, "sig_ov": sig_ov, "blk_ov": blk_ov, "f_sw": f_sw, "t_sw": t_sw})

        append_sl(f"{pfx}_SL_{prev_lbl}_{stations[-1]['code']}", corr_len - term_block_m)
        dest_sid = self.station_id_by_code[stations[-1]["code"]]
        tlen = max(100.0, (corr_len - cursor_s) / float(n_term_tcs))
        dest_cids = []
        for _ in range(n_term_tcs):
            cid = self.add_tc(tlen, g_for(cursor_s, cursor_s + tlen, True), 60.0, "Main", cursor_s, "Bidirectional", dest_sid, section_id)
            self.links.append((prev_tc, cid)); prev_tc = cid; main_chain.append((cid, cursor_s, tlen)); dest_cids.append(cid); cursor_s += tlen

        sl_ids = []
        for idx, (name, cids) in enumerate(sl_segments):
            sl_id = len(self.single_line_sections)
            fwd_ov = [yards[idx]["home_app_up"]] if idx < len(yards) else [dest_cids[0]]
            bwd_ov = [orig_cids[-1]] if idx == 0 else [yards[idx - 1]["sig_ov"], yards[idx - 1]["blk_ov"]]
            self.single_line_sections.append({"id": sl_id, "name": name, "circuits": cids, "forward_block_overlap": fwd_ov, "backward_block_overlap": bwd_ov})
            sl_ids.append(sl_id)

        orig_out = self.add_signal(f"{pfx}_ORIG_UP_STR", "Starter", "AbsoluteBlockMacls", orig_cids[-1], 250.0, "Forward")
        dest_out = self.add_signal(f"{pfx}_DEST_DN_STR", "Starter", "AbsoluteBlockMacls", dest_cids[0], 0.0, "Backward")

        for y in yards:
            y["up_home"] = self.add_signal(f"{pfx}_{y['code']}_UP_HOME", "Home", "AbsoluteBlockMacls", y["home_app_up"], 0.0, "Forward", True)
            y["up_main_st"] = self.add_signal(f"{pfx}_{y['code']}_UP_MAIN_STR", "Starter", "AbsoluteBlockMacls", y["b_main"][2], 250.0, "Forward")
            y["up_loop_st"] = self.add_signal(f"{pfx}_{y['code']}_UP_LOOP_STR", "Starter", "AbsoluteBlockMacls", y["b_loop"][2], 250.0, "Forward")
            y["dn_home"] = self.add_signal(f"{pfx}_{y['code']}_DN_HOME", "Home", "AbsoluteBlockMacls", y["blk_ov"], 60.0, "Backward", True)
            y["dn_main_st"] = self.add_signal(f"{pfx}_{y['code']}_DN_MAIN_STR", "Starter", "AbsoluteBlockMacls", y["b_main"][0], 0.0, "Backward")
            y["dn_loop_st"] = self.add_signal(f"{pfx}_{y['code']}_DN_LOOP_STR", "Starter", "AbsoluteBlockMacls", y["b_loop"][0], 0.0, "Backward")

            self.add_route(f"{pfx}_{y['code']}_UP_HOME_MAIN", y["up_home"], y["up_main_st"], None, [], [y["home_app_up"], y["entry_pt"], *y["b_main"]], [y["exit_pt"], y["sig_ov"]], [y["exit_pt"], y["sig_ov"], y["blk_ov"]], [(y["f_sw"], "Normal")], [], False)
            self.add_route(f"{pfx}_{y['code']}_UP_HOME_LOOP", y["up_home"], y["up_loop_st"], None, [], [y["home_app_up"], y["entry_pt"], *y["b_loop"]], [y["exit_pt"], y["sig_ov"]], [y["exit_pt"], y["sig_ov"], y["blk_ov"]], [(y["f_sw"], "Reverse")], [], True)
            self.add_route(f"{pfx}_{y['code']}_DN_HOME_MAIN", y["dn_home"], y["dn_main_st"], None, [], [y["blk_ov"], y["sig_ov"], y["exit_pt"], y["b_main"][2], y["b_main"][1], y["b_main"][0]], [y["entry_pt"], y["home_app_up"]], [y["entry_pt"], y["home_app_up"]], [(-(y["t_sw"] + 1), "Normal")], [], False)
            self.add_route(f"{pfx}_{y['code']}_DN_HOME_LOOP", y["dn_home"], y["dn_loop_st"], None, [], [y["blk_ov"], y["sig_ov"], y["exit_pt"], y["b_loop"][2], y["b_loop"][1], y["b_loop"][0]], [y["entry_pt"], y["home_app_up"]], [y["entry_pt"], y["home_app_up"]], [(-(y["t_sw"] + 1), "Reverse")], [], True)

        # Wire single-line routes between orig -> yards[0] -> ... -> yards[-1] -> dest
        for k, (_nm, cids) in enumerate(sl_segments):
            sl_id = sl_ids[k]
            if k == 0:
                if yards:
                    self.add_route(f"{pfx}_SL0_UP", orig_out, yards[0]["up_home"], orig_cids[-1], [orig_cids[-1]], cids, [yards[0]["home_app_up"]], [yards[0]["home_app_up"]], [], [], False, (sl_id, "Forward"))
                    self.add_route(f"{pfx}_SL0_DN_M", yards[0]["dn_main_st"], None, yards[0]["b_main"][0], [yards[0]["b_main"][0]], [yards[0]["entry_pt"], yards[0]["home_app_up"], *reversed(cids), *reversed(orig_cids)], [orig_cids[-1]], [orig_cids[-1]], [(yards[0]["f_sw"], "Normal")], [], False, (sl_id, "Backward"))
                    self.add_route(f"{pfx}_SL0_DN_L", yards[0]["dn_loop_st"], None, yards[0]["b_loop"][0], [yards[0]["b_loop"][0]], [yards[0]["entry_pt"], yards[0]["home_app_up"], *reversed(cids), *reversed(orig_cids)], [orig_cids[-1]], [orig_cids[-1]], [(yards[0]["f_sw"], "Reverse")], [], True, (sl_id, "Backward"))
                else:
                    self.add_route(f"{pfx}_SL0_UP", orig_out, None, orig_cids[-1], [orig_cids[-1]], [*cids, *dest_cids], [dest_cids[0]], [dest_cids[0]], [], [], False, (sl_id, "Forward"))
                    self.add_route(f"{pfx}_SL0_DN", dest_out, None, dest_cids[0], [dest_cids[0]], [*reversed(cids), *reversed(orig_cids)], [orig_cids[-1]], [orig_cids[-1]], [], [], False, (sl_id, "Backward"))
            elif k == len(sl_segments) - 1:
                yl = yards[k - 1]
                self.add_route(f"{pfx}_SL{k}_UP_M", yl["up_main_st"], None, yl["b_main"][2], [yl["b_main"][2]], [yl["exit_pt"], yl["sig_ov"], yl["blk_ov"], *cids, *dest_cids], [dest_cids[0]], [dest_cids[0]], [(-(yl["t_sw"] + 1), "Normal")], [], False, (sl_id, "Forward"))
                self.add_route(f"{pfx}_SL{k}_UP_L", yl["up_loop_st"], None, yl["b_loop"][2], [yl["b_loop"][2]], [yl["exit_pt"], yl["sig_ov"], yl["blk_ov"], *cids, *dest_cids], [dest_cids[0]], [dest_cids[0]], [(-(yl["t_sw"] + 1), "Reverse")], [], True, (sl_id, "Forward"))
                self.add_route(f"{pfx}_SL{k}_DN", dest_out, yl["dn_home"], dest_cids[0], [dest_cids[0]], list(reversed(cids)), [yl["sig_ov"], yl["blk_ov"]], [yl["sig_ov"], yl["blk_ov"]], [], [], False, (sl_id, "Backward"))
            else:
                yl, yr = yards[k - 1], yards[k]
                self.add_route(f"{pfx}_SL{k}_UP_M", yl["up_main_st"], yr["up_home"], yl["b_main"][2], [yl["b_main"][2]], [yl["exit_pt"], yl["sig_ov"], yl["blk_ov"], *cids], [yr["home_app_up"]], [yr["home_app_up"]], [(-(yl["t_sw"] + 1), "Normal")], [], False, (sl_id, "Forward"))
                self.add_route(f"{pfx}_SL{k}_UP_L", yl["up_loop_st"], yr["up_home"], yl["b_loop"][2], [yl["b_loop"][2]], [yl["exit_pt"], yl["sig_ov"], yl["blk_ov"], *cids], [yr["home_app_up"]], [yr["home_app_up"]], [(-(yl["t_sw"] + 1), "Reverse")], [], True, (sl_id, "Forward"))
                self.add_route(f"{pfx}_SL{k}_DN_M", yr["dn_main_st"], yl["dn_home"], yr["b_main"][0], [yr["b_main"][0]], [yr["entry_pt"], yr["home_app_up"], *reversed(cids)], [yl["sig_ov"], yl["blk_ov"]], [yl["sig_ov"], yl["blk_ov"]], [(yr["f_sw"], "Normal")], [], False, (sl_id, "Backward"))
                self.add_route(f"{pfx}_SL{k}_DN_L", yr["dn_loop_st"], yl["dn_home"], yr["b_loop"][0], [yr["b_loop"][0]], [yr["entry_pt"], yr["home_app_up"], *reversed(cids)], [yl["sig_ov"], yl["blk_ov"]], [yl["sig_ov"], yl["blk_ov"]], [(yr["f_sw"], "Reverse")], [], True, (sl_id, "Backward"))

        up_route = [m[0] for m in main_chain]
        return up_route, list(reversed(up_route))

    def add_terminals(self, terminals_cfg: Dict[str, int]) -> None:
        for code, n_plat in terminals_cfg.items():
            sid = self.station_id_by_code.get(code)
            sec = "HwhTerminal" if code == "HWH" else ("BwnTerminal" if code == "BWN" else "BranchLink")
            plats = [self.add_tc(750.0, 0.0, 30.0, "Loop", 0.0, "Bidirectional", sid, sec) for _ in range(n_plat)]
            self.terminal_platforms[code] = plats

    def finalize_switches(self) -> None:
        nf = len(self.facing_switches)
        for r in self.routes:
            r["required_points"] = [(nf + (-sw - 1) if sw < 0 else sw, pos) for sw, pos in r["required_points"]]
            r["flank_points"] = [(nf + (-sw - 1) if sw < 0 else sw, pos) for sw, pos in r["flank_points"]]


def classify_train(train_no: str, name: str, source: str) -> Tuple[str, str]:
    nm = name.upper()
    if source == "suburban" or "LOCAL" in nm or "EMU" in nm or "MEMU" in nm or train_no.startswith(("3", "6")):
        return "Emu12Car", "SuburbanEmu"
    if any(k in nm for k in ("VANDE BHARAT", "RAJDHANI", "SHATABDI", "DURONTO", "TEJAS")):
        return ("VandeBharat16Car" if "VANDE BHARAT" in nm else "Wap7Lhb24"), "Premium"
    return "Wap7Lhb24", "Express"


def build_through_routes(
    through_cfg: List[dict],
    builder: AutoDivisionBuilder,
    corridor_stations: Dict[str, List[dict]],
    corridor_lengths: Dict[str, float],
    corridor_centerlines: Dict[str, List[List[float]]],
) -> Tuple[Dict[str, List[dict]], Dict[str, float]]:
    """Splices multi-corridor cross-division/cross-zone through-routes reusing physical track circuits."""
    thru_stations: Dict[str, List[dict]] = {}
    thru_lengths: Dict[str, float] = {}

    # Map circuit_id -> (signal_id, route_def) for Forward stop signals at offset 0.0
    sig_at_tc: Dict[int, int] = {
        s["circuit_id"]: s["id"]
        for s in builder.signals
        if s["dir"] == "Forward"
        and s["signal_type"] in ("Home", "AutomaticStop")
        and abs(s["offset_m"]) < 1e-3
    }
    route_by_entry_sig: Dict[int, dict] = {}
    for r in builder.routes:
        route_by_entry_sig.setdefault(r["entry_signal"], r)
    created_merge_sigs: Dict[Tuple[int, int], int] = {}

    def ensure_converging_merge_signal(prev_tc: int, target_tc: int, label: str) -> None:
        """Creates a dedicated EI converging-junction Home signal on prev_tc whose route
        shares target_tc's mainline path_circuits, guaranteeing mutual exclusion via EI."""
        key = (prev_tc, target_tc)
        if key in created_merge_sigs:
            return
        target_sig = sig_at_tc.get(target_tc)
        if target_sig is None or target_sig not in route_by_entry_sig:
            return
        ref_r = route_by_entry_sig[target_sig]
        # Dedicated converging Home signal placed at the exit of prev_tc (offset = length_m)
        prev_len = builder.circuits[prev_tc]["length_m"]
        m_sig = builder.add_signal(
            f"MERGE_{label}",
            "Home",
            "AbsoluteBlockMacls",
            prev_tc,
            prev_len,
            "Forward",
            False,
        )
        builder.signals[m_sig]["next_signal_straight"] = ref_r["exit_signal"]
        builder.add_route(
            f"MERGE_{label}_RTE",
            m_sig,
            ref_r["exit_signal"],
            prev_tc,
            [prev_tc],
            list(ref_r["path_circuits"]),
            list(ref_r["signal_overlap_circuits"]),
            list(ref_r["block_overlap_circuits"]),
            list(ref_r["required_points"]),
            list(ref_r["flank_points"]),
            False,
            ref_r["single_line_section"],
        )
        created_merge_sigs[key] = m_sig

    def slice_leg_circuits(
        cid: str,
        direction: str,
        from_st: str,
        to_st: str,
        require_entry_signal: bool = False,
    ) -> Tuple[List[int], List[dict], List[List[float]], float]:
        rkey = f"{cid}{direction}"
        route_cids = builder.corridor_routes[rkey]
        clen = corridor_lengths[cid]
        is_up = direction == "Up"
        st_map = {s["code"]: (s["chainage_m"] if is_up else clen - s["chainage_m"], s) for s in corridor_stations[cid]}
        s_from = st_map[from_st][0]
        s_to = st_map[to_st][0]
        if s_to <= s_from:
            raise RuntimeError(f"Through-route leg {cid} {direction} has non-increasing {from_st}->{to_st}: {s_from}->{s_to}")

        # Build cumulative chainage along route_cids and slice cleanly at non-yard circuits
        cum = 0.0
        starts = []
        for c in route_cids:
            starts.append(cum)
            cum += builder.circuits[c]["length_m"]

        i0 = 0
        for idx, st_s in enumerate(starts):
            if st_s <= s_from + 1e-3:
                i0 = idx
        i1 = len(route_cids)
        for idx, st_s in enumerate(starts):
            if st_s >= s_to - 1e-3 and idx > i0:
                i1 = idx + 1
                break
        # Avoid starting/ending inside a yard (SwitchZone/OverlapZone/Loop or mid-corridor station yard)
        if not require_entry_signal and i0 > 0:
            while i0 < i1 - 1 and (
                builder.circuits[route_cids[i0]]["station_id"] is not None
                or builder.circuits[route_cids[i0]]["kind"] != "Main"
            ):
                i0 += 1
        else:
            while i0 > 0 and builder.circuits[route_cids[i0]]["kind"] in ("SwitchZone", "OverlapZone", "Loop"):
                i0 -= 1
        while i1 < len(route_cids) and builder.circuits[route_cids[i1 - 1]]["kind"] in ("SwitchZone", "OverlapZone", "Loop"):
            i1 += 1
        # For every subsequent leg (leg_idx > 0), snap i0 to a circuit with an EI stop signal
        # at offset 0.0 so the cross-division splice is 100% interlocking-protected.
        if require_entry_signal:
            cand_i0 = None
            for idx in range(i0, min(i1 - 1, len(route_cids))):
                if route_cids[idx] in sig_at_tc:
                    cand_i0 = idx
                    break
            if cand_i0 is not None:
                i0 = cand_i0

        seg_cids = route_cids[i0:i1]
        base_s = starts[i0]
        seg_len = sum(builder.circuits[c]["length_m"] for c in seg_cids)
        leg_sts = []
        for s in corridor_stations[cid]:
            dch = s["chainage_m"] if is_up else (clen - s["chainage_m"])
            if s_from - 50.0 <= dch <= s_to + 50.0:
                leg_sts.append((max(0.0, dch - base_s), s))
        leg_sts.sort(key=lambda x: x[0])

        # Slice centerline for map visualization
        raw_pts = corridor_centerlines[cid]
        dir_pts = [[p[0], p[1], p[2]] for p in raw_pts] if is_up else [[p[0], p[1], round(clen - p[2], 1)] for p in reversed(raw_pts)]
        seg_pts = [[round(p[0], 4), round(p[1], 4), round(max(0.0, p[2] - base_s), 1)] for p in dir_pts if base_s - 500.0 <= p[2] <= base_s + seg_len + 500.0]
        return seg_cids, leg_sts, seg_pts, seg_len

    for tcfg in through_cfg:
        tid = tcfg["id"]
        legs = tcfg["legs"]
        up_cids: List[int] = []
        up_sts: List[dict] = []
        up_pts: List[List[float]] = []
        offset_m = 0.0
        seen_codes: set[str] = set()
        for leg_idx, leg in enumerate(legs):
            scids, lsts, lpts, slen = slice_leg_circuits(
                leg["corridor"],
                leg["dir"],
                leg["from_station"],
                leg["to_station"],
                require_entry_signal=(leg_idx > 0),
            )
            if leg_idx > 0 and up_cids and scids:
                ensure_converging_merge_signal(up_cids[-1], scids[0], f"{tid.upper()}_UP_L{leg_idx}")
            up_cids.extend(scids)
            for rel_s, st in lsts:
                if st["code"] in seen_codes:
                    continue
                seen_codes.add(st["code"])
                st_copy = dict(st)
                st_copy["chainage_m"] = round(offset_m + rel_s, 2)
                up_sts.append(st_copy)
            for pt in lpts:
                up_pts.append([pt[0], pt[1], round(offset_m + pt[2], 1)])
            offset_m += slen

        # Build reverse (Down) through-route using opposite directions of each leg in reverse order
        dn_cids: List[int] = []
        for leg_idx, leg in enumerate(reversed(legs)):
            opp_dir = "Down" if leg["dir"] == "Up" else "Up"
            scids, _, _, _ = slice_leg_circuits(
                leg["corridor"],
                opp_dir,
                leg["to_station"],
                leg["from_station"],
                require_entry_signal=(leg_idx > 0),
            )
            if leg_idx > 0 and dn_cids and scids:
                ensure_converging_merge_signal(dn_cids[-1], scids[0], f"{tid.upper()}_DN_L{leg_idx}")
            dn_cids.extend(scids)

        builder.corridor_routes[f"{tid}Up"] = up_cids
        builder.corridor_routes[f"{tid}Down"] = dn_cids
        corridor_centerlines[tid] = up_pts
        thru_stations[tid] = up_sts
        thru_lengths[tid] = round(offset_m, 2)
        print(f"  [through]  {tid:<22s}: {offset_m/1000:6.2f} km | {len(legs)} legs | {len(up_sts):2d} stations | Up={len(up_cids)}tc Dn={len(dn_cids)}tc")

    return thru_stations, thru_lengths


def extract_division_timetable(
    builder: AutoDivisionBuilder,
    corridor_stations: Dict[str, List[dict]],
    corridor_lengths: Dict[str, float],
    corridor_track_types: Dict[str, str],
    sub_stops: Dict[str, Tuple[str, float, float]],
    diamonds_cfg: List[dict],
    thru_stations: Optional[Dict[str, List[dict]]] = None,
    thru_lengths: Optional[Dict[str, float]] = None,
) -> List[dict]:
    """Automatically matches all Wednesday-active national + suburban GTFS trains to division corridors & through-routes."""
    corr_ch_maps: Dict[str, Dict[str, float]] = {
        cid: {s["code"]: s["chainage_m"] for s in sts}
        for cid, sts in corridor_stations.items()
    }
    thru_ch_maps: Dict[str, Dict[str, float]] = {
        tid: {s["code"]: s["chainage_m"] for s in sts}
        for tid, sts in (thru_stations or {}).items()
    }
    all_lengths = dict(corridor_lengths)
    if thru_lengths:
        all_lengths.update(thru_lengths)
    all_ch_maps = dict(corr_ch_maps)
    all_ch_maps.update(thru_ch_maps)

    all_codes = {code for m in all_ch_maps.values() for code in m}
    diamond_pairs = [
        (set(d["endpoints"]), set(d["corridors"])) for d in diamonds_cfg
    ]

    services: List[dict] = []
    seen_keys: set[Tuple[str, str, str]] = set()
    seen_trip_ids: set[str] = set()
    # Physics-based duplicate filtering ONLY (Phase 7.1/8): global trip_id dedup + drop
    # same-corridor, same-direction, same-origin duplicate GTFS feed entries within < 90 s.
    kept_departures: Dict[Tuple[str, str, str], List[float]] = {}
    corr_stats: Dict[str, List[int]] = {cid: [0, 0, 0] for cid in all_ch_maps}  # [raw, dedup_dropped, kept]
    cross_div_thru_count = 0

    def make_service(train_no: str, name: str, source: str, corr_id: str, matched: List[Tuple[str, float, float]]) -> Optional[dict]:
        nonlocal cross_div_thru_count
        if len(matched) < 2:
            return None
        ch_map = all_ch_maps[corr_id]
        clen = all_lengths[corr_id]
        c0, c1 = ch_map[matched[0][0]], ch_map[matched[-1][0]]
        if abs(c1 - c0) < 1_200.0:
            return None
        is_up = c1 > c0
        direction = "Up" if is_up else "Down"
        key = (train_no, direction, corr_id)
        if key in seen_keys:
            return None

        base_day = math.floor(matched[0][2] / 86_400.0) * 86_400.0
        ordered = []
        prev_ch = -100.0
        prev_t = -1.0
        for code, arr_s, dep_s in matched:
            arr_n, dep_n = arr_s - base_day, dep_s - base_day
            dch = ch_map[code] if is_up else (clen - ch_map[code])
            if dch <= prev_ch + 50.0:
                continue
            if prev_t >= 0.0 and arr_n < prev_t:
                arr_n = prev_t + 60.0
            if dep_n < arr_n:
                dep_n = arr_n
            dwell = max(30.0, dep_n - arr_n) if ordered else 0.0
            ordered.append(
                {
                    "station_id": builder.station_id_by_code[code],
                    "station_code": code,
                    "chainage_m": round(dch, 2),
                    "sch_arrival_s": round(arr_n, 1),
                    "sch_departure_s": round(dep_n, 1),
                    "dwell_s": round(dwell, 1),
                }
            )
            prev_ch = dch
            prev_t = dep_n

        if len(ordered) < 2 or not (0.0 <= ordered[0]["sch_departure_s"] < 86_400.0):
            return None

        corr_stats[corr_id][0] += 1
        orig_code = ordered[0]["station_code"]
        dep_s = ordered[0]["sch_departure_s"]
        dep_key = (corr_id, direction, orig_code)
        prev_deps = kept_departures.setdefault(dep_key, [])
        if any(abs(dep_s - pd) < 90.0 for pd in prev_deps):
            corr_stats[corr_id][1] += 1
            return None
        prev_deps.append(dep_s)

        consist_kind, priority = classify_train(train_no, name, source)

        stop_codes = {s["station_code"] for s in ordered}
        reroutable = False
        if priority in ("Premium", "Express"):
            for endpoints, cset in diamond_pairs:
                if corr_id in cset and endpoints.issubset(stop_codes) and len(stop_codes) <= 4:
                    reroutable = True
                    break

        seen_keys.add(key)
        corr_stats[corr_id][2] += 1
        if corr_id in thru_ch_maps:
            cross_div_thru_count += 1
        return {
            "train_no": train_no,
            "name": name,
            "source": source,
            "direction": direction,
            "consist_kind": consist_kind,
            "priority": priority,
            "origin_spawn_s": ordered[0]["sch_departure_s"],
            "stops": ordered,
            "corridor": corr_id,
            "reroutable": reroutable,
        }

    # 1. National GTFS (Wednesday-active)
    with zipfile.ZipFile(GTFS_NATIONAL) as z:
        wed = {r["service_id"].strip() for r in csv.DictReader(io.TextIOWrapper(z.open("calendar.txt"), encoding="utf-8-sig")) if r.get("wednesday") == "1"}
        rmeta = {r["route_id"].strip(): (r.get("route_short_name", "").strip(), r.get("route_long_name", "").strip()) for r in csv.DictReader(io.TextIOWrapper(z.open("routes.txt"), encoding="utf-8-sig"))}
        tmeta = {}
        for r in csv.DictReader(io.TextIOWrapper(z.open("trips.txt"), encoding="utf-8-sig")):
            if r["service_id"].strip() in wed:
                tid = r["trip_id"].strip()
                sn, ln = rmeta.get(r["route_id"].strip(), (tid, tid))
                tmeta[tid] = (sn or tid, ln or sn or tid)

        by_trip: Dict[str, List[Tuple[int, str, float, float]]] = {}
        for r in csv.DictReader(io.TextIOWrapper(z.open("stop_times.txt"), encoding="utf-8-sig")):
            tid = r["trip_id"].strip()
            if tid not in tmeta:
                continue
            sid = r["stop_id"].strip()
            if sid not in all_codes:
                continue
            arr = parse_gtfs_time_s(r["arrival_time"])
            dep = parse_gtfs_time_s(r["departure_time"])
            if arr is None:
                arr = dep
            if dep is None:
                dep = arr
            if arr is None or dep is None:
                continue
            by_trip.setdefault(tid, []).append((int(r["stop_sequence"]), sid, arr, dep))

        for tid, st_list in sorted(by_trip.items()):
            if len(st_list) < 2 or tid in seen_trip_ids:
                continue
            st_list.sort(key=lambda x: x[0])
            train_no, name = tmeta[tid]
            # First check if this trip genuinely spans a multi-corridor cross-division through-route
            # (strictly more stops than any single physical corridor, or connecting both endpoints).
            best_single = []
            for cid, ch_map in corr_ch_maps.items():
                matched = [(s[1], s[2], s[3]) for s in st_list if s[1] in ch_map]
                if len(matched) >= 2:
                    span = abs(ch_map[matched[-1][0]] - ch_map[matched[0][0]])
                    if span >= 1_200.0:
                        best_single.append((len(matched), span, cid, matched))
            best_single.sort(key=lambda x: (x[0], x[1]), reverse=True)
            best_single_n = best_single[0][0] if best_single else 0
            best_single_span = best_single[0][1] if best_single else 0.0

            best_thru = []
            for tcid, ch_map in thru_ch_maps.items():
                matched = [(s[1], s[2], s[3]) for s in st_list if s[1] in ch_map]
                if len(matched) >= 2:
                    span = abs(ch_map[matched[-1][0]] - ch_map[matched[0][0]])
                    if span > best_single_span + 8_000.0 and len(matched) >= best_single_n:
                        best_thru.append((len(matched), span, tcid, matched))
            best_thru.sort(key=lambda x: (x[0], x[1]), reverse=True)

            chosen = best_thru[0] if best_thru else (best_single[0] if best_single else None)
            if chosen:
                _, _, cid, matched = chosen
                svc = make_service(train_no, name, "national", cid, matched)
                if svc:
                    seen_trip_ids.add(tid)
                    services.append(svc)

    # 2. Suburban GTFS (map rail_* suburban stop_ids to nearest snapped division station within 800 m)
    sub_id_to_code: Dict[str, str] = {}
    if sub_stops and builder.stations:
        st_lats = np.array([s["lat"] for s in builder.stations])
        st_lons = np.array([s["lon"] for s in builder.stations])
        st_codes = [s["code"] for s in builder.stations]
        for sid, (_nm, slat, slon) in sub_stops.items():
            dlat = (st_lats - slat) * 111_320.0
            dlon = (st_lons - slon) * 111_320.0 * math.cos(math.radians(slat))
            d2 = dlat * dlat + dlon * dlon
            idx = int(np.argmin(d2))
            if d2[idx] <= 800.0 * 800.0:
                sub_id_to_code[sid] = st_codes[idx]

    with zipfile.ZipFile(GTFS_SUBURBAN) as z:
        rmeta = {r["route_id"].strip(): (r.get("route_short_name", "").strip(), r.get("route_long_name", "").strip()) for r in csv.DictReader(io.TextIOWrapper(z.open("routes.txt"), encoding="utf-8-sig"))}
        tmeta = {r["trip_id"].strip(): rmeta.get(r["route_id"].strip(), (r["trip_id"].strip(), r["trip_id"].strip())) for r in csv.DictReader(io.TextIOWrapper(z.open("trips.txt"), encoding="utf-8-sig"))}
        by_trip_sub: Dict[str, List[Tuple[int, str, float, float]]] = {}
        for r in csv.DictReader(io.TextIOWrapper(z.open("stop_times.txt"), encoding="utf-8-sig")):
            tid = r["trip_id"].strip()
            raw_sid = r["stop_id"].strip()
            code = sub_id_to_code.get(raw_sid) or (raw_sid.upper() if raw_sid.upper() in all_codes else None)
            if not code:
                continue
            arr = parse_gtfs_time_s(r["arrival_time"])
            dep = parse_gtfs_time_s(r["departure_time"])
            if arr is None:
                arr = dep
            if dep is None:
                dep = arr
            if arr is None or dep is None:
                continue
            by_trip_sub.setdefault(tid, []).append((int(r["stop_sequence"]), code, arr, dep))

        for tid, st_list in sorted(by_trip_sub.items()):
            if len(st_list) < 2:
                continue
            st_list.sort(key=lambda x: x[0])
            _, name = tmeta.get(tid, (tid, tid))
            best_corrs = []
            for cid, ch_map in corr_ch_maps.items():
                matched = [(s[1], s[2], s[3]) for s in st_list if s[1] in ch_map]
                min_stops = 2 if corridor_lengths[cid] < 20_000.0 else 3
                if len(matched) >= min_stops:
                    span = abs(ch_map[matched[-1][0]] - ch_map[matched[0][0]])
                    if span >= 1_200.0:
                        best_corrs.append((len(matched), span, cid, matched))
            best_corrs.sort(key=lambda x: (x[0], x[1]), reverse=True)
            if best_corrs:
                _, _, cid, matched = best_corrs[0]
                svc = make_service(tid, name, "suburban", cid, matched)
                if svc:
                    services.append(svc)

    print(f"  [gtfs-dedup] Per-corridor uncapped GTFS retention (cross-division through-trains={cross_div_thru_count}):")
    for cid, (raw_n, drop_n, kept_n) in corr_stats.items():
        if raw_n > 0 or cid in corr_ch_maps:
            print(f"    {cid:<22s}: raw={raw_n:4d} | dedup_dropped(<90s)={drop_n:4d} | kept={kept_n:4d}")

    services.sort(key=lambda s: (s["origin_spawn_s"], s["train_no"]))
    return services


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="Path to division YAML config")
    p.add_argument("--out-prefix", required=True, help="Output prefix (writes <prefix>.json and <prefix>.bin)")
    p.add_argument("--skip-compile", action="store_true")
    args = p.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    div_cfg = cfg["division"]
    bbox = tuple(div_cfg["bbox"])
    dem_paths = ensure_dem_tiles(cfg["dem_tiles"])
    osm_data = load_or_build_osm_graph(div_cfg["slug"], bbox)
    nat_stops, sub_stops = load_gtfs_stops_in_bbox(bbox)

    builder = AutoDivisionBuilder()
    corridor_centerlines: Dict[str, List[List[float]]] = {}
    corridor_lengths: Dict[str, float] = {}
    corridor_stations: Dict[str, List[dict]] = {}
    first_up_start = 0
    first_dn_start = 0

    for idx, ccfg in enumerate(cfg["corridors"]):
        cid = ccfg["id"]
        poly = extract_corridor_polyline(ccfg["via_anchors"], nat_stops, osm_data)
        s_g, lat_g, lon_g, grade_g = sample_dem_gradients(poly, dem_paths)
        clen = float(s_g[-1])
        corridor_lengths[cid] = round(clen, 2)

        sts = snap_stations_to_corridor(ccfg, s_g, lat_g, lon_g, nat_stops, sub_stops, osm_data[5])
        for st in sts:
            builder.register_station(st)
        corridor_stations[cid] = sts

        # Downsample centerline for viewer (~every 15th 30m sample = ~450 m)
        pts = [[round(float(lat_g[i]), 5), round(float(lon_g[i]), 5), round(float(s_g[i]), 1)] for i in range(0, len(s_g), 15)]
        if pts[-1][2] < clen - 1.0:
            pts.append([round(float(lat_g[-1]), 5), round(float(lon_g[-1]), 5), round(clen, 1)])
        corridor_centerlines[cid] = pts

        if ccfg["track_type"] == "quadruple":
            up_s, up_r = builder.build_double_line(cid, ccfg["section_id"], "Up", clen, sts, s_g, grade_g, ccfg["mps_kmh"], ccfg.get("segment_m", 1500.0), set(ccfg.get("loop_stations", [])))
            dn_s, dn_r = builder.build_double_line(cid, ccfg["section_id"], "Down", clen, sts, s_g, grade_g, ccfg["mps_kmh"], ccfg.get("segment_m", 1500.0), set(ccfg.get("loop_stations", [])))
            slow_mps = min(float(ccfg["mps_kmh"]), 100.0)
            slow_seg = min(float(ccfg.get("segment_m", 1400.0)), 1200.0)
            _, slow_up_r = builder.build_double_line(f"{cid}_slow", ccfg["section_id"], "Up", clen, sts, s_g, grade_g, slow_mps, slow_seg, set(ccfg.get("loop_stations", [])))
            _, slow_dn_r = builder.build_double_line(f"{cid}_slow", ccfg["section_id"], "Down", clen, sts, s_g, grade_g, slow_mps, slow_seg, set(ccfg.get("loop_stations", [])))
            builder.corridor_routes[f"{cid}Up"] = up_r
            builder.corridor_routes[f"{cid}Down"] = dn_r
            builder.corridor_routes[f"{cid}_slowUp"] = slow_up_r
            builder.corridor_routes[f"{cid}_slowDown"] = slow_dn_r
            if idx == 0:
                first_up_start, first_dn_start = up_s, dn_s
        elif ccfg["track_type"] == "double":
            up_s, up_r = builder.build_double_line(cid, ccfg["section_id"], "Up", clen, sts, s_g, grade_g, ccfg["mps_kmh"], ccfg.get("segment_m", 1500.0), set(ccfg.get("loop_stations", [])))
            dn_s, dn_r = builder.build_double_line(cid, ccfg["section_id"], "Down", clen, sts, s_g, grade_g, ccfg["mps_kmh"], ccfg.get("segment_m", 1500.0), set(ccfg.get("loop_stations", [])))
            builder.corridor_routes[f"{cid}Up"] = up_r
            builder.corridor_routes[f"{cid}Down"] = dn_r
            if idx == 0:
                first_up_start, first_dn_start = up_s, dn_s
        else:
            up_r, dn_r = builder.build_single_line(cid, ccfg["section_id"], clen, sts, s_g, grade_g, ccfg["mps_kmh"], ccfg.get("segment_m", 1800.0), set(ccfg.get("crossing_stations", [])))
            builder.corridor_routes[f"{cid}Up"] = up_r
            builder.corridor_routes[f"{cid}Down"] = dn_r

        print(f"  [corridor] {cid:<20s}: {clen/1000:6.2f} km | {ccfg['track_type']:<9s} | {len(sts):2d} stations")

    builder.add_terminals(cfg.get("terminals", {}))
    builder.finalize_switches()

    thru_stations, thru_lengths = build_through_routes(
        cfg.get("through_routes", []),
        builder,
        corridor_stations,
        corridor_lengths,
        corridor_centerlines,
    )

    corridor_track_types = {c["id"]: c["track_type"] for c in cfg["corridors"]}
    timetable = extract_division_timetable(
        builder,
        corridor_stations,
        corridor_lengths,
        corridor_track_types,
        sub_stops,
        cfg.get("rerouting_diamonds", []),
        thru_stations=thru_stations,
        thru_lengths=thru_lengths,
    )

    primary_cid = cfg["corridors"][0]["id"]
    snapshot = {
        "schema_version": 1,
        "name": div_cfg["name"],
        "corridor_length_m": corridor_lengths[primary_cid],
        "centerline": corridor_centerlines[primary_cid],
        "corridor_centerlines": corridor_centerlines,
        "corridor_lengths_m": corridor_lengths,
        "corridor_routes": builder.corridor_routes,
        "terminal_platforms": builder.terminal_platforms,
        "stations": builder.stations,
        "circuits": builder.circuits,
        "links": builder.links,
        "facing_switches": builder.facing_switches,
        "trailing_switches": builder.trailing_switches,
        "up_start_circuit": first_up_start,
        "down_start_circuit": first_dn_start,
        "signals": builder.signals,
        "routes": builder.routes,
        "single_line_sections": builder.single_line_sections,
        "timetable": timetable,
    }

    out_json = Path(f"{args.out_prefix}.json")
    out_bin = Path(f"{args.out_prefix}.bin")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(snapshot), encoding="utf-8")

    total_km = sum(corridor_lengths.values()) / 1000.0
    reroutable = sum(1 for s in timetable if s["reroutable"])
    print(
        f"\n[auto-etl] Built {div_cfg['name']} -> {out_json} ({out_json.stat().st_size/1024:.1f} KiB)\n"
        f"  Total Route-km: {total_km:.2f} km across {len(cfg['corridors'])} corridors\n"
        f"  Stations: {len(builder.stations)} | Circuits: {len(builder.circuits)} | "
        f"Signals: {len(builder.signals)} | Routes: {len(builder.routes)} | "
        f"SingleLineSections: {len(builder.single_line_sections)}\n"
        f"  Daily GTFS Trains: {len(timetable)} (reroutable={reroutable})"
    )

    if not args.skip_compile:
        cmd = [
            "cargo", "run", "--release", "--offline", "--bin", "compile_corridor", "--",
            str(out_json), str(out_bin),
        ]
        subprocess.run(cmd, check=True, cwd=str(ROOT))


if __name__ == "__main__":
    main()
