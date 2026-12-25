#!/usr/bin/env python3
"""
Phase 2 Real-Data ETL Pipeline for Howrah (HWH) - Barddhaman (BWN) Chord Line.

Ingests:
  1. Geofabrik India Eastern Zone OSM (.osm.pbf) via pyosmium
  2. Copernicus DEM GLO-30 COG tiles (N22-N23, E087-E088, EGM2008) via rasterio
  3. reclaimchennai/India_GTFS (national + Kolkata suburban rail)

Outputs:
  - data/corridors/hwh_bwn_chord.json (schema_version = 1)
"""

from __future__ import annotations

import csv
import heapq
import io
import json
import math
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import osmium
import rasterio
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data" / "corridors"

OSM_PBF = RAW_DIR / "eastern-zone-latest.osm.pbf"
DEM_DIR = RAW_DIR / "dem"
GTFS_NATIONAL = RAW_DIR / "gtfs" / "indian-railways.zip"
GTFS_SUBURBAN = RAW_DIR / "gtfs" / "kolkata-suburban-rail.zip"

# Bounding box for HWH-BWN Chord
BBOX_LON_MIN, BBOX_LON_MAX = 87.75, 88.45
BBOX_LAT_MIN, BBOX_LAT_MAX = 22.50, 23.35

# Ordered real Howrah-Barddhaman Chord stations (Indian Railways station codes,
# display names, and Kolkata suburban GTFS stop_ids where present).
CHORD_STATIONS_META = [
    ("HWH", "Howrah Jn", ["rail_howrah"], True),
    ("LLH", "Liluah", ["rail_liluah"], False),
    ("BEQ", "Belur", ["rail_belur"], False),
    ("BLY", "Bally", ["rail_bally", "rail_bally_2"], False),
    ("BZL", "Belanagar", ["rail_belanagar"], False),
    ("DKAE", "Dankuni", ["rail_dankuni"], True),
    ("GBRA", "Gobra", ["rail_gobra"], False),
    ("JOX", "Janai Road", ["rail_janai_road"], False),
    ("BPAE", "Begampur", ["rail_begampur"], False),
    ("BRPA", "Baruipara", ["rail_baruipara"], False),
    ("MBE", "Mirzapur Bankipur", ["rail_mirzapur_bankipur"], False),
    ("BLAE", "Balarambati", ["rail_balarambati"], False),
    ("KQU", "Kamarkundu", ["rail_kamarkundu_2", "rail_kamarkundu"], True),
    ("MDSE", "Madhusudanpur", ["rail_madhusudanpur"], False),
    ("CDAE", "Chandanpur", ["rail_chandanpur"], False),
    ("PBZ", "Porabazar", ["rail_porabazar"], False),
    ("BMAE", "Belmuri", ["rail_belmuri"], False),
    ("DNHL", "Dhaniakhali", ["rail_dhaniakhali"], False),
    ("SHBC", "Sibaichandi", ["rail_sibaichandi"], False),
    ("HIH", "Hajigarh", ["rail_hajigarh"], False),
    ("GRAE", "Gurap", ["rail_gurap"], False),
    ("JPQ", "Jhapandanga", ["rail_jhapandanaga"], False),
    ("JRAE", "Jaugram", ["rail_jaugram"], False),
    ("NBAE", "Nabagram", ["rail_nabagram"], False),
    ("MSAE", "Masagram", ["rail_masagram"], True),
    ("CHC", "Chanchai", ["rail_chanchai"], False),
    ("PRAE", "Palla Road", ["rail_palla_road"], False),
    ("SKG", "Saktigarh", ["rail_saktigarh"], True),
    ("GRP", "Gangpur", ["rail_gangpur"], False),
    ("BWN", "Barddhaman Jn", ["rail_barddhaman"], True),
]

# Stations exclusive to the HWH-BWN Main line (via Bandel) to exclude Main-line trains
MAIN_LINE_ONLY_CODES = {"BDC", "SRP", "CGR", "HBG", "MYM", "BGY", "ADST", "RIS", "KOG", "SHE"}

# Anchor waypoints along the Chord line for OSM shortest-path extraction
# (avoiding grade-separated crossing at KQU/Tarakeswar and Main-line throat at BLY)
OSM_ANCHOR_CODES = ["HWH", "LLH", "DKAE", "CDAE", "GRAE", "MSAE", "SKG", "BWN"]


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
    if 15.0 <= v <= 160.0:
        return v
    return None


class RailWayCollector(osmium.SimpleHandler):
    """Collects railway=rail ways and tags inside the HWH-BWN bounding box."""

    def __init__(self) -> None:
        super().__init__()
        # (nids, is_bridge, is_tunnel, maxspeed, is_service)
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


class NodeCoordCollector(osmium.SimpleHandler):
    """Collects coordinates for referenced rail nodes and railway=switch/station nodes in bbox."""

    def __init__(self, needed_nodes: set[int]) -> None:
        super().__init__()
        self.needed_nodes = needed_nodes
        self.coords: Dict[int, Tuple[float, float]] = {}
        self.switch_count = 0
        self.station_count = 0

    def node(self, n) -> None:
        if not n.location.valid():
            return
        lat, lon = n.location.lat, n.location.lon
        if not (BBOX_LAT_MIN <= lat <= BBOX_LAT_MAX and BBOX_LON_MIN <= lon <= BBOX_LON_MAX):
            return
        if n.id in self.needed_nodes:
            self.coords[n.id] = (lat, lon)
        rw = n.tags.get("railway")
        if rw == "switch":
            self.switch_count += 1
        elif rw in ("station", "halt"):
            self.station_count += 1


def load_gtfs_station_coords() -> Dict[str, Tuple[float, float]]:
    """Loads real station (lat, lon) coordinates from India_GTFS."""
    coords: Dict[str, Tuple[float, float]] = {}
    with zipfile.ZipFile(GTFS_NATIONAL) as z:
        for r in csv.DictReader(io.TextIOWrapper(z.open("stops.txt"), encoding="utf-8-sig")):
            sid = r["stop_id"].strip()
            if r.get("stop_lat") and r.get("stop_lon"):
                coords[sid] = (float(r["stop_lat"]), float(r["stop_lon"]))
    return coords


def extract_osm_centerline(
    station_coords: Dict[str, Tuple[float, float]],
) -> Tuple[List[Tuple[float, float, bool, Optional[float]]], Dict[str, int]]:
    """
    Extracts the continuous OSM mainline railway centerline from HWH -> BWN via Chord
    using Dijkstra shortest path over real OSM railway=rail ways.
    Returns:
      - polyline: list of (lat, lon, is_masked_bridge_or_tunnel, osm_maxspeed_kmh)
      - osm_stats: dict of counts
    """
    cache_file = RAW_DIR / "hwh_bwn_osm_cache.json"
    if cache_file.exists():
        print(f"[osm] Loading cached in-bbox rail graph from {cache_file.name} ...")
        with open(cache_file, "r", encoding="utf-8") as f:
            cached = json.load(f)
        coords = {int(k): (v[0], v[1]) for k, v in cached["coords"].items()}
        ways_data = cached["ways"]
        osm_stats = cached["stats"]
    else:
        print(f"[osm] Scanning {OSM_PBF.name} ...")
        way_handler = RailWayCollector()
        way_handler.apply_file(str(OSM_PBF), locations=False)

        node_handler = NodeCoordCollector(way_handler.needed_nodes)
        node_handler.apply_file(str(OSM_PBF), locations=False)
        coords = node_handler.coords
        ways_data = [
            [nids, is_b, is_t, mspd, is_srv]
            for (nids, is_b, is_t, mspd, is_srv) in way_handler.ways
            if sum(1 for nid in nids if nid in coords) >= 2
        ]
        osm_stats = {
            "valid_ways": len(ways_data),
            "switches": node_handler.switch_count,
            "stations": node_handler.station_count,
        }
        used_nids = {nid for w in ways_data for nid in w[0] if nid in coords}
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "coords": {str(nid): list(coords[nid]) for nid in used_nids},
                    "ways": ways_data,
                    "stats": osm_stats,
                },
                f,
            )

    # Build undirected rail adjacency graph inside bbox (penalize service/yard ways slightly
    # so mainline tracks are preferred while still allowing yard throat/crossover transitions)
    adj: Dict[int, List[Tuple[int, float, bool, Optional[float]]]] = {}
    mainline_nodes: set[int] = set()
    bridge_edges = 0
    for nids, is_bridge, is_tunnel, maxspeed, is_service in ways_data:
        masked = is_bridge or is_tunnel
        weight_mult = 2.5 if is_service else 1.0
        for u, v in zip(nids[:-1], nids[1:]):
            if u in coords and v in coords:
                lat1, lon1 = coords[u]
                lat2, lon2 = coords[v]
                d = haversine_m(lat1, lon1, lat2, lon2)
                if masked:
                    bridge_edges += 1
                if not is_service:
                    mainline_nodes.add(u)
                    mainline_nodes.add(v)
                adj.setdefault(u, []).append((v, d * weight_mult, masked, maxspeed))
                adj.setdefault(v, []).append((u, d * weight_mult, masked, maxspeed))

    osm_stats["rail_nodes"] = len(adj)
    osm_stats["bridge_edges"] = bridge_edges
    print(
        f"[osm] In-bbox rail ways={osm_stats['valid_ways']}, nodes={len(adj)}, "
        f"switches={osm_stats['switches']}, stations={osm_stats['stations']}, "
        f"bridge/tunnel edges={bridge_edges}"
    )

    # Snap each anchor station to nearest mainline OSM rail node
    snap_nodes = list(mainline_nodes) if mainline_nodes else list(adj.keys())
    all_lats = np.array([coords[nid][0] for nid in snap_nodes])
    all_lons = np.array([coords[nid][1] for nid in snap_nodes])

    def nearest_rail_node(lat: float, lon: float) -> int:
        dlat = (all_lats - lat) * 111_320.0
        dlon = (all_lons - lon) * 111_320.0 * math.cos(math.radians(lat))
        idx = int(np.argmin(dlat * dlat + dlon * dlon))
        return snap_nodes[idx]

    def dijkstra(src: int, dst: int) -> List[Tuple[int, bool, Optional[float]]]:
        pq: List[Tuple[float, int]] = [(0.0, src)]
        dist: Dict[int, float] = {src: 0.0}
        prev: Dict[int, Tuple[int, bool, Optional[float]]] = {}
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist.get(u, 1e18):
                continue
            if u == dst:
                break
            for v, w, masked, mspd in adj.get(u, []):
                nd = d + w
                if nd < dist.get(v, 1e18):
                    dist[v] = nd
                    prev[v] = (u, masked, mspd)
                    heapq.heappush(pq, (nd, v))
        if dst not in prev and src != dst:
            raise RuntimeError(f"OSM rail graph disconnected between nodes {src} and {dst}")
        path = []
        cur = dst
        while cur != src:
            u, masked, mspd = prev[cur]
            path.append((cur, masked, mspd))
            cur = u
        path.append((src, False, None))
        path.reverse()
        return path

    anchor_nodes = [nearest_rail_node(*station_coords[c]) for c in OSM_ANCHOR_CODES]
    full_polyline: List[Tuple[float, float, bool, Optional[float]]] = []
    for i in range(len(anchor_nodes) - 1):
        seg = dijkstra(anchor_nodes[i], anchor_nodes[i + 1])
        seg_dist = sum(
            haversine_m(coords[seg[k][0]][0], coords[seg[k][0]][1], coords[seg[k + 1][0]][0], coords[seg[k + 1][0]][1])
            for k in range(len(seg) - 1)
        )
        print(f"  [osm seg] {OSM_ANCHOR_CODES[i]} -> {OSM_ANCHOR_CODES[i+1]}: {seg_dist / 1000:.2f} km")
        start_idx = 0 if i == 0 else 1
        for nid, masked, mspd in seg[start_idx:]:
            lat, lon = coords[nid]
            full_polyline.append((lat, lon, masked, mspd))

    return full_polyline, osm_stats


def sample_dem_and_compute_gradients(
    polyline: List[Tuple[float, float, bool, Optional[float]]],
    step_m: float = 30.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Resamples the OSM centerline at `step_m` intervals, samples Copernicus DEM GLO-30
    (EGM2008), masks out OSM bridge/tunnel spans (+60 m portal buffer), linearly interpolates
    masked spans, smooths over 750 m, and differentiates dz/ds.
    Returns: (s_grid, lat_grid, lon_grid, elev_smooth, grade_grid)
    """
    # Cumulative distance along raw OSM vertices
    raw_s = [0.0]
    for i in range(1, len(polyline)):
        d = haversine_m(polyline[i - 1][0], polyline[i - 1][1], polyline[i][0], polyline[i][1])
        raw_s.append(raw_s[-1] + d)
    total_len = raw_s[-1]
    raw_s_arr = np.array(raw_s)
    raw_lat = np.array([p[0] for p in polyline])
    raw_lon = np.array([p[1] for p in polyline])
    raw_mask = np.array([1.0 if p[2] else 0.0 for p in polyline])

    num_samples = int(math.ceil(total_len / step_m)) + 1
    s_grid = np.linspace(0.0, total_len, num_samples)
    lat_grid = np.interp(s_grid, raw_s_arr, raw_lat)
    lon_grid = np.interp(s_grid, raw_s_arr, raw_lon)
    mask_grid = np.interp(s_grid, raw_s_arr, raw_mask) > 0.05

    # Expand bridge/tunnel mask by +/- 60 m (2 samples) to clear riverbanks/portals
    expanded_mask = mask_grid.copy()
    for shift in (-2, -1, 1, 2):
        expanded_mask |= np.roll(mask_grid, shift)
    expanded_mask[0] = False
    expanded_mask[-1] = False

    # Open all 4 Copernicus DEM GLO-30 COG tiles
    dem_datasets = {}
    for tif in sorted(DEM_DIR.glob("*.tif")):
        ds = rasterio.open(tif)
        dem_datasets[tif.name] = (ds, ds.bounds)

    elev = np.full(num_samples, np.nan, dtype=np.float64)
    for name, (ds, b) in dem_datasets.items():
        in_tile = (
            (lon_grid >= b.left)
            & (lon_grid <= b.right)
            & (lat_grid >= b.bottom)
            & (lat_grid <= b.top)
        )
        idxs = np.where(in_tile)[0]
        if len(idxs) == 0:
            continue
        pts = list(zip(lon_grid[idxs], lat_grid[idxs]))
        vals = np.array([v[0] for v in ds.sample(pts)], dtype=np.float64)
        elev[idxs] = vals

    for ds, _ in dem_datasets.values():
        ds.close()

    # Mask out bridges/tunnels and any NaN/nodata values
    valid = np.isfinite(elev) & (~expanded_mask) & (elev > -10.0) & (elev < 500.0)
    assert np.sum(valid) > 100, "Too few valid DEM elevation samples"
    elev_interp = np.interp(s_grid, s_grid[valid], elev[valid])

    # Smooth over ~750 m window (25 samples x 30 m = 750 m, Savitzky-Golay polyorder 2)
    win = 25 if len(elev_interp) >= 25 else (len(elev_interp) | 1)
    elev_smooth = savgol_filter(elev_interp, window_length=win, polyorder=2)
    ds_step = s_grid[1] - s_grid[0]
    grade = np.gradient(elev_smooth, ds_step)
    # Cap Gangetic plains mainline gradient to 1.5% (0.015)
    grade = np.clip(grade, -0.015, 0.015)

    print(
        f"[dem] Sampled {num_samples} pts across {total_len / 1000:.2f} km | "
        f"masked bridge/tunnel pts={int(np.sum(expanded_mask))} | "
        f"elev=[{elev_smooth.min():.1f}, {elev_smooth.max():.1f}] m | "
        f"max |grade|={np.max(np.abs(grade)):.5f}"
    )
    return s_grid, lat_grid, lon_grid, elev_smooth, grade


def project_stations_to_centerline(
    station_coords: Dict[str, Tuple[float, float]],
    s_grid: np.ndarray,
    lat_grid: np.ndarray,
    lon_grid: np.ndarray,
) -> List[dict]:
    """Projects all 30 real Chord stations onto the OSM centerline with strictly monotonic chainages."""
    stations = []
    prev_s = -1.0
    for idx, (code, name, _sub_ids, has_loop) in enumerate(CHORD_STATIONS_META):
        lat, lon = station_coords[code]
        assert (
            BBOX_LAT_MIN <= lat <= BBOX_LAT_MAX and BBOX_LON_MIN <= lon <= BBOX_LON_MAX
        ), f"Station {code} ({name}) coordinates ({lat}, {lon}) outside HWH-BWN bbox!"
        dlat = (lat_grid - lat) * 111_320.0
        dlon = (lon_grid - lon) * 111_320.0 * math.cos(math.radians(lat))
        best_i = int(np.argmin(dlat * dlat + dlon * dlon))
        ch = float(s_grid[best_i])
        if idx == 0:
            ch = 0.0
        elif idx == len(CHORD_STATIONS_META) - 1:
            ch = float(s_grid[-1])
        else:
            max_allowed = float(s_grid[-1]) - 200.0 * (len(CHORD_STATIONS_META) - 1 - idx)
            ch = max(prev_s + 200.0, min(ch, max_allowed))
        prev_s = ch
        stations.append(
            {
                "id": idx,
                "code": code,
                "name": name,
                "chainage_m": round(ch, 2),
                "lat": lat,
                "lon": lon,
                "has_overtaking_loop": has_loop,
            }
        )
    return stations


def mean_grade_in_range(
    s_grid: np.ndarray,
    grade_grid: np.ndarray,
    s0: float,
    s1: float,
    is_yard: bool,
    invert_sign: bool = False,
) -> float:
    lo, hi = min(s0, s1), max(s0, s1)
    mask = (s_grid >= lo) & (s_grid <= hi)
    if np.any(mask):
        g = float(np.mean(grade_grid[mask]))
    else:
        g = float(np.interp(0.5 * (lo + hi), s_grid, grade_grid))
    if invert_sign:
        g = -g
    if is_yard:
        g = max(-0.0025, min(0.0025, g))
    else:
        g = max(-0.015, min(0.015, g))
    return round(g, 6)


def build_directional_line(
    direction_name: str,
    corridor_len: float,
    stations: List[dict],
    s_grid: np.ndarray,
    grade_grid: np.ndarray,
    circuits: List[dict],
    links: List[Tuple[int, int]],
    facing_switches: List[dict],
    trailing_switches: List[dict],
    signals: List[dict],
    routes: List[dict],
) -> Tuple[int, Dict[int, float]]:
    """
    Constructs a complete directed mainline (UP or DOWN) with:
      - 1.0-1.5 km automatic/block circuits in mid-section
      - At each intermediate overtaking station (DKAE, KQU, MSAE, SKG):
        180 m Home approach, 50 m entry point TC, 750 m (3x250 m) Main + Loop CSR,
        50 m exit point TC, 120 m signal overlap + 60 m block overlap extension.
      - Full IRSEM MACLS / Automatic Block signals and routes.
    Returns (start_circuit_id, station_id -> directional_stop_chainage_m).
    """
    is_up = direction_name == "Up"
    dir_str = "Up" if is_up else "Down"
    pfx = "UP" if is_up else "DN"

    # Compute directional station chainages (0 -> corridor_len)
    dir_stations = []
    for st in stations:
        ch = st["chainage_m"] if is_up else (corridor_len - st["chainage_m"])
        dir_stations.append((ch, st))
    dir_stations.sort(key=lambda x: x[0])

    # Identify intermediate overtaking stations (exclude terminals HWH & BWN which are ends)
    overtake_stations = [
        (ch, st)
        for ch, st in dir_stations[1:-1]
        if st["has_overtaking_loop"]
    ]

    # Helper to add a circuit
    def add_tc(
        length_m: float,
        s_start: float,
        mps_kmh: float,
        kind: str,
        station_id: Optional[int],
        curve_deg: float = 0.0,
    ) -> int:
        cid = len(circuits)
        is_yard = station_id is not None or kind in ("Loop", "SwitchZone")
        # Map directional [s_start, s_start + length_m] back to HWH->BWN chainage for DEM lookup
        if is_up:
            dem_s0, dem_s1 = s_start, s_start + length_m
        else:
            dem_s0, dem_s1 = corridor_len - (s_start + length_m), corridor_len - s_start
        grade = mean_grade_in_range(
            s_grid, grade_grid, dem_s0, dem_s1, is_yard=is_yard, invert_sign=(not is_up)
        )
        circuits.append(
            {
                "length_m": round(length_m, 3),
                "grade": grade,
                "curve_deg": curve_deg,
                "mps_m_s": round(mps_kmh / 3.6, 4),
                "kind": kind,
                "chainage_start_m": round(s_start, 3),
                "direction": dir_str,
                "station_id": station_id,
            }
        )
        return cid

    def mainline_mps_kmh(s_mid: float) -> float:
        # Inner suburban approach HWH-DKAE (~0..15 km from HWH) is 110 km/h; DKAE-BWN is 130 km/h
        hwh_dist = s_mid if is_up else (corridor_len - s_mid)
        return 110.0 if hwh_dist < 15_500.0 else 130.0

    # Build ordered track structure along [0, corridor_len]
    # Reserve yard footprints around each overtaking station:
    # [st_ch - 605, st_ch - 425]: 180 m Home approach
    # [st_ch - 425, st_ch - 375]: 50 m entry point TC
    # [st_ch - 375, st_ch + 375]: 750 m (3x250 m) Main & Loop CSR (centered at st_ch!)
    # [st_ch + 375, st_ch + 425]: 50 m exit point TC
    # [st_ch + 425, st_ch + 545]: 120 m signal overlap
    # [st_ch + 545, st_ch + 605]: 60 m block overlap extension
    cursor_s = 0.0
    prev_tc: Optional[int] = None
    start_tc: Optional[int] = None

    # Track main-line sequence of (cid, s_start, length) for signal/route building
    main_chain: List[Tuple[int, float, float]] = []
    # Store yard descriptors for signal & route placement
    yards = []

    def append_midsection(target_s: float, station_hint: Optional[int] = None) -> List[int]:
        nonlocal cursor_s, prev_tc, start_tc
        added = []
        span = target_s - cursor_s
        if span <= 1.0:
            return added
        # Split into ~1,200 m segments (1.0 - 1.5 km range; terminal yards 250 m)
        seg_target = 1200.0
        n_segs = max(1, int(round(span / seg_target)))
        seg_len = span / n_segs
        for _ in range(n_segs):
            mps = mainline_mps_kmh(cursor_s + 0.5 * seg_len)
            cid = add_tc(seg_len, cursor_s, mps, "Main", station_hint)
            if start_tc is None:
                start_tc = cid
            if prev_tc is not None:
                links.append((prev_tc, cid))
            prev_tc = cid
            main_chain.append((cid, cursor_s, seg_len))
            added.append(cid)
            cursor_s += seg_len
        return added

    # Origin terminal staging (first 1,000 m as 4 x 250 m yard circuits)
    origin_st_id = dir_stations[0][1]["id"]
    for _ in range(4):
        cid = add_tc(250.0, cursor_s, mainline_mps_kmh(cursor_s), "Main", origin_st_id)
        if start_tc is None:
            start_tc = cid
        if prev_tc is not None:
            links.append((prev_tc, cid))
        prev_tc = cid
        main_chain.append((cid, cursor_s, 250.0))
        cursor_s += 250.0

    for st_ch, st in overtake_stations:
        yard_start = st_ch - 605.0
        append_midsection(yard_start)

        st_id = st["id"]
        mps = mainline_mps_kmh(st_ch)

        home_app = add_tc(180.0, cursor_s, mps, "OverlapZone", st_id)
        links.append((prev_tc, home_app))
        main_chain.append((home_app, cursor_s, 180.0))
        cursor_s += 180.0

        entry_pt = add_tc(50.0, cursor_s, mps, "SwitchZone", st_id)
        links.append((home_app, entry_pt))
        main_chain.append((entry_pt, cursor_s, 50.0))
        cursor_s += 50.0

        # 3 x 250 m Main CSR
        b_main = []
        for i in range(3):
            c = add_tc(250.0, cursor_s + i * 250.0, mps, "Main", st_id)
            b_main.append(c)
            main_chain.append((c, cursor_s + i * 250.0, 250.0))
        links.append((b_main[0], b_main[1]))
        links.append((b_main[1], b_main[2]))

        # 3 x 250 m Loop CSR (30 km/h)
        b_loop = []
        for i in range(3):
            curve = 2.0 if i in (0, 2) else 0.0
            c = add_tc(250.0, cursor_s + i * 250.0, 30.0, "Loop", st_id, curve_deg=curve)
            b_loop.append(c)
        links.append((b_loop[0], b_loop[1]))
        links.append((b_loop[1], b_loop[2]))
        cursor_s += 750.0

        # Facing switch
        f_sw_idx = len(facing_switches)
        facing_switches.append(
            {
                "from": entry_pt,
                "normal_to": b_main[0],
                "reverse_to": b_loop[0],
                "point_tc": entry_pt,
            }
        )

        # 50 m Exit point TC + trailing switch
        exit_pt = add_tc(50.0, cursor_s, mps, "SwitchZone", st_id)
        main_chain.append((exit_pt, cursor_s, 50.0))
        cursor_s += 50.0

        t_sw_idx = len(trailing_switches)
        trailing_switches.append(
            {
                "normal_from": b_main[2],
                "reverse_from": b_loop[2],
                "to": exit_pt,
                "point_tc": exit_pt,
            }
        )

        # 120 m signal overlap + 60 m block overlap extension
        sig_ov = add_tc(120.0, cursor_s, mps, "OverlapZone", st_id)
        links.append((exit_pt, sig_ov))
        main_chain.append((sig_ov, cursor_s, 120.0))
        cursor_s += 120.0

        blk_ov = add_tc(60.0, cursor_s, mps, "OverlapZone", st_id)
        links.append((sig_ov, blk_ov))
        main_chain.append((blk_ov, cursor_s, 60.0))
        cursor_s += 60.0

        prev_tc = blk_ov
        yards.append(
            {
                "station": st,
                "home_app": home_app,
                "entry_pt": entry_pt,
                "b_main": b_main,
                "b_loop": b_loop,
                "exit_pt": exit_pt,
                "sig_ov": sig_ov,
                "blk_ov": blk_ov,
                "f_sw_local": f_sw_idx,
                "t_sw_local": t_sw_idx,
            }
        )

    # Final mid-section up to destination terminal yard (last 1,000 m as 4 x 250 m)
    dest_st_id = dir_stations[-1][1]["id"]
    append_midsection(corridor_len - 1000.0)
    dest_yard_tcs = []
    for _ in range(4):
        cid = add_tc(250.0, cursor_s, mainline_mps_kmh(cursor_s), "Main", dest_st_id)
        links.append((prev_tc, cid))
        prev_tc = cid
        main_chain.append((cid, cursor_s, 250.0))
        dest_yard_tcs.append(cid)
        cursor_s += 250.0

    # --- Build Signals & Routes along this directed line ---
    # Note: switch IDs in snapshot.rs are assigned all facing_switches first, then trailing_switches.
    # We'll patch trailing switch IDs after both UP and DOWN lines are built (using sentinel markers).
    def add_signal(
        name: str,
        sig_type: str,
        block_sys: str,
        circuit_id: int,
        offset_m: float,
        is_div: bool,
        next_sig: Optional[int],
    ) -> int:
        sid = len(signals)
        signals.append(
            {
                "id": sid,
                "name": name,
                "signal_type": sig_type,
                "block_system": block_sys,
                "circuit_id": circuit_id,
                "offset_m": offset_m,
                "dir": "Forward",
                "is_diverging_capable": is_div,
                "next_signal_straight": next_sig,
            }
        )
        return sid

    def add_route(
        name: str,
        entry_sig: int,
        exit_sig: Optional[int],
        app_tc: Optional[int],
        app_berth: List[int],
        path_tcs: List[int],
        sig_ov: List[int],
        blk_ov: List[int],
        req_pts: List[Tuple[int, str]],
        flank_pts: List[Tuple[int, str]],
        is_div: bool,
    ) -> int:
        assert len(path_tcs) > 0, f"Route {name} has empty path_circuits!"
        rid = len(routes)
        routes.append(
            {
                "id": rid,
                "name": name,
                "entry_signal": entry_sig,
                "exit_signal": exit_sig,
                "approach_circuit": app_tc,
                "approach_locking_circuits": app_berth,
                "path_circuits": path_tcs,
                "signal_overlap_circuits": sig_ov,
                "block_overlap_circuits": blk_ov,
                "required_points": req_pts,
                "flank_points": flank_pts,
                "is_diverging": is_div,
                "single_line_section": None,
            }
        )
        return rid

    # Index main_chain positions by circuit_id
    pos_in_main = {cid: i for i, (cid, _, _) in enumerate(main_chain)}

    # Place AutomaticStop signals every 2 mid-section circuits (~2.4 km) between yards,
    # plus full Station Distant / Home / Main Starter / Loop Starter / Adv Starter at every yard!
    # First create origin Starter at end of origin yard (circuit index 4)
    yard_by_home_pos = {pos_in_main[y["home_app"]]: y for y in yards}
    dest_home_pos = pos_in_main[dest_yard_tcs[0]]

    # Build ordered list of block-boundary stop signals along main_chain
    # Origin Starter at index 4 -> intermediate AutomaticStop every 2 circuits -> Yard Home ->
    # Yard Main/Loop Starter -> Yard Adv Starter -> ... -> Dest Home
    stop_cursor_pos = 4
    origin_starter = add_signal(
        f"{pfx} {dir_stations[0][1]['code']} Starter",
        "Starter",
        "AutomaticBlock",
        main_chain[4][0],
        0.0,
        False,
        None,
    )
    prev_stop_sig = origin_starter
    prev_stop_pos = 4

    for y in yards:
        home_pos = pos_in_main[y["home_app"]]
        # Place intermediate AutomaticStop signals every 2 circuits (~2.4 km) up to home_pos
        p = prev_stop_pos + 2
        while p < home_pos - 1:
            auto_sig = add_signal(
                f"{pfx} Auto-{p}",
                "AutomaticStop",
                "AutomaticBlock",
                main_chain[p][0],
                0.0,
                False,
                None,
            )
            signals[prev_stop_sig]["next_signal_straight"] = auto_sig
            path_tcs = [main_chain[k][0] for k in range(prev_stop_pos, p)]
            ov_tcs = [main_chain[p][0]]  # ~1,200 m >= 120 m
            app_start = max(0, prev_stop_pos - 2)
            app_berth = [main_chain[k][0] for k in range(app_start, prev_stop_pos)]
            add_route(
                f"{pfx} Auto {prev_stop_pos}->{p}",
                prev_stop_sig,
                auto_sig,
                main_chain[prev_stop_pos - 1][0],
                app_berth,
                path_tcs,
                ov_tcs,
                [main_chain[p][0]] if signals[prev_stop_sig]["signal_type"] == "AdvancedStarter" else [],
                [],
                [],
                False,
            )
            prev_stop_sig = auto_sig
            prev_stop_pos = p
            p += 2

        # Station Distant (1 circuit ~1,200 m in rear of Home) + Home + Main/Loop Starters + Adv Starter
        st_code = y["station"]["code"]
        dist_pos = max(0, home_pos - 1)
        home_sig = add_signal(
            f"{pfx} {st_code} Home",
            "Home",
            "AbsoluteBlockMacls",
            y["home_app"],
            0.0,
            True,
            None,
        )
        add_signal(
            f"{pfx} {st_code} Distant",
            "Distant",
            "AbsoluteBlockMacls",
            main_chain[dist_pos][0],
            0.0,
            False,
            home_sig,
        )
        # Connect previous stop signal -> Home
        signals[prev_stop_sig]["next_signal_straight"] = home_sig
        path_to_home = [main_chain[k][0] for k in range(prev_stop_pos, home_pos)]
        app_start = max(0, prev_stop_pos - 2)
        app_berth = [main_chain[k][0] for k in range(app_start, prev_stop_pos)]
        add_route(
            f"{pfx} Approach -> {st_code} Home",
            prev_stop_sig,
            home_sig,
            main_chain[prev_stop_pos - 1][0],
            app_berth,
            path_to_home,
            [y["home_app"]],  # 180 m >= 120 m
            [y["home_app"]],  # 180 m >= 180 m
            [],
            [],
            False,
        )

        main_st_sig = add_signal(
            f"{pfx} {st_code} Main Starter",
            "Starter",
            "AbsoluteBlockMacls",
            y["b_main"][2],
            250.0,
            False,
            None,
        )
        loop_st_sig = add_signal(
            f"{pfx} {st_code} Loop Starter",
            "Starter",
            "AbsoluteBlockMacls",
            y["b_loop"][2],
            250.0,
            True,
            None,
        )
        adv_pos = pos_in_main[y["blk_ov"]] + 1
        adv_sig = add_signal(
            f"{pfx} {st_code} Adv Starter",
            "AdvancedStarter",
            "AbsoluteBlockMacls",
            main_chain[adv_pos][0],
            0.0,
            False,
            None,
        )
        signals[home_sig]["next_signal_straight"] = main_st_sig
        signals[main_st_sig]["next_signal_straight"] = adv_sig
        signals[loop_st_sig]["next_signal_straight"] = adv_sig

        # Sentinel negative encoding for trailing switch index: -1 - t_sw_local (patched later!)
        f_sw = y["f_sw_local"]
        t_sw_sentinel = -1 - y["t_sw_local"]

        home_berth = [main_chain[k][0] for k in range(max(0, home_pos - 2), home_pos)]
        add_route(
            f"{pfx} {st_code} Home -> Main",
            home_sig,
            main_st_sig,
            main_chain[home_pos - 1][0],
            home_berth,
            [y["home_app"], y["entry_pt"]] + y["b_main"],
            [y["exit_pt"], y["sig_ov"]],  # 50 + 120 = 170 m >= 120 m
            [],
            [(f_sw, "Normal")],
            [(t_sw_sentinel, "Normal")],
            False,
        )
        add_route(
            f"{pfx} {st_code} Home -> Loop",
            home_sig,
            loop_st_sig,
            main_chain[home_pos - 1][0],
            home_berth,
            [y["home_app"], y["entry_pt"]] + y["b_loop"],
            [y["exit_pt"], y["sig_ov"]],
            [],
            [(f_sw, "Reverse")],
            [(t_sw_sentinel, "Reverse")],
            True,
        )
        add_route(
            f"{pfx} {st_code} Main -> Adv",
            main_st_sig,
            adv_sig,
            y["b_main"][2],
            y["b_main"],
            [y["exit_pt"], y["sig_ov"], y["blk_ov"]],
            [main_chain[adv_pos][0]],  # ~1,200 m >= 120 m
            [main_chain[adv_pos][0]],  # ~1,200 m >= 180 m
            [(t_sw_sentinel, "Normal")],
            [],
            False,
        )
        add_route(
            f"{pfx} {st_code} Loop -> Adv",
            loop_st_sig,
            adv_sig,
            y["b_loop"][2],
            y["b_loop"],
            [y["exit_pt"], y["sig_ov"], y["blk_ov"]],
            [main_chain[adv_pos][0]],
            [main_chain[adv_pos][0]],
            [(t_sw_sentinel, "Reverse")],
            [],
            True,
        )

        prev_stop_sig = adv_sig
        prev_stop_pos = adv_pos

    # Final AutomaticStop signals up to Destination Home
    p = prev_stop_pos + 2
    while p < dest_home_pos - 1:
        auto_sig = add_signal(
            f"{pfx} Auto-{p}",
            "AutomaticStop",
            "AutomaticBlock",
            main_chain[p][0],
            0.0,
            False,
            None,
        )
        signals[prev_stop_sig]["next_signal_straight"] = auto_sig
        path_tcs = [main_chain[k][0] for k in range(prev_stop_pos, p)]
        ov_tcs = [main_chain[p][0]]
        app_berth = [main_chain[k][0] for k in range(max(0, prev_stop_pos - 2), prev_stop_pos)]
        add_route(
            f"{pfx} Auto {prev_stop_pos}->{p}",
            prev_stop_sig,
            auto_sig,
            main_chain[prev_stop_pos - 1][0],
            app_berth,
            path_tcs,
            ov_tcs,
            [main_chain[p][0]] if signals[prev_stop_sig]["signal_type"] == "AdvancedStarter" else [],
            [],
            [],
            False,
        )
        prev_stop_sig = auto_sig
        prev_stop_pos = p
        p += 2

    dest_home_sig = add_signal(
        f"{pfx} {dir_stations[-1][1]['code']} Home",
        "Home",
        "AbsoluteBlockMacls",
        dest_yard_tcs[0],
        0.0,
        False,
        None,
    )
    signals[prev_stop_sig]["next_signal_straight"] = dest_home_sig
    app_berth = [main_chain[k][0] for k in range(max(0, prev_stop_pos - 2), prev_stop_pos)]
    add_route(
        f"{pfx} Approach -> {dir_stations[-1][1]['code']} Home",
        prev_stop_sig,
        dest_home_sig,
        main_chain[prev_stop_pos - 1][0],
        app_berth,
        [main_chain[k][0] for k in range(prev_stop_pos, dest_home_pos)],
        [dest_yard_tcs[0]],  # 250 m >= 120 m
        [dest_yard_tcs[0]],  # 250 m >= 180 m
        [],
        [],
        False,
    )
    add_route(
        f"{pfx} {dir_stations[-1][1]['code']} Home -> Platform",
        dest_home_sig,
        None,
        main_chain[dest_home_pos - 1][0],
        [main_chain[k][0] for k in range(max(0, dest_home_pos - 2), dest_home_pos)],
        dest_yard_tcs,
        [],
        [],
        [],
        [],
        False,
    )

    dir_station_ch = {st["id"]: round(ch, 2) for ch, st in dir_stations}
    return start_tc, dir_station_ch


def parse_gtfs_time_s(tstr: str) -> Optional[float]:
    if not tstr or ":" not in tstr:
        return None
    parts = tstr.strip().split(":")
    if len(parts) != 3:
        return None
    return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])


def classify_national_service(route_name: str, train_no: str) -> Tuple[str, str]:
    up = route_name.upper()
    if "VANDE BHARAT" in up or "VANDE" in up:
        return "VandeBharat16Car", "Premium"
    if any(k in up for k in ("RAJDHANI", "SHATABDI", "DURONTO", "TEJAS")):
        return "Wap7Lhb24", "Premium"
    if any(k in up for k in ("LOCAL", "EMU", "MEMU", "PASSENGER")) or train_no.startswith(("36", "37", "38")):
        return "Emu12Car", "SuburbanEmu"
    return "Wap7Lhb24", "Express"


def extract_gtfs_timetable(
    stations: List[dict],
    corridor_len: float,
) -> Tuple[List[dict], Dict[str, int]]:
    """
    Extracts and deduplicates a 24-hour weekday (Wednesday) timetable from
    both `indian-railways.zip` (national) and `kolkata-suburban-rail.zip` (suburban).
    """
    code_to_st = {s["code"]: s for s in stations}
    sub_id_to_st = {}
    for code, _name, sub_ids, _has_loop in CHORD_STATIONS_META:
        for sid in sub_ids:
            sub_id_to_st[sid] = code_to_st[code]

    services: List[dict] = []
    seen_train_nos: set[str] = set()
    stats = {
        "suburban_total_trips": 0,
        "suburban_kept": 0,
        "national_total_trips": 0,
        "national_kept": 0,
    }

    # 1. Kolkata Suburban EMU locals (Bally-Saktigarh Chord & any trip calling at >=2 Chord stations)
    with zipfile.ZipFile(GTFS_SUBURBAN) as z:
        trips = {
            r["trip_id"]: r
            for r in csv.DictReader(io.TextIOWrapper(z.open("trips.txt"), encoding="utf-8-sig"))
        }
        stats["suburban_total_trips"] = len(trips)
        by_trip: Dict[str, List[Tuple[int, dict, float, float]]] = {}
        for r in csv.DictReader(io.TextIOWrapper(z.open("stop_times.txt"), encoding="utf-8-sig")):
            tid = r["trip_id"]
            if trips[tid]["route_id"] != "rail-howrah_bally_saktigarh":
                continue
            st = sub_id_to_st.get(r["stop_id"])
            if st is None:
                continue
            arr = parse_gtfs_time_s(r["arrival_time"])
            dep = parse_gtfs_time_s(r["departure_time"])
            if arr is None or dep is None:
                continue
            by_trip.setdefault(tid, []).append((int(r["stop_sequence"]), st, arr, dep))

        for tid, raw_stops in sorted(by_trip.items()):
            raw_stops.sort(key=lambda x: x[0])
            if len(raw_stops) < 2:
                continue
            # Extract numeric train number from trip_id like "...-36811-0"
            m = re.search(r"-(\d{5})-", tid)
            train_no = m.group(1) if m else tid
            if train_no in seen_train_nos:
                continue

            ch_first = raw_stops[0][1]["chainage_m"]
            ch_last = raw_stops[-1][1]["chainage_m"]
            if abs(ch_last - ch_first) < 500.0:
                continue
            direction = "Up" if ch_last > ch_first else "Down"

            built_stops = []
            prev_ch = -1e9
            prev_dep = -1.0
            valid = True
            for _seq, st, arr, dep in raw_stops:
                dir_ch = st["chainage_m"] if direction == "Up" else (corridor_len - st["chainage_m"])
                if dir_ch <= prev_ch + 1.0:
                    continue
                if dep < arr:
                    dep = arr
                if prev_dep >= 0.0 and arr < prev_dep:
                    valid = False
                    break
                dwell = max(30.0, dep - arr)
                built_stops.append(
                    {
                        "station_id": st["id"],
                        "station_code": st["code"],
                        "chainage_m": round(dir_ch, 2),
                        "sch_arrival_s": float(arr),
                        "sch_departure_s": float(dep),
                        "dwell_s": float(dwell),
                    }
                )
                prev_ch = dir_ch
                prev_dep = dep

            if not valid or len(built_stops) < 2:
                continue
            origin_s = built_stops[0]["sch_departure_s"]
            if not (0.0 <= origin_s < 86_400.0):
                continue

            seen_train_nos.add(train_no)
            stats["suburban_kept"] += 1
            services.append(
                {
                    "train_no": train_no,
                    "name": f"Kolkata Chord EMU {train_no}",
                    "source": "suburban",
                    "direction": direction,
                    "consist_kind": "Emu12Car",
                    "priority": "SuburbanEmu",
                    "origin_spawn_s": origin_s,
                    "stops": built_stops,
                }
            )

    # 2. National Indian Railways trains (Wednesday weekday active, Chord line only)
    with zipfile.ZipFile(GTFS_NATIONAL) as z:
        cal = {
            r["service_id"]: r
            for r in csv.DictReader(io.TextIOWrapper(z.open("calendar.txt"), encoding="utf-8-sig"))
        }
        routes_map = {
            r["route_id"]: r
            for r in csv.DictReader(io.TextIOWrapper(z.open("routes.txt"), encoding="utf-8-sig"))
        }
        trips = {
            r["trip_id"]: r
            for r in csv.DictReader(io.TextIOWrapper(z.open("trips.txt"), encoding="utf-8-sig"))
        }
        stats["national_total_trips"] = len(trips)

        # Single pass over stop_times.txt to track both Chord stops and Main-line-only stops
        chord_by_trip: Dict[str, List[Tuple[int, dict, float, float]]] = {}
        main_line_trips: set[str] = set()
        for r in csv.DictReader(io.TextIOWrapper(z.open("stop_times.txt"), encoding="utf-8-sig")):
            tid = r["trip_id"]
            sid = r["stop_id"]
            if sid in MAIN_LINE_ONLY_CODES:
                main_line_trips.add(tid)
                continue
            st = code_to_st.get(sid)
            if st is None:
                continue
            arr = parse_gtfs_time_s(r["arrival_time"])
            dep = parse_gtfs_time_s(r["departure_time"])
            if arr is None or dep is None:
                continue
            chord_by_trip.setdefault(tid, []).append((int(r["stop_sequence"]), st, arr, dep))

        for tid, raw_stops in sorted(chord_by_trip.items()):
            if tid in main_line_trips:
                continue
            tinfo = trips[tid]
            if cal.get(tinfo["service_id"], {}).get("wednesday") != "1":
                continue
            train_no = tid.strip()
            if train_no in seen_train_nos:
                continue
            raw_stops.sort(key=lambda x: x[0])
            if len(raw_stops) < 2:
                continue

            ch_first = raw_stops[0][1]["chainage_m"]
            ch_last = raw_stops[-1][1]["chainage_m"]
            if abs(ch_last - ch_first) < 5_000.0:
                continue
            direction = "Up" if ch_last > ch_first else "Down"

            # Normalize day-offset (>86400 s for multi-day national trains) into [0, 86400)
            base_day_offset = math.floor(raw_stops[0][3] / 86_400.0) * 86_400.0

            built_stops = []
            prev_ch = -1e9
            prev_dep = -1.0
            valid = True
            for _seq, st, arr, dep in raw_stops:
                arr_n = arr - base_day_offset
                dep_n = dep - base_day_offset
                if dep_n < arr_n:
                    dep_n = arr_n
                dir_ch = st["chainage_m"] if direction == "Up" else (corridor_len - st["chainage_m"])
                if dir_ch <= prev_ch + 1.0:
                    valid = False
                    break
                if prev_dep >= 0.0 and arr_n < prev_dep:
                    valid = False
                    break
                dwell = max(60.0, dep_n - arr_n)
                built_stops.append(
                    {
                        "station_id": st["id"],
                        "station_code": st["code"],
                        "chainage_m": round(dir_ch, 2),
                        "sch_arrival_s": float(arr_n),
                        "sch_departure_s": float(dep_n),
                        "dwell_s": float(dwell),
                    }
                )
                prev_ch = dir_ch
                prev_dep = dep_n

            if not valid or len(built_stops) < 2:
                continue
            sch_rt = built_stops[-1]["sch_arrival_s"] - built_stops[0]["sch_departure_s"]
            # Sanity filter out malformed GTFS entries with impossible speeds (>160 km/h or <15 km/h)
            span_m = built_stops[-1]["chainage_m"] - built_stops[0]["chainage_m"]
            if sch_rt <= 60.0 or (span_m / sch_rt) > (150.0 / 3.6) or (span_m / sch_rt) < (15.0 / 3.6):
                continue

            rname = routes_map[tinfo["route_id"]].get("route_long_name", train_no)
            consist_kind, priority = classify_national_service(rname, train_no)
            origin_s = built_stops[0]["sch_departure_s"]
            if not (0.0 <= origin_s < 86_400.0):
                continue

            seen_train_nos.add(train_no)
            source = "suburban" if consist_kind == "Emu12Car" else "national"
            if source == "suburban":
                stats["suburban_kept"] += 1
            else:
                stats["national_kept"] += 1

            services.append(
                {
                    "train_no": train_no,
                    "name": rname,
                    "source": source,
                    "direction": direction,
                    "consist_kind": consist_kind,
                    "priority": priority,
                    "origin_spawn_s": origin_s,
                    "stops": built_stops,
                }
            )

    services.sort(key=lambda s: (s["origin_spawn_s"], s["train_no"]))
    return services, stats


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    station_coords = load_gtfs_station_coords()

    polyline, osm_stats = extract_osm_centerline(station_coords)
    s_grid, lat_grid, lon_grid, _elev, grade_grid = sample_dem_and_compute_gradients(polyline)
    corridor_len = round(float(s_grid[-1]), 2)
    stations = project_stations_to_centerline(station_coords, s_grid, lat_grid, lon_grid)

    circuits: List[dict] = []
    links: List[Tuple[int, int]] = []
    facing_switches: List[dict] = []
    trailing_switches: List[dict] = []
    signals: List[dict] = []
    routes: List[dict] = []

    up_start, _ = build_directional_line(
        "Up",
        corridor_len,
        stations,
        s_grid,
        grade_grid,
        circuits,
        links,
        facing_switches,
        trailing_switches,
        signals,
        routes,
    )
    down_start, _ = build_directional_line(
        "Down",
        corridor_len,
        stations,
        s_grid,
        grade_grid,
        circuits,
        links,
        facing_switches,
        trailing_switches,
        signals,
        routes,
    )

    # Patch trailing switch sentinel indices (-1 - t_local -> num_facing + t_local)
    num_facing = len(facing_switches)
    for r in routes:
        r["required_points"] = [
            (num_facing + (-1 - sw) if sw < 0 else sw, pos) for sw, pos in r["required_points"]
        ]
        r["flank_points"] = [
            (num_facing + (-1 - sw) if sw < 0 else sw, pos) for sw, pos in r["flank_points"]
        ]

    timetable, gtfs_stats = extract_gtfs_timetable(stations, corridor_len)

    # Downsample real OSM centerline to ~600 points [lat, lon, chainage_m] for Geographic Map View
    stride = max(1, len(s_grid) // 600)
    centerline = [
        [round(float(lat_grid[i]), 6), round(float(lon_grid[i]), 6), round(float(s_grid[i]), 1)]
        for i in range(0, len(s_grid), stride)
    ]
    if centerline[-1][2] < corridor_len - 1.0:
        centerline.append(
            [round(float(lat_grid[-1]), 6), round(float(lon_grid[-1]), 6), round(corridor_len, 1)]
        )

    snapshot = {
        "schema_version": 1,
        "name": "Howrah-Barddhaman Chord (Eastern Railway)",
        "corridor_length_m": corridor_len,
        "centerline": centerline,
        "stations": stations,
        "circuits": circuits,
        "links": links,
        "facing_switches": facing_switches,
        "trailing_switches": trailing_switches,
        "up_start_circuit": up_start,
        "down_start_circuit": down_start,
        "signals": signals,
        "routes": routes,
        "single_line_sections": [],
        "timetable": timetable,
    }

    out_json = OUT_DIR / "hwh_bwn_chord.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(snapshot, f, indent=2)

    print(
        f"\n[build_corridor] Wrote {out_json} ({out_json.stat().st_size / 1024:.1f} KiB)\n"
        f"  Corridor length : {corridor_len / 1000:.2f} km\n"
        f"  Stations        : {len(stations)}\n"
        f"  Track circuits  : {len(circuits)} ({len(facing_switches)} facing, {len(trailing_switches)} trailing switches)\n"
        f"  Signals / Routes: {len(signals)} signals, {len(routes)} routes\n"
        f"  GTFS timetable  : {len(timetable)} trains "
        f"(national={gtfs_stats['national_kept']} / {gtfs_stats['national_total_trips']}, "
        f"suburban={gtfs_stats['suburban_kept']} / {gtfs_stats['suburban_total_trips']})"
    )


if __name__ == "__main__":
    main()
