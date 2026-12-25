#!/usr/bin/env python3
"""
Phase 5 Real-Data Multi-Corridor ETL Pipeline for Eastern Railway Howrah Division.

Stitches 3 real corridors from already-cached OSM (.osm.pbf / cache), Copernicus DEM GLO-30,
and reclaimchennai/India_GTFS (national + Kolkata suburban):
  1. HWH-BWN Chord Line (~95.1 km, Double Line, Electrified)
  2. HWH-BDC-BWN Main Line (~107 km, Double Line, Electrified, converging with Chord at SKG)
  3. SHE-TAK Tarakeswar Branch (~35 km, Single-Line Crossing Branch with SingleLineSection locks)

Outputs:
  - data/corridors/howrah_division.json (schema_version = 1)
"""

from __future__ import annotations

import csv
import heapq
import io
import json
import math
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from build_corridor import (
    BBOX_LAT_MAX,
    BBOX_LAT_MIN,
    BBOX_LON_MAX,
    BBOX_LON_MIN,
    CHORD_STATIONS_META,
    GTFS_NATIONAL,
    GTFS_SUBURBAN,
    OUT_DIR,
    RAW_DIR,
    haversine_m,
    load_gtfs_station_coords,
    mean_grade_in_range,
    sample_dem_and_compute_gradients,
)

# --- Real Main Line Stations (HWH -> BDC -> MYM -> SKG -> BWN) ---
# (code, name, suburban_stop_ids, has_loop)
MAIN_STATIONS_META = [
    ("HWH", "Howrah Jn", ["rail_howrah"], True),
    ("LLH", "Liluah", ["rail_liluah"], False),
    ("BEQ", "Belur", ["rail_belur"], False),
    ("BLY", "Bally", ["rail_bally", "rail_bally_2"], False),
    ("UPA", "Uttarpara", ["rail_uttarpara"], False),
    ("HMZ", "Hind Motor", ["rail_hind_motor"], False),
    ("KOG", "Konnagar", ["rail_konnagar"], False),
    ("RIS", "Rishra", ["rail_rishra"], False),
    ("SRP", "Serampore", ["rail_shrirampur"], False),
    ("SHE", "Sheoraphuli Jn", ["rail_seoraphuli"], True),
    ("BBAE", "Baidyabati", ["rail_baidyabati"], False),
    ("BHR", "Bhadreshwar", ["rail_bhadreswar"], False),
    ("MUU", "Mankundu", ["rail_mankundu"], False),
    ("CGR", "Chandannagar", ["rail_chandan_nagar"], False),
    ("CNS", "Chuchura", ["rail_chuchura"], False),
    ("HGY", "Hooghly", ["rail_hooghly"], False),
    ("BDC", "Bandel Jn", ["rail_bandel"], True),
    ("ADST", "Adi Saptagram", ["rail_adi_saptagram"], False),
    ("MUG", "Magra", ["rail_magra"], False),
    ("TLO", "Talandu", ["rail_talandu"], False),
    ("KHN", "Khanyan", ["rail_khanyan"], False),
    ("PDA", "Pundooah", ["rail_pundooah"], False),
    ("SLG", "Simlagarh", ["rail_simlagarh"], False),
    ("BCGM", "Bainchigram", ["rail_bainchigram"], False),
    ("BOI", "Bainchi", ["rail_bainchi"], False),
    ("DBP", "Debipur", ["rail_debipur"], False),
    ("BGF", "Bagila", ["rail_bagila"], False),
    ("MYM", "Memari", ["rail_memari"], True),
    ("NMF", "Nimo", ["rail_nimo"], False),
    ("RSLR", "Rasulpur", ["rail_rasulpur"], False),
    ("PLT", "Palsit", ["rail_palsit"], False),
    ("SKG", "Saktigarh", ["rail_saktigarh"], True),
    ("GRP", "Gangpur", ["rail_gangpur"], False),
    ("BWN", "Barddhaman Jn", ["rail_barddhaman"], True),
]

# --- Real Tarakeswar Branch Stations (SHE -> SIU -> HPL -> TAK) ---
TARAKESWAR_STATIONS_META = [
    ("SHE", "Sheoraphuli Jn", ["rail_seoraphuli"], True),
    ("DRA", "Diara", ["rail_diara"], False),
    ("NSB", "Nasibpur", ["rail_nasibpur"], False),
    ("SIU", "Singur", ["rail_singur"], True),
    ("KQU_T", "Kamarkundu (TAK)", ["rail_kamarkundu"], False),
    ("NKL", "Nalikul", ["rail_nalikul"], False),
    ("MLY", "Maliya", ["rail_maliya"], False),
    ("HPL", "Haripal", ["rail_haripal"], True),
    ("KKAE", "Kaikala", ["rail_kaikala"], False),
    ("BHAW", "Bahirkhanda", ["rail_bahirkhanda"], False),
    ("LOK", "Loknath", ["rail_loknath"], False),
    ("TAK", "Tarakeswar", ["rail_tarakeshwar"], True),
]

CHORD_ONLY_CODES = {
    "DKAE", "GBRA", "JOX", "BPAE", "BRPA", "MBE", "BLAE", "MDSE",
    "CDAE", "PBZ", "BMAE", "DNHL", "SHBC", "HIH", "GRAE", "JPQ",
    "JRAE", "NBAE", "MSAE", "CHC", "PRAE",
}
MAIN_ONLY_CODES = {
    "UPA", "HMZ", "KOG", "RIS", "SRP", "SHE", "BBAE", "BHR", "MUU",
    "CGR", "CNS", "HGY", "BDC", "ADST", "MUG", "TLO", "KHN", "PDA",
    "SLG", "BCGM", "BOI", "DBP", "BGF", "MYM", "NMF", "RSLR", "PLT",
}
TAK_ONLY_CODES = {"DRA", "NSB", "SIU", "NKL", "MLY", "HPL", "KKAE", "BHAW", "LOK", "TAK"}


def load_all_gtfs_coords() -> Dict[str, Tuple[float, float]]:
    """Loads in-bbox station (lat, lon) from both national and Kolkata suburban GTFS zips."""
    raw_nat = load_gtfs_station_coords()
    coords: Dict[str, Tuple[float, float]] = {
        k: v
        for k, v in raw_nat.items()
        if BBOX_LAT_MIN <= v[0] <= BBOX_LAT_MAX and BBOX_LON_MIN <= v[1] <= BBOX_LON_MAX
    }
    sub_by_id: Dict[str, Tuple[float, float]] = {}
    with zipfile.ZipFile(GTFS_SUBURBAN) as z:
        for r in csv.DictReader(io.TextIOWrapper(z.open("stops.txt"), encoding="utf-8-sig")):
            if r.get("stop_lat") and r.get("stop_lon"):
                lat, lon = float(r["stop_lat"]), float(r["stop_lon"])
                if BBOX_LAT_MIN <= lat <= BBOX_LAT_MAX and BBOX_LON_MIN <= lon <= BBOX_LON_MAX:
                    sub_by_id[r["stop_id"].strip()] = (lat, lon)

    # Fill any station codes missing from in-bbox national GTFS using suburban GTFS
    for meta_list in (CHORD_STATIONS_META, MAIN_STATIONS_META, TARAKESWAR_STATIONS_META):
        for code, _name, sub_ids, _hl in meta_list:
            if code not in coords:
                for sid in sub_ids:
                    if sid in sub_by_id:
                        coords[code] = sub_by_id[sid]
                        break
    return coords


def load_osm_graph():
    """Loads cached in-bbox OSM rail graph (reused from Phase 2 extraction)."""
    cache_file = RAW_DIR / "hwh_bwn_osm_cache.json"
    assert cache_file.exists(), f"Missing OSM cache: {cache_file}"
    with open(cache_file, "r", encoding="utf-8") as f:
        cached = json.load(f)
    coords = {int(k): (v[0], v[1]) for k, v in cached["coords"].items()}
    ways_data = cached["ways"]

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
    return coords, adj, snap_nodes, all_lats, all_lons


def extract_corridor_polyline(
    anchor_codes: List[str],
    station_coords: Dict[str, Tuple[float, float]],
    osm_data,
) -> List[Tuple[float, float, bool, Optional[float]]]:
    coords, adj, snap_nodes, all_lats, all_lons = osm_data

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
            raise RuntimeError(f"OSM rail graph disconnected between {src} and {dst}")
        path = []
        cur = dst
        while cur != src:
            u, masked, mspd = prev[cur]
            path.append((cur, masked, mspd))
            cur = u
        path.append((src, False, None))
        path.reverse()
        return path

    anchor_nodes = [nearest_rail_node(*station_coords[c]) for c in anchor_codes]
    full_poly: List[Tuple[float, float, bool, Optional[float]]] = []
    for i in range(len(anchor_nodes) - 1):
        seg = dijkstra(anchor_nodes[i], anchor_nodes[i + 1])
        start_idx = 0 if i == 0 else 1
        for nid, masked, mspd in seg[start_idx:]:
            lat, lon = coords[nid]
            full_poly.append((lat, lon, masked, mspd))
    return full_poly


def project_corridor_stations(
    stations_meta: List[Tuple[str, str, List[str], bool]],
    station_coords: Dict[str, Tuple[float, float]],
    s_grid: np.ndarray,
    lat_grid: np.ndarray,
    lon_grid: np.ndarray,
) -> List[dict]:
    out = []
    prev_s = -1.0
    for idx, (code, name, sub_ids, has_loop) in enumerate(stations_meta):
        lat, lon = station_coords[code]
        assert BBOX_LAT_MIN <= lat <= BBOX_LAT_MAX and BBOX_LON_MIN <= lon <= BBOX_LON_MAX, (
            f"Station {code} ({lat}, {lon}) outside bbox"
        )
        dlat = (lat_grid - lat) * 111_320.0
        dlon = (lon_grid - lon) * 111_320.0 * math.cos(math.radians(lat))
        best_i = int(np.argmin(dlat * dlat + dlon * dlon))
        ch = float(s_grid[best_i])
        if idx == 0:
            ch = 0.0
        elif idx == len(stations_meta) - 1:
            ch = float(s_grid[-1])
        else:
            max_allowed = float(s_grid[-1]) - 150.0 * (len(stations_meta) - 1 - idx)
            ch = max(prev_s + 150.0, min(ch, max_allowed))
        prev_s = ch
        out.append(
            {
                "code": code,
                "name": name,
                "sub_ids": sub_ids,
                "chainage_m": round(ch, 2),
                "lat": lat,
                "lon": lon,
                "has_overtaking_loop": has_loop,
            }
        )
    return out


class DivisionBuilder:
    """Constructs the unified multi-corridor TrackGraph + EI InterlockingState snapshot."""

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
        self.terminal_platforms: Dict[str, List[int]] = {"HWH": [], "BWN": []}

    def register_station(self, st: dict) -> int:
        code = st["code"]
        if code in self.station_id_by_code:
            return self.station_id_by_code[code]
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

    def add_tc(
        self,
        length_m: float,
        grade: float,
        mps_kmh: float,
        kind: str,
        chainage_start_m: float,
        direction: str,
        station_id: Optional[int],
        section_id: str,
        curve_deg: float = 0.0,
    ) -> int:
        cid = len(self.circuits)
        is_yard = station_id is not None or kind in ("Loop", "SwitchZone")
        g = max(-0.0025, min(0.0025, grade)) if is_yard else max(-0.015, min(0.015, grade))
        self.circuits.append(
            {
                "length_m": round(length_m, 3),
                "grade": round(g, 6),
                "curve_deg": curve_deg,
                "mps_m_s": round(mps_kmh / 3.6, 4),
                "kind": kind,
                "chainage_start_m": round(chainage_start_m, 3),
                "direction": direction,
                "station_id": station_id,
                "section_id": section_id,
            }
        )
        return cid

    def add_signal(
        self,
        name: str,
        signal_type: str,
        block_system: str,
        circuit_id: int,
        offset_m: float,
        direction: str = "Forward",
        is_diverging_capable: bool = False,
        next_signal_straight: Optional[int] = None,
    ) -> int:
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
                "is_diverging_capable": is_diverging_capable,
                "next_signal_straight": next_signal_straight,
            }
        )
        return sid

    def add_route(
        self,
        name: str,
        entry_signal: int,
        exit_signal: Optional[int],
        approach_circuit: Optional[int],
        approach_locking_circuits: List[int],
        path_circuits: List[int],
        signal_overlap_circuits: List[int],
        block_overlap_circuits: List[int],
        required_points: List[Tuple[int, str]],
        flank_points: List[Tuple[int, str]],
        is_diverging: bool = False,
        single_line_section: Optional[Tuple[int, str]] = None,
    ) -> int:
        rid = len(self.routes)
        self.routes.append(
            {
                "id": rid,
                "name": name,
                "entry_signal": entry_signal,
                "exit_signal": exit_signal,
                "approach_circuit": approach_circuit,
                "approach_locking_circuits": approach_locking_circuits,
                "path_circuits": path_circuits,
                "signal_overlap_circuits": signal_overlap_circuits,
                "block_overlap_circuits": block_overlap_circuits,
                "required_points": required_points,
                "flank_points": flank_points,
                "is_diverging": is_diverging,
                "single_line_section": single_line_section,
            }
        )
        return rid

    def build_double_line_corridor(
        self,
        corridor_key: str,
        section_id: str,
        direction_name: str,
        corridor_len: float,
        corridor_stations: List[dict],
        s_grid: np.ndarray,
        grade_grid: np.ndarray,
        loop_codes: set[str],
    ) -> Tuple[int, List[int]]:
        """Builds one directed double-line track (UP or DOWN) with overtaking loops & full MACLS."""
        is_up = direction_name == "Up"
        dir_str = "Up" if is_up else "Down"
        pfx = f"{corridor_key}_{'UP' if is_up else 'DN'}"

        dir_stations = []
        for st in corridor_stations:
            ch = st["chainage_m"] if is_up else (corridor_len - st["chainage_m"])
            dir_stations.append((ch, st))
        dir_stations.sort(key=lambda x: x[0])

        overtake_stations = [
            (ch, st)
            for ch, st in dir_stations[1:-1]
            if st["code"] in loop_codes
        ]

        def grade_for(s0: float, s1: float, is_yard: bool) -> float:
            if is_up:
                d0, d1 = s0, s1
            else:
                d0, d1 = corridor_len - s1, corridor_len - s0
            return mean_grade_in_range(s_grid, grade_grid, d0, d1, is_yard=is_yard, invert_sign=(not is_up))

        def mps_for(s_mid: float) -> float:
            hwh_dist = s_mid if is_up else (corridor_len - s_mid)
            return 110.0 if hwh_dist < 15_500.0 else 130.0

        def section_for(s_mid: float) -> str:
            hwh_dist = s_mid if is_up else (corridor_len - s_mid)
            if hwh_dist < 1_000.0:
                return "HwhTerminal"
            if hwh_dist > corridor_len - 1_000.0:
                return "BwnTerminal"
            return section_id

        cursor_s = 0.0
        prev_tc: Optional[int] = None
        main_chain: List[Tuple[int, float, float]] = []
        yards = []

        def append_midsection(target_s: float, station_hint: Optional[int] = None) -> None:
            nonlocal cursor_s, prev_tc
            span = target_s - cursor_s
            if span <= 1.0:
                return
            n_segs = max(1, int(round(span / 1200.0)))
            seg_len = span / n_segs
            for _ in range(n_segs):
                mid = cursor_s + 0.5 * seg_len
                cid = self.add_tc(
                    seg_len,
                    grade_for(cursor_s, cursor_s + seg_len, is_yard=(station_hint is not None)),
                    mps_for(mid),
                    "Main",
                    cursor_s,
                    dir_str,
                    station_hint,
                    section_for(mid),
                )
                if prev_tc is not None:
                    self.links.append((prev_tc, cid))
                prev_tc = cid
                main_chain.append((cid, cursor_s, seg_len))
                cursor_s += seg_len

        origin_sid = self.station_id_by_code[dir_stations[0][1]["code"]]
        for _ in range(4):
            cid = self.add_tc(
                250.0,
                grade_for(cursor_s, cursor_s + 250.0, is_yard=True),
                mps_for(cursor_s),
                "Main",
                cursor_s,
                dir_str,
                origin_sid,
                section_for(cursor_s + 125.0),
            )
            if prev_tc is not None:
                self.links.append((prev_tc, cid))
            prev_tc = cid
            main_chain.append((cid, cursor_s, 250.0))
            cursor_s += 250.0

        for st_ch, st in overtake_stations:
            yard_start = st_ch - 605.0
            if yard_start <= cursor_s + 100.0:
                continue
            append_midsection(yard_start)
            st_id = self.station_id_by_code[st["code"]]
            mps = mps_for(st_ch)
            sec = section_for(st_ch)

            home_app = self.add_tc(180.0, grade_for(cursor_s, cursor_s + 180.0, True), mps, "OverlapZone", cursor_s, dir_str, st_id, sec)
            self.links.append((prev_tc, home_app))
            main_chain.append((home_app, cursor_s, 180.0))
            cursor_s += 180.0

            entry_pt = self.add_tc(50.0, grade_for(cursor_s, cursor_s + 50.0, True), mps, "SwitchZone", cursor_s, dir_str, st_id, sec)
            self.links.append((home_app, entry_pt))
            main_chain.append((entry_pt, cursor_s, 50.0))
            cursor_s += 50.0

            b_main = []
            for i in range(3):
                c = self.add_tc(250.0, grade_for(cursor_s + i * 250.0, cursor_s + (i + 1) * 250.0, True), mps, "Main", cursor_s + i * 250.0, dir_str, st_id, sec)
                b_main.append(c)
                main_chain.append((c, cursor_s + i * 250.0, 250.0))
            self.links.append((b_main[0], b_main[1]))
            self.links.append((b_main[1], b_main[2]))

            b_loop = []
            for i in range(3):
                c = self.add_tc(250.0, grade_for(cursor_s + i * 250.0, cursor_s + (i + 1) * 250.0, True), 30.0, "Loop", cursor_s + i * 250.0, dir_str, st_id, sec, curve_deg=2.0 if i in (0, 2) else 0.0)
                b_loop.append(c)
            self.links.append((b_loop[0], b_loop[1]))
            self.links.append((b_loop[1], b_loop[2]))
            cursor_s += 750.0

            f_sw = len(self.facing_switches)
            self.facing_switches.append({"from": entry_pt, "normal_to": b_main[0], "reverse_to": b_loop[0], "point_tc": entry_pt})

            exit_pt = self.add_tc(50.0, grade_for(cursor_s, cursor_s + 50.0, True), mps, "SwitchZone", cursor_s, dir_str, st_id, sec)
            main_chain.append((exit_pt, cursor_s, 50.0))
            cursor_s += 50.0

            t_sw = len(self.trailing_switches)
            self.trailing_switches.append({"normal_from": b_main[2], "reverse_from": b_loop[2], "to": exit_pt, "point_tc": exit_pt})

            sig_ov = self.add_tc(120.0, grade_for(cursor_s, cursor_s + 120.0, True), mps, "OverlapZone", cursor_s, dir_str, st_id, sec)
            self.links.append((exit_pt, sig_ov))
            main_chain.append((sig_ov, cursor_s, 120.0))
            cursor_s += 120.0

            blk_ov = self.add_tc(60.0, grade_for(cursor_s, cursor_s + 60.0, True), mps, "OverlapZone", cursor_s, dir_str, st_id, sec)
            self.links.append((sig_ov, blk_ov))
            main_chain.append((blk_ov, cursor_s, 60.0))
            cursor_s += 60.0

            prev_tc = blk_ov
            yards.append(
                {
                    "code": st["code"],
                    "home_app": home_app,
                    "entry_pt": entry_pt,
                    "b_main": b_main,
                    "b_loop": b_loop,
                    "exit_pt": exit_pt,
                    "sig_ov": sig_ov,
                    "blk_ov": blk_ov,
                    "f_sw": f_sw,
                    "t_sw": t_sw,
                }
            )

        dest_sid = self.station_id_by_code[dir_stations[-1][1]["code"]]
        append_midsection(corridor_len - 1000.0)
        rem = corridor_len - cursor_s
        term_len = max(100.0, rem / 4.0)
        for _ in range(4):
            cid = self.add_tc(
                term_len,
                grade_for(cursor_s, cursor_s + term_len, True),
                mps_for(cursor_s),
                "Main",
                cursor_s,
                dir_str,
                dest_sid,
                section_for(cursor_s + 0.5 * term_len),
            )
            self.links.append((prev_tc, cid))
            prev_tc = cid
            main_chain.append((cid, cursor_s, term_len))
            cursor_s += term_len

        # Place signals and routes along main_chain & yards
        yard_by_home = {y["home_app"]: y for y in yards}
        yard_interior = set()
        for y in yards:
            yard_interior.update([y["entry_pt"], *y["b_main"], y["exit_pt"], y["sig_ov"], y["blk_ov"]])

        stop_anchors: List[Tuple[int, int, str]] = []
        for idx, (cid, _cs, _cl) in enumerate(main_chain):
            if cid in yard_by_home:
                y = yard_by_home[cid]
                home_sig = self.add_signal(f"{pfx}_{y['code']}_HOME", "Home", "AbsoluteBlockMacls", cid, 0.0, "Forward", True, None)
                main_st = self.add_signal(f"{pfx}_{y['code']}_MAIN_STR", "Starter", "AbsoluteBlockMacls", y["b_main"][2], 250.0, "Forward", False, None)
                loop_st = self.add_signal(f"{pfx}_{y['code']}_LOOP_STR", "Starter", "AbsoluteBlockMacls", y["b_loop"][2], 250.0, "Forward", False, None)
                y["home_sig"] = home_sig
                y["main_st"] = main_st
                y["loop_st"] = loop_st
                stop_anchors.append((idx, home_sig, "yard_home"))
                b2_idx = next(i for i, m in enumerate(main_chain) if m[0] == y["b_main"][2])
                stop_anchors.append((b2_idx, main_st, "yard_main_st"))
            elif cid not in yard_interior and idx >= 3 and idx < len(main_chain) - 3:
                if idx == 3 or (idx % 2 == 1 and main_chain[idx + 1][0] not in yard_by_home):
                    auto_sig = self.add_signal(f"{pfx}_AUTO_{idx}", "AutomaticStop", "AutomaticBlock", cid, 0.0, "Forward", False, None)
                    stop_anchors.append((idx, auto_sig, "auto"))

        # Wire next_signal_straight
        for i in range(len(stop_anchors) - 1):
            self.signals[stop_anchors[i][1]]["next_signal_straight"] = stop_anchors[i + 1][1]
        for y in yards:
            m_pos = next(i for i, a in enumerate(stop_anchors) if a[1] == y["main_st"])
            if m_pos + 1 < len(stop_anchors):
                self.signals[y["loop_st"]]["next_signal_straight"] = stop_anchors[m_pos + 1][1]

        # Build routes
        n_f_sw = len(self.facing_switches)  # Note: trailing switch IDs offset later!
        for i, (m_idx, sig_id, kind) in enumerate(stop_anchors):
            app_tc = main_chain[m_idx - 1][0] if m_idx > 0 else None
            app_lock = [main_chain[m_idx - 1][0]] if m_idx > 0 else []
            if kind == "yard_home":
                y = yard_by_home[main_chain[m_idx][0]]
                # Defer trailing switch index fixup by encoding negative index for trailing switches
                self.add_route(
                    f"{pfx}_{y['code']}_HOME_MAIN",
                    y["home_sig"],
                    y["main_st"],
                    app_tc,
                    app_lock,
                    [y["home_app"], y["entry_pt"], *y["b_main"]],
                    [y["exit_pt"], y["sig_ov"]],
                    [y["exit_pt"], y["sig_ov"], y["blk_ov"]],
                    [(y["f_sw"], "Normal")],
                    [],
                    False,
                )
                self.add_route(
                    f"{pfx}_{y['code']}_HOME_LOOP",
                    y["home_sig"],
                    y["loop_st"],
                    app_tc,
                    app_lock,
                    [y["home_app"], y["entry_pt"], *y["b_loop"]],
                    [y["exit_pt"], y["sig_ov"]],
                    [y["exit_pt"], y["sig_ov"], y["blk_ov"]],
                    [(y["f_sw"], "Reverse")],
                    [],
                    True,
                )
            elif kind == "yard_main_st":
                y = next(yy for yy in yards if yy["main_st"] == sig_id)
                exit_sig = stop_anchors[i + 1][1] if i + 1 < len(stop_anchors) else None
                end_m_idx = stop_anchors[i + 1][0] if i + 1 < len(stop_anchors) else len(main_chain)
                path = [main_chain[k][0] for k in range(m_idx + 1, end_m_idx)]
                if not path:
                    path = [y["exit_pt"], y["sig_ov"]]
                ov = [main_chain[end_m_idx][0]] if end_m_idx < len(main_chain) else []
                self.add_route(
                    f"{pfx}_{y['code']}_MAIN_OUT",
                    y["main_st"],
                    exit_sig,
                    y["b_main"][2],
                    [y["b_main"][2]],
                    path,
                    ov,
                    ov,
                    [(-(y["t_sw"] + 1), "Normal")],
                    [(y["f_sw"], "Normal")],
                    False,
                )
                self.add_route(
                    f"{pfx}_{y['code']}_LOOP_OUT",
                    y["loop_st"],
                    exit_sig,
                    y["b_loop"][2],
                    [y["b_loop"][2]],
                    path,
                    ov,
                    ov,
                    [(-(y["t_sw"] + 1), "Reverse")],
                    [],
                    True,
                )
            else:
                exit_sig = stop_anchors[i + 1][1] if i + 1 < len(stop_anchors) else None
                end_m_idx = stop_anchors[i + 1][0] if i + 1 < len(stop_anchors) else len(main_chain)
                path = [main_chain[k][0] for k in range(m_idx, end_m_idx)]
                ov = [main_chain[end_m_idx][0]] if end_m_idx < len(main_chain) else []
                self.add_route(
                    f"{pfx}_AUTO_{sig_id}",
                    sig_id,
                    exit_sig,
                    app_tc,
                    app_lock,
                    path,
                    ov,
                    [],
                    [],
                    [],
                    False,
                )

        route_cids = [m[0] for m in main_chain]
        return route_cids[0], route_cids

    def build_tarakeswar_single_line(
        self,
        corridor_len: float,
        tak_stations: List[dict],
        s_grid: np.ndarray,
        grade_grid: np.ndarray,
    ) -> Tuple[List[int], List[int]]:
        """
        Builds the real ~35 km SHE -> SIU -> HPL -> TAK single-line crossing branch
        with 2 crossing stations (SIU, HPL: 750 m Main+Loop CSR, 50 m point TCs, 180 m block overlaps)
        and 3 genuine bidirectional SingleLineSections (SHE-SIU, SIU-HPL, HPL-TAK).
        """
        def grade_for(s0: float, s1: float, is_yard: bool) -> float:
            return mean_grade_in_range(s_grid, grade_grid, s0, s1, is_yard=is_yard, invert_sign=False)

        crossing_codes = {"SIU", "HPL"}
        crossings = [st for st in tak_stations[1:-1] if st["code"] in crossing_codes]

        cursor_s = 0.0
        prev_tc: Optional[int] = None
        main_chain: List[Tuple[int, float, float]] = []
        yards = []
        sl_segments: List[Tuple[str, List[int]]] = []

        def append_sl_block(name: str, target_s: float) -> List[int]:
            nonlocal cursor_s, prev_tc
            span = target_s - cursor_s
            n_segs = max(2, int(round(span / 1200.0)))
            seg_len = span / n_segs
            block_cids = []
            for _ in range(n_segs):
                cid = self.add_tc(
                    seg_len,
                    grade_for(cursor_s, cursor_s + seg_len, False),
                    90.0,
                    "Main",
                    cursor_s,
                    "Bidirectional",
                    None,
                    "TarakeswarBranch",
                )
                if prev_tc is not None:
                    self.links.append((prev_tc, cid))
                prev_tc = cid
                main_chain.append((cid, cursor_s, seg_len))
                block_cids.append(cid)
                cursor_s += seg_len
            sl_segments.append((name, block_cids))
            return block_cids

        # SHE branch terminal staging (4 x 250 m)
        she_sid = self.station_id_by_code["SHE"]
        she_cids = []
        for _ in range(4):
            cid = self.add_tc(250.0, grade_for(cursor_s, cursor_s + 250.0, True), 60.0, "Main", cursor_s, "Bidirectional", she_sid, "TarakeswarBranch")
            if prev_tc is not None:
                self.links.append((prev_tc, cid))
            prev_tc = cid
            main_chain.append((cid, cursor_s, 250.0))
            she_cids.append(cid)
            cursor_s += 250.0

        prev_label = "SHE"
        for st in crossings:
            st_ch = st["chainage_m"]
            st_id = self.station_id_by_code[st["code"]]
            append_sl_block(f"TAK_SL_{prev_label}_{st['code']}", st_ch - 605.0)
            prev_label = st["code"]

            # 180 m UP Home approach (also acts as DOWN block overlap)
            home_app_up = self.add_tc(180.0, grade_for(cursor_s, cursor_s + 180.0, True), 80.0, "OverlapZone", cursor_s, "Bidirectional", st_id, "TarakeswarBranch")
            self.links.append((prev_tc, home_app_up))
            main_chain.append((home_app_up, cursor_s, 180.0))
            cursor_s += 180.0

            entry_pt = self.add_tc(50.0, grade_for(cursor_s, cursor_s + 50.0, True), 80.0, "SwitchZone", cursor_s, "Bidirectional", st_id, "TarakeswarBranch")
            self.links.append((home_app_up, entry_pt))
            main_chain.append((entry_pt, cursor_s, 50.0))
            cursor_s += 50.0

            b_main = []
            for i in range(3):
                c = self.add_tc(250.0, grade_for(cursor_s + i * 250.0, cursor_s + (i + 1) * 250.0, True), 80.0, "Main", cursor_s + i * 250.0, "Bidirectional", st_id, "TarakeswarBranch")
                b_main.append(c)
                main_chain.append((c, cursor_s + i * 250.0, 250.0))
            self.links.append((b_main[0], b_main[1]))
            self.links.append((b_main[1], b_main[2]))

            b_loop = []
            for i in range(3):
                c = self.add_tc(250.0, grade_for(cursor_s + i * 250.0, cursor_s + (i + 1) * 250.0, True), 30.0, "Loop", cursor_s + i * 250.0, "Bidirectional", st_id, "TarakeswarBranch", curve_deg=2.0 if i in (0, 2) else 0.0)
                b_loop.append(c)
            self.links.append((b_loop[0], b_loop[1]))
            self.links.append((b_loop[1], b_loop[2]))
            cursor_s += 750.0

            f_sw = len(self.facing_switches)
            self.facing_switches.append({"from": entry_pt, "normal_to": b_main[0], "reverse_to": b_loop[0], "point_tc": entry_pt})

            exit_pt = self.add_tc(50.0, grade_for(cursor_s, cursor_s + 50.0, True), 80.0, "SwitchZone", cursor_s, "Bidirectional", st_id, "TarakeswarBranch")
            main_chain.append((exit_pt, cursor_s, 50.0))
            cursor_s += 50.0

            t_sw = len(self.trailing_switches)
            self.trailing_switches.append({"normal_from": b_main[2], "reverse_from": b_loop[2], "to": exit_pt, "point_tc": exit_pt})

            # 180 m DOWN Home approach / UP block overlap (120 m + 60 m)
            sig_ov = self.add_tc(120.0, grade_for(cursor_s, cursor_s + 120.0, True), 80.0, "OverlapZone", cursor_s, "Bidirectional", st_id, "TarakeswarBranch")
            self.links.append((exit_pt, sig_ov))
            main_chain.append((sig_ov, cursor_s, 120.0))
            cursor_s += 120.0

            blk_ov = self.add_tc(60.0, grade_for(cursor_s, cursor_s + 60.0, True), 80.0, "OverlapZone", cursor_s, "Bidirectional", st_id, "TarakeswarBranch")
            self.links.append((sig_ov, blk_ov))
            main_chain.append((blk_ov, cursor_s, 60.0))
            cursor_s += 60.0

            prev_tc = blk_ov
            yards.append(
                {
                    "code": st["code"],
                    "home_app_up": home_app_up,
                    "entry_pt": entry_pt,
                    "b_main": b_main,
                    "b_loop": b_loop,
                    "exit_pt": exit_pt,
                    "sig_ov": sig_ov,
                    "blk_ov": blk_ov,
                    "f_sw": f_sw,
                    "t_sw": t_sw,
                }
            )

        append_sl_block(f"TAK_SL_{prev_label}_TAK", corridor_len - 1000.0)

        tak_sid = self.station_id_by_code["TAK"]
        rem = corridor_len - cursor_s
        term_len = max(100.0, rem / 4.0)
        tak_cids = []
        for _ in range(4):
            cid = self.add_tc(term_len, grade_for(cursor_s, cursor_s + term_len, True), 60.0, "Main", cursor_s, "Bidirectional", tak_sid, "TarakeswarBranch")
            self.links.append((prev_tc, cid))
            prev_tc = cid
            main_chain.append((cid, cursor_s, term_len))
            tak_cids.append(cid)
            cursor_s += term_len

        # Register 3 SingleLineSections
        sl_ids = []
        for idx, (name, cids) in enumerate(sl_segments):
            sl_id = len(self.single_line_sections)
            fwd_ov = [yards[idx]["home_app_up"]] if idx < len(yards) else [tak_cids[0]]
            bwd_ov = [she_cids[-1]] if idx == 0 else [yards[idx - 1]["sig_ov"], yards[idx - 1]["blk_ov"]]
            self.single_line_sections.append(
                {
                    "id": sl_id,
                    "name": name,
                    "circuits": cids,
                    "forward_block_overlap": fwd_ov,
                    "backward_block_overlap": bwd_ov,
                }
            )
            sl_ids.append(sl_id)

        # Place Forward (UP: SHE->TAK) and Backward (DOWN: TAK->SHE) signals & routes
        she_out_sig = self.add_signal("TAK_SHE_UP_STR", "Starter", "AbsoluteBlockMacls", she_cids[-1], 250.0, "Forward")
        tak_out_sig = self.add_signal("TAK_TAK_DN_STR", "Starter", "AbsoluteBlockMacls", tak_cids[0], 0.0, "Backward")

        for y in yards:
            y["up_home"] = self.add_signal(f"TAK_{y['code']}_UP_HOME", "Home", "AbsoluteBlockMacls", y["home_app_up"], 0.0, "Forward", True)
            y["up_main_st"] = self.add_signal(f"TAK_{y['code']}_UP_MAIN_STR", "Starter", "AbsoluteBlockMacls", y["b_main"][2], 250.0, "Forward")
            y["up_loop_st"] = self.add_signal(f"TAK_{y['code']}_UP_LOOP_STR", "Starter", "AbsoluteBlockMacls", y["b_loop"][2], 250.0, "Forward")

            y["dn_home"] = self.add_signal(f"TAK_{y['code']}_DN_HOME", "Home", "AbsoluteBlockMacls", y["blk_ov"], 60.0, "Backward", True)
            y["dn_main_st"] = self.add_signal(f"TAK_{y['code']}_DN_MAIN_STR", "Starter", "AbsoluteBlockMacls", y["b_main"][0], 0.0, "Backward")
            y["dn_loop_st"] = self.add_signal(f"TAK_{y['code']}_DN_LOOP_STR", "Starter", "AbsoluteBlockMacls", y["b_loop"][0], 0.0, "Backward")

            # UP Home -> Main / Loop (only locks entry facing switch f_sw, leaving exit switch t_sw free for crossing!)
            self.add_route(f"TAK_{y['code']}_UP_HOME_MAIN", y["up_home"], y["up_main_st"], None, [], [y["home_app_up"], y["entry_pt"], *y["b_main"]], [y["exit_pt"], y["sig_ov"]], [y["exit_pt"], y["sig_ov"], y["blk_ov"]], [(y["f_sw"], "Normal")], [], False)
            self.add_route(f"TAK_{y['code']}_UP_HOME_LOOP", y["up_home"], y["up_loop_st"], None, [], [y["home_app_up"], y["entry_pt"], *y["b_loop"]], [y["exit_pt"], y["sig_ov"]], [y["exit_pt"], y["sig_ov"], y["blk_ov"]], [(y["f_sw"], "Reverse")], [], True)

            # DN Home -> Main / Loop (only locks entry switch t_sw from DN side, leaving f_sw free for crossing!)
            self.add_route(f"TAK_{y['code']}_DN_HOME_MAIN", y["dn_home"], y["dn_main_st"], None, [], [y["blk_ov"], y["sig_ov"], y["exit_pt"], y["b_main"][2], y["b_main"][1], y["b_main"][0]], [y["entry_pt"], y["home_app_up"]], [y["entry_pt"], y["home_app_up"]], [(-(y["t_sw"] + 1), "Normal")], [], False)
            self.add_route(f"TAK_{y['code']}_DN_HOME_LOOP", y["dn_home"], y["dn_loop_st"], None, [], [y["blk_ov"], y["sig_ov"], y["exit_pt"], y["b_loop"][2], y["b_loop"][1], y["b_loop"][0]], [y["entry_pt"], y["home_app_up"]], [y["entry_pt"], y["home_app_up"]], [(-(y["t_sw"] + 1), "Reverse")], [], True)

        # Single-line section routes (claiming SingleLineSection directional lock!)
        # Segment 0: SHE <-> SIU
        self.add_route("TAK_SL0_UP", she_out_sig, yards[0]["up_home"], she_cids[-1], [she_cids[-1]], sl_segments[0][1], [yards[0]["home_app_up"]], [yards[0]["home_app_up"]], [], [], False, (sl_ids[0], "Forward"))
        self.add_route("TAK_SL0_DN_MAIN", yards[0]["dn_main_st"], None, yards[0]["b_main"][0], [yards[0]["b_main"][0]], [yards[0]["entry_pt"], yards[0]["home_app_up"], *reversed(sl_segments[0][1]), *reversed(she_cids)], [she_cids[-1]], [she_cids[-1]], [(yards[0]["f_sw"], "Normal")], [], False, (sl_ids[0], "Backward"))
        self.add_route("TAK_SL0_DN_LOOP", yards[0]["dn_loop_st"], None, yards[0]["b_loop"][0], [yards[0]["b_loop"][0]], [yards[0]["entry_pt"], yards[0]["home_app_up"], *reversed(sl_segments[0][1]), *reversed(she_cids)], [she_cids[-1]], [she_cids[-1]], [(yards[0]["f_sw"], "Reverse")], [], True, (sl_ids[0], "Backward"))

        # Segment 1: SIU <-> HPL
        self.add_route("TAK_SL1_UP_MAIN", yards[0]["up_main_st"], yards[1]["up_home"], yards[0]["b_main"][2], [yards[0]["b_main"][2]], [yards[0]["exit_pt"], yards[0]["sig_ov"], yards[0]["blk_ov"], *sl_segments[1][1]], [yards[1]["home_app_up"]], [yards[1]["home_app_up"]], [(-(yards[0]["t_sw"] + 1), "Normal")], [], False, (sl_ids[1], "Forward"))
        self.add_route("TAK_SL1_UP_LOOP", yards[0]["up_loop_st"], yards[1]["up_home"], yards[0]["b_loop"][2], [yards[0]["b_loop"][2]], [yards[0]["exit_pt"], yards[0]["sig_ov"], yards[0]["blk_ov"], *sl_segments[1][1]], [yards[1]["home_app_up"]], [yards[1]["home_app_up"]], [(-(yards[0]["t_sw"] + 1), "Reverse")], [], True, (sl_ids[1], "Forward"))
        self.add_route("TAK_SL1_DN_MAIN", yards[1]["dn_main_st"], yards[0]["dn_home"], yards[1]["b_main"][0], [yards[1]["b_main"][0]], [yards[1]["entry_pt"], yards[1]["home_app_up"], *reversed(sl_segments[1][1])], [yards[0]["sig_ov"], yards[0]["blk_ov"]], [yards[0]["sig_ov"], yards[0]["blk_ov"]], [(yards[1]["f_sw"], "Normal")], [], False, (sl_ids[1], "Backward"))
        self.add_route("TAK_SL1_DN_LOOP", yards[1]["dn_loop_st"], yards[0]["dn_home"], yards[1]["b_loop"][0], [yards[1]["b_loop"][0]], [yards[1]["entry_pt"], yards[1]["home_app_up"], *reversed(sl_segments[1][1])], [yards[0]["sig_ov"], yards[0]["blk_ov"]], [yards[0]["sig_ov"], yards[0]["blk_ov"]], [(yards[1]["f_sw"], "Reverse")], [], True, (sl_ids[1], "Backward"))

        # Segment 2: HPL <-> TAK
        self.add_route("TAK_SL2_UP_MAIN", yards[1]["up_main_st"], None, yards[1]["b_main"][2], [yards[1]["b_main"][2]], [yards[1]["exit_pt"], yards[1]["sig_ov"], yards[1]["blk_ov"], *sl_segments[2][1], *tak_cids], [tak_cids[0]], [tak_cids[0]], [(-(yards[1]["t_sw"] + 1), "Normal")], [], False, (sl_ids[2], "Forward"))
        self.add_route("TAK_SL2_UP_LOOP", yards[1]["up_loop_st"], None, yards[1]["b_loop"][2], [yards[1]["b_loop"][2]], [yards[1]["exit_pt"], yards[1]["sig_ov"], yards[1]["blk_ov"], *sl_segments[2][1], *tak_cids], [tak_cids[0]], [tak_cids[0]], [(-(yards[1]["t_sw"] + 1), "Reverse")], [], True, (sl_ids[2], "Forward"))
        self.add_route("TAK_SL2_DN", tak_out_sig, yards[1]["dn_home"], tak_cids[0], [tak_cids[0]], list(reversed(sl_segments[2][1])), [yards[1]["sig_ov"], yards[1]["blk_ov"]], [yards[1]["sig_ov"], yards[1]["blk_ov"]], [], [], False, (sl_ids[2], "Backward"))

        up_route = [m[0] for m in main_chain]
        dn_route = list(reversed(up_route))
        return up_route, dn_route

    def add_terminal_platforms(self) -> None:
        """Adds multi-platform terminal yard tracks at HWH (6 platforms) and BWN (4 platforms)."""
        hwh_sid = self.station_id_by_code["HWH"]
        for p in range(6):
            cid = self.add_tc(750.0, 0.0, 30.0, "Loop", 0.0, "Bidirectional", hwh_sid, "HwhTerminal")
            self.terminal_platforms["HWH"].append(cid)

        bwn_sid = self.station_id_by_code["BWN"]
        for p in range(4):
            cid = self.add_tc(750.0, 0.0, 30.0, "Loop", 95100.0, "Bidirectional", bwn_sid, "BwnTerminal")
            self.terminal_platforms["BWN"].append(cid)

    def finalize_switch_indices(self) -> None:
        """Resolves deferred negative trailing switch indices to `len(facing_switches) + t_sw`."""
        n_facing = len(self.facing_switches)
        for r in self.routes:
            r["required_points"] = [
                (n_facing + (-sw - 1) if sw < 0 else sw, pos)
                for sw, pos in r["required_points"]
            ]
            r["flank_points"] = [
                (n_facing + (-sw - 1) if sw < 0 else sw, pos)
                for sw, pos in r["flank_points"]
            ]


def parse_gtfs_time_s(t_str: str) -> Optional[float]:
    parts = t_str.strip().split(":")
    if len(parts) != 3:
        return None
    try:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
    except ValueError:
        return None


def classify_train(train_no: str, name: str, source: str) -> Tuple[str, str]:
    nm = name.upper()
    if source == "suburban" or "LOCAL" in nm or "EMU" in nm or train_no.startswith("3"):
        return "Emu12Car", "SuburbanEmu"
    if any(k in nm for k in ("VANDE BHARAT", "RAJDHANI", "SHATABDI", "DURONTO", "TEJAS")):
        return ("VandeBharat16Car" if "VANDE BHARAT" in nm else "Wap7Lhb24"), "Premium"
    return "Wap7Lhb24", "Express"


def extract_division_timetable(
    builder: DivisionBuilder,
    chord_stations: List[dict],
    main_stations: List[dict],
    tak_stations: List[dict],
    chord_len: float,
    main_len: float,
    tak_len: float,
) -> List[dict]:
    """Extracts Wednesday-active real GTFS trains across Chord, Main, and Tarakeswar Branch."""
    chord_ch = {s["code"]: s["chainage_m"] for s in chord_stations}
    main_ch = {s["code"]: s["chainage_m"] for s in main_stations}
    tak_ch = {s["code"]: s["chainage_m"] for s in tak_stations}

    sub_to_chord = {sid: s["code"] for s in chord_stations for sid in s["sub_ids"]}
    sub_to_main = {sid: s["code"] for s in main_stations for sid in s["sub_ids"]}
    sub_to_tak = {sid: s["code"] for s in tak_stations for sid in s["sub_ids"]}

    services: List[dict] = []
    seen_keys: set[Tuple[str, str, str]] = set()

    def build_service(
        train_no: str,
        name: str,
        source: str,
        corridor: str,
        corridor_len: float,
        ch_map: Dict[str, float],
        matched_stops: List[Tuple[str, float, float]],
    ) -> Optional[dict]:
        if len(matched_stops) < 2:
            return None
        # Determine direction from first and last matched stop chainage
        c0 = ch_map[matched_stops[0][0]]
        c1 = ch_map[matched_stops[-1][0]]
        if abs(c1 - c0) < 3_000.0:
            return None
        is_up = c1 > c0
        direction = "Up" if is_up else "Down"

        key = (train_no, direction, corridor)
        if key in seen_keys:
            return None

        # Normalize day-offset (>=86400 s for multi-day national trains) into [0, 86400)
        base_day_offset = math.floor(matched_stops[0][2] / 86_400.0) * 86_400.0

        # Keep strictly monotonic stops in travel direction
        ordered = []
        prev_dir_ch = -100.0
        prev_t = -1.0
        for code, arr_s, dep_s in matched_stops:
            arr_n = arr_s - base_day_offset
            dep_n = dep_s - base_day_offset
            dir_ch = ch_map[code] if is_up else (corridor_len - ch_map[code])
            if dir_ch <= prev_dir_ch + 50.0:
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
                    "chainage_m": round(dir_ch, 2),
                    "sch_arrival_s": round(arr_n, 1),
                    "sch_departure_s": round(dep_n, 1),
                    "dwell_s": round(dwell, 1),
                }
            )
            prev_dir_ch = dir_ch
            prev_t = dep_n

        if len(ordered) < 2:
            return None
        if ordered[0]["sch_departure_s"] < 0.0 or ordered[0]["sch_departure_s"] >= 86_400.0:
            return None

        consist_kind, priority = classify_train(train_no, name, source)
        # Non-stop HWH<->BWN Express/Premium trains can dynamically reroute between Chord and Main!
        stop_codes = {s["station_code"] for s in ordered}
        reroutable = (
            corridor in ("Chord", "Main")
            and priority in ("Premium", "Express")
            and "HWH" in stop_codes
            and "BWN" in stop_codes
            and len(stop_codes - {"HWH", "BWN", "SKG", "GRP", "LLH"}) == 0
        )

        seen_keys.add(key)
        return {
            "train_no": train_no,
            "name": name,
            "source": source,
            "direction": direction,
            "consist_kind": consist_kind,
            "priority": priority,
            "origin_spawn_s": ordered[0]["sch_departure_s"],
            "stops": ordered,
            "corridor": corridor,
            "reroutable": reroutable,
        }

    # 1. National GTFS (Wednesday-active)
    with zipfile.ZipFile(GTFS_NATIONAL) as z:
        wed_services = set()
        for r in csv.DictReader(io.TextIOWrapper(z.open("calendar.txt"), encoding="utf-8-sig")):
            if r.get("wednesday") == "1":
                wed_services.add(r["service_id"].strip())
        routes_meta = {
            r["route_id"].strip(): (r.get("route_short_name", "").strip(), r.get("route_long_name", "").strip())
            for r in csv.DictReader(io.TextIOWrapper(z.open("routes.txt"), encoding="utf-8-sig"))
        }
        trips_meta = {}
        for r in csv.DictReader(io.TextIOWrapper(z.open("trips.txt"), encoding="utf-8-sig")):
            if r["service_id"].strip() in wed_services:
                tid = r["trip_id"].strip()
                rid = r["route_id"].strip()
                sn, ln = routes_meta.get(rid, (tid, tid))
                trips_meta[tid] = (sn or tid, ln or sn or tid)

        trip_stops: Dict[str, List[Tuple[int, str, float, float]]] = {}
        for r in csv.DictReader(io.TextIOWrapper(z.open("stop_times.txt"), encoding="utf-8-sig")):
            tid = r["trip_id"].strip()
            if tid not in trips_meta:
                continue
            sid = r["stop_id"].strip()
            if sid not in chord_ch and sid not in main_ch:
                continue
            arr_s = parse_gtfs_time_s(r["arrival_time"])
            dep_s = parse_gtfs_time_s(r["departure_time"])
            if arr_s is None:
                arr_s = dep_s
            if dep_s is None:
                dep_s = arr_s
            if arr_s is None or dep_s is None:
                continue
            seq = int(r["stop_sequence"])
            trip_stops.setdefault(tid, []).append((seq, sid, arr_s, dep_s))

        for tid, st_list in trip_stops.items():
            if len(st_list) < 2:
                continue
            st_list.sort(key=lambda x: x[0])
            codes = {s[1] for s in st_list}
            train_no, name = trips_meta[tid]
            if codes & MAIN_ONLY_CODES:
                matched = [(s[1], s[2], s[3]) for s in st_list if s[1] in main_ch]
                svc = build_service(train_no, name, "national", "Main", main_len, main_ch, matched)
            else:
                matched = [(s[1], s[2], s[3]) for s in st_list if s[1] in chord_ch]
                svc = build_service(train_no, name, "national", "Chord", chord_len, chord_ch, matched)
            if svc:
                services.append(svc)

    # 2. Kolkata Suburban GTFS (Wednesday-active)
    with zipfile.ZipFile(GTFS_SUBURBAN) as z:
        wed_services = set()
        if "calendar.txt" in z.namelist():
            for r in csv.DictReader(io.TextIOWrapper(z.open("calendar.txt"), encoding="utf-8-sig")):
                if r.get("wednesday", "1") == "1":
                    wed_services.add(r["service_id"].strip())
        routes_meta = {
            r["route_id"].strip(): (r.get("route_short_name", "").strip(), r.get("route_long_name", "").strip())
            for r in csv.DictReader(io.TextIOWrapper(z.open("routes.txt"), encoding="utf-8-sig"))
        }
        trips_meta = {}
        for r in csv.DictReader(io.TextIOWrapper(z.open("trips.txt"), encoding="utf-8-sig")):
            if not wed_services or r["service_id"].strip() in wed_services:
                tid = r["trip_id"].strip()
                rid = r["route_id"].strip()
                sn, ln = routes_meta.get(rid, (tid, tid))
                trips_meta[tid] = (sn or tid, ln or sn or tid)

        all_sub_ids = set(sub_to_chord) | set(sub_to_main) | set(sub_to_tak)
        trip_stops_sub: Dict[str, List[Tuple[int, str, float, float]]] = {}
        for r in csv.DictReader(io.TextIOWrapper(z.open("stop_times.txt"), encoding="utf-8-sig")):
            tid = r["trip_id"].strip()
            if tid not in trips_meta:
                continue
            sid = r["stop_id"].strip()
            if sid not in all_sub_ids:
                continue
            arr_s = parse_gtfs_time_s(r["arrival_time"])
            dep_s = parse_gtfs_time_s(r["departure_time"])
            if arr_s is None:
                arr_s = dep_s
            if dep_s is None:
                dep_s = arr_s
            if arr_s is None or dep_s is None:
                continue
            trip_stops_sub.setdefault(tid, []).append((int(r["stop_sequence"]), sid, arr_s, dep_s))

        # Deduplicate national EMUs already present in national GTFS and cap suburban density
        nat_train_nos = {s["train_no"] for s in services}
        main_emu_kept = {"Up": 0, "Down": 0}
        filtered_services = []
        for s in services:
            if s["corridor"] == "Main" and s["priority"] == "SuburbanEmu":
                if main_emu_kept[s["direction"]] >= 55:
                    continue
                main_emu_kept[s["direction"]] += 1
            filtered_services.append(s)
        services = filtered_services

        tak_count = {"Up": 0, "Down": 0}
        for tid, st_list in sorted(trip_stops_sub.items()):
            if len(st_list) < 3:
                continue
            st_list.sort(key=lambda x: x[0])
            _sn, name = trips_meta[tid]
            train_no = tid
            tak_codes = {sub_to_tak[s[1]] for s in st_list if s[1] in sub_to_tak}

            if tak_codes & TAK_ONLY_CODES:
                matched = [(sub_to_tak[s[1]], s[2], s[3]) for s in st_list if s[1] in sub_to_tak]
                svc = build_service(train_no, name, "suburban", "Tarakeswar", tak_len, tak_ch, matched)
                if svc and tak_count[svc["direction"]] < 14:
                    tak_count[svc["direction"]] += 1
                    services.append(svc)

    services.sort(key=lambda s: (s["origin_spawn_s"], s["train_no"]))
    return services


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    station_coords = load_all_gtfs_coords()
    osm_data = load_osm_graph()

    print("[division] Extracting 3 real OSM centerlines + Copernicus DEM gradients...")
    chord_poly = extract_corridor_polyline(["HWH", "LLH", "DKAE", "CDAE", "GRAE", "MSAE", "SKG", "BWN"], station_coords, osm_data)
    main_poly = extract_corridor_polyline(["HWH", "LLH", "SRP", "BDC", "ADST", "PDA", "MYM", "SKG", "BWN"], station_coords, osm_data)
    tak_poly = extract_corridor_polyline(["SHE", "DRA", "SIU", "NKL", "HPL", "TAK"], station_coords, osm_data)

    cs_g, clat_g, clon_g, _ce, cgrade_g = sample_dem_and_compute_gradients(chord_poly)
    ms_g, mlat_g, mlon_g, _me, mgrade_g = sample_dem_and_compute_gradients(main_poly)
    ts_g, tlat_g, tlon_g, _te, tgrade_g = sample_dem_and_compute_gradients(tak_poly)

    chord_len = float(cs_g[-1])
    main_len = float(ms_g[-1])
    tak_len = float(ts_g[-1])

    chord_stations = project_corridor_stations(CHORD_STATIONS_META, station_coords, cs_g, clat_g, clon_g)
    main_stations = project_corridor_stations(MAIN_STATIONS_META, station_coords, ms_g, mlat_g, mlon_g)
    tak_stations = project_corridor_stations(TARAKESWAR_STATIONS_META, station_coords, ts_g, tlat_g, tlon_g)

    builder = DivisionBuilder()
    for st_list in (chord_stations, main_stations, tak_stations):
        for st in st_list:
            builder.register_station(st)

    # Build 3 connected corridors
    chord_up_start, chord_up_route = builder.build_double_line_corridor(
        "CHORD", "ChordLine", "Up", chord_len, chord_stations, cs_g, cgrade_g, {"DKAE", "KQU", "MSAE", "SKG"}
    )
    chord_dn_start, chord_dn_route = builder.build_double_line_corridor(
        "CHORD", "ChordLine", "Down", chord_len, chord_stations, cs_g, cgrade_g, {"DKAE", "KQU", "MSAE", "SKG"}
    )
    _main_up_start, main_up_route = builder.build_double_line_corridor(
        "MAIN", "MainLine", "Up", main_len, main_stations, ms_g, mgrade_g, {"SHE", "BDC", "MYM", "SKG"}
    )
    _main_dn_start, main_dn_route = builder.build_double_line_corridor(
        "MAIN", "MainLine", "Down", main_len, main_stations, ms_g, mgrade_g, {"SHE", "BDC", "MYM", "SKG"}
    )
    tak_up_route, tak_dn_route = builder.build_tarakeswar_single_line(
        tak_len, tak_stations, ts_g, tgrade_g
    )
    builder.add_terminal_platforms()
    builder.finalize_switch_indices()

    builder.corridor_routes = {
        "ChordUp": chord_up_route,
        "ChordDown": chord_dn_route,
        "MainUp": main_up_route,
        "MainDown": main_dn_route,
        "TarakeswarUp": tak_up_route,
        "TarakeswarDown": tak_dn_route,
    }

    timetable = extract_division_timetable(
        builder, chord_stations, main_stations, tak_stations, chord_len, main_len, tak_len
    )

    def downsample_cl(s_g, lat_g, lon_g, step=10):
        pts = [[round(float(lat_g[i]), 5), round(float(lon_g[i]), 5), round(float(s_g[i]), 1)] for i in range(0, len(s_g), step)]
        if pts[-1][2] < float(s_g[-1]) - 1.0:
            pts.append([round(float(lat_g[-1]), 5), round(float(lon_g[-1]), 5), round(float(s_g[-1]), 1)])
        return pts

    corridor_centerlines = {
        "Chord": downsample_cl(cs_g, clat_g, clon_g),
        "Main": downsample_cl(ms_g, mlat_g, mlon_g),
        "Tarakeswar": downsample_cl(ts_g, tlat_g, tlon_g),
    }

    snapshot = {
        "schema_version": 1,
        "name": "Howrah Division (Chord + Main + Tarakeswar)",
        "corridor_length_m": round(chord_len, 2),
        "centerline": corridor_centerlines["Chord"],
        "corridor_centerlines": corridor_centerlines,
        "corridor_lengths_m": {
            "Chord": round(chord_len, 2),
            "Main": round(main_len, 2),
            "Tarakeswar": round(tak_len, 2),
        },
        "corridor_routes": builder.corridor_routes,
        "terminal_platforms": builder.terminal_platforms,
        "stations": builder.stations,
        "circuits": builder.circuits,
        "links": builder.links,
        "facing_switches": builder.facing_switches,
        "trailing_switches": builder.trailing_switches,
        "up_start_circuit": chord_up_start,
        "down_start_circuit": chord_dn_start,
        "signals": builder.signals,
        "routes": builder.routes,
        "single_line_sections": builder.single_line_sections,
        "timetable": timetable,
    }

    out_path = OUT_DIR / "howrah_division.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(snapshot, f)

    by_corr = {}
    for s in timetable:
        by_corr[s["corridor"]] = by_corr.get(s["corridor"], 0) + 1
    reroutable_cnt = sum(1 for s in timetable if s["reroutable"])
    total_km = (chord_len + main_len + tak_len) / 1000.0

    print(
        f"[division] Wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KiB)\n"
        f"  Route-km: Chord={chord_len/1000:.2f} km, Main={main_len/1000:.2f} km, "
        f"Tarakeswar={tak_len/1000:.2f} km (Total={total_km:.2f} km)\n"
        f"  Stations={len(builder.stations)}, Circuits={len(builder.circuits)}, "
        f"Signals={len(builder.signals)}, Routes={len(builder.routes)}, "
        f"SingleLineSections={len(builder.single_line_sections)}\n"
        f"  Trains={len(timetable)} (by corridor: {by_corr}, reroutable={reroutable_cnt})"
    )


if __name__ == "__main__":
    main()
