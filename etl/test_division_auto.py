"""Phase 6B & Phase 7 Mandatory ETL Exit-Gate Tests across ER Howrah, ER Sealdah, and SER Kharagpur Divisions."""

from __future__ import annotations

import json
from collections import defaultdict, deque
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

DIVISIONS = [
    (
        "howrah_division_full",
        ROOT / "data" / "corridors" / "howrah_division_full.json",
        {
            "hwh_bwn_chord",
            "hwh_bdc_bwn_main",
            "llh_brmh_branch",
            "dkae_cc_link",
            "bdc_nh_branch",
            "she_tak_gogt",
            "bwn_bhw_sahibganj",
            "rph_dumk_branch",
            "bdc_kwae_az_bhw",
            "az_nht_link",
            "bwn_kwae_branch",
            "amp_kwae_branch",
        },
        950.0,
        1150.0,
        210,
        30,
        900,
    ),
    (
        "sealdah_division",
        ROOT / "data" / "corridors" / "sealdah_division.json",
        {
            "sdah_rha_gede",
            "rha_knj_lgl",
            "klnp_stb_knj",
            "ddj_bt_bnj",
            "bt_hnb_branch",
            "rha_bnj_branch",
            "kyi_klym_spur",
            "sdah_bln_dh",
            "bln_mjt_bgb",
            "spr_cg_branch",
            "brp_lkpr_nmka",
            "kolkata_circular",
        },
        640.0,
        780.0,
        180,
        25,
        1200,
    ),
    (
        "kharagpur_division",
        ROOT / "data" / "corridors" / "kharagpur_division.json",
        {
            "hwh_kgp_rhe_main",
            "src_shm_branch",
            "src_amz_branch",
            "pku_tmz_hlz",
            "tmz_dgha_branch",
            "kgp_bls_bhc_main",
            "rop_bgy_branch",
            "kgp_mdn_branch",
            "bls_gnpr_spur",
        },
        680.0,
        850.0,
        110,
        20,
        350,
    ),
]


@pytest.mark.parametrize(
    "slug,json_path,expected_corridors,min_km,max_km,min_stations,min_sl,min_trains",
    DIVISIONS,
    ids=[d[0] for d in DIVISIONS],
)
def test_division_route_km_and_connectivity(
    slug, json_path, expected_corridors, min_km, max_km, min_stations, min_sl, min_trains
):
    assert json_path.exists(), f"Missing {json_path} — run etl/build_division_auto.py first"
    data = json.loads(json_path.read_text(encoding="utf-8"))

    assert data["schema_version"] == 1
    lens = data["corridor_lengths_m"]
    assert set(lens.keys()) == expected_corridors, f"[{slug}] Missing/extra corridors: {set(lens.keys())}"

    total_km = sum(lens.values()) / 1000.0
    assert min_km <= total_km <= max_km, f"[{slug}] Unexpected total route-km: {total_km:.2f}"
    assert len(data["stations"]) >= min_stations, f"[{slug}] Stations {len(data['stations'])} < {min_stations}"
    assert len(data["single_line_sections"]) >= min_sl, f"[{slug}] SL sections {len(data['single_line_sections'])} < {min_sl}"
    assert len(data["timetable"]) >= min_trains, f"[{slug}] Trains {len(data['timetable'])} < {min_trains}"

    # Verify all corridors form 1 connected division network
    adj = defaultdict(set)
    cids = list(expected_corridors)
    corr_pts = {c: data["corridor_centerlines"][c] for c in cids}
    for i in range(len(cids)):
        for j in range(i + 1, len(cids)):
            c1, c2 = cids[i], cids[j]
            connected = False
            for lat1, lon1, _ in corr_pts[c1][::2]:
                for lat2, lon2, _ in corr_pts[c2][::2]:
                    if abs(lat1 - lat2) < 0.015 and abs(lon1 - lon2) < 0.015:
                        connected = True
                        break
                if connected:
                    break
            if connected:
                adj[c1].add(c2)
                adj[c2].add(c1)
    visited = {cids[0]}
    q = deque([cids[0]])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if v not in visited:
                visited.add(v)
                q.append(v)
    assert visited == expected_corridors, f"[{slug}] Disconnected corridors: {expected_corridors - visited}"


@pytest.mark.parametrize(
    "slug,json_path,expected_corridors,min_km,max_km,min_stations,min_sl,min_trains",
    DIVISIONS,
    ids=[d[0] for d in DIVISIONS],
)
def test_division_dem_gradients_and_switches(
    slug, json_path, expected_corridors, min_km, max_km, min_stations, min_sl, min_trains
):
    data = json.loads(json_path.read_text(encoding="utf-8"))
    n_tc = len(data["circuits"])
    for fs in data["facing_switches"]:
        assert 0 <= fs["from"] < n_tc and 0 <= fs["normal_to"] < n_tc and 0 <= fs["reverse_to"] < n_tc
    for ts in data["trailing_switches"]:
        assert 0 <= ts["normal_from"] < n_tc and 0 <= ts["reverse_from"] < n_tc and 0 <= ts["to"] < n_tc

    nonzero_grades = 0
    for c in data["circuits"]:
        if abs(c["grade"]) > 1e-6:
            nonzero_grades += 1
        is_yard = c["station_id"] is not None or c["kind"] in ("Loop", "SwitchZone")
        if is_yard:
            assert abs(c["grade"]) <= 0.0025 + 1e-6, f"[{slug}] Yard grade > 1:400: {c['grade']}"
        else:
            assert abs(c["grade"]) <= 0.02 + 1e-6, f"[{slug}] Mainline grade > 2.0%: {c['grade']}"
    assert nonzero_grades >= 50, f"[{slug}] Suspiciously flat DEM grades: {nonzero_grades}"


@pytest.mark.parametrize(
    "slug,json_path,expected_corridors,min_km,max_km,min_stations,min_sl,min_trains",
    DIVISIONS,
    ids=[d[0] for d in DIVISIONS],
)
def test_division_gtfs_timetable_integrity(
    slug, json_path, expected_corridors, min_km, max_km, min_stations, min_sl, min_trains
):
    data = json.loads(json_path.read_text(encoding="utf-8"))
    st_ids = {s["id"] for s in data["stations"]}
    tt = data["timetable"]
    assert len(tt) >= min_trains

    for svc in tt:
        assert svc["corridor"] in expected_corridors
        stops = svc["stops"]
        assert len(stops) >= 2
        prev_ch = -1.0
        for st in stops:
            assert st["station_id"] in st_ids
            assert st["chainage_m"] > prev_ch
            prev_ch = st["chainage_m"]


def test_phase7_1_no_artificial_caps_and_quadruple_trunks():
    """Verify no artificial 32/110 per-corridor caps remain and quadruple trunks have 4 disjoint tracks."""
    quad_map = {
        "howrah_division_full": ("hwh_bdc_bwn_main", "she_tak_gogt", 50, 250),
        "sealdah_division": ("sdah_rha_gede", "brp_lkpr_nmka", 50, 250),
        "kharagpur_division": ("hwh_kgp_rhe_main", None, 0, 200),
    }
    for slug, json_path, *_ in DIVISIONS:
        data = json.loads(json_path.read_text(encoding="utf-8"))
        quad_cid, busy_sl_cid, min_sl_trains, min_quad_trains = quad_map[slug]

        # 1. Quadruple trunk must have 4 distinct directional tracks with disjoint circuits
        routes = data["corridor_routes"]
        keys = [f"{quad_cid}Up", f"{quad_cid}Down", f"{quad_cid}_slowUp", f"{quad_cid}_slowDown"]
        for k in keys:
            assert k in routes and len(routes[k]) >= 10, f"[{slug}] Missing quadruple track {k}"
        sets = [set(routes[k]) for k in keys]
        for i in range(4):
            for j in range(i + 1, 4):
                assert sets[i].isdisjoint(sets[j]), f"[{slug}] Overlapping circuits between {keys[i]} and {keys[j]}"

        # 2. Verify uncapped train counts exceed old 32 (single-line) and 110 (double-line) plateaus
        by_corr = defaultdict(int)
        for svc in data["timetable"]:
            by_corr[svc["corridor"]] += 1
        assert by_corr[quad_cid] >= min_quad_trains, (
            f"[{slug}] {quad_cid} has only {by_corr[quad_cid]} trains (< {min_quad_trains})"
        )
        if busy_sl_cid is not None:
            assert by_corr[busy_sl_cid] >= min_sl_trains, (
                f"[{slug}] {busy_sl_cid} has only {by_corr[busy_sl_cid]} trains (< {min_sl_trains})"
            )


def test_phase8_greater_kolkata_mega_network():
    """Verify the unified 34-corridor, 3-division, 2-zone Greater Kolkata Mega-Network."""
    mega_json = ROOT / "data" / "corridors" / "greater_kolkata_mega.json"
    assert mega_json.exists(), f"Missing {mega_json}"
    data = json.loads(mega_json.read_text(encoding="utf-8"))

    lens = data["corridor_lengths_m"]
    assert len(lens) == 34, f"Expected 34 physical corridors, got {len(lens)}"
    total_km = sum(lens.values()) / 1000.0
    assert total_km >= 2350.0, f"Expected >= 2,350 km, got {total_km:.2f}"
    assert len(data["stations"]) >= 550
    assert len(data["single_line_sections"]) >= 100

    # Verify 1 single connected component across all 34 physical corridors
    cids = list(lens.keys())
    adj = defaultdict(set)
    corr_pts = {c: data["corridor_centerlines"][c] for c in cids}
    for i in range(len(cids)):
        for j in range(i + 1, len(cids)):
            c1, c2 = cids[i], cids[j]
            connected = False
            for lat1, lon1, _ in corr_pts[c1][::2]:
                for lat2, lon2, _ in corr_pts[c2][::2]:
                    if abs(lat1 - lat2) < 0.015 and abs(lon1 - lon2) < 0.015:
                        connected = True
                        break
                if connected:
                    break
            if connected:
                adj[c1].add(c2)
                adj[c2].add(c1)
    visited = {cids[0]}
    q = deque([cids[0]])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if v not in visited:
                visited.add(v)
                q.append(v)
    assert visited == set(cids), f"Disconnected corridors: {set(cids) - visited}"

    # Verify all 4 cross-division/cross-zone interchanges connect >= 2 divisions/corridors
    assert "adl_dkae_accl" in lens and lens["adl_dkae_accl"] >= 12_000.0
    assert "dkae_cc_link" in lens and lens["dkae_cc_link"] >= 12_000.0
    for inter_corr in ("hwh_bwn_chord", "bdc_nh_branch", "dkae_cc_link", "adl_dkae_accl"):
        assert len(adj[inter_corr]) >= 2, f"Interchange {inter_corr} degree < 2: {adj[inter_corr]}"

    # Verify cross-division through-routes & non-ghat DEM grade bound <= 0.0060
    routes = data["corridor_routes"]
    for thru in ("sdah_dkae_bwn_thru", "sdah_nh_bdc_bwn_thru", "kgp_adl_dkae_bwn_thru", "kgp_adl_dkae_rha_thru"):
        assert f"{thru}Up" in routes and f"{thru}Down" in routes

    nonzero_grades = 0
    for c in data["circuits"]:
        if abs(c["grade"]) > 1e-6:
            nonzero_grades += 1
        assert abs(c["grade"]) <= 0.0060 + 1e-6, f"Non-ghat grade > 0.0060: {c['grade']}"
    assert nonzero_grades >= 200
