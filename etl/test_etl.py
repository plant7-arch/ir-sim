"""Phase 2 Python ETL integrity & sanity tests for HWH-BWN Chord corridor."""

import json
from pathlib import Path
import pytest

CORRIDOR_JSON = Path(__file__).resolve().parent.parent / "data" / "corridors" / "hwh_bwn_chord.json"


@pytest.fixture(scope="module")
def snapshot():
    assert CORRIDOR_JSON.exists(), f"Missing compiled corridor artifact: {CORRIDOR_JSON}"
    with open(CORRIDOR_JSON, "r", encoding="utf-8") as f:
        return json.load(f)


def test_corridor_geometry_and_dem_sanity(snapshot):
    assert snapshot["schema_version"] == 1

    # 1. Corridor length between 90 km and 105 km
    corridor_len = snapshot["corridor_length_m"]
    assert 90_000.0 <= corridor_len <= 105_000.0, (
        f"Expected HWH-BWN Chord length in [90, 105] km, got {corridor_len / 1000:.2f} km"
    )

    circuits = snapshot["circuits"]
    n = len(circuits)
    assert n > 50, f"Expected > 50 track circuits, got {n}"

    # 2. Zero dangling switches or disconnected circuits
    out_edges = {i: [] for i in range(n)}
    in_edges = {i: [] for i in range(n)}
    for u, v in snapshot["links"]:
        assert 0 <= u < n and 0 <= v < n, f"Dangling link ({u}, {v})"
        out_edges[u].append(v)
        in_edges[v].append(u)

    for fs in snapshot["facing_switches"]:
        for k in ("from", "normal_to", "reverse_to", "point_tc"):
            assert 0 <= fs[k] < n, f"Dangling facing switch ref {k}={fs[k]}"
        out_edges[fs["from"]].extend([fs["normal_to"], fs["reverse_to"]])
        in_edges[fs["normal_to"]].append(fs["from"])
        in_edges[fs["reverse_to"]].append(fs["from"])

    for ts in snapshot["trailing_switches"]:
        for k in ("normal_from", "reverse_from", "to", "point_tc"):
            assert 0 <= ts[k] < n, f"Dangling trailing switch ref {k}={ts[k]}"
        out_edges[ts["normal_from"]].append(ts["to"])
        out_edges[ts["reverse_from"]].append(ts["to"])
        in_edges[ts["to"]].extend([ts["normal_from"], ts["reverse_from"]])

    # Every circuit must be reachable from either up_start_circuit or down_start_circuit
    reachable = set()
    stack = [snapshot["up_start_circuit"], snapshot["down_start_circuit"]]
    while stack:
        cur = stack.pop()
        if cur in reachable:
            continue
        reachable.add(cur)
        stack.extend(out_edges[cur])
    assert len(reachable) == n, f"Disconnected circuits detected: {n - len(reachable)} unreachable"

    # 3. DEM gradient sanity: yards <= 1:400 (0.0025), Gangetic plains corridor <= 1.5% (0.015)
    for idx, c in enumerate(circuits):
        g = abs(c["grade"])
        assert g <= 0.015 + 1e-9, f"Circuit {idx} grade {g:.5f} exceeds 1.5% plains cap"
        if c["station_id"] is not None or c["kind"] in ("Loop", "SwitchZone"):
            assert g <= 0.0025 + 1e-9, (
                f"Station/yard circuit {idx} grade {g:.5f} exceeds 1:400 (0.0025) cap"
            )


def test_gtfs_timetable_path_resolution(snapshot):
    stations = {s["id"]: s for s in snapshot["stations"]}
    corridor_len = snapshot["corridor_length_m"]
    timetable = snapshot["timetable"]

    assert len(timetable) > 0, "Filtered corridor timetable must not be empty"

    national_count = 0
    suburban_count = 0

    for svc in timetable:
        stops = svc["stops"]
        assert len(stops) >= 2, f"Train {svc['train_no']} has fewer than 2 corridor stops"
        if svc["source"] == "national":
            national_count += 1
        elif svc["source"] == "suburban":
            suburban_count += 1

        prev_ch = -1.0
        prev_dep = -1.0
        for st in stops:
            assert st["station_id"] in stations, (
                f"Train {svc['train_no']} references unknown station_id {st['station_id']}"
            )
            ch = st["chainage_m"]
            assert 0.0 <= ch <= corridor_len + 1.0, (
                f"Train {svc['train_no']} stop chainage {ch} out of [0, {corridor_len}]"
            )
            assert ch > prev_ch, (
                f"Train {svc['train_no']} non-monotonic chainage: {prev_ch} -> {ch}"
            )
            assert st["sch_arrival_s"] >= prev_dep - 1.0, (
                f"Train {svc['train_no']} time went backwards: {prev_dep} -> {st['sch_arrival_s']}"
            )
            assert st["sch_departure_s"] >= st["sch_arrival_s"], (
                f"Train {svc['train_no']} departure before arrival at {st['station_code']}"
            )
            prev_ch = ch
            prev_dep = st["sch_departure_s"]

    assert national_count > 0, "Timetable must contain national Express/Superfast trains"
    assert suburban_count > 0, "Timetable must contain Kolkata Suburban EMU trains"
