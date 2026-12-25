"""Phase 5 Mandatory ETL Exit-Gate Tests for the Multi-Corridor Howrah Division."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIV_JSON = ROOT / "data" / "corridors" / "howrah_division.json"


def test_howrah_division_corridor_lengths_and_topology():
    assert DIV_JSON.exists(), f"Missing {DIV_JSON} — run etl/build_howrah_division.py first"
    data = json.loads(DIV_JSON.read_text(encoding="utf-8"))

    assert data["schema_version"] == 1
    lens = data["corridor_lengths_m"]
    assert set(lens.keys()) == {"Chord", "Main", "Tarakeswar"}

    chord_km = lens["Chord"] / 1000.0
    main_km = lens["Main"] / 1000.0
    tak_km = lens["Tarakeswar"] / 1000.0
    total_km = chord_km + main_km + tak_km

    assert 90.0 <= chord_km <= 102.0, f"Chord km out of bounds: {chord_km}"
    assert 100.0 <= main_km <= 115.0, f"Main km out of bounds: {main_km}"
    assert 30.0 <= tak_km <= 42.0, f"Tarakeswar km out of bounds: {tak_km}"
    assert 220.0 <= total_km <= 270.0, f"Total division km out of bounds: {total_km}"

    # Verify multi-platform terminals and SingleLineSections
    assert len(data["terminal_platforms"]["HWH"]) >= 6
    assert len(data["terminal_platforms"]["BWN"]) >= 4
    assert len(data["single_line_sections"]) >= 2

    # Verify all 3 corridor centerlines present
    for key in ("Chord", "Main", "Tarakeswar"):
        assert len(data["corridor_centerlines"][key]) >= 20


def test_howrah_division_gradients_and_section_ids():
    data = json.loads(DIV_JSON.read_text(encoding="utf-8"))
    valid_sections = {"HwhTerminal", "ChordLine", "MainLine", "TarakeswarBranch", "BwnTerminal"}
    seen_sections = set()

    for c in data["circuits"]:
        sec = c["section_id"]
        assert sec in valid_sections, f"Unknown section_id: {sec}"
        seen_sections.add(sec)
        is_yard = c["station_id"] is not None or c["kind"] in ("Loop", "SwitchZone")
        if is_yard:
            assert abs(c["grade"]) <= 0.0025 + 1e-6, f"Yard grade > 1:400: {c['grade']}"
        else:
            assert abs(c["grade"]) <= 0.015 + 1e-6, f"Plains grade > 1.5%: {c['grade']}"

    assert seen_sections == valid_sections


def test_howrah_division_gtfs_timetable_resolution():
    data = json.loads(DIV_JSON.read_text(encoding="utf-8"))
    st_ids = {s["id"] for s in data["stations"]}
    tt = data["timetable"]
    assert 200 <= len(tt) <= 450, f"Unexpected train count: {len(tt)}"

    corridors_seen = set()
    reroutable = 0
    for svc in tt:
        corridors_seen.add(svc["corridor"])
        if svc["reroutable"]:
            reroutable += 1
        stops = svc["stops"]
        assert len(stops) >= 2
        prev_ch = -1.0
        for st in stops:
            assert st["station_id"] in st_ids
            assert st["chainage_m"] > prev_ch
            prev_ch = st["chainage_m"]

    assert corridors_seen == {"Chord", "Main", "Tarakeswar"}
    assert reroutable >= 15, f"Expected >= 15 reroutable non-stop Expresses, got {reroutable}"
