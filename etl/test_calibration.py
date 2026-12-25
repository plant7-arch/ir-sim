"""Phase 3 Python calibration authenticity tests for hwh_bwn_delay_profile.json."""

import json
from pathlib import Path
import pytest

PROFILE_JSON = Path(__file__).resolve().parent.parent / "data" / "corridors" / "hwh_bwn_delay_profile.json"


@pytest.fixture(scope="module")
def profile():
    assert PROFILE_JSON.exists(), f"Missing delay calibration profile: {PROFILE_JSON}"
    with open(PROFILE_JSON, "r", encoding="utf-8") as f:
        return json.load(f)


def test_delay_profile_authenticity(profile):
    assert profile["schema_version"] == 1
    prov = profile["provenance"]
    assert prov["matched_stop_rows"] >= 1000, (
        f"Expected >= 1000 matched real stop rows, got {prov['matched_stop_rows']}"
    )
    assert prov["matched_trains"] >= 50
    assert "huggingface.co" in prov["url"] or "kaggle.com" in prov["url"]

    assert profile["quantiles"] == [0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]

    # All quantile curves must be monotonically non-decreasing
    for reg in ("Normal", "Monsoon", "WinterFog"):
        for direction in ("Up", "Down"):
            for prio in ("Premium", "Express", "SuburbanEmu"):
                qs = profile["entry_delay_s"][reg][direction][prio]
                assert len(qs) == 7
                assert all(qs[i] <= qs[i + 1] for i in range(6)), (
                    f"Non-monotonic CDF for {reg}/{direction}/{prio}: {qs}"
                )
        dw = profile["dwell_overrun_s"][reg]
        assert len(dw) == 7
        assert all(dw[i] <= dw[i + 1] for i in range(6))

    # WinterFog median and p90 delays must exceed Normal (on DOWN incoming North India Express traffic)
    norm_dn = profile["entry_delay_s"]["Normal"]["Down"]["Express"]
    fog_dn = profile["entry_delay_s"]["WinterFog"]["Down"]["Express"]
    assert fog_dn[2] > norm_dn[2], f"Expected WinterFog p50 ({fog_dn[2]}) > Normal p50 ({norm_dn[2]})"
    assert fog_dn[4] > norm_dn[4], f"Expected WinterFog p90 ({fog_dn[4]}) > Normal p90 ({norm_dn[4]})"
