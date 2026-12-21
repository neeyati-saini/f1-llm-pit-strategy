import numpy as np
import pandas as pd

from app import pitwall_data as P


def laps(rows):
    """rows: (driver, lap, lap_time, start, compound, stint, pit_in, track_status)"""
    df = pd.DataFrame(rows, columns=["driver", "lap", "lap_time_s", "lap_start_s", "compound", "stint", "pit_in", "track_status"])
    df["team"] = "McLaren"
    df["deleted"] = False
    df["pit_out"] = False
    df["tyre_life"] = df["lap"].astype(float)
    df["position"] = np.nan
    df["status"] = "Finished"
    df["rainfall"] = False
    df["air_temp"] = 20.0
    df["track_temp"] = 30.0
    df["humidity"] = 50.0
    return df


def two_cars():
    # A: laps of 90, 90, 90 starting at 0. B: starts level, laps 91, 90, 95 (pits on lap 3).
    return laps([("A", 1, 90, 0, "MEDIUM", 1, False, "1"), ("A", 2, 90, 90, "MEDIUM", 1, False, "1"), ("A", 3, 90, 180, "MEDIUM", 1, False, "1"),
                 ("B", 1, 91, 0, "MEDIUM", 1, False, "1"), ("B", 2, 90, 91, "MEDIUM", 1, False, "1"), ("B", 3, 95, 181, "MEDIUM", 1, True, "1")])


def test_gap_and_interval_known_answer():
    t = P.timing_tower(two_cars(), 3)
    a, b = t.iloc[0], t.iloc[1]
    assert a["driver"] == "A" and a["gap_s"] == 0
    assert b["driver"] == "B" and abs(b["gap_s"] - 6.0) < 1e-9 and abs(b["interval_s"] - 6.0) < 1e-9  # 181+95 - 270
    assert b["stops"] == 1 and b["pit"]


def test_gap_after_lap_1_and_lapped_car():
    t = P.timing_tower(two_cars(), 1)
    assert t.iloc[1]["gap_s"] == 1.0
    d = two_cars()
    d = d[~((d["driver"] == "B") & (d["lap"] == 3))]  # B has completed only 2 laps when A has 3
    t = P.timing_tower(d, 3)
    assert t.iloc[1]["laps_down"] == 1 and np.isnan(t.iloc[1]["gap_s"]) and P.fmt_gap(t.iloc[1]) == "+1 LAP"


def test_tower_never_uses_future_laps():
    d = two_cars()
    d2 = d.copy()
    late = d2["lap"] > 2
    d2.loc[late, ["lap_time_s", "lap_start_s"]] = 999.0
    d2.loc[late, "compound"] = "WET"
    a, b = P.timing_tower(d, 2), P.timing_tower(d2, 2)
    pd.testing.assert_frame_equal(a, b)
    assert P.race_events(d, 2) == P.race_events(d2, 2)
    pd.testing.assert_frame_equal(P.tyre_segments(d, 2), P.tyre_segments(d2, 2))


def test_last_lap_colours():
    d = two_cars()
    t = P.timing_tower(d, 2).set_index("driver")
    assert t.loc["A", "last_kind"] == "overall" and t.loc["B", "last_kind"] in ("overall", "pb")


def test_tyre_segments():
    d = laps([("A", 1, 90, 0, "SOFT", 1, False, "1"), ("A", 2, 90, 90, "SOFT", 1, True, "1"), ("A", 3, 99, 180, "HARD", 2, False, "1")])
    s = P.tyre_segments(d, 3)
    assert list(s["compound"]) == ["SOFT", "HARD"] and list(s["start"]) == [1, 3] and list(s["end"]) == [2, 3]
    assert len(P.tyre_segments(d, 2)) == 1


def test_event_feed_and_status():
    d = laps([("A", 1, 90, 0, "SOFT", 1, False, "1"), ("A", 2, 100, 90, "SOFT", 1, False, "14"), ("A", 3, 120, 190, "SOFT", 1, True, "4"),
              ("A", 4, 100, 310, "HARD", 2, False, "1"),
              ("B", 1, 91, 0, "SOFT", 1, False, "1"), ("B", 2, 100, 91, "SOFT", 1, False, "14"), ("B", 3, 120, 191, "SOFT", 1, False, "4"),
              ("B", 4, 100, 311, "SOFT", 1, False, "1")])
    st = P.track_status_by_lap(d).set_index("lap")["status"]
    assert list(st) == ["CLEAR", "SC", "SC", "CLEAR"]
    texts = [e["text"] for e in P.race_events(d, 4)]
    assert "SAFETY CAR" in texts and "SAFETY CAR ENDED" in texts
    assert any(t.startswith("A IN THE PITS for HARD") for t in texts)
    assert any(t.startswith("FASTEST LAP: A 1:40.000") for t in texts)
    assert not any("SAFETY CAR" in e["text"] for e in P.race_events(d, 1))


def test_local_yellow_is_not_a_safety_car():
    d = laps([("A", 1, 90, 0, "SOFT", 1, False, "12"), ("B", 1, 91, 0, "SOFT", 1, False, "1"), ("C", 1, 92, 0, "SOFT", 1, False, "1")])
    assert P.track_status_by_lap(d).iloc[0]["status"] == "YELLOW"


def case_row(**kw):
    base = {"decision_lap": 10, "total_laps": 50, "tier": "clean", "setup0_lap": 17, "setup1_lap": 21, "setup1_compound": "HARD",
            "setup1_rule": "search", "actual_lap": 25, "window_lo": 22.0, "window_hi": 28.0, "window_reliable": True,
            "hindsight_lap": 23.0}
    return pd.Series(base | kw)


ANS = pd.DataFrame({"setup": [2, 3], "repeat": [0, 0], "status": ["ok", "ok"], "pit_lap": [20, 21], "compound": ["HARD", "HARD"],
                    "confidence": [0.7, 0.8], "reasoning": ["r2", "r3"], "cited_figures": [[], []]})


def test_advisor_payload_is_empty_before_decision_lap():
    p = P.advisor_payload(case_row(), ANS, 9)
    assert p == {"state": "locked", "decision_lap": 10}          # nothing else: no laps, no tier, no reference
    assert P.advisor_markers(p) == []


def test_advisor_payload_reveals_in_order():
    p = P.advisor_payload(case_row(), ANS, 10)
    assert p["state"] == "open" and p["reference"] is None and p["setup1"]["lap"] == 21 and set(p["llm"]) == {2, 3}
    assert "actual" not in str(P.advisor_markers(p))
    p = P.advisor_payload(case_row(), ANS, 24)
    assert p["reference"] is None                                # actual lap 25 not reached yet
    p = P.advisor_payload(case_row(), ANS, 25)
    assert p["reference"]["actual_lap"] == 25 and p["reference"]["window"] == (22.0, 28.0) and p["reference"]["hindsight"] == 23.0
    assert {m["label"] for m in P.advisor_markers(p)} >= {"S0", "S1", "S2", "S3", "ACTUAL"}


def test_advisor_no_case_and_adverse_has_no_hindsight():
    assert P.advisor_payload(None, None, 30) == {"state": "no_case"}
    p = P.advisor_payload(case_row(tier="adverse"), ANS, 30)
    assert p["reference"]["hindsight"] is None


def test_degradation_view_ignores_future_laps():
    from src.config import load_config
    cfg = load_config()
    rows = [("A", l, 90 + 0.1 * l, 90.0 * (l - 1), "MEDIUM", 1, False, "1") for l in range(1, 21)]
    d = laps(rows)
    d["total_laps"] = 20
    d["is_lap1"] = d["lap"] == 1
    v1 = P.degradation_view(d, "A", 10, cfg)
    d2 = d.copy()
    d2.loc[d2["lap"] > 10, "lap_time_s"] = 500.0
    v2 = P.degradation_view(d2, "A", 10, cfg)
    assert v1["fit"] == v2["fit"] and abs(v1["fit"]["slope"] - 0.1 - 0.0) < 0.2
