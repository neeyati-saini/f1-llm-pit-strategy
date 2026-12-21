import copy
import inspect

import numpy as np
import pandas as pd
import pytest

from src.config import ROOT, load_config
from src.data import practice as P
from src.physics.fuel import fuel_s_per_lap
from src.physics.setup1 import setup1_predict
from src.physics import setup1b as S1B
from tests.test_setups import CAL, DEC, PIT, TOTAL, _cfg, _mutate_future, _race

CFG = load_config()
EXTRA = {"prior_sources", "prior_values", "prior_n_runs"}


def _prac(rows):
    """rows: dicts with driver, stint, compound, laps (list of lap times), start_lap=1, slow_idx=(), gap_idx=(), out=False, inn=False."""
    out = []
    for r in rows:
        lap = r.get("start_lap", 1)
        for i, t in enumerate(r["laps"]):
            out.append({"driver": r["driver"], "lap": lap + i, "lap_time_s": np.nan if i in r.get("gap_idx", ()) else t,
                        "compound": r["compound"], "tyre_life": float(i + 1), "stint": float(r["stint"]),
                        "pit_in": bool(r.get("inn") and i == len(r["laps"]) - 1), "pit_out": bool(r.get("out") and i == 0),
                        "deleted": i in r.get("deleted_idx", ())})
    return pd.DataFrame(out)


def _linear(n, base=90.0, slope=0.0):
    return [base + slope * i for i in range(n)]


# ---------------- long-run detector ----------------
def test_long_runs_detector_known_cases():
    rows = [
        {"driver": "A", "stint": 1, "compound": "MEDIUM", "laps": _linear(8), "out": True, "inn": True},       # laps 2..7 -> run of 6
        {"driver": "B", "stint": 1, "compound": "MEDIUM", "laps": _linear(4)},                                 # too short
        {"driver": "C", "stint": 1, "compound": "MEDIUM", "laps": _linear(7), "gap_idx": (3,)},                # split 3 + 3
        {"driver": "D", "stint": 1, "compound": "HARD", "laps": _linear(7)[:3] + [120.0] + _linear(7)[4:]},    # one slow lap dropped -> 6 left
        {"driver": "E", "stint": 1, "compound": "HARD", "laps": _linear(5)[:2] + [120.0] + _linear(5)[3:]},    # slow lap leaves 4 -> no run
        {"driver": "F", "stint": 1, "compound": "SOFT", "laps": _linear(6), "deleted_idx": (2,)},              # deleted lap splits 2 + 3
        {"driver": "G", "stint": 1, "compound": "WET", "laps": _linear(9)},                                    # not a slick
    ]
    runs = S1B.long_runs(_prac(rows), 5, 1.07)
    by = {r["driver"]: r for r in runs}
    assert set(by) == {"A", "D"}
    assert by["A"]["n_laps"] == 6 and by["D"]["n_laps"] == 6 and 120.0 not in by["D"]["times"]


# ---------------- slope + k ----------------
def test_wear_slope_adds_the_fuel_effect_back():
    wear, k = 0.08, fuel_s_per_lap(66, CFG)
    run = {"ages": np.arange(1, 9, dtype=float), "times": 90.0 + (wear - k) * np.arange(1, 9)}   # raw slope = wear - k (fuel burn)
    assert S1B.run_slope(run, k) == pytest.approx(wear, abs=1e-9)


def test_practice_prior_median_clamp_and_min_runs():
    k = fuel_s_per_lap(TOTAL, CFG)
    rows = []
    for i, w in enumerate([0.04, 0.06, 0.10]):       # three MEDIUM runs, three drivers -> usable, median 0.06
        rows.append({"driver": f"M{i}", "stint": 1, "compound": "MEDIUM", "laps": [90 + (w - k) * j for j in range(7)]})
    for i in range(3):                               # three HARD runs with negative wear -> clamped at 0
        rows.append({"driver": f"H{i}", "stint": 1, "compound": "HARD", "laps": [90 + (-0.05 - k) * j for j in range(7)]})
    rows.append({"driver": "S0", "stint": 1, "compound": "SOFT", "laps": [90 + (0.2 - k) * j for j in range(7)]})   # one run: not usable
    pr = S1B.practice_prior(_prac(rows), TOTAL, CFG)
    assert pr["MEDIUM"]["usable"] and pr["MEDIUM"]["median_slope"] == pytest.approx(0.06, abs=1e-9) and pr["MEDIUM"]["n_runs"] == 3
    assert pr["HARD"]["usable"] and pr["HARD"]["median_slope"] == pytest.approx(-0.05, abs=1e-9) and pr["HARD"]["clamped_slope"] == 0.0
    assert not pr["SOFT"]["usable"] and pr["SOFT"]["n_runs"] == 1
    empty = S1B.practice_prior(None, TOTAL, CFG)
    assert not any(v["usable"] for v in empty.values())


def _medium_prior_frame(wear, k):
    return _prac([{"driver": f"M{i}", "stint": 1, "compound": "MEDIUM", "laps": [90 + (wear - k) * j for j in range(7)]} for i in range(3)])


def test_calibration_copy_is_replaced_only_where_usable():
    k = fuel_s_per_lap(TOTAL, CFG)
    pri = S1B.practice_prior(_medium_prior_frame(0.30, k), TOTAL, CFG)
    before = copy.deepcopy(CAL)
    c, src = S1B.calib_with_prior(CAL, pri)
    assert CAL == before                                  # the original calibration is untouched
    assert c["fallback_deg"]["MEDIUM"] == pytest.approx(0.30) and c["fallback_deg"]["HARD"] == CAL["fallback_deg"]["HARD"]
    assert src == {"SOFT": "calibrated", "MEDIUM": "practice", "HARD": "calibrated"}


# ---------------- equals Setup 1 without a prior; changes with one ----------------
def _strip(d):
    return {k: v for k, v in d.items() if k not in EXTRA}


@pytest.mark.parametrize("practice", [None, pd.DataFrame(columns=["driver", "lap", "lap_time_s", "compound", "tyre_life", "stint", "pit_in", "pit_out", "deleted"])])
def test_setup1b_equals_setup1_when_no_practice_prior(practice):
    cfg = _cfg()
    a = setup1_predict(_race(), "A", DEC, cfg, CAL, PIT)
    b = S1B.setup1b_predict(_race(), "A", DEC, cfg, CAL, PIT, practice)
    assert _strip(b) == a and b["prior_sources"] == {"SOFT": "calibrated", "MEDIUM": "calibrated", "HARD": "calibrated"}


def test_setup1b_equals_setup1_when_runs_are_too_few():
    k = fuel_s_per_lap(TOTAL, CFG)
    few = _prac([{"driver": "M0", "stint": 1, "compound": "MEDIUM", "laps": [90 + (0.3 - k) * j for j in range(7)]}])
    assert _strip(S1B.setup1b_predict(_race(), "A", DEC, _cfg(), CAL, PIT, few)) == setup1_predict(_race(), "A", DEC, _cfg(), CAL, PIT)


def test_practice_prior_reaches_setup1_when_the_fit_falls_back():
    """At lap 4 the stint is too short for an own fit, so Setup 1 uses the calibrated prior for the current tyre; Setup 1b uses the practice one."""
    k = fuel_s_per_lap(TOTAL, CFG)
    s1 = setup1_predict(_race(), "A", 4, _cfg(), CAL, PIT)
    s1b = S1B.setup1b_predict(_race(), "A", 4, _cfg(), CAL, PIT, _medium_prior_frame(0.30, k))
    assert s1["current_fit_source"] == "fallback" and s1b["current_fit_source"] == "fallback"
    assert s1["current_slope"] == pytest.approx(CAL["fallback_deg"]["MEDIUM"]) and s1b["current_slope"] == pytest.approx(0.30)
    assert s1b["prior_sources"]["MEDIUM"] == "practice" and s1b["prior_n_runs"]["MEDIUM"] == 3


# ---------------- leakage ----------------
def test_setup1b_prediction_ignores_race_laps_after_the_decision_lap():
    k = fuel_s_per_lap(TOTAL, CFG)
    prac = _medium_prior_frame(0.30, k)
    for dec in (4, DEC):
        base = _race()
        a = S1B.setup1b_predict(base, "A", dec, _cfg(), CAL, PIT, prac)
        b = S1B.setup1b_predict(_mutate_future(base, dec), "A", dec, _cfg(), CAL, PIT, prac)
        assert a == b


def test_prior_is_computed_from_the_practice_frame_alone():
    assert list(inspect.signature(S1B.practice_prior).parameters) == ["practice", "total_laps", "cfg", "fuel_factor"]   # no race frame
    k = fuel_s_per_lap(TOTAL, CFG)
    prac = _medium_prior_frame(0.30, k)
    a = S1B.setup1b_predict(_race(), "A", DEC, _cfg(), CAL, PIT, prac)
    b = S1B.setup1b_predict(_mutate_future(_race(), 2), "A", DEC, _cfg(), CAL, PIT, prac)   # the whole race corrupted after lap 2
    assert a["prior_values"] == b["prior_values"] and a["prior_n_runs"] == b["prior_n_runs"]


def test_every_stored_practice_session_precedes_its_race():
    files = sorted((ROOT / "data" / "practice").glob("*.parquet"))
    scored = [r for r in CFG["races"] if r["scored"]]
    assert len(files) == len(scored), "one practice file per scored race is expected"
    for f in files:
        d = pd.read_parquet(f)
        s, r = pd.Timestamp(d["session_date"].iloc[0]), pd.Timestamp(d["race_date"].iloc[0])
        assert s < r, f"{f.name}: practice {s} is not before the race {r}"
        assert d["session"].iloc[0] in ("FP1", "FP2")


# ---------------- data and results ----------------
def test_build_practice_frame_and_session_choice():
    laps = pd.DataFrame({"Driver": ["AAA", "AAA"], "LapNumber": [1.0, 2.0], "LapTime": pd.to_timedelta([None, 90.5], unit="s"),
                         "Compound": ["soft", "SOFT"], "TyreLife": [1.0, 2.0], "Stint": [1.0, 1.0],
                         "PitInTime": pd.to_timedelta([None, 100], unit="s"), "PitOutTime": pd.to_timedelta([60, None], unit="s"),
                         "Deleted": [None, True]})
    meta = {"event": "X Grand Prix", "season": 2025, "session": "FP2", "session_date": "2025-04-04T09:00:00+00:00", "race_date": "2025-04-06T05:00:00+00:00"}
    d = P.build_practice_frame(laps, meta)
    assert list(d["compound"]) == ["SOFT", "SOFT"] and d["lap_time_s"].iloc[1] == 90.5 and np.isnan(d["lap_time_s"].iloc[0])
    assert list(d["pit_in"]) == [False, True] and list(d["pit_out"]) == [True, False] and list(d["deleted"]) == [False, True]
    assert P.session_for("sprint_qualifying", CFG) == "FP1" and P.session_for("conventional", CFG) == "FP2"


def test_japan_and_saudi_cases_equal_setup1_because_no_practice_prior_is_usable():
    p = ROOT / "results" / "setup1b_cases.csv"
    if not p.exists():
        pytest.skip("run python -m src.experiments.setup1b first")
    c = pd.read_csv(p)
    for race in ("Japanese Grand Prix", "Saudi Arabian Grand Prix"):
        r = c[c["race"] == race]
        assert len(r) and not r["lap_changed"].any() and not r["compound_changed"].any()
        assert (r["setup1_lap"] == r["setup1b_lap"]).all()


def test_scoring_pivot_summary_rows_on_synthetic_frames():
    from src.scoring.setup1b import summary_rows

    acc = pd.DataFrame({"setup": ["1", "1b"] * 1, "basis": ["deterministic"] * 2, "tier": ["clean"] * 2, "n_cases": [3, 3], "mae": [5.0, 7.0],
                        "median_ae": [4.0, 6.0], "pct_within": [0.3, 0.1], "pct_inside_window": [0.5, 0.2], "n_window": [3, 3]})
    sb = pd.DataFrame({"setup": ["1", "1b"], "basis": ["deterministic"] * 2, "tier": ["clean"] * 2, "n_scorable": [3, 3], "n_unscorable": [0, 0],
                       "mean_delta_s": [2.0, 4.0], "median_delta_s": [1.0, 3.0], "wins": [0, 0], "ties": [2, 1], "losses": [1, 2],
                       "mean_lap_offset": [1.0, -2.0], "median_lap_offset": [1.0, -2.0]})
    cases = pd.DataFrame({"tier": ["clean"] * 3, "lap_changed": [True, False, True]})
    out = summary_rows(acc, sb, cases)
    r1b = out[out["setup"] == "1b"].iloc[0]
    assert r1b["mean_gained_s"] == -4.0 and r1b["median_gained_s"] == -3.0 and r1b["n_changed"] == 2 and r1b["mae"] == 7.0
    assert np.isnan(out[out["setup"] == "1"].iloc[0]["n_changed"])
