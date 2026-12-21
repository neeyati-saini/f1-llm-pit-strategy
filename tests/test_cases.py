import copy

import pytest

from src.config import load_config
from src.data.cases import build_cases, decision_lap, visible_laps
from src.data.clean import flag_laps
from tests.helpers import make_race

CFG = load_config()  # fraction 0.20, gap 3, min_drivers 5 at the time of writing; asserts below derive from it


def _cases(total, drivers, cfg=CFG):
    return build_cases(flag_laps(make_race(total, drivers)), cfg).set_index("driver")


def test_decision_lap_rounds_half_up():
    assert decision_lap(57, 0.20) == 11
    assert decision_lap(50, 0.20) == 10
    assert decision_lap(60, 0.20) == 12
    assert decision_lap(62, 0.25) == 16  # 15.5 -> 16, not banker's rounding


def test_first_stop_too_early_boundary():
    gap = CFG["experiment"]["min_gap_after_decision"]
    dec = decision_lap(50, CFG["experiment"]["decision_lap_fraction"])
    c = _cases(50, {"A": {"stops": [dec + gap]}, "B": {"stops": [dec + gap + 1]}})
    assert c.loc["A", "exclusion_reason"] == "first_stop_too_early" and not c.loc["A", "eligible"]
    assert c.loc["B", "exclusion_reason"] == "" and c.loc["B", "eligible"]
    assert c.loc["B", "actual_lap"] == dec + gap + 1


def test_retirement_and_no_stop_are_excluded():
    c = _cases(50, {"R": {"status": "Retired", "stops": [], "laps": 20},
                    "N": {"status": "Finished", "stops": []}})
    assert c.loc["R", "exclusion_reason"] == "no_stop_retired"
    assert c.loc["N", "exclusion_reason"] == "no_stop"


def test_damage_excluded_only_for_non_finishers():
    c = _cases(50, {"D": {"status": "Collision damage", "stops": [25], "laps": 40},
                    "F": {"status": "Finished", "stops": [25]}})
    assert c.loc["D", "exclusion_reason"] == "damage_suspected"
    assert c.loc["F", "eligible"]


def test_lapped_finisher_is_a_finisher():
    c = _cases(50, {"L": {"status": "+1 Lap", "stops": [25]}})
    assert c.loc["L", "eligible"]


def test_tier_adverse_for_sc_in_first_stint_only():
    c = _cases(60, {"SC_IN": {"stops": [25], "sc_laps": {20}},
                    "SC_AFTER": {"stops": [25], "sc_laps": {30}},
                    "WET": {"stops": [25], "wet_laps": {3}},
                    "RAIN": {"stops": [25], "rain_laps": {5}},
                    "DRY": {"stops": [25]}})
    assert c.loc["SC_IN", "tier"] == "adverse" and "sc_vsc_red" in c.loc["SC_IN", "tier_reason"]
    assert c.loc["SC_AFTER", "tier"] == "clean"
    assert c.loc["WET", "tier"] == "adverse" and "wet" in c.loc["WET", "tier_reason"]
    assert c.loc["RAIN", "tier"] == "adverse"
    assert c.loc["DRY", "tier"] == "clean"


def test_adverse_cases_are_still_eligible():
    c = _cases(60, {"X": {"stops": [25], "sc_laps": {20}}})
    assert c.loc["X", "eligible"] and c.loc["X", "tier"] == "adverse"


def test_field_window_known_quantiles():
    drivers = {f"M{i}": {"stops": [s], "team": "Ferrari"} for i, s in enumerate([10, 12, 14, 16, 18])}
    drivers["H"] = {"stops": [30], "start": "HARD"}                      # other compound: not in MEDIUM window
    drivers["S"] = {"stops": [40], "sc_laps": {20}}                       # neutralised first stint: excluded
    c = _cases(60, drivers)
    r = c.loc["M0"]
    assert (r["window_lo"], r["window_median"], r["window_hi"], r["window_n"]) == (12.0, 14.0, 16.0, 5)
    assert r["window_reliable"]
    assert c.loc["H", "window_n"] == 1 and not c.loc["H", "window_reliable"]


def test_field_window_unreliable_with_few_drivers():
    c = _cases(60, {f"M{i}": {"stops": [s]} for i, s in enumerate([10, 12, 14, 16])})
    assert c.loc["M0", "window_n"] == 4 and not c.loc["M0", "window_reliable"]


def test_field_window_exclude_self_option():
    cfg = copy.deepcopy(CFG)
    cfg["references"]["field_window"]["exclude_self"] = True
    c = _cases(60, {f"M{i}": {"stops": [s]} for i, s in enumerate([10, 12, 14, 16, 18])}, cfg)
    assert c.loc["M0", "window_n"] == 4


def test_start_compound_survives_missing_lap1_compound():
    # Miami 2025 had no compound on lap 1; the start compound must come from the next valid lap of the stint.
    c = _cases(60, {"A": {"stops": [25], "start": "HARD", "missing_compound_laps": {1, 2}},
                    "B": {"stops": [25], "start": "HARD"}})
    assert c.loc["A", "start_compound"] == "HARD" and c.loc["B", "start_compound"] == "HARD"
    assert c.loc["A", "window_n"] == 2          # grouped with B, not with a bogus 'NAN' compound


def test_start_compound_none_when_stint_has_no_valid_compound():
    laps = set(range(1, 61))
    c = _cases(60, {"A": {"stops": [25], "missing_compound_laps": laps}})
    assert c.loc["A", "start_compound"] is None or str(c.loc["A", "start_compound"]) == "<NA>"


def test_scope_matches_red_bull_racing_but_not_racing_bulls():
    c = _cases(60, {"V": {"team": "Red Bull Racing", "stops": [25]},
                    "T": {"team": "Racing Bulls", "stops": [25]},
                    "N": {"team": "McLaren", "stops": [25]},
                    "G": {"team": "Ferrari", "stops": [25]}})
    assert c.loc["V", "in_scope_team"] and c.loc["N", "in_scope_team"]
    assert not c.loc["T", "in_scope_team"] and not c.loc["G", "in_scope_team"]


# ---- leakage: nothing after decision_lap may change what a setup sees ----

def test_visible_laps_ignores_everything_after_decision_lap():
    base = flag_laps(make_race(40, {"A": {"stops": [20]}, "B": {"stops": [22]}}))
    dec = 12
    mutated = base.copy()
    late = mutated["lap"] > dec
    mutated.loc[late, "lap_time_s"] += 50.0
    mutated.loc[late, "compound"] = "SOFT"
    mutated.loc[late, "pit_in"] = True
    mutated.loc[late, "track_status"] = "145"
    mutated["status"] = "Retired"
    a, b = visible_laps(base, dec), visible_laps(mutated, dec)
    assert a.equals(b)
    assert a["lap"].max() <= dec


def test_visible_laps_hides_end_of_race_columns():
    v = visible_laps(make_race(40, {"A": {"stops": [20]}}), 10)
    assert "status" not in v.columns and "classified" not in v.columns


def test_compound_unknown_at_decision_lap_is_excluded_but_one_missing_lap_is_not():
    # Miami 2025: no compound recorded for the first part of the race, so no setup can know the tyre.
    dec = decision_lap(60, CFG["experiment"]["decision_lap_fraction"])
    c = _cases(60, {"GAP": {"stops": [40], "missing_compound_laps": set(range(1, dec + 1))},
                    "ONE": {"stops": [40], "missing_compound_laps": {1}},
                    "LATE": {"stops": [40], "missing_compound_laps": set(range(dec + 1, 41))}})
    assert c.loc["GAP", "exclusion_reason"] == "compound_unknown_at_decision_lap" and not c.loc["GAP", "eligible"]
    assert c.loc["ONE", "eligible"] and c.loc["LATE", "eligible"]
