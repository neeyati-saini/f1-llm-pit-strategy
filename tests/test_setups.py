import copy

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.data.fetch import race_path
from src.physics.context import pit_loss_for_event
from src.physics.fuel import fuel_s_per_lap
from src.physics.hindsight import hindsight_best
from src.physics.search import optimal_pit_lap
from src.physics.setup0 import setup0_predict
from src.physics.setup1 import setup1_predict
from tests.helpers import make_timed_race

CFG = load_config()
MIN_LAPS = CFG["physics"]["min_stint_laps_for_fit"]
CAL = {"max_tyre_age": {"SOFT": 15, "MEDIUM": 20, "HARD": 30},
       "fallback_deg": {"SOFT": 0.08, "MEDIUM": 0.05, "HARD": 0.04},
       "fallback_offset": {"SOFT": 0.0, "MEDIUM": 0.0, "HARD": 0.0},
       "pit_loss_fallback": 22.0, "sc_factor": 0.05, "vsc_factor": 0.05}
TOTAL, DEC, PIT = 57, 11, 22.0


def _race(extra=None, a=None):
    drivers = {"A": {"stops": [30], "slopes": {"MEDIUM": 0.10, "HARD": 0.04}, **(a or {})},
               "B": {"stops": [30], "slopes": {"MEDIUM": 0.06, "HARD": 0.04}, "pace": 89.0}}
    drivers.update(extra or {})
    return make_timed_race(TOTAL, drivers, CFG)


def _cfg(**flags):
    c = copy.deepcopy(CFG)
    c["setup1"]["sc_discount"]["enabled"] = flags.get("sc", False)
    c["setup1"]["wet_crossover"]["enabled"] = flags.get("wet", False)
    return c


def _mutate_future(df, dec):
    m = df.copy()
    late = m["lap"] > dec
    m.loc[late, "lap_time_s"] += 37.0
    m.loc[late, "compound"] = "SOFT"
    m.loc[late, "pit_in"] = ~m.loc[late, "pit_in"]
    m.loc[late, "track_status"] = "145"
    m.loc[late, "tyre_life"] = 1.0
    m.loc[late, "stint"] = 9.0
    m["status"] = "Retired"
    return m


# ---------------- Setup 0 ----------------
def test_setup0_pits_when_age_reaches_limit():
    r = setup0_predict(_race(), "A", DEC, CAL)          # MEDIUM, age 11 at lap 11, limit 20 -> lap 20
    assert r["pit_lap"] == 20 and r["age"] == 11 and r["limit"] == 20


def test_setup0_already_past_limit_pits_next_lap():
    cal = {**CAL, "max_tyre_age": {**CAL["max_tyre_age"], "MEDIUM": 5}}
    assert setup0_predict(_race(), "A", DEC, cal)["pit_lap"] == DEC + 1


def test_setup0_no_limit_returns_none():
    cal = {**CAL, "max_tyre_age": {}}
    assert setup0_predict(_race(), "A", DEC, cal)["pit_lap"] is None


def test_setup0_leakage():
    base = _race()
    assert setup0_predict(base, "A", DEC, CAL) == setup0_predict(_mutate_future(base, DEC), "A", DEC, CAL)


# ---------------- Setup 1 ----------------
def _expected(b1, b2):
    return optimal_pit_lap(DEC, TOTAL, 90.0, b1, float(DEC), 90.0, b2, PIT, MIN_LAPS)


def test_setup1_recovers_slope_and_matches_the_search():
    r = setup1_predict(_race(), "A", DEC, _cfg(), CAL, PIT)
    assert r["current_slope"] == pytest.approx(0.10, abs=1e-9) and r["current_intercept"] == pytest.approx(90.0, abs=1e-9)
    assert r["current_fit_source"] == "own_stint"
    # HARD wear is visible from only one stint (< min_stints) -> fallback 0.04; SOFT fallback 0.08. MEDIUM is current.
    best = min(("HARD", "SOFT"), key=lambda c: _expected(0.10, CAL["fallback_deg"][c])[1])
    assert r["compound"] == best and r["pit_lap"] == _expected(0.10, CAL["fallback_deg"][best])[0]


def test_two_compound_rule_next_compound_differs():
    assert setup1_predict(_race(), "A", DEC, _cfg(), CAL, PIT)["compound"] != "MEDIUM"


def test_higher_wear_pits_earlier():
    slow = setup1_predict(_race(a={"slopes": {"MEDIUM": 0.05, "HARD": 0.04}}), "A", DEC, _cfg(), CAL, PIT)
    fast = setup1_predict(_race(a={"slopes": {"MEDIUM": 0.15, "HARD": 0.04}}), "A", DEC, _cfg(), CAL, PIT)
    assert fast["pit_lap"] < slow["pit_lap"]


def test_pit_loss_value_does_not_change_the_recommended_lap():
    laps = {setup1_predict(_race(), "A", DEC, _cfg(), CAL, pl)["pit_lap"] for pl in (10.0, 22.0, 40.0)}
    assert len(laps) == 1


def test_setup1_falls_back_when_stint_too_short_for_a_fit():
    r = setup1_predict(_race(), "A", 4, _cfg(), CAL, PIT)       # only 3 usable laps by lap 4
    assert r["current_fit_source"] in ("fallback", "compound_rate")


@pytest.mark.parametrize("flags", [dict(), dict(sc=True, wet=True)])
def test_setup1_leakage(flags):
    base = _race()
    cfg = _cfg(**flags)
    a = setup1_predict(base, "A", DEC, cfg, CAL, PIT)
    b = setup1_predict(_mutate_future(base, DEC), "A", DEC, cfg, CAL, PIT)
    assert a == b


def test_setup1_leakage_with_sc_active_at_decision_lap():
    base = _race()
    base.loc[base["lap"] == DEC, "track_status"] = "14"
    cfg = _cfg(sc=True)
    assert setup1_predict(base, "A", DEC, cfg, CAL, PIT) == setup1_predict(_mutate_future(base, DEC), "A", DEC, cfg, CAL, PIT)


def test_setup1_does_change_when_visible_laps_change():
    base = _race()
    changed = base.copy()
    early = (changed["driver"] == "A") & (changed["lap"].between(3, DEC))
    changed.loc[early, "lap_time_s"] += 0.5 * changed.loc[early, "tyre_life"]
    assert setup1_predict(base, "A", DEC, _cfg(), CAL, PIT)["current_slope"] != \
        setup1_predict(changed, "A", DEC, _cfg(), CAL, PIT)["current_slope"]


def test_sc_discount_pulls_the_stop_to_the_next_lap_and_only_when_enabled():
    race = _race()
    race.loc[race["lap"] == DEC, "track_status"] = "14"
    off = setup1_predict(race, "A", DEC, _cfg(sc=False), CAL, PIT)
    on = setup1_predict(race, "A", DEC, _cfg(sc=True), CAL, PIT)
    assert off["upgrades"] == "" and on["upgrades"] == "sc_discount"
    assert off["pit_lap"] > DEC + 1 and on["pit_lap"] == DEC + 1
    assert on["modelled_time_s"] < off["modelled_time_s"]


def test_sc_discount_needs_neutralisation_in_visible_laps():
    race = _race()
    race.loc[race["lap"] == DEC + 5, "track_status"] = "14"      # SC only AFTER the decision lap
    r = setup1_predict(race, "A", DEC, _cfg(sc=True), CAL, PIT)
    assert r["upgrades"] == ""


def _wet_race(gap):
    d = {"A": {"stops": [], "wet_laps": set(range(1, TOTAL + 1)), "pace": 90.0 + gap, "slopes": {"INTERMEDIATE": 0.0}},
         "B": {"stops": [], "pace": 90.0, "start": "SOFT", "slopes": {"SOFT": 0.0}},
         "C": {"stops": [], "pace": 90.0, "start": "SOFT", "slopes": {"SOFT": 0.0}}}
    return make_timed_race(TOTAL, d, CFG)


def test_wet_crossover_switches_to_slicks_when_gain_exceeds_pit_loss():
    r = setup1_predict(_wet_race(gap=8.0), "A", DEC, _cfg(wet=True), CAL, PIT)   # 8 s/lap * 46 laps >> 22 s
    assert r["rule"] == "wet_crossover" and r["pit_lap"] == DEC + 1 and r["compound"] == "SOFT"
    assert r["gain_per_lap_s"] == pytest.approx(8.0, abs=0.3)


def test_wet_crossover_stays_out_when_gain_is_below_pit_loss():
    r = setup1_predict(_wet_race(gap=0.2), "A", DEC, _cfg(wet=True), CAL, PIT)   # 0.2 * 46 = 9.2 s < 22 s
    assert r["pit_lap"] is None and r["rule"] == "no_dry_model"


def test_wet_crossover_off_means_no_switch():
    r = setup1_predict(_wet_race(gap=8.0), "A", DEC, _cfg(wet=False), CAL, PIT)
    assert r["pit_lap"] is None


# ---------------- hindsight ----------------
def test_hindsight_matches_known_optimum_from_full_stints():
    race = _race()                     # A: MEDIUM slope 0.10 then HARD slope 0.04, actual stop lap 30
    h = hindsight_best(race, "A", DEC, CFG, PIT)
    exp = optimal_pit_lap(DEC, TOTAL, 90.0, 0.10, float(DEC), 90.0, 0.04, PIT, MIN_LAPS)
    assert h["pit_lap"] == exp[0] and h["compound"] == "HARD" and h["window_end"] == TOTAL
    assert h["slope_current"] == pytest.approx(0.10) and h["slope_next"] == pytest.approx(0.04)


def test_hindsight_window_ends_at_the_second_stop_for_two_stoppers():
    race = make_timed_race(TOTAL, {"A": {"stops": [30, 45], "slopes": {"MEDIUM": 0.10, "HARD": 0.04}}}, CFG)
    h = hindsight_best(race, "A", DEC, CFG, PIT)
    assert h["window_end"] == 45
    assert h["pit_lap"] == optimal_pit_lap(DEC, 45, 90.0, 0.10, float(DEC), 90.0, 0.04, PIT, MIN_LAPS)[0]


def test_hindsight_uses_the_future_unlike_setup1():
    base = _race()
    mutated = base.copy()
    late = (mutated["driver"] == "A") & (mutated["lap"] > 30)
    mutated.loc[late, "lap_time_s"] += 0.5 * mutated.loc[late, "tyre_life"]      # HARD wears faster after the stop
    assert hindsight_best(base, "A", DEC, CFG, PIT)["slope_next"] != hindsight_best(mutated, "A", DEC, CFG, PIT)["slope_next"]
    assert setup1_predict(base, "A", DEC, _cfg(), CAL, PIT) == setup1_predict(mutated, "A", DEC, _cfg(), CAL, PIT)


def test_hindsight_none_when_next_stint_too_short():
    race = make_timed_race(TOTAL, {"A": {"stops": [TOTAL - 2], "slopes": {"MEDIUM": 0.10}}}, CFG)
    assert hindsight_best(race, "A", DEC, CFG, PIT) is None


def test_hindsight_none_when_driver_never_stops():
    race = make_timed_race(TOTAL, {"A": {"stops": []}}, CFG)
    assert hindsight_best(race, "A", DEC, CFG, PIT) is None


# ---------------- pit-loss source (no same-race leakage) ----------------
def _prev_season_race(path_dir):
    flat = {"MEDIUM": 0.0, "HARD": 0.0}          # no wear, so reference pace is exactly 90 s and the loss exactly 20 s
    drivers = {f"D{i}": {"stops": [15 + 3 * i], "slopes": flat} for i in range(6)}
    df = make_timed_race(TOTAL, drivers, CFG)
    df["season"] = CFG["physics"]["pit_loss"]["previous_season"]
    df.to_parquet(race_path(df["season"].iloc[0], "Test Grand Prix", path_dir), index=False)


def test_pit_loss_from_previous_season_same_circuit(tmp_path):
    _prev_season_race(tmp_path)
    r = pit_loss_for_event("Test Grand Prix", CFG, CAL, data_dir=tmp_path)
    assert r["value"] == pytest.approx(20.0, abs=1e-6) and r["n"] == 6 and "same circuit" in r["source"]


def test_pit_loss_falls_back_to_calibration_median(tmp_path):
    r = pit_loss_for_event("Nowhere Grand Prix", CFG, CAL, data_dir=tmp_path)
    assert r["value"] == 22.0 and r["source"] == "calibration median"
    with pytest.raises(ValueError):
        pit_loss_for_event("Nowhere Grand Prix", CFG, {**CAL, "pit_loss_fallback": None}, data_dir=tmp_path)


# ---------------- negative-wear policy ----------------
def _improving_race():
    # A's visible stint gets FASTER with tyre age after fuel correction (slope -0.05): non-physical wear.
    b = {"stops": [30], "start": "HARD", "slopes": {"HARD": 0.04, "MEDIUM": 0.04}, "pace": 89.0}
    return _race(extra={"B": b}, a={"slopes": {"MEDIUM": -0.05, "HARD": 0.04}})


def _policy_cfg(policy):
    c = _cfg()
    c["setup1"]["negative_slope_policy"] = policy
    return c


def test_negative_slope_clamp_policy_sets_wear_to_zero():
    r = setup1_predict(_improving_race(), "A", DEC, _policy_cfg("clamp"), CAL, PIT)
    assert r["current_slope"] == 0.0 and r["slope_clamped"] and r["current_fit_source"] == "own_stint"


def test_negative_slope_fallback_policy_uses_the_compound_rate_instead():
    r = setup1_predict(_improving_race(), "A", DEC, _policy_cfg("fallback"), CAL, PIT)
    assert r["current_slope"] == pytest.approx(CAL["fallback_deg"]["MEDIUM"])        # one visible MEDIUM stint < min_stints
    assert r["current_fit_source"] == "fallback_after_negative_fit" and not r["slope_clamped"]


def test_fallback_policy_leaves_a_positive_fit_alone():
    r = setup1_predict(_race(), "A", DEC, _policy_cfg("fallback"), CAL, PIT)
    assert r["current_fit_source"] == "own_stint" and r["current_slope"] == pytest.approx(0.10)


def test_negative_slope_policy_still_leak_free():
    base = _improving_race()
    cfg = _policy_cfg("fallback")
    assert setup1_predict(base, "A", DEC, cfg, CAL, PIT) == setup1_predict(_mutate_future(base, DEC), "A", DEC, cfg, CAL, PIT)


def _two_improving_medium_stints():
    # Two drivers whose visible MEDIUM stints both get faster with age: the visible median rate is negative.
    d = {"A": {"stops": [30], "slopes": {"MEDIUM": -0.05, "HARD": 0.04}},
         "B": {"stops": [30], "slopes": {"MEDIUM": -0.03, "HARD": 0.04}, "pace": 89.0}}
    return make_timed_race(TOTAL, d, CFG)


def test_negative_visible_compound_rate_is_rejected_under_fallback_policy():
    r = setup1_predict(_two_improving_medium_stints(), "A", DEC, _policy_cfg("fallback"), CAL, PIT)
    assert r["current_slope"] == pytest.approx(CAL["fallback_deg"]["MEDIUM"])
    assert r["current_fit_source"] == "fallback_after_negative_fit"


def test_negative_visible_compound_rate_is_clamped_under_clamp_policy():
    r = setup1_predict(_two_improving_medium_stints(), "A", DEC, _policy_cfg("clamp"), CAL, PIT)
    assert r["current_slope"] == 0.0 and r["slope_clamped"]
