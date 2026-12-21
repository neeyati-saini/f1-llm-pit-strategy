import math

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.data.clean import flag_laps
from src.physics.degradation import compound_rates, fit_line, pooled_compound_model, stint_fits
from src.physics.fuel import add_fuel_correction, fuel_s_per_lap
from src.physics.pitloss import estimate_stop_losses, summarize_green
from src.physics.search import optimal_pit_lap, window_time
from tests.helpers import make_race

CFG = load_config()


# ---------- fuel ----------
def test_fuel_rate_formula():
    cfg = {"physics": {"fuel_effect_s_per_kg": 0.03, "race_fuel_kg": 110}}
    assert fuel_s_per_lap(55, cfg) == pytest.approx(0.06)
    assert fuel_s_per_lap(55, cfg, factor=1.5) == pytest.approx(0.09)


def test_fuel_correction_removes_the_fuel_trend():
    cfg = {"physics": {"fuel_effect_s_per_kg": 0.03, "race_fuel_kg": 110}}
    df = make_race(55, {"A": {"stops": []}})
    k = fuel_s_per_lap(55, cfg)
    df["lap_time_s"] = 90.0 + k * (55 - df["lap"])        # pure fuel effect, no tyre wear
    out = add_fuel_correction(df, cfg)
    assert out["fuel_corr_time_s"].to_numpy() == pytest.approx(np.full(55, 90.0))


# ---------- line fit ----------
def test_fit_line_recovers_known_line():
    age = np.arange(1, 11)
    f = fit_line(age, 90.0 + 0.1 * age)
    assert f["slope"] == pytest.approx(0.1) and f["intercept"] == pytest.approx(90.0)
    assert f["r2"] == pytest.approx(1.0) and f["n"] == 10


def test_fit_line_needs_two_distinct_ages():
    assert fit_line([3, 3, 3], [1, 2, 3]) is None
    assert fit_line([1], [1]) is None


# ---------- search: closed form (the Phase 2 acceptance test) ----------
@pytest.mark.parametrize("d1,d2,N", [(0.05, 0.05, 50), (0.10, 0.04, 57), (0.03, 0.09, 66), (0.08, 0.02, 44)])
def test_optimum_matches_closed_form_for_linear_wear_one_stop(d1, d2, N):
    # Same base pace on both tyres, whole race (decision_lap=0), one stop: continuous optimum L1 = N*d2/(d1+d2).
    p, _ = optimal_pit_lap(0, N, 0.0, d1, 0.0, 0.0, d2, pit_loss=20.0, min_final_stint=1)
    assert abs(p - N * d2 / (d1 + d2)) <= 1.0
    # exact discrete optimum: smallest p with d1*(p+1) >= d2*(N-p)
    assert p == math.ceil((d2 * N - d1) / (d1 + d2))


def test_pit_loss_does_not_move_a_one_stop_optimum():
    args = dict(decision_lap=10, end=57, a1=90.0, b1=0.07, age_dec=10.0, a2=90.0, b2=0.05, min_final_stint=5)
    laps = {optimal_pit_lap(pit_loss=pl, **args)[0] for pl in (0.0, 10.0, 22.0, 60.0)}
    assert len(laps) == 1


def test_window_time_matches_brute_force_sum():
    dec, end, p = 8, 30, 17
    a1, b1, age, a2, b2, pl = 90.0, 0.06, 8.0, 89.5, 0.04, 21.0
    brute = sum(a1 + b1 * (age + (lap - dec)) for lap in range(dec + 1, p + 1)) + pl \
        + sum(a2 + b2 * (lap - p) for lap in range(p + 1, end + 1))
    assert window_time(p, dec, end, a1, b1, age, a2, b2, pl) == pytest.approx(brute)


def test_faster_degrading_current_tyre_pits_earlier():
    kw = dict(decision_lap=10, end=57, a1=90.0, age_dec=10.0, a2=90.0, b2=0.05, pit_loss=21.0, min_final_stint=5)
    slow, _ = optimal_pit_lap(b1=0.04, **kw)
    fast, _ = optimal_pit_lap(b1=0.12, **kw)
    assert fast < slow


def test_search_respects_bounds():
    p, _ = optimal_pit_lap(10, 57, 90.0, 0.5, 10.0, 90.0, 0.01, 20.0, min_final_stint=5)
    assert 11 <= p <= 52
    p2, _ = optimal_pit_lap(10, 12, 90.0, 0.5, 10.0, 90.0, 0.01, 20.0, min_final_stint=5)
    assert p2 == 11     # window too short: only decision_lap+1 is possible


def test_discounted_first_lap_pit_loss_can_pull_the_stop_forward():
    kw = dict(decision_lap=10, end=57, a1=90.0, b1=0.0, age_dec=10.0, a2=90.0, b2=0.0, pit_loss=21.0, min_final_stint=5)
    base, _ = optimal_pit_lap(**kw)                                  # flat wear: all laps tie, earliest wins
    assert base == 11
    kw2 = dict(kw, b1=0.05, b2=0.05)
    normal, _ = optimal_pit_lap(**kw2)
    cheap, _ = optimal_pit_lap(first_lap_pit_loss=1.0, **kw2)
    assert cheap == 11 and normal > 11


# ---------- stint fits and pooled model ----------
def _fit_frame(rows):
    df = pd.DataFrame(rows)
    df["usable_for_fit"] = df.get("usable_for_fit", True)
    return df


def test_stint_fits_use_only_usable_laps_and_min_laps():
    rows = []
    for age in range(1, 9):
        rows.append(dict(driver="A", stint=1, compound="MEDIUM", tyre_life=age, fuel_corr_time_s=90 + 0.1 * age,
                         usable_for_fit=True))
    rows.append(dict(driver="A", stint=1, compound="MEDIUM", tyre_life=9, fuel_corr_time_s=200.0, usable_for_fit=False))
    for age in range(1, 4):                                         # too short a stint
        rows.append(dict(driver="B", stint=1, compound="HARD", tyre_life=age, fuel_corr_time_s=90 + 0.2 * age,
                         usable_for_fit=True))
    f = stint_fits(_fit_frame(rows), min_laps=5)
    assert list(f["driver"]) == ["A"] and f["slope"].iloc[0] == pytest.approx(0.1)


def test_compound_rates_median_and_min_stints():
    rows = []
    for drv, slope in [("A", 0.05), ("B", 0.07), ("C", 0.30)]:
        for age in range(1, 8):
            rows.append(dict(driver=drv, stint=1, compound="MEDIUM", tyre_life=age, fuel_corr_time_s=90 + slope * age))
    for age in range(1, 8):
        rows.append(dict(driver="D", stint=1, compound="SOFT", tyre_life=age, fuel_corr_time_s=89 + 0.2 * age))
    r = compound_rates(_fit_frame(rows), min_laps=5, min_stints=2)
    assert r["MEDIUM"]["rate"] == pytest.approx(0.07) and r["MEDIUM"]["n_stints"] == 3
    assert "SOFT" not in r           # only one stint: below min_stints


def test_pooled_model_recovers_known_offsets_and_slopes():
    truth = {"SOFT": (-0.5, 0.12), "MEDIUM": (0.0, 0.05), "HARD": (0.4, 0.02)}   # (offset vs MEDIUM, slope)
    plans = {"A": ["SOFT", "MEDIUM"], "B": ["SOFT", "HARD"], "C": ["MEDIUM", "HARD"], "D": ["HARD", "MEDIUM"],
             "E": ["MEDIUM", "SOFT"]}
    rows = []
    for i, (drv, comps) in enumerate(plans.items()):
        pace = 90.0 + 0.3 * i
        for stint, c in enumerate(comps, start=1):
            off, slope = truth[c]
            for age in range(1, 16):
                rows.append(dict(driver=drv, stint=stint, compound=c, tyre_life=age,
                                 fuel_corr_time_s=pace + off + slope * age))
    m = pooled_compound_model(_fit_frame(rows), min_laps=5)
    for c, (off, slope) in truth.items():
        assert m[c]["offset"] == pytest.approx(off, abs=1e-6) and m[c]["slope"] == pytest.approx(slope, abs=1e-6)


def test_pooled_model_drops_compound_not_connected_to_reference():
    rows = []
    for drv, c in [("A", "MEDIUM"), ("B", "MEDIUM"), ("C", "SOFT")]:     # nobody raced on two compounds
        for age in range(1, 10):
            rows.append(dict(driver=drv, stint=1, compound=c, tyre_life=age, fuel_corr_time_s=90 + 0.05 * age))
    m = pooled_compound_model(_fit_frame(rows), min_laps=5)
    assert "SOFT" not in m and "MEDIUM" in m


# ---------- pit loss ----------
def test_stop_loss_known_value():
    df = flag_laps(make_race(40, {"A": {"stops": [20]}}))
    df["fuel_corr_time_s"] = 90.0
    df.loc[df["lap"] == 20, "fuel_corr_time_s"] = 95.0      # in-lap
    df.loc[df["lap"] == 21, "fuel_corr_time_s"] = 105.0     # out-lap
    s = estimate_stop_losses(df)
    assert len(s) == 1 and s["loss_s"].iloc[0] == pytest.approx(20.0) and s["kind"].iloc[0] == "green"


def test_stop_under_sc_is_measured_against_the_field_not_normal_pace():
    # Everyone is slow under the SC (laps 20-21: 120 s). A pits on lap 20 with 125 / 130 s laps:
    # loss = 125 + 130 - 120 - 120 = 15 s (cheaper than a green stop), not 125+130-2*90 = 75 s.
    df = flag_laps(make_race(40, {"A": {"stops": [20, 30], "sc_laps": {20}}, "B": {"stops": []}}))
    df["fuel_corr_time_s"] = 90.0
    df.loc[(df["driver"] == "B") & df["lap"].isin([20, 21]), "fuel_corr_time_s"] = 120.0
    df.loc[(df["driver"] == "A") & (df["lap"] == 20), "fuel_corr_time_s"] = 125.0
    df.loc[(df["driver"] == "A") & (df["lap"] == 21), "fuel_corr_time_s"] = 130.0
    df.loc[(df["driver"] == "A") & (df["lap"] == 30), "fuel_corr_time_s"] = 95.0     # green stop: 95 + 105 - 180 = 20
    df.loc[(df["driver"] == "A") & (df["lap"] == 31), "fuel_corr_time_s"] = 105.0
    s = estimate_stop_losses(df).set_index("in_lap")
    assert s.loc[20, "kind"] == "sc" and s.loc[20, "loss_s"] == pytest.approx(15.0)
    assert s.loc[30, "kind"] == "green" and s.loc[30, "loss_s"] == pytest.approx(20.0)
    assert summarize_green(s.reset_index(), min_green=2) is None
    assert summarize_green(s.reset_index(), min_green=1)["value"] == pytest.approx(20.0)
