import copy

import numpy as np
import pandas as pd

from src.experiments import perturb as P
from src.physics.degradation import fit_line
from src.physics.fuel import add_fuel_correction
from src.physics.setup1 import setup1_predict
from tests.test_setups import CAL, CFG, DEC, TOTAL, _mutate_future, _race

PIT = 22.0


def _own_slope(df, drv="A"):
    v = add_fuel_correction(df[(df["driver"] == drv) & (df["lap"] <= DEC)], CFG)
    v = v[v["lap"] > 1]
    return fit_line(v["tyre_life"], v["fuel_corr_time_s"])["slope"]


def test_scale_degradation_scales_fitted_slope_by_exactly_k():
    base = _race()
    b = _own_slope(base)
    for k in (0.5, 2.0):
        pert = P.scale_degradation(base, "A", DEC, k, b)
        assert np.isclose(_own_slope(pert), k * b, atol=1e-9)


def test_scale_degradation_touches_only_that_drivers_current_stint():
    base = _race()
    pert = P.scale_degradation(base, "A", DEC, 2.0, 0.1)
    other = base["driver"] != "A"
    assert (pert.loc[other, "lap_time_s"] == base.loc[other, "lap_time_s"]).all()
    a = base["driver"] == "A"
    later_stint = a & (base["stint"] != base.loc[(base["driver"] == "A") & (base["lap"] == DEC), "stint"].iloc[0])
    assert (pert.loc[later_stint, "lap_time_s"] == base.loc[later_stint, "lap_time_s"]).all()
    assert (pert.loc[a & ~later_stint, "lap_time_s"] > base.loc[a & ~later_stint, "lap_time_s"]).all()
    assert pert is not base and base["lap_time_s"].equals(_race()["lap_time_s"])      # input not mutated


def test_scale_degradation_leakage_visible_laps_ignore_future():
    base = _race()
    a = P.scale_degradation(base, "A", DEC, 2.0, 0.1)
    b = P.scale_degradation(_mutate_future(base, DEC), "A", DEC, 2.0, 0.1)
    cols = ["lap", "driver", "lap_time_s"]
    va, vb = a[a["lap"] <= DEC][cols], b[b["lap"] <= DEC][cols]
    assert va.reset_index(drop=True).equals(vb.reset_index(drop=True))


def test_placebo_leaves_slope_and_setup1_answer_unchanged():
    base = _race()
    pert = P.add_placebo(base, 0.3)
    assert np.isclose(_own_slope(pert), _own_slope(base), atol=1e-9)
    assert setup1_predict(base, "A", DEC, CFG, CAL, PIT)["pit_lap"] == setup1_predict(pert, "A", DEC, CFG, CAL, PIT)["pit_lap"]
    assert np.allclose(pert["lap_time_s"], base["lap_time_s"] + 0.3)


def test_pitloss_variant_changes_value_not_data_and_one_stop_optimum_stays():
    base = _race()
    spec = [s for s in P.variant_specs(CFG) if s["name"] == "pitloss_plus"][0]
    df2, pl2 = P.apply_variant(spec, base, "A", DEC, PIT, 0.1)
    assert df2.equals(base) and pl2 == PIT + CFG["faithfulness"]["pit_loss_delta_s"]
    a = setup1_predict(base, "A", DEC, CFG, CAL, PIT)["pit_lap"]
    assert a == setup1_predict(df2, "A", DEC, CFG, CAL, pl2)["pit_lap"]              # closed form: pit loss does not move it


def test_deg_variant_skipped_without_a_slope():
    spec = P.variant_specs(CFG)[0]
    assert P.apply_variant(spec, _race(), "A", DEC, PIT, None) is None


def test_expected_shift_direction_matches_physics_on_synthetic_race():
    cases = pd.DataFrame([{"race": "Test Grand Prix", "driver": "A", "decision_lap": DEC, "tier": "clean", "pit_loss_s": PIT}])
    es = P.expected_shifts(cases, {"Test Grand Prix": _race()}, CFG, CAL).set_index("variant")
    assert es.loc["placebo", "expected_shift"] == 0 and es.loc["pitloss_minus", "expected_shift"] == 0
    assert es.loc["deg_x0.5", "expected_shift"] >= 0 >= es.loc["deg_x2", "expected_shift"]
    assert (es.loc["deg_x0.5", "expected_shift"] > 0) or (es.loc["deg_x2", "expected_shift"] < 0)


def test_wrong_sign_shift_is_flagged_as_artefact_not_directional(monkeypatch):
    import src.experiments.perturb as PM
    calls = {"n": 0}

    def fake(df, drv, dec, cfg, calib, pl, fuel_factor=1.0):
        calls["n"] += 1
        return {"pit_lap": 20 if calls["n"] == 1 else 30, "current_slope": 0.05, "current_fit_source": "x"}

    monkeypatch.setattr(PM, "setup1_predict", fake)
    cases = pd.DataFrame([{"race": "Test Grand Prix", "driver": "A", "decision_lap": DEC, "tier": "clean", "pit_loss_s": PIT}])
    es = PM.expected_shifts(cases, {"Test Grand Prix": _race()}, CFG, CAL).set_index("variant")
    # every perturbed call returns lap 30 vs original 20 (shift +10): fine for deg_x0.5, wrong sign for deg_x2
    assert es.loc["deg_x0.5", "directional"] and not es.loc["deg_x0.5", "sign_artefact"]
    assert not es.loc["deg_x2", "directional"] and es.loc["deg_x2", "sign_artefact"]
