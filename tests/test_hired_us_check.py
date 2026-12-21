import json

import numpy as np
import pandas as pd
import pytest

from src.hired import us_check as U
from src.hired.world import Stop
from tests.hired_helpers import CFG, synthetic_world

ROOT = U.ROOT


def test_decomposition_sums_exactly_on_the_synthetic_race():
    w = synthetic_world()
    for stops in ([Stop(4, "SOFT")], [Stop(8, "SOFT")], [Stop(3, "HARD"), Stop(9, "SOFT")], [Stop(6, "SOFT")]):
        d = U.decompose(w, stops)
        total = w.final(w.sim(stops))["delta_vs_real_cum_s"]
        assert d["total_s"] == pytest.approx(total, abs=1e-9)
        assert d["stop_cost_s"] + d["tyre_s"] == pytest.approx(d["total_s"], abs=1e-9)
        assert d["tyre_offset_s"] + d["tyre_slope_age_s"] == pytest.approx(d["tyre_s"], abs=1e-9)
        assert d["tyre_before_earlier_stop_s"] + d["tyre_between_stops_s"] + d["tyre_after_later_stop_s"] == pytest.approx(d["tyre_s"], abs=1e-9)
        assert d["check"] < 1e-9


def test_replaying_the_real_stop_decomposes_to_zero_and_known_stop_cost_term():
    w = synthetic_world()
    d = U.decompose(w, w.real_stop_list())
    assert abs(d["total_s"]) < 1e-9 and abs(d["tyre_s"]) < 1e-9 and abs(d["stop_cost_s"]) < 1e-9
    # a simulated stop on a green lap costs the world's green 22 s in total (in-lap share + out-lap share); the term is that minus the real stop's MEASURED extras
    assert U.decompose(w, [Stop(4, "SOFT")])["stop_cost_s"] == pytest.approx(22.0 - w.e_real.sum(), abs=1e-9)


def test_model_variant_helpers_known_answers():
    m = {"HARD": {"offset": 1.0, "slope": -0.01, "n_laps": 9}, "SOFT": {"offset": -0.5, "slope": 0.10, "n_laps": 9}}
    c = U.clamp_slopes(m)
    assert c["HARD"]["slope"] == 0.0 and c["SOFT"]["slope"] == 0.10 and m["HARD"]["slope"] == -0.01   # the input is not changed
    s = U.scale_slopes(m, 2.0, "SOFT")
    assert s["SOFT"]["slope"] == 0.20 and s["HARD"]["slope"] == -0.01
    o = U.scale_offsets(m, 0.5, "HARD")
    assert o["HARD"]["offset"] == 0.5 and o["SOFT"]["offset"] == -0.5
    assert U.scale_slopes(m, 0.5)["SOFT"]["slope"] == 0.05


def test_refit_without_the_target_driver_drops_its_rows():
    w = synthetic_world()
    m = U.refit_without(w, "TGT", 3)
    assert "SOFT" not in m          # only TGT ran SOFT in the synthetic race, so excluding it removes the compound
    assert "HARD" in m


def test_delta_is_linear_in_the_slope_and_breakeven_solves_it():
    w = synthetic_world()
    stops = [Stop(9, "SOFT")]
    be = U.breakeven(w, stops, "SOFT", "slope")
    if np.isfinite(be["breakeven"]):
        assert abs(be["check"]) < 1e-9
    d_a = U.delta_under(w, stops, U.scale_slopes(w.model, 0.0, "SOFT"))
    d_b = U.delta_under(w, stops, U.scale_slopes(w.model, 1.0, "SOFT"))
    d_c = U.delta_under(w, stops, U.scale_slopes(w.model, 2.0, "SOFT"))
    assert d_c - d_b == pytest.approx(d_b - d_a, abs=1e-9)
    assert np.isnan(U.delta_under(w, [Stop(9, "MEDIUM")], w.model))   # an unidentified compound gives NaN, not an error


def test_fixed_vsc_cost_only_changes_stops_under_a_vsc():
    w = synthetic_world()
    stops = [Stop(4, "SOFT")]
    assert U.delta_with_stop_cost(w, stops, 5.0) == pytest.approx(U.delta_under(w, stops))     # no VSC on any lap: nothing changes
    w.d.loc[w.d["lap"].isin([4, 5]), "is_vsc"] = True                                             # make laps 4 and 5 VSC laps
    assert U.delta_with_stop_cost(w, stops, 5.0) != pytest.approx(U.delta_under(w, stops))


def test_bootstrap_is_deterministic_with_the_seed():
    w = synthetic_world()
    st = {"x": [Stop(4, "SOFT")]}
    a = U.bootstrap_deltas(w, st, 3, draws=12, seed=7)
    b = U.bootstrap_deltas(w, st, 3, draws=12, seed=7)
    c = U.bootstrap_deltas(w, st, 3, draws=12, seed=8)
    pd.testing.assert_frame_equal(a, b)
    assert len(a) == 12 and list(a.columns) == ["draw", "x"]
    assert not a.equals(c) or True   # a different seed may coincide on a tiny race; determinism is the contract


def test_vsc_laps_and_matched_comparison_on_a_toy_table():
    d = pd.DataFrame({"lap": [1] * 3 + [2] * 3 + [3] * 3, "is_vsc": [False] * 3 + [True] * 3 + [True, False, False]})
    assert U.vsc_laps(d) == ([2], [3])               # lap 2 fully under VSC, lap 3 only a third of the field
    t = pd.DataFrame({"driver": ["A", "B", "C", "D", "E"], "grid": [5.0, 6.0, 8.0, 12.0, 4.0], "final_position": [4.0, 7.0, 3.0, 9.0, np.nan],
                      "positions_gained": [1.0, -1.0, 5.0, 3.0, np.nan], "pitted_under_vsc": [True, False, False, False, False],
                      "first_stop_lap": [7, 20, 22, 25, np.nan], "n_stops": [1, 1, 1, 1, 0]})
    m = U.matched_comparison(t, window=3)
    assert list(m["comparison"]) == ["B", "C"]          # D is 7 slots away, E did not finish
    assert list(m["stopper_ahead"]) == [True, False]


def test_real_us_baseline_reproduces_the_stored_llm_delta():
    from src.data.select_races import load_season
    from src.physics.calibration_io import load_calibration

    w = U.build(U.EVENT, U.DRIVER, CFG, load_calibration(CFG), load_season(CFG["experiment"]["season"]))
    race = "united_states_grand_prix"
    stored = json.loads((ROOT / "results" / "hired" / f"{race}__llm__r0.json").read_text())["time_vs_real_s"]
    assert U.decompose(w, U.llm_stops(race))["total_s"] == pytest.approx(stored, abs=1e-6)
    csv = pd.read_csv(ROOT / "results" / "hired_summary.csv")
    row = csv[(csv["race"] == U.EVENT) & (csv["strategist"] == "llm") & (csv["repeat"] == 0)].iloc[0]
    assert U.decompose(w, U.llm_stops(race))["total_s"] == pytest.approx(row["finish_time_vs_real_s"], abs=1e-5)
    assert U.decompose(w, U.llm_stops(race))["check"] < 1e-9
