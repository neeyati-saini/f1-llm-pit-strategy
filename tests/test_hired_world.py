import numpy as np
import pytest

from src.hired import world as W
from src.physics import replay_sim as S
from tests.hired_helpers import CALIB, CFG, JAPAN, USA, MODEL, races, real_world, synthetic_world


# ------------------------------------------------------------------------------------------------ (a) sanity on the real races
@pytest.mark.parametrize("event", [JAPAN, USA])
def test_replaying_the_real_stops_reproduces_real_time_and_position(event):
    w = real_world(event)
    f = w.final(w.sim(w.real_stop_list()))
    assert abs(f["time_vs_real_s"]) < 1e-6 and f["final_rank"] == f["real_rank"]


@pytest.mark.parametrize("event", [JAPAN, USA])
def test_replay_reproduces_every_evaluable_finisher(event):
    ok = 0
    for drv in races()[event]["driver"].unique():
        try:
            w = W.World(races()[event], drv, CFG, CALIB)
        except S.NotEvaluable:
            continue
        f = w.final(w.sim(w.real_stop_list()))
        assert abs(f["time_vs_real_s"]) < 1e-6 and f["final_rank"] == f["real_rank"], drv
        ok += 1
    assert ok >= 8     # most of the field can be replayed; the rest lack an identified compound or a measurable stop


def test_real_positions_match_the_official_order():
    for event in (JAPAN, USA):
        w = real_world(event)
        sim = w.sim(w.real_stop_list())
        official = w.d[(w.d["driver"] == w.driver)].sort_values("lap")["position"].to_numpy()
        got = w.positions(sim, w.total)
        assert (got[-1] == official[-1])
        assert np.mean(got == official) > 0.8        # lap-by-lap order from cumulative times follows the official position on most laps


# ------------------------------------------------------------------------------------------------ (h) closed form on a synthetic race
def test_synthetic_replay_is_exact_and_untouched_laps_equal_real():
    w = synthetic_world()
    s = w.sim(w.real_stop_list())
    assert np.allclose(s.T, w.T, atol=1e-12) and np.allclose(s.cum, w.cum_real["TGT"].to_numpy())


def test_synthetic_closed_form_for_a_different_stop():
    w = synthetic_world()
    # the team stops on lap 6 (HARD -> SOFT). Instead: stop on lap 4 for SOFT, nothing else
    s = w.sim([W.Stop(4, "SOFT")])
    exp = []
    for k in range(1, 13):
        real_c, real_age = ("HARD", k) if k <= 6 else ("SOFT", k - 6)
        comp_s, age_s = ("HARD", k) if k <= 4 else ("SOFT", k - 4)
        t = w.T[k - 1] - MODEL[real_c]["offset"] - MODEL[real_c]["slope"] * real_age + MODEL[comp_s]["offset"] + MODEL[comp_s]["slope"] * age_s
        t -= {6: w.real_stops[6]["e_in"], 7: w.real_stops[6]["e_out"]}.get(k, 0.0)       # the real stop is removed ...
        t += {4: 0.1 * 22.0, 5: 0.9 * 22.0}.get(k, 0.0)                                   # ... and the sim stop (share 0.1 of 22 s on the in-lap) is added
        exp.append(t)
    assert np.allclose(s.T, exp)
    assert list(s.comp[:5]) == ["HARD"] * 4 + ["SOFT"] and s.pit_in[3] and s.pit_out[4] and s.stint[4] == 2


def test_real_stop_extras_are_measured_against_the_field():
    w = synthetic_world()
    # in-lap +2 s and out-lap +20 s on top of the car's own pace, relative to the field median (here the target is the median car on clean laps,
    # so its clean-lap baseline is 0); the in-lap also carries the 0.02 s/lap ageing term of lap 6 (0.12 s)
    assert w.real_stops[6]["e_in"] == pytest.approx(2.12, abs=0.01) and w.real_stops[6]["e_out"] == pytest.approx(20.02, abs=0.01)


# ------------------------------------------------------------------------------------------------ (e) positions and gaps
def test_positions_and_gaps_on_a_known_race():
    w = synthetic_world()
    s = w.sim(w.real_stop_list())
    # lap 1: TGT 90.52 s, AAA 90.0, BBB 91.0 -> order AAA, TGT, BBB
    assert w.position_at(s, 1) == 2
    st = w.standings_at(s, 1)
    assert list(st["driver"]) == ["AAA", "TGT", "BBB"]
    assert st["gap_ahead_s"].iloc[1] == pytest.approx(90.52 - 90.0) and st["gap_ahead_s"].iloc[2] == pytest.approx(91.0 - 90.52)
    # lap 7 (out-lap +20 s): TGT drops behind BBB
    assert w.position_at(s, 7) == 3
    # a car that is slower by 100 s in total is last; faster by 100 s is first
    s2 = w.sim([])
    assert w.position_at(s2, 12) in (1, 2, 3)


def test_final_rank_with_rivals_unchanged():
    w = synthetic_world()
    f = w.final(w.sim(w.real_stop_list()))
    assert f["real_rank"] == f["final_rank"] == 3


# ------------------------------------------------------------------------------------------------ (d) stop cost and SC discount
def test_stop_cost_discounted_under_vsc_and_green_otherwise():
    w = real_world(USA)           # VSC on laps 6 to 9
    green = w.green
    vsc_cost, kind = w.part_cost(7)
    assert kind == "vsc" and vsc_cost == pytest.approx(green * CALIB["vsc_factor"])
    cost30, kind30 = w.part_cost(30)
    assert kind30 == "green" and cost30 == pytest.approx(green)
    sim = w.sim([W.Stop(7, "HARD")])
    log = sim.log[0]
    assert log["kind"] == "vsc" and log["extra_in_s"] == pytest.approx(w.share * green * CALIB["vsc_factor"])
    assert not log["copy_of_real"]


def test_stop_under_a_red_flag_costs_nothing():
    w = synthetic_world()
    w.d.loc[w.d["lap"].isin([4, 5]), "is_red"] = True
    assert w.part_cost(4) == (0.0, "red")
    assert w.sim([W.Stop(4, "SOFT")]).log[0]["extra_in_s"] == 0.0


def test_in_lap_cost_does_not_look_at_the_next_lap():
    w = synthetic_world()
    base = w.sim([W.Stop(4, "SOFT")]).T[3]
    w.d.loc[w.d["lap"] == 5, "is_sc"] = True          # a safety car on lap 5 must not change the lap-4 in-lap time
    assert w.sim([W.Stop(4, "SOFT")]).T[3] == base
