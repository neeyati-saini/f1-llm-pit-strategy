import json

import numpy as np
import pandas as pd
import pytest

from src.replay import data as R


def _circle(period=100.0, n=2001, offset=0.0):
    t = np.linspace(0, 400, n)
    a = 2 * np.pi * (t - offset) / period
    return pd.DataFrame({"t": t, "x": np.cos(a), "y": np.sin(a)})


def test_interp_delta_inside_a_lap_and_clamps():
    start = np.array([0.0, 100.0, 200.0])
    end = np.array([100.0, 200.0, 300.0])
    d = np.array([0.0, 10.0, 4.0])                       # simulated minus real at the end of each lap
    f = lambda t: R.interp_delta(end, d, start, t)       # noqa: E731
    assert f(-5) == 0.0 and f(0) == 0.0
    assert f(100) == 0.0 and f(150) == pytest.approx(5.0) and f(200) == pytest.approx(10.0)
    assert f(250) == pytest.approx(7.0) and f(300) == 4.0 and f(999) == 4.0


def test_ghost_with_zero_delta_coincides_with_the_real_car():
    tr = _circle()
    for t in (0.0, 13.7, 99.9, 250.3):
        assert R.ghost_position(t, tr, lambda _t: 0.0) == pytest.approx(R.real_position(tr, t))


def test_ghost_with_constant_delta_lags_by_exactly_that_many_seconds():
    tr = _circle()
    delta = 5.0
    gx, gy = R.ghost_position(60.0, tr, lambda _t: delta)
    # on a circle of period 100 s the ghost's angle is 2*pi*5/100 smaller than the real car's
    real = np.arctan2(*R.real_position(tr, 60.0)[::-1])
    assert np.angle(np.exp(1j * (real - np.arctan2(gy, gx)))) == pytest.approx(2 * np.pi * 5 / 100, abs=1e-3)
    assert (gx, gy) == pytest.approx(R.real_position(tr, 55.0))


def test_delta_before_the_simulated_stop_is_zero_so_the_ghost_follows_the_real_car():
    start = np.array([0.0, 100.0, 200.0, 300.0])
    end = start + 100.0
    d = np.array([0.0, 0.0, 15.0, 15.0])                 # the plan differs only from lap 3
    f = lambda t: R.interp_delta(end, d, start, t)       # noqa: E731
    tr = _circle()
    for t in (10.0, 99.0, 150.0, 200.0):
        assert f(t) == 0.0
        assert R.ghost_position(t, tr, f) == pytest.approx(R.real_position(tr, t))
    assert f(250.0) == pytest.approx(7.5) and R.ghost_position(250.0, tr, f) != pytest.approx(R.real_position(tr, 250.0))


def test_alignment_offset_finds_a_clock_offset_derived_from_the_data():
    starts = np.arange(0, 400, 100.0)
    for off in (0.0, 1.0, -0.5):
        tr = _circle(offset=off)                        # the car is at the line when t - off is a multiple of 100
        line = np.array([[1.0, 0.0]])                    # the start/finish line is where the angle is zero
        a = R.alignment_offset(tr, starts, line, window_s=2.0)
        assert a["best_offset_s"] == pytest.approx(off) and a["median_dist_at_best"] < 0.05


def test_time_shown_rule_and_wording():
    assert R.time_shown("United States Grand Prix", "llm") is False and R.time_shown("United States Grand Prix", "llm_v3") is False
    assert R.time_shown("United States Grand Prix", "physics") is True and R.time_shown("Japanese Grand Prix", "llm") is True
    assert "wear estimate that rests on little data" in R.SHOWN_WORDING and "behind the real race in this simulation" in R.SHOWN_WORDING


def test_fetch_positions_does_not_touch_the_network_when_files_exist(monkeypatch):
    monkeypatch.setattr(R, "free_mb", lambda *a, **k: 0.0)        # would raise if it tried to download
    for race in R.RACES:
        a, b = R.fetch_positions(race)
        assert a.exists() and b.exists()


@pytest.mark.parametrize("race", list(R.RACES))
def test_load_replay_on_real_files(race):
    r = R.load_replay(race)
    L = r["laps"]
    assert len(L) == r["total_laps"] and list(L["lap"]) == list(range(1, r["total_laps"] + 1))
    run = json.loads(R.run_path(race, "llm").read_text())
    assert r["delta_end"][-1] == pytest.approx(run["delta_vs_real_cum_s"], abs=1e-6)         # the world reproduces the stored run
    assert int(L["sim_position"].iloc[-1]) == int(run["final_rank"]) and int(L["real_position"].iloc[-1]) == int(run["real_rank"])
    assert r["finals"].set_index("strategist").loc["replay", "final_position"] == run["real_rank"]
    assert r["has_v3"] == R.run_path(race, "llm_v3").exists()                               # absence of the V3 run is handled
    assert r["caveat"] == R.CAVEAT and "Estimated, on paper" in r["caveat"]
    # the ghost is the real car until the simulated plan departs from the real one
    first_diff = int(np.argmax(np.abs(r["delta_end"]) > 1e-9))
    t_mid = float(L["start_s"].iloc[max(first_diff - 1, 0)]) + 5.0
    assert R.ghost_position(t_mid, r["real_track"], r["delta_fn"]) == pytest.approx(R.real_position(r["real_track"], t_mid))


def test_us_llm_total_time_is_never_exposed():
    r = R.load_replay("United States Grand Prix")
    f = r["finals"].set_index("strategist")
    assert r["time_vs_real_shown"] is False and bool(f.loc["llm", "time_vs_real_shown"]) is False and pd.isna(f.loc["llm", "time_vs_real_s"])
    assert "23" not in f.loc["llm", "text"] and R.SHOWN_WORDING in f.loc["llm", "text"]
    assert bool(f.loc["physics", "time_vs_real_shown"]) is True
    if r["has_v3"]:                                                  # the V3 strategist is in the timelines but its US total is hidden too
        assert bool(f.loc["llm_v3", "time_vs_real_shown"]) is False and pd.isna(f.loc["llm_v3", "time_vs_real_s"])
        assert R.SHOWN_WORDING in f.loc["llm_v3", "text"]
    j = R.load_replay("Japanese Grand Prix")
    assert bool(j["finals"].set_index("strategist").loc["llm", "time_vs_real_shown"]) is True


@pytest.mark.parametrize("race", list(R.RACES))
def test_real_car_is_at_the_start_finish_line_at_each_lap_start(race):
    r = R.load_replay(race)
    starts = r["laps"]["start_s"].to_numpy()
    a = R.alignment_offset(r["real_track"], starts, r["outline"].to_numpy(), window_s=2.0)
    assert abs(a["best_offset_s"]) <= 0.25 + 1e-9                   # the position clock needs no correction (derived, not assumed)
    # at the lap starts the car is within a small fraction of the circuit's size from the start/finish line
    size = np.ptp(r["outline"]["x"].to_numpy()) + np.ptp(r["outline"]["y"].to_numpy())
    assert a["median_dist_at_zero"] < 0.02 * size and a["median_dist_at_best"] <= a["median_dist_at_zero"] + 1e-9


def test_v3_run_is_included_in_the_timelines_when_present():
    for race in R.RACES:
        r = R.load_replay(race)
        if R.run_path(race, "llm_v3").exists():
            assert r["has_v3"] and "llm_v3" in r["stops"] and "llm_v3" in set(r["finals"]["strategist"])
            assert r["ghost"] == "llm"                                       # the clips and the default ghost follow the ORIGINAL run 0
        else:
            assert not r["has_v3"] and "llm_v3" not in r["stops"]
