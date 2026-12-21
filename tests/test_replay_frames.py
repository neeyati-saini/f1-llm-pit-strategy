import json

import numpy as np
import pandas as pd
import pytest

from src.replay import data as R
from src.replay import frames as F


def _circle(period=100.0, n=4001, offset=0.0, r=100.0):
    t = np.linspace(0, 400, n)
    a = 2 * np.pi * (t - offset) / period
    return pd.DataFrame({"t": t, "x": r * np.cos(a), "y": r * np.sin(a)})


def test_ease_in_out_endpoints_monotone_and_clamped():
    assert F.ease_in_out(0) == 0 and F.ease_in_out(1) == 1 and F.ease_in_out(0.5) == pytest.approx(0.5)
    xs = np.linspace(0, 1, 101)
    ys = [F.ease_in_out(x) for x in xs]
    assert all(b >= a for a, b in zip(ys, ys[1:]))
    assert F.ease_in_out(0.1) < 0.1 and F.ease_in_out(0.9) > 0.9              # slow at both ends
    assert F.ease_in_out(-3) == 0 and F.ease_in_out(7) == 1


def test_pluralisation_of_laps_and_tyre_age():
    assert F.plural(1, "lap") == "1 lap" and F.plural(0, "lap") == "0 laps" and F.plural(12, "lap") == "12 laps" and F.plural(1.0, "lap") == "1 lap"
    assert F.laps_old(1) == "1 lap old" and F.laps_old(2) == "2 laps old" and F.laps_old(1.0) == "1 lap old"


def test_projection_flips_y_stays_inside_the_view_and_starts_the_path_at_the_outline_start():
    o = pd.DataFrame({"x": [0.0, 100.0, 100.0, 0.0], "y": [0.0, 0.0, 50.0, 50.0]})
    p = F.projection(o, 800, 520)
    (x0, y0), (x1, y1) = p["tx"](0, 0), p["tx"](100, 50)
    assert y1 < y0 and x1 > x0                                               # y points down on screen
    for x, y in ((0, 0), (100, 0), (100, 50), (0, 50)):
        a, b = p["tx"](x, y)
        assert 0 <= a <= 800 and 0 <= b <= 520
    assert p["path"].startswith("M ") and p["path"].endswith("Z") and p["start"] == pytest.approx(p["tx"](0, 0))


def test_subframe_times_count_order_and_lap_boundaries():
    start, end = np.array([0.0, 100.0, 195.0]), np.array([100.0, 195.0, 300.0])
    t = F.subframe_times(start, end, 10)
    assert len(t) == 3 * 10 + 1 and np.all(np.diff(t) > 0) and t[0] == 0.0 and t[-1] == 300.0
    assert t[10] == 100.0 and t[20] == 195.0 and t[5] == pytest.approx(50.0)
    assert F.frame_of_lap(2, 10, 3) == 20 and F.lap_of_frame(20, 10, 3) == 2 and F.lap_of_frame(0, 10, 3) == 1 and F.lap_of_frame(999, 10, 3) == 3
    assert F.lap_of_frame(F.frame_of_lap(3, 10, 3), 10, 3) == 3


def test_ghost_frames_equal_the_real_car_with_no_difference_and_lag_by_exactly_the_difference():
    tr = _circle()
    proj = F.projection(tr[["x", "y"]])
    times = np.linspace(20, 90, 15)
    real = F.car_frames(times, tr, proj["tx"])
    same = F.car_frames(times, tr, proj["tx"], lambda t: 0.0)
    assert same == real
    lag = F.car_frames(times, tr, proj["tx"], lambda t: 5.0)
    expect = F.car_frames(times - 5.0, tr, proj["tx"])
    assert np.allclose(lag, expect, atol=0.11)                               # the ghost is where the real car was 5 s earlier (rounded to 0.1)
    assert lag != real


def test_stop_events_for_both_races_and_the_v3_option():
    for race in R.RACES:
        rp = R.load_replay(race)
        ev = F.stop_events(rp)
        keys = {e["key"] for e in ev}
        assert {"replay", "llm", "physics"} <= keys
        for e in ev:
            assert e["at"] == max(e["in_lap"] - 1, 1) and e["text"] == f"Box lap {e['in_lap']}: fits {e['compound'].capitalize()}"
            assert e["key"] == "replay" or e["reason"]                       # the strategists give a one-line reason
        assert all(e["key"] != "llm_v3" for e in F.stop_events(rp, include_v3=False))
    us = F.stop_events(R.load_replay("United States Grand Prix"))
    assert ("llm", 8) in {(e["key"], e["in_lap"]) for e in us} and ("replay", 33) in {(e["key"], e["in_lap"]) for e in us}
    assert "23.6" not in " ".join(e["text"] + e["reason"] for e in us)


def test_gap_series_places_for_the_us_ai_runs_seconds_for_japan():
    us, jp = R.load_replay("United States Grand Prix"), R.load_replay("Japanese Grand Prix")
    g_us, g_jp = F.gap_series(us), F.gap_series(jp)
    assert g_us["unit"] == "places" and g_us["shown_seconds"] is False and all(isinstance(v, int) for v in g_us["y"])
    assert g_us["y"][0] == 0 and g_us["y"][-1] == int(us["laps"]["real_position"].iloc[-1]) - int(us["laps"]["sim_position"].iloc[-1])
    assert g_jp["unit"] == "seconds" and g_jp["shown_seconds"] is True and g_jp["y"][0] == 0.0
    assert g_jp["y"][-1] == pytest.approx(-float(jp["delta_end"][-1]))        # positive = the AI's car is ahead
    assert len(g_us["laps"]) == us["total_laps"] == len(g_us["y"])
    assert not any(str(v) == "-0.0" for v in g_jp["y"])


def test_component_args_frames_cover_the_race_and_the_token_is_stable():
    rp = R.load_replay("Japanese Grand Prix")
    a = F.component_args(rp, None, sub=10)
    n = rp["total_laps"] * 10 + 1
    assert len(a["frames"]["real"]) == len(a["frames"]["ai"]) == n and "v3" not in a["frames"] and a["show_v3"] is False and a["has_v3"] is False
    assert F.component_args(rp, None, sub=10)["token"] == a["token"]
    assert F.component_args(rp, None, sub=8)["token"] != a["token"]
    assert a["frames"]["real"][0] == a["frames"]["ai"][0]                      # no difference at the start of the race
    json.dumps(a)
    for k in ("real", "ai"):                                                   # cars are path distances: monotone, and about one circuit length per lap
        d = np.array(a["frames"][k])
        assert np.all(np.diff(d) >= -1e-6) and abs(d[-1] / a["path_len"] - rp["total_laps"]) < 0.2
    assert len(a["path_pts"]) == len(a["path_cum"]) and a["path_cum"][0] == 0 and a["path_len"] > a["path_cum"][-1]


# ---------------------------------------------------------------------------- cars and trails follow the circuit (no chords across corners)
def _rect(w=200.0, h=100.0, step=5.0):
    """A closed rectangular circuit as an outline (x right, y up), starting at the bottom-left corner, going anticlockwise."""
    pts = ([(x, 0.0) for x in np.arange(0, w, step)] + [(w, y) for y in np.arange(0, h, step)] +
           [(x, h) for x in np.arange(w, 0, -step)] + [(0.0, y) for y in np.arange(h, 0, -step)])
    return pd.DataFrame(pts, columns=["x", "y"])


def _dist_to_rect(p, w=200.0, h=100.0):
    x, y = p
    return min(abs(x) if 0 <= y <= h else 1e9, abs(x - w) if 0 <= y <= h else 1e9, abs(y) if 0 <= x <= w else 1e9, abs(y - h) if 0 <= x <= w else 1e9)


IDENT = lambda x, y: (float(x), float(y))      # noqa: E731


def test_build_path_is_a_closed_loop_with_the_right_length():
    path = F.build_path(_rect(), IDENT)
    assert path["length"] == pytest.approx(600.0, abs=1e-6) and path["cum"][0] == 0 and len(path["pts"]) == len(path["cum"]) == 120
    dup = pd.concat([_rect().iloc[:3], _rect().iloc[2:3], _rect().iloc[3:]], ignore_index=True)
    assert len(F.build_path(dup, IDENT)["pts"]) == 120                         # duplicate consecutive points are dropped


def test_points_interpolated_by_path_distance_lie_on_a_circular_path():
    th = np.linspace(0, 2 * np.pi, 361)[:-1]
    r = 100.0
    path = F.build_path(pd.DataFrame({"x": r * np.cos(th), "y": r * np.sin(th)}), IDENT)
    for D in np.linspace(-50, 2000, 301):                                        # includes negative and several laps
        x, y = F.path_point_at(path, D)
        assert abs(np.hypot(x, y) - r) < 0.01                                    # on the circle to the chord sag of a 1 degree step
    d, off = F.project_to_path(path, 70.0, 70.0)
    assert d == pytest.approx(r * np.pi / 4, abs=0.1) and off == pytest.approx(abs(np.hypot(70, 70) - r), abs=0.05)


def test_interpolating_between_sparse_frames_in_path_distance_follows_the_corner_not_the_chord():
    path = F.build_path(_rect(), IDENT)
    d_a, d_b = 180.0, 330.0                       # frame A on the bottom edge, frame B on the right edge: the corner (200, 0) is between them? no: up the right edge
    a, b = F.path_point_at(path, d_a), F.path_point_at(path, d_b)
    on_path = [F.path_point_at(path, D) for D in np.linspace(d_a, d_b, 200)]
    assert max(_dist_to_rect(p) for p in on_path) < 1e-6                         # every interpolated point is ON the rectangle
    chord_mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    assert _dist_to_rect(chord_mid) > 20                                         # a straight blend of the two sparse points would cut well inside the circuit
    assert (200.0, 0.0) in [(round(x, 6), round(y, 6)) for x, y in F.path_polyline(path, d_a, d_b)]   # and the corner is part of the path between them


def test_a_trail_across_a_corner_follows_the_corner_with_no_chord_shortcut():
    path = F.build_path(_rect(), IDENT)
    tr = F.path_polyline(path, 190.0, 260.0)       # bottom edge, the corner at distance 200, then up the right edge
    assert tr[0] == pytest.approx(F.path_point_at(path, 190.0)) and tr[-1] == pytest.approx(F.path_point_at(path, 260.0))
    assert (200.0, 0.0) in [(round(x, 6), round(y, 6)) for x, y in tr]
    for p, q in zip(tr, tr[1:]):                    # every consecutive pair is on one straight edge (same x or same y): never a diagonal chord
        assert abs(p[0] - q[0]) < 1e-6 or abs(p[1] - q[1]) < 1e-6
    assert all(_dist_to_rect(p) < 1e-6 for p in tr)
    assert F.path_polyline(path, 10.0, 10.0) == [pytest.approx(F.path_point_at(path, 10.0))] or len(F.path_polyline(path, 10.0, 10.0)) == 1


def test_wrap_around_the_start_finish_line_for_cars_trails_and_ghosts():
    path = F.build_path(_rect(), IDENT)
    L = path["length"]
    assert F.path_point_at(path, L + 25.0) == pytest.approx(F.path_point_at(path, 25.0)) and F.path_point_at(path, -10.0) == pytest.approx(F.path_point_at(path, L - 10.0))
    # a trail that crosses the line passes through the start point and keeps following the edges
    tr = F.path_polyline(path, L - 30.0, L + 30.0)
    assert (0.0, 0.0) in [(round(x, 6), round(y, 6)) for x, y in tr] and all(_dist_to_rect(p) < 1e-6 for p in tr)
    for p, q in zip(tr, tr[1:]):
        assert abs(p[0] - q[0]) < 1e-6 or abs(p[1] - q[1]) < 1e-6
    # unwrapping keeps counting through the line and flattens backward jitter
    u = F.unwrap_distances([30, 45, 70, 95, 4, 12, 11.5, 20], 100.0)
    assert list(u) == [30, 45, 70, 95, 104, 112, 112, 120] and np.all(np.diff(u) >= 0)
    assert F.unwrap_distances([95, 3], 100.0)[0] == -5 and F.unwrap_distances([5, 8], 100.0)[0] == 5   # a car on the grid just before the line starts slightly negative


def test_ghost_lagging_across_the_start_finish_line_keeps_a_monotone_distance_exactly_behind_the_real_car():
    th = np.linspace(0, 2 * np.pi, 361)[:-1]
    o = pd.DataFrame({"x": 100 * np.cos(th), "y": 100 * np.sin(th)})
    path = F.build_path(o, IDENT)
    track = _circle(period=100.0, n=4001, r=100.0)                              # the real car does one lap in 100 s (it is at angle 0 at t = 0, 100, 200 ...)
    times = np.linspace(5, 395, 80)
    real = F.car_path_distances(times, track, path, IDENT)
    ghost = F.car_path_distances(times, track, path, IDENT, lambda t: 10.0)     # 10 s behind: it crosses the line 10 s after the real car
    assert np.all(np.diff(real) >= 0) and np.all(np.diff(ghost) >= 0)
    speed = path["length"] / 100.0
    mid = (times > 20) & (times < 380)
    assert np.allclose((real - ghost)[mid], 10.0 * speed, atol=2.0)             # the ghost is 10 s of travel behind, also while it crosses the line
    assert np.all(ghost <= real + 1e-6)


def test_real_cars_stay_on_the_real_circuit_path_and_never_jump_backwards():
    for race in R.RACES:
        rp = R.load_replay(race)
        proj = F.projection(rp["outline"])
        path = F.build_path(rp["outline"], proj["tx"])
        times = F.subframe_times(rp["laps"]["start_s"], rp["laps"]["end_s"], F.DEFAULT_SUB)
        offs = [F.project_to_path(path, *proj["tx"](*R.real_position(rp["real_track"], float(t))))[1] for t in times[::7]]
        assert max(offs) < 3.0                                                  # SVG units on an 800-wide view: the trace lies on the outline
        for delta in (None, rp["delta_fn"]):
            d = F.car_path_distances(times, rp["real_track"], path, proj["tx"], delta)
            assert np.all(np.diff(d) >= 0)
