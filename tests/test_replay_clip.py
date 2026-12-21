import numpy as np
import pytest

from src.replay import clip as C
from src.replay import data as R


def test_frame_state_follows_the_real_car_until_the_plans_differ_and_shows_the_last_completed_order():
    rp = R.load_replay("United States Grand Prix")
    L = rp["laps"]
    early = C.frame_state(rp, float(L["start_s"].iloc[3]) + 10.0)
    assert early["lap"] == 4 and early["real_xy"] == pytest.approx(early["ghost_xy"]) and early["banners"] == []
    end = C.frame_state(rp, float(L["end_s"].iloc[-1]) + 1.0)
    assert end["lap"] == len(L) and end["real_pos"] == int(L["real_position"].iloc[-1]) and end["sim_pos"] == int(L["sim_position"].iloc[-1])
    stop_lap = int(np.argmax(L["sim_pit_in"].to_numpy())) + 1
    s = C.frame_state(rp, float(L["start_s"].iloc[stop_lap - 1]) + 10.0)
    assert any(b[0] == "ai" and f"lap {stop_lap}" in b[1] for b in s["banners"])


def test_no_clip_text_contains_the_us_llm_total_time():
    rp = R.load_replay("United States Grand Prix")
    lines = " ".join(C.end_card_lines(rp))
    assert "23" not in lines and "+" not in lines and "wear estimate that rests on little data" in lines
    for t in np.linspace(float(rp["laps"]["start_s"].iloc[0]), float(rp["laps"]["end_s"].iloc[-1]), 60):
        s = C.frame_state(rp, float(t))
        assert all("23.6" not in b[1] for b in s["banners"])


def test_trunc_and_lap_lookup():
    assert C.trunc("a  b", 10) == "a b" and C.trunc("x" * 200, 10).endswith("…") and len(C.trunc("x" * 200, 10)) == 10
    rp = R.load_replay("Japanese Grand Prix")
    assert C.lap_at(rp["laps"], -1.0) == 1 and C.lap_at(rp["laps"], 1e9) == len(rp["laps"])
