"""Nothing in the lap-n input may come from after lap n. The world's constants (wear model, green pit loss, in-lap share) are injected so the test isolates
what the strategist is shown; the constants themselves are a hindsight stand-in for the world's physics, documented in src/hired/world.py."""
import copy
import re

import numpy as np
import pandas as pd
import pytest

from src.hired import world as W
from src.hired.messages import load_messages
from src.hired.observe import Observer
from src.hired.strategists import Physics, frame_at
from src.physics.context import pit_loss_for_event
from tests.hired_helpers import CALIB, CFG, JAPAN, USA, races, real_world

STOPS = {JAPAN: [(13, "HARD")], USA: [(16, "SOFT")]}


def corrupted_world(event: str, n: int) -> tuple[W.World, pd.DataFrame]:
    """The same race with everything after lap n corrupted (times, status, weather, positions, rivals' compounds and ages), constants injected."""
    base = real_world(event)
    raw = races()[event].copy()
    late = raw["lap"] > n
    raw.loc[late, "lap_time_s"] += 37.0
    raw.loc[late, "lap_start_s"] += 500.0
    raw.loc[late, "track_status"] = "145"
    raw.loc[late, "rainfall"] = True
    raw.loc[late, "air_temp"] = 99.0
    raw.loc[late, "track_temp"] = 77.0
    raw.loc[late, "humidity"] = 1.0
    raw.loc[late, "position"] = 1.0
    swap = {"SOFT": "HARD", "HARD": "SOFT", "MEDIUM": "MEDIUM"}
    other = late & (raw["driver"] != base.driver)
    raw.loc[other, "compound"] = raw.loc[other, "compound"].astype(str).str.upper().map(swap).fillna(raw.loc[other, "compound"])
    raw.loc[other, "tyre_life"] += 9.0
    cw = W.World(raw, base.driver, CFG, CALIB, model=base.model, green=base.green, share=base.share)
    return cw, raw


def corrupted_messages(m: pd.DataFrame, n: int) -> pd.DataFrame:
    m = m.copy()
    late = m["Lap"] > n
    m.loc[late, "Message"] = "SAFETY CAR DEPLOYED - SOMETHING THAT HAS NOT HAPPENED YET"
    return m


@pytest.mark.parametrize("event", [JAPAN, USA])
@pytest.mark.parametrize("n", [5, 20, 40])
def test_lap_n_observation_is_byte_identical_when_everything_later_is_corrupted(event, n):
    w = real_world(event)
    msgs = load_messages(2025, event)
    prior = pit_loss_for_event(event, CFG, CALIB)["value"]
    stops = [W.Stop(l, c) for l, c in STOPS[event] if l <= n]
    a = Observer(w, msgs, prior).prompt(w.sim(stops), n, stops)
    cw, _ = corrupted_world(event, n)
    b = Observer(cw, corrupted_messages(msgs, n), prior).prompt(cw.sim(stops), n, stops)
    assert a["user"] == b["user"] and a["system"] == b["system"] and a["prompt_hash"] == b["prompt_hash"]


@pytest.mark.parametrize("event", [JAPAN, USA])
def test_corruption_would_be_visible_if_it_leaked(event):
    """Guard against a vacuous test: the corrupted worlds really differ after lap n."""
    n = 20
    cw, _ = corrupted_world(event, n)
    w = real_world(event)
    assert not np.allclose(w.T[n:], cw.T[n:]) and not np.allclose(w.sim([]).cum[n:], cw.sim([]).cum[n:])


@pytest.mark.parametrize("event", [JAPAN, USA])
@pytest.mark.parametrize("n", [10, 22])
def test_physics_decision_at_lap_n_ignores_later_laps(event, n):
    w = real_world(event)
    prior = pit_loss_for_event(event, CFG, CALIB)["value"]
    stops = [W.Stop(l, c) for l, c in STOPS[event] if l <= n]
    cw, _ = corrupted_world(event, n)
    da = Physics(CFG, CALIB, prior).decide({"world": w, "sim": w.sim(stops), "n": n, "stops": stops})
    db = Physics(CFG, CALIB, prior).decide({"world": cw, "sim": cw.sim(stops), "n": n, "stops": stops})
    assert da == db


def test_the_frame_shown_to_an_advisor_has_no_rows_after_lap_n():
    w = real_world(JAPAN)
    f = frame_at(w, w.sim([]), 15)
    assert f["lap"].max() == 15


def test_no_identity_leaks_into_the_prompts():
    """No race, circuit, year, driver code, team or clock time in the prompts at any lap, and no raw car numbers in the messages."""
    for event in (JAPAN, USA):
        w = real_world(event)
        ob = Observer(w, load_messages(2025, event), 22.0)
        banned = {event, event.replace(" Grand Prix", ""), "Grand Prix", "2025", "Suzuka", "Austin", "Circuit of the Americas", *w.raw["team"].dropna().astype(str).unique()}
        banned |= set(w.raw["driver"].unique())
        banned -= {""}
        for n in (3, 18, w.total - 2):
            text = ob.system_text() + ob.user_text(w.sim([]), n, [])
            hits = [b for b in banned if re.search(rf"\b{re.escape(b)}\b", text, flags=re.I)]
            assert not hits, (event, n, hits)
            assert not re.search(r"\b\d{2}:\d{2}:\d{2}\b", text)
            assert not re.search(r"\(\s*[A-Z]{3}\s*\)", text)
