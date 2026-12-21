import re
from pathlib import Path

import pytest

from app import replay_page as P
from app import simple as SM
from src.replay import data as R

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def us():
    return R.load_replay("United States Grand Prix")


@pytest.fixture(scope="module")
def jp():
    return R.load_replay("Japanese Grand Prix")


def test_advance_lap_steps_and_stops_at_the_end_without_wrapping():
    assert P.advance_lap(1, 56, 1) == (2, False) and P.advance_lap(10, 56, 5) == (15, False)
    assert P.advance_lap(55, 56, 2) == (56, True) and P.advance_lap(56, 56, 1) == (56, True)
    assert P.speed_step("2x") == 2 and P.speed_step("5x") == 5 and P.speed_step("nonsense") == 1
    assert list(P.SPEEDS) == ["1x", "2x", "5x"] and P.RACE_CHOICES == ["United States Grand Prix", "Japanese Grand Prix"]


def test_gap_phrase_never_gives_a_time_when_seconds_are_withheld():
    for d in (-30.0, -1.0, 0.3, 4.2, 23.0):
        head, detail = P.gap_phrase(d, False)
        assert not re.search(r"\d", head + detail), (d, head, detail)
    assert P.gap_phrase(0.0, False)[0] == "Level"
    assert P.gap_phrase(4.0, True)[0] == "4.0 s" and "behind" in P.gap_phrase(4.0, True)[1]
    assert "ahead" in P.gap_phrase(-2.0, True)[1]


def test_lap_view_geometry_and_panels(us):
    v = P.lap_view(us, 1)
    assert v["lap"] == 1 and v["total"] == us["total_laps"] and v["real_xy"] == pytest.approx(v["ghost_xy"])   # no difference before the first stop
    last = P.lap_view(us, 999)
    assert last["lap"] == us["total_laps"] and last["sim"]["position"] == int(us["laps"]["sim_position"].iloc[-1])
    mid = P.lap_view(us, 20)
    assert mid["real_xy"] != pytest.approx(mid["ghost_xy"]) and mid["sim"]["compound"] == "HARD"


def test_decision_rows_newest_first_and_automatic_rows_are_labelled(us):
    rows = P.decision_rows(us, 9)
    assert [r["lap"] for r in rows] == sorted([r["lap"] for r in rows], reverse=True) and rows[0]["lap"] <= 9
    boxed = [r for r in P.decision_rows(us, 12, n=20) if r["boxed"]]
    assert boxed and boxed[-1]["label"].startswith("Box · H") and boxed[-1]["lap"] == 7          # the call at the end of lap 7 sends the car in on lap 8
    assert any(r["auto"] and r["reason"].startswith("(automatic") for r in P.decision_rows(us, 12, n=20))
    assert P.decision_rows(us, 0) == []


def test_stint_segments_cover_every_lap_once_and_mark_the_stops(us, jp):
    for rp in (us, jp):
        for r in P.timeline_rows(rp):
            segs = r["segments"]
            assert segs[0]["start"] == 1 and segs[-1]["end"] == rp["total_laps"]
            assert all(b["start"] == a["end"] + 1 for a, b in zip(segs, segs[1:]))
            assert [s["stop_lap"] for s in segs[:-1]] == [s["in_lap"] for s in sorted(rp["stops"][r["key"]], key=lambda s: s["in_lap"])]
    keys = [r["key"] for r in P.timeline_rows(us)]
    assert keys[0] == "replay" and "llm" in keys and "physics" in keys and ("llm_v3" in keys) == us["has_v3"]


def test_final_cards_withhold_the_us_ai_time_but_not_japans(us, jp):
    f = {c["key"]: c for c in P.final_cards(us)}
    assert R.SHOWN_WORDING[1:] in f["llm"]["sub"] and not re.search(r"[+-]\d+\.\d s", f["llm"]["sub"]) and "23" not in f["llm"]["sub"]
    if "llm_v3" in f:
        assert R.SHOWN_WORDING[1:] in f["llm_v3"]["sub"]
    assert re.search(r"[+-]\d+\.\d s against the real race", {c["key"]: c for c in P.final_cards(jp)}["llm"]["sub"])


def test_track_svg_has_the_circuit_and_two_cars(us):
    svg = P.track_svg(us, P.lap_view(us, 20), "#338ced")
    assert svg.count("<circle") == 2 and svg.count("<path") == 2 and 'role="img"' in svg and "Start / finish" in svg
    m = re.findall(r'<circle cx="([\d.]+)" cy="([\d.]+)"', svg)
    assert all(0 <= float(a) <= 600 and 0 <= float(b) <= 400 for a, b in m)


def test_header_texts_and_agreement(us):
    assert P.header_texts("Japanese Grand Prix", "Mercedes") == ("Case study · Japanese Grand Prix", "We hired the AI as Mercedes' strategist")
    assert P.header_texts("X", None)[1] == "We hired the AI as the race strategist"
    txt = P.agreement_text("United States Grand Prix")
    assert txt is None or ("runs" in txt and "P" in txt)


def test_no_us_ai_reason_contains_the_withheld_number(us):
    for d in us["laps"]["decision_reason"].dropna():
        assert "23.6" not in d


def _texts(at):
    """The visible main-area text: markdown with <style> blocks and inline SVG (path coordinates) removed, headers and warnings included.
    The Advanced glossary is not part of the page, so it is left out."""
    # the Advanced glossary (definition blocks that start with a bold term) is not part of this page, so it is left out
    parts = [m.value for m in at.main.markdown if not str(m.value).lstrip().startswith("**")] + [h.value for h in at.main.header] + [c.value for c in at.main.caption]
    raw = "\n".join(str(x) for x in parts)
    raw = re.sub(r"<style>.*?</style>", "", raw, flags=re.S)
    raw = re.sub(r"<svg.*?</svg>", "", raw, flags=re.S)
    return raw


def _open_page(fallback=False, v3=None, race=None):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=240)
    at.session_state["advanced"] = True
    at.session_state["adv_nav"] = "Race replay"                           # Advanced mode's tab bar (a segmented control keyed adv_nav)
    if fallback:
        at.session_state["rp_fallback"] = True
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    if race:
        at.selectbox(key="rp_race").set_value(race).run()
    if v3 is not None:
        at.toggle(key="rp_v3").set_value(v3).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


@pytest.mark.parametrize("race", ["United States Grand Prix", "Japanese Grand Prix"])
def test_page_apptest_renders_both_races_without_exceptions(race):
    at = _open_page(race=race)
    text = _texts(at)
    assert "Estimated, on paper" in text and "recorded 2025 data" in text and "simulations, not live" in text
    assert "23.6" not in text and "Pit stops through the race" in text and "The AI's calls" in text and "Gap right now" in text
    assert "Real team" in text and "AI strategist" in text
    assert [w for w in SM.JARGON if w in text.lower()] == []
    assert len(at.get("plotly_chart")) == 1                                  # the gap-over-race chart
    assert "1 laps" not in text                                              # proper singular for tyre age
    if race == "United States Grand Prix":
        assert "behind the real race in this simulation" in text.lower()
        ai_card = text.split("AI strategist would have finished", 1)[1][:400]          # the AI card shows no time against the real race
        assert not re.search(r"\d+\.\d s", ai_card.split("Physics strategist")[0])
        assert "size of the time gap is not shown" in text                  # the chart explains that it counts places for this race
    else:
        assert re.search(r"[+-]\d+\.\d s against the real race", text) and "gap in seconds" in text


def test_optional_second_ghost_toggle_is_off_by_default_and_adds_the_v3_card_and_chip():
    off = _open_page(race="United States Grand Prix")
    assert off.toggle(key="rp_v3").value is False
    t_off = _texts(off)
    assert "Second AI ghost" not in t_off and "AI strategist, compare-options prompt would have finished" not in t_off
    on = _open_page(race="United States Grand Prix", v3=True)
    t_on = _texts(on)
    assert "Second AI ghost" in t_on and "AI strategist, compare-options prompt would have finished" in t_on
    assert "23.6" not in t_on and [w for w in SM.JARGON if w in t_on.lower()] == []
    assert R.SHOWN_WORDING[1:] in t_on                                       # the V3 US run shows the same wording, never a time


def test_fallback_page_shows_the_lap_once_and_play_steps_by_the_chosen_speed():
    at = _open_page(fallback=True, race="Japanese Grand Prix")
    text = _texts(at)
    assert len(re.findall(r"Lap \d+ <span", text)) == 1                      # the lap number is shown once (not above the slider as well)
    assert at.slider(key="rp_lap").value == 1
    at.slider(key="rp_lap").set_value(20).run()
    assert not at.exception and "Lap 20 <span" in _texts(at)
    at.session_state["rp_playing"] = True
    at.session_state["rp_speed"] = "5x"
    at.session_state["rp_lap"] = 3
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["rp_lap"] == 8                                   # one tick at 5x moved the lap from 3 to 8
    last = _open_page(fallback=True, race="United States Grand Prix")
    last.slider(key="rp_lap").set_value(last.slider(key="rp_lap").max).run()
    assert not last.exception and "23.6" not in _texts(last)


def test_simple_mode_navigation_shows_the_replay_page():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=240)
    at.session_state["simple_nav"] = "Race replay"
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    text = _texts(at)
    assert "Estimated, on paper" in text and "23.6" not in text and "Coming next" not in text
    assert [w for w in SM.JARGON if w in text.lower()] == []


def test_tyre_age_is_pluralised_in_the_live_panels(us):
    import copy

    view = copy.deepcopy(P.lap_view(us, 20))
    view["real"]["age"], view["sim"]["age"] = 1, 12
    html_ = P.live_panels_html(us, view, P.SM.palette(R.load_config()) if hasattr(P, "SM") else {}, "#338ced") if False else None
    from app import simple as SM2
    from src.config import load_config

    html_ = P.live_panels_html(us, view, SM2.palette(load_config()), "#338ced")
    assert "1 lap old" in html_ and "12 laps old" in html_ and "1 laps" not in html_


def test_gap_figure_units_follow_the_withholding_rule(us, jp):
    f_us = P.gap_figure(us, None, 20, "#338ced", "#e24d8b", "#B9C2FF", False)
    f_jp = P.gap_figure(jp, None, 20, "#338ced", "#e24d8b", "#B9C2FF", False)
    assert f_us._unit == "places" and f_jp._unit == "s"
    assert "places" in f_us.layout.yaxis.title.text and "seconds" in f_jp.layout.yaxis.title.text
    assert all(float(v) == int(v) for v in f_us.data[0].y)                    # whole places, never a time
    assert len(f_us.data) == 2 and len(f_us.layout.shapes) == 2               # the line plus the current-lap marker; zero line and lap line
    marker = [d for d in f_us.data if d.mode == "markers"][0]
    assert list(marker.x) == [20]
    with_v3 = P.gap_figure(us, P._load_v3("United States Grand Prix"), 20, "#338ced", "#e24d8b", "#B9C2FF", True)
    assert len(with_v3.data) == 3


def test_gap_chart_words_explain_the_direction():
    assert "ahead" in P.gap_chart_words(True) and "behind" in P.gap_chart_words(True) and "seconds" in P.gap_chart_words(True)
    assert "places" in P.gap_chart_words(False) and "not shown" in P.gap_chart_words(False) and "seconds" not in P.gap_chart_words(False)


def test_component_payload_is_serialisable_and_the_v3_toggle_does_not_reset_the_component(us):
    import json

    from app import simple as SM2
    from src.config import load_config

    cols = P._colours(load_config(), SM2.palette(load_config()))
    v3 = P._load_v3("United States Grand Prix")
    a = P.component_payload(us, v3, cols, False)
    b = P.component_payload(us, v3, cols, True)
    json.dumps(a)
    assert a["token"] == b["token"] and a["show_v3"] is False and b["show_v3"] is True
    assert all("color" in t for t in a["toasts"]) and a["colours"]["ai"] == cols["llm"]
    assert not any("23.6" in (t.get("text", "") + t.get("reason", "")) for t in a["toasts"])


def test_the_browser_component_speaks_the_streamlit_protocol_and_animates_on_the_client():
    src = (ROOT / "app" / "replay_component" / "index.html").read_text()
    for needle in ("streamlit:componentReady", "streamlit:render", "streamlit:setComponentValue", "streamlit:setFrameHeight", "requestAnimationFrame",
                   "function ease(", 'id="play"', 'id="slider"', 'id="speed"', "toast"):
        assert needle in src, needle
    assert src.count('id="lapn"') == 1                                         # the lap number appears once in the component


def test_decisions_panel_has_a_fixed_height_scrolls_newest_first_and_the_heading_does_not_wrap(us):
    from app import simple as SM2
    from src.config import load_config

    pal = SM2.palette(load_config())
    html_ = P.decisions_html(us, 40, pal, "#338ced")
    assert f"height:{P.CALLS_HEIGHT}px" in html_ and "overflow-y:auto" in html_ and 'role="log"' in html_
    head = re.search(r"<h3[^>]*>(.*?)</h3>", html_).group(0)
    assert "white-space:nowrap" in head and "text-overflow:ellipsis" in head and "calls" in head
    assert "Newest first" in html_ and "Newest first" not in head                  # the explanation is on its own line, not in the heading
    laps = [int(m) for m in re.findall(r"Lap (\d+)</span>", html_)]
    assert laps == sorted(laps, reverse=True) and laps[0] <= 40 and len(laps) > 6    # newest at the top and every call so far, not only six
    assert len(P.decision_rows(us, 40)) == len(laps) and len(P.decision_rows(us, 40, n=3)) == 3
    assert "has not been asked yet" in P.decisions_html(us, 0, pal, "#338ced")
