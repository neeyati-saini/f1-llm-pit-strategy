"""app/plotly_theme.py: the one Plotly theme, the label-lane layout (no overlaps), the data behind every converted chart, button contrast, Results tiles."""
import pandas as pd
import pytest

from app import plotly_theme as PT
from app import pitwall_data as PD
from app import simple as SM
from app import view_data as VD
from src.config import ROOT, load_config

CFG = load_config()
ADV = PT.advisor_colors(True)
REF = pd.read_csv(ROOT / "results" / "reference.csv")


def _pick(key, lap, vs, inside="no"):
    return {"key": key, "lap": lap, "vs_team": vs, "inside_window": inside, "compound": None}


def _synthetic_laps(n=53):
    return pd.DataFrame({"lap": list(range(1, n + 1)), "lap_time_s": [95 + 0.02 * i for i in range(n)], "typical": [True] * n, "compound": ["MEDIUM"] * n})


# ------------------------------------------------------------------------------------------------ apply(): stable signature, palette from config
def test_apply_signature_palette_and_thick_lines():
    import inspect

    import plotly.graph_objects as go

    assert list(inspect.signature(PT.apply).parameters) == ["fig", "dark", "height"]          # the replay agent relies on this
    fig = go.Figure(go.Scatter(x=[1, 2, 3], y=[1, 2, 3], mode="lines", line=dict(width=1)))
    out = PT.apply(fig, dark=True, height=300)
    assert out is fig and fig.layout.height == 300
    assert fig.layout.paper_bgcolor == CFG["app"]["simple_palette"]["panel"]
    assert list(fig.layout.colorway[:4]) == [ADV[k]["color"] for k in "0123"]                  # the advisors' colours, from config
    assert fig.data[0].line.width >= CFG["app"]["chart"]["line_width"]                         # thicker lines
    assert fig.layout.transition.duration == CFG["app"]["chart"]["transition_ms"]
    PT.apply(fig, dark=True)                                                                  # idempotent
    assert fig.data[0].line.width == CFG["app"]["chart"]["line_width"]
    light = PT.apply(go.Figure(go.Scatter(x=[1], y=[1])), dark=False)
    assert light.layout.paper_bgcolor == "rgba(0,0,0,0)"
    assert PT.tier_colors() == CFG["app"]["tier_colors"]


# ------------------------------------------------------------------------------------------------ label lanes
def test_stagger_labels_never_overlap_and_separate_a_crowd():
    items = [{"id": "dec", "x": 13, "text": "Advisors see up to here · end of lap 13", "anchor": "left"},
             {"id": "win", "x": 15.3, "text": "Other teams pitted here", "anchor": "center"},
             {"id": "team", "x": 20, "text": "Team pitted · lap 20", "anchor": "left"}]
    lanes = PT.stagger_labels(items, 1, 57, 1100)
    assert len(set(lanes.values())) == 3 and PT.overlaps(items, lanes, 1, 57, 1100) == 0
    far = [{"id": "a", "x": 2, "text": "short", "anchor": "left"}, {"id": "b", "x": 50, "text": "short", "anchor": "left"}]
    assert set(PT.stagger_labels(far, 1, 57, 1100).values()) == {0}                           # labels that fit side by side share a lane
    packed = [{"id": str(i), "x": 10 + i * 0.1, "text": "x" * 30, "anchor": "left"} for i in range(9)]
    lanes9 = PT.stagger_labels(packed, 1, 57, 1100, lanes=4)
    assert max(lanes9.values()) <= 3                                                          # never more lanes than asked for


def test_spanish_gp_rus_labels_do_not_collide_when_the_decision_lap_is_inside_the_window():
    row = REF[(REF["race"] == "Spanish Grand Prix") & (REF["driver"] == "RUS")].iloc[0]
    total, dec = int(row["total_laps"]), VD.decision_lap_options(int(row["total_laps"]), CFG)[1]["lap"]
    assert row["window_lo"] <= dec <= row["window_hi"]                                         # the case the bug report named
    laps = VD.driver_laps(PD.load_race("Spanish Grand Prix", CFG["experiment"]["season"], ROOT / "data"), "RUS")
    picks = [_pick("0", 15.0, -5.0), _pick("1", 19.0, -1.0, "yes"), _pick("2", 16.0, -4.0, "yes"), _pick("3", 19.0, -1.0, "yes")]
    fig = PT.lap_chart(laps, row, picks, ADV, dec, total, VD.y_domain(laps))
    top = {a.text.replace("<b>", "").replace("</b>", ""): a for a in fig.layout.annotations if a.yref == "paper"}
    assert len(top) == 3
    assert len({a.yshift for a in top.values()}) == 3                                          # three different lanes: nothing printed over anything
    rows = {tr.name: tr.y[0] for tr in fig.data if tr.mode == "markers" and tr.name in {v["name"] for v in ADV.values()}}
    assert rows[ADV["1"]["name"]] != rows[ADV["3"]["name"]]                                    # two advisors on lap 19: separate strip rows, so no overlap
    assert [tr.x[0] for tr in fig.data if tr.name in (ADV["1"]["name"], ADV["3"]["name"]) and tr.mode == "markers"] == [19.0, 19.0]


# ------------------------------------------------------------------------------------------------ the lap chart's data equals the source frames
def test_lap_chart_plots_the_source_data_and_animates_to_it():
    laps = _synthetic_laps()
    row = pd.Series({"window_reliable": True, "window_lo": 21.0, "window_hi": 24.5, "actual_lap": 19.0})
    picks = [_pick("0", 17.0, -2.0), _pick("2", 23.0, 4.0, "yes")]
    fig = PT.lap_chart(laps, row, picks, ADV, 11, 53, VD.y_domain(laps))
    hidden, seen = fig.data[0], fig.data[1]
    assert list(seen.x) == list(range(1, 12)) and list(seen.y) == list(laps[laps["lap"] <= 11]["lap_time_s"])        # what the advisors saw
    assert list(hidden.x) == list(range(11, 54)) and list(hidden.y) == list(laps[laps["lap"] >= 11]["lap_time_s"])   # the rest, greyed
    assert hidden.line.width >= CFG["app"]["chart"]["line_width"]
    pick = next(t for t in fig.data if t.name == ADV["2"]["name"] and t.mode == "markers")
    assert pick.x[0] == 23.0 and pick.y[0] == ADV["2"]["name"]                                                        # in the strip, at the pick lap
    assert PT.y_at(laps, 23.0) == pytest.approx(95 + 0.02 * 22)                                                       # helper still reads the line
    assert sum(1 for s in fig.layout.shapes if s.x0 == 21.0 and s.x1 == 24.5) == 2                                    # the window spans both panels
    assert fig.layout.xaxis.range == fig.layout.xaxis2.range == (1, 53)                                              # one shared lap axis
    assert fig.layout.yaxis.title.text == PT.Y_AXIS_TITLE and "faster ↑" in PT.Y_AXIS_TITLE and "(s)" in PT.Y_AXIS_TITLE
    assert fig.layout.yaxis.range[0] > fig.layout.yaxis.range[1]                                                      # inverted on purpose, and labelled
    assert len(fig.frames) == CFG["app"]["chart"]["draw_in_frames"]
    last = fig.frames[-1]
    assert list(last.data[1].x) == list(seen.x) and list(last.data[1].y) == list(seen.y)                               # the draw-in ends on the full line
    assert fig.layout.updatemenus[0].buttons[0].method == "animate"
    assert not PT.lap_chart(laps, row, picks, ADV, 11, 53, VD.y_domain(laps), animate=False).frames


# ------------------------------------------------------------------------------------------------ shared charts: same numbers as the frames
def test_hbar_grouped_bar_and_dot_figure_carry_the_source_numbers():
    f = PT.hbar(["a", "b"], [1.5, -2.0], ["#111111", "#222222"], "x")
    assert list(f.data[0].x) == [1.5, -2.0] and list(f.data[0].y) == ["a", "b"]
    g = PT.grouped_bar(["A", "B"], [{"name": "v1", "values": [0.5, 0.6], "color": "#ff0000"}, {"name": "v2", "values": [0.9, 0.95], "color": "#00ff00"}], "y", (0, 1))
    assert [list(t.y) for t in g.data] == [[0.5, 0.6], [0.9, 0.95]] and g.layout.yaxis.range == (0, 1)
    df = pd.DataFrame({"setup": [0, 0, 1, 2, 3], "gained_s": [-1.0, 2.0, -5.0, 0.5, -3.0], "race": ["R"] * 5, "driver": ["A"] * 5, "pit_lap": [20] * 5, "actual_lap": [22] * 5})
    d = PT.dot_figure([("all", df)], ADV, 2.0, (-8.0, 6.0))
    dots = [t for t in d.data if t.mode == "markers" and t.name in {a["name"] for a in ADV.values()}]
    assert sorted(y for t in dots for y in t.y) == sorted(df["gained_s"])                     # every case is a dot, with its seconds
    mean0 = next(t for t in d.data if t.name == f"{ADV['0']['name']} mean")
    assert mean0.y[0] == pytest.approx(0.5) and next(t for t in d.data if t.name == f"{ADV['0']['name']} median").y[0] == pytest.approx(0.5)
    assert any(s.y0 == -2.0 and s.y1 == 2.0 for s in d.layout.shapes)                           # the tie band


# ------------------------------------------------------------------------------------------------ buttons: contrast and the CSS that forces it
def test_every_button_state_meets_wcag_aa():
    pal = SM.palette(CFG)
    for name, fg, bg in SM.button_pairs(pal):
        assert SM.contrast_ratio(fg, bg) >= 4.5, (name, fg, bg, SM.contrast_ratio(fg, bg))
    assert SM.contrast_ratio("#FFFFFF", "#FFFFFF") == pytest.approx(1.0) and SM.contrast_ratio("#000000", "#FFFFFF") == pytest.approx(21.0)


def test_css_forces_button_text_colour_on_the_label_and_covers_every_state():
    css = SM.css(SM.palette(CFG))
    primary_rule = '[data-testid="stBaseButton-primary"] *{color:' + SM.BUTTON_INK + ' !important}'
    assert primary_rule in css.replace(" ", "").replace(primary_rule.replace(" ", ""), primary_rule) or "button[kind=\"primary\"] *" in css
    assert 'button[kind="primary"]:hover' in css and ":disabled" in css and ":focus-visible" in css      # hover, disabled and focus states
    assert "#FFFFFF !important" in css and SM.BUTTON_INK in css
    for sel in (".st-key-simple_nav", ".st-key-adv_nav"):                                                  # tab labels never run together
        assert sel in css + SM.global_css()
    assert "gap:6px 38px" in css and "gap:4px 34px" in SM.global_css() and "margin:0 4px" in css
    assert "max-width:1200px" in SM.global_css() and "smFade" in SM.global_css() and "prefers-reduced-motion" in SM.global_css()


# ------------------------------------------------------------------------------------------------ Results: three tiles
def test_results_tiles_are_generated_from_the_facts():
    facts = {"n_advisors": 4, "n_gained_all": 0, "n_cases": 37, "n_unsupported": 0, "n_numbers": 2708, "cited_ignored_raw": 0.61, "copy_share": 0.84}
    tiles = SM.results_tiles(facts, ("Not yet confirmed", "A hand check of 175 numbers is in progress to make sure the automatic checker is right."))
    assert [t["q"] for t in tiles] == list(SM.HEADINGS.values())
    assert tiles[0]["big"] == "0 of 4" and "37 cases" in tiles[0]["sub"] and "On paper" in tiles[0]["sub"]
    assert tiles[1]["big"] == "0%" and "2,708" in tiles[1]["cap"] and "hand check of 175" in tiles[1]["sub"]
    assert tiles[2]["big"] == "61%" and "84%" in tiles[2]["sub"]
    html = SM.tiles_html(tiles)
    assert html.count('class="sm-tile"') == 3 and SM.jargon_in(html) == []
    other = SM.results_tiles({**facts, "n_gained_all": 2, "cited_ignored_raw": 0.1}, ("x", "y"))
    assert other[0]["big"] == "2 of 4" and other[2]["big"] == "10%"                           # nothing typed: the tiles follow the facts


def test_results_page_shows_the_tiles_first_and_the_cards_after():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=180).run()
    at.segmented_control(key="simple_nav").set_value(SM.NAV[4]).run()
    assert not at.exception
    html = "\n".join(str(m.value) for m in at.markdown)
    assert html.index('class="sm-tiles"') < html.index("Messy races") and html.count('class="sm-tile"') == 3
    for h in SM.HEADINGS.values():
        assert h in html
    assert SM.jargon_in(html) == []
