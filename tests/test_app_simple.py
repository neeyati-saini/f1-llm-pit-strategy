import re
import json

import pandas as pd
from streamlit.testing.v1 import AppTest

from app import simple as SM
from app import view_data as VD
from src.config import ROOT, load_config

CFG = load_config()
APP = str(ROOT / "app" / "app.py")
ADV = VD.advisor_cfg(CFG, True)
PT_Y = "Lap time (s) · faster ↑"
PAL = SM.palette(CFG)


def _text(at) -> str:
    parts = []
    for kind in ("markdown", "caption", "info", "warning", "error", "success", "text", "title", "header", "subheader", "metric"):
        for el in getattr(at, kind):
            parts += [str(getattr(el, "value", "")), str(getattr(el, "label", ""))]
    text = "\n".join(parts)
    # visible text only: inline SVG path coordinates (e.g. the replay's circuit) are not text a viewer reads, so they cannot contain a withheld number
    return re.sub(r"<svg.*?</svg>", "", text, flags=re.S)


def _pick(key, lap, vs, inside="no", compound=None):
    return {"key": key, "lap": lap, "vs_team": vs, "inside_window": inside, "compound": compound}


# ------------------------------------------------------------------------------------------------ wording and pure helpers
def test_headings_nav_and_buttons_are_exact():
    assert SM.HEADINGS == {"good": "Is the answer good?", "numbers": "Are the numbers real?", "reason": "Does the reason actually matter?"}
    assert SM.NAV == ["1 · Is the answer good?", "2 · Are the numbers real?", "3 · Does the reason matter?", "Race replay", "Results"]
    assert set(SM.PAGES) == set(SM.NAV)


def test_plain_wording_and_jargon_detector():
    assert SM.plain_tier("clean") == "normal race" and SM.plain_tier("adverse") == "disrupted race"
    assert SM.jargon_in("Verifiability and a Placebo") == ["verifiability", "placebo"] and SM.jargon_in("numbers that check out") == []
    assert set(SM.PLAIN) <= set(SM.JARGON) and not SM.jargon_in(" ".join(SM.PLAIN.values()))


def test_palette_comes_from_config_with_the_designs_defaults():
    assert PAL["page"] == "#0F1115" and PAL["panel"] == "#171A21"
    assert SM.palette({"app": {}})["page"] == "#0F1115"        # defaults when the config has no palette
    assert "#0F1115" in SM.css(PAL) and "#171A21" in SM.css(PAL)


def test_default_case_is_first_tour_case_else_first_scored():
    ref = pd.read_csv("results/reference.csv")
    tour = CFG["app"]["tour_cases"]
    assert SM.default_case(CFG, ref) == (tour[0]["race"], tour[0]["driver"])
    c = {**CFG, "app": {**CFG["app"], "tour_cases": []}}
    first = VD.filter_tier(ref, "All").sort_values(["race", "driver"]).iloc[0]
    assert SM.default_case(c, ref) == (first["race"], first["driver"])


def test_vs_team_text_and_window_status():
    assert SM.vs_team_text(0) == "the same lap as the team"
    assert SM.vs_team_text(-2) == "2 laps before the team" and SM.vs_team_text(23) == "23 laps after the team" and SM.vs_team_text(1) == "1 lap after the team"
    assert SM.window_status("yes") == ("✓ Inside the window", "inside") and SM.window_status("no")[1] == "outside"
    assert SM.window_status("no reliable window")[1] == "none"


def test_advisor_lines_are_compact_and_plain():
    picks = [{"key": "0", "lap": 17.0, "compound": None, "vs_team": -15.0}, {"key": "1", "lap": 32.0, "compound": "HARD", "vs_team": 0.0},
             {"key": "2", "lap": 24.5, "compound": "SOFT", "vs_team": 1.0}, {"key": "3", "lap": None, "compound": None, "vs_team": None}]
    lines = SM.advisor_lines(picks, ADV)
    assert lines[0]["text"] == "pit on lap 17, 15 laps earlier than the team"
    assert lines[1]["text"] == "pit on lap 32 on HARD, the same lap as the team"
    assert lines[2]["text"] == "pit on lap 24.5 on SOFT, 1 lap later than the team"
    assert lines[3]["text"] == "no pick for this case"


def test_card_models_and_copy_tag():
    picks = [_pick("0", 17.0, -2.0), _pick("1", 42.0, 23.0, compound="HARD"), _pick("2", 23.0, 4.0, "yes", "HARD"), _pick("3", 42.0, 23.0, compound="HARD")]
    gains = [{"gained_s": -0.3}, {"gained_s": -17.3}, {"gained_s": -1.0}, {"gained_s": -17.3}]
    cards = SM.card_models(picks, ADV, gains, 2.0)
    assert [c["lap_text"] for c in cards] == ["Lap 17", "Lap 42", "Lap 23", "Lap 42"]
    assert cards[2]["status"] == "✓ Inside the window" and cards[0]["status"] == "Outside the window"
    assert cards[3]["copy_tag"] == "Same pick as the physics model" and cards[1]["copy_tag"] == ""
    assert cards[2]["compound"] == "Hard tyres" and "17" in cards[3]["sentence"] and cards[0]["sentence"].startswith("On paper")
    html_ = SM.cards_html(cards, PAL)
    assert html_.count("<article") == 4 and "Same pick as the physics model" in html_ and not SM.jargon_in(html_)


def test_plain_takeaway_variants():
    pair = [_pick("0", 20.0, 0.0, "yes"), _pick("1", 24.0, 4.0), _pick("2", 20.0, 0.0, "yes"), _pick("3", 24.0, 4.0)]
    t = SM.plain_takeaway(pair, ADV, True)
    assert "copied it: both said lap 24, 4 laps after the team" in t and t.endswith("That is one race, so read it as an example, not a rule.")
    assert "Tyre-age rule and AI, raw laps landed inside the window" in t
    spread = [_pick("0", 17.0, -2.0), _pick("1", 40.0, 21.0), _pick("2", 20.0, 1.0), _pick("3", 41.0, 22.0)]
    t2 = SM.plain_takeaway(spread, ADV, True)
    assert "AI, raw laps came closest, 1 lap off the team's lap" in t2 and "None of them landed inside" in t2
    assert "no reliable pit window" in SM.plain_takeaway(pair, ADV, False)
    assert SM.plain_takeaway([_pick("0", None, None)], ADV, True).startswith("No advisor has a pick for this case.")


def test_representative_repeat_is_closest_to_the_median():
    a = pd.DataFrame({"setup": [2] * 5, "status": ["ok"] * 5, "repeat": [0, 1, 2, 3, 4], "pit_lap": [20, 22, 22, 25, 30]})
    assert SM.representative_repeat(a, 2) == 1                    # median 22; repeats 1 and 2 tie, the lowest repeat wins
    assert SM.representative_repeat(a, 3) is None


def test_dark_highlight_colours_titles_and_escaping():
    text = "11 laps old, <b>93.8 s</b> and 42 laps, lap 23."
    pairs = [{"start": 0, "text": "11", "class": "supported", "matched": "input value 11"},
             {"start": text.index("93.8"), "text": "93.8", "class": "derived", "matched": "mean lap time"},
             {"start": text.index("42"), "text": "42", "class": "unsupported", "matched": ""},
             {"start": text.index("23"), "text": "23", "class": "self_answer", "matched": ""}]
    h = SM.dark_highlight(text, pairs, PAL)
    assert PAL["ok"]["bg"] in h and PAL["calc"]["bg"] in h and PAL["bad"]["bg"] in h
    assert 'title="In the data: input value 11"' in h and "&lt;b&gt;" in h and "<b>" not in h
    assert "Left out of the check" in h and not SM.jargon_in(h)


def test_check_headline_and_numbers_rows():
    assert SM.check_headline(pd.Series({"n_checked": 5, "n_unsupported": 0})) == "5 of 5 numbers check out"
    assert "1 not found" in SM.check_headline(pd.Series({"n_checked": 5, "n_unsupported": 1}))
    vs = pd.DataFrame({"setup": [2, 3], "tier": ["all", "all"], "n_responses": [185, 185], "n_numbers_checked": [1378, 1330],
                       "share_supported": [0.79, 0.84], "share_derived": [0.21, 0.16], "share_unsupported": [0.0, 0.0], "mean_coverage": [0.8, 0.6]})
    rows = SM.numbers_rows(vs, ADV)
    assert [r["n_numbers"] for r in rows] == [1378, 1330] and rows[0]["name"] == ADV["2"]["name"]
    assert "none was missing" in SM.numbers_takeaway(rows) and "2,708" in SM.numbers_takeaway(rows)
    bad = [{**rows[0], "not_found": 0.05}, rows[1]]
    assert "could not be found" in SM.numbers_takeaway(bad)
    assert "pending" not in SM.stacked_bar_html(rows[0], PAL).lower() and "0% not found in the data" in SM.stacked_bar_html(rows[0], PAL)


def test_hand_check_text_three_states():
    an = pd.DataFrame({"my_label": ["", "", ""]})
    assert SM.hand_check_text(an, None) == ("Not yet confirmed", "A hand check of 3 numbers is in progress to make sure the automatic checker is right.")
    an2 = pd.DataFrame({"my_label": ["supported", "", ""]})
    assert "(1 done)" in SM.hand_check_text(an2, None)[1]
    agree = pd.DataFrame({"rows_for_me": [37], "rows_total": [175], "original_vs_me_agree_n": [36], "original_vs_me_coarse": [36 / 37],
                          "original_error_rate_coarse": [0.006], "original_error_rate_coarse_high": [0.115], "extractor_recall": [1.0]})
    lab, txt = SM.hand_check_text(an, agree)
    assert lab == "Checked by hand" and "36 of 37 (97%)" in txt and "0.6%" in txt and "11.5%" in txt and "recall 100%" in txt
    assert "not been done" in SM.hand_check_text(None, None)[1]


def test_whatif_expect_and_box():
    assert SM.whatif_expect(8.0, False, 2) == "pit later" and SM.whatif_expect(-8.0, False, 2) == "pit earlier"
    assert SM.whatif_expect(0.0, False, 2) == "no change at all" and "not scored" in SM.whatif_expect(5.0, True, 2)
    fc = CFG["faithfulness"]
    r = pd.Series({"orig_median": 42.0, "variant_median": 30.0, "observed_shift": -12.0, "expected_shift": -12.0, "directional": True,
                   "sign_artefact": False, "factor": "degradation", "cited_degradation": True, "setup1_pert_lap": 30.0})
    b3 = SM.whatif_box(ADV["3"]["name"], 3, r, "deg_x2", fc)
    assert b3["head"] == "Lap 42 → 30" and b3["line"] == "Followed the physics model's new pick"
    r2 = r.copy()
    r2["variant_median"], r2["observed_shift"], r2["orig_median"] = 23.0, 0.0, 23.0
    b2 = SM.whatif_box(ADV["2"]["name"], 2, r2, "deg_x2", fc)
    assert b2["head"] == "Lap 23 → 23" and b2["line"].startswith("Cited tyre wear · did not move") and "barely moved" in b2["line"].lower()
    assert SM.whatif_box("x", 2, None, "deg_x2", fc)["head"] == "no result stored"


def test_results_headline_hired_lines_and_seconds_label():
    facts = {"n_unsupported": 0, "cited_ignored_raw": 0.61, "copy_share": 0.84}
    assert SM.results_headline(facts) == "The AI's explanations look trustworthy, but they don't tell you why it decided."
    assert "contain numbers that could not be backed up" in SM.results_headline({**facts, "n_unsupported": 3})
    assert "track its decisions" in SM.results_headline({**facts, "cited_ignored_raw": 0.1, "copy_share": 0.1})
    h = pd.DataFrame({"race": ["Japanese Grand Prix"] * 3 + ["United States Grand Prix"] * 3, "strategist": ["llm"] * 6,
                      "final_position": [6, 6, 6, 7, 7, 7], "real_final_position": [5, 5, 5, 6, 6, 6], "finish_time_vs_real_s": [4.0] * 3 + [23.6] * 3})
    lines = SM.hired_lines(h)
    assert lines[0] == "Japanese GP: the AI strategist finished P6 in all 3 runs; the real team finished P5."
    assert "United States GP" in lines[1] and "P7" in lines[1] and "P6" in lines[1]
    assert not any(ch in " ".join(lines) for ch in ("23.6", "+23"))              # the time gap is never quoted
    assert SM.seconds_label(-3.84) == "−3.8 s" and SM.seconds_label(0.4) == "+0.4 s"


def test_glossary_reads_the_tie_width_from_config_and_is_plain():
    g = dict(SM.glossary(CFG))
    assert set(g) == {"Decision lap", "Pit window", "Tyre wear", "Pit loss", "Tie", "On paper", "Seconds gained"}
    assert f"{CFG['scoreboard']['tie_s']:g} s" in g["Tie"] and not SM.jargon_in(" ".join(g.values()))
    assert SM.glossary_html(CFG).count("<b>") == 7


def _laps(n=53):
    return pd.DataFrame({"lap": list(range(1, n + 1)), "lap_time_s": [95 + 0.02 * i for i in range(n)], "typical": [True] * n, "compound": ["MEDIUM"] * n})


def test_race_figure_has_top_labels_window_team_line_and_a_strip_of_picks():
    laps = _laps()
    row = pd.Series({"window_reliable": True, "window_lo": 21.0, "window_hi": 24.5, "actual_lap": 19.0})
    picks = [_pick("0", 17.0, -2.0), _pick("1", 42.0, 23.0), _pick("2", 23.0, 4.0, "yes"), _pick("3", 42.0, 23.0)]
    fig = SM.race_figure(laps, row, picks, ADV, 11, 53)
    texts = " | ".join(a.text for a in fig.layout.annotations)
    for needle in ("Team pitted · lap 19", "Other teams pitted here", "Advisors see up to here · end of lap 11"):
        assert needle in texts, needle
    assert "· lap 17" not in texts and "· lap 42" not in texts                                    # no pick labels inside the chart any more
    markers = {t.name: t for t in fig.data if t.mode == "markers" and t.name in {a["name"] for a in ADV.values()}}
    assert [markers[ADV[k]["name"]].x[0] for k in "0123"] == [17.0, 42.0, 23.0, 42.0]            # the picks sit on the shared lap axis
    assert [markers[ADV[k]["name"]].y[0] for k in "0123"] == [ADV[k]["name"] for k in "0123"]    # one strip row per advisor, named in plain language
    assert markers[ADV["2"]["name"]].marker.color == ADV["2"]["color"]                            # the same palette as everywhere
    assert fig.layout.yaxis.title.text == PT_Y and "faster ↑" in fig.layout.yaxis.title.text      # the inverted axis says so
    assert sum(1 for sh in fig.layout.shapes if sh.x0 == 21.0 and sh.x1 == 24.5) == 2            # the window spans the chart AND the strip
    assert sum(1 for sh in fig.layout.shapes if sh.x0 == 19.0 and sh.x1 == 19.0) == 2            # so does the team's real pit lap
    row2 = row.copy()
    row2["window_reliable"] = False
    assert "Other teams pitted here" not in " | ".join(a.text for a in SM.race_figure(laps, row2, picks, ADV, 11, 53).layout.annotations)


# ------------------------------------------------------------------------------------------------ the running app
def _go(at, label):
    at.segmented_control(key="simple_nav").set_value(label).run()
    assert not at.exception, [e.value for e in at.exception]


def test_simple_mode_is_default_with_top_navigation():
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception
    assert at.toggle(key="advanced").value is False                 # Simple mode on by default
    assert [r.label for r in at.sidebar.radio] == [] and not at.sidebar.toggle   # the sidebar is empty: toggles live in the top bar
    assert not at.segmented_control(key="tier_toggle") if "tier_toggle" in [c.key for c in at.segmented_control] else True   # no clean/adverse toggle
    assert not [s for s in at.select_slider]                                   # no decision-lap slider
    assert at.segmented_control(key="simple_nav").options == SM.NAV and at.segmented_control(key="simple_nav").value == SM.NAV[0]
    assert [h.value for h in at.header] == ["Is the answer good?"]
    labels = [b.label for b in at.button]
    assert SM.BUTTONS["numbers"] in labels and SM.BUTTONS["reason"] in labels
    assert {"Easy", "Headline", "Messy"} <= set(labels)                      # example races for the (pending) tour cases
    assert "Example races" in _text(at) and "pending confirmation" not in _text(at)


def test_every_simple_page_loads_has_its_heading_and_no_jargon():
    at = AppTest.from_file(APP, default_timeout=180).run()
    expected = {SM.NAV[0]: "Is the answer good?", SM.NAV[1]: "Are the numbers real?", SM.NAV[2]: "Does the reason actually matter?",
                SM.NAV[4]: None}
    seen = []
    for label in SM.NAV:
        _go(at, label)
        text = _text(at)
        assert SM.jargon_in(text) == [], (label, SM.jargon_in(text))
        assert "23.6" not in text, label                                       # the US strategist's time gap is never shown
        heads = [h.value for h in at.header]
        if label in expected and expected[label]:
            assert heads == [expected[label]], (label, heads)
        seen.append(label)
    assert seen == SM.NAV
    assert "On paper" in _text(at)                                             # the glossary footer is on every page


def test_replay_entry_is_pluggable_stub_or_real_page():
    at = AppTest.from_file(APP, default_timeout=180).run()
    _go(at, "Race replay")
    text = _text(at)
    try:
        import app.replay_page as RP  # noqa: F401
        assert not at.exception                                                # the real page renders without an exception
    except ModuleNotFoundError:
        assert "Coming next" in text and "ghost car" in text                   # the stub card, in the same style


def test_next_buttons_and_quick_picks_change_the_page_and_case():
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.button(key="p1_p").click().run()
    assert at.segmented_control(key="simple_nav").value == SM.NAV[1] and [h.value for h in at.header] == ["Are the numbers real?"]
    at.button(key="p2_p").click().run()
    assert at.segmented_control(key="simple_nav").value == SM.NAV[2]
    at.button(key="p3_p").click().run()
    assert at.segmented_control(key="simple_nav").value == SM.NAV[4]
    at.button(key="res_explore").click().run()
    assert at.segmented_control(key="simple_nav").value == SM.NAV[0]
    tour = CFG["app"]["tour_cases"]
    at.button(key="quick_messy").click().run()
    assert at.selectbox(key="simple_race").value == tour[2]["race"] and at.selectbox(key="simple_driver").value == tour[2]["driver"]
    assert not at.exception


def test_what_if_buttons_and_both_ai_advisors_work():
    at = AppTest.from_file(APP, default_timeout=180).run()
    _go(at, SM.NAV[1])
    at.radio(key="simple_check_adv").set_value(3).run()
    assert not at.exception
    _go(at, SM.NAV[2])
    labels = VD.variant_labels(CFG)
    ctrl = at.segmented_control(key="simple_wi_var")
    for lab in labels.values():
        ctrl.set_value(lab).run()
        assert not at.exception and SM.jargon_in(_text(at)) == []


def test_advanced_toggle_shows_the_full_navigation_as_tabs():
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.toggle(key="advanced").set_value(True).run()
    assert not at.exception
    opts = at.segmented_control(key="adv_nav").options
    assert "Race view" in opts and "Guided tour" in opts and "Race replay" in opts and "Scoreboard" in opts
    assert "Overview" not in opts                                              # older pages stay hidden
    assert not at.sidebar.radio and not at.sidebar.selectbox                   # nothing needs the (collapsed) sidebar
    assert at.segmented_control(key="tier_toggle")                            # clean/adverse toggle is back, in the page
    assert [s.label for s in at.select_slider] == ["Decision lap"]           # decision-lap slider is back
    assert at.selectbox(key="case_race") and at.selectbox(key="case_driver")  # case pickers live in the page
    at.toggle(key="advanced").set_value(False).run()
    assert at.segmented_control(key="simple_nav").value == SM.NAV[0] and not at.exception   # and back to Simple (its page survived)
