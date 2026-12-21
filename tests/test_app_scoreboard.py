import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from app import scoreboard_view as SB
from app import simple as SM
from src.config import ROOT, load_config

CFG = load_config()
APP = str(ROOT / "app" / "app.py")
ADV = {k: {"name": v["name"], "color": v["light"]} for k, v in CFG["app"]["advisors"].items()}
TIE = float(CFG["scoreboard"]["tie_s"])


def _text(at) -> str:
    parts = []
    for kind in ("markdown", "caption", "info", "warning", "error", "success", "text", "title", "header", "subheader", "metric"):
        for el in getattr(at, kind):
            parts += [str(getattr(el, "value", "")), str(getattr(el, "label", ""))]
    return "\n".join(parts)


def _cases():
    rows = []
    for setup, basis, delta in ((0, "deterministic", 3.0), (1, "deterministic", -6.0), (2, "case_median", 0.5), (3, "case_median", np.nan),
                                (2, "call", 99.0)):          # the per-repeat 'call' row must never be used
        rows.append({"race": "R Grand Prix", "driver": "AAA", "tier": "clean", "setup": setup, "basis": basis, "pit_lap": 20 + setup,
                     "actual_lap": 22, "delta_s": delta, "scorable": not np.isnan(delta), "reason": "" if not np.isnan(delta) else "compound not identified"})
    return pd.DataFrame(rows)


def test_seconds_gained_is_minus_delta_and_unscorable_is_none():
    assert SB.gained_s(-4.2) == 4.2 and SB.gained_s(3.0) == -3.0 and SB.gained_s(float("nan")) is None and SB.gained_s(None) is None


def test_case_gains_uses_the_right_basis_and_marks_unscorable():
    g = {x["key"]: x for x in SB.case_gains(_cases(), "R Grand Prix", "AAA", ADV)}
    assert g["0"]["gained_s"] == -3.0 and g["1"]["gained_s"] == 6.0      # delta +3 s = the advisor was slower = -3 s gained
    assert g["2"]["gained_s"] == -0.5                                      # the case_median row, not the 99 s 'call' row
    assert g["3"]["gained_s"] is None and g["3"]["reason"] == "compound not identified"
    assert g["1"]["lap"] == 21 and g["1"]["team_lap"] == 22
    assert SB.case_gains(_cases(), "Other GP", "ZZZ", ADV)[0]["lap"] is None


def test_sentences_cost_gain_tie_and_unscorable():
    cost, gain, tie = {"gained_s": -4.2, "reason": ""}, {"gained_s": 12.0, "reason": ""}, {"gained_s": -1.0, "reason": ""}
    none = {"gained_s": None, "reason": "compound not identified"}
    assert "would have cost about 4.2 s" in SB.gain_sentence("X", cost, TIE) and "on paper" in SB.gain_sentence("X", cost, TIE)
    assert "would have gained about 12 s" in SB.gain_sentence("X", gain, TIE)
    assert "a tie" in SB.gain_sentence("X", tie, TIE) and f"within {TIE:g} s" in SB.gain_sentence("X", tie, TIE)
    assert "cannot be scored" in SB.gain_sentence("X", none, TIE)
    assert SB.plain_sentence(cost, TIE).startswith("On paper, this lap would have cost about 4.2 s")
    assert SB.plain_sentence(none, TIE) == "On paper this one cannot be scored."
    assert SM.jargon_in(" ".join(SB.plain_sentence(x, TIE) for x in (cost, gain, tie, none))) == []


def test_takeaways_from_rows():
    sb = pd.DataFrame({"basis": ["deterministic", "deterministic", "case_median", "case_median"], "setup": [0, 1, 2, 3], "tier": ["clean"] * 4,
                       "n_scorable": [5, 5, 5, 0], "mean_delta_s": [2.0, 6.0, 0.5, np.nan], "median_delta_s": [1.0, 5.0, 0.2, np.nan]})
    rows = SB.summary_rows(sb, "clean")
    assert list(rows["mean_gained_s"].round(1).fillna(-99)) == [-2.0, -6.0, -0.5, -99.0]            # sign flipped
    t = SB.scoreboard_takeaway(rows, "clean tier", TIE, ADV)
    assert "no advisor gained time" in t and "closest: AI, raw laps" in t and "furthest: Physics model" in t and "simulation" in t
    pos = rows.assign(mean_gained_s=[4.0, -6.0, -0.5, np.nan])
    assert "Tyre-age rule gained time" in SB.scoreboard_takeaway(pos, "clean tier", TIE, ADV)
    g = SB.case_gains(_cases(), "R Grand Prix", "AAA", ADV)
    assert "beat the team's call" in SB.card_takeaway(g, TIE)           # advisor 1 gained 6 s
    assert "No advisor could be scored" in SB.card_takeaway([{"gained_s": None}], TIE)


def test_case_frame_excludes_unscorable_and_calls():
    f = SB.case_frame(_cases())
    assert sorted(f["setup"]) == [0, 1, 2] and set(f["basis"]) == {"deterministic", "case_median"}
    assert f.loc[f["setup"] == 1, "gained_s"].iloc[0] == 6.0


def test_label_is_in_config():
    assert CFG["scoreboard"]["label"].startswith("Estimated, on paper")


def _advanced(page, race=None, driver=None):
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.toggle(key="advanced").set_value(True).run()
    at.segmented_control(key="adv_nav").set_value(page).run()
    if race:
        at.selectbox(key="case_race").set_value(race).run()
        at.selectbox(key="case_driver").set_value(driver).run()
    return at


def test_scoreboard_page_loads_with_label_tables_and_tier_toggle():
    at = _advanced("Scoreboard")
    assert not at.exception
    opts = at.segmented_control(key="adv_nav").options
    assert "Scoreboard" in opts and opts.index("Scoreboard") < opts.index("Pitwall replay")
    text = _text(at)
    assert CFG["scoreboard"]["label"] in text and "Seconds gained against the team's real first stop" in text and "Win / tie / loss (secondary)" in text
    assert len(at.dataframe) == 4
    at.segmented_control(key="tier_toggle").set_value("Clean").run()
    assert not at.exception and "clean tier" in _text(at)


def test_advisor_cards_show_the_per_case_scoreboard_card_with_label():
    at = _advanced("Advisor cards", "Japanese Grand Prix", "RUS")
    assert not at.exception
    text = _text(at)
    assert "Against the team's real call" in text and CFG["scoreboard"]["label"] in text and "on paper" in text


def test_results_summary_has_scoreboard_section():
    at = _advanced("Results summary")
    assert not at.exception
    assert "Scoreboard: seconds gained against the team's real first stop" in _text(at)


def test_simple_mode_has_one_plain_sentence_per_advisor_and_no_jargon():
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception
    text = _text(at)
    assert text.count("On paper") >= 4 and SM.jargon_in(text) == []
    assert "estimates from a simulation" in text
