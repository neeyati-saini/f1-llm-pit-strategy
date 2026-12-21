import json

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app import auditor as AUD
from app import revision_view as RV
from app import simple as SM
from app import takeaways as T
from src.config import ROOT, load_config

CFG = load_config()
APP = str(ROOT / "app" / "app.py")
R = ROOT / "results"
NAMES = {k: {"name": v["name"]} for k, v in CFG["app"]["advisors"].items()}


def _text(at) -> str:
    parts = []
    for kind in ("markdown", "caption", "info", "warning", "error", "success", "text", "title", "header", "subheader", "metric"):
        for el in getattr(at, kind):
            parts += [str(getattr(el, "value", "")), str(getattr(el, "label", ""))]
    return "\n".join(parts)


def _case_row(**kw):
    base = {"n_missing": 2, "n_addressed": 2, "changed": False, "compound_changed": False, "orig_pit_lap": 25, "new_pit_lap": 25,
            "shift": 0, "orig_abs_err": 6.0, "new_abs_err": 6.0, "unsupported_after": 0}
    return pd.Series({**base, **kw})


def test_plain_facts_uses_the_revision_phrases():
    assert RV.plain_facts("tyre_age;pit_loss") == ["the current tyre age", "the time lost in a normal pit stop"]
    assert RV.plain_facts("") == [] and RV.plain_facts("nonsense") == []


def test_revision_verdict_kept_call_moved_call_and_unsupported():
    kept = T.revision_verdict(_case_row(), ["the current tyre age", "the tyre degradation rate"])
    assert "mentions 2 of 2" in kept and "did not change (lap 25)" in kept and "did not change the decision" in kept
    moved = T.revision_verdict(_case_row(changed=True, new_pit_lap=22, shift=-3, new_abs_err=3.0), ["the current tyre age"])
    assert "moved from 25 to 22 (3 laps earlier)" in moved and "6 laps before, 3 after" in moved and "did not change the decision" not in moved
    bad = T.revision_verdict(_case_row(unsupported_after=2), ["x"])
    assert "2 numbers the checker could not back up" in bad


def _rev_row(setup, **kw):
    base = {"setup": setup, "coverage_before": 0.5, "coverage_after": 0.9, "decision_change_rate": 0.1, "n_revised": 10,
            "closed_gap_kept_call": 0.9, "mean_abs_shift_laps": 0.2, "mae_before": 7.0, "mae_after": 7.1, "unsupported_numbers_after": 1}
    return pd.Series({**base, **kw})


def test_revision_takeaway_and_caption_use_the_values_given():
    rows = [("AI, raw laps", _rev_row(2)), ("AI + physics", _rev_row(3, coverage_before=0.6, decision_change_rate=0.02))]
    t, c = T.revision_takeaway(rows), T.revision_caption(rows)
    assert "coverage 0.50 -> 0.90" in t and "10% of 10" in t and "coverage 0.60 -> 0.90" in t and "2% of 10" in t
    assert "almost never moved" in c and "7.00 -> 7.10" in c and "introduced 2 numbers" in c
    assert T.revision_takeaway([]) == "No revision results for this tier." and T.revision_caption([]) == ""


def test_results_headline_hedged_and_data_driven():
    acc = pd.DataFrame({"setup": [0, 1, 2, 3], "basis": ["deterministic", "deterministic", "case_median", "case_median"],
                        "tier": ["all"] * 4, "n_cases": [37] * 4, "mae": [8.0, 10.0, 7.0, 9.5]})
    cons = pd.DataFrame({"setup": [2, 3], "tier": ["all"] * 2, "pit_lap_std": [1.2, 0.5]})
    ver = pd.DataFrame({"setup": [2, 3], "tier": ["all"] * 2, "share_unsupported": [0.0, 0.0], "n_numbers_checked": [100, 200],
                        "mean_coverage": [0.8, 0.6]})
    fai = pd.DataFrame({"setup": [2, 3, 3], "metric": ["direction_agreement"] * 2 + ["copies_setup1_original"], "tier": ["all"] * 3,
                        "value": [0.4, 1.0, 0.8], "n": [36, 36, 185]})
    rev = pd.DataFrame({"setup": [2, 3], "tier": ["all"] * 2, "coverage_after": [0.95, 0.96], "decision_change_rate": [0.07, 0.02]})
    h = T.results_headline(acc, cons, ver, fai, rev, NAMES, "all")
    assert "37 scored cases" in h and "AI, raw laps (mean error 7.0 laps)" in h and "AI + physics" in h
    assert "0 unsupported numbers out of 300" in h and "40% of 36" in h and "80% of calls" in h and "7% and 2%" in h
    assert "Small sample, descriptive only" in h
    assert "Small sample" in T.results_headline(acc.iloc[0:0], cons.iloc[0:0], ver.iloc[0:0], fai.iloc[0:0], rev.iloc[0:0], NAMES, "all")


def test_caveats_present():
    assert len(RV.CAVEATS) >= 4 and any("hand audit" in c for c in RV.CAVEATS) and any("laps remaining" in c for c in RV.CAVEATS)


# ---------------------------------------------------------------------------------------------------- guard over ALL revised responses
@pytest.fixture(scope="module")
def rendered():
    return RV.rendered_inputs(CFG)


def test_highlight_alignment_and_unsupported_counts_across_all_313_revised_responses(rendered):
    cases = pd.read_csv(R / "scores_revision_cases.csv")
    assert len(cases) == 313
    bad_align, bad_count = [], []
    for _, r in cases.iterrows():
        rec = RV.revised_record(r["cache_key"])
        assert rec and rec["status"] == "ok"
        rows = RV.classify_revised(rec, rendered[(int(r["setup"]), r["race"], r["driver"])], CFG["scoring"]["laptime_tolerance_s"])
        pairs, warn = AUD.align(rec["parsed"]["reasoning"], rows)
        if warn:
            bad_align.append((r["cache_key"], warn))
        if int((rows["class"] == "unsupported").sum()) != int(r["unsupported_after"]):
            bad_count.append(r["cache_key"])
    assert not bad_align, bad_align[:3]
    assert not bad_count, bad_count[:3]


# ---------------------------------------------------------------------------------------------------- AppTest
def _advanced(page, race=None, driver=None):
    at = AppTest.from_file(APP, default_timeout=240)
    at.run()
    at.toggle(key="advanced").set_value(True).run()
    at.segmented_control(key="adv_nav").set_value(page).run()
    if race:
        at.selectbox(key="case_race").set_value(race).run()
        at.selectbox(key="case_driver").set_value(driver).run()
    return at


def test_version_page_case_with_revision():
    cases = pd.read_csv(R / "scores_revision_cases.csv")
    c = cases[cases["setup"] == 3].iloc[0]
    ref = pd.read_csv(R / "reference.csv")
    full = ref[(ref["race"].str.lower().str.replace(" ", "_") == c["race"]) & (ref["driver"] == c["driver"])].iloc[0]
    at = _advanced("Version 1 vs 2", full["race"], c["driver"])
    assert not at.exception
    t = _text(at)
    assert "Verdict." in t and "Facts the revision was asked to add" in t and "Version 1 (original)" in t and "Version 2 (revised)" in t
    assert "almost never moved" in t                       # the honest caption
    assert not [w for w in at.warning if "highlights are not shown" in w.value]


def test_version_page_nothing_to_revise_state():
    cases = pd.read_csv(R / "scores_revision_cases.csv")
    ref = pd.read_csv(R / "reference.csv")
    ref = ref[ref["scored"]]
    done = set(zip(cases["race"], cases["driver"]))
    free = [r for _, r in ref.iterrows() if (r["race"].lower().replace(" ", "_"), r["driver"]) not in done]
    if not free:
        pytest.skip("every scored case has at least one revision, so the 'nothing to revise' state is unreachable with today's data")
    r = free[0]
    at = _advanced("Version 1 vs 2", r["race"], r["driver"])
    assert not at.exception and "Nothing to revise here" in _text(at)


def test_results_summary_page_renders_all_sections_and_tier_selector():
    at = _advanced("Results summary")
    assert not at.exception
    t = _text(at)
    for h in ("Accuracy against the team's actual pit lap", "Consistency", "Version 1 vs 2 (revision)", "Transport spot check", "Figures", "Caveats"):
        assert h in t
    assert "Small sample, descriptive only" in t
    at.radio(key="rs_tier").set_value("Clean").run()
    assert not at.exception and "(clean tier)" in _text(at)


def test_simple_mode_unchanged_by_the_new_screens():
    """Simple mode (restyled 2026-11-27) has its own five pages and none of the Advanced screens or metric names."""
    at = AppTest.from_file(APP, default_timeout=240)
    at.run()
    assert not at.exception
    assert not at.sidebar.radio                                        # the sidebar is empty in Simple mode
    t = ""
    for label in SM.NAV:                                               # visit every page, as a visitor would
        at.segmented_control(key="simple_nav").set_value(label).run()
        assert not at.exception
        t += "\n" + _text(at)
    assert SM.jargon_in(t) == []
    assert "Version 1 vs 2" not in t and "Results summary" not in t
    for h in SM.HEADINGS.values():
        assert h in t
