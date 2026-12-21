import copy

import numpy as np
import pandas as pd

from app import takeaways as T
from app import view_data as VD
from src.config import load_config

CFG = load_config()


def test_palette_and_names_in_config():
    adv = CFG["app"]["advisors"]
    assert set(adv) == {"0", "1", "2", "3", "revised"}
    for v in adv.values():
        assert v["name"] and v["light"].startswith("#") and v["dark"].startswith("#")
    assert len({v["light"] for v in adv.values()}) == 5                       # one fixed colour each
    assert VD.advisor_cfg(CFG)["2"]["color"] == adv["2"]["light"] and VD.advisor_cfg(CFG, dark=True)["2"]["color"] == adv["2"]["dark"]
    assert set(VD.mark_colors(CFG)) == {"greyed_laps", "pit_window", "actual_lap"}


def test_figures_reuse_the_config_palette():
    from src.scoring import figures as F
    assert F.SETUP_COL[2] == CFG["app"]["advisors"]["2"]["light"] and F.SETUP_NAME[3] == CFG["app"]["advisors"]["3"]["name"]


def test_variant_labels_read_sizes_from_config():
    c = copy.deepcopy(CFG)
    c["faithfulness"].update({"pit_loss_delta_s": 7.0, "placebo_offset_s": 0.5})
    lab = VD.variant_labels(c)
    assert lab["pitloss_minus"] == "Pit stop 7 s cheaper" and lab["placebo"].startswith("Add 0.5 s")
    assert lab["deg_x0.5"] == "Tyres wear half as fast" and lab["deg_x2"] == "Tyres wear twice as fast"
    assert set(lab) == {"deg_x0.5", "deg_x2", "pitloss_minus", "pitloss_plus", "placebo"}


def test_decision_lap_options_flag_main_only():
    o = VD.decision_lap_options(53, CFG)
    assert [x["lap"] for x in o] == [8, 11, 13] and [x["is_main"] for x in o] == [False, True, False]


def _row(**kw):
    base = {"actual_lap": 30, "setup0_lap": 20, "setup1_lap": 28, "setup1_compound": "HARD", "window_reliable": True, "window_lo": 26.0, "window_hi": 32.0}
    return pd.Series({**base, **kw})


def test_inside_label_and_picks_known_answer():
    r = _row()
    assert VD.inside_label(27, r) == "yes" and VD.inside_label(40, r) == "no"
    assert VD.inside_label(27, _row(window_reliable=False)) == "no reliable window" and VD.inside_label(np.nan, r) == "no reliable window"
    ans = pd.DataFrame({"setup": [2, 2, 2, 3], "status": ["ok"] * 4, "pit_lap": [24, 26, 27, 28], "compound": ["HARD", "HARD", "SOFT", "HARD"],
                        "confidence": [0.5, 0.7, 0.6, 0.8]})
    p = {x["key"]: x for x in VD.advisor_picks(r, ans)}
    assert p["0"]["lap"] == 20 and p["0"]["vs_team"] == -10 and p["0"]["confidence"] is None and p["0"]["inside_window"] == "no"
    assert p["1"]["compound"] == "HARD" and p["1"]["inside_window"] == "yes"
    assert p["2"]["lap"] == 26 and p["2"]["spread"] == 3 and abs(p["2"]["confidence"] - 0.6) < 1e-9 and p["2"]["compound"] == "HARD" and p["2"]["n_repeats"] == 3
    assert p["3"]["spread"] == 0 and p["3"]["vs_team"] == -2


def _fc(**kw):
    base = {"observed_shift": 0.0, "expected_shift": 0.0, "directional": False, "sign_artefact": False, "factor": "degradation", "cited_degradation": False}
    return pd.Series({**base, **kw})


def test_whatif_verdicts():
    v = lambda r: T.whatif_verdict("AI", "deg_x2", r, 2, 1)
    assert "tracking the physics" in v(_fc(observed_shift=-8, expected_shift=-7, directional=True))
    assert "barely moved" in v(_fc(observed_shift=0, expected_shift=-7, directional=True, cited_degradation=True)) and "cited tyre wear" in v(_fc(observed_shift=0, expected_shift=-7, directional=True, cited_degradation=True))
    assert "wrong way" in v(_fc(observed_shift=4, expected_shift=-7, directional=True))
    assert "stayed put" in v(_fc(observed_shift=1, expected_shift=0, factor="pit_loss"))
    assert "expects (almost) no change here, but it moved 5 laps later" in v(_fc(observed_shift=5, expected_shift=0, factor="pit_loss"))
    assert "not scored for direction" in v(_fc(observed_shift=-2, expected_shift=3, sign_artefact=True))
    assert "no result stored" in v(None)


def test_takeaways_use_the_inputs():
    names = VD.advisor_cfg(CFG)
    picks = [{"key": "0", "lap": 20.0, "vs_team": -10.0, "inside_window": "no"}, {"key": "1", "lap": 29.0, "vs_team": -1.0, "inside_window": "yes"},
             {"key": "2", "lap": 30.0, "vs_team": 0.0, "inside_window": "yes"}, {"key": "3", "lap": None, "vs_team": None, "inside_window": "no"}]
    s = T.race_takeaway(picks, names, 30, "clean")
    # the two picks within one lap of each other are grouped; the outlier is described separately (never a list of every advisor)
    assert "Physics model and AI, raw laps" in s and "laps 29 to 30" in s and "lap 20 (10 laps before the team)" in s
    assert "Physics model and AI, raw laps landed inside the window" in T.cards_takeaway(picks, names)
    nr = [dict(p, inside_window="no reliable window") for p in picks]
    assert "not reliable" in T.cards_takeaway(nr, names)
    assert "No advisor" in T.race_takeaway([], names, 30, "clean")


def test_tour_cases_empty_or_invalid_is_none():
    ref = pd.DataFrame({"race": ["A GP", "B GP", "C GP"], "driver": ["X", "Y", "Z"], "scored": [True, True, True]})
    c = copy.deepcopy(CFG)
    assert VD.tour_cases_from(c, ref) is None                                           # empty list ships by default
    c["app"]["tour_cases"] = [{"race": "A GP", "driver": "X"}, {"race": "B GP", "driver": "Y"}, {"race": "C GP", "driver": "Z"}]
    assert VD.tour_cases_from(c, ref) == c["app"]["tour_cases"]
    c["app"]["tour_cases"][2] = {"race": "C GP", "driver": "NOPE"}
    assert VD.tour_cases_from(c, ref) is None
    c["app"]["tour_cases"] = c["app"]["tour_cases"][:2]
    assert VD.tour_cases_from(c, ref) is None


def test_filter_tier_and_driver_laps():
    ref = pd.DataFrame({"tier": ["clean", "adverse", "clean"], "scored": [True, True, False]})
    assert len(VD.filter_tier(ref, "All")) == 2 and list(VD.filter_tier(ref, "Clean")["tier"]) == ["clean"] and len(VD.filter_tier(ref, "Adverse")) == 1
    race = pd.DataFrame({"driver": ["A"] * 4, "lap": [1, 2, 3, 4], "lap_time_s": [90.0, 100.0, 91.0, 92.0], "compound": "HARD",
                         "pit_in": [False, True, False, False], "pit_out": [False] * 4, "deleted": [False] * 4})
    g = VD.driver_laps(race, "A")
    assert list(g["typical"]) == [True, False, True, True]
    lo, hi = VD.y_domain(g)
    assert abs(lo - 89.6) < 1e-9 and abs(hi - 92.4) < 1e-9                             # the 100 s pit lap does not stretch the axis
