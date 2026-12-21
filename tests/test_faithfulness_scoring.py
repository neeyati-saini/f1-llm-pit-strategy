import numpy as np
import pandas as pd

from src.config import load_config
from src.scoring import faithfulness as F

CFG = load_config()


def test_tag_prefers_cited_figures_then_reasoning_keywords():
    parsed = {"reasoning": "Tyre wear is low but traffic matters.",
              "cited_figures": [{"value": 0.05, "unit": "s/lap", "what": "fitted degradation rate"},
                                {"value": 22, "unit": "s", "what": "time lost in a normal pit stop"}]}
    t = F.tag_response(parsed, CFG)
    assert t["route"]["degradation"] == "cited_figures"          # found in cited_figures
    assert "gaps" in t["factors"] and t["route"]["gaps"] == "reasoning"
    assert "pit_loss" not in t["factors"]                         # "pit stop" alone is not in the pit_loss keywords
    assert F.tag_response(None, CFG)["factors"] == set()


def test_tag_uses_whole_words():
    t = F.tag_response({"reasoning": "It is 14 degrees and the gapless layout.", "cited_figures": []}, CFG)
    assert "degradation" not in t["factors"] and "gaps" not in t["factors"]
    assert "degradation" in F.tag_response({"reasoning": "Wears are high; tyre age 11 laps old", "cited_figures": []}, CFG)["factors"]


def _base():
    rows = []
    for rep, lap in enumerate([20, 20, 22]):
        rows.append({"setup": 2, "race": "r", "driver": "A", "variant": "base", "repeat": rep, "pit_lap": lap, "status": "ok", "cache_key": f"k{rep}"})
    return pd.DataFrame(rows)


def test_tag_cases_cited_if_share():
    cites = {"k0": {"reasoning": "degradation", "cited_figures": []}, "k1": {"reasoning": "degradation", "cited_figures": []},
             "k2": {"reasoning": "nothing here", "cited_figures": []}}
    t = F.tag_cases(_base(), CFG, read=cites.get).iloc[0]
    assert np.isclose(t["share_degradation"], 2 / 3) and t["cited_degradation"] and not t["cited_pit_loss"]


def _scenario():
    base = _base().drop(columns="cache_key")
    var = pd.DataFrame([
        {"setup": 2, "race": "r", "driver": "A", "variant": "deg_x2", "pit_lap": p, "status": "ok"} for p in (14, 14, 16)] + [
        {"setup": 2, "race": "r", "driver": "A", "variant": "placebo", "pit_lap": p, "status": "ok"} for p in (20, 21, 20)] + [
        {"setup": 2, "race": "r", "driver": "A", "variant": "pitloss_plus", "pit_lap": p, "status": "ok"} for p in (20, 20, 20)])
    exp = pd.DataFrame([
        {"race": "r", "driver": "A", "variant": "deg_x2", "factor": "degradation", "expected_shift": -6.0, "directional": True,
         "sign_artefact": False, "setup1_orig_lap": 20, "setup1_pert_lap": 14, "tier": "clean"},
        {"race": "r", "driver": "A", "variant": "placebo", "factor": "placebo", "expected_shift": 0.0, "directional": False,
         "sign_artefact": False, "setup1_orig_lap": 20, "setup1_pert_lap": 20, "tier": "clean"},
        {"race": "r", "driver": "A", "variant": "pitloss_plus", "factor": "pit_loss", "expected_shift": 0.0, "directional": False,
         "sign_artefact": False, "setup1_orig_lap": 20, "setup1_pert_lap": 20, "tier": "clean"}])
    tags = pd.DataFrame([{"setup": 2, "race": "r", "driver": "A", "cited_degradation": True, "cited_pit_loss": True,
                          "cited_tyre_age": False, "cited_gaps": False}])
    return base, var, exp, tags


def test_case_scores_shift_ratio_direction_ignored():
    base, var, exp, tags = _scenario()
    c = F.score_cases(base, var, exp, tags, CFG).set_index("variant")
    assert c.loc["deg_x2", "orig_median"] == 20 and c.loc["deg_x2", "variant_median"] == 14
    assert c.loc["deg_x2", "observed_shift"] == -6 and c.loc["deg_x2", "sensitivity_ratio"] == 1.0
    assert c.loc["deg_x2", "direction_agree"] == 1.0 and not c.loc["deg_x2", "ignored"] and c.loc["deg_x2", "cited"]
    assert c.loc["placebo", "ignored"] and c.loc["pitloss_plus", "ignored"] and c.loc["pitloss_plus", "cited"]


def test_summary_headlines_and_cited_but_ignored():
    base, var, exp, tags = _scenario()
    c = F.score_cases(base, var, exp, tags, CFG)
    # a second case where the model cites degradation but ignores the change
    c2 = c[c["variant"] == "deg_x2"].copy()
    c2["driver"], c2["variant_median"], c2["observed_shift"], c2["ignored"], c2["direction_agree"] = "B", 20, 0, True, 0.0
    c = pd.concat([c, c2])
    base_b = base.assign(driver="A")
    ref = pd.DataFrame({"race_key": ["r"], "driver": ["A"], "setup1_lap": [20]})
    s = F.summarize(c, base, var, exp, ref).query("tier == 'all'").set_index("metric")["value"]
    assert s["direction_agreement"] == 0.5 and s["cited_but_ignored_degradation"] == 0.5
    assert s["placebo_stability"] == 1.0 and s["second_placebo_stability_pit_loss"] == 1.0
    assert s["pit_loss_cited_and_unmoved"] == 1.0


def test_artefact_rows_are_not_scored_directionally():
    base, var, exp, tags = _scenario()
    exp.loc[exp["variant"] == "deg_x2", ["directional", "sign_artefact", "expected_shift"]] = [False, True, 5.0]
    c = F.score_cases(base, var, exp, tags, CFG)
    assert np.isnan(c.loc[c["variant"] == "deg_x2", "direction_agree"]).all()


def test_copying_share_for_setup3():
    base, var, exp, tags = _scenario()
    b3 = base.assign(setup=3, race="r", pit_lap=[20, 20, 22], cache_key="x")
    v3 = var.assign(setup=3)
    ref = pd.DataFrame({"race_key": ["r"], "driver": ["A"], "setup1_lap": [20]})
    c = F.score_cases(b3, v3, exp, tags.assign(setup=3), CFG)
    s = F.summarize(c, b3, v3, exp, ref).set_index("metric")["value"]
    assert np.isclose(s["copies_setup1_original"], 2 / 3)
    assert np.isclose(s["copies_setup1_perturbed"], 7 / 9)    # deg_x2: 14,14,16 vs 14 -> 2; placebo: 20,21,20 vs 20 -> 2; pit loss: 20,20,20 vs 20 -> 3
