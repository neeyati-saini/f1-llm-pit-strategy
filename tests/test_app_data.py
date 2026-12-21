import json

import numpy as np
import pandas as pd

from app import data as D


def _ref():
    return pd.DataFrame({
        "race": ["A GP", "A GP", "B GP"], "driver": ["X", "Y", "X"], "tier": ["clean", "adverse", "clean"],
        "scored": [True, True, False], "actual_lap": [20, 30, 25], "window_lo": [18.0, np.nan, 20.0],
        "window_median": [20.0, np.nan, 22.0], "window_hi": [22.0, np.nan, 24.0], "window_reliable": [True, False, True],
        "decision_lap": [10, 10, 12], "setup0_lap": [15, 35, 25], "setup1_lap": [21, 30, 30],
        "hindsight_lap": [19.0, np.nan, 24.0]}).assign(race_slug=lambda d: d["race"].map(D.slug))


def _bt():
    rows = []
    for rep, lap in enumerate([20, 24, 30]):  # median 24
        rows.append({"setup": 2, "race": "a_gp", "driver": "X", "repeat": rep, "status": "ok", "pit_lap": lap})
    rows.append({"setup": 2, "race": "a_gp", "driver": "X", "repeat": 3, "status": "invalid_json", "pit_lap": np.nan})
    rows.append({"setup": 3, "race": "a_gp", "driver": "X", "repeat": 0, "status": "ok", "pit_lap": 21})
    return pd.DataFrame(rows)


def test_slug():
    assert D.slug("Abu Dhabi Grand Prix") == "abu_dhabi_grand_prix"


def test_llm_median_ignores_failed_repeats():
    m = D.llm_median_laps(_bt())
    assert m[(m.setup == 2)]["pit_lap"].iloc[0] == 24


def test_accuracy_table_known_values():
    acc = D.accuracy_table(_ref(), _bt())
    g = lambda s, t: acc[(acc.setup == s) & (acc.tier == t)].iloc[0]
    assert g(0, "clean")["mean_abs_err"] == 5 and g(0, "adverse")["mean_abs_err"] == 5
    assert g(1, "clean")["inside_window"] == 1.0 and g(1, "clean")["n_window"] == 1  # 21 inside 18-22
    assert g(2, "clean")["mean_abs_err"] == 4 and g(2, "clean")["inside_window"] == 0.0  # 24 outside 18-22
    assert (acc["n_cases"] > 0).all()
    assert ("adverse" not in set(acc[acc.setup == 2]["tier"]))  # no LLM answers for the adverse case in the toy data


def test_accuracy_excludes_unscored_and_window_unreliable():
    acc = D.accuracy_table(_ref(), _bt())
    assert acc[acc.setup == 0]["n_cases"].sum() == 2  # the unscored B GP case is dropped
    adv = acc[(acc.setup == 1) & (acc.tier == "adverse")].iloc[0]
    assert adv["n_window"] == 0 and np.isnan(adv["inside_window"])  # window not reliable


def test_hindsight_is_clean_scored_only():
    h = D.hindsight_table(_ref())
    assert h["n_cases"].iloc[0] == 1 and h["mean_abs_err"].iloc[0] == 1


def test_run_status_counts():
    s = pd.DataFrame({"expected": [10, 5], "ok": [9, 5], "invalid_json": [1, 0], "refusal": [0, 0], "missing": [0, 0]})
    f = pd.DataFrame({"status": ["ok", "ok", "invalid_json"]})
    r = D.run_status(s, f)
    assert r["baseline_expected"] == 15 and r["baseline_ok"] == 14 and r["baseline_failed"] == 1
    assert r["faith_calls"] == 3 and r["faith_ok"] == 2 and r["faith_failed"] == 1


def test_case_answers_reads_cited_figures(tmp_path):
    key = "k1"
    (tmp_path / f"{key}.json").write_text(json.dumps({"parsed": {"cited_figures": [{"value": 1, "unit": "s", "what": "x"}]}}))
    bt = pd.DataFrame([{"setup": 2, "race": "a_gp", "driver": "X", "repeat": 0, "status": "ok", "pit_lap": 20,
                        "compound": "HARD", "confidence": 0.5, "reasoning": "r", "cache_key": key}])
    a = D.case_answers(bt, "a_gp", "X", raw_dir=tmp_path)
    assert a.iloc[0]["cited_figures"][0]["what"] == "x"
    assert D.case_answers(bt, "a_gp", "Y", raw_dir=tmp_path).empty


def test_faith_case_view_picks_matching_rows():
    bt = _bt().assign(reasoning="orig")
    faith = pd.DataFrame({"setup": [2, 2], "race": ["a_gp"] * 2, "driver": ["X"] * 2, "variant": ["deg_x2", "placebo"],
                          "repeat": [0, 0], "status": ["ok", "ok"], "pit_lap": [18, 24], "reasoning": ["p1", "p2"]})
    cases = pd.DataFrame({"setup": [2], "race": ["a_gp"], "driver": ["X"], "variant": ["deg_x2"], "observed_shift": [-6.0]})
    v = D.faith_case_view(cases, bt, faith, 2, "a_gp", "X", "deg_x2")
    assert len(v["orig"]) == 3 and list(v["pert"]["pit_lap"]) == [18] and v["row"]["observed_shift"] == -6.0
    assert D.faith_case_view(cases, bt, faith, 2, "a_gp", "X", "placebo")["row"] is None
