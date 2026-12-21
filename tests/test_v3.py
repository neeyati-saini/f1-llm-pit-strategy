"""Version 3 (compare-options prompt): parsers, the projection class, the 'picked its own fastest' metric, the tables, the runner (fake client) and the budget policy."""
import copy
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.experiments import backtest as B
from src.experiments import v3 as X
from src.llm import client as C
from src.scoring import v3 as S

CFG = load_config()
DEC, TOT = 11, 53


# ------------------------------------------------------------------------------------------------------------------ parsing
@pytest.mark.parametrize("text,want", [
    ("estimated time to the finish if pitting on the next lap", ("lap", 12)),
    ("estimated time if pitting 5 laps later", ("lap", 16)),
    ("time to finish pitting 10 laps later (lap 21)", ("lap", 21)),
    ("race time if we pit in 10 laps", ("lap", 21)),
    ("projected time, +5 laps", ("lap", 16)),
    ("estimated time staying out to the end of the race", ("stay", None)),
    ("option a", ("lap", 12)), ("Option (b) total", ("lap", 16)), ("(c) total", ("lap", 21)), ("option d", ("stay", None)),
    ("estimated time if pitting on lap 27", ("lap", 27)),
    ("tyre age at the decision lap", None),
])
def test_parse_option(text, want):
    assert S.parse_option(text, DEC, TOT) == want


def test_parse_estimates_filters_non_estimates():
    figs = [{"value": 4512.3, "unit": "s", "what": "estimated time to the finish if pitting on the next lap"},
            {"value": 4519.0, "unit": "s", "what": "estimated time to the finish if pitting 5 laps later"},
            {"value": 22.2, "unit": "s", "what": "pit loss on the next lap"},                  # too small to be a time to the finish
            {"value": 11, "unit": "laps", "what": "tyre age now"},
            {"value": 4533.0, "unit": "other", "what": "estimated time if staying out to the end"}]
    e = S.parse_estimates(figs, DEC, TOT)
    assert [(x["kind"], x["lap"], x["value"]) for x in e] == [("lap", 12, 4512.3), ("lap", 16, 4519.0), ("stay", None, 4533.0)]


def test_parse_estimates_from_text_for_the_strategist():
    t = "(a) pit now about 4,512 s, (b) pit in 5 laps 4520 s, (c) in 10 laps 4533 s, so I pit now."
    e = S.parse_estimates_from_text(t, DEC, TOT)
    assert [(x["lap"], x["value"]) for x in e] == [(12, 4512.0), (16, 4520.0), (21, 4533.0)]
    t2 = "4512 s if pitting now versus 4520 s if I stay out."
    assert [(x["kind"], x["lap"]) for x in S.parse_estimates_from_text(t2, DEC, TOT)] == [("lap", 12), ("stay", None)]


# ------------------------------------------------------------------------------------------------------------------ picked its own fastest
def _est(*pairs):
    return [{"kind": "lap", "lap": lap, "value": v, "what": ""} for lap, v in pairs]


def test_picked_own_fastest_setup2_tolerance_and_unparseable():
    e = _est((12, 4520.0), (16, 4500.0), (21, 4510.0))
    assert S.picked_own_fastest(16, e, DEC)["status"] == "match"
    assert S.picked_own_fastest(17, e, DEC)["status"] == "match"           # within 1 lap
    r = S.picked_own_fastest(21, e, DEC)
    assert r["status"] == "no_match" and r["lowest_lap"] == 16 and r["lowest_value"] == 4500.0
    assert S.picked_own_fastest(16, _est((16, 4500.0)), DEC)["status"] == "unparseable"
    assert S.picked_own_fastest(16, [], DEC)["status"] == "unparseable"
    stay = [{"kind": "stay", "lap": None, "value": 4000.0, "what": ""}] + _est((12, 4500.0))
    assert S.picked_own_fastest(12, stay, DEC)["status"] == "no_match"      # its lowest estimate is 'stay out', a lap cannot match it


def test_picked_own_fastest_strategist_is_exact():
    nxt_best = _est((12, 4500.0), (16, 4510.0), (21, 4520.0))
    later_best = _est((12, 4520.0), (16, 4500.0))
    assert S.picked_own_fastest(None, nxt_best, DEC, action="pit")["status"] == "match"
    assert S.picked_own_fastest(None, nxt_best, DEC, action="stay")["status"] == "no_match"
    assert S.picked_own_fastest(None, later_best, DEC, action="stay")["status"] == "match"
    assert S.picked_own_fastest(None, later_best, DEC, action="pit")["status"] == "no_match"


def test_picked_fastest_table_known_answer():
    rows = pd.DataFrame({"tier": ["clean"] * 4 + ["adverse"] * 2, "status": ["match", "no_match", "unparseable", "match", "no_match", "no_match"]})
    t = S.picked_fastest_table(rows).set_index("tier")
    assert t.loc["clean", "n_answers"] == 4 and t.loc["clean", "n_unparseable"] == 1 and t.loc["clean", "n_compared"] == 3
    assert t.loc["clean", "share_picked_own_fastest"] == pytest.approx(2 / 3)
    assert t.loc["adverse", "share_picked_own_fastest"] == 0.0
    assert t.loc["all", "n_answers"] == 6 and t.loc["all", "share_picked_own_fastest"] == pytest.approx(2 / 5)


# ------------------------------------------------------------------------------------------------------------------ projection class
def _row(number, value, unit, cls, sentence=""):
    return {"number": number, "value": value, "unit": unit, "class": cls, "matched": None, "chance_match": False, "strong": True, "sentence": sentence}


def test_projections_are_separate_and_not_in_the_denominator():
    est = [{"kind": "lap", "lap": 12, "value": 4512.3, "what": ""}]
    rows = [_row("4512.3", 4512.3, "s", "unsupported"),                      # the model's own estimate -> projection
            _row("4520", 4520.0, "s", "unsupported", "That is about 4520 s, the projected time to the finish."),   # estimate cue in the sentence -> projection
            _row("0.099", 0.099, "s/lap", "unsupported", "wear is 0.099 s/lap"),                                  # a real unsupported number stays
            _row("22.2", 22.2, "s", "supported"), _row("31", 31.0, "laps", "derived")]
    out = S.mark_projections(rows, est)
    assert [r["class"] for r in out] == ["projection", "projection", "unsupported", "supported", "derived"]
    sc = S.score_responses_v3(out)
    assert sc["n_projection"] == 2 and sc["n_unsupported"] == 1 and sc["n_checked"] == 3
    assert sc["verifiability"] == pytest.approx(2 / 3)                          # projections are not in the denominator
    # supported numbers are never turned into projections, and the class does not exist in the Setup 2/3 scorer
    from src.scoring.verifiability import score_response
    assert "n_projection" not in score_response(rows)


# ------------------------------------------------------------------------------------------------------------------ tables
def test_hired_table_and_verifiability_summary_known_answer():
    hs = pd.DataFrame({"race": ["R", "R", "R"], "driver": ["X"] * 3, "strategist": ["llm", "llm_v3", "physics"], "repeat": [0, 0, 0], "stops": ["L8:HARD", "L9:HARD", "L5:SOFT"],
                       "final_position": [7, 6, 6], "real_final_position": [6] * 3, "finish_time_vs_real_s": [23.6, 10.0, -1.0], "spend_usd": [0.4, 0.5, 0.0]})
    h = S.hired_table(hs)
    assert list(h["strategist"]) == ["LLM strategist (original prompt)", "LLM strategist v3 (compare-options)"]
    assert list(h["n_runs"]) == [1, 1]
    hs2 = pd.concat([hs, hs[hs["strategist"] == "llm"].assign(repeat=1), hs[hs["strategist"] == "llm"].assign(repeat=2),
                     hs[hs["strategist"] == "llm"].assign(race="OTHER")], ignore_index=True)
    h2 = S.hired_table(hs2)
    assert set(h2["race"]) == {"R"} and sorted(h2[h2["strategist"].str.contains("original")]["n_runs"].unique()) == [3]   # a race with no v3 run is left out; n_runs shows 3 v1 runs
    per = pd.DataFrame({"setup": [S.LABEL_V3] * 2, "tier": ["clean", "adverse"], "n_supported": [8, 6], "n_derived": [2, 2], "n_unsupported": [0, 1], "n_projection": [3, 4],
                        "verifiability": [1.0, 0.9], "coverage": [0.9, 0.8], "harmonic": [0.95, 0.85], "n_estimates_cited": [3, 3]})
    s2 = pd.DataFrame({"setup": [2], "tier": ["clean"], "n_supported": [9], "n_derived": [1], "n_unsupported": [0], "verifiability": [1.0], "coverage": [0.8], "harmonic": [0.9]})
    t = S.verifiability_summary(per, s2).set_index(["setup", "tier"])
    assert t.loc[(S.LABEL_V3, "all"), "n_projection"] == 7 and t.loc[(S.LABEL_V3, "all"), "n_numbers_checked"] == 19
    assert t.loc[(S.LABEL_V3, "all"), "share_unsupported"] == pytest.approx(1 / 19) and t.loc[("2", "clean"), "n_projection"] == 0


def test_faithfulness_table_uses_same_variants_with_n():
    def cases(shift_deg, label):
        rows = []
        for d in ("A", "B"):
            rows.append({"setup": label, "race": "r", "driver": d, "variant": "deg_x2", "factor": "degradation", "directional": True, "direction_agree": shift_deg < 0,
                         "sensitivity_ratio": shift_deg / -8, "observed_shift": shift_deg, "ignored": abs(shift_deg) <= 1, "cited": True, "tier": "clean"})
            rows.append({"setup": label, "race": "r", "driver": d, "variant": "placebo", "factor": "placebo", "directional": False, "direction_agree": np.nan,
                         "sensitivity_ratio": np.nan, "observed_shift": 0, "ignored": True, "cited": False, "tier": "clean"})
        return pd.DataFrame(rows)
    t = S.faithfulness_table(cases(-1, "2"), cases(-8, "2 v3"))
    g = t[t["tier"] == "all"].set_index(["setup", "metric"])
    assert g.loc[("2 v3", "direction_agreement"), "value"] == 1.0 and g.loc[("2 v3", "direction_agreement"), "n"] == 2
    assert g.loc[("2", "cited_but_ignored_degradation"), "value"] == 1.0 and g.loc[("2 v3", "cited_but_ignored_degradation"), "value"] == 0.0
    assert g.loc[("2", "placebo_stability"), "value"] == 1.0 and g.loc[("2", "placebo_stability"), "n"] == 2


# ------------------------------------------------------------------------------------------------------------------ runner
def _cfg(tmp_path):
    c = copy.deepcopy(CFG)
    c["llm"]["cache_dir"] = str(tmp_path)
    c["llm"]["transport"] = "portkey"
    c["backtest"]["workers"] = 1
    return c


class Fake:
    def __init__(self, cost=0.01):
        self.calls, self.cost = [], cost
        self.messages = SimpleNamespace(create=self._c)

    def _c(self, **kw):
        self.calls.append(kw)
        text = json.dumps({"pit_lap": 25, "compound": "HARD", "confidence": 0.5, "reasoning": "r", "cited_figures": []})
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], stop_reason="end_turn",
                               usage=SimpleNamespace(input_tokens=10, output_tokens=5), cost_usd=self.cost)


def _tasks(n):
    out = []
    for i in range(n):
        p = {"system": "S", "user": f"U{i}", "prompt_hash": f"h{i}"}
        out.append(X._task(p, {"setup": X.SETUP_LABEL, "race": "r", "driver": "A", "decision_lap": 10, "total_laps": 50, "variant": "v3_base", "repeat": i,
                               "tier": "clean", "scored": True, "tag": "x"}))
    return out


def test_runner_loop_caches_resumes_and_counts_calls_not_runs(tmp_path):
    cfg, fake = _cfg(tmp_path), Fake()
    tasks = _tasks(5)
    st = X.run_part(tasks, cfg, cap_usd=100, calls_left=3, client=fake, log=lambda *a: None)
    assert st["done"] == 3 and len(fake.calls) == 3                       # --limit counts new model calls
    st2 = X.run_part(tasks, cfg, cap_usd=100, calls_left=None, client=fake, log=lambda *a: None)
    assert st2["done"] == 2 and len(fake.calls) == 5 and st2["remaining"] == 0   # resumed: cached calls are free
    assert X.v3_spent(cfg) == pytest.approx(0.05)                          # every cached v3 record counts against the hard cap


def test_cap_stops_cleanly_and_is_resumable(tmp_path):
    cfg, fake = _cfg(tmp_path), Fake(cost=0.01)
    tasks = _tasks(10)
    st = X.run_part(tasks, cfg, cap_usd=0.025, calls_left=None, client=fake, log=lambda *a: None)
    assert st["reason"] == "budget" and st["remaining"] > 0 and len(fake.calls) < 10
    n_first = len(fake.calls)
    st2 = X.run_part(tasks, cfg, cap_usd=100, calls_left=None, client=fake, log=lambda *a: None)
    assert st2["remaining"] == 0 and len(fake.calls) == 10 and n_first < 10


def test_cap_policy_holds_nothing_back_and_cuts_only_the_last_part():
    # no reservation: every part sees the whole remaining cap (minus a small margin for calls in flight)
    assert X.part_allotment(10.5, 0.18, 0.12) == pytest.approx(10.2)
    assert X.part_allotment(10.5, 10.5, 0.12) < 0
    # the last hired run happens only if the remaining cap covers its estimated cost
    assert X.japan_fits(1.50, 1.22) and not X.japan_fits(1.00, 1.22) and X.japan_fits(1.22, 1.22)


def test_parts_always_run_in_priority_order():
    assert X.expand_parts("all") == ("base", "deg_x2", "placebo", "hired_us", "hired_japan")
    assert X.expand_parts("faith") == ("deg_x2", "placebo") and X.expand_parts("hired") == ("hired_us", "hired_japan")
    assert X.expand_parts("placebo") == ("placebo",)


def test_config_is_the_trimmed_design():
    v = CFG["v3"]
    assert v["repeats_base"] == 3 and v["repeats_faith"] == 3 and v["max_spend_usd"] == 10.5 and v["faith_cases"] == "directional"
    assert v["faith_variants"] == ["deg_x2", "placebo"] and v["hired_japan_only_if_budget"] is True
    assert v["hired_order"] == ["United States Grand Prix", "Japanese Grand Prix"] and v["transport"] == "portkey"


def test_directional_cases_come_from_the_stored_expected_shifts_file():
    exp = pd.read_csv(X.RESULTS / "faithfulness_expected.csv")
    keys = X.directional_case_keys(exp)
    want = exp[(exp["variant"] == "deg_x2") & exp["directional"].astype(bool)][["race", "driver"]].drop_duplicates()
    assert len(keys) == len(want) and keys == set(zip(want["race"], want["driver"]))
    assert len(keys) == 18                                         # what the stored file contains today (14 clean + 4 adverse); the line above is the source of truth
    sign_artefacts = exp[(exp["variant"] == "deg_x2") & exp["sign_artefact"].astype(bool)]
    assert not (set(zip(sign_artefacts["race"], sign_artefacts["driver"])) & keys)       # sign artefacts are excluded
    ref = pd.read_csv(X.RESULTS / "reference.csv")
    d = X.directional_cases(ref[ref["scored"]], exp)
    assert len(d) == len(keys) and d["scored"].all()


def test_directional_selection_on_a_synthetic_file():
    exp = pd.DataFrame({"race": ["A", "A", "B", "B", "C"], "driver": ["x", "x", "y", "y", "z"], "variant": ["deg_x2", "placebo", "deg_x2", "placebo", "deg_x2"],
                        "directional": [True, False, False, False, True], "sign_artefact": [False, False, True, False, False]})
    assert X.directional_case_keys(exp) == {("A", "x"), ("C", "z")}


def test_measured_costs_use_the_cached_v3_calls_and_the_measured_ratio():
    m = X.measured_costs([0.03, 0.03, 0.03], [0.0104, 0.0104], 0.0082, 2.9)
    assert m["main"] == pytest.approx(0.03) and m["ratio"] == pytest.approx(0.03 / 0.0104) and m["hired"] == pytest.approx(0.0082 * 0.03 / 0.0104)
    m0 = X.measured_costs([], [0.01, 0.01], 0.0082, 2.9)                    # before any v3 call is cached: the fallback ratio
    assert m0["ratio"] == 2.9 and m0["main"] == pytest.approx(0.029) and m0["hired"] == pytest.approx(0.0082 * 2.9)


def test_setup2_is_restricted_to_the_same_repeats_as_v3():
    bt = pd.DataFrame({"setup": [2] * 5 + [3], "variant": ["base"] * 6, "scored": [True] * 6, "repeat": [0, 1, 2, 3, 4, 0], "pit_lap": [20] * 6})
    assert list(S.setup2_base(bt, 3)["repeat"]) == [0, 1, 2] and len(S.setup2_base(bt)) == 5
    assert (S.setup2_base(bt, 3)["setup"] == S.LABEL).all()


def test_trimmed_design_note_is_generated_from_its_inputs():
    n = S.trimmed_design_note(37, 18, 3, 3, 5, 10.5, 9.1, {"United States Grand Prix": True, "Japanese Grand Prix": False}, 3)
    for must in ("$10.50", "$9.10", "37 scored cases x 3 repeats", "18 directional cases", "repeats 3 to 4", "19 cases without a valid wear what-if",
                 "United States Grand Prix (one run each)", "Japanese Grand Prix (skipped for budget)", "exactly the same cases and repeats", "3 v1 runs", "budget"):
        assert must in n, must
    n2 = S.trimmed_design_note(37, 18, 3, 3, 5, 10.5, 10.4, {"United States Grand Prix": True, "Japanese Grand Prix": True}, 3)
    assert "skipped for budget" not in n2 and "United States Grand Prix, Japanese Grand Prix (one run each)" in n2


def test_v3_cache_keys_never_hit_setup2_entries():
    from tests.test_llm import _p, _race

    df = _race()
    base = _p(2, df)
    v3 = X.build_prompt(2, df, "VER", 15, CFG, X.load_calibration(CFG), pit_loss_s=22.0, system_file=CFG["v3"]["system_file"])
    assert v3["prompt_hash"] != base["prompt_hash"] and v3["system"] != base["system"] and v3["user"] == X.build_prompt(2, df, "VER", 15, CFG, X.load_calibration(CFG), pit_loss_s=22.0)["user"]
    meta = {"race": "r", "driver": "VER", "decision_lap": 15, "variant": "v3_base", "repeat": 0}
    k3 = X._task(v3, meta)["key"]
    k2 = C.make_cache_key(2, "r", "VER", 15, "base", 0, base["prompt_hash"])
    assert k3 != k2 and k3.startswith("s2v3__")


def test_build_prompt_default_system_file_is_unchanged():
    from tests.test_llm import CAL, DEC, PIT, _race

    from src.llm.build_prompt import build_prompt
    df = _race()
    a = build_prompt(2, df, "VER", DEC, CFG, CAL, pit_loss_s=PIT)
    b = build_prompt(2, df, "VER", DEC, CFG, CAL, pit_loss_s=PIT, system_file="system.md")
    assert a["prompt_hash"] == b["prompt_hash"]
