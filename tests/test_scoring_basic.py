import numpy as np
import pandas as pd

from src.config import load_config
from src.scoring import accuracy as A
from src.scoring import consistency as K
from src.scoring import coverage as V

CFG = load_config()


def _ref():
    return pd.DataFrame({"race": ["Foo Grand Prix", "Foo Grand Prix"], "driver": ["AAA", "BBB"], "tier": ["clean", "adverse"],
                         "scored": [True, True], "decision_lap": [10, 10], "actual_lap": [30, 25], "window_lo": [28.0, np.nan],
                         "window_median": [30.0, np.nan], "window_hi": [32.0, np.nan], "window_reliable": [True, False],
                         "hindsight_lap": [27.0, np.nan], "setup0_lap": [20, 20], "setup1_lap": [30, 22]})


def _llm():
    rows = [{"setup": 2, "race": "foo_grand_prix", "driver": "AAA", "repeat": r, "pit_lap": p, "status": "ok", "variant": "base",
             "tier": "clean", "compound": "HARD"} for r, p in enumerate([26, 28, 34])]
    return pd.DataFrame(rows)


def test_accuracy_known_answer():
    t = A.add_errors(A.case_rows(_ref(), _llm()))
    s = A.summarize(t, 2)
    row = s[(s.setup == 2) & (s.basis == "call") & (s.tier == "clean")].iloc[0]
    assert row["n"] == 3 and np.isclose(row["mae"], (4 + 2 + 4) / 3) and np.isclose(row["pct_within"], 1 / 3)
    assert np.isclose(row["pct_inside_window"], 1 / 3) and np.isclose(row["hindsight_mae_clean"], (1 + 1 + 7) / 3)
    med = s[(s.setup == 2) & (s.basis == "case_median") & (s.tier == "clean")].iloc[0]
    assert med["mae"] == 2                                   # median 28 vs actual 30
    s1 = s[(s.setup == 1) & (s.tier == "adverse")].iloc[0]
    assert s1["mae"] == 3 and np.isnan(s1["pct_inside_window"]) and np.isnan(s1["hindsight_mae_clean"])


def test_consistency_known_answer():
    c = K.per_case(_llm(), {("foo_grand_prix", "AAA")})
    r = c.iloc[0]
    assert np.isclose(r["pit_lap_std"], np.std([26, 28, 34], ddof=1)) and r["pit_lap_range"] == 8
    assert np.isclose(r["pct_agree_mode_lap"], 1 / 3) and r["pct_agree_mode_compound"] == 1.0
    assert K.per_case(_llm(), set()).empty


def test_coverage_value_and_keyword_routes():
    ref = pd.Series({"age_at_decision": 11.0, "current_slope": 0.0196, "pit_loss_s": 22.18, "total_laps": 53,
                     "decision_lap": 11, "setup1_lap": 39})
    f2, f3 = V.case_facts(ref, 2), V.case_facts(ref, 3)
    assert set(f2) == {"tyre_age", "degradation", "pit_loss", "laps_remaining"} and "physics_lap" in f3 and f3["laps_remaining"] == 42
    s = V.score_coverage("Tyres are 11 laps in, pit stop costs 22.2 s, degradation looks small, 42 laps left.", f3, CFG)
    assert s["mentions_tyre_age"] and s["mentions_pit_loss"] and s["mentions_degradation"] and s["mentions_laps_remaining"]
    assert not s["mentions_physics_lap"] and np.isclose(s["coverage"], 4 / 5)
    s = V.score_coverage("I agree with the physics model here; wear 0.02 s/lap.", f3, CFG)
    assert s["mentions_physics_lap"] and s["mentions_degradation"] and not s["mentions_tyre_age"]
    assert np.isclose(V.harmonic(0.5, 1.0), 2 / 3) and np.isnan(V.harmonic(np.nan, 1.0))
    ref["current_slope"] = np.nan
    assert "degradation" not in V.case_facts(ref, 2)


def test_audit_agreement_and_recall():
    from src.scoring.audit import agreement

    key = pd.DataFrame({"audit_id": ["A01"] * 3, "n": [1, 2, 3], "number": ["5", "6", "7"],
                        "checker_label": ["supported", "derived", "unsupported"], "matched": ["x", "y", None]})
    mine = pd.DataFrame({"audit_id": ["A01"] * 3, "n": [1, 2, 3], "number": ["5", "6", "7"],
                         "my_label": ["supported", "supported", "not_a_claim"]})
    sample = pd.DataFrame({"audit_id": ["A01"], "numbers_missed_by_extractor": ["8; 9"]})
    a = agreement(mine, key, sample)
    assert a["n_numbers_labelled"] == 2 and a["exact_label_agreement"] == 0.5 and a["supported_vs_unsupported_agreement"] == 1.0
    assert a["n_missed"] == 2 and np.isclose(a["extractor_recall"], 2 / 4)


def test_audit_check2_marking_is_pure_and_seeded():
    from src.scoring.audit_check2 import mark_for_me, norm

    nums = pd.DataFrame({"audit_id": ["A"] * 10, "n": range(1, 11)})
    lab1 = ["supported"] * 6 + ["derived", "unsupported", "self_answer", "supported"]
    lab2 = ["supported"] * 6 + ["supported", "supported", "not_a_claim", "unsupported"]
    k1 = pd.DataFrame({"audit_id": "A", "n": range(1, 11), "checker_label": lab1})
    k2 = pd.DataFrame({"audit_id": "A", "n": range(1, 11), "label2": lab2})
    m = mark_for_me(nums, k1, k2, seed=7, n_random=2)
    assert norm("self_answer") == "not_a_claim" and norm("derived") == "derived"
    assert list(m["disagree"]) == [False] * 6 + [True, True, False, True]      # rows 7, 8, 10 differ; row 9 agrees after normalising
    assert list(m["any_unsupported"])[7] and list(m["any_unsupported"])[9]
    assert int(m["random_agree"].sum()) == 2 and not (m["random_agree"] & (m["disagree"] | m["any_unsupported"])).any()
    assert m["for_me"].sum() == 3 + 2                                           # 3 disagree/unsupported rows + 2 random
    assert mark_for_me(nums, k1, k2, 7, 2)["for_me"].equals(m["for_me"])        # fixed seed: reproducible
    assert mark_for_me(nums, k1, k2, 7, 99)["random_agree"].sum() == 7        # asks for more than exist: takes all 7 agreeing rows


def test_audit_error_rate_estimate_known_answer():
    from src.scoring.audit import coarse, estimate_error_rate, wilson

    e = estimate_error_rate(s1_errors=2, n_s1=5, n_pool=100, sample_errors=1, n_sample=10)
    assert e["est_errors"] == 12 and abs(e["est_error_rate"] - 12 / 105) < 1e-12
    assert e["rate_low"] < e["est_error_rate"] < e["rate_high"]
    assert estimate_error_rate(3, 3, 0, 0, 0)["est_error_rate"] == 1.0           # no agreeing pool: errors are exact
    lo, hi = wilson(0, 10)
    assert lo == 0.0 and 0.25 < hi < 0.35
    assert coarse("derived") == "ok" and coarse("supported") == "ok" and coarse("unsupported") == "unsupported"


def test_self_answer_lap_context_switch():
    from src.scoring import verifiability as V
    pool = V.Pool("Race length: 58 laps. Decision lap: 12\n- If the next tyre is HARD: best pit lap 16; modelled time 4159.7 s.\n")
    s = "The best stop lap of 16 for HARD is one lap earlier. Pitting on lap 16 is my choice."
    on = {r["sentence"][:12]: r["class"] for r in V.classify_response(s, pool, 16, 12)}
    V.SELF_ANSWER_NEEDS_LAP_CONTEXT = True
    try:
        rows = V.classify_response("The physics model says 16 for HARD.", pool, 16, 12)
    finally:
        V.SELF_ANSWER_NEEDS_LAP_CONTEXT = False
    assert rows[0]["class"] != "self_answer" and all(r["class"] == "self_answer" for r in V.classify_response("The physics model says 16 for HARD.", pool, 16, 12))
