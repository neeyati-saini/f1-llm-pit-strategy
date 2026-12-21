import re
import pandas as pd

from app import auditor as A


def _rows(nums, classes, matched=None):
    return pd.DataFrame({"number": nums, "class": classes, "matched": matched or [None] * len(nums)})


def test_align_and_highlight_known_classes():
    text = "Pit loss 22.2 s, wear 99 %, pit lap 30."
    rows = _rows(["22.2", "99", "30"], ["supported", "unsupported", "self_answer"], ["input value 22.2", None, None])
    pairs, warn = A.align(text, rows)
    assert warn is None and [p["class"] for p in pairs] == ["supported", "unsupported", "self_answer"]
    h = A.highlight_html(text, pairs)
    assert h.count("<mark") == 3 and "input value 22.2" in h and A.STYLE["unsupported"][0] in h
    assert re.sub(r"<mark[^>]*>", "", h.replace("</mark>", "")) == text    # removing the marks gives back the original text


def test_mismatch_gives_warning_not_highlights():
    pairs, warn = A.align("Only 5 laps.", _rows(["5", "6"], ["supported", "supported"]))
    assert pairs == [] and "count differs" in warn
    pairs, warn = A.align("Only 5 laps.", _rows(["7"], ["supported"]))
    assert pairs == [] and "differs" in warn


def test_html_escapes_text():
    pairs, _ = A.align("a <b> 5 laps & more", _rows(["5"], ["derived"]))
    assert "&lt;b&gt;" in A.highlight_html("a <b> 5 laps & more", pairs) and "&amp;" in A.highlight_html("a <b> 5 laps & more", pairs)


def test_accuracy_from_scores_matches_summary_columns():
    acc = pd.DataFrame({"setup": [0, 2, 2, 2], "basis": ["deterministic", "case_median", "call", "case_median"],
                        "tier": ["clean", "clean", "clean", "all"], "n_cases": [5, 5, 5, 9], "mae": [1.0, 2.0, 3.0, 4.0],
                        "median_ae": [1, 2, 3, 4], "pct_within": [0.1] * 4, "n_window": [4] * 4, "pct_inside_window": [0.5] * 4})
    a = A.accuracy_from_scores(acc, "case_median")
    assert list(a["setup"]) == [0, 2] and list(a["mean_abs_err"]) == [1.0, 2.0]     # 'call' and 'all' rows dropped
    assert list(A.accuracy_from_scores(acc, "call")["mean_abs_err"]) == [1.0, 3.0]


def test_interest_prefers_derived():
    per = pd.DataFrame({"n_derived": [0, 2], "n_checked": [9, 5], "n_unsupported": [0, 0]})
    assert A.interest(per).idxmax() == 1


def test_align_accepts_float_round_trip_and_commas():
    pairs, warn = A.align("Lap 12 and 3,856.5 s.", pd.DataFrame({"number": [12.0, "3,856.5"], "class": ["supported", "derived"],
                                                                  "matched": [None, None]}))
    assert warn is None and len(pairs) == 2
