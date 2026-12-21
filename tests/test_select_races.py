import pandas as pd
import pytest

from src.data.select_races import select


def _stats(rows):
    return pd.DataFrame(rows, columns=["event", "round", "n_pairs", "adverse_share", "two_plus_share"])


def _full():
    # 12 races. Adverse: R10 (0.9), R11 (0.7), R12 (0.5). Clean pool: R1..R9 with two-stop shares below.
    rows = [(f"R{i}", i, 6, 0.0, s) for i, s in zip(range(1, 10), [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])]
    rows += [("R10", 10, 6, 0.9, 0.2), ("R11", 11, 5, 0.7, 0.3), ("R12", 12, 6, 0.5, 0.4)]
    return _stats(rows)


def _roles(sel):
    return dict(zip(sel["event"], sel["role"]))


def test_selection_follows_the_rule():
    r = _roles(select(_full(), min_pairs=4, n_adverse=2, n_stress=1))
    assert r["R10"] == "adverse_scored" and r["R11"] == "adverse_scored" and r["R12"] == "stress_test"
    assert r["R1"] == "low_deg" and r["R2"] == "low_deg"
    assert r["R9"] == "high_deg" and r["R8"] == "high_deg"
    # remainder R3..R7 has shares .2 .3 .4 .5 .6 -> median .4 -> R5
    assert r["R5"] == "normal"
    assert sum(v != "" for v in r.values()) == 8


def test_races_below_min_pairs_are_ignored():
    s = _full()
    s.loc[s["event"] == "R1", "n_pairs"] = 3
    r = _roles(select(s, min_pairs=4, n_adverse=2, n_stress=1))
    assert r["R1"] == "" and r["R2"] == "low_deg" and r["R3"] == "low_deg"


def test_selection_is_deterministic_and_breaks_ties_by_pairs_then_round():
    s = _full()
    s.loc[s["event"] == "R2", ["two_plus_share"]] = 0.0     # ties R1 on share
    s.loc[s["event"] == "R2", "n_pairs"] = 8                # more pairs wins the tie
    a = select(s, 4, 2, 1)
    b = select(s.sample(frac=1, random_state=3).reset_index(drop=True), 4, 2, 1)
    assert _roles(a) == _roles(b)
    assert _roles(a)["R2"] == "low_deg" and _roles(a)["R1"] == "low_deg"


def test_not_enough_adverse_races_raises():
    s = _full()
    s.loc[s["adverse_share"] > 0, "adverse_share"] = 0.0
    with pytest.raises(ValueError):
        select(s, 4, 2, 1)
