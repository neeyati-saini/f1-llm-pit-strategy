import pandas as pd
from src.experiments.spotcheck import compare, pick_cases


def test_pick_cases_is_deterministic_spread_and_scored_only():
    ref = pd.DataFrame({"race": list("ababab"), "driver": list("xxyyzz"), "tier": ["clean"] * 3 + ["adverse"] * 3,
                        "scored": [True] * 5 + [False]})
    a, b = pick_cases(ref, 3), pick_cases(ref.sample(frac=1, random_state=1), 3)
    assert len(a) == 3 and a.equals(b) and a["scored"].all()


def test_compare_known_answer():
    cli = pd.DataFrame({"setup": 2, "race": "r", "driver": "d", "repeat": range(5), "pit_lap": [20, 22, 24, 26, 28],
                        "compound": "HARD"})
    api = pd.DataFrame({"setup": [2], "race": ["r"], "driver": ["d"], "pit_lap": [30], "compound": ["HARD"]})
    ref = pd.DataFrame({"race": ["R"], "driver": ["d"], "actual_lap": [25]})
    pairs, summ = compare(cli, api, ref)
    r = pairs.iloc[0]
    assert r["cli_median"] == 24 and r["api_minus_cli_median"] == 6 and not r["api_inside_cli_range"]
    assert r["api_abs_err"] == 5 and r["cli_median_abs_err"] == 1
    # CLI noise: |20-25|,|22-25|,|24-24|,|26-23|,|28-23| -> 5,3,0,3,5 -> mean 3.2
    assert abs(r["cli_noise"] - 3.2) < 1e-9
    assert summ.iloc[0]["share_same_compound"] == 1.0
