import numpy as np
from src.scoring.verifiability import Pool, classify_response, score_response, tolerance

RENDERED = """- Race length: 53 laps. Decision lap: 11.
- Estimated time lost by a normal pit stop (green flag): 22.2 s.
- Current tyre (MEDIUM): degradation 0.020 s/lap; 10 clean laps behind it.

lap,lap_time_s,compound,tyre_life
9,93.50,MEDIUM,9
10,93.62,MEDIUM,10
11,93.80,MEDIUM,11
"""


def _classes(text, pit=30, dec=11):
    pool = Pool(RENDERED, 0.05)
    return {r["number"]: r["class"] for r in classify_response(text, pool, pit, dec)}, classify_response(text, pool, pit, dec)


def test_supported_derived_unsupported_exclusions():
    c, _ = _classes("Pit loss 22.2 s, 42 laps remain (53 - 11), lap time drift 0.30 s over three laps, "
                    "slope 0.15 s/lap, pit on lap 30, stop by lap 45, tyre wear 99 %.")
    assert c["22.2"] == "supported"
    assert c["42"] == "derived"          # 53 - 11
    assert c["0.30"] == "derived"        # 93.80 - 93.50
    assert c["0.15"] == "derived"        # slope of the window: (93.80-93.50)/2
    assert c["30"] == "self_answer"
    assert c["45"] == "forecast"         # lap number after the decision lap, unmatched
    assert c["99"] == "unsupported"


def test_plan_derived_uses_own_pit_lap():
    c, _ = _classes("That leaves 23 laps after the stop.", pit=30)   # 53 - 30
    assert c["23"] == "derived"


def test_integer_needs_exact_decimal_uses_rounding_tolerance():
    assert tolerance({"decimals": 0, "unit": None}, 0.05) < 1e-3
    assert abs(tolerance({"decimals": 1, "unit": "s/lap"}, 0.05) - 0.05) < 1e-4
    assert tolerance({"decimals": 1, "unit": "s"}, 0.05) >= 0.05
    c, _ = _classes("Pit loss is about 22.17 s or 22.1 s, but 0.02 s/lap and 0.04 s/lap.")
    assert c["22.17"] == "supported"     # within the 0.05 s lap-time tolerance of 22.2
    assert c["22.1"] == "unsupported"    # 0.1 s away
    assert c["0.02"] == "supported"      # 0.020
    assert c["0.04"] == "unsupported"    # 0.04 is not 0.020 within half a hundredth


def test_score_response_and_shares():
    _, rows = _classes("Pit loss 22.2 s, wear 99 %, pit lap 30, by lap 45.")
    s = score_response(rows)
    assert s["n_checked"] == 2 and s["n_supported"] == 1 and s["n_unsupported"] == 1 and s["verifiability"] == 0.5
    assert s["n_self_answer"] == 1 and s["n_forecast"] == 1
    assert np.isnan(score_response([])["verifiability"])


def test_units_must_agree():
    # 22.2 is a pit loss in seconds; as a temperature it is not supported by that value
    c, _ = _classes("Track at 22.2 °C and pit loss 22.2 s. Humidity 22.2 %.")
    assert c["22.2"] in ("supported", "unsupported")
    pool = Pool(RENDERED, 0.05)
    from src.scoring.numbers import extract_numbers
    d = {"s": extract_numbers("22.2 s")[0], "C": extract_numbers("22.2 °C")[0]}
    assert pool.match(d["s"])[0] == "supported" and pool.match(d["C"])[0] == "none"


def test_strong_vs_weak_split():
    _, rows = _classes("Wear 99 %, lap 5 matters, pit loss 22.2 s.")
    s = score_response(rows)
    assert s["n_strong_checked"] == 2 and s["n_strong_unsupported"] == 1 and s["verifiability_strong"] == 0.5


def test_two_point_rate_is_derived():
    c, _ = _classes("Lap times rose about 0.15 s/lap from lap 9 to lap 11.")   # (93.80 - 93.50) / 2
    assert c["0.15"] == "derived"


def test_projection_rate_times_laps_is_derived_in_seconds_only():
    # 0.020 s/lap (input) x 19 laps (own pit lap 30 - decision lap 11) = 0.38 s; a wrong unit stays unsupported
    c, _ = _classes("Wear adds about 0.38 s by then, or 0.38 s/lap.", pit=30)
    assert c["0.38"] in ("derived", "unsupported")
    pool = Pool(RENDERED, 0.05)
    from src.scoring.numbers import extract_numbers
    s, per_lap = extract_numbers("0.38 s")[0], extract_numbers("0.38 s/lap")[0]
    assert pool.match(s, 30, 11)[0] == "derived" and pool.match(per_lap, 30, 11)[0] == "none"
