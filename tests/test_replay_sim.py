import ast
import pathlib

import numpy as np
import pandas as pd
import pytest

from src.physics import replay_sim as S

MODEL = {"SOFT": {"offset": -1.0, "slope": 0.10}, "HARD": {"offset": 0.0, "slope": 0.02}}


def test_scenario_time_closed_form():
    # decision 10, race 20, tyre age 4 on HARD; stop on lap 14 to SOFT, pit loss 20
    t = S.scenario_time([(14, "SOFT")], 10, 20, 4, "HARD", MODEL, lambda lap: 20.0)
    old = sum(0.0 + 0.02 * (4 + k) for k in range(1, 5))           # laps 11..14 on HARD, ages 5..8
    new = sum(-1.0 + 0.10 * j for j in range(1, 7))                # laps 15..20 on SOFT, ages 1..6
    assert t == pytest.approx(old + 20 + new)


def test_delta_sign_and_no_stop_difference_when_same_plan():
    cost = lambda lap: 20.0  # noqa: E731
    team = [(14, "SOFT")]
    same = S.scenario_time(S.advisor_stops(14, "SOFT", team), 10, 20, 4, "HARD", MODEL, cost)
    assert same == S.scenario_time(team, 10, 20, 4, "HARD", MODEL, cost)
    later = S.scenario_time(S.advisor_stops(18, "SOFT", team), 10, 20, 4, "HARD", MODEL, cost)
    assert later != same      # a different lap changes the time


def test_advisor_keeps_only_later_team_stops():
    team = [(20, "HARD"), (40, "SOFT"), (55, "MEDIUM")]
    assert S.advisor_stops(30, "MEDIUM", team) == [(30, "MEDIUM"), (40, "SOFT"), (55, "MEDIUM")]
    assert S.advisor_stops(45, "MEDIUM", team) == [(45, "MEDIUM"), (55, "MEDIUM")]


def test_unidentified_or_wet_compound_is_not_evaluable():
    with pytest.raises(S.NotEvaluable):
        S.scenario_time([(14, "MEDIUM")], 10, 20, 4, "HARD", MODEL, lambda lap: 20.0)
    with pytest.raises(S.NotEvaluable):
        S.stop_cost("red", 22.0, {})
    assert S.stop_cost("sc", 22.0, {"sc_factor": 0.5}) == 11.0 and S.stop_cost("green", 22.0, {"sc_factor": 0.5}) == 22.0


def test_outcome_tie_band():
    assert S.outcome(-2.5, 2) == "win" and S.outcome(-2.0, 2) == "tie" and S.outcome(0.0, 2) == "tie"
    assert S.outcome(2.0, 2) == "tie" and S.outcome(2.1, 2) == "loss"


def test_final_order_and_new_rank_rivals_do_not_react():
    d = pd.DataFrame({"driver": ["A", "A", "B", "B", "C", "C"], "lap": [1, 2, 1, 2, 1, 2],
                      "lap_start_s": [0, 90, 0, 90.5, 0, 91], "lap_time_s": [90, 90, 90.5, 90, 91, 100]})
    o = S.final_order(d, 2)
    assert list(o["driver"]) == ["A", "B", "C"] and list(o["rank"]) == [1, 2, 3]
    assert S.new_rank(o, "A", 0.0, 2) == 1
    assert S.new_rank(o, "A", 5.0, 2) == 2       # slower than B (180.5) but ahead of C (191)
    assert S.new_rank(o, "A", 20.0, 2) == 3
    assert S.new_rank(o, "A", -50.0, 2) == 1
    short = d[~((d.driver == "B") & (d.lap == 2))]
    assert S.new_rank(S.final_order(short, 2), "B", 0.0, 2) is None   # B did not finish all laps


def test_lap_kind_uses_field_flags():
    d = pd.DataFrame({"driver": list("ABCD") * 2, "lap": [5] * 4 + [6] * 4,
                      "is_sc": [True, True, False, False] + [False] * 4, "is_vsc": [False] * 8, "is_red": [False] * 8})
    assert S.lap_kind(d, 5) == "sc" and S.lap_kind(d, 7) == "green"


def test_replay_sim_is_not_imported_by_any_advisor():
    """Evaluation code uses the whole race, so no setup or prompt code may import it."""
    root = pathlib.Path(__file__).resolve().parents[1] / "src"
    for path in list((root / "llm").glob("*.py")) + [root / "physics" / n for n in ("setup0.py", "setup1.py", "search.py", "degradation.py")]:
        for node in ast.walk(ast.parse(path.read_text())):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                [node.module or ""] + [a.name for a in node.names] if isinstance(node, ast.ImportFrom) else []
            assert not any("replay_sim" in n for n in names), f"{path.name} imports replay_sim"


def test_scoreboard_summary_known_answer():
    from src.scoring.scoreboard import summarize

    e = pd.DataFrame({"basis": ["case_median"] * 4, "setup": [2] * 4, "tier": ["clean", "clean", "clean", "adverse"],
                      "scorable": [True, True, True, False], "outcome": ["win", "tie", "loss", None],
                      "outcome_clamped": ["win", "loss", "loss", None], "delta_s": [-5.0, 0.5, 4.0, np.nan],
                      "rank_gain": [1.0, 0.0, -1.0, np.nan], "lap_offset": [-3, 2, 4, 1],
                      "compound_match": [True, False, True, np.nan], "compound_only_delta_s": [np.nan, 1.5, np.nan, np.nan]})
    s = summarize(e)
    c = s[(s.tier == "clean")].iloc[0]
    assert (c["wins"], c["ties"], c["losses"], c["n_scorable"], c["n_unscorable"]) == (1, 1, 1, 3, 0)
    assert c["mean_lap_offset"] == 1 and c["compound_agreement"] == pytest.approx(2 / 3) and c["compound_only_mean_delta_s"] == 1.5 and c["n_compound_only"] == 1
    assert c["flip_share"] == pytest.approx(1 / 3) and c["mean_rank_gain"] == 0.0
    a = s[(s.tier == "adverse")].iloc[0]
    assert a["n_cases"] == 1 and a["n_scorable"] == 0 and a["n_unscorable"] == 1 and np.isnan(a["mean_delta_s"])
    assert s[s.tier == "all"].iloc[0]["wins"] == 1


def test_simulator_default_compound_is_the_teams():
    # advisor_stops with the team's compound leaves only the lap different
    team = [(20, "HARD")]
    assert S.advisor_stops(25, team[0][1], team) == [(25, "HARD")]
