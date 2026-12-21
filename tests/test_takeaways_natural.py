"""The natural-language takeaway generator (app/takeaways.py): grouping, wording variety, pluralisation, no typed numbers."""
import re

import pytest

from app import takeaways as T

NAMES = {"0": {"name": "Tyre-age rule"}, "1": {"name": "Physics model"}, "2": {"name": "AI, raw laps"}, "3": {"name": "AI + physics"}}
ALL4 = list(NAMES.values())


def picks(laps, inside=("no",) * 4, team=20):
    return [{"key": k, "lap": l, "vs_team": None if l is None else l - team, "inside_window": i} for k, l, i in zip("0123", laps, inside)]


def four_names_in_a_row(text: str) -> bool:
    return all(n["name"] in text for n in ALL4)


def test_plural_helper():
    assert T.plural(1, "lap") == "1 lap" and T.plural(2, "lap") == "2 laps" and T.plural(0.5, "lap") == "0.5 laps" and T.plural(0, "lap") == "0 laps"
    assert T.plural(-1, "lap") == "1 lap" and T.plural(1, "stop", "stops") == "1 stop" and T.plural(3, "person", "people") == "3 people"


def test_group_picks_within_one_lap():
    g = T.group_picks(picks((21, 22, 30, None)))
    assert [[p["key"] for p in x] for x in g] == [["0", "1"], ["2"]]
    g2 = T.group_picks(picks((10, 11, 12, 13)))                       # a group never spans more than 1 lap from its first pick
    assert [[p["key"] for p in x] for x in g2] == [["0", "1"], ["2", "3"]]
    assert T.group_picks(picks((None,) * 4)) == []


def test_all_agree_never_names_everyone():
    t = T.race_takeaway(picks((22, 22, 22, 22), ("yes",) * 4), NAMES, 20, "", True)
    assert re.search(r"[Aa]ll four advisors (agreed:|chose) lap 22, 2 laps after the team\.", t)
    assert "All four landed inside the window" in t and not four_names_in_a_row(t)
    t2 = T.race_takeaway(picks((21, 21, 22, 22), ("no",) * 4), NAMES, 20, "", True)      # within one lap counts as agreeing
    assert "laps 21 to 22" in t2 and "None of them landed inside the window" in t2


def test_two_groups_and_the_copy_case():
    t = T.race_takeaway(picks((18, 18, 26, 26)), NAMES, 20, "", True)
    assert "lap 18 (2 laps before the team)" in t and "lap 26 (6 laps after the team)" in t and "the other two advisors" in t
    assert not four_names_in_a_row(t)
    copy = T.race_takeaway(picks((17, 42, 23, 42), ("no", "no", "yes", "no")), NAMES, 20, "", True)
    assert re.match(r"(The picks spread|There was little agreement: the picks ran) from lap 17 to lap 42", copy)    # three groups: spread wording
    pair = T.race_takeaway(picks((20, 24, 20, 24), ("yes", "no", "yes", "no")), NAMES, 20, "", True)
    assert pair.startswith("The AI given the physics model's answer copied it: both said lap 24, 4 laps after the team.")
    assert "Tyre-age rule and AI, raw laps said lap 20, on the team's lap" in pair
    three = T.race_takeaway(picks((19, 19, 19, 25), ("yes", "yes", "yes", "no")), NAMES, 20, "", True)
    assert three.startswith("Three of the four advisors picked lap 19 (1 lap before the team); only AI + physics chose lap 25 (5 laps after the team).")
    assert "Three of the four advisors landed inside the window" in three and not four_names_in_a_row(three)


def test_all_different_and_ties():
    t = T.race_takeaway(picks((12, 30, 25, 45)), NAMES, 20, "", True)
    assert "from lap 12 to lap 45" in t and ("no two advisors agreed" in t or "little agreement" in t) and "AI, raw laps came closest, 5 laps off the team's lap" in t
    assert "None of them landed inside" in t and not four_names_in_a_row(t)
    tie = T.race_takeaway(picks((15, 40, 25, 50)), NAMES, 20, "", True)                 # two advisors equally far (5 laps) from the team
    assert "tied for closest, 5 laps off the team's lap" in tie and "Tyre-age rule and AI, raw laps" in tie
    exact = T.race_takeaway(picks((20, 40, 20, 50)), NAMES, 20, "", True)
    assert "exactly on the team's lap" in exact


def test_window_and_hedge_wording():
    t = T.race_takeaway(picks((22, None, None, None)), NAMES, 20, "", False, hedge=True)
    assert t.startswith("Tyre-age rule chose lap 22, 2 laps after the team.") and "no reliable pit window" in t
    assert t.endswith("That is one race, so read it as an example, not a rule.")
    only = T.race_takeaway(picks((20, 30, 40, 50), ("no", "no", "yes", "no")), NAMES, 20, "", True)
    assert "Only AI, raw laps landed inside the window" in only
    assert "No advisor has a pick" in T.race_takeaway(picks((None,) * 4), NAMES, 20, "", True)


def test_wording_varies_and_is_deterministic():
    a = T.race_takeaway(picks((22, 22, 22, 22)), NAMES, 20, "", False)
    b = T.race_takeaway(picks((23, 23, 23, 23)), NAMES, 20, "", False)
    openings = {T.race_takeaway(picks((l,) * 4), NAMES, 20, "", False).split(" lap ")[0] for l in range(21, 40)}
    assert a != b and len(openings) >= 2                                                # more than one structure appears across different cases
    assert T.race_takeaway(picks((22, 22, 22, 22)), NAMES, 20, "", False) == a


def test_no_digit_is_typed_in_the_templates():
    """Every number in a takeaway comes from the picks: change the picks and every digit changes with them."""
    t1 = T.race_takeaway(picks((12, 30, 25, 45), team=20), NAMES, 20, "", True)
    t2 = T.race_takeaway(picks((12, 30, 25, 45), team=33), NAMES, 33, "", True)
    assert set(re.findall(r"\d+", t1)) != set(re.findall(r"\d+", t2))
    assert T.race_takeaway(picks((19, 19, 19, 25), team=20), NAMES, 20, "", True) != T.race_takeaway(picks((19, 19, 19, 25), team=18), NAMES, 18, "", True)


@pytest.mark.parametrize("n,word", [(1, "1 lap"), (2, "2 laps")])
def test_vs_team_pluralisation_in_simple(n, word):
    from app import simple as SM

    assert SM.vs_team_text(n) == f"{word} after the team" and SM.vs_team_text(-n) == f"{word} before the team"
