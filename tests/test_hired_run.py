import copy
import json
from types import SimpleNamespace

import pytest

from src.hired import run as R
from src.hired import strategists as ST
from src.hired import world as W
from src.hired.observe import Observer
from tests.hired_helpers import CFG, JAPAN, real_world, synthetic_world


class Fake:
    def __init__(self, replies, tokens=(100_000, 0)):
        self.replies, self.calls, self.tokens = list(replies), [], tokens
        self.messages = SimpleNamespace(create=self._c)

    def _c(self, **kw):
        self.calls.append(kw)
        r = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(r, Exception):
            raise r
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=r)], stop_reason="end_turn",
                               usage=SimpleNamespace(input_tokens=self.tokens[0], output_tokens=self.tokens[1]))


STAY = json.dumps({"action": "stay", "compound": None, "reason": "tyres are fine"})
PIT_HARD = json.dumps({"action": "pit", "compound": "HARD", "reason": "box"})
PIT_BAD = json.dumps({"action": "pit", "compound": "WET", "reason": "box"})


def llm_cfg(tmp_path):
    c = copy.deepcopy(CFG)
    c["llm"]["cache_dir"] = str(tmp_path)
    c["llm"]["transport"] = "portkey"
    c["hired"]["retry_wait_s"], c["hired"]["limit_wait_s"] = 1, 1
    return c


# ------------------------------------------------------------------------------------------------ the loop with the real replay
def test_run_one_with_the_real_replay_reproduces_the_real_result():
    w = synthetic_world()
    res = R.run_one(w, Observer(w, None, 22.0), ST.RealReplay(), "t")
    assert res["time_vs_real_s"] == pytest.approx(0.0, abs=1e-9) and res["final_rank"] == res["real_rank"]
    assert [s["in_lap"] for s in res["stops"]] == [6] and len(res["decisions"]) == w.total - 2
    # the in-lap decision is automatic (no model call): lap 6 is the in-lap
    assert [d["lap"] for d in res["decisions"] if d["auto"]] == [6]


# ------------------------------------------------------------------------------------------------ (c) two-compound rule
def test_rule_forces_a_stop_when_nothing_else_satisfies_it():
    w = synthetic_world()
    stops, forced = R.enforce_rule(w, [])
    assert forced and stops == [W.Stop(w.total - 1, "SOFT", forced=True)]            # start HARD -> the first different offered compound
    stops, forced = R.enforce_rule(w, [W.Stop(5, "SOFT")])
    assert not forced and stops == [W.Stop(5, "SOFT")]                                # already two compounds
    stops, forced = R.enforce_rule(w, [W.Stop(5, "HARD")])                            # a stop to the same compound does not satisfy the rule
    assert forced and stops[-1] == W.Stop(w.total - 1, "SOFT", forced=True)
    stops, forced = R.enforce_rule(w, [W.Stop(w.total - 1, "HARD")])                  # the last-lap stop is changed to a different compound
    assert forced and stops == [W.Stop(w.total - 1, "SOFT", forced=True)]


def test_run_one_never_ends_with_the_rule_unsatisfied():
    w = synthetic_world()

    class Never:
        name = "never"

        def decide(self, ctx):
            return {"action": "stay", "compound": None, "reason": "stay"}

    res = R.run_one(w, Observer(w, None, 22.0), Never(), "t")
    assert res["n_forced"] == 1 and res["stops"][0]["forced_by_rule"] and res["stops"][0]["in_lap"] == w.total - 1
    assert res["decisions"][-1]["forced_by_rule"]


def test_real_world_rule_pick_follows_the_tie_order():
    w = real_world(JAPAN)                      # the car starts on MEDIUM: the first different offered compound in the tie order is HARD
    stops, forced = R.enforce_rule(w, [])
    assert forced and stops[0].compound == "HARD"


# ------------------------------------------------------------------------------------------------ (f) invalid actions
def test_invalid_actions_become_a_stay_and_are_logged():
    w = synthetic_world()
    for dec in ({"action": "pit", "compound": None}, {"action": "pit", "compound": "WET"}, {"action": "pit", "compound": "SOFT"}):
        n = w.total - 1 if dec["compound"] == "SOFT" else 3          # n+1 = total is not a stop lap
        stops, note = R.apply_decision(w, n, dec, [])
        if dec["compound"] == "SOFT":
            assert stops == [] and "invalid_action" in note
        else:
            assert stops == [] and "invalid_action" in note
    stops, note = R.apply_decision(w, 3, {"action": "pit", "compound": "SOFT"}, [])
    assert stops == [W.Stop(4, "SOFT")] and not note
    assert R.apply_decision(w, 3, {"action": "stay", "compound": None}, [])[0] == []


def test_validator():
    meta = {"offered": ["HARD", "SOFT"]}
    ok = {"action": "pit", "compound": "SOFT", "reason": "x"}
    assert ST.hired_validator(ok, meta) == []
    assert ST.hired_validator({"action": "stay", "compound": None, "reason": "x"}, meta) == []
    assert ST.hired_validator({"action": "pit", "compound": "MEDIUM", "reason": "x"}, meta)       # not offered
    assert ST.hired_validator({"action": "stay", "compound": "SOFT", "reason": "x"}, meta)        # staying with a compound
    assert ST.hired_validator({"action": "go", "compound": None, "reason": "x"}, meta)
    assert ST.hired_validator({"action": "stay", "compound": None, "reason": " "}, meta)
    assert ST.hired_validator({"action": "stay"}, meta) and ST.hired_validator([], meta)


# ------------------------------------------------------------------------------------------------ the LLM loop with a fake client
def test_llm_loop_reasks_an_invalid_answer_and_caches(tmp_path):
    cfg = llm_cfg(tmp_path)
    w = synthetic_world()
    ob = Observer(w, None, 22.0)
    fake = Fake([PIT_BAD, PIT_HARD, STAY], tokens=(1000, 100))
    s = ST.LLM(cfg, 0, ob, "test", client=fake)
    dec = s.decide({"world": w, "sim": w.sim([]), "n": 3, "stops": []})
    assert dec["action"] == "pit" and dec["compound"] == "HARD" and dec["n_attempts"] == 2 and len(fake.calls) == 2   # the invalid answer was re-asked once
    again = ST.LLM(cfg, 0, ob, "test", client=Fake([STAY])).decide({"world": w, "sim": w.sim([]), "n": 3, "stops": []})
    assert again["from_cache"] and again["action"] == "pit"                                                          # replayed, no second call


def test_a_persistently_invalid_answer_is_a_logged_stay(tmp_path):
    cfg = llm_cfg(tmp_path)
    w = synthetic_world()
    s = ST.LLM(cfg, 0, Observer(w, None, 22.0), "test", client=Fake([PIT_BAD]))
    dec = s.decide({"world": w, "sim": w.sim([]), "n": 3, "stops": []})
    assert dec["action"] == "stay" and dec["invalid"]


def test_transient_errors_are_retried_then_abort(tmp_path):
    cfg = llm_cfg(tmp_path)
    w = synthetic_world()
    slept = []
    s = ST.LLM(cfg, 0, Observer(w, None, 22.0), "test", client=Fake([RuntimeError("503 overloaded"), STAY]), sleep=slept.append)
    assert s.decide({"world": w, "sim": w.sim([]), "n": 3, "stops": []})["action"] == "stay" and slept == [1]
    s2 = ST.LLM(cfg, 0, Observer(w, None, 22.0), "test", client=Fake([RuntimeError("boom")]), sleep=lambda x: None)
    with pytest.raises(ST.RunAborted):
        s2.decide({"world": w, "sim": w.sim([]), "n": 4, "stops": []})


# ------------------------------------------------------------------------------------------------ (g) spend cap and resume
def test_spend_cap_stops_cleanly_and_the_run_resumes_from_the_cache(tmp_path):
    cfg = llm_cfg(tmp_path)
    w = synthetic_world()
    ob = Observer(w, None, 22.0)
    fake = Fake([STAY], tokens=(100_000, 0))                              # $0.20 per call at the gateway price
    spend = ST.Spend(0.5, per_call_estimate=0.2)
    with pytest.raises(ST.CapReached):
        R.run_one(w, ob, ST.LLM(cfg, 0, ob, "test", client=fake, spend=spend), "t")
    assert len(fake.calls) == 2 and spend.total == pytest.approx(0.4)     # stopped before the third call
    fake2, spend2 = Fake([STAY], tokens=(100_000, 0)), ST.Spend(100.0, 0.2)
    res = R.run_one(w, ob, ST.LLM(cfg, 0, ob, "test", client=fake2, spend=spend2), "t")
    assert len(fake2.calls) == w.total - 2 - 2 and spend2.total == pytest.approx(0.2 * (w.total - 4))   # the first two decisions came from the cache
    assert len(res["decisions"]) == w.total - 2 and res["n_forced"] == 1


def test_dry_run_refuses_when_the_estimate_is_above_the_cap():
    from src.hired.run import estimate, plan
    from tests.hired_helpers import races

    cfg = copy.deepcopy(CFG)
    est = estimate(cfg, plan(cfg, "llm", None), races())
    assert est["runs"] == 6 and est["calls"] == (53 - 2) * 3 + (56 - 2) * 3 and est["estimated_usd"] < est["cap_usd"]


def test_run_agreement_counts_identical_laps_and_stops():
    from src.scoring.hired_summary import run_agreement

    def run(actions, stops):
        return {"decisions": [{"lap": i + 1, "action": a, "auto": False} for i, a in enumerate(actions)] + [{"lap": 99, "action": "stay", "auto": True}],
                "stops": [{"in_lap": s, "compound": "HARD"} for s in stops]}
    a = run(["stay", "pit", "stay"], [3])
    b = run(["stay", "pit", "stay"], [3])
    c = run(["stay", "stay", "pit"], [4])
    assert run_agreement([a, b]) == {"laps_compared": 3, "laps_identical": 3, "same_stops": True}
    r = run_agreement([a, b, c])
    assert r["laps_compared"] == 3 and r["laps_identical"] == 1 and r["same_stops"] is False


def test_us_llm_time_difference_is_withheld_in_displays():
    from src.scoring.hired_summary import time_cell

    us = {"strategist": "LLM strategist", "race": "United States Grand Prix", "time_vs_real": 23.6}
    assert time_cell(us) == "not shown †"
    assert time_cell({**us, "race": "Japanese Grand Prix"}) == "+23.6"
    assert time_cell({**us, "strategist": "physics model, every lap"}) == "+23.6"
