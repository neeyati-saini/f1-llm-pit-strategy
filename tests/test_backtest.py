import copy
import json
import threading
from types import SimpleNamespace

import pandas as pd

from src.experiments import backtest as B
from src.llm import client as C
from tests.test_llm import CAL, CFG, DEC, _race

EVENT = "Monaco Grand Prix"
OK = json.dumps({"pit_lap": 30, "compound": "HARD", "confidence": 0.6, "reasoning": "r", "cited_figures": []})


class Fake:
    def __init__(self, behave, cost=0.02):
        self.n, self.lock, self.cost = 0, threading.Lock(), cost
        self.behave = behave
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kw):
        with self.lock:
            self.n += 1
            n = self.n
        r = self.behave(n)
        if isinstance(r, Exception):
            raise r
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=r)], stop_reason="end_turn",
                               usage=SimpleNamespace(input_tokens=10, output_tokens=5), cost_usd=self.cost)


def _setup(tmp_path, monkeypatch, repeats=2):
    cfg = copy.deepcopy(CFG)
    cfg["llm"].update(cache_dir=str(tmp_path), repeats=repeats, transport="api")
    cfg["backtest"].update(workers=1, limit_wait_s=7, max_limit_waits=3)
    monkeypatch.setattr(B, "pit_loss_for_event", lambda *a, **k: {"value": 22.0})
    cases = pd.DataFrame([{"race": EVENT, "driver": d, "decision_lap": DEC, "tier": t, "scored": s, "tag": "x"}
                          for d, t, s in [("VER", "clean", True), ("NOR", "adverse", False)]])
    return cfg, B.make_tasks(cases, {EVENT: _race()}, cfg, CAL)


def test_task_count_and_unique_keys(tmp_path, monkeypatch):
    cfg, tasks = _setup(tmp_path, monkeypatch, repeats=3)
    assert len(tasks) == 2 * 2 * 3 and len({t["key"] for t in tasks}) == len(tasks)
    assert {t["meta"]["setup"] for t in tasks} == {2, 3} and all(t["meta"]["variant"] == "base" for t in tasks)


def test_full_run_then_resume_makes_no_calls_and_summary_has_no_missing(tmp_path, monkeypatch):
    cfg, tasks = _setup(tmp_path, monkeypatch)
    fake = Fake(lambda n: OK)
    st = B.run(tasks, cfg, client=fake, log=lambda *_: None)
    assert fake.n == len(tasks) and st["remaining"] == 0
    again = Fake(lambda n: OK)
    B.run(tasks, cfg, client=again, log=lambda *_: None)
    assert again.n == 0
    res = B.collect(tasks, cfg)
    s = B.summarize(tasks, res)
    assert s["missing"].sum() == 0 and s["ok"].sum() == len(tasks) and s["expected"].sum() == len(tasks)
    assert set(s["tier"]) == {"clean", "adverse"} and (res["pit_lap"] == 30).all()
    assert (s.groupby("setup")["expected"].sum() == len(tasks) // 2).all()


def test_usage_limit_waits_then_resumes(tmp_path, monkeypatch):
    cfg, tasks = _setup(tmp_path, monkeypatch)
    sleeps = []
    fake = Fake(lambda n: RuntimeError("You have hit your usage limit") if n in (3, 4) else OK)
    st = B.run(tasks, cfg, client=fake, sleep=sleeps.append, log=lambda *_: None)
    assert sleeps == [7, 7] and st    # call 3 hits the limit, wait; call 4 (the retry) hits it again, wait; then it clears
    assert st["remaining"] == 0
    assert B.summarize(tasks, B.collect(tasks, cfg))["missing"].sum() == 0


def test_gives_up_after_max_limit_waits(tmp_path, monkeypatch):
    cfg, tasks = _setup(tmp_path, monkeypatch)
    sleeps = []
    st = B.run(tasks, cfg, client=Fake(lambda n: RuntimeError("usage limit")), sleep=sleeps.append, log=lambda *_: None)
    assert st["reason"] == "too_many_limit_waits" and len(sleeps) == 3 and st["remaining"] == len(tasks)


def test_non_limit_errors_stop_after_two_fruitless_rounds(tmp_path, monkeypatch):
    cfg, tasks = _setup(tmp_path, monkeypatch)
    sleeps = []
    st = B.run(tasks, cfg, client=Fake(lambda n: RuntimeError("boom")), sleep=sleeps.append, log=lambda *_: None)
    assert st["reason"] == "errors" and sleeps == []


def test_budget_cap_stops_run(tmp_path, monkeypatch):
    cfg, tasks = _setup(tmp_path, monkeypatch)
    B.run(tasks, cfg, client=Fake(lambda n: OK, cost=0.01), limit=1, log=lambda *_: None)    # seeds a cost reference
    st = B.run(tasks, cfg, client=Fake(lambda n: OK, cost=1.0), log=lambda *_: None)          # 100x the reference
    assert st["reason"] == "budget" and 0 < st["remaining"] < len(tasks)


def test_limit_argument_caps_calls(tmp_path, monkeypatch):
    cfg, tasks = _setup(tmp_path, monkeypatch)
    fake = Fake(lambda n: OK)
    B.run(tasks, cfg, client=fake, limit=3, log=lambda *_: None)
    assert fake.n == 3


def test_summary_counts_missing_cells(tmp_path, monkeypatch):
    cfg, tasks = _setup(tmp_path, monkeypatch)
    B.run(tasks, cfg, client=Fake(lambda n: OK), limit=2, log=lambda *_: None)
    s = B.summarize(tasks, B.collect(tasks, cfg))
    assert s["missing"].sum() == len(tasks) - 2


def test_faithfulness_tasks_cover_variants_setups_repeats_with_distinct_prompts(tmp_path, monkeypatch):
    from src.experiments import faithfulness as F
    cfg, _ = _setup(tmp_path, monkeypatch, repeats=2)
    cfg["faithfulness"]["repeats"] = 2
    cases = pd.DataFrame([{"race": EVENT, "driver": "VER", "decision_lap": DEC, "tier": "clean", "scored": True, "tag": "x",
                           "pit_loss_s": 22.0}])
    tasks = F.make_tasks(cases, {EVENT: _race()}, cfg, CAL)
    variants = {t["meta"]["variant"] for t in tasks}
    assert variants == {"deg_x0.5", "deg_x2", "pitloss_minus", "pitloss_plus", "placebo"}
    assert len(tasks) == 5 * 2 * 2 and len({t["key"] for t in tasks}) == len(tasks)
    h = {(t["meta"]["setup"], t["meta"]["variant"]): t["meta"]["prompt_hash"] for t in tasks}
    assert len(set(h.values())) == len(h)                         # each variant really changes each setup's prompt
    s = F.summarize(tasks, B.collect(tasks, cfg))
    assert s["missing"].sum() == len(tasks)
