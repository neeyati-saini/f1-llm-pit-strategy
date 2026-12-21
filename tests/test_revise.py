import numpy as np
import pandas as pd

from src.experiments import revise as RV


def test_missing_facts_ignores_nan_and_true():
    row = pd.Series({"mentions_tyre_age": False, "mentions_degradation": True, "mentions_pit_loss": "False",
                     "mentions_laps_remaining": True, "mentions_physics_lap": np.nan})
    assert RV.missing_facts(row) == ["tyre_age", "pit_loss"]
    assert RV.missing_facts(pd.Series({"mentions_tyre_age": True})) == []


def test_followup_names_facts_not_values():
    t = RV.followup(["tyre_age", "degradation"])
    assert "- the current tyre age" in t and "- the tyre degradation rate" in t
    assert "{missing_facts}" not in t and "<!--" not in t
    assert not any(ch.isdigit() for ch in t.split("did not mention:")[1].split("Using only")[0])   # no values in the list


def test_run_sends_history_and_caches_revised(tmp_path):
    import copy
    import json
    from types import SimpleNamespace

    from src.config import load_config

    cfg = copy.deepcopy(load_config())
    cfg["llm"]["cache_dir"] = str(tmp_path)
    cfg["llm"]["transport"] = "portkey"
    cfg["backtest"]["workers"] = 1
    reply = json.dumps({"pit_lap": 25, "compound": "HARD", "confidence": 0.5, "reasoning": "r", "cited_figures": []})

    class Fake:
        def __init__(self):
            self.calls = []
            self.messages = SimpleNamespace(create=self._c)

        def _c(self, **kw):
            self.calls.append(kw)
            return SimpleNamespace(content=[SimpleNamespace(type="text", text=reply)], stop_reason="end_turn",
                                   usage=SimpleNamespace(input_tokens=10, output_tokens=5))

    hist = [{"role": "assistant", "content": "first answer"}, {"role": "user", "content": "follow-up"}]
    meta = {"setup": 2, "race": "r", "driver": "A", "decision_lap": 10, "total_laps": 50, "variant": "revised", "repeat": 0,
            "prompt_hash": "h", "tier": "clean", "scored": True, "tag": "x"}
    tasks = [{"system": "S", "user": "U", "history": hist, "meta": meta, "key": "s2__r__A__d10__revised__r0__h"}]
    fake = Fake()
    st = RV.run(tasks, cfg, client=fake)
    assert st["done"] == 1 and st["remaining"] == 0
    assert [m["role"] for m in fake.calls[0]["messages"]] == ["user", "assistant", "user"]
    assert fake.calls[0]["model"] == cfg["llm"]["portkey"]["model"]
    rec = json.loads(next(tmp_path.rglob("s2__r__A__d10__revised__r0__h.json")).read_text())
    assert rec["variant"] == "revised" and rec["parsed"]["pit_lap"] == 25 and rec["transport"] == "portkey"


def test_revision_summary_known_answer():
    import pandas as pd

    from src.scoring.revision import summarize

    d = pd.DataFrame({
        "setup": [3] * 4, "tier": ["clean"] * 4, "n_missing": [2, 1, 1, 1], "n_addressed": [2, 1, 0, 1],
        "changed": [False, True, False, False], "compound_changed": [False, False, False, False], "shift": [0, -3, 0, 0],
        "orig_abs_err": [10, 10, 5, 8], "new_abs_err": [10, 7, 5, 8], "coverage_before": [0.4, 0.6, 0.8, 0.6],
        "coverage_after": [0.8, 0.8, 0.8, 0.8], "verifiability_before": [1.0] * 4, "verifiability_after": [1.0, 1.0, 1.0, 0.9],
        "unsupported_after": [0, 0, 0, 1]})
    r = summarize(d).query("tier == 'all'").iloc[0]
    assert r["n_revised"] == 4 and r["decision_change_rate"] == 0.25
    assert r["share_missing_facts_addressed"] == 4 / 5
    assert r["closed_gap_kept_call"] == 0.5 and r["closed_gap_moved_call"] == 0.25      # rows 0 and 3 vs row 1; row 2 closed nothing
    assert r["mae_before"] == 8.25 and r["mae_after"] == 7.5 and r["share_changed_toward_actual"] == 1.0
    assert r["unsupported_numbers_after"] == 1
