import copy
import json
import re
from types import SimpleNamespace

import pytest

from src.config import load_config
from src.data.fetch import race_path
from src.llm import client as C
from src.llm.build_prompt import build_prompt, fill
from src.llm.schema import parse_json, validate_response
from tests.helpers import make_timed_race
from tests.test_setups import CAL, CFG, DEC, TOTAL, _mutate_future

PIT = 22.0


def _race(**extra):
    drivers = {"VER": {"team": "Red Bull Racing", "stops": [30], "slopes": {"MEDIUM": 0.10, "HARD": 0.04}},
               "NOR": {"team": "McLaren", "stops": [30], "slopes": {"MEDIUM": 0.06, "HARD": 0.04}, "pace": 89.0}}
    drivers.update(extra)
    df = make_timed_race(TOTAL, drivers, CFG, event="Monaco Grand Prix")
    df["humidity"] = 50.0
    df["position"] = 1
    df["classified"] = True
    return df


def _p(setup, df, cfg=CFG, driver="VER"):
    return build_prompt(setup, df, driver, DEC, cfg, CAL, pit_loss_s=PIT)


# ---------- template filling ----------
def test_fill_leaves_json_braces_and_strips_comments():
    out = fill("<!-- note {x} -->a {k}\n{ \"pit_lap\": 1 }", k="v")
    assert out.strip() == 'a v\n{ "pit_lap": 1 }'


def test_fill_fails_on_unfilled_placeholder():
    with pytest.raises(ValueError):
        fill("hello {missing}", other=1)


# ---------- leakage: laps after the decision lap cannot reach a prompt ----------
@pytest.mark.parametrize("setup", [2, 3])
def test_prompt_ignores_laps_after_decision_lap(setup):
    base = _race()
    a, b = _p(setup, base), _p(setup, _mutate_future(base, DEC))
    assert a["system"] == b["system"] and a["user"] == b["user"] and a["prompt_hash"] == b["prompt_hash"]


@pytest.mark.parametrize("setup", [2, 3])
def test_prompt_ignores_other_drivers_future_laps_and_drivers_that_retire(setup):
    base = _race()
    m = base.copy()
    late = (m["driver"] == "NOR") & (m["lap"] > DEC)
    m.loc[late, "lap_time_s"] = 200.0
    assert _p(setup, base)["user"] == _p(setup, m)["user"]


def test_prompt_changes_when_visible_data_changes():
    base = _race()
    m = base.copy()
    m.loc[(m["driver"] == "VER") & (m["lap"] == 5), "lap_time_s"] += 1.0
    assert _p(2, base)["prompt_hash"] != _p(2, m)["prompt_hash"]


def test_prompt_hash_stable_and_sensitive_to_pit_loss():
    base = _race()
    assert _p(2, base)["prompt_hash"] == _p(2, base)["prompt_hash"]
    other = build_prompt(2, base, "VER", DEC, CFG, CAL, pit_loss_s=PIT + 5)
    assert other["prompt_hash"] != _p(2, base)["prompt_hash"]


def test_setup2_and_setup3_share_instructions_and_race_context():
    a, b = _p(2, _race()), _p(3, _race())
    assert a["system"] == b["system"]
    ctx = lambda u: u.split("## Race context")[1].split("##")[0]
    assert ctx(a["user"]) == ctx(b["user"])


def test_setup3_contains_setup1_answer_setup2_does_not():
    b, a = _p(3, _race()), _p(2, _race())
    assert str(b["setup1"]["pit_lap"]) in b["user"] and "physics model" not in a["user"].lower()


# ---------- context content ----------
def test_context_has_track_status_and_weather_and_rule():
    df = _race()
    df.loc[(df["lap"].between(4, 6)), "track_status"] = "4"
    df.loc[(df["lap"] == 3), "rainfall"] = True
    u = _p(2, df)["user"]
    assert "safety car: 4, 5, 6" in u and "rain on laps: 3" in u and "air 25.0" in u
    assert "Two-compound rule" in u and f"Race length: {TOTAL} laps" in u and "22.0 s" in u


# ---------- anonymisation ----------
@pytest.mark.parametrize("setup", [2, 3])
def test_anonymised_prompt_has_no_real_names(setup):
    p = _p(setup, _race())
    text = p["system"] + p["user"]
    for word in ["Monaco", "Grand Prix", "VER", "NOR", "McLaren", "Red Bull", "2025", "Verstappen", "Norris"]:
        assert not re.search(rf"\b{re.escape(word)}\b", text), word
    assert "Driver 1" in p["system"]


def test_real_race_prompts_have_no_names():
    from src.data.select_races import load_season
    races = load_season(CFG["experiment"]["season"])
    ev = CFG["races"][0]["event"]
    df = races[ev]
    drv = df["driver"].iloc[0]
    dec = 11
    text = ""
    for s in (2, 3):
        p = build_prompt(s, df, drv, dec, CFG, load_cfg_cal(), pit_loss_s=22.0)
        text += p["system"] + p["user"]
    banned = {ev, ev.replace(" Grand Prix", ""), drv, "2025", "Grand Prix", *df["team"].dropna().unique()}
    for w in banned:
        assert not re.search(rf"\b{re.escape(str(w))}\b", text, flags=re.I), w


def load_cfg_cal():
    from src.physics.calibration_io import load_calibration
    return load_calibration(CFG)


def test_not_anonymised_shows_driver_but_still_no_year_or_event():
    cfg = copy.deepcopy(CFG)
    cfg["llm"]["anonymize"] = False
    p = _p(2, _race(), cfg)
    assert "VER" in p["system"] and p["anonymized"] is False


# ---------- schema ----------
GOOD = {"pit_lap": 30, "compound": "HARD", "confidence": 0.7, "reasoning": "Because 0.05 s/lap.",
        "cited_figures": [{"value": 0.05, "unit": "s/lap", "what": "wear"}]}


def test_validate_good_and_bad():
    assert validate_response(GOOD, DEC, TOTAL) == []
    assert validate_response({**GOOD, "pit_lap": DEC}, DEC, TOTAL)          # not after the decision lap
    assert validate_response({**GOOD, "pit_lap": TOTAL + 1}, DEC, TOTAL)
    assert validate_response({**GOOD, "pit_lap": 30.5}, DEC, TOTAL)
    assert validate_response({**GOOD, "pit_lap": True}, DEC, TOTAL)
    assert validate_response({**GOOD, "compound": "PURPLE"}, DEC, TOTAL)
    assert validate_response({**GOOD, "confidence": 1.5}, DEC, TOTAL)
    assert validate_response({k: v for k, v in GOOD.items() if k != "reasoning"}, DEC, TOTAL)
    assert validate_response({**GOOD, "extra": 1}, DEC, TOTAL)


def test_parse_json_accepts_fence_only():
    assert parse_json("```json\n" + json.dumps(GOOD) + "\n```") == GOOD
    with pytest.raises(json.JSONDecodeError):
        parse_json("Here you go: " + json.dumps(GOOD))


# ---------- client (fake API, no network) ----------
class Fake:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kw):
        self.calls.append(kw)
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        text, stop = r if isinstance(r, tuple) else (r, "end_turn")
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], stop_reason=stop,
                               usage=SimpleNamespace(input_tokens=100, output_tokens=50))


META = {"setup": 2, "race": "R", "driver": "A", "decision_lap": DEC, "total_laps": TOTAL, "variant": "base",
        "repeat": 0, "prompt_hash": "abc"}


def _cfg(tmp_path):
    c = copy.deepcopy(CFG)
    c["llm"]["cache_dir"] = str(tmp_path)
    return c


def test_ok_call_is_cached_and_not_repeated(tmp_path):
    cfg, fake = _cfg(tmp_path), Fake([json.dumps(GOOD)])
    r1 = C.call_llm("sys", "usr", cfg, "k1", META, client=fake)
    r2 = C.call_llm("sys", "usr", cfg, "k1", META, client=fake)
    assert r1["status"] == "ok" and r1["parsed"] == GOOD and r1["input_tokens"] == 100 and r1["output_tokens"] == 50
    assert r2["from_cache"] is True and len(fake.calls) == 1


def test_force_recalls(tmp_path):
    cfg, fake = _cfg(tmp_path), Fake([json.dumps(GOOD), json.dumps(GOOD)])
    C.call_llm("s", "u", cfg, "k", META, client=fake)
    C.call_llm("s", "u", cfg, "k", META, client=fake, force=True)
    assert len(fake.calls) == 2


def test_request_has_effort_and_no_temperature(tmp_path):
    cfg, fake = _cfg(tmp_path), Fake([json.dumps(GOOD)])
    C.call_llm("s", "u", cfg, "k", META, client=fake)
    kw = fake.calls[0]
    assert kw["output_config"] == {"effort": cfg["llm"]["effort"]} and kw["model"] == cfg["llm"]["model"]
    assert not {"temperature", "top_p", "top_k"} & set(kw)


def test_invalid_json_is_reasked_then_ok(tmp_path):
    cfg, fake = _cfg(tmp_path), Fake(["not json", json.dumps(GOOD)])
    r = C.call_llm("s", "u", cfg, "k", META, client=fake)
    assert r["status"] == "ok" and r["n_attempts"] == 2 and r["errors"]
    assert "not valid" in fake.calls[1]["messages"][-1]["content"] and r["input_tokens"] == 200


def test_gives_up_after_max_reasks_and_keeps_failure(tmp_path):
    cfg = _cfg(tmp_path)
    fake = Fake(["bad"] * (1 + cfg["llm"]["max_reasks"]))
    r = C.call_llm("s", "u", cfg, "k", META, client=fake)
    assert r["status"] == "invalid_json" and r["parsed"] is None and r["n_attempts"] == 1 + cfg["llm"]["max_reasks"]
    assert C.cache_path(cfg, "k").exists()


def test_pit_lap_before_decision_lap_is_reasked(tmp_path):
    cfg = _cfg(tmp_path)
    fake = Fake([json.dumps({**GOOD, "pit_lap": 3}), json.dumps(GOOD)])
    assert C.call_llm("s", "u", cfg, "k", META, client=fake)["status"] == "ok"


def test_refusal_and_api_error_are_stored_not_raised(tmp_path):
    cfg = _cfg(tmp_path)
    r = C.call_llm("s", "u", cfg, "k1", META, client=Fake([("", "refusal")]))
    assert r["status"] == "refusal" and r["parsed"] is None
    r = C.call_llm("s", "u", cfg, "k2", META, client=Fake([RuntimeError("boom")]))
    assert r["status"] == "error" and "boom" in r["errors"][0]


def test_fallbacks_true_is_rejected(tmp_path):
    cfg = _cfg(tmp_path)
    cfg["llm"]["fallbacks"] = True
    with pytest.raises(ValueError):
        C.call_llm("s", "u", cfg, "k", META, client=Fake([]))


def test_record_has_required_metadata(tmp_path):
    cfg, fake = _cfg(tmp_path), Fake([json.dumps(GOOD)])
    r = C.call_llm("s", "u", cfg, "k", META, client=fake)
    for f in ["setup", "race", "driver", "decision_lap", "variant", "repeat", "model", "effort", "anonymized",
              "prompt_hash", "timestamp", "latency_s", "input_tokens", "output_tokens"]:
        assert f in r


def test_cache_key_changes_with_prompt_hash():
    a = C.make_cache_key(2, "R", "A", 11, "base", 0, "aaaaaaaaaaaaaaaa")
    assert a != C.make_cache_key(2, "R", "A", 11, "base", 0, "bbbbbbbbbbbbbbbb")


def test_missing_api_key_message_does_not_leak(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: None)
    cfg = copy.deepcopy(CFG)
    cfg["llm"]["transport"] = "api"
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY is not set"):
        C.get_client(cfg)


# ---------- command-line transport (fake subprocess, no plan usage) ----------
def _cli_out(text, **kw):
    d = {"result": text, "stop_reason": "end_turn", "is_error": False, "total_cost_usd": 0.01,
         "usage": {"input_tokens": 2, "cache_creation_input_tokens": 600, "cache_read_input_tokens": 50,
                   "output_tokens": 40, "output_tokens_details": {"thinking_tokens": 7}}, **kw}
    return json.dumps(d)


class FakeRun:
    def __init__(self, outs):
        self.outs, self.calls = list(outs), []

    def __call__(self, cmd, **kw):
        self.calls.append((cmd, kw))
        o = self.outs.pop(0)
        return SimpleNamespace(returncode=0, stdout=o, stderr="") if not isinstance(o, tuple) else SimpleNamespace(
            returncode=o[0], stdout="", stderr=o[1])


def test_cli_command_isolates_the_model():
    from src.llm.cli_transport import build_command
    cmd = build_command("claude-sonnet-5-5", "high", "SYS")
    assert cmd[cmd.index("--tools") + 1] == "" and "--disable-slash-commands" in cmd and "--strict-mcp-config" in cmd
    assert cmd[cmd.index("--setting-sources") + 1] == "" and "--no-session-persistence" in cmd
    assert cmd[cmd.index("--model") + 1] == "claude-sonnet-5-5" and cmd[cmd.index("--effort") + 1] == "high"
    assert "--temperature" not in cmd


def test_cli_flatten_multiturn():
    from src.llm.cli_transport import flatten
    assert flatten([{"role": "user", "content": "Q"}]) == "Q"
    out = flatten([{"role": "user", "content": "Q"}, {"role": "assistant", "content": "bad"},
                   {"role": "user", "content": "fix"}])
    assert out.startswith("Q") and "[Your previous reply]\nbad" in out and out.endswith("[Follow-up]\nfix")


def test_cli_client_runs_in_neutral_dir_with_stdin_prompt_and_through_call_llm(tmp_path):
    from src.llm.cli_transport import CliClient, NEUTRAL_CWD
    cfg = _cfg(tmp_path)
    cfg["llm"]["transport"] = "claude_cli"
    run = FakeRun([_cli_out(json.dumps(GOOD))])
    r = C.call_llm("sys", "user prompt", cfg, "k", META, client=CliClient(runner=run))
    cmd, kw = run.calls[0]
    assert kw["input"] == "user prompt" and kw["cwd"] == NEUTRAL_CWD and "f1" not in str(NEUTRAL_CWD).lower()
    assert r["status"] == "ok" and r["transport"] == "claude_cli" and r["input_tokens"] == 652
    assert r["output_tokens"] == 40 and r["cost_usd_list"] == 0.01
    assert "claude_cli" in str(C.cache_path(cfg, "k"))           # cached per transport


def test_cli_nonzero_exit_and_error_flag_are_stored_as_errors(tmp_path):
    from src.llm.cli_transport import CliClient
    cfg = _cfg(tmp_path)
    r = C.call_llm("s", "u", cfg, "a", META, client=CliClient(runner=FakeRun([(1, "login required")])))
    assert r["status"] == "error" and "login required" in r["errors"][0]
    r = C.call_llm("s", "u", cfg, "b", META, client=CliClient(runner=FakeRun([_cli_out("x", is_error=True)])))
    assert r["status"] == "error"


def test_cli_reask_after_invalid_json(tmp_path):
    from src.llm.cli_transport import CliClient
    cfg = _cfg(tmp_path)
    run = FakeRun([_cli_out("nope"), _cli_out(json.dumps(GOOD))])
    r = C.call_llm("s", "u", cfg, "k", META, client=CliClient(runner=run))
    assert r["status"] == "ok" and "[Your previous reply]" in run.calls[1][1]["input"]


def test_transports_do_not_share_a_cache(tmp_path):
    a, b = _cfg(tmp_path), _cfg(tmp_path)
    a["llm"]["transport"], b["llm"]["transport"] = "claude_cli", "api"
    assert C.cache_path(a, "k") != C.cache_path(b, "k")


def test_api_error_is_logged_but_not_cached_so_it_is_retried(tmp_path):
    cfg = _cfg(tmp_path)
    r = C.call_llm("s", "u", cfg, "k", META, client=Fake([RuntimeError("limit reached")]))
    assert r["status"] == "error" and not C.cache_path(cfg, "k").exists()
    assert (C.cache_path(cfg, "k").parent / "errors.jsonl").exists()
    r2 = C.call_llm("s", "u", cfg, "k", META, client=Fake([json.dumps(GOOD)]))
    assert r2["status"] == "ok" and not r2["from_cache"]


def test_cli_failure_reported_on_stdout_is_visible_in_error(tmp_path):
    from src.llm.cli_transport import CliClient
    run = lambda cmd, **kw: SimpleNamespace(returncode=1, stdout=json.dumps({"result": "You've hit your usage limit"}), stderr="")
    r = C.call_llm("s", "u", _cfg(tmp_path), "k", META, client=CliClient(runner=run))
    assert r["status"] == "error" and "usage limit" in r["errors"][0]
