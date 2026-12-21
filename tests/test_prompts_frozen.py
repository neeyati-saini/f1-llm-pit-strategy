import hashlib
import json

from src.config import ROOT

P = ROOT / "prompts"


def test_frozen_prompt_files_unchanged():
    frozen = json.loads((P / "frozen_hashes.json").read_text())["sha256"]
    for name, want in frozen.items():
        assert hashlib.sha256((P / name).read_bytes()).hexdigest() == want, f"{name} changed after the freeze"


def test_rendered_prompt_hashes_unchanged_for_a_fixed_synthetic_case():
    """Guards build_prompt.py wording too: a fixed synthetic case must keep rendering the same text."""
    from tests.test_llm import _race, _p
    want = json.loads((P / "frozen_hashes.json").read_text()).get("rendered_synthetic")
    got = {str(s): _p(s, _race())["prompt_hash"] for s in (2, 3)}
    assert want == got, "rendered prompt text changed after the freeze"
