import json

import pandas as pd

from src.scoring import audit as A


def _setup(tmp_path):
    nums = pd.DataFrame({"audit_id": ["A01", "A01", "A02"], "n": ["1", "2", "1"], "number": ["22.2", "5", "9"], "unit": ["s", "laps", ""],
                         "sentence": ["Pit stop costs 22.2 s and 22.2 s again.", "On lap 5 tyres are fine.", "Run 9 laps."],
                         "my_label": ["", "", ""], "input_values_to_check": ["22.2 = input line: pit | 22.18 = x", "5 = lap table lap, lap 5", "9 = y"],
                         "for_me": ["yes", "", "yes"]})
    nums.to_csv(tmp_path / "audit_numbers.csv", index=False)
    pd.DataFrame({"audit_id": ["A01", "A02"], "setup": ["2", "3"], "reasoning": ["Pit stop costs 22.2 s on lap 5.", "Run 9 laps."], "pit_lap_answered": ["20", "22"],
                  "input_file": ["x", "y"], "numbers_missed_by_extractor": ["", ""]}).to_csv(tmp_path / "audit_sample.csv", index=False)
    (tmp_path / "audit_inputs").mkdir(exist_ok=True)
    for a in ("A01", "A02"):
        (tmp_path / "audit_inputs" / f"{a}.txt").write_text("Race length: 30 laps. Decision lap: 6\n")


def keys(seq):
    it = iter(seq)
    return lambda: next(it)


def test_highlight_picks_the_right_occurrence():
    s = "Pit stop costs 22.2 s and 22.2 s again."
    assert A.highlight_number(s, "22.2", 0, color=False) == "Pit stop costs [22.2] s and 22.2 s again."
    assert A.highlight_number(s, "22.2", 1, color=False) == "Pit stop costs 22.2 s and [22.2] s again."
    assert A.highlight_number("no digits", "7", 0, color=False) == "no digits"
    df = pd.DataFrame({"audit_id": ["A"] * 3, "sentence": ["s"] * 3, "number": ["1", "1", "2"]})
    assert [A.occurrence_index(df, i) for i in range(3)] == [0, 1, 0]


def test_labeler_saves_every_answer_resumes_goes_back_and_only_shows_for_me_rows(tmp_path):
    _setup(tmp_path)
    shown = []
    # label row 1 'supported', then quit
    assert A.label_numbers(tmp_path, keys(["s", "q"]), shown.append, False) is False
    d = pd.read_csv(tmp_path / "audit_numbers.csv", dtype=str, keep_default_na=False)
    assert list(d["my_label"]) == ["supported", "", ""]                       # saved after the first answer; the non-for_me row is never asked
    text = "\n".join(shown)
    assert "A01" in text and "A02" in text and "[1/2]" in text and "input line: pit" in text and "22.18" in text
    # resume: starts at the second for_me row; 'b' goes back to row 1 and relabels, then answers row 2
    shown.clear()
    assert A.label_numbers(tmp_path, keys(["b", "d", "u"]), shown.append, False) is True
    d = pd.read_csv(tmp_path / "audit_numbers.csv", dtype=str, keep_default_na=False)
    assert list(d["my_label"]) == ["derived", "", "unsupported"] and list(d.columns)[:8] == ["audit_id", "n", "number", "unit", "sentence", "my_label", "input_values_to_check", "for_me"]
    assert any("your earlier label: supported" in x for x in shown)


def test_missed_numbers_part_saves_and_resumes_and_enter_means_none(tmp_path):
    _setup(tmp_path)
    lines = iter(["7.5; 12 ", "q"])
    assert A.label_missed(tmp_path, None, lambda: next(lines), lambda *_: None, False) is False
    s = pd.read_csv(tmp_path / "audit_sample.csv", dtype=str, keep_default_na=False)
    assert list(s["numbers_missed_by_extractor"]) == ["7.5; 12", ""]
    assert json.loads((tmp_path / "audit_label_state.json").read_text())["missed_done"] == ["A01"]
    assert A.label_missed(tmp_path, None, lambda: "", lambda *_: None, False) is True     # Enter = none for A02
    s = pd.read_csv(tmp_path / "audit_sample.csv", dtype=str, keep_default_na=False)
    assert list(s["numbers_missed_by_extractor"]) == ["7.5; 12", ""]
    assert json.loads((tmp_path / "audit_label_state.json").read_text())["missed_done"] == ["A01", "A02"]


def test_labeler_never_reads_the_checker_label_files():
    import inspect
    src = inspect.getsource(A.label_numbers) + inspect.getsource(A.label_missed) + inspect.getsource(A.label)
    assert "audit_key" not in src and "checker_label" not in src and "label2" not in src


def test_suggestions_enter_accepts_override_recorded_and_existing_labels_kept(tmp_path):
    _setup(tmp_path)
    d = pd.read_csv(tmp_path / "audit_numbers.csv", dtype=str, keep_default_na=False)
    d.loc[0, "my_label"] = "unsupported"                                   # a label made before suggestions existed
    d.to_csv(tmp_path / "audit_numbers.csv", index=False)
    (tmp_path / "audit_inputs" / "A01.txt").write_text("Race length: 30 laps. Decision lap: 6\n- Estimated time lost by a normal pit stop (green flag): 22.2 s.\n")
    (tmp_path / "audit_inputs" / "A02.txt").write_text("Race length: 30 laps. Decision lap: 6\n")
    shown = []
    assert A.label_numbers(tmp_path, keys(["\r", "s"]), shown.append, False) is True          # row A02: suggestion for 9 laps is unsupported?/derived?; 's' overrides
    d = pd.read_csv(tmp_path / "audit_numbers.csv", dtype=str, keep_default_na=False)
    assert d.loc[0, "my_label"] == "unsupported" and d.loc[0, "suggestion_response"] == ""   # pre-existing label untouched and not counted
    assert d.loc[2, "suggested_label"] and d.loc[2, "suggestion_response"] in ("accepted", "overridden") and any("SUGGESTION" in x for x in shown)


def test_suggestion_rules():
    from src.scoring.audit_suggest import suggest
    txt = "Race length: 58 laps. Decision lap: 12\n- Estimated time lost by a normal pit stop (green flag): 23.4 s.\n"
    assert suggest("23.4", "s", "A normal stop costs 23.4 s.", txt, 24)[0] == "supported"
    lab, why = suggest("34.0", "laps", "Pitting on lap 24 leaves 34 laps on HARD.", txt, 24)
    assert lab == "derived" and "58 - the model's pit lap 24" in why
    assert suggest("24.0", "", "Pitting on lap 24 leaves 34 laps.", txt, 24)[0] == "not_a_claim"
    assert suggest("40.0", "laps", "a gap of 40 laps", txt, 24) [0] == "unsupported?"


def test_suggestions_never_read_the_checker_files():
    import inspect
    from src.scoring import audit_suggest as S
    src = inspect.getsource(S) + inspect.getsource(A.fill_suggestions)
    assert "audit_key" not in src.replace("never reads either checker's labels (audit_key*.csv)", "") and "label2" not in src
