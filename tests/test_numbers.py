from src.scoring.numbers import extract_numbers


def _by(text):
    return [(d["text"], d["value"], d["unit"]) for d in extract_numbers(text)]


def test_units_and_decimals():
    r = _by("Degradation 0.049 s/lap, pit stop 22.2 s, track 20.6 °C, humidity 41 %, 31 laps left.")
    assert r == [("0.049", 0.049, "s/lap"), ("22.2", 22.2, "s"), ("20.6", 20.6, "C"), ("41", 41.0, "%"), ("31", 31.0, "laps")]


def test_range_gives_two_numbers_and_lap_like():
    r = extract_numbers("Pit in laps 14–18 or on lap 20.")
    assert [d["value"] for d in r] == [14, 18, 20]
    assert all(d["lap_like"] for d in r) and r[0]["in_range"]


def test_thousands_and_mss_and_driver_label():
    r = extract_numbers("Driver 1 needs 3,856.5 s; best lap 1:32.5 and word two is ignored.")
    assert [(d["text"], d["value"]) for d in r] == [("3,856.5", 3856.5), ("1:32.5", 92.5)]


def test_not_a_number_inside_words_and_sentence():
    r = extract_numbers("Use T1 and 2-stop logic. Then 5 laps.")
    assert [d["value"] for d in r] == [2.0, 5.0]
    assert r[1]["sentence"] == "Then 5 laps."


def test_shared_unit_in_range_and_list_and_s_per_lap_lap_time():
    r = extract_numbers("Times of 100.1 to 100.9 s; rates 0.068 and 0.044 s/lap; about 94.3 s per lap.")
    assert [(d["value"], d["unit"]) for d in r] == [(100.1, "s"), (100.9, "s"), (0.068, "s/lap"), (0.044, "s/lap"), (94.3, "s")]


def test_lap_number_does_not_borrow_a_unit():
    r = extract_numbers("from 80.644 s on lap 5 to 80.959 s on lap 11 and pit lap 27, 3707.9 s")
    assert [(d["value"], d["unit"]) for d in r] == [(80.644, "s"), (5.0, None), (80.959, "s"), (11.0, None), (27.0, None), (3707.9, "s")]


def test_unit_chains_through_a_list():
    r = extract_numbers("The last four laps (81.991, 82.021, 81.736, 81.845 s) are flat.")
    assert [d["unit"] for d in r] == ["s", "s", "s", "s"]
