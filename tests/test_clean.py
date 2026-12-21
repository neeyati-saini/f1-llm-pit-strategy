import pandas as pd

from src.data.clean import flag_laps


def _frame():
    # 8 laps for one driver. Lap 1 start, lap 3 SC, lap 4 VSC, lap 5 missing time, lap 6 in-lap, lap 7 out-lap,
    # lap 2 and lap 8 are ordinary racing laps.
    ts = ["12", "1", "14", "16", "1", "1", "1", "1"]
    return pd.DataFrame({
        "driver": "AAA", "lap": range(1, 9),
        "lap_time_s": [95.0, 90.0, 120.0, 110.0, None, 100.0, 105.0, 90.5],
        "compound": ["MEDIUM"] * 6 + ["HARD"] * 2,
        "stint": [1.0] * 6 + [2.0] * 2,
        "pit_in": [False] * 5 + [True, False, False],
        "pit_out": [False] * 6 + [True, False],
        "track_status": ts, "rainfall": [False] * 8,
    })


def test_flags_on_hand_made_example():
    out = flag_laps(_frame()).set_index("lap")
    assert out.loc[1, "is_lap1"] and not out.loc[2, "is_lap1"]
    assert out.loc[3, "is_sc"] and not out.loc[3, "is_vsc"]
    assert out.loc[4, "is_vsc"] and not out.loc[4, "is_sc"]
    assert out.loc[5, "missing_time"]
    assert out.loc[6, "is_inlap"] and out.loc[7, "is_outlap"]
    assert out.loc[3, "is_neutralised"] and out.loc[4, "is_neutralised"] and not out.loc[2, "is_neutralised"]


def test_usable_for_fit_only_for_ordinary_laps():
    out = flag_laps(_frame()).set_index("lap")
    assert list(out.index[out["usable_for_fit"]]) == [2, 8]


def test_yellow_flag_alone_is_not_excluded():
    df = _frame()
    df.loc[df["lap"] == 2, "track_status"] = "2"
    assert flag_laps(df).set_index("lap").loc[2, "usable_for_fit"]


def test_laps_are_flagged_not_deleted():
    df = _frame()
    assert len(flag_laps(df)) == len(df)


def test_wet_compound_or_rain_excludes_lap_from_fit():
    df = _frame()
    df.loc[df["lap"] == 2, "compound"] = "INTERMEDIATE"
    df.loc[df["lap"] == 8, "rainfall"] = True
    out = flag_laps(df).set_index("lap")
    assert not out.loc[2, "usable_for_fit"] and not out.loc[8, "usable_for_fit"]
    assert out.loc[2, "is_wet_lap"] and out.loc[8, "is_wet_lap"]
