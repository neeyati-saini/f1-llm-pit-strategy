import pandas as pd
import pytest

from src.data.fetch import build_lap_frame, race_path, slugify


def _td(*secs):
    return pd.to_timedelta(list(secs), unit="s")


def _frames():
    laps = pd.DataFrame({
        "Driver": ["AAA", "AAA", "BBB"], "DriverNumber": [1, 1, 2], "Team": ["McLaren"] * 3,
        "LapNumber": [1.0, 2.0, 1.0], "LapTime": _td(95.5, 90.25, 96.0),
        "Compound": ["medium", "MEDIUM", "HARD"], "TyreLife": [1.0, 2.0, 1.0],
        "FreshTyre": [True, True, True], "Stint": [1.0, 1.0, 1.0],
        "PitInTime": pd.to_timedelta([None, 200.0, None], unit="s"),
        "PitOutTime": pd.to_timedelta([None, None, None], unit="s"),
        "LapStartTime": _td(0, 95.5, 0), "TrackStatus": ["12", None, "1"],
        "Position": [1.0, 1.0, 2.0], "Deleted": [None, False, False],
    })
    weather = pd.DataFrame({"AirTemp": [25.0, 25.5, 25.0], "TrackTemp": [35.0, 36.0, 35.0],
                            "Humidity": [40.0] * 3, "Rainfall": [False, False, True]})
    results = pd.DataFrame({"Abbreviation": ["AAA", "BBB"], "Status": ["Finished", "+1 Lap"],
                            "ClassifiedPosition": ["1", "2"], "GridPosition": [1.0, 2.0]})
    meta = {"season": 2025, "round": 3, "event": "Test Grand Prix", "total_laps": 57}
    return laps, weather, results, meta


def test_build_lap_frame_converts_units_and_merges():
    df = build_lap_frame(*_frames())
    a1 = df[(df.driver == "AAA") & (df.lap == 1)].iloc[0]
    assert a1.lap_time_s == 95.5 and a1.compound == "MEDIUM" and a1.status == "Finished"
    assert a1.air_temp == 25.0 and a1.total_laps == 57 and a1.event == "Test Grand Prix"
    a2 = df[(df.driver == "AAA") & (df.lap == 2)].iloc[0]
    assert a2.pit_in and not a2.pit_out and a2.pit_in_time_s == 200.0
    assert a2.track_status == ""            # missing status becomes an empty string, not NaN
    b1 = df[df.driver == "BBB"].iloc[0]
    assert b1.rainfall and b1.status == "+1 Lap"


def test_build_lap_frame_rejects_misaligned_weather():
    laps, weather, results, meta = _frames()
    with pytest.raises(ValueError):
        build_lap_frame(laps, weather.iloc[:2], results, meta)


def test_slug_and_path():
    assert slugify("São Paulo Grand Prix") == "s_o_paulo_grand_prix"
    assert race_path(2025, "Monaco Grand Prix").name == "2025_monaco_grand_prix.parquet"
