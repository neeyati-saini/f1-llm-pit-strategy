"""Shared helpers for the hired-strategist tests: a small synthetic race with known answers, and cached real worlds."""
from __future__ import annotations

import copy
import functools

import numpy as np
import pandas as pd

from src.config import load_config
from src.data.select_races import load_season
from src.hired.world import World
from src.physics.calibration_io import load_calibration

CFG = load_config()
CALIB = load_calibration(CFG)
MODEL = {"HARD": {"offset": 0.0, "slope": 0.02}, "SOFT": {"offset": -1.0, "slope": 0.10}}
TOTAL = 12


def synthetic_race() -> pd.DataFrame:
    """3 cars x 12 laps. TGT starts on HARD and stops once on lap 6 for SOFT (real stop: in-lap +2 s, out-lap +20 s). A runs 90.0 s laps, B 91.0 s laps."""
    rows = []
    for drv, num, base in (("TGT", 7, 90.5), ("AAA", 8, 90.0), ("BBB", 9, 91.0)):
        start, cum = 0.0, 0.0
        for k in range(1, TOTAL + 1):
            age = k if (drv != "TGT" or k <= 6) else k - 6
            t = base + (0.02 * age if drv == "TGT" else 0.0)
            pit_in = drv == "TGT" and k == 6
            pit_out = drv == "TGT" and k == 7
            t += 2.0 if pit_in else 20.0 if pit_out else 0.0
            rows.append({"driver": drv, "driver_number": num, "team": "Team " + drv, "lap": k, "lap_time_s": t, "compound": "SOFT" if (drv == "TGT" and k > 6) else "HARD", "tyre_life": float(age),
                         "fresh_tyre": True, "stint": 1.0 if (drv != "TGT" or k <= 6) else 2.0, "pit_in_time_s": np.nan, "pit_out_time_s": np.nan,
                         "lap_start_s": start, "track_status": "1", "position": 1.0, "deleted": False, "air_temp": 20.0, "track_temp": 30.0,
                         "humidity": 50.0, "rainfall": False, "pit_in": pit_in, "pit_out": pit_out, "status": "Finished", "classified": "1",
                         "grid": 1.0, "season": 2025, "round": 1, "event": "Test Grand Prix", "total_laps": TOTAL})
            start += t
    return pd.DataFrame(rows)


def synthetic_world(**kw) -> World:
    cfg = copy.deepcopy(CFG)
    cfg["physics"]["min_stint_laps_for_fit"] = 3
    return World(synthetic_race(), "TGT", cfg, CALIB, model=MODEL, green=22.0, share=0.1, **kw)


@functools.lru_cache(maxsize=None)
def races():
    return load_season(CFG["experiment"]["season"])


@functools.lru_cache(maxsize=None)
def real_world(event: str, driver: str = "RUS") -> World:
    return World(races()[event], driver, CFG, CALIB)


JAPAN, USA = "Japanese Grand Prix", "United States Grand Prix"
