"""Synthetic race builder: small hand-made races where the right answer is known."""
from __future__ import annotations

import pandas as pd

COMPOUND_CYCLE = ["MEDIUM", "HARD", "SOFT", "MEDIUM"]


def make_race(total_laps: int, drivers: dict, event: str = "Test Grand Prix") -> pd.DataFrame:
    """drivers: {code: dict(team, status, stops=[in-laps], start='MEDIUM', sc_laps=set, wet_laps=set,
    rain_laps=set, laps=None)}. Compounds follow `start` then HARD/SOFT/MEDIUM after each stop."""
    rows = []
    for code, spec in drivers.items():
        stops = sorted(spec.get("stops", []))
        start = spec.get("start", "MEDIUM")
        order = [start] + [c for c in COMPOUND_CYCLE if c != start]
        n = spec.get("laps") or total_laps
        for lap in range(1, n + 1):
            stint = 1 + sum(lap > s for s in stops)
            wet = lap in spec.get("wet_laps", set())
            rows.append({
                "season": 2025, "round": 1, "event": event, "total_laps": total_laps,
                "driver": code, "driver_number": "1", "team": spec.get("team", "McLaren"),
                "lap": lap, "lap_time_s": 90.0 + 0.05 * lap,
                "compound": (None if lap in spec.get("missing_compound_laps", set())
                             else "INTERMEDIATE" if wet else order[(stint - 1) % len(order)]),
                "tyre_life": float(lap - (stops[stint - 2] if stint > 1 else 0)),
                "stint": float(stint),
                "pit_in": lap in stops, "pit_out": (lap - 1) in stops,
                "track_status": "14" if lap in spec.get("sc_laps", set()) else "1",
                "rainfall": lap in spec.get("rain_laps", set()),
                "status": spec.get("status", "Finished"),
                "air_temp": 25.0, "track_temp": 35.0,
            })
    return pd.DataFrame(rows)


def make_timed_race(total_laps: int, drivers: dict, cfg: dict, event: str = "Test Grand Prix") -> pd.DataFrame:
    """Like make_race, but with lap times from a known model so fits have a known answer:
    lap_time = pace + offset[compound] + slope[compound] * tyre_age + fuel_k * (total - lap)  (+ in/out-lap extras).
    Per driver: pace (default 90), slopes {compound: s/lap}, offsets {compound: s}, plus the make_race keys."""
    from src.physics.fuel import fuel_s_per_lap

    df = make_race(total_laps, drivers, event)
    k = fuel_s_per_lap(total_laps, cfg)
    times = []
    for _, r in df.iterrows():
        spec = drivers[r["driver"]]
        c = r["compound"]
        t = (spec.get("pace", 90.0) + spec.get("offsets", {}).get(c, 0.0)
             + spec.get("slopes", {}).get(c, 0.05) * r["tyre_life"] + k * (total_laps - r["lap"]))
        t += 5.0 if r["pit_in"] else 0.0
        t += 15.0 if r["pit_out"] else 0.0
        times.append(t)
    df["lap_time_s"] = times
    return df
