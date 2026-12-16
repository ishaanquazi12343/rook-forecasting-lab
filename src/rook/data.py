"""Synthetic hotel data generator.

All data produced here is SYNTHETIC. It is generated from a hand-written
formula (weekly pattern + yearly season + random events + noise) and does not
come from any real hotel.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def generate_synthetic_hotel_data(
    start: str = "2022-01-01",
    days: int = 1095,
    rooms: int = 200,
    seed: int = 42,
) -> pd.DataFrame:
    """Return one row per day with occupancy, rooms sold, ADR and revenue."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start, periods=days, freq="D")
    t = np.arange(days)

    # Weekly pattern: Friday and Saturday are busiest, Sunday-Wednesday quieter.
    weekly = np.array([-0.03, -0.05, -0.04, 0.00, 0.06, 0.10, -0.02])[dates.dayofweek]
    # Yearly season: peak in summer.
    yearly = 0.10 * np.sin(2 * np.pi * (dates.dayofyear - 105) / 365.25)
    # Slow upward trend over the period.
    trend = 0.04 * t / days
    # Random local events (conferences, concerts) that lift demand for 1-3 days.
    events = np.zeros(days)
    for start_idx in rng.choice(days - 3, size=days // 25, replace=False):
        length = int(rng.integers(1, 4))
        events[start_idx : start_idx + length] += rng.uniform(0.06, 0.15)
    noise = rng.normal(0, 0.03, days)

    occupancy = np.clip(0.62 + weekly + yearly + trend + events + noise, 0.15, 0.99)
    rooms_sold = np.round(occupancy * rooms).astype(int)
    occupancy_rate = rooms_sold / rooms

    # Average daily rate (ADR) rises with occupancy.
    adr = 120 + 90 * (occupancy_rate - 0.6) + rng.normal(0, 4, days)
    revenue = rooms_sold * adr

    return pd.DataFrame(
        {
            "date": dates,
            "rooms_available": rooms,
            "rooms_sold": rooms_sold,
            "occupancy_rate": occupancy_rate,
            "adr": adr.round(2),
            "revenue": revenue.round(2),
            "is_synthetic": True,
        }
    )
