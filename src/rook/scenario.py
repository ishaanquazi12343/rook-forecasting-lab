"""A small, transparent staffing what-if.

This is an ILLUSTRATION of how forecasts could feed a planning decision. It
uses user-supplied assumptions (hours of housekeeping per occupied room and an
hourly wage) and synthetic data. It does not report real savings.
"""
from __future__ import annotations

import pandas as pd


def staffing_comparison(
    predictions: pd.DataFrame,
    model_column: str,
    rooms: int = 200,
    hours_per_room: float = 0.5,
    hourly_wage: float = 20.0,
) -> pd.DataFrame:
    """Compare two ways of scheduling hours against what was actually needed.

    - "forecast plan": schedule hours = forecast occupancy x rooms x hours_per_room
    - "flat plan": schedule the same hours every day (the average of the actual need)

    Needed hours = actual occupancy x rooms x hours_per_room.
    Gap hours = scheduled - needed (positive = overstaffed, negative = understaffed).
    """
    needed = predictions["actual"] * rooms * hours_per_room
    forecast_plan = predictions[model_column] * rooms * hours_per_room
    flat_plan = pd.Series(needed.mean(), index=needed.index)

    rows = []
    for name, plan in [("forecast plan", forecast_plan), ("flat plan", flat_plan)]:
        gap = plan - needed
        rows.append(
            {
                "plan": name,
                "overstaffed_hours": float(gap.clip(lower=0).sum()),
                "understaffed_hours": float((-gap).clip(lower=0).sum()),
                "absolute_gap_hours": float(gap.abs().sum()),
                "overstaffed_cost": float(gap.clip(lower=0).sum() * hourly_wage),
            }
        )
    return pd.DataFrame(rows)
