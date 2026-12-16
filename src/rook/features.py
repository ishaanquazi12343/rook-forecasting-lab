"""Feature building for a 28-day-ahead occupancy forecast.

Every feature for day T uses only information that would be known 28 days
earlier (calendar facts, and occupancy up to day T-28). That avoids leaking
the future into the model.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HORIZON = 28  # how many days ahead we forecast


def build_features(df: pd.DataFrame, horizon: int = HORIZON) -> pd.DataFrame:
    out = pd.DataFrame({"date": df["date"], "occupancy_rate": df["occupancy_rate"]})
    dow = df["date"].dt.dayofweek
    doy = df["date"].dt.dayofyear
    out["dow"] = dow
    out["is_weekend_night"] = dow.isin([4, 5]).astype(int)
    out["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    out["t"] = np.arange(len(df))
    occ = df["occupancy_rate"]
    out["lag_364"] = occ.shift(364)  # same weekday, one year earlier
    out[f"mean_28_lag{horizon}"] = occ.shift(horizon).rolling(28).mean()
    out[f"mean_7_lag{horizon}"] = occ.shift(horizon).rolling(7).mean()
    return out


FEATURE_COLUMNS = [
    "dow",
    "is_weekend_night",
    "doy_sin",
    "doy_cos",
    "t",
    "lag_364",
    f"mean_28_lag{HORIZON}",
    f"mean_7_lag{HORIZON}",
]
