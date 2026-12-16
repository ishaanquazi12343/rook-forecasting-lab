"""Forecasting models: a simple benchmark and one machine-learning model."""
from __future__ import annotations

import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

from .features import FEATURE_COLUMNS


def seasonal_naive_forecast(features: pd.DataFrame) -> pd.Series:
    """Benchmark: predict the occupancy seen on the same weekday one year ago."""
    return features["lag_364"]


def fit_gradient_boosting(train: pd.DataFrame, seed: int = 0) -> GradientBoostingRegressor:
    model = GradientBoostingRegressor(
        n_estimators=300, learning_rate=0.05, max_depth=3, random_state=seed
    )
    model.fit(train[FEATURE_COLUMNS], train["occupancy_rate"])
    return model
