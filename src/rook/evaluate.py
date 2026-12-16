"""Time-based train/test evaluation."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .features import FEATURE_COLUMNS, build_features
from .models import fit_gradient_boosting, seasonal_naive_forecast

TEST_DAYS = 180


@dataclass
class EvaluationResult:
    predictions: pd.DataFrame  # date, actual, seasonal_naive, gradient_boosting
    metrics: pd.DataFrame  # model, MAE, RMSE
    feature_importance: pd.Series


def mae(actual: pd.Series, pred: pd.Series) -> float:
    return float(np.mean(np.abs(actual - pred)))


def rmse(actual: pd.Series, pred: pd.Series) -> float:
    return float(np.sqrt(np.mean((actual - pred) ** 2)))


def run_evaluation(df: pd.DataFrame, test_days: int = TEST_DAYS) -> EvaluationResult:
    feats = build_features(df).dropna().reset_index(drop=True)
    train, test = feats.iloc[:-test_days], feats.iloc[-test_days:]

    model = fit_gradient_boosting(train)
    preds = pd.DataFrame(
        {
            "date": test["date"].values,
            "actual": test["occupancy_rate"].values,
            "seasonal_naive": seasonal_naive_forecast(test).values,
            "gradient_boosting": model.predict(test[FEATURE_COLUMNS]),
        }
    )
    rows = []
    for name in ["seasonal_naive", "gradient_boosting"]:
        rows.append(
            {"model": name, "MAE": mae(preds["actual"], preds[name]), "RMSE": rmse(preds["actual"], preds[name])}
        )
    importance = pd.Series(model.feature_importances_, index=FEATURE_COLUMNS).sort_values(ascending=False)
    return EvaluationResult(preds, pd.DataFrame(rows), importance)
