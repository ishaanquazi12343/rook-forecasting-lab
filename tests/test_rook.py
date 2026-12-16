import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rook.data import generate_synthetic_hotel_data  # noqa: E402
from rook.evaluate import run_evaluation  # noqa: E402
from rook.features import FEATURE_COLUMNS, HORIZON, build_features  # noqa: E402
from rook.scenario import staffing_comparison  # noqa: E402


def test_data_is_synthetic_and_valid():
    df = generate_synthetic_hotel_data()
    assert len(df) == 1095
    assert df["is_synthetic"].all()
    assert df["occupancy_rate"].between(0, 1).all()
    assert df["date"].is_monotonic_increasing


def test_data_is_reproducible():
    a = generate_synthetic_hotel_data(seed=1)
    b = generate_synthetic_hotel_data(seed=1)
    pd.testing.assert_frame_equal(a, b)


def test_features_do_not_use_the_future():
    """Changing occupancy on day T must not change day T's own features."""
    df = generate_synthetic_hotel_data()
    base = build_features(df)
    changed = df.copy()
    t = 800
    changed.loc[t, "occupancy_rate"] = 0.99
    new = build_features(changed)
    # Features on day t and the next HORIZON-1 days must be unchanged.
    for col in FEATURE_COLUMNS:
        left = base.loc[t : t + HORIZON - 1, col].to_numpy()
        right = new.loc[t : t + HORIZON - 1, col].to_numpy()
        assert np.allclose(left, right, equal_nan=True), col


def test_evaluation_returns_both_models():
    result = run_evaluation(generate_synthetic_hotel_data())
    assert set(result.metrics["model"]) == {"seasonal_naive", "gradient_boosting"}
    assert (result.metrics["MAE"] > 0).all()
    assert len(result.predictions) == 180


def test_staffing_comparison_perfect_forecast_has_no_gap():
    preds = pd.DataFrame({"actual": [0.5, 0.7, 0.9], "model": [0.5, 0.7, 0.9]})
    out = staffing_comparison(preds, "model").set_index("plan")
    assert out.loc["forecast plan", "absolute_gap_hours"] == 0
    assert out.loc["flat plan", "absolute_gap_hours"] > 0
