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


def test_real_data_expansion_counts_nights_and_skips_cancelled():
    from rook.real_data import daily_in_house

    raw = pd.DataFrame({
        "hotel": ["City Hotel"] * 3,
        "is_canceled": [0, 0, 1],
        "arrival_date_year": [2016] * 3, "arrival_date_month": ["March"] * 3, "arrival_date_day_of_month": [1, 2, 1],
        "stays_in_weekend_nights": [0, 0, 0], "stays_in_week_nights": [3, 1, 5],
    })
    out = daily_in_house(raw).set_index("date")["rooms_in_house"]
    # booking A covers Mar 1,2,3; booking B covers Mar 2; booking C was cancelled
    assert out[pd.Timestamp("2016-03-01")] == 1
    assert out[pd.Timestamp("2016-03-02")] == 2
    assert out[pd.Timestamp("2016-03-03")] == 1
    assert pd.Timestamp("2016-03-04") not in out.index


def test_real_data_series_is_valid():
    from rook.real_data import load_real_hotel

    df = load_real_hotel("City Hotel")
    assert not df["is_synthetic"].any()
    assert df["occupancy_rate"].between(0, 1).all() and df["occupancy_rate"].max() == 1
    assert df["date"].is_monotonic_increasing and df["date"].diff().dropna().eq(pd.Timedelta(days=1)).all()
