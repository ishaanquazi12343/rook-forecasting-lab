"""Evaluate the benchmark and gradient boosting on REAL hotel booking data (relative-occupancy proxy)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rook.evaluate import run_evaluation  # noqa: E402
from rook.real_data import HOTELS, load_real_hotel  # noqa: E402

TEST_DAYS = 90
results = {}
for hotel in HOTELS:
    df = load_real_hotel(hotel, use_download="--refresh" in sys.argv)
    res = run_evaluation(df, test_days=TEST_DAYS)
    results[hotel] = {"days": len(df), "start": str(df["date"].min().date()), "end": str(df["date"].max().date()),
                      "metrics": res.metrics.round(4).to_dict("records"),
                      "top_features": res.feature_importance.head(3).round(3).to_dict()}
    print(f"\n{hotel}: {len(df)} days {df['date'].min().date()} to {df['date'].max().date()}, last {TEST_DAYS} days held out")
    print(res.metrics.round(4).to_string(index=False))
    print(res.feature_importance.head(3).round(3).to_string())
Path("results").mkdir(exist_ok=True)
Path("results/real_data_results.json").write_text(json.dumps(results, indent=1))
