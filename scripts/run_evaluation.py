"""Generate the synthetic data, run the evaluation, and print the results."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rook.data import generate_synthetic_hotel_data  # noqa: E402
from rook.evaluate import run_evaluation  # noqa: E402

if __name__ == "__main__":
    df = generate_synthetic_hotel_data()
    df.to_csv(Path(__file__).resolve().parents[1] / "data" / "synthetic_hotel.csv", index=False)
    result = run_evaluation(df)
    print("Metrics on the last 180 days (lower is better; occupancy is 0-1):")
    print(result.metrics.round(4).to_string(index=False))
    print("\nFeature importance:")
    print(result.feature_importance.round(3).to_string())
