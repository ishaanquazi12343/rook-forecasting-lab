# Rook Forecasting Lab

A small, runnable hotel occupancy forecasting project: generate data, build features, compare a benchmark with a machine-learning model, and explore the results in a Streamlit dashboard.

> **All data is synthetic.** It comes from a script in `src/rook/data.py` (weekly pattern, yearly season, random events and noise). It is not from any real hotel, there are no customers or deployments, and the results below say nothing about real-world performance. This is a separate rebuild from scratch, not a production system.

## The problem

Hotels schedule staff and plan costs before they know how full they will be. This project asks: **can we forecast daily occupancy 28 days ahead better than a simple "same weekday last year" rule?**

## What it does

- Generates 3 years of daily synthetic hotel data (occupancy, rooms sold, ADR, revenue).
- Builds features that use only information known 28 days before the target day (no future leakage; covered by a test).
- Compares two models on a held-out final 180 days:
  - **Benchmark:** occupancy on the same weekday one year earlier.
  - **Gradient boosting** (scikit-learn).
- Shows history, forecast vs actual, error metrics and feature importance in a dashboard.
- Includes a transparent staffing what-if with adjustable, illustrative assumptions.

## Results (synthetic data, seed 42)

Run `python scripts/run_evaluation.py` to reproduce. Last 180 days, occupancy on a 0 to 1 scale:

| Model | MAE | RMSE |
|---|---|---|
| Same weekday last year (benchmark) | 0.0464 | 0.0629 |
| Gradient boosting | 0.0393 | 0.0519 |

On this generated data the gradient boosting model has lower error than the benchmark. Because the data was built from patterns the model can learn, this shows the pipeline works, not that it would beat other methods on real hotels.

## Install and run

```bash
git clone https://github.com/ishaanquazi12343/rook-forecasting-lab.git
cd rook-forecasting-lab
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python scripts/run_evaluation.py   # prints the metrics
streamlit run app.py               # opens the dashboard
pytest                             # runs the tests
```

## Project layout

```
src/rook/data.py       synthetic data generator
src/rook/features.py   28-day-ahead features
src/rook/models.py     benchmark and gradient boosting model
src/rook/evaluate.py   time-based train/test evaluation
src/rook/scenario.py   staffing what-if
app.py                 Streamlit dashboard
tests/                 tests
```

## Known limitations

- Synthetic data only; no real hotel data was used.
- One forecast horizon (28 days) and one train/test split; no cross-validation yet.
- Staffing what-if uses placeholder assumptions and does not estimate real savings.
- No comparison against other forecasting methods (for example Prophet or SARIMA).

## Possible future work (not built)

- Rolling-origin cross-validation.
- Additional baselines and models.
- Prediction intervals.
