# Rook Forecasting Lab

A small, runnable hotel occupancy forecasting project: generate data, build features, compare a benchmark with a machine-learning model, and explore the results in a Streamlit dashboard.

> **Two kinds of data are used, and each result says which.** The main experiment and the staffing what-if use *synthetic* data from a script (`src/rook/data.py`). A second experiment uses *real* hotel booking records (see "Real data" below). There are no customers or deployments, and this is a separate rebuild from scratch, not a production system.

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

## Real data

Source: the public *Hotel booking demand* dataset (Antonio, Almeida and Nunes, 2019, *Data in Brief* 22, 41-49; CC BY 4.0): bookings at a city hotel and a resort hotel in Portugal, arriving July 2015 to August 2017.

The dataset contains no room counts, so true occupancy cannot be computed. I use a **relative occupancy proxy**: non-cancelled bookings in house on a night, divided by the busiest night of that hotel. It measures how busy a day is compared with that hotel's peak, not the share of rooms filled.

Run `python scripts/run_real_evaluation.py` (downloads the data once; a small derived table is included in `data/derived/`). Last 90 days held out, 28-day-ahead forecasts, same features and models as above:

| Hotel | Model | MAE | RMSE |
|---|---|---|---|
| City Hotel | Same weekday last year (benchmark) | 0.0504 | 0.0820 |
| City Hotel | Gradient boosting | 0.0487 | 0.0573 |
| Resort Hotel | Same weekday last year (benchmark) | **0.0221** | **0.0313** |
| Resort Hotel | Gradient boosting | 0.0390 | 0.0441 |

What this says: on the city hotel, gradient boosting is about equal on average error and noticeably better on large misses (RMSE). **On the resort hotel the simple benchmark is clearly better.** With only about 26 months of data, roughly 11 months of it usable for training after the one-year lag, a flexible model has little to learn from, and I did not tune anything. I report this as it came out rather than choosing the setting that favours the model.

Caveats: two hotels, one split, one season in the test window (summer 2017), the proxy scale uses each hotel's overall busiest day (including the test period), and the ordinal weekday patterns of a resort differ from a city hotel.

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
src/rook/real_data.py  real booking data loader (proxy occupancy)
src/rook/features.py   28-day-ahead features
src/rook/models.py     benchmark and gradient boosting model
src/rook/evaluate.py   time-based train/test evaluation
src/rook/scenario.py   staffing what-if
app.py                 Streamlit dashboard
tests/                 tests
```

## Known limitations

- The main results are on synthetic data; the real-data experiment uses a relative-occupancy proxy from a public dataset, not true occupancy.
- One forecast horizon (28 days) and one train/test split; no cross-validation yet.
- Staffing what-if uses placeholder assumptions, runs on synthetic data only, and does not estimate real savings.
- No comparison against other forecasting methods (for example Prophet or SARIMA).

## Possible future work (not built)

- Rolling-origin cross-validation.
- Additional baselines and models.
- Prediction intervals.
