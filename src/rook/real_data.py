"""Real hotel demand data: the public "Hotel booking demand" dataset.

Source: Antonio, Almeida and Nunes (2019), "Hotel booking demand datasets", Data in Brief 22, 41-49.
License: CC BY 4.0. Two hotels in Portugal (a city hotel and a resort), bookings arriving 2015-07-01 to 2017-08-31.
Mirror used here: the TidyTuesday copy (rfordatascience/tidytuesday, 2020-02-11).

The dataset has NO room counts or capacity, so true occupancy cannot be computed. This module builds a
*relative occupancy* proxy instead:
    rooms_in_house(day) = number of non-cancelled bookings whose stay covers that night
    occupancy_rate      = rooms_in_house / the busiest day in the same hotel
It measures how busy a day is compared with that hotel's busiest day, not the share of rooms filled.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import pandas as pd

URL = "https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-02-11/hotels.csv"
MONTHS = {m: i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"], 1)}
CACHE = Path(__file__).resolve().parents[2] / "data" / "raw" / "hotels.csv"
DERIVED = Path(__file__).resolve().parents[2] / "data" / "derived" / "real_daily_in_house.csv"
HOTELS = ("City Hotel", "Resort Hotel")


def download(path: Path = CACHE) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, path)
    return path


def daily_in_house(raw: pd.DataFrame) -> pd.DataFrame:
    """Expand each non-cancelled booking into the nights it covers, then count per hotel and date."""
    b = raw[raw["is_canceled"] == 0].copy()
    b["arrival"] = pd.to_datetime(
        dict(year=b["arrival_date_year"], month=b["arrival_date_month"].map(MONTHS), day=b["arrival_date_day_of_month"]))
    b["nights"] = b["stays_in_weekend_nights"] + b["stays_in_week_nights"]
    b = b[b["nights"] > 0]
    rep = b.loc[b.index.repeat(b["nights"])]
    offset = rep.groupby(level=0).cumcount()
    rep = rep.assign(date=rep["arrival"] + pd.to_timedelta(offset, unit="D"))
    out = rep.groupby(["hotel", "date"]).size().rename("rooms_in_house").reset_index()
    return out


def build_derived(raw_path: Path | None = None) -> pd.DataFrame:
    raw = pd.read_csv(download(raw_path or CACHE), usecols=[
        "hotel", "is_canceled", "arrival_date_year", "arrival_date_month", "arrival_date_day_of_month",
        "stays_in_weekend_nights", "stays_in_week_nights"])
    df = daily_in_house(raw)
    DERIVED.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DERIVED, index=False)
    return df


def load_real_hotel(hotel: str = "City Hotel", use_download: bool = False) -> pd.DataFrame:
    """Daily relative-occupancy series for one hotel (frame with the same columns the models expect)."""
    if hotel not in HOTELS:
        raise ValueError(f"hotel must be one of {HOTELS}")
    if use_download or not DERIVED.exists():
        df = build_derived()
    else:
        df = pd.read_csv(DERIVED, parse_dates=["date"])
    h = df[df["hotel"] == hotel].sort_values("date")
    # Edges are unreliable: stays that began before the data starts, and the final weeks. Trim 14 days each side.
    h = h[(h["date"] >= h["date"].min() + pd.Timedelta(days=14)) & (h["date"] <= pd.Timestamp("2017-08-31"))]
    full = pd.DataFrame({"date": pd.date_range(h["date"].min(), h["date"].max())})
    h = full.merge(h[["date", "rooms_in_house"]], on="date", how="left").fillna({"rooms_in_house": 0})
    h["occupancy_rate"] = h["rooms_in_house"] / h["rooms_in_house"].max()
    h["is_synthetic"] = False
    return h.reset_index(drop=True)
