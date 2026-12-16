"""Load the hourly bike-share data, make it a complete hourly series, and build features.

The raw file has 17,379 rows, but two years hold 17,544 hours. The smallest
count in the file is 1 and most missing hours fall between 2am and 5am, so the
file leaves out hours with zero rentals (plus two system shutdowns, one of them
Hurricane Sandy). Missing hours are therefore filled with 0 rentals and flagged.

Every feature here is known at the moment a day-ahead forecast is made, at the
end of day D for the 24 hours of day D+1. Lags are 24 hours or more, and the
weekly level ends 24 hours before the target hour. Weather is the exception: the
file holds the *observed* weather, which a real forecaster would not know. It is
kept apart in WEATHER so it can be switched on as a stated upper bound.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("BIKECAST_HOME", Path.cwd()))
DEFAULT_PATH = ROOT / "data" / "bike_hourly.csv"
TARGET = "cnt"

REQUIRED = ["dteday", "hr", "holiday", "workingday", "weathersit", "temp", "atemp", "hum", "windspeed", TARGET]
CALENDAR = ["hour", "day_of_week", "month", "holiday", "workingday"]
LAG_HOURS = (24, 48, 168, 336)
RATIO_LAGS = [f"ratio_lag{h}" for h in LAG_HOURS]
WEATHER = ["weathersit", "temp", "atemp", "hum", "windspeed"]


class DataError(ValueError):
    pass


def load(path: str | Path = DEFAULT_PATH) -> pd.DataFrame:
    raw = pd.read_csv(path)
    missing = [c for c in REQUIRED if c not in raw.columns]
    if missing:
        raise DataError(f"missing columns: {missing}")
    if (raw[TARGET] < 0).any():
        raise DataError("negative rental counts")
    ts = pd.to_datetime(raw["dteday"]) + pd.to_timedelta(raw["hr"], unit="h")
    if ts.duplicated().any():
        raise DataError(f"{int(ts.duplicated().sum())} duplicate hours")
    return raw.assign(ts=ts).set_index("ts").sort_index()


def complete_hours(raw: pd.DataFrame) -> pd.DataFrame:
    """Reindex to every hour; missing hours get 0 rentals, carried-forward weather and a flag."""
    full = pd.date_range(raw.index.min().normalize(), raw.index.max().normalize() + pd.Timedelta(hours=23), freq="h")
    df = raw.reindex(full)
    df["was_missing"] = df[TARGET].isna().astype(int)
    df[TARGET] = df[TARGET].fillna(0).astype(float)
    df[["holiday", "workingday", *WEATHER]] = df[["holiday", "workingday", *WEATHER]].ffill()
    return df[[TARGET, "was_missing", "holiday", "workingday", *WEATHER]]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    idx = out.index
    out["hour"] = idx.hour
    out["day_of_week"] = idx.day_of_week
    out["month"] = idx.month
    # Weekly level: mean demand over the 7 days that end 24 hours before the target hour.
    out["level"] = out[TARGET].shift(24).rolling(168).mean()
    for h in LAG_HOURS:
        out[f"lag{h}"] = out[TARGET].shift(h)
        out[f"ratio_lag{h}"] = out[f"lag{h}"] / out["level"].clip(lower=1)
    return out


def prepare(path: str | Path = DEFAULT_PATH) -> pd.DataFrame:
    """Complete hourly frame with features; rows without a full history are dropped."""
    df = add_features(complete_hours(load(path)))
    return df.dropna(subset=["level", *RATIO_LAGS])


def day(df: pd.DataFrame, date: str | pd.Timestamp) -> pd.DataFrame:
    start = pd.Timestamp(date).normalize()
    part = df.loc[start : start + pd.Timedelta(hours=23)]
    if len(part) != 24:
        raise KeyError(f"no complete history for {start.date()}")
    return part


def wape(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.abs(y - p).sum() / max(np.abs(y).sum(), 1e-9))
