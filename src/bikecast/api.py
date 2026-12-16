"""FastAPI service that replays day-ahead forecasts over the held-out half of 2012.

At start-up it trains the chosen model (with 80% intervals) on every hour before
1 July 2012. ``GET /forecast/{date}`` then returns the 24 hourly forecasts for any
date from 1 July to 31 December 2012, next to what actually happened. That makes
the service easy to check by hand without any data from the future.

    uvicorn bikecast.api:app        (or: bikecast serve)
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import date as Date

import pandas as pd
from fastapi import FastAPI, HTTPException

from .data import TARGET, day, prepare
from .models import GBMForecaster

CUTOFF = pd.Timestamp("2012-07-01")
STATE: dict = {}


def load(max_iter: int = 500) -> None:
    df = prepare()
    model = GBMForecaster(intervals=True, max_iter=max_iter).fit(df[df.index < CUTOFF])
    STATE.update(df=df, model=model)


@asynccontextmanager
async def lifespan(_: FastAPI):
    if "model" not in STATE:
        load()
    yield


app = FastAPI(title="Bike demand forecast API", version="1.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {"status": "ok" if "model" in STATE else "loading", "trained_before": str(CUTOFF.date())}


@app.get("/forecast/{date}")
def forecast(date: Date) -> dict:
    ts = pd.Timestamp(date)
    if ts < CUTOFF:
        raise HTTPException(422, f"choose a date on or after {CUTOFF.date()}: earlier days were used for training")
    try:
        part = day(STATE["df"], ts)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    model = STATE["model"]
    point = model.predict(part)
    low, high = model.predict_interval(part)
    hours = [
        {
            "hour": int(h),
            "forecast": round(float(p), 1),
            "low_80": round(float(lo), 1),
            "high_80": round(float(hi), 1),
            "actual": int(a),
        }
        for h, p, lo, hi, a in zip(part.index.hour, point, low, high, part[TARGET], strict=True)
    ]
    total_f, total_a = float(point.sum()), float(part[TARGET].sum())
    return {
        "date": str(ts.date()),
        "model": model.name,
        "day_total": {"forecast": round(total_f), "actual": round(total_a)},
        "hours": hours,
    }
