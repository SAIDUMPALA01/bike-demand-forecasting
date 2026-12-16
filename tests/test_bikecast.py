import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from bikecast import api
from bikecast.backtest import evaluate, folds, scores
from bikecast.data import DEFAULT_PATH, TARGET, DataError, add_features, complete_hours, day, load, prepare, wape
from bikecast.models import GBMForecaster, RidgeForecaster, SeasonalNaive


@pytest.fixture(scope="session")
def raw():
    return load()


@pytest.fixture(scope="session")
def df():
    return prepare()


# ------------------------------------------------------------------ data
def test_raw_file_shape_and_zero_hours_left_out(raw):
    assert len(raw) == 17379
    assert raw[TARGET].min() == 1  # hours with zero rentals are simply not in the file


def test_complete_hours_fills_missing_with_zero_and_flags(raw):
    full = complete_hours(raw)
    assert len(full) == 2 * 366 * 24 - 24  # 2011 (365 days) + 2012 (366 days)
    assert int(full["was_missing"].sum()) == 165
    assert (full.loc[full["was_missing"] == 1, TARGET] == 0).all()
    assert full[["temp", "holiday", "workingday"]].notna().all().all()


def test_load_rejects_bad_files(tmp_path):
    bad = pd.read_csv(DEFAULT_PATH).head(50)
    bad.drop(columns=["temp"]).to_csv(tmp_path / "a.csv", index=False)
    with pytest.raises(DataError, match="missing columns"):
        load(tmp_path / "a.csv")
    pd.concat([bad, bad.head(1)]).to_csv(tmp_path / "b.csv", index=False)
    with pytest.raises(DataError, match="duplicate"):
        load(tmp_path / "b.csv")


def test_features_use_only_the_past(raw):
    full = add_features(complete_hours(raw))
    t = pd.Timestamp("2012-06-15 17:00")
    i = full.index.get_loc(t)
    assert full["lag24"].iloc[i] == full[TARGET].iloc[i - 24]
    assert full["lag168"].iloc[i] == full[TARGET].iloc[i - 168]
    assert full["level"].iloc[i] == pytest.approx(full[TARGET].iloc[i - 191 : i - 23].mean())


def test_changing_the_future_does_not_change_todays_features(raw):
    base = add_features(complete_hours(raw))
    future_changed = complete_hours(raw)
    future_changed.loc["2012-06-16":, TARGET] = 9999  # everything after the forecast day
    changed = add_features(future_changed)
    day_ = slice("2012-06-15 00:00", "2012-06-15 23:00")
    cols = ["level", "lag24", "lag168", "ratio_lag24", "ratio_lag336"]
    pd.testing.assert_frame_equal(base.loc[day_, cols], changed.loc[day_, cols])


def test_day_returns_24_hours_or_raises(df):
    assert len(day(df, "2012-09-10")) == 24
    with pytest.raises(KeyError):
        day(df, "2013-01-05")


# ------------------------------------------------------------------ models and metrics
def test_metrics():
    y, p = np.array([10.0, 20.0, 30.0]), np.array([12.0, 18.0, 30.0])
    s = scores(y, p)
    assert s["mae"] == pytest.approx(4 / 3, abs=0.01) and s["bias"] == 0.0
    assert wape(y, p) == pytest.approx(4 / 60)


def test_seasonal_naive_is_the_lag(df):
    part = day(df, "2012-09-10")
    assert np.array_equal(SeasonalNaive(168).predict(part), part["lag168"].to_numpy(float))
    assert SeasonalNaive(24).name == "naive_yesterday"


def test_ridge_and_gbm_fit_and_predict(df):
    train, test = df[df.index < "2012-03-01"], day(df, "2012-03-05")
    for model in (RidgeForecaster(), GBMForecaster(max_iter=30)):
        p = model.fit(train).predict(test)
        assert p.shape == (24,) and (p >= 0).all()


def test_gbm_intervals(df):
    train, test = df[df.index < "2012-03-01"], day(df, "2012-03-05")
    model = GBMForecaster(intervals=True, max_iter=30).fit(train)
    low, high = model.predict_interval(test)
    assert (low <= high).all()
    with pytest.raises(ValueError):
        GBMForecaster(max_iter=30).fit(train).predict_interval(test)


def test_weather_is_opt_in(df):
    assert "temp" not in GBMForecaster().features
    assert "temp" in GBMForecaster(use_weather=True).features


# ------------------------------------------------------------------ backtest
def test_folds_train_strictly_before_test(df):
    for _, train, test in folds(df, ["2012-03", "2012-10"]):
        assert train.index.max() < test.index.min()
        assert test.index.min().day == 1 and len(test) in (24 * 30, 24 * 31)


def test_evaluate_one_month_with_intervals(df):
    result, frame = evaluate(df, lambda: GBMForecaster(intervals=True, max_iter=300), ["2012-09"])
    assert len(frame) == 24 * 30
    assert {"mae", "rmse", "wape", "bias", "interval_80_coverage"} <= set(result)
    naive, _ = evaluate(df, lambda: SeasonalNaive(168), ["2012-09"])
    assert result["mae"] < naive["mae"]


# ------------------------------------------------------------------ API
@pytest.fixture(scope="module")
def client():
    api.STATE.clear()
    api.load(max_iter=40)
    with TestClient(api.app) as c:
        yield c
    api.STATE.clear()


def test_api_health(client):
    assert client.get("/health").json() == {"status": "ok", "trained_before": "2012-07-01"}


def test_api_forecast_held_out_day(client):
    body = client.get("/forecast/2012-09-10").json()
    assert body["date"] == "2012-09-10" and len(body["hours"]) == 24
    assert all(h["low_80"] <= h["high_80"] for h in body["hours"])
    assert body["day_total"]["actual"] == sum(h["actual"] for h in body["hours"])
    rush, night = body["hours"][17], body["hours"][3]
    assert rush["forecast"] > night["forecast"]


@pytest.mark.parametrize(("date", "status"), [("2012-03-01", 422), ("2013-01-05", 404), ("not-a-date", 422)])
def test_api_rejects_training_period_unknown_and_bad_dates(client, date, status):
    assert client.get(f"/forecast/{date}").status_code == status
