"""Forecasters: two naive baselines, a ridge regression, and gradient boosting.

The gradient-boosting model predicts demand *relative to the past week's level*
(ratio = demand / level) and multiplies back. Trees can't extend a trend past the
data they were trained on, and ridership grew strongly from 2011 to 2012. Modelling the
ratio lets the level carry the trend and the trees learn the daily and weekly shape.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from .data import CALENDAR, RATIO_LAGS, TARGET, WEATHER


class SeasonalNaive:
    """Same hour, ``lag`` hours ago (24 = yesterday, 168 = last week)."""

    def __init__(self, lag: int = 168):
        self.lag = lag
        self.name = f"naive_{'yesterday' if lag == 24 else 'last_week' if lag == 168 else lag}"

    def fit(self, train: pd.DataFrame) -> SeasonalNaive:
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return df[f"lag{self.lag}"].to_numpy(float)


class RidgeForecaster:
    """Linear model on one-hot calendar features plus raw lags."""

    name = "ridge"
    LAGS = ["lag24", "lag48", "lag168", "lag336", "level"]

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def _design(self, df: pd.DataFrame) -> pd.DataFrame:
        x = pd.get_dummies(df[CALENDAR + self.LAGS], columns=["hour", "day_of_week", "month"]).astype(float)
        return x.reindex(columns=self.columns_, fill_value=0.0) if hasattr(self, "columns_") else x

    def fit(self, train: pd.DataFrame) -> RidgeForecaster:
        x = self._design(train)
        self.columns_ = list(x.columns)
        self.model_ = Ridge(alpha=self.alpha).fit(x, train[TARGET])
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.clip(self.model_.predict(self._design(df)), 0, None)


class GBMForecaster:
    """Gradient boosting on the demand/level ratio, with optional 10th/90th percentile models."""

    def __init__(self, use_weather: bool = False, intervals: bool = False, max_iter: int = 500, seed: int = 0):
        self.use_weather, self.intervals, self.max_iter, self.seed = use_weather, intervals, max_iter, seed
        self.name = "gbm_ratio" + ("_with_weather" if use_weather else "")
        self.features = CALENDAR + RATIO_LAGS + (WEATHER if use_weather else [])

    def _model(self, **loss) -> HistGradientBoostingRegressor:
        return HistGradientBoostingRegressor(
            learning_rate=0.05, max_iter=self.max_iter, max_leaf_nodes=31, random_state=self.seed, **loss
        )

    def fit(self, train: pd.DataFrame) -> GBMForecaster:
        x = train[self.features]
        ratio = train[TARGET] / train["level"].clip(lower=1)
        self.point_ = self._model().fit(x, ratio)
        if self.intervals:
            self.low_ = self._model(loss="quantile", quantile=0.1).fit(x, ratio)
            self.high_ = self._model(loss="quantile", quantile=0.9).fit(x, ratio)
        return self

    def _scale(self, model, df: pd.DataFrame) -> np.ndarray:
        return np.clip(model.predict(df[self.features]) * df["level"].to_numpy(float), 0, None)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self._scale(self.point_, df)

    def predict_interval(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        if not self.intervals:
            raise ValueError("fit with intervals=True to get prediction intervals")
        low, high = self._scale(self.low_, df), self._scale(self.high_, df)
        return np.minimum(low, high), np.maximum(low, high)


def candidates() -> list:
    return [SeasonalNaive(24), SeasonalNaive(168), RidgeForecaster(), GBMForecaster(), GBMForecaster(use_weather=True)]
