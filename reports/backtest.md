# Backtest report

Hourly data 2011-01-15 00:00:00 to 2012-12-31 23:00:00 (17,208 hours with full history). Day-ahead forecasts, monthly rolling origin.

## Model selection: January to June 2012

| Model | MAE | RMSE | WAPE | Bias |
|---|---|---|---|---|
| naive_yesterday | 73.2 | 122.8 | 0.341 | -0.7 |
| naive_last_week | 57.8 | 99.5 | 0.269 | -7.6 |
| ridge | 53.6 | 83.6 | 0.250 | -7.0 |
| gbm_ratio | 47.0 | 80.1 | 0.219 | +3.3 |
| gbm_ratio_with_weather | 40.4 | 63.1 | 0.188 | +20.1 |

Chosen (lowest MAE without future weather): **gbm_ratio**

## Held-out report: July to December 2012

| Model | MAE | RMSE | WAPE | 80% interval coverage |
|---|---|---|---|---|
| naive_last_week | 66.0 | 114.9 | 0.262 | - |
| gbm_ratio | 49.7 | 83.2 | 0.197 | 78.1% |
| gbm_ratio_with_weather | 38.5 | 60.8 | 0.153 | 73.9% |

gbm_ratio cuts MAE by 24.6% versus the same hour last week.
gbm_ratio_with_weather uses the weather that actually happened, so it is an upper bound, not a deployable model.
