# Air Quality Forecast (PM2.5, 24 hours ahead)

A **data science** project that forecasts hourly PM2.5 air pollution **24 hours ahead** from pollution history, calendar patterns and the weather forecast. It compares machine-learning models against honest baselines, using time-series cross-validation and a hold-out period the models never see during training.

**Skills shown:** time-series feature engineering, leakage-free validation (`TimeSeriesSplit`), baselines, Ridge regression, gradient boosting, evaluation metrics, permutation feature importance, visualisation, and unit tests for data leakage.

## Results (hold-out: final 60 days, 1,440 hours)

| Model | MAE | RMSE | R² | AQI band correct |
|---|---|---|---|---|
| Persistence baseline (value now) | 18.26 | 24.90 | 0.45 | 62.9% |
| Seasonal naive (same hour last week) | 22.32 | 31.13 | 0.14 | 57.3% |
| Ridge regression | 11.72 | 16.50 | 0.76 | 74.8% |
| **Gradient boosting** | **11.01** | **15.51** | **0.79** | **80.6%** |

Gradient boosting cuts the forecast error (MAE) by **about 40%** against the persistence baseline and puts 4 out of 5 hours in the correct air-quality band. In cross-validation it is also much more stable (MAE 10.5 ± 3.5) than Ridge (21.3 ± 19.0). The linear model struggles when a fold's training window misses part of the seasonal cycle.

![Forecast vs actual](results/forecast_vs_actual.png)

The **weekly average pollution level** and the **forecast wind speed** drive the forecast most. That fits how pollution behaves: it builds up over days, and wind disperses it.

![Feature importance](results/feature_importance.png)

## Method

1. **Data:** hourly PM2.5, temperature, humidity, wind and rain for Delhi.
2. **Features** (`src/features.py`), using only what is known at forecast time:
   - PM2.5 now, its 1, 24, 48 and 168-hour lags, and rolling 6h, 24h and 168h means plus a rolling std
   - the value at the same hour last week
   - target-hour calendar features (cyclic hour, day of week, weekend, month)
   - weather at the target hour, which a weather forecast provides in practice
3. **Validation:** the last 60 days are held out. 5-fold `TimeSeriesSplit` runs on the training period, with no shuffling, so the models never train on the future.
4. **Models:** two naive baselines, a scaled Ridge regression and `HistGradientBoostingRegressor`.
5. **Metrics:** MAE, RMSE, R², and how often the predicted value lands in the correct US EPA PM2.5 band.
6. **Tests** (`tests/test_features.py`) check that the target really is 24 hours ahead and that no feature looks into the future.

## Run it

```bash
pip install -r requirements.txt
python src/train.py          # simulated data: offline and reproducible (results above)
python src/train.py --live   # real data for Delhi from the free Open-Meteo APIs
pytest -q
```

## Data note

By default the project uses a **simulated** hourly series (`src/data.py`) that builds in realistic drivers: rush-hour traffic, weekends, winter build-up, wind dispersion and rain washout. This makes results reproducible without internet access. Use `--live` to train on real observations from [Open-Meteo](https://open-meteo.com/). Results on real data will differ from the table above.
