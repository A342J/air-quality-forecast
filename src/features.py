"""Feature engineering for a 24-hours-ahead PM2.5 forecast.

At forecast time t we predict PM2.5 at t + 24h. Only information available at t is used:
- PM2.5 history: the value now, lags of 24h, 48h and 168h, and rolling means and std
- calendar features of the target hour: hour of day (cyclic), day of week, weekend, month
- weather at the target hour (in practice taken from a weather forecast)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HORIZON = 24


def build(df: pd.DataFrame, horizon: int = HORIZON) -> tuple[pd.DataFrame, pd.Series]:
    pm = df["pm2_5"]
    X = pd.DataFrame(index=df.index)
    X["pm_now"] = pm
    for lag in (1, 24, 48, 168):
        X[f"pm_lag_{lag}h"] = pm.shift(lag)
    for win in (6, 24, 168):
        X[f"pm_roll_mean_{win}h"] = pm.rolling(win).mean()
    X["pm_roll_std_24h"] = pm.rolling(24).std()
    X["pm_same_hour_last_week"] = pm.shift(168 - horizon)  # value at target hour one week before

    target_time = df.index + pd.Timedelta(hours=horizon)
    X["hour_sin"] = np.sin(2 * np.pi * target_time.hour / 24)
    X["hour_cos"] = np.cos(2 * np.pi * target_time.hour / 24)
    X["day_of_week"] = target_time.dayofweek
    X["is_weekend"] = (target_time.dayofweek >= 5).astype(int)
    X["month"] = target_time.month
    for col in ("temperature", "humidity", "wind_speed", "precipitation"):
        X[f"{col}_at_target"] = df[col].shift(-horizon)

    y = pm.shift(-horizon).rename("pm2_5_in_24h")
    data = X.join(y).dropna()
    return data.drop(columns=y.name), data[y.name]
