"""Data for the forecast: hourly PM2.5 with weather drivers for one city.

By default it builds a realistic simulated series, where pollution is driven by traffic hours,
weekday or weekend, wind, rain and a winter build-up, so the project runs offline and
gives the same results every time. With --live it downloads one year of real data for
Delhi from the free Open-Meteo APIs instead.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LAT, LON = 28.6139, 77.2090  # Delhi


def simulate(start="2025-01-01", end="2026-12-15", seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, end, freq="h")
    n = len(idx)
    doy, hour, dow = idx.dayofyear.values, idx.hour.values, idx.dayofweek.values

    temp = 25 + 9 * np.sin((doy - 100) / 365 * 2 * np.pi) + 5 * np.sin((hour - 9) / 24 * 2 * np.pi) + rng.normal(0, 1.5, n)
    humidity = np.clip(60 - 1.2 * (temp - 25) + rng.normal(0, 8, n), 10, 100)
    # Wind follows a slow random walk around a seasonal mean.
    wind = np.empty(n)
    wind[0] = 8
    for i in range(1, n):
        mean = 9 + 3 * np.sin((doy[i] - 120) / 365 * 2 * np.pi)
        wind[i] = max(0.5, wind[i - 1] + 0.08 * (mean - wind[i - 1]) + rng.normal(0, 0.9))
    monsoon = ((doy > 180) & (doy < 270)).astype(float)
    rain = np.where(rng.random(n) < 0.03 + 0.15 * monsoon, rng.gamma(1.2, 2.0, n), 0.0)

    winter = 1 + 1.4 * np.clip(np.cos((doy - 5) / 365 * 2 * np.pi), 0, None) ** 2
    traffic = 1 + 0.35 * np.exp(-((hour - 9) ** 2) / 6) + 0.45 * np.exp(-((hour - 20) ** 2) / 8)
    weekday = np.where(dow < 5, 1.0, 0.85)

    pm = np.empty(n)
    pm[0] = 80
    for i in range(1, n):
        target = 45 * winter[i] * traffic[i] * weekday[i] * (10 / (wind[i] + 2)) ** 0.8
        washout = 1 - min(0.5, 0.06 * rain[i])
        pm[i] = max(3, (0.82 * pm[i - 1] + 0.18 * target) * washout + rng.normal(0, 4))

    return pd.DataFrame({"pm2_5": pm.round(1), "temperature": temp.round(1),
                         "humidity": humidity.round(0), "wind_speed": wind.round(1),
                         "precipitation": rain.round(1)}, index=pd.Index(idx, name="time"))


def fetch_live(start="2025-12-01", end="2026-11-30") -> pd.DataFrame:  # pragma: no cover - needs internet
    import requests
    w = requests.get("https://archive-api.open-meteo.com/v1/archive", timeout=60, params={
        "latitude": LAT, "longitude": LON, "start_date": start, "end_date": end, "timezone": "UTC",
        "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation"}).json()["hourly"]
    a = requests.get("https://air-quality-api.open-meteo.com/v1/air-quality", timeout=60, params={
        "latitude": LAT, "longitude": LON, "start_date": start, "end_date": end, "timezone": "UTC",
        "hourly": "pm2_5"}).json()["hourly"]
    df = pd.DataFrame({"time": pd.to_datetime(w["time"]), "temperature": w["temperature_2m"],
                       "humidity": w["relative_humidity_2m"], "wind_speed": w["wind_speed_10m"],
                       "precipitation": w["precipitation"]}).set_index("time")
    pm = pd.Series(a["pm2_5"], index=pd.to_datetime(a["time"]), name="pm2_5")
    return df.join(pm, how="inner").interpolate(limit=3).dropna()
