"""Checks that the features do not leak the future into the model."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import data  # noqa: E402
import features  # noqa: E402


def test_target_is_pm_24h_later():
    df = data.simulate("2026-01-01", "2026-02-15")
    X, y = features.build(df)
    t = X.index[100]
    assert y.loc[t] == df.loc[t + pd.Timedelta(hours=24), "pm2_5"]


def test_pm_features_use_only_past_values():
    df = data.simulate("2026-01-01", "2026-02-15")
    X, _ = features.build(df)
    t = X.index[200]
    assert X.loc[t, "pm_now"] == df.loc[t, "pm2_5"]
    assert X.loc[t, "pm_lag_24h"] == df.loc[t - pd.Timedelta(hours=24), "pm2_5"]
    expected = df["pm2_5"].loc[t - pd.Timedelta(hours=167):t].mean()
    assert abs(X.loc[t, "pm_roll_mean_168h"] - expected) < 1e-9


def test_no_missing_values_after_build():
    X, y = features.build(data.simulate("2026-01-01", "2026-02-15"))
    assert not X.isna().any().any() and not y.isna().any()
