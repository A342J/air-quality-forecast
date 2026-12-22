"""Train and evaluate 24h-ahead PM2.5 forecasting models.

    python src/train.py           # simulated data (offline, reproducible)
    python src/train.py --live    # real Delhi data from Open-Meteo

Method:
- Time-based split: the final 60 days are a hold-out test set that is never used in training.
- 5-fold TimeSeriesSplit cross-validation on the training period (no shuffling, no leakage).
- Two baselines (persistence and seasonal naive) against Ridge regression and gradient boosting.
- Metrics: MAE, RMSE, R² and the share of test hours whose AQI band is predicted correctly.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as data_mod  # noqa: E402
import features  # noqa: E402

RESULTS = Path(__file__).resolve().parent.parent / "results"
# US EPA PM2.5 (24h) breakpoints, used here to group hourly values into bands.
BANDS = [0, 9.0, 35.4, 55.4, 125.4, 225.4, np.inf]


def band(values) -> np.ndarray:
    return np.digitize(values, BANDS[1:-1])


def metrics(y_true, y_pred) -> dict:
    return {"MAE": round(mean_absolute_error(y_true, y_pred), 2),
            "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 2),
            "R2": round(r2_score(y_true, y_pred), 3),
            "AQI_band_accuracy_pct": round(100 * float(np.mean(band(y_true) == band(y_pred))), 1)}


def models() -> dict:
    return {
        "Ridge regression": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "Gradient boosting": HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05,
                                                           max_leaf_nodes=31, random_state=0),
    }


def main(live: bool = False) -> dict:
    RESULTS.mkdir(exist_ok=True)
    df = data_mod.fetch_live() if live else data_mod.simulate()
    X, y = features.build(df)
    split = X.index.max() - pd.Timedelta(days=60)
    X_train, y_train, X_test, y_test = X[X.index <= split], y[y.index <= split], X[X.index > split], y[y.index > split]
    print(f"Rows: train {len(X_train):,} · test {len(X_test):,} · features {X.shape[1]}")

    # Cross-validation on the training period only.
    cv = {}
    for name, model in models().items():
        maes = []
        for tr, va in TimeSeriesSplit(n_splits=5).split(X_train):
            model.fit(X_train.iloc[tr], y_train.iloc[tr])
            maes.append(mean_absolute_error(y_train.iloc[va], model.predict(X_train.iloc[va])))
        cv[name] = {"cv_MAE_mean": round(float(np.mean(maes)), 2), "cv_MAE_std": round(float(np.std(maes)), 2)}
        print(f"CV {name}: MAE {cv[name]['cv_MAE_mean']} ± {cv[name]['cv_MAE_std']}")

    # Final fit on the full training period, evaluated on the hold-out.
    results = {
        "Persistence baseline (value now)": metrics(y_test, X_test["pm_now"]),
        "Seasonal naive (same hour last week)": metrics(y_test, X_test["pm_same_hour_last_week"]),
    }
    preds = {}
    for name, model in models().items():
        model.fit(X_train, y_train)
        preds[name] = model.predict(X_test)
        results[name] = {**metrics(y_test, preds[name]), **cv[name]}
    best = min((n for n in models()), key=lambda n: results[n]["MAE"])
    base = results["Persistence baseline (value now)"]["MAE"]
    improvement = round(100 * (base - results[best]["MAE"]) / base, 1)
    print(json.dumps(results, indent=2))
    print(f"Best model: {best}, MAE {improvement}% lower than the persistence baseline")

    # Charts: forecast vs actual (last 14 days) and permutation feature importance.
    last = y_test.index > y_test.index.max() - pd.Timedelta(days=14)
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(y_test.index[last], y_test[last], label="Actual", color="#222", linewidth=1.2)
    ax.plot(y_test.index[last], preds[best][last], label=f"{best} forecast", color="#d9622b", linewidth=1.2)
    ax.plot(y_test.index[last], X_test["pm_now"][last], label="Persistence baseline", color="#999", linewidth=0.8, linestyle="--")
    ax.set_ylabel("PM2.5 (µg/m³)")
    ax.set_title("24-hours-ahead PM2.5 forecast vs actual (last 14 days of the hold-out)")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(RESULTS / "forecast_vs_actual.png", dpi=120)
    plt.close(fig)

    best_model = models()[best].fit(X_train, y_train)
    sample = X_test.sample(min(1500, len(X_test)), random_state=0)
    imp = permutation_importance(best_model, sample, y_test.loc[sample.index], n_repeats=5, random_state=0,
                                 scoring="neg_mean_absolute_error")
    order = np.argsort(imp.importances_mean)[-10:]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(sample.columns[order], imp.importances_mean[order], color="#3b6ea5")
    ax.set_xlabel("Increase in MAE when the feature is shuffled")
    ax.set_title(f"Top 10 features ({best})")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(RESULTS / "feature_importance.png", dpi=120)
    plt.close(fig)

    summary = {"data": "live Open-Meteo (Delhi)" if live else "simulated", "rows_train": len(X_train),
               "rows_test": len(X_test), "best_model": best, "mae_improvement_vs_persistence_pct": improvement,
               "results": results}
    (RESULTS / "metrics.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--live", action="store_true", help="download real data from Open-Meteo")
    main(p.parse_args().live)
