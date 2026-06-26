"""Predictive analytics: Holt-Winters 30-minute forecast of people count."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from src.pipeline import config, store
from src.analytics import plotting


def run() -> pd.DataFrame:
    em = store.read_table("events_minute")
    em["ts"] = pd.to_datetime(em["ts"])
    y = em["people_count"].astype(float).reset_index(drop=True)
    horizon = config.FORECAST_HORIZON_MIN

    fitted_vals = None
    try:
        from statsmodels.tsa.holtwinters import ExponentialSmoothing

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = ExponentialSmoothing(
                y, trend="add", seasonal="add",
                seasonal_periods=config.FORECAST_SEASONAL_PERIODS,
                initialization_method="estimated",
            ).fit()
        fc = np.asarray(model.forecast(horizon)).clip(min=0)
        fitted_vals = np.asarray(model.fittedvalues)
        resid_std = float(np.std(y.values - fitted_vals))
    except Exception:
        # Fallback: last-value + recent-trend naive forecast.
        recent = y.tail(config.FORECAST_SEASONAL_PERIODS)
        level = float(recent.mean())
        fc = np.clip(np.full(horizon, level), 0, None)
        resid_std = float(y.std())

    last_ts = em["ts"].iloc[-1]
    fc_ts = [last_ts + pd.Timedelta(minutes=i + 1) for i in range(horizon)]

    hist = pd.DataFrame({
        "ts": em["ts"].dt.strftime("%Y-%m-%d %H:%M:%S"),
        "kind": "history",
        "people_count": y.round(1),
        "lower": np.nan,
        "upper": np.nan,
    })
    band = 1.96 * resid_std
    fut = pd.DataFrame({
        "ts": [t.strftime("%Y-%m-%d %H:%M:%S") for t in fc_ts],
        "kind": "forecast",
        "people_count": np.round(fc, 1),
        "lower": np.round(np.clip(fc - band, 0, None), 1),
        "upper": np.round(fc + band, 1),
    })
    out = pd.concat([hist, fut], ignore_index=True)
    store.save("forecast", out)

    fig, ax = plotting.plt.subplots()
    ax.plot(em["ts"], y, color="#1f77b4", lw=1.6, label="History")
    ax.plot(fc_ts, fc, color="#d62728", lw=2.0, label=f"{horizon}-min forecast")
    ax.fill_between(fc_ts, np.clip(fc - band, 0, None), fc + band,
                    color="#d62728", alpha=0.15, label="95% interval")
    ax.set_title("Predictive analytics — Holt-Winters 30-minute forecast")
    ax.set_xlabel("Time")
    ax.set_ylabel("People")
    ax.legend(loc="upper left")
    plotting.save(fig, "07_forecast.png")
    return out
