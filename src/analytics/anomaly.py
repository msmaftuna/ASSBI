"""Anomaly detection: rolling mean +/- sigma on the per-minute people count."""
from __future__ import annotations

import pandas as pd

from src.pipeline import config, store
from src.analytics import plotting


def run() -> pd.DataFrame:
    em = store.read_table("events_minute")
    em["ts"] = pd.to_datetime(em["ts"])
    s = em["people_count"].astype(float)

    w = config.ANOMALY_ROLLING_WINDOW
    roll_mean = s.rolling(w, min_periods=max(2, w // 2)).mean()
    roll_std = s.rolling(w, min_periods=max(2, w // 2)).std().fillna(0)
    upper = roll_mean + config.ANOMALY_SIGMA * roll_std
    lower = (roll_mean - config.ANOMALY_SIGMA * roll_std).clip(lower=0)

    em["rolling_mean"] = roll_mean.round(2)
    em["upper"] = upper.round(2)
    em["lower"] = lower.round(2)
    em["is_anomaly"] = (s > upper) | (s < lower)
    em["reason"] = ""
    em.loc[s > upper, "reason"] = "Surge above expected band (possible crowding incident)"
    em.loc[s < lower, "reason"] = "Drop below expected band (possible camera/feed issue)"

    anomalies = em[em["is_anomaly"]][
        ["ts", "people_count", "rolling_mean", "upper", "lower", "reason"]
    ].copy()
    anomalies["ts"] = anomalies["ts"].dt.strftime("%Y-%m-%d %H:%M:%S")
    store.save("anomalies", anomalies)

    fig, ax = plotting.plt.subplots()
    ax.plot(em["ts"], s, color="#1f77b4", lw=1.6, label="People")
    ax.plot(em["ts"], roll_mean, color="#555", lw=1.0, ls="--", label="Rolling mean")
    ax.fill_between(em["ts"], lower, upper, color="#1f77b4", alpha=0.12,
                    label=f"+/-{config.ANOMALY_SIGMA:g} sigma band")
    flagged = em[em["is_anomaly"]]
    ax.scatter(flagged["ts"], flagged["people_count"], color="#d62728", s=55,
               zorder=5, label="Anomaly")
    ax.set_title("Anomaly detection — rolling mean +/- sigma on people count")
    ax.set_xlabel("Time")
    ax.set_ylabel("People")
    ax.legend(loc="upper right")
    plotting.save(fig, "03_anomaly_alert.png")
    return anomalies
