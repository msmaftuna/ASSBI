"""Crowd counting: per-minute people-count time series + chart screenshot."""
from __future__ import annotations

import pandas as pd

from src.pipeline import config, store
from src.analytics import plotting


def run() -> pd.DataFrame:
    em = store.read_table("events_minute")
    em["ts"] = pd.to_datetime(em["ts"])
    # Mirror as the canonical crowd-count export referenced by the report.
    store.export_csv("crowd_counts", em)

    fig, ax = plotting.plt.subplots()
    ax.plot(em["ts"], em["people_count"], color="#1f77b4", lw=1.8, label="People")
    ax.plot(em["ts"], em["vehicle_count"], color="#ff7f0e", lw=1.2, alpha=0.7,
            label="Vehicles")
    ax.set_title("Crowd counting — per-minute occupancy (simulated monitoring window)")
    ax.set_xlabel("Time")
    ax.set_ylabel("Count")
    ax.legend(loc="upper right")
    plotting.save(fig, "02_crowd_count_timeseries.png")
    return em
