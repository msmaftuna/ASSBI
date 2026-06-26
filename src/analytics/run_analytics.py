"""Run all analytics over the stored events and emit a KPI summary."""
from __future__ import annotations

import json

import pandas as pd

from src.pipeline import config, store
from src.analytics import crowd_counting, tracking, anomaly, forecast


def compute_kpis(tracks: pd.DataFrame, anomalies: pd.DataFrame,
                 forecast_df: pd.DataFrame) -> dict:
    em = store.read_table("events_minute")
    fc = forecast_df[forecast_df["kind"] == "forecast"]["people_count"]
    kpis = {
        "current_people": int(em["people_count"].iloc[-1]) if not em.empty else 0,
        "peak_people": int(em["people_count"].max()) if not em.empty else 0,
        "avg_people": round(float(em["people_count"].mean()), 1) if not em.empty else 0,
        "total_unique_visitors": int(tracks["track_id"].nunique()) if not tracks.empty else 0,
        "avg_dwell_s": round(float(tracks[tracks["cls"] == "person"]["dwell_s"].mean()), 1)
        if not tracks.empty and (tracks["cls"] == "person").any() else 0.0,
        "anomaly_count": int(len(anomalies)),
        "forecast_peak_next_30min": round(float(fc.max()), 1) if not fc.empty else 0.0,
    }
    return kpis


def run() -> dict:
    crowd_counting.run()
    tracks = tracking.run()
    anomalies = anomaly.run()
    fc = forecast.run()
    kpis = compute_kpis(tracks, anomalies, fc)

    kpi_df = pd.DataFrame([{"metric": k, "value": v} for k, v in kpis.items()])
    store.save("kpis", kpi_df)
    (config.OUTPUT_DIR / "kpis.json").write_text(json.dumps(kpis, indent=2))
    return kpis


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
