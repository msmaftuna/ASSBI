"""Object tracking: per-track entry/exit/dwell/zone summary from raw events."""
from __future__ import annotations

import pandas as pd

from src.pipeline import config, store
from src.analytics import plotting


def _dominant_zone(zones: pd.Series) -> str:
    z = zones.dropna()
    z = z[z != ""]
    if z.empty:
        return "outside"
    return z.mode().iloc[0]


def run() -> pd.DataFrame:
    raw = store.read_table("events_raw")
    start = pd.Timestamp(config.MONITORING_START)
    if raw.empty:
        tracks = pd.DataFrame(columns=["track_id", "cls", "entry_s", "exit_s",
                                       "dwell_s", "zone", "entry_ts", "exit_ts"])
        store.save("tracks", tracks)
        return tracks

    rows = []
    for tid, g in raw.groupby("track_id"):
        entry_s = float(g["t_sec"].min())
        exit_s = float(g["t_sec"].max())
        rows.append({
            "track_id": int(tid),
            "cls": g["cls"].mode().iloc[0],
            "entry_s": round(entry_s, 2),
            "exit_s": round(exit_s, 2),
            "dwell_s": round(max(exit_s - entry_s, 0.1), 2),
            "zone": _dominant_zone(g["zone"]),
            "entry_ts": (start + pd.Timedelta(seconds=entry_s)).strftime("%Y-%m-%d %H:%M:%S"),
            "exit_ts": (start + pd.Timedelta(seconds=exit_s)).strftime("%Y-%m-%d %H:%M:%S"),
        })
    tracks = pd.DataFrame(rows).sort_values("dwell_s", ascending=False)
    store.save("tracks", tracks)

    persons = tracks[tracks["cls"] == "person"]
    if not persons.empty:
        fig, ax = plotting.plt.subplots(figsize=(9, 5))
        ax.hist(persons["dwell_s"], bins=min(20, max(5, len(persons))),
                color="#2ca02c", alpha=0.85)
        ax.set_title("Object tracking — person dwell-time distribution")
        ax.set_xlabel("Dwell time (s)")
        ax.set_ylabel("Number of tracks")
        plotting.save(fig, "06_dwell_histogram.png")
    return tracks
