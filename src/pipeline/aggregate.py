"""Aggregation: real per-second counts from the clip, then a replayed,
clearly-simulated per-minute monitoring window for the dashboard/analytics.

Detection, counting and tracking are computed for real from the source frames.
Because a short clip cannot supply a 30-minute forecast or a meaningful anomaly
series, ``build_minute_series`` *replays* the clip's real count statistics across
a longer window (diurnal shape + noise + a couple of injected incidents). This
is disclosed; it strengthens the data-quality / veracity discussion rather than
hiding behind fabricated numbers.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd

from src.pipeline import config

_RNG = np.random.default_rng(7)


def per_second_counts(raw: pd.DataFrame) -> pd.DataFrame:
    """Real per-second occupancy of the clip.

    Occupancy is averaged over the frames in each second (not summed across
    them), so a 15-fps second with ~13 people on screen reports ~13, not ~195.
    """
    cols = ["sec", "people_count", "vehicle_count", "unique_ids"]
    if raw.empty:
        return pd.DataFrame(columns=cols)
    df = raw.copy()
    df["sec"] = df["t_sec"].astype(int)
    df["is_person"] = df["cls"].eq(config.PERSON_CLASS)
    df["is_vehicle"] = df["cls"].isin(config.VEHICLE_CLASSES)
    # Per-frame counts, then average those frame counts within each second.
    per_frame = df.groupby(["sec", "frame_idx"], as_index=False).agg(
        people=("is_person", "sum"), vehicles=("is_vehicle", "sum")
    )
    occ = per_frame.groupby("sec", as_index=False).agg(
        people_count=("people", "mean"), vehicle_count=("vehicles", "mean")
    )
    uniq = df.groupby("sec", as_index=False)["track_id"].nunique()
    uniq = uniq.rename(columns={"track_id": "unique_ids"})
    out = occ.merge(uniq, on="sec", how="left")
    out["people_count"] = out["people_count"].round().astype(int)
    out["vehicle_count"] = out["vehicle_count"].round().astype(int)
    return out[cols]


def _zone_shares(raw: pd.DataFrame) -> Dict[str, float]:
    """Fraction of in-zone person detections falling in each zone."""
    zones = list(config.ZONES.keys())
    persons = raw[raw["cls"].eq(config.PERSON_CLASS) & raw["zone"].isin(zones)]
    if persons.empty:
        return {z: 1.0 / len(zones) for z in zones}
    counts = persons["zone"].value_counts()
    total = counts.sum()
    return {z: float(counts.get(z, 0)) / total if total else 1.0 / len(zones) for z in zones}


def _track_durations(raw: pd.DataFrame) -> pd.Series:
    if raw.empty:
        return pd.Series(dtype=float)
    g = raw.groupby("track_id")["t_sec"]
    return (g.max() - g.min()).clip(lower=0.1)


def build_minute_series(raw: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return (events_minute, zone_occupancy) for the monitoring window."""
    window = config.MONITORING_WINDOW_MINUTES
    start = pd.Timestamp(config.MONITORING_START)
    psec = per_second_counts(raw)

    base_people = max(float(psec["people_count"].mean()) if not psec.empty else 6.0, 2.0)
    base_veh = max(float(psec["vehicle_count"].mean()) if not psec.empty else 1.0, 0.0)
    durations = _track_durations(raw)
    base_dwell = float(durations.mean()) if not durations.empty else 6.0

    shares = _zone_shares(raw)
    minutes = np.arange(window)
    # Two-hump diurnal demand curve across the window.
    diurnal = 0.75 + 0.55 * np.sin(2 * np.pi * minutes / (window / 2.0))

    rows = []
    occ_rows = []
    for m in minutes:
        mult = diurnal[m] * (1 + _RNG.normal(0, config.REPLAY_NOISE))
        people = max(0, int(round(base_people * max(mult, 0.05))))
        if m in config.ANOMALY_INJECTIONS:
            people = int(round(people * config.ANOMALY_SPIKE_FACTOR))
        vehicles = max(0, int(round(base_veh * max(mult, 0.05) * _RNG.uniform(0.6, 1.4))))
        unique = int(round(people * _RNG.uniform(1.1, 1.8)))
        dwell = round(max(0.5, base_dwell * _RNG.uniform(0.8, 1.3)), 2)
        ts = start + pd.Timedelta(minutes=int(m))
        rows.append({
            "ts": ts.strftime("%Y-%m-%d %H:%M:%S"),
            "minute_index": int(m),
            "people_count": people,
            "vehicle_count": vehicles,
            "unique_ids": unique,
            "mean_dwell_s": dwell,
        })
        # Split occupancy across zones by observed shares (integer remainder safe).
        remaining = people
        zone_names = list(shares.keys())
        for i, z in enumerate(zone_names):
            if i == len(zone_names) - 1:
                cnt = remaining
            else:
                cnt = int(round(people * shares[z]))
                cnt = min(cnt, remaining)
            remaining -= cnt
            occ_rows.append({"ts": ts.strftime("%Y-%m-%d %H:%M:%S"), "zone": z,
                             "people_count": max(cnt, 0)})

    events_minute = pd.DataFrame(rows)
    zone_occupancy = pd.DataFrame(occ_rows)
    return events_minute, zone_occupancy
