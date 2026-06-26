"""SQLite persistence layer.

Tables (all consumed by Power BI via the SQLite ODBC connector, or via the
mirrored CSV exports in ``data/outputs/``):

* ``events_raw``      - one row per detected object per frame (structured facts)
* ``events_minute``   - per-minute crowd-count time series for the window
* ``zone_occupancy``  - per-minute people count per zone (long/tidy format)
* ``tracks``          - one row per tracked object: entry/exit/dwell/zone
* ``anomalies``       - flagged minutes with rolling-stat context
* ``forecast``        - history + 30-minute Holt-Winters forecast
"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import List

import pandas as pd

from src.pipeline import config
from src.pipeline.records import Detection


def connect(db_path: Path = config.DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(str(db_path))


def write_raw_events(dets: List[Detection], db_path: Path = config.DB_PATH) -> int:
    """Replace ``events_raw`` with the given detections. Returns row count."""
    df = pd.DataFrame([d.as_row() for d in dets])
    if df.empty:
        df = pd.DataFrame(columns=[f.name for f in Detection.__dataclass_fields__.values()])
    with connect(db_path) as con:
        df.to_sql("events_raw", con, if_exists="replace", index=False)
    return len(df)


def write_table(name: str, df: pd.DataFrame, db_path: Path = config.DB_PATH) -> None:
    with connect(db_path) as con:
        df.to_sql(name, con, if_exists="replace", index=False)


def export_csv(name: str, df: pd.DataFrame) -> Path:
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = config.OUTPUT_DIR / f"{name}.csv"
    df.to_csv(path, index=False)
    return path


def save(name: str, df: pd.DataFrame, db_path: Path = config.DB_PATH) -> Path:
    """Write a dataframe to both SQLite and a mirrored CSV (Power BI fallback)."""
    write_table(name, df, db_path)
    return export_csv(name, df)


def read_table(name: str, db_path: Path = config.DB_PATH) -> pd.DataFrame:
    with connect(db_path) as con:
        return pd.read_sql(f"SELECT * FROM {name}", con)
