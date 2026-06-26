# ASSBI — Data Pipeline & Architecture

The pipeline splits into a **real-time lane** (per-frame perception that must keep
up with the camera) and a **batch lane** (windowed analytics that run on the
accumulated history). Drawing the split makes the real-time-vs-batch
justification concrete for Task 2 (criterion A.P2).

```mermaid
flowchart LR
    subgraph RT["Real-time lane (per frame)"]
        CAM[Camera / video clip]
        CAP[capture.py<br/>OpenCV VideoCapture]
        DET[inference.py<br/>YOLO11n detect]
        TRK[BoT-SORT tracker<br/>persistent IDs]
        ZON[zones.py<br/>polygon membership]
        VIZ[viz.py<br/>overlay + screenshots]
        CAM --> CAP --> DET --> TRK --> ZON --> VIZ
    end

    ZON --> RAW[(events_raw<br/>SQLite)]

    subgraph BATCH["Batch lane (windowed)"]
        AGG[aggregate.py<br/>per-second to per-minute<br/>replayed window]
        CROWD[crowd_counting.py]
        TRACKA[tracking.py<br/>dwell + zone]
        ANOM[anomaly.py<br/>rolling mean ±σ]
        FCAST[forecast.py<br/>Holt-Winters 30 min]
    end

    RAW --> AGG --> MIN[(events_minute<br/>zone_occupancy)]
    RAW --> TRACKA --> T[(tracks)]
    MIN --> CROWD
    MIN --> ANOM --> A[(anomalies)]
    MIN --> FCAST --> F[(forecast)]

    MIN --> CSV[CSV exports<br/>data/outputs/*.csv]
    T --> CSV
    A --> CSV
    F --> CSV
    RAW --> DB[(events.db)]

    CSV --> PBI[Power BI dashboard]
    DB -.SQLite ODBC.-> PBI
    DB --> BOT[FAQ chatbot<br/>TF-IDF retrieval]
```

## Why this split

| Lane | Workload | Latency need | Why here |
|---|---|---|---|
| Real-time | Detect → track → zone → overlay | Must match frame rate | Operators need live counts and immediate incident overlays; per-frame work cannot wait. |
| Batch | Aggregate, anomaly, forecast | Seconds–minutes | These need *history* (a rolling window, a seasonal cycle), so they run on the accumulated store, not per frame. |

## Storage tiers (criterion B.P3)

| Tier | Example in ASSBI | Notes |
|---|---|---|
| Structured | `events_minute`, `tracks`, `anomalies`, `forecast`, `zone_occupancy` (SQLite tables) | Tidy, typed, query-ready; the BI serving layer. |
| Semi-structured | `events_raw` (one row per detection: bbox, class, conf, track id) + per-frame detection JSON if exported | High-volume, schema-light event log. |
| Unstructured | The source video frames and annotated MP4 | Pixels; the model turns these into the tiers above. |

## Tool stack

| Stage | Tool | Reason |
|---|---|---|
| Capture / video I/O | OpenCV | Standard, cross-platform frame access and drawing. |
| Detection | Ultralytics YOLO11n | Anchor-free, single-pass, runs CPU/edge; ~6 MB weights. |
| Tracking | BoT-SORT (Ultralytics) | Motion + appearance ID association for dwell time. |
| Aggregation / analytics | pandas, NumPy, statsmodels | Vectorised rollups; Holt-Winters forecasting. |
| Storage | SQLite | Zero-config embedded BI store at prototype scale. |
| Dashboard | Power BI | Brief-specified enterprise reporting layer. |
| Assistant | scikit-learn (TF-IDF) | Offline, deterministic FAQ retrieval. |

> **Scaling note (for the report's architecture critique):** at city scale the
> real-time lane fans out to many camera workers feeding a stream bus (e.g.
> Kafka), SQLite is replaced by a time-series / columnar store (e.g. TimescaleDB
> or a data warehouse), and YOLO11n on CPU/edge can move to YOLO11x on GPU.
