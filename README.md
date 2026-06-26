# ASSBI — AI-Powered Smart Surveillance & Business Intelligence

A working prototype for **Unit 12: Business Intelligence**. It turns a
public-space camera feed into business intelligence: it detects people and
vehicles with **YOLO11**, tracks them with **BoT-SORT**, counts crowds, assigns
them to monitoring **zones**, flags **anomalies**, **forecasts** short-term
demand, stores everything in **SQLite**, and surfaces it through a **Power BI**
dashboard and an offline **FAQ chatbot**.

![detection overlay](screenshots/01_detection_overlay.png)

## Quick start

### Run with no video and no YOLO (demo)
Exercises the entire pipeline on a built-in simulated crowd — ideal for a first
check on a fresh machine.

```bash
python -m venv .venv
# Windows:  .\.venv\Scripts\Activate.ps1     macOS/Linux:  source .venv/bin/activate
pip install numpy pandas opencv-python matplotlib statsmodels scikit-learn
python assbi.py demo
```

### Run real detections on a clip (YOLO11)
```bash
pip install -r requirements.txt          # adds ultralytics + torch
python assbi.py run --video data/sample_clips/test.mp4
# or just:  python assbi.py run           (uses the first clip in data/sample_clips/)
```
`yolo11n.pt` (~6 MB) downloads automatically on first run. Device is auto-selected:
CUDA GPU → Apple MPS → CPU.

### Other commands
```bash
python assbi.py analytics     # re-run analytics over the existing data/events.db
python assbi.py chatbot       # interactive FAQ assistant
```

## What you get

| Output | Path | Used for |
|---|---|---|
| SQLite store | `data/events.db` | 7 tables; Power BI source (ODBC) |
| CSV exports | `data/outputs/*.csv` | Power BI source (no-driver fallback) |
| KPI summary | `data/outputs/kpis.json` | report headline numbers |
| Detection overlay | `screenshots/01_detection_overlay.png` | Task 3 evidence |
| Crowd time series | `screenshots/02_crowd_count_timeseries.png` | Task 3 evidence |
| Anomaly chart | `screenshots/03_anomaly_alert.png` | Task 3 evidence |
| Dwell histogram | `screenshots/06_dwell_histogram.png` | Task 3 evidence |
| Forecast chart | `screenshots/07_forecast.png` | Task 3 evidence |
| Annotated video | `data/outputs/annotated_demo.mp4` | demo artefact |

## Project structure

```
ASSBI/
  assbi.py                  # single CLI entry point (demo | run | analytics | chatbot)
  requirements.txt
  src/
    pipeline/
      config.py             # all paths, zones, thresholds, window settings
      capture.py            # OpenCV frame source + clip metadata
      inference.py          # YOLO11 + BoT-SORT wrapper (lazy import)
      simulate.py           # agent-based crowd simulator (demo source, no YOLO)
      zones.py              # normalised polygon zones + point-in-polygon
      viz.py                # overlay drawing (boxes, IDs, zones, HUD)
      aggregate.py          # per-second occupancy + replayed minute series
      store.py              # SQLite schema + CSV mirror
      records.py            # shared Detection record
      run.py                # orchestrator (real + demo)
    analytics/
      crowd_counting.py     # per-minute time series + chart
      tracking.py           # per-track dwell/zone summary + histogram
      anomaly.py            # rolling mean ± sigma + chart
      forecast.py           # Holt-Winters 30-min forecast + chart
      run_analytics.py      # runs all four + KPI summary
    chatbot/
      faq_bot.py            # TF-IDF retrieval FAQ assistant
      knowledge.md          # knowledge base
  data/sample_clips/        # drop CC-licensed clips here (see LICENSE.txt)
  dashboards/
    POWERBI_BUILD_GUIDE.md  # step-by-step Power BI build (Windows)
  docs/
    architecture.md         # pipeline diagram + storage tiers + tool stack
  screenshots/              # generated evidence
```

## How it maps to the brief

| Brief task | Where |
|---|---|
| **Task 1** — AI & BI overview | `docs/architecture.md`, `src/chatbot/knowledge.md` |
| **Task 2** — Data pipeline | `src/pipeline/*`, `docs/architecture.md` |
| **Task 3** — AI analytics | `src/analytics/*`, `screenshots/*`, Power BI guide |
| **Task 4** — System evaluation | run-summary FPS + KPIs, `docs/architecture.md` scaling notes |

## Honesty note (read before writing the report)

Detection, crowd counting and tracking are computed **for real** from the clip.
Because a short clip cannot supply a 30-minute forecast or a meaningful anomaly
series, the per-minute series (`events_minute`) **replays the clip's real count
profile across a 2-hour window** with mild noise and two injected incidents.
This is configurable in `config.py` (`MONITORING_WINDOW_MINUTES`,
`ANOMALY_INJECTIONS`) and is disclosed deliberately — it gives the analytics
something realistic to work on and strengthens the data-quality / veracity
discussion in the report.
