"""Central configuration for the ASSBI prototype.

All paths are derived from the project root so the code runs unchanged on
macOS, Linux and Windows. Tunable parameters (zones, thresholds, the simulated
monitoring window) live here so the rest of the pipeline stays declarative.
"""
from __future__ import annotations

from pathlib import Path

# --- Paths -----------------------------------------------------------------
# config.py -> pipeline -> src -> ASSBI (project root)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
SAMPLE_CLIPS_DIR = DATA_DIR / "sample_clips"
OUTPUT_DIR = DATA_DIR / "outputs"          # CSV exports for Power BI
DB_PATH = DATA_DIR / "events.db"           # SQLite store
SCREENSHOT_DIR = PROJECT_ROOT / "screenshots"
DASHBOARD_DIR = PROJECT_ROOT / "dashboards"

# --- Detection model -------------------------------------------------------
MODEL_NAME = "yolo11n.pt"                   # nano: smallest, runs CPU/edge
TRACKER = "botsort.yaml"                     # Ultralytics BoT-SORT tracker
CONF_THRESHOLD = 0.35
DEVICE = "auto"                              # auto -> cuda > mps > cpu
# COCO class names we keep. 'person' for crowd analytics; vehicles for streets.
TARGET_CLASSES = ("person", "bicycle", "car", "motorcycle", "bus", "truck")
PERSON_CLASS = "person"
VEHICLE_CLASSES = ("bicycle", "car", "motorcycle", "bus", "truck")

# --- Zones (normalised polygons, x,y in 0..1, scaled to frame at runtime) --
# Two illustrative monitoring zones for a transport-hub / plaza style scene.
ZONES = {
    "entrance": [(0.02, 0.50), (0.46, 0.50), (0.46, 0.98), (0.02, 0.98)],
    "concourse": [(0.50, 0.40), (0.98, 0.40), (0.98, 0.98), (0.50, 0.98)],
}

# --- Simulated monitoring window -------------------------------------------
# A short clip cannot supply a 30-min forecast or a meaningful anomaly series,
# so the per-minute series is built by replaying the clip's real count profile
# across a longer window with a diurnal shape + noise. This is disclosed in the
# README and report; detection / counting / tracking remain real per the clip.
MONITORING_WINDOW_MINUTES = 120
MONITORING_START = "2026-06-04 08:00:00"
REPLAY_NOISE = 0.18                          # relative gaussian noise on counts
ANOMALY_INJECTIONS = (37, 88)                # minute indices to spike (sim incidents)
ANOMALY_SPIKE_FACTOR = 2.6

# --- Analytics -------------------------------------------------------------
ANOMALY_ROLLING_WINDOW = 10                  # minutes for rolling mean/std
ANOMALY_SIGMA = 2.0
FORECAST_HORIZON_MIN = 30                    # 30-minute look-ahead
FORECAST_SEASONAL_PERIODS = 15               # Holt-Winters seasonal cycle (min)

# --- Demo simulation (no external video / no YOLO needed) ------------------
SIM_WIDTH = 1280
SIM_HEIGHT = 720
SIM_FPS = 15
SIM_DURATION_S = 60
SIM_MAX_AGENTS = 14                          # concurrent people/vehicles on screen


def ensure_dirs() -> None:
    """Create output directories if they do not yet exist."""
    for d in (DATA_DIR, SAMPLE_CLIPS_DIR, OUTPUT_DIR, SCREENSHOT_DIR, DASHBOARD_DIR):
        d.mkdir(parents=True, exist_ok=True)
