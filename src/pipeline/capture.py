"""Video frame source (OpenCV) used by the real-detection pipeline.

Yields ``(frame_index, t_sec, frame)`` tuples and exposes basic clip metadata.
The detection stack (``inference.py``) consumes these frames so that zone
assignment, overlay drawing and timestamping stay under our control rather than
hidden inside Ultralytics' built-in video loop.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional, Tuple

import cv2

from src.pipeline import config


@dataclass
class ClipMeta:
    path: Path
    fps: float
    frame_count: int
    width: int
    height: int

    @property
    def duration_s(self) -> float:
        return self.frame_count / self.fps if self.fps else 0.0


def find_sample_clip() -> Optional[Path]:
    """Return the first usable video file in ``data/sample_clips/`` if any."""
    exts = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
    if not config.SAMPLE_CLIPS_DIR.exists():
        return None
    for p in sorted(config.SAMPLE_CLIPS_DIR.iterdir()):
        if p.suffix.lower() in exts:
            return p
    return None


def open_clip(path: Path) -> Tuple[cv2.VideoCapture, ClipMeta]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or config.SIM_FPS
    meta = ClipMeta(
        path=path,
        fps=float(fps),
        frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    )
    return cap, meta


def frames(path: Path) -> Iterator[Tuple[int, float, "cv2.typing.MatLike"]]:
    """Yield ``(frame_index, t_sec, frame)`` for every frame in the clip."""
    cap, meta = open_clip(path)
    fps = meta.fps or config.SIM_FPS
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield idx, idx / fps, frame
            idx += 1
    finally:
        cap.release()
