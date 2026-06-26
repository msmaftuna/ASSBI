"""Shared per-detection record used by both the real and simulated sources."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional


@dataclass
class Detection:
    frame_idx: int
    t_sec: float
    track_id: int
    cls: str
    conf: float
    x1: int
    y1: int
    x2: int
    y2: int
    cx: float
    cy: float
    zone: Optional[str] = None

    def as_row(self) -> dict:
        return asdict(self)
