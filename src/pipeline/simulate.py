"""Agent-based crowd simulator — the demo detection source (no YOLO required).

Produces the exact same :class:`Detection` records as the real detector plus a
synthetic background frame, so the entire downstream (zones, aggregation,
storage, analytics, dashboard exports) can be exercised end-to-end on any
machine with zero external video and without installing Ultralytics/torch.

Everything it emits is clearly synthetic and labelled as such in the README and
report; it exists to demonstrate the system, not to claim real-world accuracy.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, List, Tuple

import numpy as np

from src.pipeline import config
from src.pipeline.records import Detection

_RNG = np.random.default_rng(42)


@dataclass
class _Agent:
    track_id: int
    cls: str
    enter_f: int
    leave_f: int
    p0: np.ndarray  # start (x, y)
    p1: np.ndarray  # end (x, y)
    w: int
    h: int
    conf: float

    def pos(self, f: int) -> np.ndarray:
        span = max(self.leave_f - self.enter_f, 1)
        frac = (f - self.enter_f) / span
        jitter = _RNG.normal(0, 3, size=2)
        return self.p0 + (self.p1 - self.p0) * frac + jitter


def _make_agent(track_id: int, enter_f: int, w_px: int, h_px: int) -> _Agent:
    cls = "person" if _RNG.random() < 0.82 else _RNG.choice(["bicycle", "car"])
    if cls == "person":
        bw, bh = int(_RNG.integers(38, 60)), int(_RNG.integers(95, 135))
    elif cls == "bicycle":
        bw, bh = int(_RNG.integers(55, 80)), int(_RNG.integers(80, 110))
    else:  # car
        bw, bh = int(_RNG.integers(140, 200)), int(_RNG.integers(90, 130))
    # Enter from one side, exit toward the other; weave through the lower half.
    y0 = int(_RNG.integers(int(h_px * 0.45), int(h_px * 0.9)))
    y1 = int(_RNG.integers(int(h_px * 0.45), int(h_px * 0.9)))
    if _RNG.random() < 0.5:
        p0, p1 = np.array([-bw, y0], float), np.array([w_px + bw, y1], float)
    else:
        p0, p1 = np.array([w_px + bw, y0], float), np.array([-bw, y1], float)
    life = int(_RNG.integers(int(config.SIM_FPS * 4), int(config.SIM_FPS * 9)))
    return _Agent(track_id, cls, enter_f, enter_f + life, p0, p1, bw, bh,
                  float(round(_RNG.uniform(0.62, 0.95), 3)))


class CrowdSimulator:
    def __init__(self, duration_s: int = config.SIM_DURATION_S):
        self.w = config.SIM_WIDTH
        self.h = config.SIM_HEIGHT
        self.fps = config.SIM_FPS
        self.n_frames = duration_s * self.fps
        self._bg = self._background()

    def _background(self) -> np.ndarray:
        """A simple vertical gradient 'plaza' backdrop."""
        bg = np.zeros((self.h, self.w, 3), np.uint8)
        top = np.array([180, 170, 160], float)
        bottom = np.array([90, 95, 100], float)
        for y in range(self.h):
            t = y / self.h
            bg[y, :, :] = (top * (1 - t) + bottom * t).astype(np.uint8)
        return bg

    def iter_frames(self) -> Iterator[Tuple[int, float, np.ndarray, List[Detection]]]:
        agents: List[_Agent] = []
        next_id = 1
        for f in range(self.n_frames):
            # Spawn to keep roughly SIM_MAX_AGENTS concurrent agents alive.
            alive = [a for a in agents if a.enter_f <= f <= a.leave_f]
            while len(alive) < config.SIM_MAX_AGENTS and _RNG.random() < 0.6:
                a = _make_agent(next_id, f, self.w, self.h)
                agents.append(a)
                alive.append(a)
                next_id += 1
            dets: List[Detection] = []
            for a in alive:
                cx, cy = a.pos(f)
                if cx < -a.w or cx > self.w + a.w:
                    continue
                x1, y1 = int(cx - a.w / 2), int(cy - a.h / 2)
                x2, y2 = int(cx + a.w / 2), int(cy + a.h / 2)
                dets.append(
                    Detection(
                        frame_idx=f,
                        t_sec=round(f / self.fps, 3),
                        track_id=a.track_id,
                        cls=a.cls,
                        conf=a.conf,
                        x1=x1, y1=y1, x2=x2, y2=y2,
                        cx=float(cx), cy=float(cy),
                    )
                )
            yield f, f / self.fps, self._bg.copy(), dets
