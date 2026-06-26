"""Overlay drawing: zone polygons, detection boxes, track IDs and a live HUD."""
from __future__ import annotations

from typing import Dict, List

import cv2
import numpy as np

from src.pipeline.records import Detection

_CLASS_COLORS = {
    "person": (0, 200, 0),
    "bicycle": (0, 180, 220),
    "car": (220, 120, 0),
    "motorcycle": (200, 0, 200),
    "bus": (0, 90, 230),
    "truck": (60, 60, 230),
}
_ZONE_COLOR = (255, 200, 0)


def draw_zones(frame: np.ndarray, polygons: Dict[str, list]) -> np.ndarray:
    overlay = frame.copy()
    for name, poly in polygons.items():
        pts = np.array(poly, np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(overlay, [pts], _ZONE_COLOR)
        cv2.polylines(frame, [pts], True, _ZONE_COLOR, 2)
        cx = int(np.mean([p[0] for p in poly]))
        cy = int(np.mean([p[1] for p in poly]))
        cv2.putText(frame, name.upper(), (cx - 40, cy), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, _ZONE_COLOR, 2, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.18, frame, 0.82, 0, frame)
    return frame


def draw_detections(frame: np.ndarray, dets: List[Detection]) -> np.ndarray:
    for d in dets:
        color = _CLASS_COLORS.get(d.cls, (200, 200, 200))
        cv2.rectangle(frame, (d.x1, d.y1), (d.x2, d.y2), color, 2)
        label = f"{d.cls} #{d.track_id} {d.conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(frame, (d.x1, d.y1 - th - 6), (d.x1 + tw + 4, d.y1), color, -1)
        cv2.putText(frame, label, (d.x1 + 2, d.y1 - 4), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return frame


def draw_hud(frame: np.ndarray, dets: List[Detection], t_sec: float,
             zone_counts: Dict[str, int]) -> np.ndarray:
    people = sum(1 for d in dets if d.cls == "person")
    vehicles = len(dets) - people
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 36), (30, 30, 30), -1)
    txt = (f"ASSBI  t={t_sec:6.1f}s   People: {people}   Vehicles: {vehicles}"
           f"   Zones: " + "  ".join(f"{z}={c}" for z, c in zone_counts.items()))
    cv2.putText(frame, txt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (240, 240, 240), 1, cv2.LINE_AA)
    return frame


def annotate(frame: np.ndarray, dets: List[Detection], polygons: Dict[str, list],
             t_sec: float) -> np.ndarray:
    """Full annotation pass used for screenshots and the annotated demo video."""
    frame = draw_zones(frame, polygons)
    frame = draw_detections(frame, dets)
    zone_counts: Dict[str, int] = {z: 0 for z in polygons}
    for d in dets:
        if d.cls == "person" and d.zone in zone_counts:
            zone_counts[d.zone] += 1
    frame = draw_hud(frame, dets, t_sec, zone_counts)
    return frame
