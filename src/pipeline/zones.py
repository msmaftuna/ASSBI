"""Monitoring zones: scale normalised polygons to a frame and test membership.

Zones are defined once in :data:`config.ZONES` as normalised coordinates so the
same definition works regardless of clip resolution. We use a dependency-free
ray-casting point-in-polygon test to avoid pulling in shapely.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from src.pipeline import config

Point = Tuple[float, float]
Polygon = List[Tuple[int, int]]


def scaled_polygons(width: int, height: int) -> Dict[str, Polygon]:
    """Return each zone polygon scaled to pixel coordinates for ``width``x``height``."""
    out: Dict[str, Polygon] = {}
    for name, poly in config.ZONES.items():
        out[name] = [(int(x * width), int(y * height)) for x, y in poly]
    return out


def _point_in_polygon(x: float, y: float, polygon: Sequence[Tuple[int, int]]) -> bool:
    """Ray-casting test: is (x, y) inside ``polygon``?"""
    inside = False
    n = len(polygon)
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        intersects = ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / (yj - yi + 1e-9) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


def assign_zone(cx: float, cy: float, polygons: Dict[str, Polygon]) -> Optional[str]:
    """Return the name of the first zone containing the point, else ``None``."""
    for name, poly in polygons.items():
        if _point_in_polygon(cx, cy, poly):
            return name
    return None
