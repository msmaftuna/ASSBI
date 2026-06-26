"""YOLO11 + BoT-SORT detection/tracking wrapper.

Ultralytics couples detection and tracking in a single streaming call, so this
module runs ``model.track(..., persist=True)`` per frame and returns our shared
:class:`Detection` records. Ultralytics/torch are imported lazily so the demo
(simulation) path works on a machine that has not installed them yet.
"""
from __future__ import annotations

from typing import List, Optional

from src.pipeline import config
from src.pipeline.records import Detection


def resolve_device(pref: str = config.DEVICE):
    """Pick the best available device: CUDA GPU > Apple MPS > CPU."""
    if pref and pref != "auto":
        return pref
    try:
        import torch

        if torch.cuda.is_available():
            return 0
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


class Detector:
    """Thin wrapper around an Ultralytics YOLO model in tracking mode."""

    def __init__(
        self,
        model_name: str = config.MODEL_NAME,
        device=config.DEVICE,
        conf: float = config.CONF_THRESHOLD,
        target_classes=config.TARGET_CLASSES,
        tracker: str = config.TRACKER,
    ):
        from ultralytics import YOLO  # lazy: only needed for real detection

        self.model = YOLO(model_name)
        self.device = resolve_device(device)
        self.conf = conf
        self.tracker = tracker
        # Map requested class names -> model class ids.
        names = self.model.names  # {id: name}
        wanted = set(target_classes)
        self.class_ids = [i for i, n in names.items() if n in wanted]
        self.names = names

    def track(self, frame, frame_idx: int, t_sec: float) -> List[Detection]:
        results = self.model.track(
            frame,
            persist=True,
            conf=self.conf,
            classes=self.class_ids,
            tracker=self.tracker,
            device=self.device,
            verbose=False,
        )
        dets: List[Detection] = []
        if not results:
            return dets
        r = results[0]
        boxes = getattr(r, "boxes", None)
        if boxes is None or boxes.xyxy is None:
            return dets
        xyxy = boxes.xyxy.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        confs = boxes.conf.cpu().numpy()
        ids = (
            boxes.id.cpu().numpy().astype(int)
            if boxes.id is not None
            else [-1] * len(xyxy)
        )
        for (x1, y1, x2, y2), c, cf, tid in zip(xyxy, clss, confs, ids):
            dets.append(
                Detection(
                    frame_idx=frame_idx,
                    t_sec=round(float(t_sec), 3),
                    track_id=int(tid),
                    cls=self.names.get(int(c), str(c)),
                    conf=round(float(cf), 4),
                    x1=int(x1),
                    y1=int(y1),
                    x2=int(x2),
                    y2=int(y2),
                    cx=float((x1 + x2) / 2),
                    cy=float((y1 + y2) / 2),
                )
            )
        return dets
