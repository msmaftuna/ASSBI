"""Pipeline orchestrator: drive a detection source through zones -> overlays ->
storage -> aggregation -> analytics, for both the real (YOLO) and demo paths.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Iterator, Optional, Tuple

import cv2

from src.pipeline import aggregate, capture, config, store, viz, zones
from src.pipeline.records import Detection
from src.analytics import run_analytics

Frame = "cv2.typing.MatLike"
Source = Iterator[Tuple[int, float, Frame, list]]


def _real_source(video: Path) -> Source:
    from src.pipeline.inference import Detector

    det = Detector()
    print(f"[run] YOLO device: {det.device}  | classes: {sorted(set(det.names[i] for i in det.class_ids))}")
    for idx, t, frame in capture.frames(video):
        yield idx, t, frame, det.track(frame, idx, t)


def _demo_source(duration_s: int) -> Source:
    from src.pipeline.simulate import CrowdSimulator

    for idx, t, frame, dets in CrowdSimulator(duration_s).iter_frames():
        yield idx, t, frame, dets


def _process(source: Source, fps: float, mode: str) -> dict:
    config.ensure_dirs()
    all_dets: list[Detection] = []
    polygons = None
    writer: Optional[cv2.VideoWriter] = None
    best = (-1, None, 0.0)  # (people_count, annotated_frame, t_sec)
    n_frames = 0
    t0 = time.perf_counter()

    for idx, t, frame, dets in source:
        h, w = frame.shape[:2]
        if polygons is None:
            polygons = zones.scaled_polygons(w, h)
            if mode == "demo":
                writer = cv2.VideoWriter(
                    str(config.OUTPUT_DIR / "annotated_demo.mp4"),
                    cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h),
                )
        for d in dets:
            d.zone = zones.assign_zone(d.cx, d.cy, polygons)
        all_dets.extend(dets)

        annotated = viz.annotate(frame.copy(), dets, polygons, t)
        if writer is not None:
            writer.write(annotated)
        people = sum(1 for d in dets if d.cls == config.PERSON_CLASS)
        if people > best[0]:
            best = (people, annotated.copy(), t)
        n_frames += 1

    elapsed = time.perf_counter() - t0
    if writer is not None:
        writer.release()
    if best[1] is not None:
        cv2.imwrite(str(config.SCREENSHOT_DIR / "01_detection_overlay.png"), best[1])

    n_raw = store.write_raw_events(all_dets)
    raw = store.read_table("events_raw")
    events_minute, zone_occ = aggregate.build_minute_series(raw)
    store.save("events_minute", events_minute)
    store.save("zone_occupancy", zone_occ)
    kpis = run_analytics.run()

    achieved_fps = round(n_frames / elapsed, 1) if elapsed > 0 else 0.0
    summary = {
        "mode": mode,
        "frames_processed": n_frames,
        "raw_detections": n_raw,
        "processing_fps": achieved_fps,
        "peak_people_in_frame": best[0],
        "kpis": kpis,
    }
    return summary


def run_demo(duration_s: int = config.SIM_DURATION_S) -> dict:
    print(f"[run] DEMO mode — simulated crowd, {duration_s}s @ {config.SIM_FPS}fps "
          f"(no video / no YOLO required)")
    return _process(_demo_source(duration_s), config.SIM_FPS, "demo")


def run_real(video: Optional[Path] = None) -> dict:
    video = video or capture.find_sample_clip()
    if video is None:
        raise FileNotFoundError(
            "No video found. Put a clip in data/sample_clips/ or pass --video PATH. "
            "(Use the 'demo' command to run without any video.)"
        )
    _, meta = capture.open_clip(Path(video))
    print(f"[run] REAL mode — {meta.path.name}  {meta.width}x{meta.height} "
          f"@ {meta.fps:.1f}fps, {meta.frame_count} frames")
    return _process(_real_source(Path(video)), meta.fps, "real")
