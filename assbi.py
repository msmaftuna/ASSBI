#!/usr/bin/env python3
"""ASSBI command-line entry point.

Usage:
    python assbi.py demo                 # full run, simulated crowd (no video/YOLO)
    python assbi.py demo --duration 90
    python assbi.py run --video data/sample_clips/clip.mp4   # real YOLO11 pipeline
    python assbi.py run                  # uses first clip in data/sample_clips/
    python assbi.py analytics            # re-run analytics over existing events.db
    python assbi.py chatbot              # interactive FAQ assistant
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Ensure the project root (this file's directory) is importable as the package base.
sys.path.insert(0, str(Path(__file__).resolve().parent))


def _print_summary(summary: dict) -> None:
    print("\n=== ASSBI run summary ===")
    print(f"mode               : {summary['mode']}")
    print(f"frames processed   : {summary['frames_processed']}")
    print(f"raw detections     : {summary['raw_detections']}")
    print(f"processing FPS      : {summary['processing_fps']}")
    print(f"peak people/frame  : {summary['peak_people_in_frame']}")
    print("KPIs:")
    for k, v in summary["kpis"].items():
        print(f"  - {k:28s}: {v}")
    print("\nOutputs: data/events.db, data/outputs/*.csv, screenshots/*.png")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="assbi", description="ASSBI smart-surveillance prototype")
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="run end-to-end with a simulated crowd")
    p_demo.add_argument("--duration", type=int, default=None, help="seconds to simulate")

    p_run = sub.add_parser("run", help="run the real YOLO11 pipeline on a video")
    p_run.add_argument("--video", type=str, default=None, help="path to a video clip")

    sub.add_parser("analytics", help="re-run analytics over the existing database")
    sub.add_parser("chatbot", help="interactive FAQ assistant")

    args = parser.parse_args(argv)

    if args.command == "demo":
        from src.pipeline import config, run
        summary = run.run_demo(args.duration or config.SIM_DURATION_S)
        _print_summary(summary)
    elif args.command == "run":
        from src.pipeline import run
        video = Path(args.video) if args.video else None
        summary = run.run_real(video)
        _print_summary(summary)
    elif args.command == "analytics":
        from src.analytics import run_analytics
        print(json.dumps(run_analytics.run(), indent=2))
    elif args.command == "chatbot":
        from src.chatbot.faq_bot import repl
        repl()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
