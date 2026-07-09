"""
Module  : test_orchestrator.py
Package : src.orchestrator
Purpose : Standalone CLI entry point / manual test harness for Orchestrator.
          This is only used for testing, not production code.
"""
# AUTHOR          : AI-Generated (Claude Sonnet)
# GENERATED_DATE  : 2026-07-08
# REVIEW_REQUIRED : Yes
# REVIEW_STATUS   : Pending

import argparse
import logging
import sys
import time
from pathlib import Path

import cv2
import sounddevice as sd

if __package__ is None:  # allows `python test_orchestrator.py` from within its own folder
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.orchestrator.Orchestrator import Orchestrator

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logging.getLogger("faster_whisper").disabled = True
logger = logging.getLogger("test_orchestrator")

# Upper bound when no /sys/class/video4linux (non-Linux platforms) is available
# and video devices must be found by probing sequential cv2.VideoCapture indices.
MAX_VIDEO_DEVICE_PROBE: int = 10


def list_audio_devices() -> None:
    """Print every input-capable audio device; opens no stream and starts nothing."""
    for index, device in enumerate(sd.query_devices()):
        if device["max_input_channels"] > 0:
            print(
                f"[{index}] {device['name']} "
                f"(channels={device['max_input_channels']}, "
                f"default_samplerate={device['default_samplerate']})"
            )


def list_video_devices() -> None:
    """Print every detected video capture device; opens no capture and starts nothing."""
    video4linux_dir = Path("/sys/class/video4linux")
    if video4linux_dir.is_dir():
        entries = sorted(video4linux_dir.iterdir(), key=lambda p: int(p.name.removeprefix("video")))
        for entry in entries:
            index = int(entry.name.removeprefix("video"))
            name = (entry / "name").read_text(encoding="utf-8").strip()
            print(f"[{index}] {name}")
        return

    for index in range(MAX_VIDEO_DEVICE_PROBE):
        capture = cv2.VideoCapture(index)
        try:
            if capture.isOpened():
                print(f"[{index}] (name unavailable)")
        finally:
            capture.release()


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the manual test harness."""
    parser = argparse.ArgumentParser(description="Manual test harness for Orchestrator.")
    parser.add_argument(
        "--list-audio-device",
        action="store_true",
        help="List input-capable audio devices (index and name) and exit.",
    )
    parser.add_argument(
        "--list-video-device",
        action="store_true",
        help="List detected video capture devices (index and name) and exit.",
    )
    return parser.parse_args()


def main() -> None:
    """List devices if requested, otherwise start the Orchestrator until interrupted."""
    args = parse_args()
    if args.list_audio_device or args.list_video_device:
        if args.list_audio_device:
            list_audio_devices()
        if args.list_video_device:
            list_video_devices()
        return

    orchestrator = Orchestrator()
    orchestrator.start()
    logger.info("Orchestrator started. Press Ctrl+C to stop.")
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        logger.info("Interrupt received, stopping Orchestrator.")
    finally:
        orchestrator.stop()


if __name__ == "__main__":
    main()
