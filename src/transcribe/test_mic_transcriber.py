"""
Module  : test_mic_transcriber.py
Package : src.transcribe
Purpose : Standalone CLI entry point / manual test harness for MicTranscriber.
          This is only used for testing, not production code.
"""
# AUTHOR          : AI-Generated (Claude Sonnet)
# GENERATED_DATE  : 2026-07-08
# REVIEW_REQUIRED : Yes
# REVIEW_STATUS   : Pending

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import sounddevice as sd

if __package__ is None:  # allows `python test_mic_transcriber.py` from within its own folder
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.transcribe.MicTranscriber import MicTranscriber
from src.transcribe.TranscriberConfig import TranscriberConfig

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logging.getLogger("faster_whisper").disabled = True
logger = logging.getLogger("test_mic_transcriber")


def list_input_devices() -> None:
    """Print every input-capable audio device; opens no stream and starts no threads."""
    for index, device in enumerate(sd.query_devices()):
        if device["max_input_channels"] > 0:
            print(
                f"[{index}] {device['name']} "
                f"(channels={device['max_input_channels']}, "
                f"default_samplerate={device['default_samplerate']})"
            )


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the manual test harness."""
    parser = argparse.ArgumentParser(description="Manual test harness for MicTranscriber.")
    parser.add_argument("--config", type=str, help="Path to a TranscriberConfig JSON file.")
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List input-capable audio devices and exit.",
    )
    args = parser.parse_args()
    if not args.list_devices and not args.config:
        parser.error("--config is required unless --list-devices is given.")
    return args


def print_transcript(text: str) -> None:
    """Trivial on_transcript callback: prints the text, distinct from the logger output."""
    print(f">> {text}")


def main() -> None:
    """List devices, or load a config and run MicTranscriber until interrupted."""
    args = parse_args()
    if args.list_devices:
        list_input_devices()
        return

    with open(args.config, "r", encoding="utf-8") as config_file:
        raw_config = json.load(config_file)
    config = TranscriberConfig.from_dict(raw_config)

    transcriber = MicTranscriber(config, on_transcript=print_transcript)
    transcriber.start()
    logger.info("MicTranscriber started. Press Ctrl+C to stop.")
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        logger.info("Interrupt received, stopping transcriber.")
    finally:
        transcriber.stop()


if __name__ == "__main__":
    main()
