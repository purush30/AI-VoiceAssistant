"""
Module  : vision_config.py
Package : src.driver_monitoring_sys
Purpose : Dataclass definition for the camera/vision runtime parameters consumed
          by DrowsinessDetector. No file-loading or parsing logic lives here.
"""
# AUTHOR          : AI-Generated (Claude Sonnet)
# GENERATED_DATE  : 2026-07-08
# REVIEW_REQUIRED : Yes
# REVIEW_STATUS   : Pending

from dataclasses import dataclass


@dataclass
class VisionConfig:
    """Camera, EAR-threshold, and logging parameters for DrowsinessDetector.

    Populated by caller code from the project-level config.json (or any other
    source) — this dataclass performs no file I/O and no validation of its own;
    `DrowsinessDetector.__init__` validates whatever instance it receives.
    """

    camera_index: int = 0
    frame_width: int = 640
    frame_height: int = 480
    target_fps: int = 30
    ear_threshold: float = 0.21
    closed_frames_thresh: int = 15
    display: bool = False
    log_file: str = "drowsiness_log.csv"
    headless: bool = False
