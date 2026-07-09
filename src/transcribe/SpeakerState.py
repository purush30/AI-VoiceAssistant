"""
Module  : SpeakerState.py
Package : src.transcribe
Purpose : Enum defining the states of the RMS-threshold speaker-activity state machine.
"""
# AUTHOR          : AI-Generated (Claude Sonnet)
# GENERATED_DATE  : 2026-07-08
# REVIEW_REQUIRED : Yes
# REVIEW_STATUS   : Pending

from enum import Enum


class SpeakerState(Enum):
    """States of the microphone speaker-activity detector driven by frame RMS."""

    SILENCE = "SILENCE"
    STARTED_SPEAKING = "STARTED_SPEAKING"
    SPEAKING = "SPEAKING"
    PAUSED = "PAUSED"
