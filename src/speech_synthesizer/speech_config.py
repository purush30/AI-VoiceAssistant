"""
Module  : speech_config.py
Package : src.speech_synthesizer
Purpose : Dataclass definition for SpeechSynthesizer's runtime configuration
          (voice model paths, output audio device, queue sizing).
"""
# AUTHOR          : AI-Generated (Claude Sonnet)
# GENERATED_DATE  : 2026-07-09
# REVIEW_REQUIRED : Yes
# REVIEW_STATUS   : Pending

from dataclasses import dataclass


@dataclass
class SpeechConfig:
    """Caller-populated configuration for SpeechSynthesizer.

    Not loaded from a file or env var by this module — the caller is
    responsible for knowing/selecting the voice pack and supplying correct
    `model_path`/`config_path`/`sample_rate` for it.
    """

    model_path: str
    config_path: str
    sample_rate: int
    channels: int = 1
    output_device: int | str | None = None
    block_size: int = 1024
    text_q_maxsize: int = 100
    speech_q_maxsize: int = 100
