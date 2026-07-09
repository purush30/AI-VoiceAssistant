"""
Module  : tts_engine.py
Package : src.speech_synthesizer
Purpose : Thin wrapper around Piper's PiperVoice for streaming text-to-speech synthesis.
"""
# AUTHOR          : AI-Generated (Claude Sonnet)
# GENERATED_DATE  : 2026-07-09
# REVIEW_REQUIRED : Yes
# REVIEW_STATUS   : Pending

import logging
from typing import Iterable

from piper import PiperVoice

from src.speech_synthesizer.speech_config import SpeechConfig


class TTSEngine:
    """Loads a Piper voice model once and synthesizes text into streamed raw PCM chunks.

    The installed piper-tts API streams one `AudioChunk` per sentence via
    `PiperVoice.synthesize()` — this wrapper adapts that to the raw
    `Iterable[bytes]` shape `SynthWorker` expects (older Piper releases
    exposed this as `synthesize_stream_raw()`; that method no longer exists
    in the installed version).
    """

    def __init__(self, config: SpeechConfig) -> None:
        """Load the Piper voice from config.model_path/config_path; fails fast on error."""
        self._log = logging.getLogger(self.__class__.__name__)
        self._voice = PiperVoice.load(config.model_path, config_path=config.config_path)

        if self._voice.config.sample_rate != config.sample_rate:
            self._log.warning(
                "SpeechConfig.sample_rate (%d) does not match the loaded voice's "
                "sample rate (%d); playback will be pitched/sped incorrectly.",
                config.sample_rate,
                self._voice.config.sample_rate,
            )

    def synthesize(self, text: str) -> Iterable[bytes]:
        """Stream raw 16-bit PCM chunks for `text`, one per sentence Piper produces."""
        for chunk in self._voice.synthesize(text):
            yield chunk.audio_int16_bytes
