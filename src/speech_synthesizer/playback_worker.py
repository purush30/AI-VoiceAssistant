"""
Module  : playback_worker.py
Package : src.speech_synthesizer
Purpose : Worker that consumes speech_q and plays synthesized audio chunks on
          the configured output device via a persistent sounddevice stream.
"""
# AUTHOR          : AI-Generated (Claude Sonnet)
# GENERATED_DATE  : 2026-07-09
# REVIEW_REQUIRED : Yes
# REVIEW_STATUS   : Pending

import logging
import queue
import threading

import sounddevice as sd

from src.speech_synthesizer.speech_config import SpeechConfig


class PlaybackWorker:
    """Opens a persistent output audio stream and plays chunks consumed from speech_q.

    `run()` is the target of a caller-owned daemon thread. The sentinel
    (`None`) on speech_q signals shutdown: the stream is closed and the loop
    returns.
    """

    def __init__(
        self,
        speech_q: "queue.Queue[bytes | None]",
        speech_queue_empty: threading.Event,
        config: SpeechConfig,
    ) -> None:
        """Store references; the output stream itself opens lazily at `run()` start."""
        self._speech_q = speech_q
        self._speech_queue_empty = speech_queue_empty
        self._config = config
        self._log = logging.getLogger(self.__class__.__name__)

    def run(self) -> None:
        """Open the output stream, then loop speech_q.get() -> play, until sentinel.

        An unavailable/invalid output device raises `sounddevice.PortAudioError`
        here; it is caught, logged, and this method returns without playing
        anything, rather than crashing the caller's process.
        """
        try:
            stream = sd.RawOutputStream(
                samplerate=self._config.sample_rate,
                channels=self._config.channels,
                device=self._config.output_device,
                blocksize=self._config.block_size,
                dtype="int16",
            )
            stream.start()
        except sd.PortAudioError as exc:
            self._log.error("Failed to open output audio stream: %s", exc, exc_info=True)
            return

        try:
            while True:
                chunk = self._speech_q.get()
                try:
                    if chunk is None:
                        break
                    self._play_chunk(stream, chunk)
                finally:
                    self._speech_q.task_done()
        finally:
            stream.stop()
            stream.close()
            self._log.info("PlaybackWorker exiting")

    def _play_chunk(self, stream: sd.RawOutputStream, chunk: bytes) -> None:
        """Play one audio chunk, logging its start/finish (§4.3); never lets it kill the loop."""
        try:
            self._log.info("Playback started (%d bytes)", len(chunk))
            stream.write(chunk)
            self._log.info("Playback finished (%d bytes)", len(chunk))
        except Exception as exc:
            self._log.error(
                "Playback failed for chunk (%d bytes): %s", len(chunk), exc, exc_info=True
            )
        finally:
            if self._speech_q.empty():
                self._speech_queue_empty.set()
