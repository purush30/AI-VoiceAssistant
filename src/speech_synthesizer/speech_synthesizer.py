"""
Module  : speech_synthesizer.py
Package : src.speech_synthesizer
Purpose : Public coordinator: a non-blocking on_text_ready callback interface,
          backed by a synthesis worker and a playback worker connected via
          two queues (text_q, speech_q).
"""
# AUTHOR          : AI-Generated (Claude Sonnet)
# GENERATED_DATE  : 2026-07-09
# REVIEW_REQUIRED : Yes
# REVIEW_STATUS   : Pending

import logging
import queue
import threading

from src.speech_synthesizer.playback_worker import PlaybackWorker
from src.speech_synthesizer.speech_config import SpeechConfig
from src.speech_synthesizer.synth_worker import SynthWorker
from src.speech_synthesizer.tts_engine import TTSEngine


class SpeechSynthesizer:
    """Non-blocking text-to-speech submodule backed by Piper.

    Owns `text_q`/`speech_q`, the `SynthWorker`/`PlaybackWorker`, and the
    `TTSEngine`. The caller feeds text via `on_text_ready` (never blocks, safe
    from any thread) and may wait on `speech_queue_empty` to know when all
    queued speech has finished playing. `start()`/`stop()` control the two
    worker threads' lifecycle; `stop()` is always a graceful drain-then-exit.
    """

    # --- Class-level constants ---
    SHUTDOWN_JOIN_TIMEOUT_S: float = 5.0

    def __init__(self, config: SpeechConfig) -> None:
        """Load the Piper voice (fails fast on error) and create queues/state.

        Does not start the worker threads — call `start()` for that.
        """
        self._log = logging.getLogger(self.__class__.__name__)
        self._config = config

        self._tts_engine = TTSEngine(config)

        self._text_q: queue.Queue[str | None] = queue.Queue(maxsize=config.text_q_maxsize)
        self._speech_q: queue.Queue[bytes | None] = queue.Queue(maxsize=config.speech_q_maxsize)

        self.speech_queue_empty = threading.Event()
        self.speech_queue_empty.set()

        self._synth_worker = SynthWorker(
            self._text_q, self._speech_q, self._tts_engine, self.speech_queue_empty
        )
        self._playback_worker = PlaybackWorker(self._speech_q, self.speech_queue_empty, config)

        self._synth_thread: threading.Thread | None = None
        self._playback_thread: threading.Thread | None = None

    # --- Public API ---

    def on_text_ready(self, text: str) -> None:
        """Enqueue `text` for synthesis. Returns immediately; safe from any thread.

        Never runs Piper inference or touches the audio device inline. If
        text_q is full, the text is dropped and a warning is logged instead
        of blocking the caller.
        """
        self.speech_queue_empty.clear()
        try:
            self._text_q.put_nowait(text)
        except queue.Full:
            self._log.warning("text_q full; dropping text=%r", text)

    def start(self) -> None:
        """Start the SynthWorker and PlaybackWorker threads."""
        self._synth_thread = threading.Thread(
            target=self._synth_worker.run, name="SynthWorker", daemon=True
        )
        self._playback_thread = threading.Thread(
            target=self._playback_worker.run, name="PlaybackWorker", daemon=True
        )
        self._synth_thread.start()
        self._playback_thread.start()
        self._log.info("SpeechSynthesizer started")

    def stop(self) -> None:
        """Gracefully drain and stop both worker threads (always graceful, §3.4).

        Enqueues the shutdown sentinel on text_q; SynthWorker drains any
        remaining text, forwards the sentinel to speech_q, and exits, then
        PlaybackWorker drains any remaining audio and exits. Joins both
        threads before returning, so no audio is cut off mid-playback.
        """
        if self._synth_thread is None or self._playback_thread is None:
            self._log.warning("stop() called but SpeechSynthesizer was never started; ignoring.")
            return

        self._enqueue_shutdown_sentinel()

        self._synth_thread.join(self.SHUTDOWN_JOIN_TIMEOUT_S)
        if self._synth_thread.is_alive():
            self._log.warning("SynthWorker did not terminate within timeout")

        self._playback_thread.join(self.SHUTDOWN_JOIN_TIMEOUT_S)
        if self._playback_thread.is_alive():
            self._log.warning("PlaybackWorker did not terminate within timeout")

        self._log.info("SpeechSynthesizer stopped")

    # --- Private helpers ---

    def _enqueue_shutdown_sentinel(self) -> None:
        """Push the sentinel; if text_q is momentarily full, drop the oldest item for it.

        Shutdown must always succeed, so the sentinel is not allowed to be
        dropped the way a normal text item would be on a full queue.
        """
        try:
            self._text_q.put_nowait(None)
        except queue.Full:
            try:
                self._text_q.get_nowait()
            except queue.Empty:
                pass
            self._text_q.put_nowait(None)
