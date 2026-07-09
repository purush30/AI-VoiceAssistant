"""
Module  : synth_worker.py
Package : src.speech_synthesizer
Purpose : Worker that consumes text_q, runs Piper synthesis via TTSEngine, and
          pushes resulting audio chunks onto speech_q.
"""
# AUTHOR          : AI-Generated (Claude Sonnet)
# GENERATED_DATE  : 2026-07-09
# REVIEW_REQUIRED : Yes
# REVIEW_STATUS   : Pending

import logging
import queue
import threading

from src.speech_synthesizer.tts_engine import TTSEngine


class SynthWorker:
    """Consumes text_q, synthesizes speech via TTSEngine, and feeds speech_q.

    `run()` is the target of a caller-owned daemon thread. The sentinel
    (`None`) on text_q signals shutdown: it is drained, forwarded to
    speech_q (so PlaybackWorker also knows to exit), and the loop returns.
    """

    def __init__(
        self,
        text_q: "queue.Queue[str | None]",
        speech_q: "queue.Queue[bytes | None]",
        tts_engine: TTSEngine,
        speech_queue_empty: threading.Event,
    ) -> None:
        """Store references to the shared queues, engine, and empty-signal event."""
        self._text_q = text_q
        self._speech_q = speech_q
        self._tts_engine = tts_engine
        self._speech_queue_empty = speech_queue_empty
        self._log = logging.getLogger(self.__class__.__name__)

    def run(self) -> None:
        """Loop: text_q.get() -> synthesize -> speech_q.put_nowait(), until sentinel."""
        while True:
            item = self._text_q.get()
            try:
                if item is None:
                    self._forward_sentinel()
                    break
                self._synthesize_item(item)
            finally:
                self._text_q.task_done()

        self._log.info("SynthWorker exiting")

    def _synthesize_item(self, text: str) -> None:
        """Synthesize one text item and push each resulting chunk onto speech_q.

        Catches any synthesis exception so one bad item never kills the thread.
        """
        try:
            for chunk in self._tts_engine.synthesize(text):
                self._speech_queue_empty.clear()
                try:
                    self._speech_q.put_nowait(chunk)
                except queue.Full:
                    self._log.warning(
                        "speech_q full; dropping audio chunk (%d bytes) for text=%r",
                        len(chunk),
                        text,
                    )
        except Exception as exc:
            self._log.error("Synthesis failed for text=%r: %s", text, exc, exc_info=True)

    def _forward_sentinel(self) -> None:
        """Forward the shutdown sentinel to speech_q so PlaybackWorker also exits.

        The sentinel must get through even if speech_q is momentarily full, so
        the oldest item is dropped to make room rather than losing the signal.
        """
        try:
            self._speech_q.put_nowait(None)
        except queue.Full:
            try:
                self._speech_q.get_nowait()
            except queue.Empty:
                pass
            self._speech_q.put_nowait(None)
