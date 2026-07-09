"""
Module  : MicTranscriber.py
Package : src.transcribe
Purpose : Captures live microphone audio, segments speech via an RMS-threshold
          speaker-state machine, transcribes finished segments with faster-whisper,
          and delivers the text to the caller via a registered callback.
"""
# AUTHOR          : AI-Generated (Claude Sonnet)
# GENERATED_DATE  : 2026-07-08
# REVIEW_REQUIRED : Yes
# REVIEW_STATUS   : Pending

import logging
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Callable

from faster_whisper import WhisperModel
import numpy as np
import sounddevice as sd

if __package__ is None:  # allows `python MicTranscriber.py` from within its own folder
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.transcribe.SpeakerState import SpeakerState
from src.transcribe.TranscriberConfig import TranscriberConfig


class MicTranscriber:
    """Captures microphone audio, detects speech segments via an RMS-threshold state
    machine, transcribes each finished segment with faster-whisper, and delivers the
    text to the caller via a synchronous `on_transcript` callback.

    Runs three daemon threads (capture, state-machine/buffering, transcription)
    connected by two bounded queues (`audio_q`, `transcribe_q`), coordinated by a
    shared `threading.Event`.
    """

    # --- Class-level constants ---
    QUEUE_GET_TIMEOUT_S: float = 0.1
    CAPTURE_JOIN_FRACTION: float = 0.2
    STALL_JITTER_MULTIPLIER: float = 2.0
    INT16_FULL_SCALE: float = 32768.0
    STREAM_DTYPE: str = "int16"

    def __init__(self, config: TranscriberConfig, on_transcript: Callable[[str], None]) -> None:
        """Validate config/callback and allocate queues/state; no threads or stream yet.

        `on_transcript` is invoked synchronously on `transcribe_thrd` once per
        non-empty transcribed segment (including segments drained at shutdown).
        Keep it fast/non-blocking — a slow callback directly delays transcription
        of the next segment.
        """
        if on_transcript is None or not callable(on_transcript):
            raise ValueError("on_transcript is required and must be callable")

        self._config = config
        self._on_transcript = on_transcript
        self._log = logging.getLogger(self.__class__.__name__)

        self._audio_q: queue.Queue[tuple[float, bytes]] = queue.Queue(
            maxsize=config.audio_q_maxsize
        )
        self._transcribe_q: queue.Queue[np.ndarray] = queue.Queue(
            maxsize=config.transcribe_q_maxsize
        )

        self._stop_event = threading.Event()
        self._state_lock = threading.Lock()
        self._current_state = SpeakerState.SILENCE

        self._stream: sd.InputStream | None = None
        self._model: WhisperModel | None = None
        self._model_load_error: Exception | None = None

        self._audio_capture_thread: threading.Thread | None = None
        self._process_thread: threading.Thread | None = None
        self._transcribe_thread: threading.Thread | None = None

        self._dropped_audio_frames = 0

    # --- Public API ---

    def start(self) -> None:
        """Open the microphone stream synchronously, then spawn the pipeline threads.

        The stream is opened here (not inside the capture thread) so an open failure
        raises `RuntimeError` straight out of `start()` before any thread exists.
        """
        self._open_audio_stream()

        self._stop_event.clear()
        self._audio_capture_thread = threading.Thread(
            target=self._capture_audio_loop, name="audio_capture_thread", daemon=True
        )
        self._process_thread = threading.Thread(
            target=self._process_audio_loop, name="process_audio_frame_thrd", daemon=True
        )
        self._transcribe_thread = threading.Thread(
            target=self._transcribe_loop, name="transcribe_thrd", daemon=True
        )
        self._audio_capture_thread.start()
        self._process_thread.start()
        self._transcribe_thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        """Signal shutdown and join threads in capture -> process -> transcribe order.

        This ordering matters: capture must stop producing frames before process
        drains/flushes its buffer, and process's final flush must land in
        transcribe_q before transcribe drains and exits — otherwise buffered
        speech captured just before shutdown would be silently lost.
        """
        self._stop_event.set()

        capture_budget = timeout * self.CAPTURE_JOIN_FRACTION
        remaining = max(timeout - capture_budget, 0.0)
        process_budget = remaining / 2
        transcribe_budget = remaining - process_budget

        stalled: list[str] = []
        for thread, budget in (
            (self._audio_capture_thread, capture_budget),
            (self._process_thread, process_budget),
            (self._transcribe_thread, transcribe_budget),
        ):
            if thread is None:
                continue
            thread.join(budget)
            if thread.is_alive():
                stalled.append(thread.name)

        if stalled:
            self._log.warning("Thread(s) did not terminate within stop(timeout): %s", stalled)

    def get_current_state(self) -> SpeakerState:
        """Thread-safe getter for the current speaker state."""
        with self._state_lock:
            return self._current_state

    # --- Private helpers: setup / shutdown ---

    def _open_audio_stream(self) -> None:
        """Open (or re-open) the input stream; raises RuntimeError on failure."""
        blocksize = int(self._config.sample_rate * self._config.frame_duration_ms / 1000)
        try:
            stream = sd.InputStream(
                samplerate=self._config.sample_rate,
                channels=self._config.channels,
                dtype=self.STREAM_DTYPE,
                blocksize=blocksize,
                device=self._config.input_device_index,
            )
            stream.start()
        except Exception as exc:
            self._log.critical("Failed to open microphone input stream: %s", exc)
            raise RuntimeError("Failed to open microphone input stream") from exc
        self._stream = stream

    def _reopen_stream(self) -> bool:
        """Attempt one re-open of the input stream after a read error mid-capture."""
        try:
            if self._stream is not None:
                self._stream.stop()
                self._stream.close()
            self._open_audio_stream()
            return True
        except RuntimeError:
            return False

    def _set_current_state(self, state: SpeakerState) -> None:
        """Thread-safe setter for the current speaker state; logs on transition."""
        with self._state_lock:
            previous = self._current_state
            self._current_state = state
        if state is not previous:
            # self._log.info("Speaker state transition: %s -> %s", previous.value, state.value)
            pass

    # --- Private helpers: audio_capture_thread ---

    def _capture_audio_loop(self) -> None:
        """Continuously read mic frames of frame_duration_ms and push them to audio_q."""
        assert self._stream is not None, "start() must open the stream before this thread runs"
        blocksize = int(self._config.sample_rate * self._config.frame_duration_ms / 1000)
        reopen_attempted = False
        try:
            while not self._stop_event.is_set():
                try:
                    frame, overflowed = self._stream.read(blocksize)
                except Exception as exc:
                    self._log.error("Audio stream read error: %s", exc)
                    if reopen_attempted or not self._reopen_stream():
                        self._log.critical(
                            "Audio stream failed to recover after re-open; stopping."
                        )
                        self._stop_event.set()
                        break
                    reopen_attempted = True
                    continue
                if overflowed:
                    self._log.debug("Input stream overflow detected")
                timestamp = time.monotonic()
                self._enqueue_audio_frame(timestamp, frame.tobytes())
        finally:
            if self._stream is not None:
                self._stream.stop()
                self._stream.close()
            self._log.info("audio_capture_thread exiting")

    def _enqueue_audio_frame(self, timestamp: float, frame_bytes: bytes) -> None:
        """Push a captured frame to audio_q, dropping the oldest frame if full."""
        try:
            self._audio_q.put_nowait((timestamp, frame_bytes))
        except queue.Full:
            try:
                self._audio_q.get_nowait()
            except queue.Empty:
                pass
            self._dropped_audio_frames += 1
            self._log.warning(
                "audio_q full; dropped oldest frame (total dropped=%d)",
                self._dropped_audio_frames,
            )
            try:
                self._audio_q.put_nowait((timestamp, frame_bytes))
            except queue.Full:
                pass

    # --- Private helpers: process_audio_frame_thrd ---

    def _process_audio_loop(self) -> None:
        """Consume audio_q, run the RMS speaker-state machine, and flush segments."""
        buffer: list[bytes] = []
        low_rms_elapsed_ms = 0.0
        last_frame_ts: float | None = None

        while not self._stop_event.is_set():
            try:
                timestamp, frame_bytes = self._audio_q.get(timeout=self.QUEUE_GET_TIMEOUT_S)
            except queue.Empty:
                continue
            last_frame_ts = self._check_capture_stall(timestamp, last_frame_ts)
            low_rms_elapsed_ms = self._process_frame(frame_bytes, buffer, low_rms_elapsed_ms)

        self._drain_audio_queue_on_shutdown(buffer, low_rms_elapsed_ms)
        self._log.info("process_audio_frame_thrd exiting")

    def _check_capture_stall(self, timestamp: float, last_frame_ts: float | None) -> float:
        """Log a DEBUG message if the gap since the previous frame suggests capture jitter."""
        if last_frame_ts is not None:
            gap_ms = (timestamp - last_frame_ts) * 1000
            if gap_ms > self.STALL_JITTER_MULTIPLIER * self._config.frame_duration_ms:
                self._log.debug("Capture thread gap of %.1fms detected", gap_ms)
        return timestamp

    def _process_frame(
        self, frame_bytes: bytes, buffer: list[bytes], low_rms_elapsed_ms: float
    ) -> float:
        """Advance the speaker-state machine by one frame; returns the updated low-RMS timer."""
        frame_samples = np.frombuffer(frame_bytes, dtype=np.int16)
        rms = float(np.sqrt(np.mean(frame_samples.astype(np.float64) ** 2)))
        state = self.get_current_state()

        if rms >= self._config.rms_threshold:
            if state in (SpeakerState.SILENCE, SpeakerState.PAUSED):
                buffer.clear()
                buffer.append(frame_bytes)
                self._set_current_state(SpeakerState.STARTED_SPEAKING)
            elif state is SpeakerState.STARTED_SPEAKING:
                buffer.append(frame_bytes)
                self._set_current_state(SpeakerState.SPEAKING)
            else:  # SPEAKING
                buffer.append(frame_bytes)
            return 0.0

        low_rms_elapsed_ms += self._config.frame_duration_ms
        if state in (SpeakerState.STARTED_SPEAKING, SpeakerState.SPEAKING):
            # Trailing low-RMS frames are kept so the flushed segment isn't clipped (see §5.3.1).
            buffer.append(frame_bytes)

        if (
            state in (SpeakerState.STARTED_SPEAKING, SpeakerState.SPEAKING)
            and self._config.pause_threshold_ms
            <= low_rms_elapsed_ms
            < self._config.silence_threshold_ms
        ):
            self._set_current_state(SpeakerState.PAUSED)
            self._flush_buffer(buffer)

        if low_rms_elapsed_ms >= self._config.silence_threshold_ms:
            self._set_current_state(SpeakerState.SILENCE)
            self._flush_buffer(buffer)  # no-op if the PAUSED step above already flushed

        return low_rms_elapsed_ms

    def _flush_buffer(self, buffer: list[bytes]) -> None:
        """Push a copy of the buffered segment to transcribe_q and clear the buffer."""
        if not buffer:
            return
        segment = np.frombuffer(b"".join(buffer), dtype=np.int16).astype(np.float32)
        segment /= self.INT16_FULL_SCALE
        try:
            self._transcribe_q.put_nowait(segment)
        except queue.Full:
            self._log.warning("transcribe_q full; dropping segment (%d samples)", len(segment))
        buffer.clear()

    def _drain_audio_queue_on_shutdown(
        self, buffer: list[bytes], low_rms_elapsed_ms: float
    ) -> None:
        """Drain any frames left in audio_q on shutdown, then flush a pending buffer."""
        while True:
            try:
                _, frame_bytes = self._audio_q.get_nowait()
            except queue.Empty:
                break
            low_rms_elapsed_ms = self._process_frame(frame_bytes, buffer, low_rms_elapsed_ms)
        self._flush_buffer(buffer)

    # --- Private helpers: transcribe_thrd ---

    def _transcribe_loop(self) -> None:
        """Lazy-load the Whisper model once, then transcribe segments from transcribe_q."""
        try:
            self._model = WhisperModel(
                self._config.model_size,
                device=self._config.device,
                compute_type=self._config.compute_type,
            )
            self._log.info("Whisper model '%s' loaded", self._config.model_size)
        except Exception as exc:
            self._log.critical("Failed to load Whisper model: %s", exc)
            self._model_load_error = exc
            self._stop_event.set()
            return

        while not self._stop_event.is_set() or not self._transcribe_q.empty():
            try:
                segment = self._transcribe_q.get(timeout=self.QUEUE_GET_TIMEOUT_S)
            except queue.Empty:
                continue
            self._transcribe_segment(segment)

        self._log.info("transcribe_thrd exiting")

    def _transcribe_segment(self, segment: np.ndarray) -> None:
        """Discard near-empty segments as noise; otherwise transcribe and log the text."""
        duration_ms = (len(segment) / self._config.sample_rate) * 1000
        if duration_ms < self._config.min_segment_duration_ms:
            self._log.debug(
                "Discarding segment shorter than min_segment_duration_ms (%.1fms < %dms)",
                duration_ms,
                self._config.min_segment_duration_ms,
            )
            return

        assert self._model is not None, "_transcribe_loop must load the model before this call"
        try:
            whisper_segments, _ = self._model.transcribe(
                segment, language=self._config.language, beam_size=1
            )
            text = "".join(piece.text for piece in whisper_segments)
        except Exception as exc:
            self._log.error("Transcription failed: %s", exc, exc_info=True)
            return

        if not text.strip():
            return

        self._log.info("Transcribed: %s", text)
        try:
            self._on_transcript(text)
        except Exception as exc:
            self._log.error("on_transcript callback raised an exception: %s", exc, exc_info=True)
