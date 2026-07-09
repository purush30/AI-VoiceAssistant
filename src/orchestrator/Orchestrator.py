"""
Module  : Orchestrator.py
Package : src.orchestrator
Purpose : Singleton central coordinator that loads config, owns inter-component
          queues, and manages the start/stop lifecycle of managed components.
"""
# AUTHOR          : AI-Generated (Claude Sonnet)
# GENERATED_DATE  : 2026-07-08
# REVIEW_REQUIRED : Yes
# REVIEW_STATUS   : Pending

import json
import logging
import queue
import sys
import threading
from pathlib import Path

if __package__ is None:  # allows `python Orchestrator.py` from within its own folder
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.driver_monitoring_sys.DrowsinessDetector import DrowsinessDetector, DrowsyEvent
from src.driver_monitoring_sys.vision_config import VisionConfig
from src.transcribe.MicTranscriber import MicTranscriber
from src.transcribe.TranscriberConfig import TranscriberConfig


class Orchestrator:
    """Singleton central coordinator for the in-car voice assistant.

    Owns the lifecycle of all managed components (currently the Transcriber,
    `MicTranscriber`, and the `DrowsinessDetector`) and the inter-component
    queues/callbacks that move data between them (currently only
    `transcribe_q`). `MicTranscriber` delivers text via a synchronous
    `on_transcript` callback rather than owning an output queue of its own
    (see its TASK.md §5.6) — `_on_transcript` below is the bridge that feeds
    that callback into this Orchestrator-owned `transcribe_q`. `DrowsinessDetector`
    similarly delivers alerts via a synchronous `on_drowsy` callback (see its
    TASK.md §4); `_on_drowsy` below just logs it — no queue is needed since no
    further processing is implemented yet (see TASK.md §9).
    """

    # --- Class-level constants ---
    CONFIG_PATH: Path = Path(__file__).resolve().parents[2] / "config" / "config.json"
    CONFIG_TRANSCRIBER_KEY: str = "Transcriber"
    CONFIG_VISION_KEY: str = "Vision"
    TRANSCRIBE_Q_MAXSIZE: int = 50
    QUEUE_GET_TIMEOUT_S: float = 0.1

    _instance: "Orchestrator | None" = None
    _instance_lock = threading.Lock()

    def __new__(cls) -> "Orchestrator":
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
            else:
                logging.getLogger(cls.__name__).warning(
                    "Orchestrator already instantiated; returning the existing singleton "
                    "instance instead of creating a new one."
                )
            return cls._instance

    def __init__(self) -> None:
        """No-op past the first call — the singleton is only ever initialized once."""
        if getattr(self, "_initialized", False):
            return
        self._initialized = True

        self._log = logging.getLogger(self.__class__.__name__)
        self._transcribe_q: queue.Queue[str] | None = None
        self._transcriber: MicTranscriber | None = None
        self._consumer_thread: threading.Thread | None = None
        self._vision_detector: DrowsinessDetector | None = None
        self._stop_event = threading.Event()
        self._started = False

    # --- Public API ---

    def start(self) -> None:
        """Load config, wire components/queues, and start all threads (TASK.md §6.1)."""
        if self._started:
            self._log.warning("start() called but Orchestrator is already running; ignoring.")
            return

        config_dict = self._load_config()
        transcriber_config = TranscriberConfig.from_dict(config_dict[self.CONFIG_TRANSCRIBER_KEY])
        vision_config = self._build_vision_config(config_dict[self.CONFIG_VISION_KEY])

        self._transcribe_q = queue.Queue(maxsize=self.TRANSCRIBE_Q_MAXSIZE)

        try:
            self._transcriber = MicTranscriber(
                transcriber_config, on_transcript=self._on_transcript
            )
        except Exception as exc:
            self._log.critical("Failed to instantiate Transcriber: %s", exc, exc_info=True)
            raise
        self._log.info("Transcriber instantiated")

        try:
            # DrowsinessDetector starts its own drowsiness_detector_thrd internally as
            # the last step of __init__ (its TASK.md §4.3) — construction is startup.
            # Done before any thread here is started, so a failure truly leaves none running.
            self._vision_detector = DrowsinessDetector(vision_config, on_drowsy=self._on_drowsy)
        except Exception as exc:
            self._log.critical("Failed to instantiate DrowsinessDetector: %s", exc, exc_info=True)
            raise
        self._log.info("DrowsinessDetector started")

        self._stop_event.clear()
        self._consumer_thread = threading.Thread(
            target=self._transcribe_consumer_loop, name="transcribe_consumer_thrd", daemon=True
        )
        self._consumer_thread.start()
        self._log.info("transcribe_consumer_thrd started")

        self._transcriber.start()
        self._log.info("Transcriber started")

        self._started = True
        self._log.info("Orchestrator startup complete")

    def stop(self, timeout: float = 5.0) -> None:
        """Stop Transcriber, DrowsinessDetector, then the transcribe_q consumer (TASK.md §6.2).

        Transcriber must be fully stopped first so it can no longer push items
        into transcribe_q; only then is the consumer told to stop, so it drains
        whatever Transcriber flushed during its own shutdown. DrowsinessDetector
        has no downstream queue consumer, so its stop/join can happen at any
        point relative to the transcribe_q shutdown steps.
        """
        if not self._started:
            self._log.warning("stop() called but Orchestrator was never started; ignoring.")
            return

        assert self._transcriber is not None
        self._transcriber.stop(timeout=timeout)
        self._log.info("Transcriber stopped")

        assert self._vision_detector is not None
        self._vision_detector.stop(timeout=timeout)
        self._log.info("DrowsinessDetector stopped")

        self._stop_event.set()
        assert self._consumer_thread is not None
        self._consumer_thread.join(timeout)
        if self._consumer_thread.is_alive():
            self._log.warning("transcribe_consumer_thrd did not terminate within timeout")

        self._started = False
        self._log.info("Orchestrator shutdown complete")

    # --- Private helpers: config ---

    def _load_config(self) -> dict:
        """Read and parse config/config.json; raises RuntimeError if missing/malformed/incomplete.
        """
        try:
            with open(self.CONFIG_PATH, "r", encoding="utf-8") as config_file:
                config_dict = json.load(config_file)
        except (OSError, json.JSONDecodeError) as exc:
            self._log.critical("Failed to load config file %s: %s", self.CONFIG_PATH, exc)
            raise RuntimeError(f"Failed to load config file: {self.CONFIG_PATH}") from exc

        for required_key in (self.CONFIG_TRANSCRIBER_KEY, self.CONFIG_VISION_KEY):
            if required_key not in config_dict:
                self._log.critical("'%s' node missing from %s", required_key, self.CONFIG_PATH)
                raise RuntimeError(f"'{required_key}' node missing from {self.CONFIG_PATH}")

        return config_dict

    def _build_vision_config(self, node: dict) -> VisionConfig:
        """Build a VisionConfig from the config's Vision node.

        `vision_config.py` has no file-loading logic of its own (see the
        DrowsinessDetector TASK.md §3), so this mapping — including the
        `input_device_index` -> `camera_index` rename and the `"true"`/`"false"`
        string -> bool coercion for `display`/`headless` — lives here.
        """
        kwargs = {}
        if "input_device_index" in node:
            kwargs["camera_index"] = node["input_device_index"]
        for key in (
            "frame_width",
            "frame_height",
            "target_fps",
            "ear_threshold",
            "closed_frames_thresh",
            "log_file",
        ):
            if key in node:
                kwargs[key] = node[key]
        for key in ("display", "headless"):
            if key in node:
                kwargs[key] = self._parse_bool(node[key])

        return VisionConfig(**kwargs)

    @staticmethod
    def _parse_bool(value: object) -> bool:
        """Coerce a config value (bool, or a 'true'/'false' string) to bool."""
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() == "true"

    # --- Private helpers: transcribe_q bridge / consumer ---

    def _on_transcript(self, text: str) -> None:
        """Bridge passed to MicTranscriber as `on_transcript`; feeds transcribe_q.

        Runs synchronously on Transcriber's own transcribe_thrd, so it must stay
        fast/non-blocking — a bounded `put_nowait` satisfies that.
        """
        assert self._transcribe_q is not None
        try:
            self._transcribe_q.put_nowait(text)
        except queue.Full:
            self._log.warning("transcribe_q full; dropping transcript")

    # --- Private helpers: drowsiness alert callback ---

    def _on_drowsy(self, event: DrowsyEvent) -> None:
        """Callback passed to DrowsinessDetector as `on_drowsy`; logs the event for now.

        Runs synchronously on drowsiness_detector_thrd (must stay fast — see
        TASK.md §5.2). No routing/alerting/actuation is implemented yet
        (TASK.md §9); a later task will define that.
        """
        self._log.warning("Drowsiness detected: %s", event)

    def _transcribe_consumer_loop(self) -> None:
        """Consume transcribe_q and log each item until stopped, draining on shutdown.

        Any unhandled exception here is caught so this thread exits without taking
        down Transcriber or the rest of Orchestrator (transcripts are dropped, not
        crashed — see TASK.md §8 row 4).
        """
        assert self._transcribe_q is not None
        try:
            while not self._stop_event.is_set():
                try:
                    text = self._transcribe_q.get(timeout=self.QUEUE_GET_TIMEOUT_S)
                except queue.Empty:
                    continue
                self._log.info("Transcribed: %s", text)

            while True:
                try:
                    text = self._transcribe_q.get_nowait()
                except queue.Empty:
                    break
                self._log.info("Transcribed: %s", text)
        except Exception as exc:
            self._log.error(
                "transcribe_consumer_thrd raised an unhandled exception; thread exiting: %s",
                exc,
                exc_info=True,
            )
            return

        self._log.info("transcribe_consumer_thrd exiting")
