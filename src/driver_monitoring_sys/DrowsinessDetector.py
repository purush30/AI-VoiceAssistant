"""
Module  : DrowsinessDetector.py
Package : src.driver_monitoring_sys
Purpose : Real-time driver drowsiness detection via eye-blink EAR thresholding
          using MediaPipe Face Mesh; delivers alerts via a caller-supplied callback.
"""
# AUTHOR          : AI-Generated (Claude Sonnet)
# GENERATED_DATE  : 2026-07-08
# REVIEW_REQUIRED : Yes
# REVIEW_STATUS   : Pending

from collections import deque
import csv
from dataclasses import dataclass
import logging
from pathlib import Path
import sys
import threading
import time
from typing import Callable, TextIO

import cv2
import mediapipe as mp
import numpy as np

if __package__ is None:  # allows `python DrowsinessDetector.py` from within its own folder
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.driver_monitoring_sys.ear_utils import (
    LEFT_EYE_INDICES,
    RIGHT_EYE_INDICES,
    EarSmoother,
    average_ear,
    eye_aspect_ratio,
    landmarks_to_pixel_coords,
)
from src.driver_monitoring_sys.vision_config import VisionConfig


class ConfigValidationError(ValueError):
    """Raised when a VisionConfig instance (or one of its field values) is invalid."""


class CallbackConfigError(ValueError):
    """Raised when the on_drowsy callback is missing or not callable."""


class CameraInitError(RuntimeError):
    """Raised when the configured camera cannot be opened."""


@dataclass
class DrowsyEvent:
    """Snapshot of detector state at the moment a drowsiness alert fires."""

    timestamp: float
    frame_idx: int
    closed_frame_counter: int
    frame_ear: float
    blink_count: int
    blink_rate_bpm: float


DrowsyCallback = Callable[[DrowsyEvent], None]

# Eye state labels emitted per frame (§5.5, §5.2.4).
STATE_OPEN: str = "OPEN"
STATE_CLOSED: str = "CLOSED"
STATE_NO_FACE: str = "NO_FACE"


class DrowsinessDetector:
    """Detects driver drowsiness from webcam video via eye-blink EAR thresholding.

    Opens a camera, runs MediaPipe Face Mesh per frame, computes the Eye Aspect
    Ratio (EAR) for both eyes, classifies each frame OPEN/CLOSED/NO_FACE, and
    raises a drowsiness alert via `on_drowsy` once sustained closure reaches
    `config.closed_frames_thresh`. Also tracks blink count/rate and writes a
    per-frame CSV log.

    Owns its own execution: `__init__` starts the detection loop on a
    dedicated daemon thread (`drowsiness_detector_thrd`) before returning, and
    `stop()` signals and joins that thread — there is no separate `run()`/
    `start()` call for the caller to make.
    """

    # --- Class-level constants ---
    EAR_SMOOTHING_WINDOW: int = 3
    MAX_RECONNECT_RETRIES: int = 3
    RECONNECT_BACKOFF_S: float = 1.0
    BLINK_RATE_WINDOW_S: float = 60.0
    FPS_WARNING_RATIO: float = 0.5
    FPS_WARNING_DURATION_S: float = 5.0
    DISPLAY_QUIT_KEY: str = "q"
    WINDOW_NAME: str = "DrowsinessDetector"
    CSV_FIELDNAMES: tuple[str, ...] = (
        "frame_idx",
        "timestamp",
        "ear_left",
        "ear_right",
        "frame_ear",
        "state",
    )

    def __init__(self, config: VisionConfig, on_drowsy: DrowsyCallback) -> None:
        """Validate config/callback, open the log file/camera, load Face Mesh, and
        start the detection loop on its own daemon thread (§4.3, §5 step 1.7).

        All validation and resource acquisition happens before the thread is
        started, so a construction failure (fail fast) never leaves a
        half-started thread behind — by the time this returns, detection is
        already running.
        """
        self._log = logging.getLogger(self.__class__.__name__)
        self._stop_event = threading.Event()

        self._validate_config(config)
        self._validate_callback(on_drowsy)

        self._config = config
        self._on_drowsy = on_drowsy

        self._log_file: TextIO = self._open_log_file(config.log_file)
        self._csv_writer = csv.DictWriter(self._log_file, fieldnames=self.CSV_FIELDNAMES)
        self._csv_writer.writeheader()

        self._capture = self._open_camera()
        self._face_mesh = self._load_face_mesh()

        self._ear_smoother = EarSmoother(window_size=self.EAR_SMOOTHING_WINDOW)
        self._frame_timestamps: deque[float] = deque(maxlen=max(config.target_fps, 1))
        self._blink_timestamps: deque[float] = deque()
        self._closed_frame_counter = 0
        self._blink_count = 0
        self._drowsy_alert_count = 0
        self._drowsy_alert_active = False
        self._frame_idx = 0
        self._dropped_frame_count = 0
        self._low_fps_since: float | None = None

        self._thread = threading.Thread(
            target=self._run_loop, name="drowsiness_detector_thrd", daemon=True
        )
        self._thread.start()

        self._log.info("DrowsinessDetector started (camera_index=%s)", config.camera_index)

    # --- Public API ---

    def stop(self, timeout: float = 5.0) -> None:
        """Signal the detection thread to stop and join it (§4.3).

        Runs the full shutdown sequence (camera release, log close, run
        summary) before returning. Logs a WARNING if the thread doesn't
        terminate within `timeout`.
        """
        self._stop_event.set()
        self._thread.join(timeout)
        if self._thread.is_alive():
            self._log.warning("drowsiness_detector_thrd did not terminate within timeout")

    # --- Private helpers: detection loop ---

    def _run_loop(self) -> None:
        """Run the per-frame capture loop until stopped, disconnected, or 'q'.

        Runs on `drowsiness_detector_thrd` (started from `__init__`); shutdown
        is triggered via `stop()`, a camera disconnect, or 'q' in display mode.
        """
        start_time = time.monotonic()
        try:
            while not self._stop_event.is_set():
                frame = self._read_frame()
                if frame is None:
                    break
                achieved_fps = self._record_frame_timing()
                self._check_fps(achieved_fps)
                if not self._process_frame(frame):
                    break
        except KeyboardInterrupt:
            self._log.info("Interrupted by user (Ctrl+C)")
        finally:
            self._shutdown(time.monotonic() - start_time)

    # --- Private helpers: validation ---

    def _validate_config(self, config: VisionConfig) -> None:
        """Fail fast (§3.3, §6) on a wrong-type VisionConfig or invalid field values."""
        if not isinstance(config, VisionConfig):
            self._log.critical("config must be a VisionConfig instance, got %r", type(config))
            raise ConfigValidationError("config must be a VisionConfig instance")

        errors: list[str] = []
        if not isinstance(config.camera_index, int) or isinstance(config.camera_index, bool):
            errors.append(
                f"camera_index must be an int, got {type(config.camera_index).__name__}"
            )
        if config.frame_width <= 0:
            errors.append(f"frame_width ({config.frame_width}) must be > 0")
        if config.frame_height <= 0:
            errors.append(f"frame_height ({config.frame_height}) must be > 0")
        if config.target_fps <= 0:
            errors.append(f"target_fps ({config.target_fps}) must be > 0")
        if config.ear_threshold <= 0:
            errors.append(f"ear_threshold ({config.ear_threshold}) must be > 0")
        if config.closed_frames_thresh <= 0:
            errors.append(f"closed_frames_thresh ({config.closed_frames_thresh}) must be > 0")
        if not config.log_file:
            errors.append("log_file must be a non-empty path")

        if errors:
            self._log.critical("Invalid VisionConfig: %s", "; ".join(errors))
            raise ConfigValidationError("Invalid VisionConfig: " + "; ".join(errors))

    def _validate_callback(self, on_drowsy: DrowsyCallback) -> None:
        """Fail fast if on_drowsy is missing or not callable (§4.2, §6)."""
        if on_drowsy is None or not callable(on_drowsy):
            self._log.critical("on_drowsy is required and must be callable")
            raise CallbackConfigError("on_drowsy is required and must be callable")

    # --- Private helpers: setup ---

    def _open_log_file(self, log_file: str) -> TextIO:
        """Open the CSV log for writing; raises ConfigValidationError if unwritable."""
        try:
            return open(log_file, "w", newline="", encoding="utf-8")
        except OSError as exc:
            self._log.critical("log_file is not writable: %s (%s)", log_file, exc)
            raise ConfigValidationError(f"log_file is not writable: {log_file}") from exc

    def _open_camera(self) -> cv2.VideoCapture:
        """Open cv2.VideoCapture at config.camera_index and set capture properties."""
        capture = cv2.VideoCapture(self._config.camera_index)
        if not capture.isOpened():
            self._log.critical("Failed to open camera at index %s", self._config.camera_index)
            raise CameraInitError(f"Failed to open camera at index {self._config.camera_index}")

        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self._config.frame_width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self._config.frame_height)
        capture.set(cv2.CAP_PROP_FPS, self._config.target_fps)
        return capture

    def _load_face_mesh(self) -> mp.solutions.face_mesh.FaceMesh:
        """Load MediaPipe Face Mesh once; the same instance is reused across all frames."""
        try:
            face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                refine_landmarks=False,
                max_num_faces=1,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        except Exception as exc:
            self._log.critical("Failed to initialize MediaPipe Face Mesh: %s", exc, exc_info=True)
            raise
        self._log.info("MediaPipe Face Mesh loaded")
        return face_mesh

    # --- Private helpers: capture loop ---

    def _read_frame(self) -> np.ndarray | None:
        """Read one frame; on failure, retry reconnecting up to MAX_RECONNECT_RETRIES times."""
        ok, frame = self._capture.read()
        if ok:
            return frame

        self._dropped_frame_count += 1
        self._log.error("Frame read failed; attempting to reconnect the camera")
        for attempt in range(1, self.MAX_RECONNECT_RETRIES + 1):
            time.sleep(self.RECONNECT_BACKOFF_S * attempt)
            self._capture.release()
            self._capture = cv2.VideoCapture(self._config.camera_index)
            if self._capture.isOpened():
                ok, frame = self._capture.read()
                if ok:
                    self._log.info("Camera reconnected after %d attempt(s)", attempt)
                    return frame
            self._log.error("Reconnect attempt %d/%d failed", attempt, self.MAX_RECONNECT_RETRIES)

        self._log.critical("Camera disconnected; all reconnect attempts failed, aborting run")
        return None

    def _record_frame_timing(self) -> float:
        """Push a timing sample and return the current rolling-window FPS estimate."""
        now = time.monotonic()
        self._frame_timestamps.append(now)
        if len(self._frame_timestamps) < 2:
            return float(self._config.target_fps)
        span = self._frame_timestamps[-1] - self._frame_timestamps[0]
        if span <= 0:
            return float(self._config.target_fps)
        return (len(self._frame_timestamps) - 1) / span

    def _check_fps(self, achieved_fps: float) -> None:
        """Warn if achieved FPS stays below 50% of target for more than 5 seconds."""
        now = time.monotonic()
        if achieved_fps >= self._config.target_fps * self.FPS_WARNING_RATIO:
            self._low_fps_since = None
            return

        if self._low_fps_since is None:
            self._low_fps_since = now
        elif now - self._low_fps_since > self.FPS_WARNING_DURATION_S:
            self._log.warning(
                "Achieved FPS (%.1f) below 50%% of target (%d) for over %.0fs",
                achieved_fps,
                self._config.target_fps,
                self.FPS_WARNING_DURATION_S,
            )
            self._low_fps_since = now

    def _process_frame(self, frame: np.ndarray) -> bool:
        """Run one frame through Face Mesh, EAR, classification, tracking, and logging.

        Returns False when the run loop should stop (only possible in display
        mode, when the user presses 'q').
        """
        self._frame_idx += 1
        timestamp = time.time()
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self._face_mesh.process(rgb_frame)

        if not results.multi_face_landmarks:
            self._write_log_row(timestamp, None, None, None, STATE_NO_FACE)
            return self._render(frame, None, STATE_NO_FACE)

        landmarks = results.multi_face_landmarks[0].landmark
        try:
            left_points = landmarks_to_pixel_coords(
                landmarks, LEFT_EYE_INDICES, self._config.frame_width, self._config.frame_height
            )
            right_points = landmarks_to_pixel_coords(
                landmarks, RIGHT_EYE_INDICES, self._config.frame_width, self._config.frame_height
            )
            ear_left = eye_aspect_ratio(left_points)
            ear_right = eye_aspect_ratio(right_points)
        except (IndexError, ZeroDivisionError) as exc:
            self._log.error("Landmark extraction failed at frame %d: %s", self._frame_idx, exc)
            return True

        frame_ear = self._ear_smoother.add(average_ear(ear_left, ear_right))
        state = STATE_CLOSED if frame_ear < self._config.ear_threshold else STATE_OPEN

        self._write_log_row(timestamp, ear_left, ear_right, frame_ear, state)
        self._update_tracking(state, frame_ear, timestamp)

        return self._render(frame, (left_points, right_points, frame_ear), state)

    # --- Private helpers: blink / drowsiness tracking ---

    def _update_tracking(self, state: str, frame_ear: float, timestamp: float) -> None:
        """Advance blink/drowsiness counters and fire on_drowsy on the rising edge."""
        if state == STATE_CLOSED:
            self._closed_frame_counter += 1
        else:
            if self._closed_frame_counter > 0:
                self._register_blink(timestamp)
            self._closed_frame_counter = 0
            self._drowsy_alert_active = False

        if (
            self._closed_frame_counter >= self._config.closed_frames_thresh
            and not self._drowsy_alert_active
        ):
            self._drowsy_alert_active = True
            self._trigger_drowsy_alert(frame_ear, timestamp)

    def _register_blink(self, timestamp: float) -> None:
        """Count one blink and record its time for the rolling blink-rate window."""
        self._blink_count += 1
        self._blink_timestamps.append(timestamp)
        cutoff = timestamp - self.BLINK_RATE_WINDOW_S
        while self._blink_timestamps and self._blink_timestamps[0] < cutoff:
            self._blink_timestamps.popleft()

    def _blink_rate_bpm(self) -> float:
        """Rolling blink rate in blinks/min over the last BLINK_RATE_WINDOW_S seconds."""
        return len(self._blink_timestamps) * (60.0 / self.BLINK_RATE_WINDOW_S)

    def _trigger_drowsy_alert(self, frame_ear: float, timestamp: float) -> None:
        """Build a DrowsyEvent, log it, and invoke on_drowsy, isolating any exception it raises."""
        self._drowsy_alert_count += 1
        event = DrowsyEvent(
            timestamp=timestamp,
            frame_idx=self._frame_idx,
            closed_frame_counter=self._closed_frame_counter,
            frame_ear=frame_ear,
            blink_count=self._blink_count,
            blink_rate_bpm=self._blink_rate_bpm(),
        )
        self._log.warning("Drowsiness alert: %s", event)
        try:
            self._on_drowsy(event)
        except Exception as exc:
            self._log.error("on_drowsy callback raised an exception: %s", exc, exc_info=True)

    # --- Private helpers: logging / display ---

    def _write_log_row(
        self,
        timestamp: float,
        ear_left: float | None,
        ear_right: float | None,
        frame_ear: float | None,
        state: str,
    ) -> None:
        """Append one row to the per-frame CSV log."""
        self._csv_writer.writerow(
            {
                "frame_idx": self._frame_idx,
                "timestamp": timestamp,
                "ear_left": ear_left,
                "ear_right": ear_right,
                "frame_ear": frame_ear,
                "state": state,
            }
        )

    def _render(
        self,
        frame: np.ndarray,
        eye_data: tuple[list[tuple[float, float]], list[tuple[float, float]], float] | None,
        state: str,
    ) -> bool:
        """Optionally draw overlays and show the frame; returns False if 'q' was pressed."""
        if not self._config.display:
            return True

        if eye_data is not None:
            left_points, right_points, frame_ear = eye_data
            for point in (*left_points, *right_points):
                cv2.circle(frame, (int(point[0]), int(point[1])), 2, (0, 255, 0), -1)
            cv2.putText(
                frame,
                f"EAR: {frame_ear:.2f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 255, 255),
                2,
            )

        cv2.putText(frame, state, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        if self._drowsy_alert_active:
            cv2.putText(
                frame,
                "DROWSINESS ALERT",
                (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2,
            )

        cv2.imshow(self.WINDOW_NAME, frame)
        return cv2.waitKey(1) & 0xFF != ord(self.DISPLAY_QUIT_KEY)

    def _shutdown(self, elapsed_s: float) -> None:
        """Release the camera/windows, close the log file, and print a run summary."""
        self._capture.release()
        if self._config.display:
            cv2.destroyAllWindows()
        self._log_file.close()

        avg_fps = self._frame_idx / elapsed_s if elapsed_s > 0 else 0.0
        self._log.info(
            "Run summary: frames=%d avg_fps=%.1f blinks=%d drowsy_alerts=%d dropped_frames=%d",
            self._frame_idx,
            avg_fps,
            self._blink_count,
            self._drowsy_alert_count,
            self._dropped_frame_count,
        )
