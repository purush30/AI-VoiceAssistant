# TASK.md — DrowsinessDetector.py

## 1. Overview

`DrowsinessDetector.py` implements real-time driver drowsiness detection based on
eye blink rate. The module reads frames from a camera source, detects facial
landmarks, isolates the eye regions, computes the Eye Aspect Ratio (EAR) per
frame, and classifies each frame's eye state as **OPEN** or **CLOSED**. Sustained
closure over a configurable number of consecutive frames is used to raise a
drowsiness alert, which is delivered to the caller via a registered callback.
The pipeline must sustain ~30 FPS on CPU, so a lightweight facial-landmark API
(MediaPipe Face Mesh) is mandated over heavier alternatives (e.g., dlib
68-point HOG/CNN detector).

Reference coding conventions: `./.claude/skills/coding-standard/SKILL.md`

---

## 2. Deliverables

Module source files are generated under `./src/DriverMonitoringSystem/`.
`requirements.txt` and `config.json` are **project-level** files (repo root),
shared across modules, not module-local.

| # | File | Location | Description |
|---|------|----------|-------------|
| 1 | `DrowsinessDetector.py` | `./src/DriverMonitoringSystem/` | Main module: camera capture, landmark detection, EAR computation, per-frame eye-state classification, drowsiness alert logic, callback dispatch |
| 2 | `ear_utils.py` | `./src/DriverMonitoringSystem/` | EAR math helper: landmark indexing, EAR formula, smoothing |
| 3 | `vision_config.py` | `./src/DriverMonitoringSystem/` | `VisionConfig` dataclass definition (no file-loading logic — see Section 3) |
| 4 | Unit test stub `test_ear_utils.py` | `./src/DriverMonitoringSystem/` | Validates EAR formula against known landmark fixtures |
| 5 | `requirements.txt` | project root (`./`) | Pinned dependencies (`opencv-python`, `mediapipe`, `numpy`) — appended to/shared with other modules, not module-local |
| 6 | `config.json` | project root (`./`) | Project-wide config; contains a `driver_monitoring` (or similar) section with the drowsiness-detector defaults — appended to/shared with other modules' config sections |

Resulting layout:

```
./
├── requirements.txt
├── config/config.json
└── src/
    └── dirver_monitoring_sys/
        ├── DrowsinessDetector.py
        ├── ear_utils.py
        ├── vision_config.py
        └── test_ear_utils.py
```

---

## 3. Configuration — `VisionConfig`

CLI arguments are removed. All runtime parameters are now sourced from a
`VisionConfig` structure. `DrowsinessDetector.py` does **not** read
`config.json` or do any file I/O for configuration — it only consumes an
already-populated `VisionConfig` instance passed in by the caller at
construction time. Parsing the project-level `config.json` and building the
`VisionConfig` is entirely the caller's responsibility.

### 3.1. `VisionConfig` fields

`vision_config.py` defines the dataclass only (fields + defaults); it has no
file-loading/parsing logic.

| Field | Type | Default | Description |
|---|---|---|---|
| `camera_index` | int | `0` | OS camera/port index to open (`cv2.VideoCapture`) |
| `frame_width` | int | `640` | Capture frame width |
| `frame_height` | int | `480` | Capture frame height |
| `target_fps` | int | `30` | Target capture/processing FPS |
| `ear_threshold` | float | `0.21` | EAR value below which eye is considered closed |
| `closed_frames_thresh` | int | `15` | Consecutive closed-eye frames before drowsiness alert (≈0.5s @30fps) |
| `display` | bool | `false` | Show annotated live video window (debug/demo mode) |
| `log_file` | str | `"drowsiness_log.csv"` | Path to per-frame EAR/state log output |
| `headless` | bool | `false` | Disable any GUI window; run as background service |

The dataclass-level defaults above are used only if the caller constructs a
`VisionConfig` with fields omitted; they are a convenience, not a loading
mechanism.

### 3.2. Relationship to project-level `config.json`

The project-root `config.json` (Section 2) is expected to hold a section
(e.g. `driver_monitoring`) with these same keys. Reading that file,
extracting the relevant section, and constructing the `VisionConfig` happens
in caller code outside this module — out of scope for `DrowsinessDetector.py`
itself.

### 3.3. Validation

`DrowsinessDetector.__init__` still validates the `VisionConfig` instance it
receives (regardless of who built it): negative or zero thresholds,
unwritable `log_file` path, invalid `camera_index` type, etc. all raise a
`Critical`-severity error at construction time — before the capture loop
starts — matching prior "fail fast" behavior. The module does not fall back
to silently patching invalid values.

---

## 4. Callback Interface

`DrowsinessDetector` accepts a caller-supplied callback at construction time.
The callback is the sole mechanism for communicating a drowsiness alert to
the caller; there is no polling/return-value based interface for this event.

### 4.1. Signature

```python
DrowsyCallback = Callable[[DrowsyEvent], None]
```

```python
@dataclass
class DrowsyEvent:
    timestamp: float          # event time (epoch seconds)
    frame_idx: int            # frame index at which alert triggered
    closed_frame_counter: int # consecutive closed-eye frame count at trigger
    frame_ear: float          # EAR value at trigger frame
    blink_count: int          # cumulative blink count so far in this run
    blink_rate_bpm: float     # rolling blink rate (blinks/min) at trigger
```

### 4.2. Construction

```python
detector = DrowsinessDetector(
    config: VisionConfig,   # caller-populated instance, not a file path
    on_drowsy: DrowsyCallback,
)
```

- `on_drowsy` is required (not optional). If `None` or non-callable is
  passed, raise `Critical` error at construction time (fail fast, same
  severity class as the old "invalid CLI argument" case).
- The callback is invoked exactly once per rising edge of the drowsiness
  condition — i.e., once when `closed_frame_counter` first reaches
  `closed_frames_thresh`, not on every subsequent frame while still closed.
  A new alert may fire again only after the eye state returns to `OPEN`
  (blink/reset) and closure re-accumulates to the threshold.
- The callback runs synchronously on the capture-loop thread. It must
  return quickly (no blocking I/O); if the caller needs async handling
  (e.g., a queue, hardware actuation trigger) it is the caller's
  responsibility to hand off from within the callback.
- Exceptions raised inside the callback are caught, logged as `Major`
  errors, and do **not** crash the capture loop.

### 4.3. Own Thread — Started at Construction, Stopped at Shutdown

`DrowsinessDetector` owns its detection loop's execution: the caller never
starts or drives it manually.

- The capture/detection loop (§5, steps 2–7) runs on a dedicated internal
  daemon thread (`drowsiness_detector_thrd`) that `__init__` creates and
  starts itself, **after** all fail-fast setup (§5 steps 1.1–1.6) has
  succeeded — so a construction failure never leaves a half-started thread
  behind, and a successfully-constructed `DrowsinessDetector` is always
  already running.
- There is no public `run()`/`start()` method for the caller to call — by
  the time `DrowsinessDetector(config, on_drowsy)` returns, frames are
  already being captured and processed on that thread.
- **Shutdown** is explicit: `detector.stop(timeout: float = 5.0) -> None`
  signals the thread to stop (checked once per frame) and blocks (joins)
  until it exits or `timeout` elapses, logging a `WARNING` if it doesn't
  terminate in time. The caller (e.g. the Orchestrator) calls `stop()` once,
  when the application is closing/terminating, pairing the implicit start
  with an explicit, deterministic stop rather than relying on interpreter
  teardown to release the camera/log file.
- The thread being a daemon means the process can still exit even if
  `stop()` is never called, but `stop()` is the normal/expected shutdown
  path — it runs the full shutdown sequence (§5 step 8) before returning.
- The existing non-`stop()` exit paths (camera disconnect after exhausted
  reconnect retries, `Ctrl+C` if the thread ever ran in the main thread of a
  standalone script, or `q` in display mode) still end the loop on their
  own; `stop()` is an additional, caller-driven trigger, not a replacement
  for them.

**Known limitation — `config.display=True` and the process's true main
thread:** all `cv2` GUI calls (`namedWindow`/`imshow`/`waitKey`/
`destroyAllWindows`) run on `drowsiness_detector_thrd`, consistently on that
one thread, which is required for correctness — this OpenCV/Qt build's
cross-thread `imshow` is actually broken (an `invokeMethod` signature
mismatch silently drops every frame if the window is instead created on a
different thread, confirmed while investigating this). As a side effect,
because that thread is not the interpreter's main thread, harmless
`QObject`/`QFontDatabase` warnings can print from Qt during process exit —
they don't affect detection, logging, the callback, or frame rendering
during a run. A fully correct fix (GUI on the true main thread, frames
handed off from `drowsiness_detector_thrd`) would require the caller to
pump that main-thread loop itself, which conflicts with the "no separate
call for the caller" contract above — out of scope unless that contract is
revisited. `display` remains a debug/demo aid, not a production path.

---

## 5. Functional Logic (Step-by-Step)

1. **Initialization**
   1.1. Accept the caller-supplied `VisionConfig` instance (already
        populated); validate its field values (Section 3.3).
   1.2. Validate `on_drowsy` callback is callable; fail fast if not.
   1.3. Open camera via `cv2.VideoCapture(config.camera_index)`; set
        width/height/FPS capture properties from `VisionConfig`.
   1.4. Verify camera opened successfully; raise `Critical` error and exit
        if not.
   1.5. Initialize MediaPipe Face Mesh (`refine_landmarks=False`,
        `max_num_faces=1`, `min_detection_confidence=0.5`,
        `min_tracking_confidence=0.5`) as a singleton instance — model
        loaded once, reused per frame.
   1.6. Initialize rolling state: `closed_frame_counter = 0`,
        `blink_count = 0`, `drowsy_alert_active = False`.
   1.7. Start the internal `drowsiness_detector_thrd` daemon thread running
        steps 2–8 below (§4.3). This is the last step of `__init__` — once
        it returns, detection is already running.

2. **Per-Frame Capture Loop** (runs on `drowsiness_detector_thrd` until
   `stop()` is called, the camera disconnects, or — in display mode — `q`
   is pressed)
   2.1. Read frame via `cap.read()`. On failure, log `Major` error, attempt
        reconnect (up to 3 retries), else abort.
   2.2. Convert frame BGR → RGB (MediaPipe requirement).
   2.3. Run Face Mesh inference on the frame.
   2.4. If no face detected: emit frame result `{state: "NO_FACE", ear: None}`,
        continue to next frame (do not increment closed counter).

3. **Eye Landmark Extraction**
   3.1. From the 468 Face Mesh landmarks, extract the fixed index sets for
        left eye and right eye (6 points each, matching the classic EAR
        landmark scheme).
   3.2. Convert normalized landmark coordinates to pixel coordinates using
        frame width/height.

4. **EAR Computation**
   4.1. For each eye, compute:
        `EAR = (‖p2-p6‖ + ‖p3-p5‖) / (2 * ‖p1-p4‖)`
   4.2. Average left and right EAR → `frame_ear`.
   4.3. Apply a light temporal smoothing (e.g., moving average over last 3
        frames) to reduce landmark jitter noise.

5. **Per-Frame Eye State Classification**
   5.1. If `frame_ear < config.ear_threshold` → state = `CLOSED`, else
        state = `OPEN`.
   5.2. Emit per-frame result record:
        `{frame_idx, timestamp, ear_left, ear_right, frame_ear, state}`.
   5.3. Append record to log (CSV at `config.log_file`) and optionally
        print/display.

6. **Blink and Drowsiness Tracking**
   6.1. If state == `CLOSED`: increment `closed_frame_counter`.
   6.2. If state == `OPEN` and previous `closed_frame_counter > 0`:
        register one blink event (`blink_count += 1`), reset
        `closed_frame_counter = 0`, reset `drowsy_alert_active = False`.
   6.3. If `closed_frame_counter >= config.closed_frames_thresh` and
        `drowsy_alert_active` is `False`: set `drowsy_alert_active = True`,
        build a `DrowsyEvent`, and invoke `on_drowsy(event)`. Log the alert
        (CSV + optional console warning) regardless of callback outcome.
   6.4. Compute rolling blink rate (blinks per minute) using a sliding time
        window.

7. **Display (optional, `config.display` only)**
   7.1. Draw eye landmark points and EAR value overlay on the frame.
   7.2. Show `OPEN`/`CLOSED` label and drowsiness alert banner when
        `drowsy_alert_active` is `True`.
   7.3. Render via `cv2.imshow`; exit loop on `q` keypress.

8. **Shutdown**
   8.1. Release camera (`cap.release()`).
   8.2. Close any OpenCV windows.
   8.3. Flush and close log file.
   8.4. Print run summary: total frames processed, average FPS achieved,
        total blinks, total drowsy-alert events (i.e., total callback
        invocations).

---

## 6. Error Handling

| Condition | Severity | Handling |
|---|---|---|
| `VisionConfig` instance not supplied, or wrong type | Critical | Log error, raise `ConfigValidationError` at construction time |
| `VisionConfig` field invalid (bad type, negative threshold, etc.) | Critical | Log error, raise `ConfigValidationError`, exit before capture loop starts |
| `on_drowsy` callback missing or not callable | Critical | Log error, raise `CallbackConfigError` at construction time |
| Exception raised inside `on_drowsy` during a run | Major | Catch, log, continue capture loop (does not propagate) |
| Camera index cannot be opened | Critical | Log error, raise `CameraInitError`, exit process with non-zero code |
| Camera disconnects mid-run | Major | Attempt up to 3 reconnect retries with backoff; abort with logged error if all fail |
| Frame read returns `None`/failure | Major | Skip frame, increment dropped-frame counter, continue loop |
| No face detected in frame | Minor | Emit `NO_FACE` state, continue; do not affect blink/drowsy counters |
| Landmark extraction index out of range (model output mismatch) | Major | Log error with frame index, skip EAR computation for that frame |
| Achieved FPS drops below 50% of `config.target_fps` for >5 sec | Minor | Log performance warning; continue processing |
| `config.log_file` path not writable | Critical | Raise error at startup before entering capture loop |
| MediaPipe model fails to initialize | Critical | Log error, exit process |

---

## 7. Acceptance Criteria

- [ ] All CLI argument parsing is removed; runtime parameters come exclusively from a caller-supplied `VisionConfig` instance passed at construction — the module performs no `config.json` file I/O itself.
- [ ] `DrowsinessDetector.__init__` validates the received `VisionConfig` fields and fails fast (`Critical`) on invalid values, mirroring the old CLI validation rules.
- [ ] `DrowsinessDetector` requires a callable `on_drowsy` callback at construction; construction fails fast if it's missing/invalid.
- [ ] `on_drowsy` fires exactly once per rising edge into the drowsy state (not once per frame while sustained).
- [ ] `DrowsyEvent` passed to the callback includes timestamp, frame index, EAR, closed-frame count, blink count, and blink rate.
- [ ] A callback exception is caught and logged without crashing the capture loop.
- [ ] Camera opens using `config.camera_index`; failure produces a clear, actionable error instead of a silent crash.
- [ ] Face Mesh model is loaded once (singleton) and reused across frames, not reinitialized per frame.
- [ ] Left and right eye landmarks are correctly extracted and mapped to pixel coordinates.
- [ ] EAR is computed per frame using the standard 6-point formula for both eyes and averaged.
- [ ] Every processed frame yields an explicit `OPEN` / `CLOSED` (or `NO_FACE`) classification — no frame silently dropped from output/log.
- [ ] Sustained closed-eye frames beyond `config.closed_frames_thresh` trigger exactly one `on_drowsy` invocation per episode.
- [ ] Blink count and blink-rate-per-minute are tracked and available in the run summary.
- [ ] Pipeline sustains ≥25 FPS average on standard CPU hardware at 640×480 resolution (target 30 FPS).
- [ ] `config.display` mode overlays EAR value, eye state, and drowsiness alert without materially degrading FPS (frame skip logic if needed).
- [ ] Per-frame results are logged to CSV with frame index, timestamp, EAR values, and state.
- [ ] Clean shutdown releases camera and closes log file on normal exit, `Ctrl+C`, or `q` keypress in display mode.
- [ ] `DrowsinessDetector.__init__` starts the detection loop on its own internal daemon thread (`drowsiness_detector_thrd`) before returning — no separate `run()`/`start()` call is needed or exposed.
- [ ] `detector.stop(timeout)` signals that thread to stop and joins it, running the full shutdown sequence (§5 step 8) before returning; a `WARNING` is logged if it doesn't terminate within `timeout`.
- [ ] Module source files are placed under `./src/DriverMonitoringSystem/`; `requirements.txt` and `config.json` are placed/updated at project root, not inside the module folder.
- [ ] Code follows `./.claude/skills/coding-standard/SKILL.md` conventions.

---

## 8. Out of Scope

- Multi-face / multi-driver tracking (only single primary face is handled).
- Head-pose estimation, yawning detection, or PERCLOS-based fatigue scoring beyond simple blink/EAR thresholding.
- Persistent storage/database integration for long-term driver fatigue history.
- Alert delivery mechanisms beyond the `on_drowsy` callback and local log/console (e.g., no SMS, buzzer/hardware actuation, or cloud upload — the callback is intended as the extension point for those, implemented by the caller).
- Model training or fine-tuning of the landmark detector; only inference with a pretrained lightweight model is in scope.
- Night-vision / IR camera handling and low-light image enhancement.
- Auto-calibration of `ear_threshold` per individual driver (a fixed/config-driven threshold is used).