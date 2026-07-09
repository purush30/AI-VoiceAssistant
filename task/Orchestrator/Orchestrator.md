# Orchestrator - TASK.md

## 1. Objective

Implement `Orchestrator`, the central coordinating component of the In-Car Voice
Assistant application. The Orchestrator owns the lifecycle of all other
components (starting with `Transcriber`, now joined by `DrowsinessDetector`,
with more to follow), wires their inter-component queues/callbacks, and is the
single entry point that starts the application.

For this task, `Transcriber` and `DrowsinessDetector` are the only components
integrated. Transcribed text is consumed and logged only, and drowsiness
alerts are consumed and logged only — no further processing of either is
implemented yet (see §9 External Interface).

---

## 2. Deliverables

| # | File | Description |
|---|------|--------------|
| 1 | `Orchestrator.py` | Singleton class implementing component lifecycle management and the `transcribe_q` consumer thread |
| 2 | `test_orchestrator.py` | Standalone CLI entry point / manual test harness. This is only used for testing |

### 2.1 File Location

| Item | Path |
|---|---|
| Orchestrator deliverables (above) | `./src/orchestrator` |
| Transcriber component (existing, consumed by this task) | `./src/transcribe/` (`MicTranscriber.py`, `TranscriberConfig.py`) |
| DrowsinessDetector component (existing, consumed by this task) | `./src/driver_monitoring_sys/` (`DrowsinessDetector.py`, `vision_config.py`) |
| Config file | `./config/config.json` |

> **Assumption:** the original requirement listed the Transcriber's location as
> `src/transcribe/TranscriberConfig.py`. `TranscriberConfig.py` is the config
> dataclass, not the transcriber class itself — the actual class instantiated
> is `MicTranscriber` (in `MicTranscriber.py`), per the existing Transcriber
> TASK.md. Flagging this in case the intent was different.

### 2.2 CLI Args (for `test_orchestrator.py`)

| Flag | Required | Description |
|------|----------|--------------|
| `--list-audio-device` | No | Lists all available audio input devices (index and name) and exits. |
| `--list-video-device` | No | Lists all available video capture devices (index and name) and exits. |

- Either flag (or both together) may be passed with no other arguments.
  When one or both are given, `test_orchestrator.py` prints the requested
  listing(s) and exits with status 0 **before** touching `Orchestrator` —
  no config is loaded, no `Orchestrator` instance is created, and no
  component (Transcriber, DrowsinessDetector) or thread is started.
- `--list-audio-device` prints each **input-capable** audio device (max
  input channels > 0), one per line, as
  `[<index>] <device name> (channels=<n>, default_samplerate=<rate>)` —
  the same format and query mechanism (`sounddevice.query_devices()`) as
  `test_mic_transcriber.py --list-devices` in the Transcriber TASK.md §3,
  so the indices reported are consistent across both tools.
- `--list-video-device` prints each detected video capture device, one per
  line, as `[<index>] <device name>`. On Linux this reads
  `/sys/class/video4linux/video*/name` for the human-readable name (the
  index matches the OpenCV/V4L2 device index `DrowsinessDetector` uses via
  `cv2.VideoCapture`); on platforms without that sysfs path, it falls back
  to probing indices with `cv2.VideoCapture(index).isOpened()` and reports
  the index with an "unavailable" name placeholder.
- Neither flag requires or reads `config/config.json`.

---

## 3. Class Design

- `Orchestrator` is implemented as a **Singleton** (module-level instance guard
  or `__new__` override, per `./.claude/skills/coding-standard/SKILL.md`
  conventions) — only one instance may exist per process.
- Holds references to all managed components (currently `Transcriber` and
  `DrowsinessDetector`).
- Owns the inter-component queues used to move data between components
  (currently only `transcribe_q`). `DrowsinessDetector` has no queue of its
  own — it delivers alerts via a synchronous `on_drowsy` callback (see §5.2),
  the same pattern `Transcriber` uses for transcribed text.
- Exposes a `start()` method that performs the full startup sequence (§6) and
  a `stop()` method that performs graceful shutdown (§6.2).

---

## 4. Config Loading

- On `start()`, Orchestrator reads `./config/config.json`.
- The `Transcriber` node of the config is extracted and used to build a
  `TranscriberConfig` instance (per the Transcriber component's own config
  schema — Orchestrator does not redefine or duplicate that schema).
- The `Vision` node of the config is extracted and used to build a
  `VisionConfig` instance. `vision_config.py` intentionally has no
  file-loading/parsing logic of its own (see the DrowsinessDetector TASK.md
  §3), so this mapping — including coercing the `display`/`headless` string
  values (`"true"`/`"false"`) to `bool`, and the `input_device_index` →
  `camera_index` field rename — lives in Orchestrator.
- Missing config file, missing `Transcriber` node, or missing `Vision` node is
  a **Critical** error (see §8) — Orchestrator must not attempt to start with
  a partial/absent config.

---

## 5. Queues

| Queue | Owner | Producer | Consumer | Purpose |
|---|---|---|---|---|
| `transcribe_q` | Orchestrator | `Transcriber` (`MicTranscriber`) | Orchestrator's consumer thread (§5.1) | Carries transcribed text segments from Transcriber to Orchestrator |

- `transcribe_q` is created by Orchestrator and passed into `Transcriber` at
  construction time (Transcriber does not create its own output queue).
- Bounded queue, consistent with the bounded-queue convention already used in
  `MicTranscriber`'s internal queues — prevents unbounded memory growth if the
  consumer thread stalls.

---

## 5.1 `transcribe_q` Consumer Thread

- Orchestrator starts a dedicated worker thread (`transcribe_consumer_thrd`)
  as part of `start()`.
- Logic:
  1. Block on `transcribe_q.get()` (with timeout, to allow periodic shutdown-flag checks).
  2. On receiving an item, log the transcribed text at `INFO` level.
  3. Repeat until a shutdown signal is received.
- **No further processing of the transcribed text is implemented in this
  task** — logging is the only action taken (see §9).
- On shutdown, the thread must drain any remaining items already in
  `transcribe_q` and log them before exiting, so no in-flight transcript is
  silently dropped.

---

## 5.2 `on_drowsy` Callback

- Unlike `MicTranscriber`, `DrowsinessDetector` owns its own execution:
  its constructor starts the detection loop on its own internal daemon
  thread (`drowsiness_detector_thrd`) before returning, and its `stop()`
  signals and joins that thread (see the DrowsinessDetector TASK.md §4.3).
  Orchestrator does **not** create or manage this thread itself — merely
  instantiating `DrowsinessDetector` starts it, and calling
  `detector.stop(timeout)` stops and joins it.
- Orchestrator supplies `on_drowsy` at construction time. Its only job for
  this task is to **log the `DrowsyEvent` at `WARNING` level** — no routing,
  alerting, or actuation is implemented yet (see §9).
- `DrowsinessDetector` calls `on_drowsy` synchronously on
  `drowsiness_detector_thrd`; Orchestrator's callback must stay fast
  (logging only) so it never stalls the capture loop.
- Unlike `transcribe_q`, no Orchestrator-owned queue sits between
  `DrowsinessDetector` and this callback — a queue is not needed since the
  callback does nothing more than log.

---

## 6. Startup / Shutdown Sequence

### 6.1 Startup (`start()`)

1. Load and validate `config/config.json` (§4).
2. Build `TranscriberConfig` from the `Transcriber` node.
3. Build `VisionConfig` from the `Vision` node.
4. Create `transcribe_q`.
5. Instantiate `Transcriber` (`MicTranscriber`), passing in the config and
   `transcribe_q`.
6. Instantiate `DrowsinessDetector`, passing in the `VisionConfig` and the
   `on_drowsy` callback (§5.2) — this call itself starts
   `drowsiness_detector_thrd` (its TASK.md §4.3), so it is done before any
   thread here is started, ensuring a construction failure truly leaves no
   thread running.
7. Start the `transcribe_q` consumer thread (§5.1).
8. Start the `Transcriber` module (its own internal threads).
9. Log successful startup of each component.

### 6.2 Shutdown (`stop()`)

1. Signal `Transcriber` to stop (per its own shutdown contract).
2. Wait for `Transcriber` to fully stop, so no further items are pushed to
   `transcribe_q`.
3. Call `DrowsinessDetector.stop(timeout)` — signals and joins
   `drowsiness_detector_thrd` in one call (§5.2).
4. Signal the `transcribe_q` consumer thread to stop, allowing it to drain
   remaining items first (§5.1).
5. Join remaining threads.
6. Log successful shutdown.

> Ordering matters: producers (Transcriber) must be stopped and joined before
> their consumer (the `transcribe_q` thread) is told to stop, otherwise items
> pushed during shutdown could be missed. `DrowsinessDetector` has no
> downstream queue consumer of its own, so its stop/join can happen at any
> point relative to the `transcribe_q` shutdown steps.

---

## 7. Logging

- All lifecycle events (startup, shutdown, component instantiation, thread
  start/stop) are logged via the project logger, per
  `./.claude/skills/coding-standard/SKILL.md`.
- All items consumed from `transcribe_q` are logged at `INFO` level.
- All `DrowsyEvent`s received via `on_drowsy` are logged at `WARNING` level
  (§5.2).
- Errors (§8) are logged at a level matching their severity.

---

## 8. Error Handling

| # | Condition | Severity | Behavior |
|---|---|---|---|
| 1 | `config/config.json` missing or malformed | Critical | Log and abort startup; Orchestrator does not start any component |
| 2 | `Transcriber` node missing from config | Critical | Log and abort startup |
| 3 | `Transcriber` instantiation raises an exception | Critical | Log and abort startup; no threads are started |
| 4 | `transcribe_q` consumer thread raises an unhandled exception | Major | Log with traceback; thread exits; Orchestrator continues running Transcriber (transcripts are dropped, not crashed) |
| 5 | `stop()` called when Orchestrator was never started | Minor | Log a warning; no-op |
| 6 | Second attempt to instantiate `Orchestrator` (singleton violation) | Major | Return the existing instance; log a warning that a duplicate instantiation was attempted |
| 7 | `Vision` node missing from config | Critical | Log and abort startup |
| 8 | `DrowsinessDetector` instantiation raises an exception (e.g. `ConfigValidationError`, `CameraInitError`) | Critical | Log and abort startup; no threads are started |
| 9 | `on_drowsy` callback raises an exception | — | Not Orchestrator's concern — `DrowsinessDetector` itself catches and logs this (its own TASK.md §6); Orchestrator's callback body is a single log call and is not expected to raise |

---

## 9. External Interface (Placeholder)

> **Status: not implemented.** Further use of the transcribed text beyond
> logging is out of scope for this task. This section exists only to flag
> that an interface point is needed, so `Orchestrator` isn't built in a way
> that makes adding one later a rework.

- The `transcribe_q` consumer thread (§5.1) currently only **logs**
  transcribed text.
- The `on_drowsy` callback (§5.2) currently only **logs** the `DrowsyEvent`.
- A future task will define how this text/these alerts are routed to
  downstream components (e.g., an NLU/intent module, a driver-alerting or
  hardware-actuation component) — no implementation should be built against
  that now.

---

## 10. Acceptance Criteria

- [ ] `Orchestrator` is a true singleton — a second instantiation attempt
      returns the existing instance rather than creating a new one.
- [ ] `config/config.json` is loaded and validated before any component is
      instantiated; a missing/malformed config aborts startup cleanly.
- [ ] `Transcriber` is instantiated with a `TranscriberConfig` built from the
      config's `Transcriber` node, and with the Orchestrator-owned
      `transcribe_q`.
- [ ] `transcribe_q` consumer thread logs every item it receives.
- [ ] Shutdown drains `transcribe_q` before the consumer thread exits — no
      transcript logged after `stop()` is silently dropped.
- [ ] `DrowsinessDetector` is instantiated with a `VisionConfig` built from the
      config's `Vision` node, and with an Orchestrator-supplied `on_drowsy`
      callback.
- [ ] `DrowsinessDetector`'s detection loop runs on its own dedicated thread
      (`drowsiness_detector_thrd`) that it starts internally when
      instantiated during `start()` — Orchestrator does not create/start
      this thread itself.
- [ ] Every `DrowsyEvent` delivered via `on_drowsy` is logged at `WARNING`.
- [ ] `stop()` calls `DrowsinessDetector.stop(timeout)`, which signals and
      joins `drowsiness_detector_thrd` within the given timeout.
- [ ] A missing `Vision` config node, or a `DrowsinessDetector` instantiation
      failure, aborts startup cleanly (Critical), same as the existing
      `Transcriber`/config checks.
- [ ] All lifecycle events (start, stop, component instantiation, errors) are
      logged via the project logger.
- [ ] `test_orchestrator.py --list-audio-device` prints all input-capable
      audio devices with correct index/name and exits without touching
      config or `Orchestrator`.
- [ ] `test_orchestrator.py --list-video-device` prints all detected video
      capture devices with correct index/name and exits without touching
      config or `Orchestrator`.
- [ ] Code follows `./.claude/skills/coding-standard/SKILL.md` conventions.

---

## 11. Out of Scope

- Any processing/routing of transcribed text or drowsiness alerts beyond
  logging (see §9).
- Any component other than `Transcriber` and `DrowsinessDetector` (CAN
  handler, etc. will be added in follow-on tasks, using the same
  queue/callback-ownership pattern established here).
- A GUI/Tkinter front end.
- Persisting logs or transcripts to a database.
- Config hot-reload (config is read once at `start()`).

---

## Coding Standard

Follow `./.claude/skills/coding-standard/SKILL.md` for style, docstrings,
logging, and authorship-tagging conventions.

