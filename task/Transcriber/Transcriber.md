# TASK: Real-Time Microphone Speech-to-Text Transcriber (`MicTranscriber`)

## 1. Objective

Implement a Python class, `MicTranscriber`, that captures live microphone audio,
detects speech activity using a simple RMS-threshold speaker-state machine, and
transcribes completed speech segments using the **Whisper `tiny`** model
(via `faster-whisper`). Transcribed text is logged as it becomes available and
passed to the caller via a registered callback (see §5.6).

Reference coding conventions: `./.claude/skills/coding-standard/SKILL.md`

---

## 2. Deliverables

| # | File | Description |
|---|------|--------------|
| 1 | `MicTranscriber.py` | Main class implementing capture, speaker-state VAD, buffering, transcription, and callback dispatch |
| 2 | `SpeakerState.py` | `Enum` defining the 4 speaker states |
| 3 | `TranscriberConfig.py` | Dataclass holding all configurable thresholds/params |
| 4 | `test_mic_transcriber.py` | Standalone CLI entry point / manual test harness. This is only used for testing |

### 2.1 File Location

All deliverables in the table above must be generated under:

```
<Project Path>/src/transcribe
```

---

## 3. CLI Args (for `test_mic_transcriber.py`)

| Flag | Required | Description |
|------|----------|--------------|
| `--config <path>` | Yes, unless `--list-devices` given | Path to a JSON file containing Microphone, Model & Software config (see §3.1 for schema). Parsed into a `TranscriberConfig` instance. |
| `--list-devices` | No | Lists all available audio input devices in the system and exits (see behavior below). Mutually exclusive with `--config` being required — if both are passed, `--list-devices` takes precedence and `--config` is ignored. |

**`--list-devices` behavior:** When passed, `test_mic_transcriber.py` queries the
audio backend (e.g. `sounddevice.query_devices()` / `PyAudio.get_device_info_by_index()`)
and prints each available **input-capable** device (max input channels > 0) as
`[<index>] <device name> (channels=<n>, default_samplerate=<rate>)`. This runs
before any `MicTranscriber` instantiation, requires no other args, and exits
with status 0 immediately after printing — no threads are started and no
microphone stream is opened for capture.

**Callback for the CLI harness:** since `test_mic_transcriber.py` has no
downstream caller of its own, it must register a trivial callback (e.g. one
that just prints the text to stdout, distinct from the logger output) so the
callback path (§5.6) is exercised the same way a real caller would use it.

### 3.1 Config JSON Schema

```json
{
  "microphone": {
    "input_device_index": 1,
    "sample_rate": 16000,
    "channels": 1,
    "frame_duration_ms": 30
  },
  "speech_detection": {
    "rms_threshold": 500,
    "silence_threshold_ms": 800,
    "pause_threshold_ms": 300,
    "min_segment_duration_ms": 200
  },
  "model": {
    "model_size": "tiny",
    "device": "cpu",
    "compute_type": "int8",
    "language": "en"
  }
}
```

`test_mic_transcriber.py` flattens this nested JSON into the flat
`TranscriberConfig` fields listed in §4.2 when constructing the dataclass.

---

## 4. Data Structures

### 4.1 `SpeakerState` (Enum)

```python
class SpeakerState(Enum):
    SILENCE = "SILENCE"                  # No speech for > silence_threshold_ms
    STARTED_SPEAKING = "STARTED_SPEAKING" # First frame(s) crossing RMS threshold after silence
    SPEAKING = "SPEAKING"                 # Continues above RMS threshold
    PAUSED = "PAUSED"                     # RMS dropped below threshold for > pause_threshold_ms,
                                           # but not yet long enough to be SILENCE
```

### 4.2 `TranscriberConfig` (dataclass)

| Field | Type | Default | Notes |
|-------|------|---------|-------|
| `rms_threshold` | `float` | `500.0` | Raw int16-scale RMS; tune per mic/gain |
| `silence_threshold_ms` | `int` | `800` | Must be `> pause_threshold_ms` (see §4.2.1) |
| `pause_threshold_ms` | `int` | `300` | Must be `< silence_threshold_ms` |
| `min_segment_duration_ms` | `int` | `200` | Segments shorter than this are discarded as noise (§5.4 step 4) |
| `frame_duration_ms` | `int` | `30` | Capture frame size |
| `sample_rate` | `int` | `16000` | Hz |
| `channels` | `int` | `1` | Mono required for Whisper |
| `input_device_index` | `int \| None` | `None` | `None` = system default input device |
| `model_size` | `str` | `"tiny"` | Only `"tiny"` validated per §8 |
| `device` | `str` | `"cpu"` | `"cpu"` or `"cuda"` |
| `compute_type` | `str` | `"int8"` | Passed through to `WhisperModel` |
| `language` | `str \| None` | `"en"` | `None` triggers Whisper auto language-detection |
| `audio_q_maxsize` | `int` | `200` | Bound on `audio_q` |
| `transcribe_q_maxsize` | `int` | `20` | Bound on `transcribe_q` |

#### 4.2.1 Config Validation

`TranscriberConfig.__post_init__` (or an explicit `validate()` called from
`MicTranscriber.__init__`) must enforce:

- `pause_threshold_ms < silence_threshold_ms` — otherwise the `PAUSED` state is
  unreachable (the state machine would jump straight from `SPEAKING`/`STARTED_SPEAKING`
  to `SILENCE`, and the flush-on-`PAUSED` mechanism in §5.3.1 never fires as designed).
- `rms_threshold > 0`
- `frame_duration_ms > 0` and `sample_rate > 0`
- `channels == 1` (raise `ValueError` otherwise — mono is required downstream)
- `min_segment_duration_ms >= 0`

On validation failure: raise `ValueError` with a message identifying the
offending field(s). This must happen in `__init__`, before any threads are
spawned, so `start()` never runs against a config that can't produce valid
state transitions.

### 4.3 Queues

| Queue | Producer | Consumer | Item Type | Max size |
|-------|----------|----------|-----------|----------|
| `audio_q` | `audio_capture_thread` | `process_audio_frame_thrd` | `(timestamp: float, frame: bytes)` — raw int16 PCM, `frame_duration_ms` long | `config.audio_q_maxsize` |
| `transcribe_q` | `process_audio_frame_thrd` | `transcribe_thrd` | `np.ndarray`, `float32`, mono, 16kHz, normalized to `[-1, 1]` | `config.transcribe_q_maxsize` |

`audio_q` carries raw bytes (cheap to enqueue, no conversion cost on the
capture thread — keeps that thread's loop tight so it doesn't fall behind
real-time capture). The int16 → float32 normalization happens once, in
`process_audio_frame_thrd`, when a segment is flushed to `transcribe_q`.

The `timestamp` in `audio_q` items is a monotonic capture time
(`time.monotonic()`), used by `process_audio_frame_thrd` for two things: (a)
detecting capture-thread stalls/jitter (logged at `DEBUG` if inter-frame gap
exceeds ~2x `frame_duration_ms`), and (b) computing segment duration for the
`min_segment_duration_ms` check in §5.4 step 4 without depending on frame count
alone (frame count is also valid if frames are fixed-size, but timestamp is
the source of truth if any frame is ever dropped from `audio_q` per the
WARNING path in §5.2 step 2c).

Note: `MicTranscriber` no longer owns an output queue for transcribed text —
delivery to the caller is via the registered callback (§5.6), not a queue.

### 4.4 Threads

| Thread name | Target method | Responsibility |
|-------------|---------------|-----------------|
| `audio_capture_thread` | `_capture_audio_loop` | Continuously reads mic input in `frame_duration_ms` chunks, pushes to `audio_q` |
| `process_audio_frame_thrd` | `_process_audio_loop` | Consumes `audio_q`, computes RMS, runs speaker-state machine, buffers speech, pushes finished segments to `transcribe_q` |
| `transcribe_thrd` | `_transcribe_loop` | Consumes `transcribe_q`, runs `faster-whisper` tiny model, logs transcribed text, invokes the registered callback (§5.6) |

All three threads are daemon threads started by `MicTranscriber.start()` and
stopped cleanly via a shared `threading.Event` (`self._stop_event`) checked by
`MicTranscriber.stop()`. See §5.5 for the required shutdown ordering.

---

## 5. Class: `MicTranscriber`

### 5.1 Public API

| Method | Description |
|--------|--------------|
| `__init__(self, config: TranscriberConfig, on_transcript: Callable[[str], None])` | Validate config (§4.2.1), store config, store `on_transcript` callback (§5.6), init queues, state, model (lazy-loaded in transcribe thread) |
| `start(self) -> None` | Spawns and starts all 3 threads |
| `stop(self, timeout: float = 5.0) -> None` | Signals shutdown, drains and joins all threads within `timeout`, closes audio stream (see §5.5 for ordering) |
| `get_current_state(self) -> SpeakerState` | Thread-safe getter for current speaker state (for UI/status display) |

`on_transcript` is a required constructor argument — `MicTranscriber` has no
useful output otherwise. Passing `None` (or omitting it) raises `ValueError`
from `__init__`, alongside the config validation in §4.2.1.

### 5.2 Logic — `audio_capture_thread` (`_capture_audio_loop`)

1. Open the microphone input stream (e.g. `sounddevice.InputStream` or `PyAudio`) with
   `samplerate=config.sample_rate`, `channels=config.channels`,
   `blocksize = sample_rate * frame_duration_ms / 1000`.
2. Loop while `not self._stop_event.is_set()`:
   a. Read exactly one frame of `frame_duration_ms` duration from the stream.
   b. Wrap the frame with a monotonic timestamp: `(timestamp, frame_bytes)`.
   c. `audio_q.put_nowait(...)`; on `queue.Full`, drop the oldest frame and log a `WARNING`
      (queue is bounded per `config.audio_q_maxsize`, to avoid unbounded memory growth).
3. On stop signal: close/stop the input stream cleanly, log `INFO` thread exit.

### 5.3 Logic — `process_audio_frame_thrd` (`_process_audio_loop`)

1. Loop while `not self._stop_event.is_set()`:
   a. `frame = audio_q.get(timeout=0.1)`; on `queue.Empty`, continue loop (allows stop-event check).
   b. Compute `rms = sqrt(mean(frame_samples**2))`.
   c. Feed `rms` and elapsed time since last speech frame into the state machine:
      - If `rms >= config.rms_threshold`:
        - If previous state was `SILENCE` or `PAUSED` → transition to `STARTED_SPEAKING`,
          start/resume a new speech buffer (append frame).
        - Else (`SPEAKING`) → stay `SPEAKING`, append frame to buffer.
        - Reset "low-RMS elapsed" timer.
      - Else (`rms < config.rms_threshold`):
        - Increment "low-RMS elapsed" timer by `frame_duration_ms`.
        - **If currently `STARTED_SPEAKING`/`SPEAKING` (i.e. a buffer is active), still
          append this below-threshold frame to the active buffer.** Do not discard it
          while the low-RMS elapsed timer is accumulating — see §5.3.1 for rationale.
        - If currently `STARTED_SPEAKING`/`SPEAKING`/`PAUSED` and low-RMS elapsed
          `>= pause_threshold_ms` and `< silence_threshold_ms` → transition to `PAUSED`.
          **This is the trigger to flush**: if buffer is non-empty, push a copy of the
          buffered segment (which now includes the trailing low-RMS frames appended
          above) to `transcribe_q`, then clear the buffer.
        - If low-RMS elapsed `>= silence_threshold_ms` → transition to `SILENCE`,
          ensure buffer is flushed (in case the `PAUSED` step above was skipped, e.g. a
          single processing tick crossed both thresholds) and cleared.
   d. Update `self._current_state` under a lock for thread-safe external reads.
2. On stop signal:
   a. Drain any remaining frames already in `audio_q` (non-blocking `get_nowait()` loop
      until `queue.Empty`), running each through the same state-machine logic as step 1c,
      so audio captured just before shutdown isn't silently lost.
   b. If the buffer is non-empty after draining, flush it to `transcribe_q`.
   c. Log `INFO` thread exit.

### 5.3.1 Requirement — Handling the Last Chunk on `SPEAKING` → `PAUSED`

When the low-RMS elapsed timer is accumulating toward `pause_threshold_ms`, the
speaker is typically still trailing off (e.g. word decay, breath) rather than
truly silent. These in-between frames **must not be dropped** from the buffer:

- Every frame observed between the last above-threshold frame and the actual
  `PAUSED` transition must be appended to the active buffer, not just frames
  where `rms >= config.rms_threshold`.
- The flush on `SPEAKING` → `PAUSED` must therefore include this full trailing
  chunk — i.e. the segment pushed to `transcribe_q` ends at the frame captured
  at the moment of transition, not at the last frame that was above threshold.
- This prevents the transcriber from clipping the tail end of the final word(s)
  in an utterance, which would otherwise happen if only above-threshold frames
  were buffered.
- If a subsequent `PAUSED` → `STARTED_SPEAKING` transition occurs, a **new**
  buffer must be started fresh (the previous trailing chunk was already flushed
  and must not be duplicated or prepended to the new segment).

**State transition summary:**

| Current State | Condition | Next State | Action |
|---|---|---|---|
| SILENCE | RMS >= threshold | STARTED_SPEAKING | start new buffer |
| STARTED_SPEAKING | RMS >= threshold (continues) | SPEAKING | append buffer |
| STARTED_SPEAKING / SPEAKING | RMS < threshold for >= pause_threshold_ms | PAUSED | append trailing low-RMS frames to buffer, then flush buffer → transcribe_q |
| PAUSED | RMS >= threshold | STARTED_SPEAKING | start new buffer |
| PAUSED | low-RMS elapsed >= silence_threshold_ms | SILENCE | ensure buffer flushed |
| SILENCE | RMS < threshold | SILENCE | no-op |

### 5.4 Logic — `transcribe_thrd` (`_transcribe_loop`)

1. Lazy-load the Whisper model once at thread start:
   `WhisperModel(config.model_size, device=config.device, compute_type=config.compute_type)`
   from `faster_whisper`. Log `INFO` on successful load; log `CRITICAL` and stop the
   transcriber if the model fails to load.
2. Loop while `not self._stop_event.is_set()` or `transcribe_q` non-empty (drain on shutdown):
3. `segment = transcribe_q.get(timeout=0.1)`; on `queue.Empty`, continue loop.
4. Discard segments shorter than `config.min_segment_duration_ms` as noise; log `DEBUG`.
5. Convert buffered raw frames into a single `float32` NumPy array normalized to `[-1, 1]`.
6. Call `model.transcribe(audio_array, language=config.language, beam_size=1)`.
7. Concatenate the resulting segment texts into a single string.
8. Log the transcribed text at `INFO` level, e.g.
   `logger.info("Transcribed: %s", text)`, **then** invoke the registered
   callback per §5.6. Skip invocation (and skip the log line) for an
   empty/whitespace-only transcription result.
9. On stop signal: finish processing any remaining items already in `transcribe_q`, then exit.

### 5.5 Shutdown Ordering (`stop()`)

To avoid losing buffered-but-not-yet-flushed speech, `stop()` must not simply
set one shared event and join all threads in parallel. Required sequence:

1. Set `self._stop_event`.
2. Join `audio_capture_thread` first (bounded by a fraction of `timeout`, e.g.
   `timeout * 0.2`) — this stops new frames from entering `audio_q` and closes
   the input stream.
3. Join `process_audio_frame_thrd` next — per §5.3 step 2, it drains any
   remaining `audio_q` backlog and flushes an active buffer before exiting.
4. Join `transcribe_thrd` last — per §5.4 step 9/2, it drains any remaining
   `transcribe_q` backlog (including whatever step 3 just flushed into it)
   before exiting, invoking the callback for each drained segment.
5. If any thread fails to join within its allotted slice of `timeout`, log a
   `WARNING` naming the thread(s) and proceed to join the rest rather than
   blocking indefinitely on one stalled thread.

### 5.6 External Interface — `on_transcript` Callback

`MicTranscriber` delivers transcribed text to its caller via a callback
supplied at construction time, rather than via an output queue:

- **Signature:** `on_transcript(text: str) -> None`.
- **Caller-supplied, required.** The constructor takes `on_transcript` as a
  required argument (§5.1). There is no default/no-op fallback — a caller with
  nothing to do with the text should still pass an explicit callback (even a
  trivial one), so the requirement is visible at every call site rather than
  silently satisfied.
- **Invoked from `transcribe_thrd`** (§5.4 step 8), once per non-empty
  transcribed segment, immediately after the `INFO` log line for that segment.
- **Synchronous, same-thread invocation.** The callback runs directly on
  `transcribe_thrd` — `MicTranscriber` does not spawn a separate thread or
  queue to dispatch it. The callback implementation is therefore the caller's
  responsibility to keep fast/non-blocking; a slow callback directly delays
  transcription of the next segment. This must be documented in the
  `on_transcript` parameter's docstring.
- **Exception isolation.** If `on_transcript` raises, `transcribe_thrd` must
  catch the exception, log it at `ERROR` with traceback, and continue its
  loop — a caller bug in the callback must not crash or silently stop the
  transcriber (see §6).
- **Drained items during shutdown** (§5.5 step 4) also go through the
  callback, not just the logger — so a caller doesn't lose the last segment(s)
  spoken right before shutdown.

---

## 6. Error Handling

| Scenario | Severity | Handling |
|----------|----------|----------|
| Microphone device not found / fails to open | CRITICAL | Log and raise `RuntimeError` from `start()`; do not start other threads |
| Config validation failure (§4.2.1) | CRITICAL | Raise `ValueError` from `__init__`; no threads spawned |
| `on_transcript` missing or not callable | CRITICAL | Raise `ValueError` from `__init__`; no threads spawned |
| `audio_q` full (consumer too slow) | WARNING | Drop oldest frame, log warning with drop count |
| `transcribe_q` full | WARNING | Drop the segment, log warning (should be rare; queue sized generously) |
| Whisper model load failure | CRITICAL | Log, set stop event, propagate exception to caller of `start()` |
| Transcription call raises exception | ERROR | Log with traceback, skip segment, continue loop |
| `on_transcript` callback raises exception | ERROR | Log with traceback (identifying it as a callback failure, not a transcription failure), continue loop — `transcribe_thrd` must not stop |
| Empty/near-silent segment reaches `transcribe_q` | INFO | Skip transcription, log at DEBUG |
| Thread fails to join within `stop(timeout)` | WARNING | Log warning listing which thread(s) did not terminate |
| Audio stream read timeout/error mid-capture | ERROR | Log, attempt one re-open of the stream; if it fails again, escalate to CRITICAL and stop |

---

## 7. Acceptance Criteria

- [ ] `audio_capture_thread` pushes one frame to `audio_q` every `frame_duration_ms` (± jitter tolerance)
- [ ] `process_audio_frame_thrd` correctly cycles through all 4 `SpeakerState` values given synthetic RMS input (unit-testable without real mic)
- [ ] Speech buffer is flushed to `transcribe_q` exactly once per detected utterance (on `PAUSED` transition)
- [ ] No audio frames are transcribed twice; buffer is cleared after each flush
- [ ] Trailing low-RMS frames accumulated during the `SPEAKING` → `PAUSED` window are included in the flushed segment (last chunk is not clipped)
- [ ] `transcribe_thrd` logs non-empty transcribed text for a known test WAV/utterance
- [ ] `on_transcript` is invoked exactly once per non-empty transcribed segment, with the same text that was logged
- [ ] `on_transcript` is invoked for segments drained during shutdown (§5.5 step 4), not just logged
- [ ] An exception raised inside `on_transcript` is caught, logged at ERROR, and does not stop or crash `transcribe_thrd`
- [ ] `MicTranscriber.__init__` raises `ValueError` if `on_transcript` is `None` or not callable
- [ ] `MicTranscriber.stop()` terminates all 3 threads within the given timeout, in the order specified in §5.5, with no orphaned threads and no silently dropped buffered speech
- [ ] All configurable thresholds are read from `TranscriberConfig`, no hardcoded magic numbers in logic (including the minimum-segment-duration check in §5.4 step 4)
- [ ] Queues are bounded (`maxsize` configured per §4.3) to prevent unbounded memory growth
- [ ] Invalid config (e.g. `pause_threshold_ms >= silence_threshold_ms`) raises `ValueError` from `__init__` before any threads are spawned
- [ ] Passes lint/type checks per `./.claude/skills/coding-standard/SKILL.md`
- [ ] `--list-devices` prints all input-capable audio devices with correct index/name and exits without starting capture or transcription threads

---

## 8. Out of Scope

- WebRTC VAD or any ML-based voice activity detection (RMS threshold only, per spec)
- Speaker diarization / multi-speaker identification
- Noise suppression / echo cancellation
- Streaming/partial (word-by-word) transcription output
- Persisting transcripts to disk or a database (logging only)
- GUI integration (Tkinter panel) — to be specced separately if required
- Model sizes other than `tiny` (config allows override, but only `tiny` is validated in this task)
- Async/threaded dispatch of `on_transcript` (callback is synchronous on `transcribe_thrd`, per §5.6 — an async dispatch wrapper, if ever needed, is the caller's responsibility, not `MicTranscriber`'s)
- Multiple registered callbacks (a single `on_transcript` per instance; fan-out to multiple listeners is the caller's responsibility)