# TASK: SpeechSynthesizer — Text-to-Speech Submodule (Piper-based, Queued, Multi-threaded)

## 1. Objective
Build a Python **submodule** named **`SpeechSynthesizer`** (not a standalone app) that converts text to speech using **Piper**, exposing a **non-blocking callback interface** for the caller to feed text in. Configuration (voice pack, output audio device, etc.) is supplied by the caller via a `SpeechConfig` object — it is not owned or hardcoded by this module.

Internally the module is fully asynchronous, decoupled via two queues and two dedicated worker threads:

1. **Text Queue (`text_q`)** — holds text strings waiting to be synthesized.
2. **Speech Queue (`speech_q`)** — holds synthesized audio chunks waiting to be played.

Two worker threads run continuously:
- **Synthesis Worker** — consumes from `text_q`, runs Piper inference, pushes resulting audio to `speech_q`.
- **Playback Worker** — consumes from `speech_q`, plays audio on the configured output device.

---

## 2. Architecture Overview

```
Caller thread                         SynthWorker thread              PlaybackWorker thread
─────────────                         ───────────────────              ─────────────────────
on_text_ready(text)
   │  (fast, non-blocking:
   │   text_q.put_nowait)
   ▼
[text_q] ──────────────────────► get() ─► Piper.synthesize() ─► [speech_q] ──► get() ─► play on output device
```

- Both queues are `queue.Queue` (thread-safe).
- Both workers run as `threading.Thread(daemon=True)` in an infinite loop with graceful shutdown via a sentinel value (`None`).
- **The caller's thread must never block.** `on_text_ready()` only enqueues; it does not synthesize or play anything inline.

---

## 3. External Interface (Caller-facing contract)

### 3.1 `SpeechConfig` (caller-supplied, input to this module)
```python
from dataclasses import dataclass
from typing import Optional

@dataclass
class SpeechConfig:
    model_path: str            # path to .onnx Piper voice model (e.g. en_US-hfc_female-medium.onnx)
    config_path: str           # path to matching .onnx.json config
    sample_rate: int           # e.g. 22050 — must match the voice model
    channels: int = 1
    output_device: Optional[int | str] = None   # sounddevice device index/name; None = system default
    block_size: int = 1024
    text_q_maxsize: int = 100   # holds up to 100 text frames
    speech_q_maxsize: int = 100  # holds up to 100 audio frames/chunks
```
- This module does **not** read any config file or env var itself. It receives a fully-populated `SpeechConfig` instance at construction time.
- The caller is responsible for knowing/selecting the voice pack (e.g. `en_US-hfc_female-medium`) and passing correct `model_path`/`config_path`/`sample_rate` for that voice.

### 3.2 Callback: `on_text_ready(text: str) -> None`
- This is the **only** entry point the caller uses to feed text into the module.
- Contract:
  - **Must return immediately.** Implementation is just `self.text_q.put_nowait(text)` (or `put()` with a very short/no-wait timeout if the queue is bounded), followed by `self.speech_queue_empty.clear()` (new text implies more speech is pending soon).
  - **Must never call Piper inference or touch the audio device inline.**
  - Thread-safe: caller may invoke this from any thread.
  - If `text_q` is bounded and full, define behavior explicitly (see §7 Backpressure) rather than letting it silently block the caller.

### 3.3 Event: `speech_queue_empty` (module → caller signal)
- A `threading.Event` exposed as a public attribute on `SpeechSynthesizer` (e.g. `synthesizer.speech_queue_empty`).
- **Set** by `PlaybackWorker` whenever it finishes playing a chunk and finds `speech_q` empty (i.e. all currently-queued speech has been played).
- **Cleared** whenever a new item is pushed onto `speech_q` (by `SynthWorker`) or onto `text_q` (by `on_text_ready`), since that means more speech is pending.
- Caller usage: `synthesizer.speech_queue_empty.wait()` to block until all queued text has been spoken, or `synthesizer.speech_queue_empty.is_set()` for a non-blocking check.
- This event is informational only — it does not affect internal queue processing.

### 3.4 Module lifecycle methods
- `SpeechSynthesizer(config: SpeechConfig)` — construct; loads Piper model, creates queues, does **not** start threads yet.
- `start()` — starts `SynthWorker` and `PlaybackWorker` threads.
- `stop()` — **always graceful** (fixed behavior, no immediate/hard-stop mode):
  - Enqueue sentinel `None` into `text_q`.
  - `SynthWorker` drains any remaining queued text, then forwards the sentinel to `speech_q`, then exits.
  - `PlaybackWorker` drains any remaining queued audio, then exits (closing its output stream cleanly).
  - `stop()` joins both threads (with a sensible timeout) before returning, so no audio is cut off mid-playback and no thread is left hanging.
- The module exposes `on_text_ready` as a bound method the caller registers/holds a reference to — e.g. the caller does `some_other_component.register_text_callback(tts_module.on_text_ready)`.

---

## 4. Components

### 4.1 `TTSEngine` (Piper wrapper)
- Loads the Piper voice using `config.model_path` / `config.config_path` from the supplied `SpeechConfig`.
- Exposes `synthesize(text: str) -> Iterable[bytes]`, preferring Piper's **streaming** synthesis API so long text yields multiple smaller PCM chunks instead of one large blocking chunk:
```python
from piper import PiperVoice

voice = PiperVoice.load(config.model_path, config_path=config.config_path)
for audio_chunk in voice.synthesize_stream_raw(text):
    ...  # raw PCM bytes
```

### 4.2 `SynthWorker` (Thread 1)
- Loop: blocking `text_q.get()`.
- Sentinel (`None`) → forward sentinel to `speech_q`, then exit.
- Text item → `TTSEngine.synthesize(text)` → for each chunk, clear `speech_queue_empty` and `speech_q.put(chunk)` (drop + log warning if full, per §7).
- Catch/log exceptions per-item; never let one bad synthesis call kill the thread.
- `text_q.task_done()` after each item.

### 4.3 `PlaybackWorker` (Thread 2)
- Opens a persistent output audio stream at thread start using `config.sample_rate`, `config.channels`, `config.output_device`, `config.block_size` (e.g. `sounddevice.RawOutputStream`), avoiding per-chunk open/close overhead.
- Loop: blocking `speech_q.get()`.
- Sentinel (`None`) → close stream, exit.
- Audio chunk:
  - Log an **info**-level message when playback of a chunk **starts** (e.g. `"Playback started"` with chunk size/identifier).
  - `stream.write(chunk)`.
  - Log an **info**-level message when playback of that chunk **stops/completes** (e.g. `"Playback finished"`).
  - After completing the chunk, if `speech_q.empty()`, set `speech_queue_empty` (signals the caller that all currently-queued speech has been played).
- Catch/log exceptions per-item; never let one bad playback call kill the thread.
- `speech_q.task_done()` after each item.

### 4.4 `SpeechSynthesizer` (Coordinator / public class)
- Owns `text_q`, `speech_q`, `TTSEngine`, both worker threads, and the `SpeechConfig`.
- Exposes: `on_text_ready(text)`, `start()`, `stop(graceful=True)`.
- This is the only class the rest of the bigger project imports/instantiates.

---

## 5. Threading & Shutdown Model
- `queue.Queue` (thread-safe, in-process) — not `multiprocessing.Queue`.
- No shared mutable state across threads besides the queues; no additional locks needed.
- `on_text_ready` runs on the **caller's thread**; `SynthWorker` and `PlaybackWorker` are the only two threads owned by this module.

---

## 6. Dependencies
- `piper-tts` (Piper Python package + ONNX runtime backend)
- `sounddevice` (audio output; PortAudio wrapper) — confirm this matches what the rest of the bigger project already uses for audio I/O, to avoid mixing audio backends.
- `numpy` if needed for byte/array conversion between Piper output and the output stream.

Model files for the voice pack (e.g. `en_US-hfc_female-medium.onnx` + `.onnx.json`) are **not** managed by this module — the caller supplies their paths via `SpeechConfig`.

---

## 7. Backpressure & Error Handling

**Queue-full behavior:** Both `text_q` and `speech_q` are bounded at 100 frames. All enqueue operations (`on_text_ready`, and `SynthWorker` pushing to `speech_q`) use non-blocking `put_nowait()`. If a queue is full, the item is dropped, a warning is logged with enough context to identify it (the text itself, or a size/identifier for the audio chunk), and processing continues immediately. Neither the caller thread nor a worker thread ever blocks waiting for space.

**Startup failures:** An invalid or missing Piper model/config path passed via `SpeechConfig` causes `SpeechSynthesizer.__init__` to raise immediately, before `start()` is called. An unavailable or invalid output device causes `PlaybackWorker` to catch `sounddevice.PortAudioError`, log it, and exit — without crashing the caller's process.

**Per-item failures:** Any exception raised during synthesis of a single text item, or playback of a single audio chunk, is caught and logged with context, and the corresponding worker loop continues to the next queue item rather than terminating.

---

## 8. Module Layout (proposed)
```
./src/speech_synthesizer/
├── speech_config.py     # SpeechConfig dataclass
├── tts_engine.py         # TTSEngine (Piper wrapper)
├── synth_worker.py       # SynthWorker thread
├── playback_worker.py    # PlaybackWorker thread
└── speech_synthesizer.py      # SpeechSynthesizer: on_text_ready / start / stop (public API)
```
No `main.py` / CLI — this module is imported and driven entirely by the caller.

---

## 9. Acceptance Criteria
- [ ] `on_text_ready(text)` returns in constant time regardless of queue depth or whether Piper is mid-synthesis (never blocks caller thread).
- [ ] Text fed via `on_text_ready` is spoken, in order, using the voice pack specified in the caller-supplied `SpeechConfig`.
- [ ] Rapid successive `on_text_ready` calls queue and play back sequentially without dropped/overlapping audio, as long as neither queue exceeds its 100-frame capacity.
- [ ] When a queue is full (100 frames), the item is dropped and a warning is logged; no exception propagates to the caller and no thread blocks.
- [ ] An info-level log entry is emitted when playback of each audio chunk starts, and another when it finishes.
- [ ] `speech_queue_empty` is set once `speech_q` fully drains after playback, and is cleared as soon as new text or audio is enqueued.
- [ ] `stop()` performs a graceful shutdown: all already-queued text and audio are processed before threads exit, both threads are joined, and no thread is left hanging.
- [ ] A synthesis or playback error on one text item does not stop subsequent items from being processed.
- [ ] No configuration (voice pack, output device, sample rate) is hardcoded inside the module — all sourced from `SpeechConfig`.