# OpenVox 2.0 - Master Engineering Specification and Implementation Plan

**Date:** 2026-12-15
**Status:** Phases 1–6 implemented 2026-12-15 (appendices A, C, D, E).
**Scope:** The target architecture for OpenVox 2.0, a disposition for every
existing module, the contracts between subsystems, and a phased plan with
acceptance criteria. This document is the authority for 2.0 development: new
subsystems are built to it, and changes to it are made here first.

---

## 0. How to read this document

Every statement is marked by what it describes:

- **[EXISTS]** describes the code in this repository as of 2026-12-15, after
  the Phase 1 stabilization pass (appendix A). File references point at that
  code.
- **[PROPOSED]** describes a design that does not exist yet. Names, schemas and
  numbers under this tag are the plan, not behaviour you can rely on.
- **[DECISION NEEDED]** marks a choice the project owner has to make; section 18
  collects them.

Performance figures in this document are **targets to validate**, not
measurements. No benchmark harness exists yet (section 14).

---

## 1. Baseline: what OpenVox is today

**[EXISTS]** OpenVox is one Python package, `openvox` (about 3,400 lines under
`openvox/`), with seven engines behind small backend interfaces:

| Engine | Entry point | Backend today | Notes |
| --- | --- | --- | --- |
| STT | `openvox.stt.STTEngine` | `FasterWhisperBackend` + `SileroVAD` | 16 kHz mono only; streaming partials via LocalAgreement over a trailing window |
| TTS | `openvox.tts.TTSEngine` | `KokoroBackend` (ONNX) | 28 English voices, 24 kHz, `lang="en-us"` hard-coded |
| Streaming TTS | `TTSEngine.say_stream` → `SpeechHandle` | same | sentence-segmented; `stop()` barge-in; reports `spoken_text` |
| Clone | `openvox.clone.VoiceCloneEngine` | `ChatterboxBackend` | one process-wide model per device, guarded by a lock |
| Enroll | `openvox.enroll.VoiceEnrollEngine` | `ChatterboxEnrollBackend` | centroid (stage A) + coordinate search (stage B, GPU only) |
| Enhance | `openvox.enhance.EnhanceEngine` | `ResembleEnhanceBackend` | resemble-enhance installed `--no-deps`, deepspeed stubbed when absent |
| Agent | `openvox.agent.VoiceAgent` | composes STT + TTS + user LLM callable | VAD/STT barge-in, no echo cancellation |

Cross-cutting pieces that exist:

- `openvox/_paths.py`: per-user cache (`OPENVOX_CACHE_DIR` override) and
  offline mode (`OPENVOX_OFFLINE=1`), which blocks Kokoro downloads and sets
  `HF_HUB_OFFLINE` / `TRANSFORMERS_OFFLINE` for Hugging Face backends.
- `.ovx` v2 voice profiles (`openvox/enroll/profile.py`): zip of
  `manifest.json` + `tensors.safetensors`, SHA-256 checked, no unpickling.
- Per-engine dataclass configs (`stt/config.py`, `tts/config.py`, ...). Only
  STT has a loader (TOML + `OPENVOX_STT_*` env) and range validation.
- Tests: 224 unit tests run without models; integration tests (`-m
  integration`) need the real models and packages.

What does **not** exist: a shared runtime, an audio layer independent of
`sounddevice`, a model registry, a daemon or IPC surface, ROS 2 integration,
echo cancellation, wake word, diarization, multilingual TTS, benchmarks, or
long-running (soak) tests.

### 1.1 Structural weaknesses this spec addresses

1. **Each engine owns its own audio I/O.** `MicSource` (STT), `_StreamPlayer`
   (TTS), `TTSEngine.play` and `VoiceCloneEngine.play` (identical
   `sd.play`/`sd.wait` code) all talk to `sounddevice` directly. Nothing owns
   the devices, so full duplex is impossible to coordinate.
2. **The agent opens the microphone twice per turn.** `listen_once` opens one
   `MicSource` through `STTEngine.stream()`, and `_watch_barge_in` opens a
   second one while speaking (`openvox/agent/agent.py`). Both runs share one
   `StreamingTranscriber` and one VAD object, which is only safe because the
   two never overlap.
3. **Models are loaded by whoever asks.** Faster-Whisper, Kokoro, Chatterbox
   and resemble-enhance each use their own loader and cache. Nothing knows
   total memory use, and nothing can unload.
4. **No capability discovery.** Callers cannot ask a backend which languages,
   sample rates or streaming modes it supports. Kokoro is fixed to English
   (`kokoro_backend.py`), and STT requires 16 kHz (`vad.py`,
   `faster_whisper_backend.py`) without advertising either.
5. **The agent's state is free-form strings** (`"listening"`, `"thinking"`,
   `"speaking"`, `"interrupted"` passed to `on_state`), with no transitions,
   errors or recovery states.
6. **Configuration is per engine and only STT is validated.**

---

## 2. Goals, non-goals, principles

### 2.1 Goals [PROPOSED]

1. One **runtime** that owns audio devices, models and lifecycle, which every
   engine uses.
2. **True full duplex**: capture and playback open together for a session,
   with echo cancellation, so barge-in works on open speakers.
3. **Sovereign deployment**: provably no network use in sovereign mode, with
   verified, offline-provisioned models.
4. **Stable contracts**: typed audio and event types, backend capability
   discovery, cooperative cancellation.
5. **Integration surfaces** for robots and services: a headless daemon with
   local IPC, and a ROS 2 bridge, all built on the same runtime.
6. **Measured quality and performance**: benchmarks and release gates instead
   of "the demo works".

### 2.2 Non-goals for 2.0

- Training or fine-tuning models (on-device adaptation stays research).
- Bundling an LLM. The agent remains bring-your-own-LLM.
- A cloud service or remote API. Network transports are local-only (Unix
  socket / named pipe / loopback).
- A native C/C++ SDK. It is planned after 2.0 (section 12.4); 2.0 keeps the
  IPC protocol language-neutral so a native client can follow.

### 2.3 Design principles

1. **Engines compute, the runtime coordinates.** An engine never opens a
   device or downloads a model itself; it asks the runtime.
2. **Migrate, don't rewrite.** Existing algorithms (LocalAgreement, transcriber
   capture logic, segmenter, enrollment search, profile format) move behind
   the new interfaces largely unchanged. Every public 1.x entry point keeps
   working through 2.x via adapters (section 5.3).
3. **Optional dependencies stay optional.** `import openvox` and every
   `import openvox.<engine>` stay light; heavy imports happen when a backend
   is constructed. This holds today (tests `test_import_lean.py`,
   `test_capture.py::test_stt_light_modules_import_without_optional_deps`)
   and remains a release gate.
4. **Fail loudly, degrade explicitly.** Fallbacks (GPU to CPU, enhanced to raw
   clip) are logged and reported in health state, never silent.
5. **Recognition is not authorization.** Transcripts carry confidence. Whether
   a recognized phrase may trigger an action is decided outside OpenVox.

---

## 3. Module dispositions

Legend: **Retain** (keep as is), **Repair** (keep, fix specific issues),
**Refactor** (keep the logic, move it behind new interfaces), **Replace**
(superseded by a new component, removed after the deprecation window),
**Remove**.

### 3.1 Shared

| File | Disposition | Reason / action |
| --- | --- | --- |
| `openvox/__init__.py` | Refactor | Becomes the stable public facade (`openvox.Runtime`, version). Stays light. |
| `openvox/_paths.py` | Refactor | Cache root and offline flags move into `core/config` and the model store; keep the module as a thin compatibility shim. |

### 3.2 STT (`openvox/stt/`)

| File | Disposition | Reason / action |
| --- | --- | --- |
| `__init__.py` (`STTEngine`) | Refactor | Keep the class as the public facade. Backend/VAD construction moves to the ModelManager. `transcribe_file` loads the whole file into memory and reads WAV only; route it through the new file source and decoder (section 7.6). |
| `config.py` | Refactor | Becomes the `[stt]` section of the unified config schema (section 6.2). Its validation rules carry over. |
| `events.py` | Refactor | `PartialResult` / `FinalResult` become `stt.Partial` / `stt.Final` events with stream timestamps, utterance id, language and confidence (section 8.1). Old names stay as aliases. |
| `audio/sources.py` | Replace | `FileSource`, `ArraySource` and `MicSource` are replaced by Audio HAL capture sources (section 7). `MicStats` becomes the device health record. |
| `audio/vad.py` | Refactor | Moves under `audio/analysis/vad.py` as one implementation of a `VoiceActivityDetector` interface. It stays 16 kHz only; the audio layer resamples. |
| `engine/backend.py` | Refactor | `StreamingBackend` gains `capabilities()` and a cancellation token (section 8.1). |
| `engine/faster_whisper_backend.py` | Repair | Model loading via the ModelManager; report the effective device and compute type in health. The 16 kHz requirement is declared in capabilities, not only raised. |
| `engine/local_agreement.py` | Retain | Already handles sliding windows (Phase 1). A timestamp-aligned variant is a Phase 4 option, not a requirement. |
| `engine/transcriber.py` | Refactor | Pre/post-roll capture and stream timestamps are kept. It consumes `AudioFrame`s from a shared capture bus instead of owning a source, so the agent can listen and barge in on one stream. |
| `models.py` | Replace | Aliases move into model manifests (section 9). |
| `demo.py` | Repair | The PyAV loader moves into the audio layer's file decoder so the engine, not only the demo, accepts any format. |

### 3.3 TTS (`openvox/tts/`)

| File | Disposition | Reason / action |
| --- | --- | --- |
| `engine.py` (`TTSEngine`) | Refactor | Keep the facade. `play()` moves to the audio runtime. Voice resolution and the cloned-backend cache move to a `VoiceRegistry`. |
| `backend.py` | Refactor | `TTSResult` becomes the generic `AudioChunk` (it is already reused as a generic audio result by `clone` and `enhance`). `AudioDeviceError` merges with the duplicate in `stt/audio/sources.py`. `TTSBackend` gains `capabilities()`. |
| `kokoro_backend.py` | Repair | Language is hard-coded to `"en-us"`; expose language and voice metadata through capabilities. Provider selection and the CUDA DLL path setup move to the DeviceManager. |
| `cloned_backend.py` | Refactor | Becomes a thin adapter over the clone engine's shared model; no per-instance model state. |
| `models.py` | Replace | Kokoro URLs and the voice list become a model manifest. The download, verify and offline logic moves into the model store. |
| `voices.py` | Refactor | Becomes `VoiceRegistry`: built-in voices from manifests plus `.ovx` profiles from the ProfileManager. |
| `segment.py` | Retain | Abbreviation-aware splitting (Phase 1). Text normalization (numbers, dates, units) is a new stage in front of it (section 8.2). |
| `stream.py` | Refactor | `SpeechHandle` keeps its behaviour and becomes a `PlaybackSession` (section 7.5). `_StreamPlayer` is replaced by an `AudioSink` from the HAL. |
| `config.py` | Refactor | `[tts]` config section. |
| `demo.py` | Repair | Switch to the runtime facade. |

### 3.4 Clone, Enroll, Enhance

| File | Disposition | Reason / action |
| --- | --- | --- |
| `clone/engine.py` | Refactor | Keep the facade. `play()` (duplicate of `TTSEngine.play`) is removed in favour of the audio runtime. The enhanced-reference cache (`cache_dir("enhance/cache")`, keyed by path, mtime and size) gets a retention policy (section 13). |
| `clone/chatterbox_backend.py` | Refactor | The process-wide model cache and lock (Phase 1) become a ModelManager-owned model with a per-model inference queue. `_quiet_libraries` stays, scoped. |
| `clone/backend.py`, `clone/config.py` | Retain | Small; `[clone]` config section. |
| `enroll/engine.py` | Repair | Stage B runs only when `cuda_available` is true. Make the search device-independent with a budget. `min_clips` defaults to 1. [DECISION NEEDED] whether to require 3+ by default, with an explicit quick mode. |
| `enroll/search.py` | Retain | Coordinate search. Alternatives (CMA-ES, Bayesian) are benchmarked in Phase 7 before any change. |
| `enroll/scorer.py` | Repair | The score is speaker similarity minus a regularization penalty. Report it as "speaker similarity", alongside an intelligibility check (STT word error rate on the probes, section 8.4), not as a quality score. |
| `enroll/prep.py` | Repair | The clip gate is RMS and duration only. Add clipping, speech ratio (from VAD) and SNR estimates (section 8.4). |
| `enroll/aggregate.py` | Retain | Robust centroid is sound. |
| `enroll/profile.py` | Retain (v2) → extend (v3) | Safe format exists. v3 adds model compatibility, consent metadata and optional encryption (section 10). |
| `enroll/chatterbox_backend.py` | Refactor | Uses the shared model and `fork_rng` seeding (Phase 1); moves under the ModelManager. |
| `enhance/engine.py` | Repair | Input validation exists (Phase 1). Add output validation (duration ratio, sample rate) and an "enhance only if it helps" check (section 8.5). |
| `enhance/resemble_backend.py` | Repair | The deepspeed stubs and Windows path patch remain workarounds for an unmaintained dependency. Isolate them into a worker process in Phase 4 (section 8.5) so they cannot affect the host. |
| `enhance/config.py`, `enhance/backend.py` | Retain | `[enhance]` config section. |

### 3.5 Agent (`openvox/agent/`)

| File | Disposition | Reason / action |
| --- | --- | --- |
| `agent.py` (`VoiceAgent`) | Refactor | Re-implemented on the state machine (section 11) and the duplex coordinator. The constructor signature and `run()` stay. |
| `adapters.py` | Retain | `listen_once` / `speak_stream` stay as the low-level API, implemented over the runtime. |
| `llm.py` | Repair | Add cancellation (close the HTTP response on barge-in, today only done implicitly via generator close) and a sovereign-mode check that the base URL is loopback (section 13). |
| `turn.py` | Refactor | `ConversationHistory` bounds by turn count (12). Add a token or character budget and an "interrupted" flag per turn. |
| `config.py` | Refactor | `[agent]` config section. |
| `demo.py` | Repair | Switch to the runtime facade. |

### 3.6 Tests

| Area | Disposition |
| --- | --- |
| `tests/**` unit tests | Retain. They pin current behaviour and must keep passing through the migration (adapters, section 5.3). |
| `-m integration` tests | Retain. Run in a dedicated CI job with models provisioned (section 15). |
| New suites | Contract tests per backend interface, real-audio corpus, soak, fault injection, concurrency (section 15). |

---

## 4. Target architecture [PROPOSED]

```
                  ┌───────────────────────────────────────────────────────┐
 Integration      │ Python SDK (openvox.*)  CLI  Daemon+IPC  ROS 2 bridge  │
                  └──────────────┬────────────────────────────────────────┘
                                 │ public API / events
                  ┌──────────────▼────────────────────────────────────────┐
 Capabilities     │  STT   TTS   Clone   Enroll   Enhance   Agent(FSM)     │
                  └──────┬──────────────┬──────────────┬──────────────────┘
                         │ frames/chunks│ model handles│ profiles
                  ┌──────▼──────┐ ┌─────▼───────┐ ┌────▼──────────┐
 Runtime          │ Audio       │ │ Model       │ │ Storage       │
                  │ runtime     │ │ runtime     │ │ (profiles,    │
                  │ (HAL, bus,  │ │ (registry,  │ │  model store, │
                  │  duplex,AEC)│ │  devices)   │ │  config)      │
                  └──────┬──────┘ └─────┬───────┘ └────┬──────────┘
                  ┌──────▼──────────────▼──────────────▼──────────┐
 Core             │ Runtime: lifecycle · config · event bus ·      │
                  │ health · policy (dev / sovereign) · errors     │
                  └───────────────────────────────────────────────┘
```

### 4.1 Layering rules

1. Dependencies point downward only. Core imports nothing above it.
2. Capability engines never import `sounddevice`, `huggingface_hub`,
   `urllib` or another engine's internals. They receive frames, chunks and
   model handles from the runtime.
3. Integration surfaces use only the public API and the event bus.
4. Backends (Faster-Whisper, Kokoro, Chatterbox, resemble-enhance) are
   plugins registered with the model runtime. A backend may import its own
   third-party package, lazily.

### 4.2 Package layout

The target layout is reached incrementally; existing import paths keep working
(section 5.3).

```
openvox/
  core/          runtime.py lifecycle.py config/ events.py errors.py health.py policy.py
  audio/         types.py bus.py hal/ (devices, discovery, adapters/sounddevice.py, adapters/file.py)
                 resample.py analysis/ (vad.py, level.py) duplex/ (coordinator.py, aec.py)
  models/        registry.py manifest.py store.py manager.py devices.py bundle.py
  profiles/      manager.py format_v2.py format_v3.py
  stt/ tts/ clone/ enroll/ enhance/ agent/      (existing packages, refactored in place)
  integrations/  daemon/ (server.py, protocol.py)  (ROS 2 lives in a separate repo/package)
  cli/
```

Keeping the engine packages at their current paths (rather than moving them
under `engines/` as the audit suggested) avoids breaking every import for
little gain. [DECISION NEEDED] confirm.

---

## 5. Core runtime [PROPOSED]

### 5.1 Runtime object

```python
rt = openvox.Runtime.from_config("openvox.toml")   # or Runtime() for defaults
rt.start()                     # validates config, applies policy, starts audio + health
stt = rt.stt()                 # engines are obtained from the runtime
tts = rt.tts()
...
rt.stop()                      # drains sessions, unloads models, closes devices
```

- One `Runtime` per process is the normal case. Tests may create several.
- Lifecycle states: `CREATED → STARTING → RUNNING → STOPPING → STOPPED`, plus
  `FAILED`. Transitions are published on the event bus.
- `Runtime` is a context manager. `rt.stop()` is idempotent and bounded
  (default 5 s), then forces device closure.

### 5.2 Event bus

- In-process, typed, publish/subscribe. Each event is a frozen dataclass with
  `type`, `ts` (monotonic seconds), `session_id` and a payload.
- Delivery: synchronous to in-process subscribers on a dedicated dispatcher
  thread, with a bounded queue per subscriber. Slow subscribers drop events
  and get a `bus.Overflow` event, so audio threads are never blocked.
- The daemon and ROS 2 bridge are bus subscribers. They forward events, they
  do not reimplement engine logic.

### 5.3 Compatibility with 1.x

Every 1.x public name keeps working for at least two minor releases after
2.0:

- `STTEngine(...)`, `TTSEngine(...)`, `VoiceCloneEngine(...)`,
  `VoiceEnrollEngine(...)`, `EnhanceEngine(...)` and `VoiceAgent(...)` construct
  or attach to an implicit default `Runtime` when none is given.
- `PartialResult`, `FinalResult`, `TTSResult`, `FileSource`, `MicSource` and
  `ArraySource` remain as aliases or adapters.
- Deprecations emit `DeprecationWarning` once per name and are listed in the
  changelog.

### 5.4 Errors

One hierarchy under `openvox.errors.OpenVoxError`: `ConfigError`,
`PolicyError` (an action forbidden by the active policy, e.g. a download in
sovereign mode), `ModelError` (`ModelNotProvisioned`, `ModelIntegrityError`),
`AudioDeviceError` (unifying today's two classes), `BackendError`, and
`ProfileFormatError` (exists today in `enroll/profile.py`; it moves here).
Errors carry a stable `code` string for IPC clients.

### 5.5 Health

`rt.health()` returns a snapshot: lifecycle state, policy, per-device status
(open, sample rate, overflows, drops, as `MicStats` reports today), per-model
status (resident, device, effective precision, fallback reason), queue depths,
and recent errors. The daemon exposes it, and the ROS 2 bridge publishes it as
diagnostics.

---

## 6. Configuration [PROPOSED]

### 6.1 Format and precedence

One TOML file, versioned:

```toml
config_version = 2
[runtime]  policy = "development"   # or "sovereign"
[audio]    input_device = "default"  output_device = "default"  duplex = true  aec = "webrtc"
[models]   store = "/var/lib/openvox/models"  allow_download = true
[stt]      model = "openvox.stt.whisper.distil-large-v3"  language = "en"  pre_roll_ms = 300
[tts]      voice = "af_heart"  speed = 1.0
[agent]    barge_in = true  barge_in_debounce_s = 0.3
```

Precedence: built-in defaults < config file < `OPENVOX_<SECTION>_<KEY>`
environment variables < explicit constructor arguments. This extends the
existing STT loader (`Config.load`: TOML, then `OPENVOX_STT_*` env) to every
section.

### 6.2 Validation and migration

- Each section is a dataclass with the range checks STT already has
  (`Config.validate`). Unknown keys are errors (STT already rejects them).
- Cross-field rules (e.g. `audio.duplex = true` requires an output device;
  `policy = "sovereign"` requires `models.allow_download = false`).
- `config_version` drives migrations: a 1.x STT-only TOML is accepted as the
  `[stt]` section with a deprecation warning.
- `openvox config check FILE` prints the resolved configuration and every
  validation error.

---

## 7. Audio runtime [PROPOSED]

### 7.1 Data types

```python
@dataclass(frozen=True)
class AudioFormat:
    sample_rate: int            # Hz
    channels: int               # interleaved when > 1
    dtype: str = "float32"      # internal canonical type, range [-1, 1]

@dataclass(frozen=True)
class AudioFrame:               # capture side, fixed size
    samples: np.ndarray         # shape (n,) or (n, channels)
    fmt: AudioFormat
    t_start: float              # stream clock, seconds since the source opened
    seq: int                    # monotonically increasing; gaps = dropped frames
    source_id: str

@dataclass(frozen=True)
class AudioChunk:               # synthesis side, variable size (replaces TTSResult)
    samples: np.ndarray
    fmt: AudioFormat
    text: str | None = None     # segment text, used for heard-text tracking
    is_last: bool = False
```

All internal processing is float32 mono unless a component declares it handles
multichannel. The 16 kHz STT path and the 24 kHz TTS path are formats, not
assumptions.

### 7.2 Audio HAL

```python
class CaptureDevice(Protocol):
    info: DeviceInfo            # id, name, host API, channels, supported rates
    def open(self, fmt: AudioFormat, frame_ms: int) -> None: ...
    def frames(self) -> Iterator[AudioFrame]: ...
    def close(self) -> None: ...

class PlaybackDevice(Protocol):
    info: DeviceInfo
    def open(self, fmt: AudioFormat) -> None: ...
    def write(self, samples: np.ndarray) -> None: ...   # blocking, bounded latency
    def latency(self) -> float: ...                       # seconds of buffered output
    def abort(self) -> None: ...                          # drop buffered audio now
    def close(self) -> None: ...
```

Adapters, in order:

1. `sounddevice` adapter (wraps today's `MicSource` / `_StreamPlayer` logic,
   including the bounded queue and status counting) - Phase 2.
2. File and array adapters (replace `FileSource` / `ArraySource`; decode any
   format via PyAV when installed, else WAV only) - Phase 2.
3. Null and loopback adapters for tests and for routing synthesized audio to
   files or IPC - Phase 2.
4. ROS 2 audio topic adapter - Phase 6.
5. Platform-native adapters (ALSA/PipeWire, WASAPI, CoreAudio) only if the
   `sounddevice` adapter cannot meet a measured requirement - not planned.

Device discovery returns `DeviceInfo` lists. Hot-plug: on device loss the
adapter raises `AudioDeviceError`, the runtime publishes `audio.DeviceLost`
and retries opening with backoff (Phase 3).

### 7.3 Capture bus

One capture device per session feeds a **capture bus**: a bounded ring buffer
of `AudioFrame`s with multiple independent readers (VAD/STT, barge-in
detection, recording, IPC streaming). Each reader has its own cursor. A reader
that falls more than `audio.reader_lag_s` behind skips forward and records the
gap, which preserves today's `mic_queue_s` drop-oldest semantics per reader.

This removes the agent's second microphone: listening and barge-in detection
are two readers of the same stream.

### 7.4 Resampling

`audio.resample(samples, src_rate, dst_rate)` with a quality setting. Default
implementation: a polyphase resampler (`scipy.signal.resample_poly` when
available) with a pure-numpy fallback. The linear-interpolation fallback added
in Phase 1 (`tts/stream.py::_resample_linear`) is replaced. Conversions
happen at the bus boundary: a reader declares the format it needs.

### 7.5 Playback sessions

`PlaybackSession` generalizes today's `SpeechHandle`:

```
CREATED → STARTING → PLAYING → DRAINING → COMPLETED
              │          │          │
              └──────────┴──────────┴──→ STOPPING → CANCELLED
any state ──(error)──→ FAILED
```

- `stop()` moves to `STOPPING`, aborts the sink and cancels the producer's
  token. `CANCELLED` is entered only when the producer and the sink have both
  acknowledged. This is the Phase 1 `done` rule, made explicit.
- Each played chunk carries its `text`, and the session records
  `heard_text` from chunks the sink actually consumed (exists today as
  `spoken_text`).
- The session publishes `playback.Started`, `playback.Chunk` (with output
  timestamps), `playback.Completed` and `playback.Cancelled`. The duplex
  coordinator uses these as its reference timeline.

### 7.6 Full duplex and echo cancellation

The `DuplexCoordinator` owns one capture device and one playback device for a
session and runs:

1. **AEC**: removes the playback signal from the microphone signal using the
   playback reference stream and measured output latency. Candidates to
   evaluate in Phase 3: WebRTC AudioProcessing (AEC3, via Python bindings) and
   SpeexDSP's echo canceller. Selection criterion: echo return loss
   enhancement (ERLE) and double-talk performance on the test corpus (section
   15.3), plus licensing and ARM build support. [DECISION NEEDED] after the
   evaluation.
2. **Noise suppression and AGC** from the same library, when it provides them.
3. **Barge-in decision**: VAD on the *echo-cancelled* signal, plus a
   continuous-speech debounce (today's `barge_in_debounce_s`) and an optional
   energy margin over the residual echo estimate.

Requirements:

- The reference signal is exactly what was written to the playback device,
  timestamped in the same clock domain as capture frames.
- AEC is optional (`audio.aec = "none"`), in which case behaviour matches
  today's (headset recommended), and health reports `aec: disabled`.
- When AEC is enabled but cannot keep up (CPU overload), the coordinator
  falls back to half duplex (mute barge-in while speaking) and reports it.

### 7.7 Audio analysis

`VoiceActivityDetector` interface (`is_speech(frame) -> float` probability,
`reset()`), with Silero as the default implementation. Level metering (RMS,
peak, clipping count) per frame for health and enrollment clip scoring.

---

## 8. Capability engines

### 8.1 STT [EXISTS → PROPOSED]

Kept from today: VAD-gated utterances with pre-roll, post-roll and in-utterance
pauses, a trailing partial window, LocalAgreement commits, full-utterance final
pass, stream-relative timestamps.

Changes [PROPOSED]:

- Input: a capture-bus reader (any source) instead of a `FrameSource`.
- Events:

  ```python
  stt.SpeechStarted(utterance_id, t)
  stt.Partial(utterance_id, text, committed, volatile, t_audio_end)
  stt.Final(utterance_id, text, words, start, end, language, avg_logprob, no_speech_prob)
  stt.SpeechEnded(utterance_id, t)
  ```

- `StreamingBackend.capabilities()` returns `{sample_rates, languages,
  word_timestamps, language_detection}`.
- Cancellation: `transcribe(..., cancel=token)`. Faster-Whisper cannot be
  interrupted mid-call, so cancellation is checked between segments.
- Language: `language = None` (already accepted as `"auto"`) runs detection on
  the first utterance window and reports the detected language on
  `stt.Final`.
- Max utterance length (`stt.max_utterance_s`, default 30 s): when reached,
  force a final at the next low-energy point, so the final pass stays bounded.
- Vocabulary biasing: pass `hotwords` / `initial_prompt` through to
  Faster-Whisper where supported (Phase 4).
- Diarization and speaker ID: optional post-processing stage on finals that
  adds `speaker` to words (Phase 4, section 17). Candidate: pyannote.audio
  (check model licences and gated downloads against sovereign mode).

### 8.2 TTS [EXISTS → PROPOSED]

Kept: Kokoro ONNX backend, sentence-level streaming, abbreviation-aware
segmentation, cloned voices via `.ovx`, `stop()` barge-in, heard-text
tracking.

Changes [PROPOSED]:

- Pipeline: `text → normalize → segment → synthesize → post-process →
  PlaybackSession / sink`.
- Text normalization stage (numbers, dates, times, units, currency,
  abbreviations), language-aware, deterministic and unit-tested. It is the
  front of the segmenter and replaces nothing that exists.
- Pronunciation lexicon: per-deployment dictionary of word → phonemes (or
  respelling) applied before synthesis, for names and technical terms.
- `TTSBackend.capabilities()`: `{languages, voices, sample_rate, streaming:
  "segment" | "incremental", speed_range, ssml_subset}`. Kokoro today is
  `segment` streaming, English only.
- Language selection: remove the hard-coded `lang="en-us"`; the voice's
  language comes from the voice registry.
- Loudness: normalize chunks to a target loudness so built-in and cloned
  voices play at comparable levels.
- SSML: a small subset (`<break>`, `<say-as>`, `<prosody rate>`) mapped onto
  what each backend supports. Unsupported tags are stripped with a warning.

### 8.3 Clone [EXISTS → PROPOSED]

- Inference is serialized per model by the ModelManager's inference queue,
  which replaces the Phase 1 lock. Requests carry their own conditioning, seed
  and cancellation token. No request mutates shared state outside the queue
  worker.
- Every clone request is logged to the audit log (section 13) with the profile
  id. Generated audio keeps Chatterbox's watermark (exists, inherent to the
  model).

### 8.4 Enroll [EXISTS → PROPOSED]

- Clip quality assessment before embedding: duration, speech ratio (VAD),
  clipping percentage, SNR estimate and loudness. Report each clip's verdict
  in the enrollment report.
- Stage B on any device, with a time budget (`enroll.max_seconds`) instead of
  a CUDA gate. CPU users get fewer evaluations, not none.
- An **enrollment report**, saved inside the profile metadata: speaker
  similarity (today's score), intelligibility (WER of STT on the generated
  probes), clip verdicts, and stage used. No single "quality" number.
- `min_clips`: [DECISION NEEDED].

### 8.5 Enhance [EXISTS → PROPOSED]

- Run resemble-enhance in a **worker process** (`multiprocessing`, spawn
  start method). Its deepspeed stub and Windows `PosixPath` patch then live
  only in that process, and a crash cannot take down the host.
- Output validation: finite samples (exists), expected duration ratio, sample
  rate in the declared set.
- `enhance(..., only_if_better=True)`: compare an SNR estimate before and
  after, and return the original with a reason when enhancement does not help.
- Long-term: a lighter denoiser stage (for example RNNoise-class) that can run
  in real time on the capture path. Evaluate in Phase 3 alongside AEC.

---

## 9. Model runtime [PROPOSED]

### 9.1 Manifest schema

Every model is described by a manifest stored next to its files:

```json
{
  "manifest_version": 1,
  "model_id": "openvox.tts.kokoro.v1_0",
  "version": "1.0",
  "task": "text_to_speech",
  "backend": "kokoro_onnx",
  "files": [
    {"path": "kokoro-v1.0.onnx", "size": 0, "sha256": "<pinned digest>"},
    {"path": "voices-v1.0.bin",  "size": 0, "sha256": "<pinned digest>"}
  ],
  "source": {"url": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"},
  "license": "Apache-2.0",
  "languages": ["en"],
  "sample_rate": 24000,
  "devices": ["cpu", "cuda"],
  "precision": ["float32"],
  "requires": {"python": ["kokoro-onnx>=0.5.0"]}
}
```

Sizes and digests are filled in by a provisioning run on a connected machine.
They are not known in this repository today (the Phase 1 code records a
digest on first download and accepts pinned digests through environment
variables).

Initial manifests: Kokoro v1.0; Faster-Whisper `tiny`, `base`, `small`,
`distil-large-v3`, `large-v3` (today's `MODEL_ALIASES`); Silero VAD (bundled
in `pysilero-vad`); Chatterbox; resemble-enhance.

### 9.2 Model store

- Content-addressed layout under `models.store`:
  `store/<model_id>/<version>/files...` plus `manifest.json`.
- `install`, `verify`, `remove`, `list`, `pin`, `rollback` operations, exposed
  as `openvox models ...` CLI commands.
- Hugging Face-backed models are installed into the store (by snapshot) and
  loaded from local paths, so `HF_HUB_OFFLINE` is no longer the mechanism that
  keeps them offline.
- Verification on install always; on load, size check always and full hash
  when `models.verify_on_load = true` (default true in sovereign mode).

### 9.3 Offline bundles

`openvox bundle create --models a,b,c --out site.ovxbundle` on a connected
machine produces a single archive: manifests, files, and a bundle manifest
signed with an Ed25519 key (signing via the `cryptography` package).
`openvox bundle install site.ovxbundle --trust KEYFILE` verifies the signature
and every digest, then installs into the store. Unsigned bundles are rejected
in sovereign mode.

### 9.4 ModelManager and DeviceManager

- `rt.models.acquire(model_id, device="auto") -> ModelHandle` is
  reference-counted. Handles expose `infer(request, cancel)` through a
  per-model inference queue (one worker per model instance).
- Residency policy per model: `eager`, `lazy` (default), `pinned`. LRU eviction
  of unpinned models when the configured RAM/VRAM budget is exceeded.
- DeviceManager resolves `auto` / `cuda` / `cpu`, owns CUDA library setup
  (today in `kokoro_backend._prepare_cuda_libs`) and ONNX provider choice
  (today `_choose_provider`), records fallbacks with their reason, and
  reports free memory.
- Warm-up: an optional dummy inference at load, so the first real request
  does not pay JIT or kernel-selection cost.

#### 9.4.1 Numeric precision is per device and measured [EXISTS for Whisper]

CPUs and GPUs need different precisions, and GPUs differ among themselves.
Measured on one laptop (Whisper, 5 s utterance, median of 8 after warm-up):

| Compute type | CPU `base` | GPU (T1200, Turing 7.5) `base` | GPU `small` |
| --- | --- | --- | --- |
| int8 | 596 ms | 206 ms | - |
| int8_float32 | 588 ms | **160 ms** | **307 ms** |
| float32 | 800 ms | 191 ms | 529 ms |
| int8_float16 | n/a | 208 ms | 467 ms |
| float16 | n/a | 405 ms | 1382 ms |

So the textbook rule "float16 on GPU" is wrong on this card: float16 is the
*slowest* option. `openvox/core/devices.py` therefore picks precision in this
order:

1. an explicit `compute_type` the device supports;
2. a **measurement** for this GPU (or CPU), CTranslate2 version, model and
   goal, cached in `<cache>/devices/precision.json`. With
   `stt.precision_autotune = "gpu"` (default) the first GPU load of a model
   times every candidate on a packaged speech clip and caches the winner;
   `openvox tune` does the same ahead of time; `"always"` also tunes on CPU;
3. heuristics: device support, compute capability (< 7.0 has no fast
   float16), free GPU memory versus an estimate of the model's need (a large
   model on a small card gets int8 weights), and the goal.

`stt.precision_goal` states what to optimize:

| Goal | Allowed types | Typical result |
| --- | --- | --- |
| `speed` (default) | anything the device supports, incl. int8 weights | CPU int8; GPU measured winner |
| `balanced` | float16 / bfloat16 / float32 only | fastest unquantized float (float32 on the T1200) |
| `accuracy` | float32 only | float32 when it fits in free memory (large GPUs), else the best fitting type, with the reason |

Every engine reports its effective device, precision and the reason
(`FasterWhisperBackend.precision_reason`), so fallbacks are visible. Kokoro
(ONNX) and the Torch engines (Chatterbox, resemble-enhance) do not yet use
this selector: Kokoro has fp32 and int8 model files that a manifest could
offer per device, and the Torch engines could use fp16/bf16 autocast. Both
are Phase 4 work, measured with the same harness before adoption.

---

## 10. Voice profiles [EXISTS → PROPOSED]

### 10.1 v2 (exists)

Zip of `manifest.json` + `tensors.safetensors`. The manifest has format id,
schema 2, score, metadata and field layout, plus the SHA-256 of the tensor
blob. Size limits: 64 MiB per file, 1 MiB manifest, 48 MiB tensors. Legacy v1
pickles are refused unless `trust_legacy=True`, with `VoiceProfile.migrate`
for one-time conversion.

### 10.2 v3 additions [PROPOSED]

- `profile_id` (UUID) and `created_at`.
- `model_compat`: the `model_id` and version the conditioning was made with.
  Loading under a different model warns, or fails in sovereign mode.
- `consent`: `{subject, obtained_by, date, scope, reference}`. Free text, but
  required by the enroll CLI in sovereign mode.
- Optional encryption at rest: the tensor blob is encrypted with AES-GCM under
  a key from the platform keyring or a key file. The manifest records only the
  key id.
- Optional signature: Ed25519 over manifest and blob.
- v2 files remain loadable. v3 is written once the ProfileManager lands
  (Phase 5).

### 10.3 ProfileManager

Profile directory with an index; `list`, `import` (validates, copies),
`export`, `delete` (secure delete of the file), `migrate`. The TTS voice
registry reads from it, so voices can be referenced by profile id as well as
by path.

---

## 11. Voice agent [PROPOSED]

### 11.1 States and transitions

| From | Event | To | Action |
| --- | --- | --- | --- |
| IDLE | `start()` / wake word | LISTENING | open capture reader |
| LISTENING | `stt.Final(text)` non-empty, not stop phrase | THINKING | call LLM with prior history + text |
| LISTENING | `stt.Final(stop_phrase)` | STOPPING | |
| THINKING | first LLM chunk | SPEAKING | start PlaybackSession |
| THINKING | user speech (barge-in during thinking) | LISTENING | cancel LLM stream |
| THINKING | LLM error | ERROR | |
| SPEAKING | `playback.Completed` | LISTENING | append user + assistant turns |
| SPEAKING | barge-in decision | INTERRUPTED | `session.stop()`, cancel LLM stream |
| INTERRUPTED | `playback.Cancelled` + interrupting `stt.Final` | THINKING | append user + heard-only assistant turn (`interrupted=True`), then the new user text |
| INTERRUPTED | no final within `barge_in_final_timeout_s` | LISTENING | append user + heard-only assistant turn |
| ERROR | `on_error = "continue"` | RECOVERING → LISTENING | drop the failed turn (today's behaviour) |
| ERROR | `on_error = "raise"` | STOPPING | re-raise from `run()` |
| any | `stop()` / Ctrl-C | STOPPING → SHUTDOWN | cancel everything, close sessions |

- Each transition publishes `agent.StateChanged(from, to, reason)`.
  `on_state` keeps receiving the new state's lower-case name for
  compatibility.
- The state machine is a pure object (state + transition table) tested
  without audio. The I/O side feeds it events.
- History rules (from Phase 1): the LLM receives prior turns plus the current
  text once; failed turns leave no dangling user message; interrupted turns
  record only heard text.

### 11.2 LLM contract v2

```python
def respond(user_text: str, history: list[Turn], *, cancel: CancelToken | None = None
            ) -> str | Iterator[str]: ...
```

`cancel` is optional and passed only if the callable accepts it, so 1.x
callables keep working. Built-in helpers close their HTTP response when
cancelled.

### 11.3 Deferred

Wake word (candidate: openWakeWord), tool calling, multi-session agents and
persistence of history are out of 2.0 scope beyond the IDLE state hook.

---

## 12. Integration surfaces [PROPOSED]

### 12.1 Python SDK

`openvox.Runtime` plus the engine facades are the supported API. Semantic
versioning from 2.0: breaking changes only in major versions, deprecations
for two minors.

### 12.2 CLI

`openvox` with subcommands: `stt`, `tts`, `clone`, `enroll`, `enhance`,
`agent` (today's six `openvox-*-demo` scripts, kept as aliases), plus
`models`, `bundle`, `profiles`, `config`, `devices`, `health`, `daemon`.

### 12.3 Daemon and IPC

- `openvox daemon --config FILE` runs a Runtime headless.
- Transport: Unix domain socket (Linux/macOS) or named pipe (Windows).
  Loopback TCP only when explicitly enabled, never on non-loopback addresses.
- Protocol: length-prefixed JSON messages for control and events; binary
  frames for audio (PCM float32 or int16, declared format). The messages are
  versioned (`protocol: 1`) and documented, so a C/C++ or Rust client can be
  written without Python.
- Methods: `speak`, `stop`, `transcribe_stream` (subscribe), `health`,
  `models.list`, `profiles.list`, `agent.start/stop`.
- Access control: socket file permissions (owner/group). No authentication
  layer beyond OS permissions in 2.0.
- Service units: a systemd unit and a Windows service wrapper (Phase 5).

### 12.4 ROS 2 bridge

A **separate package** (`openvox_ros`, rclpy) plus `openvox_msgs`, so the core
never depends on ROS.

| Interface | Type | Purpose |
| --- | --- | --- |
| `/openvox/stt/partial` | topic, `openvox_msgs/Transcript` | partial hypotheses |
| `/openvox/stt/final` | topic, `openvox_msgs/Transcript` | finals with words, timestamps, confidence |
| `/openvox/tts/speak` | action, `openvox_msgs/Speak` | speak text; feedback = progress; cancel = barge-in |
| `/openvox/tts/stop` | service, `std_srvs/Trigger` | stop all playback |
| `/openvox/agent/state` | topic | agent state changes |
| `/openvox/audio/in`, `/openvox/audio/out` | topic, `audio_common_msgs`-compatible | optional raw audio routing |
| `/diagnostics` | `diagnostic_msgs/DiagnosticArray` | runtime health |

Commands recognized from speech are published as transcripts with confidence
only. The bridge never maps speech to robot actions.

A native C/C++ client library over the IPC protocol is planned for after 2.0.

---

## 13. Security [PROPOSED unless noted]

### 13.1 Policies

| | `development` (default) | `sovereign` |
| --- | --- | --- |
| Model downloads | allowed | forbidden (`PolicyError`) |
| Model verification on load | size check | size + full SHA-256 |
| Bundles | unsigned allowed | signed by a trusted key only |
| LLM endpoints | any URL | loopback / Unix socket only |
| Legacy `.ovx` v1 | `trust_legacy=True` allowed | forbidden |
| Profile encryption | optional | required |
| Temp/cache audio | default retention | retention limit + secure delete |
| Config | mutable | read-only after start; changes need restart |

`OPENVOX_OFFLINE=1` [EXISTS] becomes a shorthand for the download row of
sovereign mode and keeps working.

Sovereign mode is enforced in two ways: OpenVox's own code checks the policy
before any network call, and a test runs the full pipeline with outbound
sockets blocked (section 15.5). The second check catches third-party
libraries that open connections on their own.

### 13.2 Threat model (summary)

| Threat | Control |
| --- | --- |
| Malicious `.ovx` executes code | v2 format, no unpickling [EXISTS] |
| Tampered or truncated model files | manifests with SHA-256, signed bundles |
| Supply-chain compromise of dependencies | lockfiles with hashes, SBOM (CycloneDX), vulnerability scan in CI |
| Audio or transcripts leaking to logs | logs never contain audio; transcripts logged only at DEBUG and only when `logging.transcripts = true` |
| Cached audio retained indefinitely | today the clone engine caches enhanced reference audio indefinitely in `enhance/cache`; add max age/size and `openvox cache purge` |
| Other local users reading profiles or IPC | files created 0600 / owner-only ACL; socket permissions |
| Unauthorized voice cloning | consent metadata (v3), clone audit log, watermark retained |

### 13.3 Audit log

Append-only JSON lines file of security-relevant events: model install and
verify results, bundle installs, profile import/export/delete, clone
requests by profile id, policy violations. No audio or transcript content.

---

## 14. Performance [PROPOSED]

### 14.1 Metrics

Collected by a benchmark harness (`openvox bench`) per model × device ×
configuration, written as JSON for regression tracking:

| Metric | Definition |
| --- | --- |
| Model load time | `acquire()` to ready, cold and warm cache |
| STT partial latency | end of speech frame → first `stt.Partial` containing it |
| STT final latency | `stt.SpeechEnded` → `stt.Final` |
| STT real-time factor | processing time / audio time, final pass |
| TTS time to first audio | `speak()` call → first sample written to the device |
| Barge-in latency | onset of user speech → playback silent |
| Agent turn latency | `stt.Final` → first agent audio, LLM excluded (stub LLM) |
| Peak RAM / VRAM | per model and for the full agent |
| Cancellation latency | `stop()` → session `CANCELLED` |
| Drops / overflows | per hour of capture under load |

### 14.2 Initial targets (to validate in Phase 2, then fix)

Phase 2 measurements on the reference laptop (Intel CPU + NVIDIA T1200 4 GB),
Whisper `base`, 5 s utterance, automatic precision:

- CPU (int8): final pass about 0.6-1.05 s (target ≤ 1.5 s: met). One partial
  pass over a 2 s window costs about 0.9-1.2 s on CPU, longer than the 500 ms
  partial interval, so on CPU-only machines partials lag speech. Phase 4
  should make the partial cadence adaptive (skip a pass while one is running)
  or use a smaller model for partials.
- GPU (measured int8_float32): final pass 160 ms (target ≤ 300 ms: met).
- Resampler: about 30x real time per core, pure numpy; capture bus with three
  readers: about 39x real time.
- Kokoro TTS was not installed on the reference machine, so time to first
  audio and cancellation latency remain unmeasured; `openvox bench --only
  tts` measures them where Kokoro is installed.


| Metric | Target, desktop GPU | Target, CPU-only |
| --- | --- | --- |
| TTS time to first audio (Kokoro, one sentence) | ≤ 300 ms | ≤ 800 ms |
| STT final latency (`base`, 5 s utterance) | ≤ 300 ms | ≤ 1.5 s |
| Barge-in latency (AEC on) | ≤ 250 ms | ≤ 400 ms |
| Cancellation latency (Kokoro) | ≤ 100 ms to silence, ≤ 1 s to `CANCELLED` | same |
| Capture drops | 0 per hour at idle and during TTS | 0 per hour at idle |

The README's "sub-100 ms full-duplex loop" ambition is not a 2.0 gate until
measurements show it is reachable on target hardware.

### 14.3 Hardware matrix [DECISION NEEDED]

Proposed tiers: (1) x86-64 + NVIDIA GPU, Windows and Linux; (2) x86-64
CPU-only, Windows and Linux; (3) NVIDIA Jetson Orin (ARM64, CUDA). Tier 3
needs ARM wheels for ctranslate2, onnxruntime-gpu and the chosen AEC library,
which must be confirmed before committing to it.

---

## 15. Test strategy [PROPOSED unless noted]

### 15.1 Layers

1. **Unit** [EXISTS, 224 tests]: no models, no devices. Fakes for backends,
   VAD and `sounddevice`.
2. **Contract tests**: one parametrized suite per interface
   (`StreamingBackend`, `TTSBackend`, `CaptureDevice`, `PlaybackDevice`,
   `VoiceActivityDetector`). Every implementation, fake or real, must pass it.
3. **Integration** [EXISTS, `-m integration`]: real models, provisioned in CI
   from a cached model store.
4. **Real-audio corpus**: a versioned set of recordings with transcripts
   covering quiet and loud speakers, noise types (fan, traffic, machinery,
   babble), reverberant rooms, far-field, accents, and double-talk recordings
   with known playback reference for AEC. Metrics: WER, onset/offset clipping
   (compare utterance bounds to labels), ERLE.
5. **Soak**: 24 h (nightly) and 72 h (release) continuous agent operation with
   a scripted speaker and a stub LLM. Pass = no RSS growth beyond 5% after
   warm-up, no thread or handle growth, no stuck states, zero unexplained
   drops.
6. **Fault injection**: device unplug/replug, `stream.write` raising, model
   file corruption, LLM connection reset mid-stream (the Phase 1 hang
   regression class), disk full during profile save, SIGTERM during playback.
7. **Concurrency**: parallel speak/clone/transcribe requests against shared
   models, asserting no cross-request contamination (extends
   `tests/clone/test_concurrency.py`).
8. **Policy**: sovereign-mode run with outbound network blocked at the socket
   level. Any connection attempt fails the test.

### 15.2 CI

| Job | Trigger | Content |
| --- | --- | --- |
| unit | every push | unit + contract tests with fakes, Python 3.11 and 3.12, Windows + Linux |
| lean-import | every push | import every engine with optional deps blocked |
| integration | daily + pre-release | real models from the cached store, CPU |
| gpu | pre-release | integration + benchmarks on a GPU runner |
| corpus | weekly + pre-release | WER, clipping and ERLE on the corpus, compared to baseline |
| soak | nightly (24 h), release (72 h) | section 15.1 item 5 |
| supply-chain | weekly | SBOM, vulnerability scan, lockfile audit |

---

## 16. Dependencies and packaging [PROPOSED]

Current extras [EXISTS]: `stt`, `stt-demo`, `tts`, `tts-gpu`, `clone`,
`enhance`, `enroll`, `agent`, `dev`, `all`. Known problems: `all` installs only
STT and TTS; `enhance` does not install `resemble-enhance` (it must be
installed with `--no-deps` by hand because of its pins); `tts` and `tts-gpu`
conflict.

Plan:

- Extras: `core` (numpy, platformdirs), `audio` (sounddevice, scipy, av),
  `stt`, `tts` | `tts-gpu`, `clone`, `enhance`, `enroll`, `agent`, `aec`,
  `daemon`, `dev`. `all` = every non-conflicting extra (CPU flavour), and the
  README states it explicitly.
- resemble-enhance: vendor only its inference modules (MIT) into
  `openvox/enhance/_vendor/` with attribution, removing the `--no-deps`
  install step and the deepspeed stub. [DECISION NEEDED] vendor vs. keep the
  workaround.
- Lockfiles per tier (`uv` or `pip-tools`, with hashes) for CI and the
  offline bundle. Libraries keep ranges in `pyproject.toml`.
- Supported Python: 3.11 and 3.12 (current classifiers).

---

## 17. Milestones and acceptance criteria

Phase 1 (stabilization) is complete; see appendix A.

### Phase 2 - Core and audio runtime foundations

Deliverables: `core/` (Runtime, lifecycle, event bus, errors, unified config
with migration), `audio/types.py`, capture bus, `sounddevice` + file + null
adapters, polyphase resampler, `PlaybackSession`, benchmark harness skeleton.

Acceptance:
- STT, TTS and agent run on the Runtime; all existing tests pass unchanged
  through the 1.x adapters.
- The agent uses one capture device per session (listening and barge-in are
  two bus readers). Verified by a test that counts device opens.
- `openvox config check` validates every section; unknown keys and
  out-of-range values fail.
- Benchmarks produce the section 14.1 metrics for Kokoro and Whisper `base`
  on CPU; the initial targets in 14.2 are confirmed or revised.

### Phase 3 - Full duplex

Deliverables: DuplexCoordinator, AEC integration (after the evaluation in
7.6), noise suppression/AGC, device hot-plug recovery, the AEC part of the
corpus.

Acceptance:
- With loudspeaker playback and no user speech, zero false barge-ins over the
  30-minute self-talk corpus.
- Barge-in latency target (14.2) met on tier 1 and 2 hardware.
- ERLE above the threshold fixed by the evaluation, reported per release.
- Unplugging and replugging the microphone during a session recovers without
  restarting the process.

### Phase 4 - Engine upgrades

Deliverables: STT events v2, language detection, max-utterance handling,
hotwords; TTS normalization stage, lexicon, capabilities, loudness, SSML
subset; enrollment clip scoring, device-independent stage B, enrollment
report; enhancement worker process; clone inference queue; optional
diarization stage.

Acceptance:
- Corpus WER no worse than the Phase 2 baseline; onset/offset clipping rate
  below the threshold set from the Phase 2 baseline.
- Normalization unit suite (numbers, dates, units) passes for English.
- Concurrency suite passes with 8 parallel clone requests on one model.
- resemble-enhance runs in a child process; host-process `sys.modules` and
  `pathlib` are untouched (asserted by test).

### Phase 5 - Sovereign deployment

Deliverables: model manifests and store, `models` and `bundle` CLI, signed
bundles, sovereign policy, profile v3 and ProfileManager, audit log, cache
retention, daemon with IPC, service units.

Acceptance:
- Cold install of a tier-2 machine from a signed bundle with networking
  disabled, then a full agent session, passes the blocked-network test.
- Tampering with any byte of a bundled model or profile is detected before
  use.
- Daemon protocol documented, with a test client in a non-Python language
  (or a raw-socket test) driving `speak` and `transcribe_stream`.

### Phase 6 - Robotics integration

Deliverables: `openvox_ros` and `openvox_msgs` packages, ROS audio adapter,
diagnostics publisher, Jetson validation (if tier 3 is confirmed).

Acceptance:
- ROS 2 launch file brings up STT, TTS and agent nodes; the `Speak` action
  supports cancel; diagnostics show model and device health.
- 24 h soak passes on the target robot hardware.

### Phase 7 - Research and optimization (continuous)

Evaluation harness for candidate models (incremental TTS, streaming ASR,
quantized models, alternative enrollment search). Every candidate is compared
against the current backend on the corpus and benchmarks before adoption.

---

## 18. Decisions needed from the project owner

1. **Package layout:** decided 2026-12-15: engines stay at
   `openvox/<engine>/` (recommended default, adopted for Phase 2).
2. **AEC library:** evaluated 2026-12-15 (appendices D, F). SpeexDSP has no
   Windows wheels. `auto` = WebRTC AEC3 (Apache-2.0 `livekit` wheel), the only
   backend with zero false barge-ins in the 30-minute soak; built-in numpy
   canceller as the dependency-free fallback. `hybrid` (numpy linear filter
   into AEC3) keeps a soft-spoken user's interruptions, which AEC3 alone
   suppresses, at the cost of one false barge-in per 30 minutes. The neural
   DTLN-aec (MIT) was evaluated and rejected: 930 false barge-ins in 30
   minutes alone, 122 behind the linear filter (appendix F); it stays an
   evaluation-only backend for real-room retests. Decided 2026-12-15.
   Open: `livekit` on the ARM targets.
3. **Hardware tiers:** tiers 1 and 2 (x86-64 with or without an NVIDIA GPU)
   are verified on Windows. Jetson (tier 3) remains unverified: no ARM
   hardware was available. Open for the owner.
4. **Enrollment minimum clips:** open for the owner. `min_clips = 1` is kept
   (changing it would break existing callers).
5. **resemble-enhance:** kept as a `--no-deps` install with worker-process
   isolation, now asserted by tests; its model directory is passed explicitly,
   so its `git pull` downloader never runs (appendix H). Vendoring stays
   possible later.
6. **Daemon authentication:** decided 2026-12-15: Unix sockets rely on file
   permissions; loopback TCP requires a per-run token from an owner-only file
   (appendix F).
7. **Diarization model:** decided 2026-12-15: Chatterbox's MIT speaker
   encoder, already in the model store; no gated or non-commercial model
   (appendix H).

---

## Appendix A - Phase 1 changes (completed 2026-12-15)

- Agent: current user message sent to the LLM once; failed turns leave no
  dangling user message; interrupted turns record only heard text; the
  barge-in watcher keeps running after a short blip; streams closed
  explicitly; LLM stream errors and malformed lines raise clear errors;
  optional system prompt.
- STT: pre-roll, post-roll and in-utterance pauses kept; stream-relative
  timestamps; VAD reset per run; LocalAgreement handles sliding windows;
  bounded microphone queue with drop and status counters; lazy optional
  imports; config range validation and unknown-key rejection; CPU-safe compute
  type selection and device-error-only GPU fallback.
- TTS: `done` means the worker and playback really stopped; synthesis errors
  no longer hang `wait()`; upstream text streams are closed on stop;
  `spoken_text`; mismatched chunk rates resampled; abbreviation-aware
  segmentation; race-safe, verified, offline-aware Kokoro downloads; cloned
  voices cached per engine.
- Clone/Enroll: one shared Chatterbox model per device with a conditioning
  lock; seeded generation inside `torch.random.fork_rng`; profile format v2.
- Enhance: deepspeed stubbed only when absent; Windows path patch scoped to
  each call; input and output validation.
- Cross-cutting: `OPENVOX_OFFLINE`, `OPENVOX_CACHE_DIR`.

## Appendix B - Glossary

- **AEC**: acoustic echo cancellation, removing the device's own playback
  from the microphone signal.
- **ERLE**: echo return loss enhancement, how many dB of echo AEC removes.
- **Barge-in**: the user interrupting playback by speaking.
- **LocalAgreement**: committing words that two consecutive hypotheses agree
  on.
- **Pre-roll / post-roll**: audio kept before speech onset / after speech
  end.
- **Sovereign mode**: the locked-down deployment policy in section 13.

## Appendix C - Phase 2 implementation record (2026-12-15)

Implemented with the recommended defaults (engines stay in place; the
runtime is opt-in, so 1.x code is unchanged):

| Spec item | Where | Status |
| --- | --- | --- |
| Errors with stable codes (5.4) | `openvox/core/errors.py` | done; the two `AudioDeviceError` classes and `ProfileFormatError` now alias it |
| Event bus (5.2) | `openvox/core/events.py` | done; per-subscriber thread and bounded queue, overflow reported as `BusOverflow` |
| Lifecycle (5.1) | `openvox/core/lifecycle.py`, `runtime.py` | done |
| Runtime facade (5.1) | `openvox.Runtime` | done: `stt()`, `tts()`, `agent()`, `capture_bus()`, `playback_device()`, `health()`; policy applied to the process env on start and restored on stop |
| Unified config (6) | `openvox/core/config.py` | done: all nine sections, file < env < overrides, unknown keys and bad types rejected, legacy STT TOML migrated with a warning; range checks added to TTS, clone, enroll and enhance configs |
| Audio types (7.1) | `openvox/audio/types.py` | done |
| HAL (7.2) | `openvox/audio/hal/` | done: sounddevice capture/playback, file (WAV, or any format via PyAV), array, null, memory adapters; device listing |
| Capture bus (7.3) | `openvox/audio/bus.py` | done: one device, independent readers, history, lag skip with `CaptureGap`, per-reader resampling to fixed frames |
| Resampling (7.4) | `openvox/audio/resample.py` | done: polyphase Kaiser-sinc, about -88 dB error, streaming output identical to batch; replaces the linear resampler |
| Playback sessions (7.5) | `openvox/tts/stream.py` | done as `SpeechHandle.state` (`PlaybackState`) plus `PlaybackStateChanged` events; playback goes through a `PlaybackDevice` |
| Device and precision selection (9.4) | `openvox/core/devices.py`, `openvox/stt/engine/tune.py` | done for Whisper (9.4.1) |
| CLI (12.2) | `openvox config check/default`, `devices`, `health`, `tune`, `bench` | partial: models, bundle, profiles and daemon are later phases |
| Benchmarks (14) | `openvox bench` | done for resampler, capture bus, STT, STT precision sweep and TTS (TTS needs Kokoro) |

Acceptance (section 17, Phase 2):

- Existing tests pass unchanged: yes (except the two default-device
  assertions, updated because the STT and TTS defaults are now `auto`).
- One capture device per agent session: verified by
  `tests/core/test_runtime.py::test_agent_listens_and_watches_for_barge_in_on_one_microphone`.
- `openvox config check` rejects unknown keys and out-of-range values: yes
  (`tests/core/test_config.py`).
- Benchmarks for Kokoro and Whisper `base`: Whisper done; Kokoro pending
  installation (14.2).

Not done in Phase 2: `transcribe_file` still reads 16 kHz mono WAV only
(the file adapter can decode anything, but switching would change a pinned
behaviour; do it with the STT events v2 change in Phase 4); the agent still
reports string states (the state machine is section 11).

## Appendix D - Phase 3 implementation record (2026-12-15)

### D.1 Library evaluation

| Candidate | Installable here (Windows, Python 3.11) | Notes |
| --- | --- | --- |
| SpeexDSP (`speexdsp`) | no: source only, no wheels | needs a C toolchain |
| `webrtc-audio-processing` | no: source only, no wheels | needs a C++ toolchain |
| WebRTC APM via `livekit` 1.3 | yes: prebuilt wheel, Apache-2.0 | AEC3, noise suppression, high-pass, AGC; local processing, no network use; 10 ms int16 frames |
| Built-in numpy canceller | always | written for OpenVox: partitioned-block frequency-domain NLMS, two-path double-talk protection, GCC-PHAT bulk delay, residual echo suppression |

### D.2 Results (simulated rooms, Silero VAD + the agent's 0.3 s debounce, 2 s warm-up guard)

Eight targeted scenarios (`openvox duplex eval`), 14 s each:

| Scenario | none: false | numpy: ERLE / false | WebRTC: ERLE / false |
| --- | --- | --- | --- |
| echo only | 11 | 31 dB / 0 | 31 dB / 0 |
| loud, distorting speaker | 12 | 37 dB / 0 | 42 dB / 0 |
| reverberant room (RT60 0.6 s) | 0 | 21 dB / 1 | 24 dB / 0 |
| 260 ms output latency | 12 | 31 dB / 0 | 30 dB / 0 |
| echo path change mid-way | 11 | 24 dB / 0 | 22 dB / 0 |
| user barges in | detected (+9 false) | detected in 296 ms, user -2.9 dB | detected in 360 ms, user -3.6 dB |
| soft user (-10 dB) barges in | detected in 1.9 s (+8 false) | detected in 520 ms, user -7.3 dB | **missed**, user -8.2 dB |

30-minute randomized self-talk soak (`openvox duplex eval --soak-minutes 30`;
15 rooms, delay 20-300 ms, RT60 0.15-0.5 s, echo -6..+6 dB, 30% distorting):

| Backend | False barge-ins in 30 min | ERLE min / median | Speed |
| --- | --- | --- | --- |
| none | 1248 | 0 / 0 dB | - |
| numpy | 5 (rooms with 190-220 ms delay plus long tails, or speaker distortion) | 17.6 / 30.5 dB | 37x real time |
| WebRTC AEC3 | **0** | 19.5 / 33.0 dB | 80x real time |

Corpus caveats: the speech material is one packaged clip, pitch-shifted, and
rooms are synthetic; real-room numbers come from `openvox duplex check`
(plays speech through the speakers and records the microphone; not yet run on
reference hardware).

### D.3 What was built

| Item | Where |
| --- | --- |
| Canceller interface and backends | `openvox/audio/duplex/aec.py` (`EchoCanceller`, `NumpyEchoCanceller`, `WebRTCEchoCanceller`, `WarmupGuard`) |
| Duplex coordinator | `openvox/audio/duplex/coordinator.py`: reference tap on every runtime playback device, echo cancellation in the capture thread before any reader, reference cleared on abort, half-duplex fallback when processing exceeds 80% of real time, `DuplexState` events |
| Warm-up guard | mic muted during playback until 2 s of far-end audio has been learned (`audio.aec_warmup_s`); the learned state persists for the session |
| Hot-plug recovery | `CaptureBus(reconnect=True)`: reopen with backoff, `CaptureLost` / `CaptureRecovered` events, PortAudio device re-scan when no OpenVox output stream is open |
| Config | `[audio] aec = "auto"/"webrtc"/"numpy"/"none"`, `aec_warmup_s`, `noise_suppression`, `auto_gain_control`, `reconnect`; extra `openvox[aec]` |
| Evaluation | `openvox/audio/duplex/evaluate.py`, `simulate.py` (real-time simulated room as device pair), `openvox duplex eval/check` |
| Agent fix | the barge-in watcher opened its own `MicSource`, bypassing the runtime (Phase 2 regression: on a runtime without sounddevice it failed silently); it now reads the shared capture bus via `STTEngine.open_source()` |

### D.4 Acceptance (section 17, Phase 3)

- Zero false barge-ins over 30 minutes of self-talk: **met with WebRTC AEC3**
  (simulated corpus); the numpy fallback has 5.
- Barge-in latency target (14.2): detection 296-360 ms after speech onset
  plus the cut, on the simulated corpus; to be confirmed on hardware.
- ERLE reported per release: `openvox duplex eval --json`.
- Microphone unplug/replug recovers without restarting: verified with a
  failing test device (`tests/audio/test_duplex.py`); not yet on a physical
  USB microphone.
- End to end: `tests/agent/test_duplex_agent.py` runs the real agent in a
  simulated room with Silero VAD: with AEC it never interrupts itself, without
  AEC it does, and a real user still interrupts it.

Not done: a physical-room corpus; noise suppression is available (WebRTC) but
not evaluated; ARM builds of `livekit` unverified.

## Appendix E - Phases 4, 5, and 6 implementation record (2026-12-15)

| Spec item | Where | Status |
| --- | --- | --- |
| Cooperative cancellation (`CancelToken`) | `openvox/core/cancel.py` | done |
| Sovereign policy enforcement & audit log | `openvox/core/policy.py`, `audit.py`, `runtime.py` | done; loopback LLM check, read-only config in sovereign mode, audio/transcript-free JSONL audit log |
| STT v2 (any-format chunked `transcribe_file`, `capabilities()`, `max_utterance_s`, `hotwords`, `CommandRecognizer`) | `openvox/stt/` | done |
| TTS pipeline (`normalize_text`, `PronunciationLexicon`, SSML subset, `capabilities()`, multilingual `voice_language`, `normalize_loudness`) | `openvox/tts/` | done |
| Clone evaluation & request isolation | `openvox/clone/evaluate.py`, `chatterbox_backend.py`, `engine.py` | done; multi-metric report, seeded isolated requests, cache retention/purge |
| Enroll quality gating & device-independent Stage B | `openvox/enroll/prep.py`, `scorer.py`, `engine.py` | done; clipping/SNR/speech-ratio verdicts, CPU Stage B time budget, `enrollment_report` |
| Enhance process isolation & `only_if_better` | `openvox/enhance/resemble_backend.py`, `engine.py` | done; `spawn` worker keeps host `sys.modules` / `pathlib` untouched |
| Agent FSM & LLM cancellation | `openvox/agent/fsm.py`, `llm.py`, `turn.py`, `agent.py` | done; explicit `AgentStateMachine`, `Turn.interrupted`, char budget, HTTP stream cancel |
| Model manifests, offline store, `ModelManager`, signed `.ovxbundle` | `openvox/models/` | done; SHA-256 verification, pin/rollback, LRU eviction, per-model inference queue, Ed25519 bundles |
| Profiles v3 & `ProfileManager` | `openvox/enroll/profile.py`, `openvox/profiles/` | done; v3 schema, consent, model_compat, optional AES-GCM/Ed25519, secure delete |
| Headless daemon IPC & service templates | `openvox/integrations/daemon/` | done; length-prefixed JSON + PCM wire protocol, Unix socket / loopback TCP, systemd/Windows XML |
| Decoupled ROS 2 bridge & IDL schemas | `openvox/integrations/ros2/` | done; `Transcript`/`Speak` schemas, topic/action/diagnostics bridge, ROS audio adapters |
| CLI & packaging | `openvox/cli/__init__.py`, `pyproject.toml` | done; `models`, `bundle`, `profiles`, `cache`, `daemon` subcommands; complete `all` extra |

## Appendix F - Review of the Phases 4-6 work, and Phase 3 corrections (2026-12-15)

The Phases 4-6 work recorded in appendix E (written by another agent) was
reviewed: full test suite, security review of every component that crosses
a trust boundary, and checks that Phase 2-3 behaviour survived. The structure
is sound and its tests pass; these defects were found and fixed, each with a
regression test:

| Component | Defect | Fix |
| --- | --- | --- |
| `.ovxbundle` install | Zip slip: an archive member `models/<id>/<v>/../../..` was written outside the extraction directory, and members not listed in any manifest were extracted unverified; both worked on a validly signed bundle by appending entries | extract only the files the verified manifest lists, with a containment check; install from the verified manifest, not a re-read of the archive |
| `.ovxbundle` verify | With `trusted_keys` given, a bundle whose `.sig` was deleted was accepted (outside sovereign mode) | trusted keys given = signature required; entry id/version must match its manifest; manifests are validated |
| `.ovx` v3 profiles | Same signature-stripping hole | same rule |
| Daemon | Default transport was unauthenticated loopback TCP on port 8765 on every OS: any local process or user could make the device speak, start the agent (opening the microphone) and subscribe to live transcripts. Section 12.3 assumed OS permissions, which loopback TCP does not have | TCP clients must first present a per-run random token, written to an owner-only file (constant-time compare, one attempt per connection); Unix socket created 0600 under umask instead of chmod after bind; `SO_EXCLUSIVEADDRUSE` on Windows; malformed frames no longer kill the client thread; finished speech handles are released |
| Config dashboard | Cross-site request forgery: any web page could POST a new config (e.g. turn sovereign off) as a "simple" request; DNS rebinding could read it | per-run token (in the launch URL, sent by the page as `X-OpenVox-Token`, which forces a CORS preflight that is never approved) plus a loopback `Host` check; request body drained before refusing (Windows reset the connection otherwise) |
| LLM client | Followed HTTP 301/302/303 redirects, carrying the `Authorization` header to another host past the sovereign loopback check | redirects refused |

Caveats on claims in appendix E: "read-only config in sovereign mode" is an
in-memory guard on a running runtime, not a locked file; `secure_delete`
overwrites before unlinking but cannot guarantee erasure on SSDs or
copy-on-write file systems.

Phase 3 corrections:

- **WebRTC latency.** AEC3 adds its own delay (8-9 ms; ~15 ms with noise
  suppression/AGC, and twice as much as without a far-end stream). The
  wrapper declared only its 10 ms framing, so near-end quality was scored
  misaligned. It now measures the delay once per configuration. Corrected
  near-end SNR without playback: 22.1 dB (was reported as 9.5).
- **Muting with zeros caused false barge-ins.** Silero VAD is recurrent: after
  exact digital silence (which no microphone produces) it called faint
  residual echo speech for minutes. Muting (warm-up guard, half-duplex
  fallback) now emits -70 dBFS comfort noise. This turned the hybrid's soak
  result from 12 false barge-ins to 1.
- **Hybrid backend** (`aec = "hybrid"`):

| Backend | False barge-ins / 30 min | Soft user (-10 dB) barge-in | User during double talk (SNR / level) | Speed |
| --- | --- | --- | --- | --- |
| WebRTC AEC3 (`auto`) | 0 | missed | 3.0 dB / -3.5 dB | 87x real time |
| numpy | 5 | 520 ms | 5.7 dB / -2.9 dB | 39x |
| hybrid | 1 | 456 ms | 19.5 dB / -0.2 dB | 32x |

- **Neural AEC (DTLN-aec, Westhausen & Meyer 2021, MIT).** Pretrained 128/256/512
  models run with LiteRT (`ai-edge-litert`, which has Windows wheels). Same harness:

| Backend | False barge-ins / 30 min | ERLE min / median | Soft user | Speed (1 CPU thread) |
| --- | --- | --- | --- | --- |
| DTLN 128 | 930 | 0.8 / 4.3 dB | 680 ms, user -14.7 dB | 30x |
| numpy linear + DTLN 128 | 122 | 14.8 / 32.5 dB | 392 ms | 17x |
| DTLN 512 (8 scenarios only) | 10 in 112 s | - | missed | 4x |

  DTLN alone cannot follow output delays beyond its 32 ms window (3 dB ERLE
  at 260 ms) and generalizes poorly to these rooms; it is transparent with no
  playback (0.0 dB). Kept as `--backends dtln hybrid-dtln` in `openvox duplex
  eval/check` (models in `<cache>/aec/dtln`), not selectable in config.
  Caveat: synthetic corpus; a real-room `duplex check` could differ.

Environment: all engines now install together on Python 3.11 with
NumPy 2.4 and torch/torchaudio 2.11 (CUDA 12.6), ignoring the stale pins of
`chatterbox-tts` (torch 2.6, NumPy < 2) and `resemble-enhance` (torch 2.1,
NumPy 1.26). Needed: `s3tokenizer` >= 0.3 installed without its spurious
`pre-commit` dependency, `onnx`, and a NumPy 2 shim for one `float()` call in
resemble-enhance (`openvox/enhance/resemble_backend.py`). torchaudio's last
release is 2.11, which caps torch at 2.11.

## Appendix G - Phase 5 completion: engines on the model store (2026-12-15)

Phases 4-6 acceptance (section 17) was checked against evidence, not the
deliverables list:

| Phase | Criterion | Status |
| --- | --- | --- |
| 4 | Corpus WER / clipping no worse than the Phase 2 baseline | **met**: `openvox quality --check` against a recorded baseline (appendix H) |
| 4 | Normalization suite (numbers, dates, units) | met (`tests/tts/test_v2_pipeline.py`) |
| 4 | 8 parallel clone requests | met (`tests/clone/test_concurrency.py`) |
| 4 | Enhancement in a child process, host `sys.modules`/`pathlib` untouched, asserted | **met** (appendix H) |
| 5 | Cold install from a signed bundle with networking disabled, then a full agent session | **met** (below) |
| 5 | Tampering with any byte of a model or profile detected before use | **met** for store models (below) and profile tensors |
| 5 | Daemon raw-socket test driving `speak` and `transcribe_stream` | **met** (appendix H) |
| 6 | ROS 2 launch file, `Speak` action with cancel, diagnostics; 24 h robot soak | partial: packages, node and launch file exist and are tested against a stand-in rclpy (appendix H); colcon build on a ROS 2 distribution and the 24 h robot soak need Linux + robot hardware |

The model store and bundles were not connected to any engine: Whisper still
resolved through the Hugging Face cache and Kokoro through its own cache, and
the built-in Whisper manifests listed no files, so a bundle could not carry
them. Now:

- `openvox models import <model_id>` builds a store entry from the models
  already on a connected machine (fetching them first if allowed), recording
  every file's size and SHA-256 (`openvox/models/local.py`).
- Whisper and Kokoro resolve from the store first; in sovereign mode only
  from the store, failing with the command that provisions the model.
  `[models] store_dir` reaches the engines through `OPENVOX_MODELS_STORE_DIR`,
  which `ModelStore()` also honours.
- Fixed: a sovereign runtime could not build any engine (its read-only config
  proxy broke `dataclasses.replace` in `Runtime.stt()/tts()/...`); sovereign
  mode had never been run end to end.
- `tests/models/test_cold_install.py`: from an empty cache, Hugging Face home
  and store, sovereign, with outbound sockets and DNS blocked in-process:
  install Whisper tiny and Kokoro from a signed bundle, run a full agent turn
  (Whisper hears "hello world", Kokoro speaks the reply): zero network
  attempts. Flipping one byte of an installed model makes the engine refuse it.

Chatterbox, resemble-enhance and DTLN-aec followed (appendix H). Silero VAD
ships inside its pip package.

## Appendix H - Remaining Phase 4-6 items (2026-12-15)

**Quality corpus (Phase 4).** `openvox quality`: 16 sentences (numbers, dates,
times, money, units, names) spoken by Kokoro in 3 voices and transcribed by
Whisper base (CPU int8), clean and at 10 dB SNR. Scoring normalizes notation
("3.30" = "three thirty", "3rd" = "third"), so only real mishearings count.
Baseline (`openvox/eval/quality_baseline.json`): WER 0.0% clean, 1.1% noisy,
zero clipped samples. `--check` fails on a WER rise above 2 points or any new
clipping; an integration test runs it.

**Defect found by the corpus:** Kokoro output peaked at 1.11 (above full
scale), clipping on 16-bit output. TTS post-processing now applies a soft
limiter above 0.9 (quieter samples untouched, no gain change between
streamed chunks); peak is 0.988.

**WebRTC noise suppression, evaluated** (WER on the corpus, 2 voices):

| Noise | SNR | without NS | with NS |
| --- | --- | --- | --- |
| white | 10 dB | 0.8% | 1.4% |
| white | 5 dB | 2.5% | 2.5% |
| white | 0 dB | 26.2% | 13.5% |
| babble | 10 dB | 0.3% | 0.3% |
| babble | 5 dB | 0.3% | 1.1% |
| babble | 0 dB | 5.0% | 6.6% |

It helps only in very heavy stationary noise; the default stays off.

**AEC bulk-delay re-centring, tried and reverted:** numpy 5 -> 3 false
barge-ins per 30 min, but hybrid 1 -> 3.

**Enhancement isolation (Phase 4):** tests assert that the worker runs in
another process and that the host's `sys.modules` and `pathlib.PosixPath`
are untouched. A worker killed between calls is replaced silently; one that
dies mid-request raises a clear error and the next call starts a new one.

**Daemon `transcribe_stream` (Phase 5)** only subscribed to events; nothing
transcribed unless an agent was running. Now the first subscriber starts one
shared recognition loop on the runtime microphone and the last one to leave
stops it. A raw-socket test (wire protocol only, loopback TCP with the
token) hears real Whisper finals and has Kokoro speak.
**Defect found by it:** a speech handle reached `completed` only when someone
called `wait()`, so daemon clients never saw playback finish and the output
device stayed open. The player now reports completion and releases the
device when its queue drains.

**Models on the store (Phase 5):** Chatterbox (`from_local`),
resemble-enhance and DTLN-aec resolve from the store first, sovereign mode
store-only. **Defect:** resemble-enhance received no model directory and ran
`git pull` against Hugging Face in every new worker process, so it could not
run offline. All three load from the store with sockets and DNS blocked:
zero network attempts.

**ROS 2 (Phase 6):** `ros/openvox_msgs` (ament_cmake: Transcript, WordTiming,
AgentState, AudioBuffer, Speak.action) and `ros/openvox_ros` (ament_python
node `openvox_node`, `openvox.launch.py`, parameters). Tests drive the node
against a stand-in rclpy: transcripts, agent state, diagnostics, the Speak
action (success, feedback, cancel), the stop service and ROS audio into the
runtime's microphone bus; the .msg files must equal the Python definitions.
Not done: a colcon build on a ROS 2 distribution and the 24 h robot soak.

**Diarization (Phase 4, optional):** `[stt] diarize = true` labels each final
and its words with a speaker, using Chatterbox's speaker encoder (MIT, 256-d).
Online clustering at cosine 0.80; enrolled speakers keep their names.
Calibration on Kokoro voices: same-speaker similarity never fell below 0.83;
three distinct voices were separated with 100% purity, but two very similar
voices (af_heart, af_bella) merge at any threshold that never splits a
speaker. Real-room calibration is still to do.

**Kokoro GPU.** onnxruntime-gpu 1.27+ wheels are CUDA 13 builds (1.27.0 asks
for cublas64_13.dll), so the `tts-gpu` pin `<1.28` installed a GPU runtime
that could not load; the pin is now `<1.27`. On the T1200, Kokoro is slower
on the GPU than on the CPU (3.9x vs 1.7x real time; time to first audio 0.93 s
CPU vs 1.8 s GPU), because several of its operators fall back to CPU and the
copies cost more than the GPU saves (cuDNN search mode does not change this).
`device = "auto"` now measures both once per CPU+GPU pair and keeps the
faster (the GPU must win by 15%); `device = "cuda"` is honoured as given.

**Packaging.** The `clone` extra required `chatterbox-tts`, whose metadata pins
torch 2.6 and NumPy < 2, so `pip install openvox[clone]` would have
downgraded the stack; the extra now lists Chatterbox's real dependencies and
the README installs `chatterbox-tts` and `s3tokenizer` with `--no-deps`.
`cryptography` (the `security` extra) was not installed, so signatures used
the pure-Python fallback; a test shows both produce identical signatures.
`requirements/verified-windows-x64-cu126.txt` pins the environment the suite
passed in. The quality baseline ships as package data.

Full suite after these changes: see the release notes.

