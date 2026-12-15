<img src="https://raw.githubusercontent.com/headlessripper/OpenVox/main/docs/assets/openvox-icon.png" alt="OpenVox" width="220" />\# OpenVox

### The all‑in‑one, fully offline voice engine

Speech‑to‑text and text‑to‑speech that runs **entirely on your own hardware**.\
No cloud. No API keys. No per‑minute fees.

![Offline](https://img.shields.io/badge/100%25-Offline-1E6FB8?style=for-the-badge)![Python 3.11+](https://img.shields.io/badge/Python-3.11+-16264F?style=for-the-badge)![7 engines](https://img.shields.io/badge/Engines-7-2F86CF?style=for-the-badge)![License](https://img.shields.io/badge/License-Zashiron%20v1.2-6FC0F0?style=for-the-badge)[**Engines**](#-engines)  ·  [**Quickstart**](#-quickstart)  ·  [**Barge‑in**](#-streaming-tts-with-barge-in)  ·  [**Voice Agent**](#-llm-voice-agent) · [**Roadmap**](#-roadmap)  ·  [**GitHub ↗**](https://github.com/headlessripper/OpenVox)

---

OpenVox is a complete voice stack, speech‑to‑text *and* text‑to‑speech, built for the places cloud voice services can't go: robots, embedded and edge devices, air‑gapped systems, and any product where audio must never leave the machine.

The goal is simple and ambitious: **match the quality of cloud services like ElevenLabs, but 100% offline**, then beat them on the things a cloud API structurally can't do, namely zero latency jitter, zero marginal cost, total privacy, and deep on‑device integration.

### Why OpenVox

|  | Cloud voice APIs | **OpenVox** |
| --- | --- | --- |
| **Connectivity** | Requires internet | **Fully offline / air-gapped** |
| **Cost** | Per-minute / per-character fees | **Zero marginal cost**, run it all day for free |
| **Privacy** | Audio leaves your device | **Audio never leaves the machine** |
| **Latency** | Network round-trip + jitter | **On-device, deterministic** |
| **Rate limits** | Throttled | **None** |
| **Deployment** | Someone else's servers | **Your robot, your edge box, your terms** |

A natural fit for **robotics, defense, medical, industrial, maritime, and privacy‑sensitive** applications, anywhere a device needs to hear and speak without phoning home.

---

## 🧩 Engines

OpenVox is one package, `openvox`, with each engine kept modular and independently installable so you only ship what a given device needs. Every engine sits behind a **swappable backend interface**, so the model underneath can be upgraded or replaced without touching your code.

| Engine | What it does | Status |
| --- | --- | --- |
| 🎙️ `openvox.stt` | Streaming speech‑to‑text: live partials, finals, word timestamps | ✅ Available |
| 🗣️ `openvox.tts` | Natural, human‑sounding text‑to‑speech | ✅ Available |
| ⚡ `openvox.tts` **· stream** | Real‑time streaming with instant `stop()` barge‑in | ✅ Available |
| 🎭 `openvox.clone` | Zero‑shot voice cloning from a short sample | ✅ Available |
| 🧬 `openvox.enroll` | A reusable, higher‑fidelity voice profile from several clips | ✅ Available |
| 🧼 `openvox.enhance` | Denoise, restore, and bandwidth‑extend a poor recording | ✅ Available |
| 🤖 `openvox.agent` | LLM voice‑agent loop: mic to STT to your LLM to streaming TTS, with barge‑in | ✅ Available |

---

## 🚀 Quickstart

```bash
git clone https://github.com/headlessripper/OpenVox.git
cd OpenVox

# speech-to-text + text-to-speech (CPU)
pip install "openvox[stt,stt-demo,tts]"

# stream a line and interrupt it after 1.5s to see barge-in
python -m openvox.tts.demo --text "This gets cut off partway through." --stream --interrupt-after 1.5
```

Each capability is an optional extra, so you install only what you need: `stt`, `stt-demo`, `tts`, `tts-gpu`, `clone`, `enroll`, `enhance`, `dev`.

---

## 🎙️ Speech‑to‑Text

Real‑time streaming transcription with live partials that firm up into finals, plus word‑level timestamps. Neural voice‑activity detection keeps it robust in noise, a sliding window bounds latency on long speech, and it runs CUDA‑accelerated with an automatic CPU fallback.

```bash
pip install "openvox[stt,stt-demo]"
python -m openvox.stt.demo                                  # live mic, clean transcript
python -m openvox.stt.demo --model base --file clip.mp3 --full   # any file, show live partials
```

```python
from openvox.stt import STTEngine

engine = STTEngine(model="distil-large-v3", device="cuda", language="en")

for event in engine.stream():                 # live from the microphone
    if event.is_partial:
        print("~", event.text, end="\r")       # firms up as you speak
    else:
        print("OK", event.text)                 # finalized line

result = engine.transcribe_file("clip.wav")   # or a whole file with timestamps
for word in result.words:
    print(f"  {word.word}: [{word.start:.2f}s, p={word.probability:.2f}]")
```

**Flags:** `--model` (`tiny`/`base`/`small`/`distil-large-v3`/`large-v3`) · `--device` (`cuda`/`cpu`) · `--language` · `--file` (any format/rate) · `--full`.

Each utterance keeps `pre_roll_ms` (300) of audio from before the VAD fired and `post_roll_ms` (200) of trailing silence, so soft first words and word endings are not clipped. Word and utterance timestamps are seconds from the start of the stream. The microphone queue is bounded (`mic_queue_s`, default 5 s): if processing falls behind, the oldest audio is dropped and counted in `MicSource.stats` instead of growing memory without limit.

**Who said it.** With `[stt] diarize = true` each final transcript (and its words) carries a `speaker` label (`speaker_1`, `speaker_2`, ...), from the speaker encoder that ships with Chatterbox (MIT, offline; needs the `clone` extra). Labels are per utterance. Enroll known people with `engine.speakers.enroll("alice", audio_16k)` to get names instead of numbers. Very similar voices can be merged; tune `diarize_threshold` (default 0.80) on your own speakers.

---

## 🗣️ Text‑to‑Speech

Genuinely human‑sounding speech, fully offline, with 28 built‑in English voices at 24 kHz. The engine auto‑selects the GPU when available and falls back to CPU.

```bash
pip install "openvox[tts]"       # CPU
pip install "openvox[tts-gpu]"   # NVIDIA GPU (bundles the CUDA 12 / cuDNN 9 runtime; no system CUDA needed)
# device="auto" measures Kokoro once on your CPU and GPU and keeps the faster one
# (on small laptop GPUs the CPU often wins); device="cuda" always uses the GPU
```

```python
from openvox.tts import TTSEngine

engine = TTSEngine(voice="af_heart", device="cuda")   # falls back to CPU
engine.say("This runs entirely offline.")             # synthesize and speak
engine.synthesize("Save me to a file.").save_wav("out.wav")
engine.voices()                                       # list built-in voices
```

**Flags:** `--text` (required) · `--voice` · `--device` · `--speed` · `--out PATH` · `--no-play`.

---

## ⚡ Streaming TTS with Barge‑in

Speech should start almost immediately and be **interruptible the instant the user speaks**, which is essential for robots and interactive agents. OpenVox streams synthesized audio segment by segment and exposes a `stop()` that cuts playback within a single audio block.

The same call works for a built‑in voice **or a cloned voice profile**: pass `voice="af_heart"` or `voice="alice.ovx"`.

```python
from openvox.tts import TTSEngine

engine = TTSEngine(voice="af_heart", device="cuda")

# Stream chunks yourself (robot, socket, custom sink):
for chunk in engine.stream("Streamed as it is synthesized."):
    send_to_speaker(chunk.audio, chunk.sample_rate)

# Or play with barge-in support:
handle = engine.say_stream("I can be interrupted at any moment.")
handle.stop()     # cut audio within ~one audio block, safe to call from any thread
handle.wait()     # block until done (or already stopped)

# Stream in a cloned voice, same call:
engine.say_stream("Now in a cloned voice.", voice="alice.ovx")
```

`stop()` is signal‑driven and thread‑safe, so a future full‑duplex loop (listening while OpenVox speaks) simply calls `handle.stop()` when it hears the user.

**New flags:** `--stream` · `--interrupt-after SECONDS` · `--voice` also accepts an `.ovx` profile path.

---

## 🎭 Voice Cloning

Zero‑shot voice cloning: give a short reference clip and speak any text in that voice, fully offline (via [Chatterbox](https://github.com/resemble-ai/chatterbox), MIT). Every generated clip carries an imperceptible neural watermark for traceability.

```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126   # NVIDIA GPU (skip for CPU)
pip install "openvox[clone]"
pip install chatterbox-tts==0.1.7 "s3tokenizer>=0.3" --no-deps   # their metadata pins old torch/NumPy
```

```python
from openvox.clone import VoiceCloneEngine

engine = VoiceCloneEngine(device="cuda")
engine.clone("Speak this in my voice.", reference_audio="myvoice.mp3").save_wav("cloned.wav")

# Or clone from a saved profile (see Voice Enrollment), no reference clip needed:
engine.clone("Speak this in the enrolled voice.", profile="alice.ovx").save_wav("out.wav")
```

**Flags:** `--text` · `--ref PATH` · `--profile PATH` · `--exaggeration` · `--cfg` · `--device` · `--out` · `--no-play`.

---

## 🧬 Voice Enrollment

Zero‑shot cloning is only as good as one reference clip. **Enrollment** turns *several* clips of a voice into a saved, reusable **voice profile** (`.ovx`) that clones with materially higher, more consistent fidelity, and needs no reference clip at generation time.

Under the hood it builds a robust speaker representation from all the clips, then runs a speaker‑similarity‑guided search that optimizes the cloning conditioning to sound as close to the real voice as possible. No transcripts required.

```bash
pip install "openvox[enroll]"                # composes the clone + enhance engines
pip install chatterbox-tts==0.1.7 "s3tokenizer>=0.3" resemble-enhance --no-deps
```

```python
from openvox.enroll import VoiceEnrollEngine

eng = VoiceEnrollEngine(device="cuda")
profile = eng.enroll(["clipA.wav", "clipB.wav", "long.m4a"])
print(profile.score)                      # achieved speaker-similarity
profile.save("alice.ovx")

# Use the profile anywhere a voice is accepted, cloning or streaming TTS.
```

**Flags:** `--in PATH [PATH ...]` · `--out PATH` · `--quality` (`fast`/`balanced`/`thorough`) · `--device` · `--no-enhance`. The optimization search runs on GPU; on a CPU‑only machine enrollment uses the robust‑baseline stage only.

**Profile format.** `.ovx` files are a small zip holding `manifest.json` and `tensors.safetensors`, with a checksum. Nothing in them is unpickled, so opening a profile from someone else cannot run code. Profiles saved by older versions were Python pickles. Those are refused by default, so convert your own once:

```python
from openvox.enroll import VoiceProfile
VoiceProfile.migrate("alice_old.ovx", "alice.ovx")   # only for files you trust
```

---

## 🧼 Speech Enhancement

Restore a poorly‑recorded clip, denoise, enhance, and extend bandwidth (16 kHz to 44.1 kHz), fully offline (via [resemble‑enhance](https://github.com/resemble-ai/resemble-enhance), MIT). The cloner and enroller use it **automatically** to clean audio before use.

```bash
pip install "openvox[enhance]"
pip install resemble-enhance --no-deps
```

```python
from openvox.enhance import EnhanceEngine

engine = EnhanceEngine(device="cuda")
engine.enhance_file("poor.wav").save_wav("clean.wav")   # denoise + restore to 44.1 kHz
```

**Flags:** `--in PATH` · `--out PATH` · `--device` · `--denoise-only` · `--nfe`.

---

## 🤖 LLM Voice Agent

Drop any local LLM between OpenVox's ears and mouth and you have a complete, fully offline voice assistant: the agent listens on the mic, transcribes with `openvox.stt`, hands the text to **your** model, and speaks the reply back through streaming `openvox.tts`, **all on‑device**. While it speaks it keeps listening, so the moment the user starts talking it cuts itself off (barge‑in) and picks up the new turn. It keeps conversation history, survives a failing turn, and speaks in any built‑in **or cloned** voice.

Your LLM is just a callable, `respond(user_text, history) -> str | Iterator[str]`, so it plugs into anything. `history` holds the *previous* turns (`Turn(role, text)`); the current utterance arrives once, as `user_text`. Yield the reply token‑by‑token and OpenVox starts speaking the first sentence while the rest is still generating. Helpers for a local **Ollama** or any **OpenAI‑compatible** server (llama.cpp, vLLM, LM Studio) are built in.

```bash
pip install "openvox[agent]"      # composes the stt + tts engines
```

```python
from openvox.agent import VoiceAgent
from openvox.agent.llm import ollama          # or openai_compatible(base_url=..., model=...)
from openvox.stt import STTEngine
from openvox.tts import TTSEngine

agent = VoiceAgent(
    llm=ollama(model="llama3.2"),             # any callable: respond(text, history) -> str | Iterator[str]
    stt=STTEngine(model="base"),
    tts=TTSEngine(voice="af_heart"),
    voice="af_heart",                          # a built-in voice, or an "alice.ovx" cloned profile
    barge_in=True,                             # interrupt playback the instant the user speaks
)
agent.run()                                    # mic -> STT -> LLM -> streaming TTS, until Ctrl-C
```

Or drive the whole loop from the command line:

```bash
python -m openvox.agent.demo --llm ollama --model llama3.2 --voice af_heart
```

**Flags:** `--llm` (`echo`/`ollama`/`openai`) · `--model` · `--base-url` · `--voice` (built‑in name or `.ovx`) · `--stt-model` · `--no-barge-in`.

Barge-in is detected with VAD + STT. Used on its own (`VoiceAgent(...)` without a runtime) there is no echo cancellation, so on open speakers the agent can hear itself: use headphones. Built through `openvox.Runtime`, the agent gets **echo cancellation** (`[audio] aec = "auto"`): WebRTC AEC3 when `pip install "openvox[aec]"` is installed, otherwise a built-in canceller. If users speak softly or sit far from the microphone, `aec = "hybrid"` keeps their interruptions audible (AEC3 alone can suppress them) at the cost of rare false interruptions. For the first \~2 s of playback in a session the mic is muted while the agent speaks, while the canceller learns the room. `openvox duplex check` measures it on your own speakers and microphone. When a reply is interrupted, history records only the sentences that were actually played.

### One runtime, one config (OpenVox 2.0 preview)

`openvox.Runtime` shares one microphone and one config across every engine, so an agent's listener and barge-in watcher read the same capture stream:

```python
import openvox
with openvox.Runtime.from_config("openvox.toml") as rt:   # or Runtime() for defaults
    agent = rt.agent(lambda text, history: f"You said {text}")
    agent.run()
```

`openvox config default > openvox.toml` writes every setting; `openvox config check openvox.toml` validates one. Edit the unified config interactively with `openvox --config cli` (terminal editor) or `openvox --config dash` (local web dashboard), or use `openvox config set section.key value`. Environment variables `OPENVOX_<SECTION>_<KEY>` override the file.

**CPU vs GPU precision.** Whisper's precision is chosen per device: int8 on CPU, and on a GPU whatever was *measured* fastest there. On some laptop GPUs float16 is slower than float32, so OpenVox times the options once per GPU and model and caches the winner. Run `openvox tune --model base` to do it ahead of time. Set `[stt] precision_goal` to `balanced` for unquantized float weights or `accuracy` for float32 where it fits in GPU memory, or set `compute_type` explicitly. `openvox bench` reports latencies.

### Offline / air-gapped operation

Set `OPENVOX_OFFLINE=1` and OpenVox will not download anything. Missing models raise an error naming the path to provision, and Hugging Face-based backends (Whisper, Chatterbox, resemble-enhance) are switched to their offline mode too. `OPENVOX_CACHE_DIR` moves the model cache, for example to a pre-provisioned volume. To pin the Kokoro assets, set `OPENVOX_KOKORO_MODEL_SHA256` / `OPENVOX_KOKORO_VOICES_SHA256`. Downloads are verified and written atomically. Offline mode governs model downloads only: an `openai_compatible(base_url=...)` LLM goes wherever you point it.

For machines with no network at all, provision models through the verified **model store** and a signed bundle:

```bash
# on a connected machine
openvox models import openvox.stt.whisper.base        # copies the model in, records every file's SHA-256
openvox models import openvox.tts.kokoro.v1_0
openvox bundle keygen      # prints a key pair: save private_key to signing.key (keep it secret), public_key to signing.pub
openvox bundle create voice.ovxbundle --models openvox.stt.whisper.base openvox.tts.kokoro.v1_0 --key signing.key
# on the air-gapped machine
openvox bundle install voice.ovxbundle --key signing.pub --sovereign
```

`--key` takes a key file (or the key text; a file keeps the private key out of your shell history). Every model can be imported this way: Whisper, Kokoro, Chatterbox (`openvox.clone.chatterbox.v1`), resemble-enhance (`openvox.enhance.resemble.v1`) and DTLN-aec (`openvox.aec.dtln.v1`). Engines load from the store before anything else. With `[runtime] policy = "sovereign"` they load **only** from the store, check every file's SHA-256 before use, and refuse unsigned bundles.

---

## 🗺️ Roadmap

The vision in four horizons:

1. **Parity of plumbing.** An importable, offline library: streaming STT ✅, streaming TTS ✅, an LLM voice‑agent loop ✅, a headless daemon ✅, and a ROS 2 package (`ros/`: `openvox_msgs` + `openvox_ros` node and launch file ✅).
2. **Parity of quality.** A full model ladder, GPU / Jetson / ARM backends, punctuation, diarization ✅, wake‑word, and command‑grammar biasing (`CommandRecognizer` + `hotwords` ✅).
3. **Surpass the cloud.** On‑device voice cloning ✅, an LLM plug‑and‑play route ✅, a sub‑100 ms full‑duplex listen‑and‑speak loop (AEC ✅), on‑device adaptive fine‑tuning, and mic‑array direction‑of‑arrival.
4. **Platform.** A community voice‑model hub, an eval harness (`openvox bench`, `openvox quality` WER/clipping corpus, `openvox.clone.evaluate` ✅), and a hardened cross‑platform SDK (`sovereign` policy, signed `.ovxbundle`, `.ovx` v3 profiles ✅).

Next up: a wake word, a native C/C++ client for the daemon protocol, and Jetson / ARM builds.

---

## 🗂️ Design docs

OpenVox is built spec‑first. Full designs and step‑by‑step implementation plans for each engine live under `docs/superpowers/`, split into [specs](https://github.com/headlessripper/OpenVox/blob/main/docs/superpowers/specs/) and [plans](https://github.com/headlessripper/OpenVox/blob/main/docs/superpowers/plans/).

---

## 🤝 Contributing

Contributions are welcome: bug reports, feature ideas, and pull requests. Please open an issue to discuss any major change before starting work.

## 📜 License

Released under the **OpenVox Proprietary License (Zashiron License v1.2)**, see `LICENSE`. Commercial use requires written authorization.

<img src="https://raw.githubusercontent.com/headlessripper/OpenVox/main/docs/assets/openvox-logo.jpg" alt="OpenVox, Voice AI" width="280" />**OpenVox**  ·  hear and speak, entirely offline.
