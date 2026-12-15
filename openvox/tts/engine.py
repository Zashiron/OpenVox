import dataclasses
import os
import threading
from collections import OrderedDict
from collections.abc import Iterable, Iterator

import numpy as np

from openvox.tts.backend import TTSResult, AudioDeviceError, normalize_loudness, soft_limit
from openvox.tts.config import TTSConfig
from openvox.tts.kokoro_backend import KokoroBackend, voice_language
from openvox.tts.lexicon import PronunciationLexicon
from openvox.tts.models import voices as _voices, validate_voice
from openvox.tts.normalize import normalize_text
from openvox.tts.segment import split_text, iter_sentences
from openvox.tts.ssml import is_ssml, parse_ssml
from openvox.tts.voices import resolve_voice, is_profile_voice
from openvox.tts.stream import SpeechHandle, _StreamPlayer


class TTSEngine:
    def __init__(self, voice: str | None = None, device: str | None = None,
                 speed: float | None = None, config: TTSConfig | None = None,
                 *, backend=None, runtime=None, lexicon: PronunciationLexicon | None = None) -> None:
        """``backend``: inject any TTSBackend (default: Kokoro on ``device``).
        ``runtime``: play through the runtime's output device and report
        playback state on its event bus (normally via ``Runtime.tts()``)."""
        cfg = dataclasses.replace(config) if config is not None else TTSConfig()
        if voice is not None:
            cfg.voice = voice
        if device is not None:
            cfg.device = device
        if speed is not None:
            cfg.speed = speed
        self._config = cfg
        self._runtime = runtime
        self._backend = backend if backend is not None else KokoroBackend(
            device=cfg.device, language=cfg.language
        )
        if lexicon is not None:
            self._lexicon = lexicon
        elif cfg.lexicon_path:
            self._lexicon = PronunciationLexicon.from_file(cfg.lexicon_path)
        else:
            self._lexicon = None
        self._cloned: OrderedDict = OrderedDict()
        self._cloned_lock = threading.Lock()

    _CLONED_CACHE_SIZE = 4

    def capabilities(self) -> dict:
        caps = getattr(self._backend, "capabilities", None)
        if callable(caps):
            return caps()
        return {"languages": ["en-us"], "sample_rate": self._config.sample_rate, "streaming": "segment"}

    def _profile_manager(self):
        rt = getattr(self, "_runtime", None)
        if rt is not None:
            return rt.profiles
        return None

    def _prepare_text(self, text: str, voice: str | None = None) -> str:
        cfg = self._config
        out = text
        lex = getattr(self, "_lexicon", None)
        if lex is not None:
            out = lex.apply(out)
        if getattr(cfg, "normalize_text", True):
            lang = getattr(cfg, "language", None) or (
                voice_language(voice) if isinstance(voice, str) else "en"
            )
            out = normalize_text(out, language=lang)
        return out

    def _postprocess(self, res: TTSResult) -> TTSResult:
        audio = res.audio
        if getattr(self._config, "normalize_loudness", False):
            audio = normalize_loudness(audio, target_dbfs=getattr(self._config, "target_dbfs", -20.0))
        # Kokoro peaks reach ~1.1 on some phrases; limit so nothing clips
        return TTSResult(audio=soft_limit(audio), sample_rate=res.sample_rate)

    def _resolve(self, voice):
        """resolve_voice, but reuse the cloned-voice backend for a profile seen
        recently, so a .ovx voice is not re-read and re-wrapped on every call
        (the agent speaks once per turn)."""
        pm = self._profile_manager()
        if pm is not None and isinstance(voice, str) and not is_profile_voice(voice):
            managed = pm.resolve(voice)
            if managed is not None:
                voice = managed
        if not is_profile_voice(voice):
            return resolve_voice(voice, self._backend, self._config.device)
        if hasattr(voice, "conditionals"):
            key = ("obj", id(voice))
        else:
            path = os.path.abspath(os.fspath(voice))
            if not os.path.isfile(path):
                raise FileNotFoundError(f"voice profile not found: {voice}")
            key = ("path", path, os.stat(path).st_mtime_ns)
        cache = self.__dict__.setdefault("_cloned", OrderedDict())
        lock = self.__dict__.setdefault("_cloned_lock", threading.Lock())
        with lock:
            hit = cache.get(key)
            if hit is not None:
                cache.move_to_end(key)
                return hit[1], hit[2]
        backend, voice_id = resolve_voice(voice, self._backend, self._config.device)
        with lock:
            cache[key] = (voice, backend, voice_id)   # keep `voice` alive: id() stays unique
            while len(cache) > self._CLONED_CACHE_SIZE:
                cache.popitem(last=False)
        return backend, voice_id

    def voices(self) -> list[str]:
        return _voices()

    def synthesize(self, text: str, voice: str | None = None,
                   speed: float | None = None) -> TTSResult:
        if not text or not text.strip():
            raise ValueError("text must be a non-empty string")
        v = voice if voice is not None else self._config.voice
        validate_voice(v)
        s = speed if speed is not None else self._config.speed
        if s <= 0:
            raise ValueError("speed must be > 0")
        if is_ssml(text):
            chunks = list(self._stream_ssml(self._backend, text, v, s))
            sr = chunks[0].sample_rate if chunks else self._config.sample_rate
            audio = np.concatenate([c.audio for c in chunks]) if chunks else np.zeros(0, np.float32)
            return self._postprocess(TTSResult(audio=audio, sample_rate=sr))
        prepared = self._prepare_text(text, v)
        return self._postprocess(self._backend.synthesize(prepared, v, s))

    def _stream_ssml(self, backend, text: str, voice_id: str, base_speed: float) -> Iterator[TTSResult]:
        sr = self._config.sample_rate
        for seg in parse_ssml(text):
            if seg.pause_s > 0:
                n = max(1, int(round(seg.pause_s * sr)))
                yield TTSResult(audio=np.zeros(n, dtype=np.float32), sample_rate=sr)
            if seg.text:
                prepared = self._prepare_text(seg.text, voice_id)
                for part in split_text(prepared, self._config.segment_max_chars):
                    chunk = backend.synthesize(part, voice_id, max(0.25, min(4.0, base_speed * seg.speed_scale)))
                    sr = chunk.sample_rate
                    yield self._postprocess(chunk)

    def play(self, result: TTSResult) -> None:
        rt = getattr(self, "_runtime", None)
        if rt is not None:
            import numpy as np
            from openvox.audio.types import AudioFormat
            dev = rt.playback_device()
            dev.open(AudioFormat(int(result.sample_rate)))
            try:
                dev.write(np.asarray(result.audio, dtype=np.float32))
            finally:
                dev.close()
            return
        from openvox.audio.hal.adapters import play_array
        play_array(result.audio, result.sample_rate,
                   install_hint='Playback needs the audio extra: pip install "openvox[tts]".')

    def say(self, text: str, voice: str | None = None,
            speed: float | None = None) -> None:
        self.play(self.synthesize(text, voice, speed))

    def stream(self, text: str, voice: str | None = None,
               speed: float | None = None) -> Iterator[TTSResult]:
        if not text or not text.strip():
            raise ValueError("text must be a non-empty string")
        v = voice if voice is not None else self._config.voice
        s = speed if speed is not None else self._config.speed
        if s <= 0:
            raise ValueError("speed must be > 0")
        backend, voice_id = self._resolve(v)
        if is_ssml(text):
            return self._stream_ssml(backend, text, voice_id, s)
        segments = split_text(self._prepare_text(text, v), self._config.segment_max_chars)
        return (self._postprocess(c) for c in backend.stream_segments(segments, voice_id, s))

    def say_stream(self, text: str | Iterable[str], voice: str | None = None,
                   speed: float | None = None) -> SpeechHandle:
        v = voice if voice is not None else self._config.voice
        s = speed if speed is not None else self._config.speed
        if s <= 0:
            raise ValueError("speed must be > 0")
        backend, voice_id = self._resolve(v)
        if isinstance(text, str):
            if not text.strip():
                raise ValueError("text must be a non-empty string")
            if is_ssml(text):
                segments = [seg.text for seg in parse_ssml(text) if seg.text]
                segments = [p for seg in segments for p in split_text(self._prepare_text(seg, v), self._config.segment_max_chars)]
            else:
                segments = split_text(self._prepare_text(text, v), self._config.segment_max_chars)
        else:
            # a stream of text chunks (e.g. a streaming LLM): aggregate lazily
            segments = (
                self._prepare_text(seg, v)
                for seg in iter_sentences(text, self._config.segment_max_chars)
            )
        rt = getattr(self, "_runtime", None)
        if rt is None:
            player = _StreamPlayer(self._config.sample_rate, self._config.stream_queue_size)
            handle = SpeechHandle(player)
        else:
            player = _StreamPlayer(self._config.sample_rate, self._config.stream_queue_size,
                                   device=rt.playback_device())
            handle = SpeechHandle(player, events=rt.events, session_id=rt.session_id)
        if getattr(self._config, "normalize_loudness", False):
            orig_stream = backend.stream_segments

            class _NormAdapter:
                def stream_segments(self_, segs, vid, spd):
                    for c in orig_stream(segs, vid, spd):
                        yield self._postprocess(c)

            handle.start(_NormAdapter(), voice_id, s, segments)
        else:
            handle.start(backend, voice_id, s, segments)
        return handle
