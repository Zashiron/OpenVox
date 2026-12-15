"""OpenVox STT — offline streaming speech-to-text.

Heavy optional dependencies (faster-whisper, pysilero-vad, sounddevice) are
imported only when an engine is actually constructed, so the lightweight
pieces (config, events, sources, the streaming transcriber) import cleanly
without the ``stt`` extra installed.
"""
import dataclasses
from collections.abc import Iterator

import numpy as np

from openvox.stt.config import Config
from openvox.stt.events import WordTiming, PartialResult, FinalResult
from openvox.stt.audio.sources import FrameSource, FileSource, MicSource, ArraySource
from openvox.stt.engine.transcriber import StreamingTranscriber

__version__ = "0.1.0"
__all__ = ["STTEngine", "Config", "PartialResult", "FinalResult",
           "WordTiming", "FileSource", "MicSource", "ArraySource"]

_LAZY = {
    "FasterWhisperBackend": "openvox.stt.engine.faster_whisper_backend",
    "SileroVAD": "openvox.stt.audio.vad",
}


def __getattr__(name):
    """Lazily expose the optional-dependency classes at package level."""
    if name in _LAZY:
        import importlib
        value = getattr(importlib.import_module(_LAZY[name]), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class STTEngine:
    """Streaming + batch speech-to-text.

    ``backend`` and ``vad`` may be injected (any ``StreamingBackend`` and any
    object with ``is_speech(frame) -> bool`` / ``reset()``); by default the
    Faster-Whisper backend and Silero VAD are built from ``config``.

    With ``runtime`` (normally via ``Runtime.stt()``), ``stream()`` without a
    source reads from the runtime's shared capture bus instead of opening its
    own microphone, and results are also published on the runtime's event bus.
    """

    def __init__(self, model: str | None = None, device: str | None = None,
                 language: str | None = None, config: Config | None = None,
                 *, backend=None, vad=None, runtime=None) -> None:
        cfg = dataclasses.replace(config) if config is not None else Config()
        if model is not None:
            cfg.model = model
        if device is not None:
            cfg.device = device
        if language is not None:
            cfg.language = language
        cfg.validate()
        self._config = cfg
        if backend is None:
            from openvox.stt.engine.faster_whisper_backend import FasterWhisperBackend
            backend = FasterWhisperBackend(
                model=cfg.model, device=cfg.device, compute_type=cfg.compute_type,
                precision_goal=cfg.precision_goal, autotune=cfg.precision_autotune)
        if vad is None:
            from openvox.stt.audio.vad import SileroVAD
            vad = SileroVAD(threshold=cfg.vad_threshold, sample_rate=cfg.sample_rate)
        self._backend = backend
        self._vad = vad
        self._runtime = runtime
        self._transcriber = StreamingTranscriber(self._backend, self._vad, cfg)
        self.speakers = None
        if cfg.diarize:
            from openvox.stt.diarize import SpeakerTracker, VoiceEncoderEmbedder
            self.speakers = SpeakerTracker(VoiceEncoderEmbedder(cfg.device),
                                           threshold=cfg.diarize_threshold,
                                           max_speakers=cfg.max_speakers)
            self._transcriber.speakers = self.speakers

    @property
    def config(self) -> Config:
        return self._config

    def capabilities(self) -> dict:
        caps = getattr(self._backend, "capabilities", None)
        if callable(caps):
            return caps()
        return {"sample_rates": [self._config.sample_rate], "word_timestamps": True}

    def open_source(self, name: str = "stt"):
        """A closable live-audio source: a reader on the runtime's shared
        capture bus when this engine has a runtime, else a new MicSource.
        Closing it ends any ``stream()`` reading from it."""
        rt = self._runtime
        if rt is not None:
            from openvox.audio.bus import ReaderSource
            return ReaderSource(rt.capture_bus().reader(name, sample_rate=self._config.sample_rate))
        return MicSource(sample_rate=self._config.sample_rate,
                         max_queue_s=self._config.mic_queue_s)

    def stream(self, source: FrameSource | None = None, *, cancel=None) -> Iterator:
        rt = self._runtime
        if source is None:
            source = self.open_source()
        results = self._transcriber.run(source, cancel=cancel) if cancel is not None else self._transcriber.run(source)
        if rt is None:
            return results
        return self._publishing(results, rt)

    @staticmethod
    def _publishing(results, rt) -> Iterator:
        from openvox.core.events import STTFinal, STTPartial, STTSpeechEnded, STTSpeechStarted
        started_utts: set[str] = set()
        try:
            for r in results:
                utt_id = getattr(r, "utterance_id", "")
                if utt_id and utt_id not in started_utts and isinstance(r, PartialResult):
                    started_utts.add(utt_id)
                    rt.events.publish(STTSpeechStarted(utterance_id=utt_id,
                                                       t=getattr(r, "t_audio_end", 0.0),
                                                       session_id=rt.session_id))
                if isinstance(r, FinalResult):
                    rt.events.publish(STTFinal(
                        text=r.text, start=r.start, end=r.end,
                        utterance_id=utt_id, language=r.language,
                        avg_logprob=r.avg_logprob, no_speech_prob=r.no_speech_prob,
                        speaker=r.speaker, session_id=rt.session_id,
                    ))
                    if utt_id:
                        rt.events.publish(STTSpeechEnded(utterance_id=utt_id, t=r.end,
                                                         session_id=rt.session_id))
                        started_utts.discard(utt_id)
                else:
                    rt.events.publish(STTPartial(
                        text=r.text, committed=r.committed_prefix,
                        volatile=r.volatile_tail, utterance_id=utt_id,
                        t_audio_end=getattr(r, "t_audio_end", 0.0),
                        session_id=rt.session_id,
                    ))
                yield r
        finally:
            results.close()

    def transcribe_file(self, path: str, *, chunk_s: float = 30.0, cancel=None) -> FinalResult:
        """Transcribe any supported audio file (WAV, or MP3/OGG/FLAC/M4A via PyAV).

        Audio is downmixed, resampled to ``config.sample_rate``, and processed in
        bounded chunks of ``chunk_s`` seconds rather than concatenating huge
        files into one buffer."""
        from openvox.audio.hal.adapters import FileCapture
        from openvox.audio.types import AudioFormat
        from openvox.stt.engine.backend import invoke_transcribe

        sr = self._config.sample_rate
        cap = FileCapture(path)
        cap.open(AudioFormat(sr), frame_ms=32)
        chunk_samples = max(sr, int(chunk_s * sr))
        texts: list[str] = []
        words: list[WordTiming] = []
        buf: list[np.ndarray] = []
        buf_len = 0
        offset_s = 0.0
        detected_lang: str | None = self._config.language
        logprobs: list[float] = []
        no_speech_probs: list[float] = []

        def flush_chunk(chunk_audio: np.ndarray, chunk_offset: float) -> None:
            nonlocal detected_lang
            res = invoke_transcribe(
                self._backend, chunk_audio, sr, detected_lang, word_timestamps=True,
                cancel=cancel, hotwords=self._config.hotwords,
                initial_prompt=self._config.initial_prompt,
            )
            if detected_lang is None and res.language:
                detected_lang = res.language
            if res.avg_logprob is not None:
                logprobs.append(res.avg_logprob)
            if res.no_speech_prob is not None:
                no_speech_probs.append(res.no_speech_prob)
            if res.text:
                texts.append(res.text)
            for w in res.words:
                words.append(WordTiming(w.word, w.start + chunk_offset,
                                        w.end + chunk_offset, w.probability))

        try:
            for frame in cap.frames():
                if cancel is not None:
                    cancel.raise_if_cancelled()
                buf.append(frame.samples)
                buf_len += len(frame.samples)
                if buf_len >= chunk_samples:
                    chunk_audio = np.concatenate(buf)
                    flush_chunk(chunk_audio, offset_s)
                    offset_s += len(chunk_audio) / sr
                    buf, buf_len = [], 0
            if buf:
                chunk_audio = np.concatenate(buf)
                flush_chunk(chunk_audio, offset_s)
        finally:
            cap.close()

        start = words[0].start if words else 0.0
        end = words[-1].end if words else 0.0
        return FinalResult(
            text=" ".join(texts).strip(),
            words=words,
            start=start,
            end=end,
            language=detected_lang,
            avg_logprob=float(sum(logprobs) / len(logprobs)) if logprobs else None,
            no_speech_prob=float(max(no_speech_probs)) if no_speech_probs else None,
        )
