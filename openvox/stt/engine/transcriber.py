from collections import deque
from collections.abc import Iterator
import uuid

import numpy as np

from openvox.stt.audio.sources import FrameSource
from openvox.stt.config import Config
from openvox.stt.engine.backend import StreamingBackend, invoke_transcribe
from openvox.stt.engine.local_agreement import LocalAgreement
from openvox.stt.events import PartialResult, FinalResult, WordTiming


class StreamingTranscriber:
    """VAD-gated streaming transcription.

    Utterance capture keeps three kinds of audio, not just VAD-positive frames:

    * **pre-roll** - up to ``pre_roll_ms`` of audio from *before* the VAD
      fired, so soft onsets the detector needs time to recognise survive;
    * **speech** - every frame from onset to the end of the utterance,
      including short pauses between words;
    * **post-roll** - up to ``post_roll_ms`` of the trailing silence that
      closed the utterance, so word endings are not clipped.

    Word and utterance timestamps on :class:`FinalResult` are seconds from the
    start of the stream (not from the start of the utterance).
    """

    def __init__(self, backend: StreamingBackend, vad, config: Config) -> None:
        self._backend = backend
        self._vad = vad
        self._cfg = config

    def run(self, source: FrameSource, *, cancel=None) -> Iterator[PartialResult | FinalResult]:
        cfg = self._cfg
        sr = cfg.sample_rate
        pre_n = int(cfg.pre_roll_ms * sr / 1000)
        post_n = int(min(cfg.post_roll_ms, cfg.min_silence_ms) * sr / 1000)
        window_samples = int(cfg.partial_window_s * sr)
        max_utt_samples = int(cfg.max_utterance_s * sr)

        agree = LocalAgreement()
        preroll: deque[np.ndarray] = deque()
        preroll_len = 0
        buffer: list[np.ndarray] = []
        buf_samples = 0
        utt_start = 0          # stream sample index of buffer[0]
        utt_id = ""
        pos = 0                # stream sample index of the current frame
        speech_ms = silence_ms = ms_since_window = 0.0
        trailing = 0           # samples of non-speech at the end of buffer
        had_speech = False
        detected_lang: str | None = cfg.language

        def push_preroll(frame):
            nonlocal preroll_len
            if pre_n <= 0:
                return
            preroll.append(frame)
            preroll_len += len(frame)
            while preroll and preroll_len - len(preroll[0]) >= pre_n:
                preroll_len -= len(preroll.popleft())

        self._vad.reset()      # never inherit detector state from a previous run
        try:
            for frame in source.frames():
                if cancel is not None and cancel.cancelled:
                    break
                n = len(frame)
                frame_ms = 1000.0 * n / sr
                speech = self._vad.is_speech(frame)

                if not had_speech:
                    if not speech:
                        push_preroll(frame)
                        pos += n
                        continue
                    # onset: the utterance starts with the retained pre-roll
                    buffer = list(preroll)
                    buf_samples = preroll_len
                    utt_start = pos - preroll_len
                    utt_id = uuid.uuid4().hex[:12]
                    preroll.clear()
                    preroll_len = 0
                    had_speech = True
                    speech_ms = silence_ms = ms_since_window = 0.0
                    trailing = 0
                    detected_lang = cfg.language

                buffer.append(frame)
                buf_samples += n
                if speech:
                    speech_ms += frame_ms
                    silence_ms = 0.0
                    trailing = 0
                    ms_since_window += frame_ms
                    if ms_since_window >= cfg.window_interval_ms:
                        ms_since_window = 0.0
                        audio = self._tail_window(buffer, window_samples)
                        res = invoke_transcribe(
                            self._backend, audio, sr, detected_lang, word_timestamps=False,
                            cancel=cancel, hotwords=cfg.hotwords, initial_prompt=cfg.initial_prompt,
                        )
                        if detected_lang is None and res.language:
                            detected_lang = res.language
                        committed, volatile = agree.update(res.text.split())
                        yield PartialResult(
                            text=" ".join(committed + volatile),
                            committed_prefix=" ".join(committed),
                            volatile_tail=" ".join(volatile),
                            utterance_id=utt_id,
                            t_audio_end=(pos + n) / sr,
                        )
                    if max_utt_samples > 0 and buf_samples >= max_utt_samples and speech_ms >= cfg.min_speech_ms:
                        yield self._finalize(buffer, agree, utt_start, utt_id, detected_lang, cancel)
                        buffer, buf_samples, had_speech = [], 0, False
                        speech_ms = silence_ms = ms_since_window = 0.0
                        trailing = 0
                else:
                    silence_ms += frame_ms
                    trailing += n
                    force_cap = max_utt_samples > 0 and buf_samples >= max_utt_samples and speech_ms >= cfg.min_speech_ms
                    if silence_ms >= cfg.min_silence_ms or force_cap:
                        buffer, dropped = self._trim_tail(buffer, trailing, post_n)
                        if speech_ms >= cfg.min_speech_ms:
                            yield self._finalize(buffer, agree, utt_start, utt_id, detected_lang, cancel)
                        else:
                            # Sub-threshold speech blip: discard silently so a
                            # later real utterance doesn't get concatenated
                            # onto this stale buffer.
                            self._discard(agree)
                        buffer, buf_samples, had_speech = [], 0, False
                        speech_ms = silence_ms = ms_since_window = 0.0
                        trailing = 0
                        for f in dropped:           # trailing silence seeds the
                            push_preroll(f)         # next utterance's pre-roll
                pos += n

            if had_speech and buffer and speech_ms >= cfg.min_speech_ms and (cancel is None or not cancel.cancelled):
                buffer, _ = self._trim_tail(buffer, trailing, post_n)
                yield self._finalize(buffer, agree, utt_start, utt_id, detected_lang, cancel)
        finally:
            source.close()

    @staticmethod
    def _trim_tail(buffer: list[np.ndarray], trailing: int, keep: int):
        """Drop whole trailing silent frames beyond ``keep`` samples.

        Returns (kept_buffer, dropped_frames_in_order)."""
        excess = trailing - keep
        dropped: list[np.ndarray] = []
        while buffer and excess >= len(buffer[-1]):
            f = buffer.pop()
            excess -= len(f)
            dropped.append(f)
        dropped.reverse()
        return buffer, dropped

    def _finalize(self, buffer: list[np.ndarray], agree: LocalAgreement,
                  utt_start: int, utt_id: str = "", detected_lang: str | None = None,
                  cancel=None) -> FinalResult:
        cfg = self._cfg
        audio = np.concatenate(buffer)
        res = invoke_transcribe(
            self._backend, audio, cfg.sample_rate, detected_lang or cfg.language,
            word_timestamps=True, cancel=cancel, hotwords=cfg.hotwords,
            initial_prompt=cfg.initial_prompt,
        )
        agree.finalize()
        self._vad.reset()
        offset = utt_start / cfg.sample_rate
        words = [WordTiming(w.word, w.start + offset, w.end + offset, w.probability)
                 for w in res.words]
        if words:
            start, end = words[0].start, words[-1].end
        else:
            start, end = offset, offset + len(audio) / cfg.sample_rate
        speaker = None
        tracker = getattr(self, "speakers", None)
        if tracker is not None and res.text.strip():
            try:
                speaker = tracker.assign(audio)
            except Exception as exc:              # labels are optional; text is not
                import logging
                logging.getLogger(__name__).warning("speaker labelling failed: %s", exc)
            if speaker is not None:
                words = [WordTiming(w.word, w.start, w.end, w.probability, speaker) for w in words]
        return FinalResult(
            speaker=speaker,
            text=res.text,
            words=words,
            start=start,
            end=end,
            utterance_id=utt_id,
            language=res.language or detected_lang or cfg.language,
            avg_logprob=res.avg_logprob,
            no_speech_prob=res.no_speech_prob,
        )

    def _discard(self, agree: LocalAgreement) -> None:
        """Drop a sub-threshold speech blip without emitting any result."""
        agree.finalize()
        self._vad.reset()

    @staticmethod
    def _tail_window(buffer: list[np.ndarray], window_samples: int) -> np.ndarray:
        """Concatenate only the trailing frames covering ``window_samples``.

        Partial passes re-transcribe on every window tick, so scanning the
        whole growing buffer each time would cost O(n^2) over a long utterance.
        Bounding the context to a trailing window keeps each partial pass O(1)
        in the utterance length. Gathering from the end (rather than
        concatenating the full buffer then slicing) keeps the gather itself
        bounded too. If the buffer is shorter than the window, all of it is
        used.
        """
        tail: list[np.ndarray] = []
        total = 0
        for frame in reversed(buffer):
            tail.append(frame)
            total += len(frame)
            if total >= window_samples:
                break
        tail.reverse()
        return np.concatenate(tail)
