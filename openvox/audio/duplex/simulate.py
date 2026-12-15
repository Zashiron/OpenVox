"""A simulated room: a playback device and a capture device joined by an
acoustic echo path, running in real time.

Whatever is written to :attr:`SimulatedRoom.speaker` is convolved with the
room impulse response and appears in :attr:`SimulatedRoom.microphone` after
``latency_ms`` (output + input device latency), mixed with an optional
near-end track (a "user" talking) and noise. It lets the full runtime and
voice agent be tested for false barge-ins and real barge-ins without
hardware.
"""
from __future__ import annotations

import threading
import time
from collections.abc import Iterator

import numpy as np

from openvox.audio.resample import resample
from openvox.audio.types import AudioFormat, AudioFrame


class SimulatedRoom:
    def __init__(self, *, sample_rate: int = 16000, impulse_response: np.ndarray | None = None,
                 echo_gain: float = 1.0, latency_ms: float = 40.0, noise_db: float = -60.0,
                 near: np.ndarray | None = None, duration_s: float | None = None,
                 seed: int = 0) -> None:
        self.sample_rate = sample_rate
        if impulse_response is None:
            from openvox.audio.duplex.evaluate import room_ir
            impulse_response = room_ir(0.0, 0.25, seed)
        self.h = np.asarray(impulse_response, np.float64) * echo_gain
        self.latency = int(latency_ms * sample_rate / 1000)
        self.noise = 10 ** (noise_db / 20)
        self.near = np.zeros(0, np.float32) if near is None else np.asarray(near, np.float32)
        self.duration = None if duration_s is None else int(duration_s * sample_rate)
        self._echo = np.zeros(sample_rate * 4, np.float64)     # grows as needed
        self._pos = 0                                           # capture position (samples)
        self._lock = threading.Lock()
        self._rng = np.random.default_rng(seed)
        self.speaker = _RoomSpeaker(self)
        self.microphone = _RoomMicrophone(self)
        self.played = 0                                         # samples written to the speaker

    # called by the speaker: place echo of `audio` (room rate) into the mic timeline
    def _emit(self, audio: np.ndarray, start: int) -> None:
        from openvox.audio.duplex.evaluate import fftconvolve
        echo = fftconvolve(audio.astype(np.float64), self.h)
        with self._lock:
            end = start + len(echo)
            if end > len(self._echo):
                self._echo = np.concatenate([self._echo, np.zeros(max(end - len(self._echo),
                                                                       self.sample_rate * 4))])
            self._echo[start:end] += echo

    def _take(self, n: int) -> np.ndarray:
        with self._lock:
            a, b = self._pos, self._pos + n
            if b > len(self._echo):
                self._echo = np.concatenate([self._echo, np.zeros(b - len(self._echo) +
                                                                  self.sample_rate * 4)])
            echo = self._echo[a:b].copy()
            self._pos = b
        near = np.zeros(n)
        if a < len(self.near):
            k = min(n, len(self.near) - a)
            near[:k] = self.near[a:a + k]
        return (echo + near + self._rng.standard_normal(n) * self.noise).astype(np.float32)

    @property
    def position_s(self) -> float:
        return self._pos / self.sample_rate


class _RoomMicrophone:
    id = "room-mic"

    def __init__(self, room: SimulatedRoom) -> None:
        self.room = room
        self._closed = threading.Event()
        self._fmt: AudioFormat | None = None
        self._n = 0
        self.opens = 0

    def open(self, fmt: AudioFormat, frame_ms: int) -> None:
        if fmt.sample_rate != self.room.sample_rate:
            raise ValueError("open the simulated microphone at the room's sample rate")
        self._fmt = fmt
        self._n = int(fmt.sample_rate * frame_ms / 1000)
        self._closed.clear()
        self.opens += 1

    def frames(self) -> Iterator[AudioFrame]:
        n, sr = self._n, self._fmt.sample_rate
        t0 = time.perf_counter()
        start_pos = self.room._pos
        seq = 0
        while not self._closed.is_set():
            if self.room.duration is not None and self.room._pos >= self.room.duration:
                return
            due = t0 + (self.room._pos - start_pos + n) / sr
            delay = due - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            pos = self.room._pos
            yield AudioFrame(self.room._take(n), self._fmt, t_start=pos / sr, seq=seq,
                             source_id=self.id)
            seq += 1

    def close(self) -> None:
        self._closed.set()

    def stats(self) -> dict:
        return {"position_s": round(self.room.position_s, 2)}


class _RoomSpeaker:
    """Each ``open`` returns the same speaker; writes block in real time."""
    id = "room-speaker"

    def __init__(self, room: SimulatedRoom) -> None:
        self.room = room
        self._fmt: AudioFormat | None = None
        self._next = None                 # mic-timeline sample where the next write lands
        self._abort = threading.Event()

    def __call__(self):                   # usable directly as a playback_factory
        return self

    def open(self, fmt: AudioFormat) -> None:
        self._fmt = fmt
        self._next = None
        self._abort.clear()

    def write(self, samples: np.ndarray) -> None:
        room = self.room
        audio = np.asarray(samples, np.float32)
        if self._fmt.sample_rate != room.sample_rate:
            audio = resample(audio, self._fmt.sample_rate, room.sample_rate)
        now = room._pos + room.latency
        start = now if self._next is None or self._next < now else self._next
        room._emit(audio, start)
        self._next = start + len(audio)
        room.played += len(audio)
        # block like a real device: return when the audio has (almost) played
        end_t = time.perf_counter() + len(audio) / room.sample_rate
        while time.perf_counter() < end_t - 0.02 and not self._abort.is_set():
            time.sleep(0.005)

    def latency(self) -> float:
        return self.room.latency / self.room.sample_rate

    def abort(self) -> None:
        # audio not yet "played" is cut: remove echo beyond the current position
        self._abort.set()
        room = self.room
        with room._lock:
            cut = room._pos + room.latency
            if cut < len(room._echo):
                room._echo[cut:] = 0.0
        self._next = None

    def close(self) -> None:
        self._next = None
