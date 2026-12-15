"""Versioned length-prefixed IPC framing (JSON control/events + binary PCM audio).

Wire format (big-endian), suitable for Python, C/C++, and Rust clients:
    uint32 payload_length
    uint8  frame_type      (1 = UTF-8 JSON message, 2 = PCM float32 audio)
    bytes  payload[payload_length]

Audio payload (frame_type = 2):
    uint32 sample_rate
    uint16 channels
    float32[N] little-endian PCM samples
"""
from __future__ import annotations

import json
import struct
from typing import Any

import numpy as np

PROTOCOL_VERSION = 1
FRAME_JSON = 1
FRAME_AUDIO = 2
MAX_FRAME_BYTES = 16 * 1024 * 1024

_HEADER = struct.Struct(">IB")
_AUDIO_HDR = struct.Struct("<IH")


def encode_json_frame(obj: dict[str, Any]) -> bytes:
    payload = json.dumps(obj, separators=(",", ":"), default=str).encode("utf-8")
    return _HEADER.pack(len(payload), FRAME_JSON) + payload


def encode_audio_frame(samples: np.ndarray, sample_rate: int, channels: int = 1) -> bytes:
    pcm = np.ascontiguousarray(samples, dtype="<f4").tobytes()
    payload = _AUDIO_HDR.pack(int(sample_rate), int(channels)) + pcm
    return _HEADER.pack(len(payload), FRAME_AUDIO) + payload


def decode_audio_frame(payload: bytes) -> tuple[int, int, np.ndarray]:
    if len(payload) < _AUDIO_HDR.size:
        raise ValueError("audio frame payload too short")
    sr, ch = _AUDIO_HDR.unpack_from(payload, 0)
    pcm = np.frombuffer(payload[_AUDIO_HDR.size:], dtype="<f4").copy()
    if ch > 1:
        pcm = pcm.reshape(-1, ch)
    return sr, ch, pcm


def write_frame(sock, frame_type: int, payload: bytes) -> None:
    sock.sendall(_HEADER.pack(len(payload), frame_type) + payload)


def _recv_exact(sock, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("IPC connection closed")
        buf.extend(chunk)
    return bytes(buf)


def read_frame(sock) -> tuple[int, Any]:
    hdr = _recv_exact(sock, _HEADER.size)
    length, ftype = _HEADER.unpack(hdr)
    if length > MAX_FRAME_BYTES:
        raise ValueError(f"IPC frame too large: {length} bytes")
    payload = _recv_exact(sock, length)
    if ftype == FRAME_JSON:
        return FRAME_JSON, json.loads(payload.decode("utf-8"))
    if ftype == FRAME_AUDIO:
        return FRAME_AUDIO, decode_audio_frame(payload)
    raise ValueError(f"unknown IPC frame type: {ftype}")
