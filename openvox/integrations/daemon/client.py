"""Lightweight Python client for the OpenVox daemon IPC protocol."""
from __future__ import annotations

import itertools
import socket
from typing import Any

from openvox.integrations.daemon.protocol import (
    FRAME_JSON,
    PROTOCOL_VERSION,
    encode_json_frame,
    read_frame,
)

_ids = itertools.count(1)


class DaemonClient:
    def __init__(self, address: tuple[str, int] | str | None = None, *,
                 sock: socket.socket | None = None, timeout: float = 5.0,
                 token: str | None = None, token_path: str | None = None) -> None:
        """TCP connections authenticate with the daemon's token (read from
        ``token_path``, default: the file the daemon writes, when ``token``
        is not given). Unix sockets and in-process ``sock`` pairs need none."""
        if sock is not None:
            self._sock = sock
            self._sock.settimeout(timeout)
        elif isinstance(address, str):
            self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            self._sock.settimeout(timeout)
            self._sock.connect(address)
        elif address is not None:
            self._sock = socket.create_connection(address, timeout=timeout)
            self._sock.settimeout(timeout)
        else:
            raise ValueError("provide either address or sock")
        self._buffered_events: list[dict[str, Any]] = []
        if token is None and sock is None and not isinstance(address, str):
            from openvox.integrations.daemon.server import read_token
            token = read_token(token_path)
        if token is not None:
            self.call("auth", {"token": token})

    def call(self, method: str, params: dict[str, Any] | None = None) -> Any:
        req_id = f"req-{next(_ids)}"
        self._sock.sendall(encode_json_frame({
            "protocol": PROTOCOL_VERSION,
            "id": req_id,
            "method": method,
            "params": params or {},
        }))
        while True:
            ftype, payload = read_frame(self._sock)
            if ftype != FRAME_JSON:
                continue
            if "event" in payload and "id" not in payload:
                self._buffered_events.append(payload)
                continue
            if payload.get("id") == req_id:
                if not payload.get("ok"):
                    err = payload.get("error") or {}
                    raise RuntimeError(f"{err.get('code', 'error')}: {err.get('message', '')}")
                return payload.get("result")

    def read_event(self) -> dict[str, Any]:
        if self._buffered_events:
            return self._buffered_events.pop(0)
        while True:
            ftype, payload = read_frame(self._sock)
            if ftype == FRAME_JSON and "event" in payload:
                return payload

    def close(self) -> None:
        self._sock.close()

    def __enter__(self) -> "DaemonClient":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
