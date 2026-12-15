"""Headless OpenVox daemon serving local IPC over Unix socket or loopback TCP.

Access control. A Unix socket is created owner-only (0600) and relies on
file permissions, as the spec intends. Loopback TCP has no such
permissions: any local process, including other users' on a shared
machine, could connect, make the device speak, start the agent (which opens
the microphone) and subscribe to live transcripts. So TCP clients must
authenticate first: the daemon writes a random token to an owner-only file
and a client's first message must be
``{"method": "auth", "params": {"token": "<token>"}}``.
"""
from __future__ import annotations

import contextlib
import dataclasses
import hmac
import logging
import os
import secrets
import socket
import threading
import uuid
from typing import Any

from openvox.core.errors import OpenVoxError
from openvox.core.policy import is_loopback_url
from openvox.integrations.daemon.protocol import (
    FRAME_JSON,
    PROTOCOL_VERSION,
    encode_json_frame,
    read_frame,
)

log = logging.getLogger(__name__)


class OpenVoxDaemon:
    """Headless server exposing a ``Runtime`` over a local IPC socket."""

    def __init__(self, runtime, *, socket_path: str | None = None,
                 host: str = "127.0.0.1", port: int = 0,
                 token: str | None = None, token_path: str | None = None) -> None:
        if socket_path is None and not is_loopback_url(f"http://{host}:80"):
            raise ValueError(f"daemon TCP host must be loopback, got {host!r}")
        self.token = token
        self.token_path = token_path
        self.runtime = runtime
        self.socket_path = socket_path
        self.host = host
        self.port = int(port)
        self._sock: socket.socket | None = None
        self._stop = threading.Event()
        self._accept_thread: threading.Thread | None = None
        self._clients: list[socket.socket] = []
        self._handles: dict[str, Any] = {}
        self._agent = None
        self._agent_thread: threading.Thread | None = None
        self._stt_listeners = 0                 # clients of transcribe_stream
        self._stt_cancel = None
        self._stt_thread: threading.Thread | None = None
        self._lock = threading.Lock()

    @property
    def address(self) -> tuple[str, int] | str | None:
        if self._sock is None:
            return None
        if self.socket_path is not None:
            return self.socket_path
        return self._sock.getsockname()

    def start(self) -> "OpenVoxDaemon":
        if self._sock is not None:                       # already serving
            return self
        if not self.runtime.state.value == "running":
            self.runtime.start()
        if self.socket_path is not None:
            if not hasattr(socket, "AF_UNIX"):
                raise RuntimeError("Unix domain sockets are not supported on this platform")
            if os.path.exists(self.socket_path):
                os.remove(self.socket_path)
            os.makedirs(os.path.dirname(os.path.abspath(self.socket_path)) or ".", exist_ok=True)
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            old_umask = os.umask(0o177)          # owner-only from creation, no window
            try:
                srv.bind(self.socket_path)
            finally:
                os.umask(old_umask)
        else:
            if self.token is None:
                self.token = secrets.token_urlsafe(32)
            self.token_path = write_token(self.token, self.token_path)
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):        # Windows: no port hijacking
                srv.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            else:
                srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind((self.host, self.port))
        srv.listen(16)
        srv.settimeout(0.5)
        self._sock = srv
        self._stop.clear()
        self._accept_thread = threading.Thread(target=self._accept_loop, daemon=True,
                                               name="openvox-daemon-accept")
        self._accept_thread.start()
        return self

    def serve_forever(self) -> None:
        self.start()
        try:
            while not self._stop.is_set():
                self._stop.wait(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def stop(self) -> None:
        self._stop.set()
        with self._lock:
            srv, self._sock = self._sock, None
            clients = list(self._clients)
            self._clients.clear()
            handles = list(self._handles.values())
            self._handles.clear()
            agent = self._agent
            self._agent = None
            self._stt_listeners = 0
        self._stop_transcription()
        if agent is not None:
            with contextlib.suppress(Exception):
                agent.stop()
        for h in handles:
            with contextlib.suppress(Exception):
                h.stop()
        if srv is not None:
            with contextlib.suppress(Exception):
                srv.close()
        for c in clients:
            with contextlib.suppress(Exception):
                c.close()
        if self._accept_thread is not None and threading.current_thread() is not self._accept_thread:
            self._accept_thread.join(timeout=2.0)
        if self.socket_path and os.path.exists(self.socket_path):
            with contextlib.suppress(OSError):
                os.remove(self.socket_path)

    # ------------------------------------------------------- transcribe_stream

    def _start_transcription(self) -> None:
        """First transcribe_stream client: run STT on the runtime's microphone
        (its STTPartial/STTFinal events reach every subscriber). Not needed
        while an agent runs, since the agent's own STT publishes them."""
        with self._lock:
            self._stt_listeners += 1
            if self._stt_thread is not None and self._stt_thread.is_alive():
                return
            if self._agent is not None:
                return
            from openvox.core.cancel import CancelToken
            cancel = CancelToken()
            self._stt_cancel = cancel
            stt = self.runtime.stt()

        def loop():
            try:
                for _ in stt.stream(cancel=cancel):
                    if cancel.cancelled:
                        break
            except Exception as exc:              # surfaced to clients as an event
                from openvox.core.events import ErrorEvent
                with contextlib.suppress(Exception):
                    self.runtime.events.publish(ErrorEvent(
                        source="daemon.transcribe_stream", code="stt_failed",
                        message=f"{type(exc).__name__}: {exc}"))
        th = threading.Thread(target=loop, daemon=True, name="openvox-daemon-stt")
        with self._lock:
            self._stt_thread = th
        th.start()

    def _release_transcription(self) -> None:
        with self._lock:
            self._stt_listeners = max(0, self._stt_listeners - 1)
            last = self._stt_listeners == 0
        if last:
            self._stop_transcription()

    def _stop_transcription(self) -> None:
        with self._lock:
            cancel, self._stt_cancel = self._stt_cancel, None
            th, self._stt_thread = self._stt_thread, None
        if cancel is not None:
            cancel.cancel("no transcribe_stream clients")
        if th is not None and th is not threading.current_thread():
            th.join(timeout=5.0)

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            srv = self._sock
            if srv is None:
                break
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with self._lock:
                self._clients.append(conn)
            needs_auth = self.socket_path is None           # TCP: token; Unix: file perms
            threading.Thread(target=self._serve_client, args=(conn, not needs_auth), daemon=True,
                             name="openvox-daemon-client").start()

    def attach_socket(self, conn: socket.socket, *, authenticated: bool = True) -> threading.Thread:
        """Attach an already-connected socket (e.g. from ``socket.socketpair()``,
        created in this process and so trusted by default)."""
        with self._lock:
            self._clients.append(conn)
        th = threading.Thread(target=self._serve_client, args=(conn, authenticated), daemon=True,
                              name="openvox-daemon-client")
        th.start()
        return th

    def _serve_client(self, conn: socket.socket, authenticated: bool = True) -> None:
        send_lock = threading.Lock()
        sub = None
        transcribing = False

        def send_json(obj: dict[str, Any]) -> None:
            data = encode_json_frame(obj)
            with send_lock:
                conn.sendall(data)

        def forward_event(ev) -> None:
            with contextlib.suppress(OSError):
                send_json({
                    "protocol": PROTOCOL_VERSION,
                    "event": ev.type,
                    "data": dataclasses.asdict(ev),
                })

        try:
            while not self._stop.is_set():
                ftype, payload = read_frame(conn)
                if ftype != FRAME_JSON:
                    continue
                if not isinstance(payload, dict):
                    send_json({"protocol": PROTOCOL_VERSION, "id": None, "ok": False,
                               "error": {"code": "bad_request", "message": "expected a JSON object"}})
                    continue
                req_id = payload.get("id")
                method = payload.get("method", "")
                params = payload.get("params") or {}
                if not isinstance(params, dict):
                    params = {}
                if not authenticated:
                    given = params.get("token") if method == "auth" else None
                    if (isinstance(given, str) and self.token is not None
                            and hmac.compare_digest(given.encode(), self.token.encode())):
                        authenticated = True
                        send_json({"protocol": PROTOCOL_VERSION, "id": req_id, "ok": True,
                                   "result": {"authenticated": True}})
                        continue
                    send_json({"protocol": PROTOCOL_VERSION, "id": req_id, "ok": False,
                               "error": {"code": "unauthorized",
                                         "message": "send {'method': 'auth', 'params': "
                                                    "{'token': ...}} first"}})
                    break                                     # one chance per connection
                if method == "auth":
                    send_json({"protocol": PROTOCOL_VERSION, "id": req_id, "ok": True,
                               "result": {"authenticated": True}})
                    continue
                try:
                    if method == "events.subscribe":
                        if sub is None:
                            sub = self.runtime.events.subscribe(forward_event)
                        result = {"subscribed": True}
                    elif method == "transcribe_stream":
                        if sub is None:
                            sub = self.runtime.events.subscribe(forward_event)
                        if not transcribing:
                            self._start_transcription()
                            transcribing = True
                        result = {"subscribed": True, "stream": "stt"}
                    else:
                        result = self._dispatch(method, params)
                    send_json({"protocol": PROTOCOL_VERSION, "id": req_id, "ok": True, "result": result})
                except OpenVoxError as exc:
                    send_json({
                        "protocol": PROTOCOL_VERSION, "id": req_id, "ok": False,
                        "error": {"code": exc.code, "message": str(exc)},
                    })
                except Exception as exc:
                    send_json({
                        "protocol": PROTOCOL_VERSION, "id": req_id, "ok": False,
                        "error": {"code": "internal_error", "message": str(exc)},
                    })
        except (EOFError, OSError, ValueError):            # closed, or malformed framing
            pass
        finally:
            if transcribing:
                with contextlib.suppress(Exception):
                    self._release_transcription()
            if sub is not None:
                with contextlib.suppress(Exception):
                    sub.close()
            with self._lock:
                if conn in self._clients:
                    self._clients.remove(conn)
            with contextlib.suppress(Exception):
                conn.close()

    def _dispatch(self, method: str, params: dict[str, Any]) -> Any:
        if method == "health":
            return self.runtime.health()
        if method == "models.list":
            installed = [
                {
                    "model_id": m.manifest.model_id,
                    "version": m.manifest.version,
                    "task": m.manifest.task,
                    "pinned": m.pinned,
                }
                for m in self.runtime.models.store.list()
            ]
            return {"installed": installed, "runtime": self.runtime.models.health()}
        if method == "profiles.list":
            return [dataclasses.asdict(e) for e in self.runtime.profiles.list()]
        if method == "speak":
            text = str(params.get("text", ""))
            if not text.strip():
                raise ValueError("speak requires non-empty 'text'")
            tts = self.runtime.tts()
            handle = tts.say_stream(text, voice=params.get("voice"), speed=params.get("speed"))
            hid = uuid.uuid4().hex[:12]
            with self._lock:
                for k in [k for k, h in self._handles.items()           # forget finished ones
                          if getattr(getattr(h, "state", None), "terminal", False)]:
                    del self._handles[k]
                self._handles[hid] = handle
            return {"handle_id": hid, "state": handle.state.value}
        if method == "stop":
            hid = params.get("handle_id")
            stopped = 0
            with self._lock:
                targets = [self._handles.pop(hid)] if (hid and hid in self._handles) else list(self._handles.values())
                if not hid:
                    self._handles.clear()
            for h in targets:
                if h is not None:
                    h.stop()
                    stopped += 1
            return {"stopped": stopped}
        if method == "agent.start":
            with self._lock:
                if self._agent is not None:
                    return {"running": True, "state": self._agent.state.value}
                llm = params.get("llm")
                if not callable(llm):
                    reply_prefix = str(params.get("echo_prefix", "Echo: "))
                    llm = lambda text, history: f"{reply_prefix}{text}"
                self._agent = self.runtime.agent(llm)
                self._agent_thread = threading.Thread(target=self._agent.run, daemon=True,
                                                      name="openvox-daemon-agent")
                self._agent_thread.start()
                return {"running": True, "state": self._agent.state.value}
        if method == "agent.stop":
            with self._lock:
                ag, self._agent = self._agent, None
            if ag is not None:
                ag.stop()
            return {"stopped": ag is not None}
        raise ValueError(f"unknown daemon method: {method!r}")


def default_token_path() -> str:
    from openvox._paths import cache_dir
    return os.path.join(cache_dir("daemon"), "token")


def write_token(token: str, path: str | None = None) -> str:
    """Write the TCP auth token to an owner-only file (created 0600; on
    Windows the per-user cache directory is already private to the user)."""
    path = path or default_token_path()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with contextlib.suppress(FileNotFoundError):
        os.remove(path)                                  # never reuse another file's ACL
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="ascii") as fh:
        fh.write(token)
    return path


def read_token(path: str | None = None) -> str:
    with open(path or default_token_path(), encoding="ascii") as fh:
        return fh.read().strip()
