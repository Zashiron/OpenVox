import contextlib
import inspect
import json
import logging
import urllib.error
import urllib.request

from openvox.core.policy import require_loopback_url

log = logging.getLogger(__name__)


def _messages(history, user_text, system=None):
    """Build a chat message list: optional system prompt, the PRIOR turns in
    ``history``, then the current ``user_text`` exactly once."""
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    for turn in history:
        role = "assistant" if turn.role == "assistant" else "user"
        msgs.append({"role": role, "content": turn.text})
    msgs.append({"role": "user", "content": user_text})
    return msgs


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """LLM endpoints never need redirects, and following one would carry the
    Authorization header to another host (escaping the sovereign loopback
    check, which only sees the first URL)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(req.full_url, code,
                                     f"redirect to {newurl} refused", headers, fp)


_opener = urllib.request.build_opener(_NoRedirect)


def _open(req, timeout=None):
    """The one network call (tests replace this)."""
    return _opener.open(req, timeout=timeout)


def _post(url, payload, headers, who, timeout):
    require_loopback_url(url, purpose=f"{who} endpoint")
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **headers})
    try:
        return _open(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", "replace")[:500]
        except Exception:
            pass
        raise RuntimeError(f"{who} at {url} returned HTTP {exc.code}: {exc.reason}"
                           + (f" ({detail})" if detail else "")) from exc
    except OSError as exc:
        raise RuntimeError(f"could not reach {who} at {url}: {exc}. Is the local server running?") from exc


def invoke_llm(llm, user_text: str, history, *, cancel=None):
    """Call ``llm(user_text, history)``, passing ``cancel`` if accepted."""
    try:
        sig = inspect.signature(llm)
        params = sig.parameters
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    except (TypeError, ValueError):
        params, has_varkw = {}, False
    if cancel is not None and (has_varkw or "cancel" in params):
        return llm(user_text, history, cancel=cancel)
    return llm(user_text, history)


def _error_text(obj) -> str | None:
    """Return the server-reported error in a streamed JSON object, if any."""
    err = obj.get("error") if isinstance(obj, dict) else None
    if not err:
        return None
    if isinstance(err, dict):
        return str(err.get("message") or err)
    return str(err)


def _parse_json_line(text, who):
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"{who} sent a malformed stream line: {text[:200]!r}") from exc


def _close_quietly(resp) -> None:
    with contextlib.suppress(Exception):
        resp.close()


def ollama(model: str, host: str = "http://localhost:11434", *,
           system: str | None = None, timeout: float = 120.0):
    url = host.rstrip("/") + "/api/chat"
    who = "Ollama"

    def respond(user_text, history, *, cancel=None):
        if cancel is not None:
            cancel.raise_if_cancelled()
        payload = {"model": model, "stream": True, "messages": _messages(history, user_text, system)}
        with _post(url, payload, {}, who, timeout) as resp:
            if cancel is not None:
                cancel.on_cancel(lambda: _close_quietly(resp))
            try:
                for raw in resp:
                    if cancel is not None and cancel.cancelled:
                        break
                    line = raw.decode("utf-8", "replace").strip()
                    if not line:
                        continue
                    obj = _parse_json_line(line, who)
                    err = _error_text(obj)
                    if err:
                        raise RuntimeError(f"{who} error: {err}")
                    piece = (obj.get("message") or {}).get("content", "")
                    if piece:
                        yield piece
                    if obj.get("done"):
                        break
            except (ValueError, OSError):
                if cancel is not None and cancel.cancelled:
                    return
                raise
    return respond


def openai_compatible(base_url: str, model: str = "local", api_key: str | None = None, *,
                      system: str | None = None, timeout: float = 120.0):
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    who = "the OpenAI-compatible server"

    def respond(user_text, history, *, cancel=None):
        if cancel is not None:
            cancel.raise_if_cancelled()
        payload = {"model": model, "stream": True, "messages": _messages(history, user_text, system)}
        with _post(url, payload, headers, who, timeout) as resp:
            if cancel is not None:
                cancel.on_cancel(lambda: _close_quietly(resp))
            try:
                for raw in resp:
                    if cancel is not None and cancel.cancelled:
                        break
                    line = raw.decode("utf-8", "replace").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    obj = _parse_json_line(data, who)
                    err = _error_text(obj)
                    if err:
                        raise RuntimeError(f"{who} error: {err}")
                    choice = (obj.get("choices") or [{}])[0]
                    delta = choice.get("delta") or {}
                    piece = delta.get("content") or ""
                    if piece:
                        yield piece
                    if choice.get("finish_reason"):
                        break
            except (ValueError, OSError):
                if cancel is not None and cancel.cancelled:
                    return
                raise
    return respond
