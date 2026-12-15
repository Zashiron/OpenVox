"""Local web dashboard for editing unified OpenVox configuration (``openvox --config dash``).

Binding to loopback is not enough on its own: the user's browser can reach
loopback, so any web page they visit could POST a new configuration
(cross-site request forgery; e.g. switch ``runtime.policy`` away from
sovereign) or, through DNS rebinding, read it. So every request must name a
loopback ``Host``, and every API call must carry the per-run random token in
an ``X-OpenVox-Token`` header (a custom header, which other sites cannot send
without a CORS preflight this server never approves). The browser is opened
at ``/?token=...``; the page keeps the token in memory.
"""
from __future__ import annotations

import contextlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import secrets
import threading
import urllib.parse
from typing import Any

from openvox.core.config import OpenVoxConfig
from openvox.core.config_schema import (
    describe_schema,
    diff_config,
    load_or_default,
    save_config,
    to_toml,
    update_config,
)
from openvox.core.errors import ConfigError
from openvox.core.policy import is_loopback_url

_DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>OpenVox Configuration Dashboard</title>
<style>
  :root {
    --bg: #0b1220; --panel: #111b2e; --panel-2: #16223a; --border: #243554;
    --text: #e6eefc; --muted: #93a7c8; --accent: #38bdf8; --accent-2: #1e6fb8;
    --ok: #22c55e; --warn: #f59e0b; --err: #ef4444;
    --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    --sans: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: var(--sans); background: var(--bg); color: var(--text); display: flex; flex-direction: column; height: 100vh; }
  header { display: flex; align-items: center; justify-content: space-between; padding: 12px 20px; background: var(--panel); border-bottom: 1px solid var(--border); gap: 12px; flex-wrap: wrap; }
  .brand { display: flex; align-items: center; gap: 12px; }
  .brand h1 { font-size: 16px; margin: 0; letter-spacing: 0.3px; }
  .filepath { font-family: var(--mono); font-size: 12px; color: var(--muted); background: var(--panel-2); padding: 4px 8px; border-radius: 6px; border: 1px solid var(--border); }
  .actions { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
  button { cursor: pointer; font: inherit; font-size: 13px; padding: 7px 13px; border-radius: 7px; border: 1px solid var(--border); background: var(--panel-2); color: var(--text); }
  button:hover { border-color: var(--accent); }
  button.primary { background: var(--accent-2); border-color: var(--accent); font-weight: 600; }
  button.danger { border-color: rgba(239,68,68,.5); color: #fca5a5; }
  .layout { display: flex; flex: 1; min-height: 0; }
  aside { width: 240px; background: var(--panel); border-right: 1px solid var(--border); padding: 12px; overflow-y: auto; display: flex; flex-direction: column; gap: 6px; }
  .search { width: 100%; padding: 8px 10px; border-radius: 7px; border: 1px solid var(--border); background: var(--bg); color: var(--text); margin-bottom: 6px; font-size: 13px; }
  .nav-item { display: flex; justify-content: space-between; align-items: center; padding: 8px 10px; border-radius: 7px; cursor: pointer; font-size: 13px; color: var(--muted); border: 1px solid transparent; }
  .nav-item:hover { background: var(--panel-2); color: var(--text); }
  .nav-item.active { background: var(--panel-2); border-color: var(--accent); color: var(--text); font-weight: 600; }
  .badge { font-size: 11px; padding: 1px 6px; border-radius: 999px; background: rgba(56,189,248,.18); color: var(--accent); }
  main { flex: 1; padding: 20px 26px; overflow-y: auto; }
  .banner { padding: 10px 14px; border-radius: 8px; margin-bottom: 16px; font-size: 13px; display: none; border: 1px solid; }
  .banner.ok { display: block; background: rgba(34,197,94,.12); border-color: rgba(34,197,94,.4); color: #86efac; }
  .banner.err { display: block; background: rgba(239,68,68,.12); border-color: rgba(239,68,68,.45); color: #fca5a5; }
  .sec-header { display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 16px; gap: 12px; }
  .sec-header h2 { margin: 0 0 4px 0; font-size: 20px; }
  .sec-header p { margin: 0; color: var(--muted); font-size: 13px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(360px, 1fr)); gap: 12px; }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px; display: flex; flex-direction: column; gap: 8px; }
  .card.modified { border-color: rgba(56,189,248,.6); }
  .card-top { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
  .field-name { font-family: var(--mono); font-size: 13px; font-weight: 600; }
  .field-type { font-family: var(--mono); font-size: 11px; color: var(--muted); }
  .desc { font-size: 12px; color: var(--muted); line-height: 1.4; }
  input[type=text], input[type=number], select { width: 100%; padding: 7px 9px; border-radius: 6px; border: 1px solid var(--border); background: var(--bg); color: var(--text); font-family: var(--mono); font-size: 13px; }
  .row { display: flex; align-items: center; gap: 10px; }
  .meta-row { display: flex; justify-content: space-between; font-size: 11px; color: var(--muted); font-family: var(--mono); }
  pre { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px; font-family: var(--mono); font-size: 12px; overflow: auto; white-space: pre-wrap; }
  .modal-bg { position: fixed; inset: 0; background: rgba(0,0,0,.65); display: none; align-items: center; justify-content: center; padding: 24px; }
  .modal-bg.open { display: flex; }
  .modal { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; width: min(820px, 100%); max-height: 85vh; display: flex; flex-direction: column; padding: 18px; gap: 12px; }
  @media (max-width: 780px) { .layout { flex-direction: column; } aside { width: 100%; max-height: 180px; } }
</style>
</head>
<body>
<header>
  <div class="brand">
    <h1>OpenVox Configuration Dashboard</h1>
    <span id="filepath" class="filepath">loading...</span>
  </div>
  <div class="actions">
    <button onclick="showToml()">Preview TOML</button>
    <button onclick="reloadConfig()">Reload</button>
    <button class="danger" onclick="resetScope('all')">Reset All</button>
    <button class="primary" onclick="saveConfig()">Save Config</button>
  </div>
</header>
<div class="layout">
  <aside>
    <input id="search" class="search" type="text" placeholder="Filter parameters..." oninput="renderMain()" />
    <div id="nav"></div>
  </aside>
  <main>
    <div id="banner" class="banner"></div>
    <div id="content"></div>
  </main>
</div>

<div id="tomlModal" class="modal-bg" onclick="if(event.target===this)this.classList.remove('open')">
  <div class="modal">
    <div style="display:flex;justify-content:space-between;align-items:center;">
      <strong>Resolved openvox.toml</strong>
      <button onclick="document.getElementById('tomlModal').classList.remove('open')">Close</button>
    </div>
    <pre id="tomlText"></pre>
  </div>
</div>

<script>
let schema = [];
let draft = {};
let activeSection = "runtime";

function setBanner(kind, msg) {
  const b = document.getElementById("banner");
  b.className = "banner " + kind;
  b.textContent = msg;
}
function clearBanner() {
  const b = document.getElementById("banner");
  b.className = "banner";
  b.textContent = "";
}

const TOKEN = new URLSearchParams(location.search).get("token") || "";
history.replaceState(null, "", location.pathname);   // keep the token out of history/screenshots

async function api(path, method="GET", body=null) {
  const opts = { method, headers: { "Content-Type": "application/json", "X-OpenVox-Token": TOKEN } };
  if (body !== null) opts.body = JSON.stringify(body);
  const res = await fetch(path, opts);
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "Request failed");
  return data;
}

async function reloadConfig() {
  const data = await api("/api/schema");
  schema = data.schema;
  document.getElementById("filepath").textContent = data.path;
  draft = {};
  for (const sec of schema) {
    draft[sec.section] = {};
    for (const f of sec.fields) draft[sec.section][f.key] = f.value;
  }
  clearBanner();
  renderNav();
  renderMain();
}

function isModified(sec, f) {
  return JSON.stringify(draft[sec][f.key]) !== JSON.stringify(f.default);
}

function renderNav() {
  const nav = document.getElementById("nav");
  nav.innerHTML = "";
  for (const sec of schema) {
    const mods = sec.fields.filter(f => isModified(sec.section, f)).length;
    const div = document.createElement("div");
    div.className = "nav-item" + (sec.section === activeSection ? " active" : "");
    div.innerHTML = `<span>[${sec.section}]</span>` + (mods ? `<span class="badge">${mods}</span>` : "");
    div.onclick = () => { activeSection = sec.section; renderNav(); renderMain(); };
    nav.appendChild(div);
  }
}

function makeControl(secName, f) {
  const val = draft[secName][f.key];
  const wrap = document.createElement("div");
  wrap.className = "row";

  if (f.type === "bool" && !f.nullable) {
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = Boolean(val);
    cb.onchange = () => { draft[secName][f.key] = cb.checked; onEdit(); };
    const lbl = document.createElement("span");
    lbl.textContent = cb.checked ? "Enabled (true)" : "Disabled (false)";
    cb.addEventListener("change", () => { lbl.textContent = cb.checked ? "Enabled (true)" : "Disabled (false)"; });
    wrap.append(cb, lbl);
    return wrap;
  }

  if (f.choices) {
    const sel = document.createElement("select");
    if (f.nullable) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "(unset)";
      if (val === null) opt.selected = true;
      sel.appendChild(opt);
    }
    for (const c of f.choices) {
      const opt = document.createElement("option");
      opt.value = c;
      opt.textContent = c;
      if (String(val) === String(c)) opt.selected = true;
      sel.appendChild(opt);
    }
    sel.onchange = () => {
      if (f.nullable && sel.value === "") draft[secName][f.key] = null;
      else if (f.type === "int") draft[secName][f.key] = parseInt(sel.value, 10);
      else draft[secName][f.key] = sel.value;
      onEdit();
    };
    wrap.appendChild(sel);
    return wrap;
  }

  const inp = document.createElement("input");
  if (f.type === "list") {
    inp.type = "text";
    inp.placeholder = "comma-separated values (or empty)";
    inp.value = Array.isArray(val) ? val.join(", ") : "";
    inp.onchange = () => {
      const raw = inp.value.trim();
      draft[secName][f.key] = raw ? raw.split(",").map(s => s.trim()).filter(Boolean) : (f.nullable ? null : []);
      onEdit();
    };
  } else if (f.type === "int" || f.type === "float") {
    inp.type = "number";
    inp.step = f.type === "int" ? "1" : "any";
    if (f.min !== null) inp.min = f.min;
    if (f.max !== null) inp.max = f.max;
    inp.placeholder = f.nullable ? "(unset)" : "";
    inp.value = val === null ? "" : String(val);
    inp.onchange = () => {
      const raw = inp.value.trim();
      if (raw === "" && f.nullable) draft[secName][f.key] = null;
      else draft[secName][f.key] = f.type === "int" ? parseInt(raw, 10) : parseFloat(raw);
      onEdit();
    };
  } else {
    inp.type = "text";
    inp.placeholder = f.nullable ? "(unset)" : "";
    inp.value = val === null ? "" : String(val);
    inp.onchange = () => {
      const raw = inp.value.trim();
      draft[secName][f.key] = (raw === "" && f.nullable) ? null : inp.value;
      onEdit();
    };
  }
  wrap.appendChild(inp);
  return wrap;
}

function renderMain() {
  const q = document.getElementById("search").value.trim().toLowerCase();
  const root = document.getElementById("content");
  root.innerHTML = "";
  const list = q ? schema : schema.filter(s => s.section === activeSection);
  for (const sec of list) {
    const fields = q
      ? sec.fields.filter(f => f.path.toLowerCase().includes(q) || f.description.toLowerCase().includes(q))
      : sec.fields;
    if (!fields.length) continue;

    const hdr = document.createElement("div");
    hdr.className = "sec-header";
    hdr.innerHTML = `<div><h2>[${sec.section}]</h2><p>${sec.description}</p></div>` +
      (!q ? `<button onclick="resetScope('${sec.section}')">Reset Section</button>` : "");
    root.appendChild(hdr);

    const grid = document.createElement("div");
    grid.className = "grid";
    for (const f of fields) {
      const card = document.createElement("div");
      card.className = "card" + (isModified(sec.section, f) ? " modified" : "");
      card.innerHTML = `<div class="card-top"><span class="field-name">${f.key}</span><span class="field-type">${f.type}${f.nullable ? "|none" : ""}</span></div>` +
        `<div class="desc">${f.description || ""}</div>`;
      card.appendChild(makeControl(sec.section, f));
      const defTxt = f.default === null ? "(unset)" : JSON.stringify(f.default);
      const meta = document.createElement("div");
      meta.className = "meta-row";
      meta.innerHTML = `<span>default: ${defTxt}</span><span>${f.min !== null || f.max !== null ? `[${f.min ?? ""}..${f.max ?? ""}]` : ""}</span>`;
      card.appendChild(meta);
      grid.appendChild(card);
    }
    root.appendChild(grid);
  }
}

async function onEdit() {
  renderNav();
  renderMain();
  try {
    await api("/api/validate", "POST", { config: draft });
    clearBanner();
  } catch (err) {
    setBanner("err", "Validation error: " + err.message);
  }
}

async function saveConfig() {
  try {
    const res = await api("/api/config", "POST", { config: draft });
    setBanner("ok", "Saved configuration to " + res.path);
    await reloadConfig();
    setBanner("ok", "Saved configuration to " + res.path);
  } catch (err) {
    setBanner("err", "Save failed: " + err.message);
  }
}

async function resetScope(scope) {
  const res = await api("/api/reset", "POST", { scope, config: draft });
  draft = res.config;
  renderNav();
  renderMain();
  setBanner("ok", "Reset " + scope + " to defaults (click Save Config to persist).");
}

async function showToml() {
  try {
    const res = await api("/api/validate", "POST", { config: draft });
    document.getElementById("tomlText").textContent = res.toml;
    document.getElementById("tomlModal").classList.add("open");
  } catch (err) {
    setBanner("err", "Cannot render TOML: " + err.message);
  }
}

reloadConfig();
</script>
</body>
</html>
"""


class ConfigDashboardServer:
    """Thread-safe local HTTP server backing the OpenVox config web dashboard."""

    def __init__(self, path: str | os.PathLike | None = None, *,
                 host: str = "127.0.0.1", port: int = 8770) -> None:
        if not is_loopback_url(f"http://{host}:80"):
            raise ValueError(f"config dashboard must bind to loopback only, got {host!r}")
        self.cfg, self.path = load_or_default(path)
        self.host = host
        self.port = int(port)
        self._lock = threading.Lock()
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.token = secrets.token_urlsafe(24)

    @property
    def base_url(self) -> str:
        if self._httpd is None:
            return f"http://{self.host}:{self.port}/"
        h, p = self._httpd.server_address[:2]
        return f"http://{h}:{p}/"

    @property
    def url(self) -> str:
        """The address to open: includes the access token."""
        return f"{self.base_url}?token={self.token}"

    def authorize(self, host_header: str | None, path: str, token_header: str | None) -> int | None:
        """HTTP status to refuse a live request with, or None to serve it."""
        host = (host_header or "").strip()
        if not is_loopback_url(f"http://{host}/"):
            return 403                                   # DNS rebinding or foreign Host
        parsed = urllib.parse.urlsplit(path)
        if parsed.path.startswith("/api/"):
            given = token_header or ""
        else:                                            # the page itself: ?token=
            given = (urllib.parse.parse_qs(parsed.query).get("token") or [""])[0]
        if not hmac.compare_digest(given.encode(), self.token.encode()):
            return 403
        return None

    def handle_request(self, method: str, path: str, body: dict[str, Any] | None = None) -> tuple[int, str, bytes]:
        """Handle a dashboard HTTP request and return ``(status, content_type, body)``."""
        if method == "GET":
            if path in ("/", "/index.html"):
                return 200, "text/html; charset=utf-8", _DASHBOARD_HTML.encode("utf-8")
            if path == "/api/schema":
                with self._lock:
                    self.cfg, self.path = load_or_default(self.path)
                    payload = {
                        "path": self.path,
                        "schema": describe_schema(self.cfg),
                        "toml": to_toml(self.cfg),
                    }
                return 200, "application/json; charset=utf-8", json.dumps(payload, default=str).encode("utf-8")
            if path == "/api/config":
                with self._lock:
                    d = self.cfg.as_dict()
                    d.pop("config_version", None)
                    payload = {
                        "path": self.path,
                        "config": d,
                        "toml": to_toml(self.cfg),
                        "diff": {k: [a, b] for k, (a, b) in diff_config(self.cfg).items()},
                    }
                return 200, "application/json; charset=utf-8", json.dumps(payload, default=str).encode("utf-8")
            return 404, "application/json; charset=utf-8", json.dumps({"error": "not found"}).encode("utf-8")

        if method == "POST":
            try:
                data = body or {}
                if path == "/api/validate":
                    proposed = data.get("config") or {}
                    candidate = update_config(OpenVoxConfig(), proposed)
                    return 200, "application/json; charset=utf-8", json.dumps(
                        {"ok": True, "toml": to_toml(candidate)}
                    ).encode("utf-8")
                if path == "/api/config":
                    proposed = data.get("config") or {}
                    candidate = update_config(OpenVoxConfig(), proposed)
                    with self._lock:
                        saved = save_config(candidate, self.path)
                        self.cfg = candidate
                        self.path = saved
                    return 200, "application/json; charset=utf-8", json.dumps(
                        {"ok": True, "path": saved, "toml": to_toml(candidate)}
                    ).encode("utf-8")
                if path == "/api/reset":
                    scope = data.get("scope", "all")
                    defaults = OpenVoxConfig()
                    cur_data = data.get("config")
                    base = update_config(OpenVoxConfig(), cur_data) if isinstance(cur_data, dict) else self.cfg
                    d = base.as_dict()
                    d.pop("config_version", None)
                    def_d = defaults.as_dict()
                    def_d.pop("config_version", None)
                    if scope == "all":
                        d = def_d
                    elif scope in def_d:
                        d[scope] = def_d[scope]
                    else:
                        raise ConfigError(f"unknown reset scope: {scope!r}")
                    return 200, "application/json; charset=utf-8", json.dumps({"ok": True, "config": d}).encode("utf-8")
                return 404, "application/json; charset=utf-8", json.dumps({"error": "not found"}).encode("utf-8")
            except (ConfigError, ValueError, TypeError) as exc:
                return 400, "application/json; charset=utf-8", json.dumps({"error": str(exc)}).encode("utf-8")

        return 405, "application/json; charset=utf-8", json.dumps({"error": "method not allowed"}).encode("utf-8")

    def start(self) -> "ConfigDashboardServer":
        srv_ref = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def _reply(self, code: int, ctype: str, raw: bytes) -> None:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(raw)

            def _refused(self) -> bool:
                status = srv_ref.authorize(self.headers.get("Host"), self.path,
                                           self.headers.get("X-OpenVox-Token"))
                if status is None:
                    return False
                # Read the body before refusing: closing a socket with unread
                # data makes Windows send a reset instead of our response.
                with contextlib.suppress(Exception):
                    n = min(int(self.headers.get("Content-Length") or 0), 1024 * 1024)
                    if n > 0:
                        self.rfile.read(n)
                self.close_connection = True
                self._reply(status, "application/json; charset=utf-8",
                            json.dumps({"error": "forbidden: open the URL printed by "
                                                 "'openvox --config dash'"}).encode("utf-8"))
                return True

            def do_GET(self):
                if self._refused():
                    return
                path = urllib.parse.urlsplit(self.path).path
                code, ctype, raw = srv_ref.handle_request("GET", path)
                self._reply(code, ctype, raw)

            def do_POST(self):
                if self._refused():
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    if length > 1024 * 1024:
                        raise ValueError("request body too large")
                    raw = self.rfile.read(length) if length else b"{}"
                    body = json.loads(raw.decode("utf-8"))
                    if not isinstance(body, dict):
                        raise ValueError("JSON body must be an object")
                except Exception as exc:
                    self._reply(400, "application/json; charset=utf-8",
                                json.dumps({"error": str(exc)}).encode("utf-8"))
                    return
                code, ctype, out = srv_ref.handle_request("POST", urllib.parse.urlsplit(self.path).path, body)
                self._reply(code, ctype, out)

        self._httpd = ThreadingHTTPServer((self.host, self.port), _Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True,
                                        name="openvox-config-dash")
        self._thread.start()
        return self

    def stop(self) -> None:
        srv, self._httpd = self._httpd, None
        if srv is not None:
            with contextlib.suppress(Exception):
                srv.shutdown()
            with contextlib.suppress(Exception):
                srv.server_close()
        if self._thread is not None and threading.current_thread() is not self._thread:
            self._thread.join(timeout=2.0)


def run_config_dashboard(path: str | os.PathLike | None = None, *,
                         host: str = "127.0.0.1", port: int = 8770,
                         open_browser: bool = True) -> int:
    """Start the local configuration web dashboard and block until Ctrl-C."""
    srv = ConfigDashboardServer(path, host=host, port=port).start()
    print(f"OpenVox Config Dashboard running at {srv.url} (editing {srv.path})")
    print("Press Ctrl+C to stop.")
    if open_browser:
        with contextlib.suppress(Exception):
            import webbrowser
            webbrowser.open(srv.url)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        pass
    finally:
        srv.stop()
    return 0
