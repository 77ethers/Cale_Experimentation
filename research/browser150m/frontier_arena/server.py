"""Local threaded HTTP server for Suite M3: Frontier Hard Mobile & Web Gauntlet."""
from __future__ import annotations

import copy
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional

from .apps_m3 import initial_frontier_state, render_frontier_app

FRONTIER_APP_PATHS = (
    "/f/bazaar",
    "/f/voyager",
    "/f/vaultdesk",
    "/f/inbox",
)


class FrontierArenaServer:
    """In-process stateful HTTP server hosting all 4 Suite M3 frontier apps."""

    def __init__(self, host: str = "127.0.0.1", port: int = 0) -> None:
        self.host = host
        self._lock = threading.Lock()
        self._state: Dict[str, Any] = initial_frontier_state()
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                pass

            def _send(self, code: int, body: bytes, ctype: str) -> None:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                if path == "/api/f/state":
                    with parent._lock:
                        payload = json.dumps(parent._state).encode("utf-8")
                    self._send(200, payload, "application/json")
                    return
                if path in FRONTIER_APP_PATHS:
                    with parent._lock:
                        snap = copy.deepcopy(parent._state)
                    html = render_frontier_app(path, snap)
                    self._send(200, html.encode("utf-8"), "text/html; charset=utf-8")
                    return
                if path == "/":
                    links = "".join(f'<li><a href="{k}">{k}</a></li>' for k in FRONTIER_APP_PATHS)
                    html = f"<html><body><h1>Suite M3 Frontier Arena</h1><ul>{links}</ul></body></html>"
                    self._send(200, html.encode("utf-8"), "text/html; charset=utf-8")
                    return
                self._send(404, b"Not Found", "text/plain")

            def do_POST(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                if path == "/api/f/reset":
                    with parent._lock:
                        parent._state = initial_frontier_state()
                    self._send(200, b'{"ok":true}', "application/json")
                    return
                if path == "/api/f/state":
                    try:
                        data = json.loads(raw.decode("utf-8"))
                        app = str(data.get("app", ""))
                        st = data.get("state", {})
                        with parent._lock:
                            if app in parent._state and isinstance(st, dict):
                                parent._state[app] = st
                        self._send(200, b'{"ok":true}', "application/json")
                    except Exception as exc:
                        self._send(400, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")
                    return
                self._send(404, b"Not Found", "text/plain")

        self._httpd = ThreadingHTTPServer((host, port), Handler)
        self.port = self._httpd.server_address[1]
        self.base_url = f"http://{self.host}:{self.port}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def start(self) -> "FrontierArenaServer":
        self._thread.start()
        return self

    def reset(self, overrides: Optional[Dict[str, Dict[str, Any]]] = None) -> None:
        st = initial_frontier_state()
        if overrides:
            for app, patch in overrides.items():
                if app in st and isinstance(patch, dict):
                    st[app].update(copy.deepcopy(patch))
        with self._lock:
            self._state = st

    def get_state(self) -> Dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._state)

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()

    def __enter__(self) -> "FrontierArenaServer":
        return self.start()

    def __exit__(self, *args: Any) -> None:
        self.stop()
