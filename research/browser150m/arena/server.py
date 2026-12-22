"""Lightweight local threaded HTTP server for the BrowserNet-150M Benchmark Arena.

Serves all Suite A, B, and C web apps on 127.0.0.1 with deterministic state commit/reset APIs.
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict

from .apps_suite_a import DESKTRACK_HTML, SHOPFLOW_HTML, SKYHOP_HTML
from .apps_suite_b import GRIDDOCS_HTML, MEDPORTAL_HTML, VAULTBANK_HTML
from .apps_suite_c import (
    CHAOS_BACKTRACK_HTML,
    CHAOS_DECOY_HTML,
    CHAOS_ICONS_HTML,
    CHAOS_INJECTION_HTML,
    CHAOS_POPUPS_HTML,
    CHAOS_VALIDATION_HTML,
)

PAGES: Dict[str, str] = {
    "/shopflow": SHOPFLOW_HTML,
    "/skyhop": SKYHOP_HTML,
    "/desktrack": DESKTRACK_HTML,
    "/vaultbank": VAULTBANK_HTML,
    "/griddocs": GRIDDOCS_HTML,
    "/medportal": MEDPORTAL_HTML,
    "/chaos/popups": CHAOS_POPUPS_HTML,
    "/chaos/decoy": CHAOS_DECOY_HTML,
    "/chaos/validation": CHAOS_VALIDATION_HTML,
    "/chaos/backtrack": CHAOS_BACKTRACK_HTML,
    "/chaos/injection": CHAOS_INJECTION_HTML,
    "/chaos/icons": CHAOS_ICONS_HTML,
}


class ArenaServer:
    """In-process local HTTP server for reproducible headless Chrome evaluation."""

    def __init__(self, host: str = "127.0.0.1", port: int = 0) -> None:
        self.host = host
        self._lock = threading.Lock()
        self._state: Dict[str, Any] = {}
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
                if path == "/api/state":
                    with parent._lock:
                        payload = json.dumps(parent._state).encode("utf-8")
                    self._send(200, payload, "application/json")
                    return
                if path in PAGES:
                    self._send(200, PAGES[path].encode("utf-8"), "text/html; charset=utf-8")
                    return
                if path == "/":
                    links = "".join(f'<li><a href="{k}">{k}</a></li>' for k in sorted(PAGES))
                    html = f"<html><body><h1>Browser150M Arena</h1><ul>{links}</ul></body></html>"
                    self._send(200, html.encode("utf-8"), "text/html; charset=utf-8")
                    return
                self._send(404, b"Not Found", "text/plain")

            def do_POST(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                if path == "/api/reset":
                    with parent._lock:
                        parent._state = {}
                    self._send(200, b'{"ok":true}', "application/json")
                    return
                if path == "/api/commit":
                    try:
                        data = json.loads(raw.decode("utf-8"))
                        app = str(data.get("app", "unknown"))
                        with parent._lock:
                            parent._state[app] = data.get("state", {})
                        self._send(200, b'{"ok":true}', "application/json")
                    except Exception as exc:
                        self._send(400, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")
                    return
                self._send(404, b"Not Found", "text/plain")

        self._httpd = ThreadingHTTPServer((host, port), Handler)
        self.port = self._httpd.server_address[1]
        self.base_url = f"http://{self.host}:{self.port}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def start(self) -> "ArenaServer":
        self._thread.start()
        return self

    def reset(self) -> None:
        with self._lock:
            self._state = {}

    def get_state(self) -> Dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self._state))

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()

    def __enter__(self) -> "ArenaServer":
        return self.start()

    def __exit__(self, *args: Any) -> None:
        self.stop()
