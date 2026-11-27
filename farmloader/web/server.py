"""Stdlib-only HTTP server serving the live dashboard and metrics JSON."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from ..metrics import MetricsCollector

_WEB_DIR = Path(__file__).resolve().parent


def _make_handler(metrics: MetricsCollector, extra: dict | None = None):
    extra = extra or {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # quiet; keep stdout clean for tests
            return

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                body = (_WEB_DIR / "index.html").read_bytes()
                self._send(200, body, "text/html; charset=utf-8")
            elif path == "/app.js":
                body = (_WEB_DIR / "app.js").read_bytes()
                self._send(200, body, "application/javascript; charset=utf-8")
            elif path == "/styles.css":
                body = (_WEB_DIR / "styles.css").read_bytes()
                self._send(200, body, "text/css; charset=utf-8")
            elif path == "/api/state":
                snapshot = metrics.snapshot()
                snapshot["extra"] = extra
                body = json.dumps(snapshot, ensure_ascii=False).encode("utf-8")
                self._send(200, body, "application/json; charset=utf-8")
            else:
                self._send(404, b"not found", "text/plain")

    return Handler


class DashboardServer:
    def __init__(
        self,
        metrics: MetricsCollector,
        *,
        host: str = "127.0.0.1",
        port: int = 8765,
        extra: dict | None = None,
    ) -> None:
        self.httpd = ThreadingHTTPServer(
            (host, port), _make_handler(metrics, extra)
        )
        self.host, self.port = self.httpd.server_address[0], self.httpd.server_address[1]
        self._thread = threading.Thread(
            target=self.httpd.serve_forever, name="farmloader-dashboard", daemon=True
        )

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}/"

    def start(self) -> str:
        self._thread.start()
        return self.url

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self._thread.join(timeout=2)

    def __enter__(self) -> "DashboardServer":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()
