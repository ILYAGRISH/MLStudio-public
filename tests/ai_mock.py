"""Local OpenAI-compatible mock upstream and tiny ASGI test server."""
import json
import select
import socket
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import uvicorn


class MockUpstream:
    def __init__(self):
        self.requests = []
        self.lock = threading.Lock()
        self.responder = None
        self.server = None
        self.thread = None
        self.port = 0
        self.url = ""

    def start(self):
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def _handle(self, method):
                length = int(self.headers.get("Content-Length", "0") or 0)
                raw = self.rfile.read(length) if length else b""
                try:
                    body = json.loads(raw) if raw else None
                except ValueError:
                    body = None
                record = {
                    "path": self.path,
                    "method": method,
                    "headers": {key.lower(): value for key, value in self.headers.items()},
                    "raw": raw,
                    "body": body,
                }
                with outer.lock:
                    outer.requests.append(record)
                if outer.responder is None:
                    outer.send_json(self, 200, {"choices": [{"message": {"content": "Готов."}}]})
                else:
                    outer.responder(self, record)

            def do_GET(self):
                self._handle("GET")

            def do_POST(self):
                self._handle("POST")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}/v1"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return self

    def stop(self):
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
            self.server = None

    def reset(self):
        with self.lock:
            self.requests.clear()

    def hold_before_headers(self, handler, received, disconnected, release):
        """Accept the request but wait without sending response headers."""
        handler.close_connection = True
        received.set()
        deadline = time.monotonic() + 8
        while not release.is_set() and time.monotonic() < deadline:
            readable, _, _ = select.select([handler.connection], [], [], 0.05)
            if not readable:
                continue
            try:
                data = handler.connection.recv(1, socket.MSG_PEEK)
            except OSError:
                disconnected.set()
                return
            if not data:
                disconnected.set()
                return

    def send_json(self, handler, status=200, body=None, headers=None):
        data = json.dumps(body if body is not None else {"ok": True}, ensure_ascii=False).encode("utf8")
        handler.send_response(status)
        handler.send_header("Content-Type", "application/json; charset=utf-8")
        handler.send_header("Content-Length", str(len(data)))
        for key, value in (headers or {}).items():
            handler.send_header(key, value)
        handler.end_headers()
        handler.wfile.write(data)
        handler.wfile.flush()

    def send_raw(self, handler, status, data, content_type="text/plain; charset=utf-8", headers=None):
        raw = data.encode("utf8") if isinstance(data, str) else data
        handler.send_response(status)
        handler.send_header("Content-Type", content_type)
        handler.send_header("Content-Length", str(len(raw)))
        for key, value in (headers or {}).items():
            handler.send_header(key, value)
        handler.end_headers()
        handler.wfile.write(raw)
        handler.wfile.flush()

    def send_sse(self, handler, chunks, *, status=200, delay=0, headers=None, first=None, hold=None,
                 disconnected=None, probe_after_hold=False, headers_sent=None, hold_first=None):
        handler.send_response(status)
        handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
        handler.send_header("Cache-Control", "no-cache")
        handler.send_header("Connection", "close")
        for key, value in (headers or {}).items():
            handler.send_header(key, value)
        handler.end_headers()
        handler.close_connection = True
        if headers_sent is not None:
            headers_sent.set()
        if hold_first is not None:
            hold_first.wait(5)
        try:
            for index, chunk in enumerate(chunks):
                data = chunk.encode("utf8") if isinstance(chunk, str) else chunk
                handler.wfile.write(data)
                handler.wfile.flush()
                if index == 0 and first is not None:
                    first.set()
                if index == 0 and hold is not None:
                    hold.wait(5)
                if delay:
                    time.sleep(delay)
            if probe_after_hold:
                for _ in range(30):
                    handler.wfile.write(b": " + b"x" * 16384 + b"\n\n")
                    handler.wfile.flush()
                    time.sleep(0.02)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            if disconnected is not None:
                disconnected.set()


@contextmanager
def serve_app(app):
    port = free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                break
        except OSError:
            time.sleep(0.05)
    else:
        raise RuntimeError("ASGI test server did not start")
    try:
        yield base
    finally:
        server.should_exit = True
        thread.join(5)


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def sse_line(payload):
    return "data: " + (payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)) + "\n\n"


def sse_delta(text, **extra):
    choice = {"index": 0, "delta": {"content": text}, "finish_reason": None}
    if extra:
        choice["delta"].update(extra)
    return sse_line({"id": "x", "object": "chat.completion.chunk", "choices": [choice]})


def sse_done():
    return "data: [DONE]\n\n"


class AIAppMixin:
    """Shared helpers for AI-01 and AI-02 tests (no network, no paid key)."""
    pass


@contextmanager
def mock_polza_url(mock):
    """Point the fixed Polza address at the local mock upstream."""
    from backend import ai_settings
    original = ai_settings.DEFAULTS["polza"]
    ai_settings.DEFAULTS["polza"] = ("Polza AI", mock.url)
    try:
        yield
    finally:
        ai_settings.DEFAULTS["polza"] = original


def origin_headers(base="http://testserver"):
    return {"Origin": base, "X-MLStudio": "ai-settings"}


def http_client_headers(base):
    return {"Origin": base, "X-MLStudio": "ai-settings"}


__all__ = [
    "MockUpstream", "serve_app", "sse_line", "sse_delta", "sse_done", "mock_polza_url",
    "origin_headers", "http_client_headers", "free_port", "httpx",
]
