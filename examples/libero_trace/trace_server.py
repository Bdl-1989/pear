"""Local HTTP interface for the interactive LIBERO demo."""

import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit


class EpisodeTrace:
    def __init__(self, metadata):
        self.metadata = metadata
        self.status = "Waiting for model"
        self.steps = []
        self.lock = threading.Lock()

    def set_status(self, status):
        with self.lock:
            self.status = status

    def start_step(self, request, before):
        with self.lock:
            self.steps.append({
                "number": len(self.steps) + 1,
                "status": "Waiting for response",
                "request": request,
                "before": before,
            })
            return len(self.steps)

    def update_step(self, status, **details):
        with self.lock:
            self.steps[-1].update(status=status, **details)

    def fail(self, error):
        with self.lock:
            if self.steps and self.steps[-1]["status"] != "Complete":
                self.steps[-1].update(status="Error", error=str(error))

    def response(self, path):
        if path == "/api/episode":
            with self.lock:
                return {
                    **self.metadata,
                    "status": self.status,
                    "steps": [
                        {key: step[key] for key in ("number", "status", "command", "native_steps") if key in step}
                        for step in self.steps
                    ],
                }
        if path.startswith("/api/steps/"):
            number = path.removeprefix("/api/steps/")
            if number.isascii() and number.isdecimal() and len(number) <= 6:
                with self.lock:
                    if 1 <= int(number) <= len(self.steps):
                        return self.steps[int(number) - 1].copy()
        return None


@contextmanager
def serve_trace(trace, port):
    assets = Path(__file__).parent
    static = {"/": ("index.html", "text/html"), "/trace.css": ("trace.css", "text/css"),
              "/trace.js": ("trace.js", "text/javascript")}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            # Keep this local interface unavailable under unrelated hostnames.
            if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}":
                self.send_error(403)
                return
            path = urlsplit(self.path).path
            if path in static:
                name, content_type = static[path]
                body = (assets / name).read_bytes()
            else:
                data = trace.response(path)
                if data is None:
                    self.send_error(404)
                    return
                body = json.dumps(data).encode()
                content_type = "application/json"
            self.send_response(200)
            self.send_header("Content-Type", f"{content_type}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/"
        finally:
            server.shutdown()
            worker.join()
