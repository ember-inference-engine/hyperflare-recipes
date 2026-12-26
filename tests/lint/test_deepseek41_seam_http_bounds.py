# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib bounds checks for the seam smoke loopback readiness reader."""

from __future__ import annotations

import http.server
import importlib.util
import json
from pathlib import Path
import sys
import threading
import time
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
SEAM_PATH = REPO_ROOT / "scripts" / "deepseek41_seam_smoke.py"


def _load_seam():
    spec = importlib.util.spec_from_file_location("_deepseek41_seam_http_bounds_test", SEAM_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


seam = _load_seam()


class _HealthHandler(http.server.BaseHTTPRequestHandler):
    payload = b"{}"

    def do_GET(self) -> None:
        body = self.payload
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        pass


class SeamHttpBoundsTests(unittest.TestCase):
    def _serve(self, body: bytes):
        handler = type("_Handler", (_HealthHandler,), {"payload": body})
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        server.daemon_threads = True
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        return server, thread

    def _get_with_limit(self, body: bytes, limit: int, path: str = "/health"):
        old = seam.MAX_HTTP_RESPONSE_BYTES
        seam.MAX_HTTP_RESPONSE_BYTES = limit
        server, thread = self._serve(body)
        try:
            port = server.server_address[1]
            return seam._get(port, path, time.monotonic() + 5.0)
        finally:
            seam.MAX_HTTP_RESPONSE_BYTES = old
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)

    def test_response_at_bound_is_parsed(self) -> None:
        payload = json.dumps({"status": "ok"}).encode("utf-8")
        self.assertEqual(self._get_with_limit(payload, len(payload)), {"status": "ok"})

    def test_oversized_response_fails_closed(self) -> None:
        payload = json.dumps({"status": "ok", "padding": "x" * 128}).encode("utf-8")
        with self.assertRaisesRegex(ValueError, r"/health: response exceeds 64 bytes"):
            self._get_with_limit(payload, 64)

    def test_oversized_models_response_fails_closed(self) -> None:
        payload = b"[" + b" " * 80 + b"]"
        with self.assertRaisesRegex(ValueError, r"/v1/models: response exceeds 32 bytes"):
            self._get_with_limit(payload, 32, "/v1/models")


if __name__ == "__main__":
    unittest.main()
