"""One-file, CPU-first HTTP server for a Laya typed-decisions checkpoint.

This is the "simplified deployment" of the fast runtime: no framework, no service package, no
config file — one process, two endpoints, and environment variables for the few knobs that matter.

    python deploy/serve.py --model-dir <checkpoint> --port 8077 --threads 8

Environment overrides (all optional): ``LAYA_PORT``, ``LAYA_HOST``, ``LAYA_THREADS``,
``LAYA_MODEL_DIR``, ``LAYA_BATCH_SIZE``, ``LAYA_MAX_QUEUE``.

Endpoints
---------
``GET  /health``  liveness, model info, thread count, and the queue depth
``POST /decide``  ``{"state": ..., "questions": {...}, "model": "typed-decisions"}`` -> answers

The server serialises inference behind one lock (the torch module is not re-entrant here) and
answers from a small thread pool, so a health probe never waits behind a decision.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastdecide.engine import TorchEngine  # noqa: E402

STATE: Dict[str, Any] = {"engine": None, "lock": threading.Lock(), "started": time.time(), "decisions": 0, "errors": 0}


def make_handler() -> type:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:  # keep stdout for the boot line
            sys.stderr.write("[serve] %s\n" % (fmt % args))

        def _send(self, status: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("content-type", "application/json; charset=utf-8")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802 - http.server API
            if self.path not in ("/health", "/", "/ready"):
                self._send(404, {"detail": "not found"})
                return
            engine = STATE["engine"]
            self._send(200, {
                "status": "ok",
                "ready": True,
                "uptime_s": round(time.time() - STATE["started"], 1),
                "decisions": STATE["decisions"],
                "errors": STATE["errors"],
                "engine": engine.info() if engine else None,
            })

        def do_POST(self) -> None:  # noqa: N802 - http.server API
            if self.path != "/decide":
                self._send(404, {"detail": "not found"})
                return
            try:
                length = int(self.headers.get("content-length", "0"))
                payload = json.loads(self.rfile.read(length) or b"{}")
            except ValueError as exc:
                self._send(400, {"detail": "invalid JSON: %s" % exc})
                return
            state = payload.get("state")
            questions = payload.get("questions") or {}
            if not state:
                self._send(400, {"detail": "'state' must not be empty"})
                return
            if not questions:
                self._send(400, {"detail": "'questions' must not be empty"})
                return
            engine = STATE["engine"]
            started = time.perf_counter()
            try:
                with STATE["lock"]:
                    result = engine.predict(state, questions)
            except Exception as exc:  # noqa: BLE001 - report, do not crash the server
                STATE["errors"] += 1
                self._send(500, {"detail": "%s: %s" % (type(exc).__name__, exc)})
                return
            STATE["decisions"] += 1
            result["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
            self._send(200, result)

    return Handler


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description="Serve a Laya checkpoint with the fast CPU runtime")
    parser.add_argument("--model-dir", default=os.environ.get("LAYA_MODEL_DIR", "convaiinnovations/laya-typed-decisions"))
    parser.add_argument("--host", default=os.environ.get("LAYA_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("LAYA_PORT", "8077")))
    parser.add_argument("--threads", type=int, default=int(os.environ.get("LAYA_THREADS", "0")) or None)
    parser.add_argument("--device", default=os.environ.get("LAYA_DEVICE", "cpu"))
    parser.add_argument("--dtype", default=os.environ.get("LAYA_DTYPE", "fp32"))
    parser.add_argument("--batch-size", type=int, default=int(os.environ.get("LAYA_BATCH_SIZE", "1")))
    args = parser.parse_args(argv)

    engine = TorchEngine(args.model_dir, device=args.device, threads=args.threads, dtype=args.dtype)
    STATE["engine"] = engine
    print("[serve] %s" % json.dumps(engine.info()), flush=True)
    server = ThreadingHTTPServer((args.host, args.port), make_handler())
    server.daemon_threads = True
    print("[serve] listening on http://%s:%d  (POST /decide, GET /health)" % (args.host, args.port), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("[serve] stopping", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
