"""One-file, CPU-first HTTP server for Laya typed decisions.

Two backends share one request contract:

* ``local``  - the CPU-first Laya torch runtime (default, backward compatible)
* ``cloud``  - Aliyun Model Studio / Qianwen ``decision-model`` via the
  ``/compatible-mode/v1/systemone`` endpoint

A request can select a backend with ``"provider": "local" | "cloud"``. Start
with ``--provider cloud`` for a cloud-only deployment (no torch import), or
``--provider both`` to expose both. The default is configured by
``--provider`` / ``LAYA_PROVIDER``.

    python deploy/serve.py --provider cloud --cloud-workspace ws-... --port 8077
    python deploy/serve.py --provider cloud --cloud-base-url https://... --port 8077
    python deploy/serve.py --model-dir <checkpoint> --provider both

Environment overrides (all optional): ``LAYA_PORT``, ``LAYA_HOST``,
``LAYA_PROVIDER``, ``LAYA_MODEL_DIR``, ``LAYA_THREADS``, ``LAYA_BATCH_SIZE``,
``LAYA_CLOUD_API_KEY`` (also ``ANTHROPIC_AUTH_TOKEN`` / ``DASHSCOPE_API_KEY``),
``LAYA_CLOUD_WORKSPACE`` (also ``DASHSCOPE_WORKSPACE``), ``LAYA_CLOUD_REGION``,
``LAYA_CLOUD_BASE_URL``, ``LAYA_CLOUD_MODEL``, ``LAYA_CLOUD_TIMEOUT``.

Endpoints
---------
``GET  /health``  liveness, provider summary, model info, queue-less counters
``POST /decide``  ``{"provider": "local"|"cloud", "state": ..., "questions": {...}}``
``POST /systemone`` and ``POST /compatible-mode/v1/systemone`` are aliases of
``/decide`` so cloud-shaped clients can point at this server unchanged.

The local engine serialises inference behind one lock (the torch module is not
re-entrant here); health requests never wait behind a decision.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastdecide.cloud import (  # noqa: E402
    DEFAULT_MODEL,
    DEFAULT_REGION,
    CloudDecisionEngine,
    CloudDecisionError,
)

STATE: Dict[str, Any] = {
    "engines": {},
    "default_provider": "local",
    "lock": threading.Lock(),
    "started": time.time(),
    "decisions": 0,
    "errors": 0,
}


def _env_cloud_key() -> str:
    return (
        os.environ.get("LAYA_CLOUD_API_KEY")
        or os.environ.get("ANTHROPIC_AUTH_TOKEN")
        or os.environ.get("DASHSCOPE_API_KEY")
        or ""
    )


def build_engines(args: argparse.Namespace) -> Tuple[Dict[str, Any], str]:
    """Construct the configured providers without importing torch for cloud-only."""
    provider = (args.provider or "local").lower()
    engines: Dict[str, Any] = {}
    if provider in ("local", "both"):
        from fastdecide.engine import TorchEngine

        engines["local"] = TorchEngine(
            args.model_dir,
            device=args.device,
            threads=args.threads,
            dtype=args.dtype,
        )
    if provider in ("cloud", "both"):
        api_key = (args.cloud_api_key or _env_cloud_key()).strip()
        if not api_key:
            raise SystemExit(
                "cloud provider requires an API key: use --cloud-api-key or "
                "LAYA_CLOUD_API_KEY / ANTHROPIC_AUTH_TOKEN / DASHSCOPE_API_KEY"
            )
        workspace = (getattr(args, "cloud_workspace", "") or "").strip()
        base_url = (getattr(args, "cloud_base_url", "") or "").strip() or None
        if workspace and base_url:
            raise SystemExit(
                "use either --cloud-workspace (Aliyun) or --cloud-base-url "
                "(Token Plan/custom), not both"
            )
        engines["cloud"] = CloudDecisionEngine(
            api_key=api_key,
            base_url=base_url,
            model=args.cloud_model,
            timeout=args.cloud_timeout,
            workspace=workspace or None,
            region=getattr(args, "cloud_region", DEFAULT_REGION) or DEFAULT_REGION,
        )
    if not engines:
        raise SystemExit("no provider enabled")
    default = "cloud" if provider == "cloud" else "local"
    if default not in engines:
        default = provider if provider in engines else next(iter(engines))
    return engines, default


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

        def _provider(self, payload: Dict[str, Any], path_default: Optional[str] = None) -> Tuple[str, Any]:
            requested = payload.get("provider") or path_default or STATE["default_provider"]
            requested = str(requested).lower()
            engines = STATE["engines"]
            if requested not in engines:
                available = sorted(engines)
                self._send(400, {
                    "detail": "provider %r is not enabled; available: %s"
                    % (requested, ", ".join(available)),
                })
                return "", None
            return requested, engines[requested]

        def do_GET(self) -> None:  # noqa: N802 - http.server API
            if self.path not in ("/health", "/", "/ready"):
                self._send(404, {"detail": "not found"})
                return
            engines = STATE["engines"]
            default = STATE["default_provider"]
            engine = engines.get(default)
            self._send(200, {
                "status": "ok",
                "ready": True,
                "uptime_s": round(time.time() - STATE["started"], 1),
                "decisions": STATE["decisions"],
                "errors": STATE["errors"],
                "provider": default,
                "providers": {name: item.info() for name, item in engines.items()},
                # kept for clients that read the old single-engine field
                "engine": engine.info() if engine else None,
            })

        def do_POST(self) -> None:  # noqa: N802 - http.server API
            if self.path not in (
                "/decide",
                "/systemone",
                "/compatible-mode/v1/systemone",
            ):
                self._send(404, {"detail": "not found"})
                return
            try:
                length = int(self.headers.get("content-length", "0"))
                payload = json.loads(self.rfile.read(length) or b"{}")
            except ValueError as exc:
                self._send(400, {"detail": "invalid JSON: %s" % exc})
                return
            if not isinstance(payload, dict):
                self._send(400, {"detail": "request body must be a JSON object"})
                return
            state = payload.get("state")
            questions = payload.get("questions") or {}
            if not state:
                self._send(400, {"detail": "'state' must not be empty"})
                return
            if not questions:
                self._send(400, {"detail": "'questions' must not be empty"})
                return
            provider, engine = self._provider(
                payload,
                path_default=(
                    "cloud"
                    if self.path in ("/systemone", "/compatible-mode/v1/systemone")
                    and "cloud" in STATE["engines"]
                    else None
                ),
            )
            if engine is None:
                return
            image = payload.get("image")
            images = payload.get("images")
            if provider == "local" and (image is not None or images is not None):
                self._send(400, {
                    "detail": "image inputs require the cloud provider",
                    "provider": provider,
                })
                return
            started = time.perf_counter()
            try:
                if provider == "local":
                    with STATE["lock"]:
                        result = engine.predict(state, questions)
                else:
                    result = engine.predict(
                        state, questions, image=image, images=images
                    )
            except CloudDecisionError as exc:
                STATE["errors"] += 1
                status = 502 if not exc.status or exc.status >= 500 else 400
                self._send(status, {"detail": str(exc), "provider": provider})
                return
            except Exception as exc:  # noqa: BLE001 - report, do not crash the server
                STATE["errors"] += 1
                self._send(500, {"detail": "%s: %s" % (type(exc).__name__, exc)})
                return
            STATE["decisions"] += 1
            result.setdefault("provider", provider)
            measured = round((time.perf_counter() - started) * 1000, 1)
            # Cloud responses carry the provider's own latency_ms. Keep it and
            # expose our wall-clock overhead separately; local responses get
            # the measured value in the usual field.
            if "latency_ms" not in result:
                result["latency_ms"] = measured
            else:
                result["server_latency_ms"] = measured
            self._send(200, result)

    return Handler


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Serve Laya locally, or the Aliyun/Qianwen cloud decision model"
    )
    parser.add_argument("--provider", default=os.environ.get("LAYA_PROVIDER", "local"),
                        choices=["local", "cloud", "both"],
                        help="local, cloud, or both (default: local)")
    parser.add_argument("--model-dir", default=os.environ.get("LAYA_MODEL_DIR", "convaiinnovations/laya-typed-decisions"))
    parser.add_argument("--host", default=os.environ.get("LAYA_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("LAYA_PORT", "8077")))
    parser.add_argument("--threads", type=int, default=int(os.environ.get("LAYA_THREADS", "0")) or None)
    parser.add_argument("--device", default=os.environ.get("LAYA_DEVICE", "cpu"))
    parser.add_argument("--dtype", default=os.environ.get("LAYA_DTYPE", "fp32"))
    parser.add_argument("--batch-size", type=int, default=int(os.environ.get("LAYA_BATCH_SIZE", "1")))
    parser.add_argument("--cloud-api-key", default=os.environ.get("LAYA_CLOUD_API_KEY", ""),
                        help="or set LAYA_CLOUD_API_KEY / ANTHROPIC_AUTH_TOKEN / DASHSCOPE_API_KEY")
    parser.add_argument("--cloud-base-url", default=os.environ.get("LAYA_CLOUD_BASE_URL") or None,
                        help="Token Plan or custom origin (default: Token Plan)")
    parser.add_argument("--cloud-workspace",
                        default=os.environ.get("LAYA_CLOUD_WORKSPACE")
                        or os.environ.get("DASHSCOPE_WORKSPACE", ""),
                        help="Aliyun Model Studio workspace id; builds the regional endpoint")
    parser.add_argument("--cloud-region",
                        default=os.environ.get("LAYA_CLOUD_REGION")
                        or os.environ.get("DASHSCOPE_REGION", DEFAULT_REGION),
                        help="Aliyun region, e.g. cn-beijing (default: %s)" % DEFAULT_REGION)
    parser.add_argument("--cloud-model", default=os.environ.get("LAYA_CLOUD_MODEL", DEFAULT_MODEL),
                        help="cloud model id (default: %s)" % DEFAULT_MODEL)
    parser.add_argument("--cloud-timeout", type=float, default=float(os.environ.get("LAYA_CLOUD_TIMEOUT", "30")))
    args = parser.parse_args(argv)

    engines, default = build_engines(args)
    STATE["engines"] = engines
    STATE["default_provider"] = default
    print("[serve] %s" % json.dumps({
        "provider": default,
        "providers": {name: item.info() for name, item in engines.items()},
    }), flush=True)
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
