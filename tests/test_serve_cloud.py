"""Server-level tests for cloud-only operation and provider routing."""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import threading
import types
import urllib.error
import urllib.request
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

from fastdecide.cloud import DEFAULT_MODEL, CloudDecisionEngine

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("laya_serve", ROOT / "deploy" / "serve.py")
serve = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(serve)


@contextmanager
def fake_cloud(captured: Optional[Dict[str, Any]] = None) -> Iterator[str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args: Any) -> None:
            pass

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("content-length", "0"))
            body = json.loads(self.rfile.read(length) or b"{}")
            if captured is not None:
                captured.setdefault("requests", []).append(body)
            payload = json.dumps({
                "model": DEFAULT_MODEL,
                "request_id": "req-server-1",
                "latency_ms": 9.5,
                "answers": {
                    "q1": {
                        "choice": "pass",
                        "probabilities": {"pass": 0.93, "spam": 0.07},
                        "confidence": 0.93,
                    }
                },
                "usage": {"input_tokens": 12, "output_tokens": 0},
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    upstream.daemon_threads = True
    thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    thread.start()
    try:
        yield "http://127.0.0.1:%d" % upstream.server_address[1]
    finally:
        upstream.shutdown()
        upstream.server_close()
        thread.join(timeout=2)


@contextmanager
def cloud_server(api_key: str, upstream_url: str) -> Iterator[str]:
    args = argparse.Namespace(
        provider="cloud",
        model_dir="unused",
        device="cpu",
        threads=None,
        dtype="fp32",
        cloud_api_key=api_key,
        cloud_base_url=upstream_url,
        cloud_model=DEFAULT_MODEL,
        cloud_timeout=5.0,
    )
    engines, default = serve.build_engines(args)
    previous = dict(serve.STATE)
    serve.STATE["engines"] = engines
    serve.STATE["default_provider"] = default
    server = ThreadingHTTPServer(("127.0.0.1", 0), serve.make_handler())
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield "http://127.0.0.1:%d" % server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        serve.STATE.clear()
        serve.STATE.update(previous)


def _post(url: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=data, method="POST",
                                     headers={"content-type": "application/json"})
    with urllib.request.urlopen(request, timeout=5) as response:
        return json.loads(response.read())


def test_cloud_only_server_answers_without_torch() -> None:
    with fake_cloud() as upstream, cloud_server("sk-test", upstream) as base:
        result = _post(base + "/decide", {
            "state": {"comment": "thanks, fixed it"},
            "questions": {"q1": {"type": "choice", "instructions": "spam?",
                                 "criteria": {"pass": "normal", "spam": "ads"}}},
        })
        assert result["provider"] == "cloud"
        assert result["answers"]["q1"]["choice"] == "pass"
        assert result["request_id"] == "req-server-1"
        assert result["latency_ms"] == 9.5
        assert "server_latency_ms" in result

        # The cloud-shaped path is an alias, so clients can point at either.
        alias = _post(base + "/compatible-mode/v1/systemone", {
            "state": {"comment": "buy now"},
            "questions": {"q1": {"type": "choice", "instructions": "spam?"}},
        })
        assert alias["answers"]["q1"]["confidence"] == 0.93
        assert alias["answers"]["q1"]["type"] == "choice"


def test_cloud_image_input_is_forwarded_from_the_http_request() -> None:
    captured: Dict[str, Any] = {}
    with fake_cloud(captured) as upstream, cloud_server("sk-test", upstream) as base:
        result = _post(base + "/decide", {
            "state": {"ticket": "receipt attached"},
            "questions": {"q1": {"type": "choice", "instructions": "spam?",
                                 "criteria": {"pass": "normal", "spam": "ads"}}},
            "image": {"url": "https://example.com/receipt.png"},
        })
        assert result["answers"]["q1"]["choice"] == "pass"
    assert captured["requests"][0]["image"] == {
        "url": "https://example.com/receipt.png"
    }


def test_health_lists_cloud_as_the_only_provider() -> None:
    with fake_cloud() as upstream, cloud_server("sk-test", upstream) as base:
        with urllib.request.urlopen(base + "/health", timeout=5) as response:
            health = json.loads(response.read())
        assert health["provider"] == "cloud"
        assert set(health["providers"]) == {"cloud"}
        assert health["providers"]["cloud"]["model"] == DEFAULT_MODEL
        assert "sk-test" not in json.dumps(health)


def test_disabled_provider_returns_400_with_available_list() -> None:
    with fake_cloud() as upstream, cloud_server("sk-test", upstream) as base:
        request = urllib.request.Request(
            base + "/decide",
            data=json.dumps({
                "provider": "local",
                "state": {"x": 1},
                "questions": {"q": {"type": "noul", "instructions": "?"}},
            }).encode("utf-8"),
            method="POST",
            headers={"content-type": "application/json"},
        )
        try:
            urllib.request.urlopen(request, timeout=5)
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
            detail = json.loads(exc.read())["detail"]
            assert "not enabled" in detail
            assert "cloud" in detail
        else:  # pragma: no cover - the assertion above is the contract
            raise AssertionError("expected 400 for a disabled provider")


def test_both_registers_local_and_cloud_and_defaults_to_local(monkeypatch) -> None:
    class FakeLocal:
        def __init__(self, model_dir: str, **kwargs: Any) -> None:
            self.model_dir = model_dir
            self.kwargs = kwargs

        def info(self) -> Dict[str, Any]:
            return {"engine": "fake-local", "model_dir": self.model_dir}

    engine_module = types.ModuleType("fastdecide.engine")
    engine_module.TorchEngine = FakeLocal  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fastdecide.engine", engine_module)

    args = argparse.Namespace(
        provider="both",
        model_dir="unused",
        device="cpu",
        threads=None,
        dtype="fp32",
        cloud_api_key="sk-test",
        cloud_base_url="https://example.invalid",
        cloud_model=DEFAULT_MODEL,
        cloud_timeout=5.0,
    )
    engines, default = serve.build_engines(args)
    assert set(engines) == {"local", "cloud"}
    assert default == "local"
    assert engines["local"].model_dir == "unused"
    assert engines["cloud"].info()["provider"] == "cloud"


def test_cloud_shaped_alias_prefers_cloud_when_both_enabled() -> None:
    class FakeLocal:
        def info(self) -> Dict[str, Any]:
            return {"engine": "fake-local"}

        def predict(self, state: Any, questions: Any) -> Dict[str, Any]:
            return {"answers": {"q1": {"type": "choice", "choice": "local"}}}

    with fake_cloud() as upstream:
        previous = dict(serve.STATE)
        serve.STATE["engines"] = {
            "local": FakeLocal(),
            "cloud": CloudDecisionEngine(api_key="sk-test", base_url=upstream),
        }
        serve.STATE["default_provider"] = "local"
        server = ThreadingHTTPServer(("127.0.0.1", 0), serve.make_handler())
        server.daemon_threads = True
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = "http://127.0.0.1:%d" % server.server_address[1]
        try:
            alias = _post(base + "/compatible-mode/v1/systemone", {
                "state": {"comment": "buy now"},
                "questions": {"q1": {"type": "choice", "instructions": "spam?"}},
            })
            assert alias["provider"] == "cloud"
            assert alias["answers"]["q1"]["choice"] == "pass"

            explicit = _post(base + "/decide", {
                "provider": "local",
                "state": {"comment": "local please"},
                "questions": {"q1": {"type": "choice", "instructions": "spam?"}},
            })
            assert explicit["provider"] == "local"
            assert explicit["answers"]["q1"]["choice"] == "local"
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            serve.STATE.clear()
            serve.STATE.update(previous)


