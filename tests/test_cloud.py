"""Tests for the Qianwen cloud decision-model adapter.

The real cloud endpoint is never contacted: a local HTTP server records the
request and returns a decision-model-shaped response. This keeps the tests
deterministic and makes the auth/payload contract explicit.
"""
from __future__ import annotations

import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Iterator, List

import pytest

from fastdecide.cloud import (
    DEFAULT_MODEL,
    SYSTEMONE_PATH,
    CloudDecisionEngine,
    CloudDecisionError,
)


@contextmanager
def fake_cloud(response_body: Dict[str, Any], status: int = 200) -> Iterator[Dict[str, Any]]:
    captured: Dict[str, Any] = {"requests": []}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args: Any) -> None:
            pass

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("content-length", "0"))
            raw = self.rfile.read(length)
            captured["requests"].append(
                {
                    "path": self.path,
                    "authorization": self.headers.get("authorization"),
                    "content_type": self.headers.get("content-type"),
                    "body": json.loads(raw),
                }
            )
            payload = json.dumps(response_body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    captured["base_url"] = "http://127.0.0.1:%d" % server.server_address[1]
    try:
        yield captured
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_predict_sends_typed_question_payload_and_normalises_response() -> None:
    response = {
        "model": DEFAULT_MODEL,
        "answers": {
            "disposition": {
                "type": "choice",
                "choice": "billing",
                "probabilities": {"billing": 0.92, "technical": 0.08},
                "confidence": 0.92,
            }
        },
        "usage": {"input_tokens": 42, "output_tokens": 0},
    }
    with fake_cloud(response) as captured:
        engine = CloudDecisionEngine(api_key="sk-sp-test", base_url=captured["base_url"])
        result = engine.predict(
            {"ticket": "We were billed twice"},
            {"disposition": {"type": "choice", "instructions": "Which team?",
                             "criteria": {"billing": "invoices", "technical": "bugs"}}},
        )

    assert captured["requests"][0]["path"] == SYSTEMONE_PATH
    assert captured["requests"][0]["authorization"] == "Bearer sk-sp-test"
    assert captured["requests"][0]["content_type"] == "application/json"
    assert captured["requests"][0]["body"]["model"] == DEFAULT_MODEL
    assert captured["requests"][0]["body"]["state"]["ticket"] == "We were billed twice"
    assert result["provider"] == "cloud"
    assert result["answers"]["disposition"]["choice"] == "billing"
    assert result["usage"]["input_tokens"] == 42


def test_predict_batch_keeps_one_cloud_request_per_state() -> None:
    response = {"model": DEFAULT_MODEL, "answers": {"q1": {"choice": "a", "confidence": 1.0}}}
    with fake_cloud(response) as captured:
        engine = CloudDecisionEngine(api_key="key", base_url=captured["base_url"])
        batch = engine.predict_batch(
            [{"id": 1}, {"id": 2}],
            {"q1": {"type": "choice", "instructions": "pick", "criteria": {"a": "A", "b": "B"}}},
        )

    assert len(batch) == 2
    assert len(captured["requests"]) == 2
    assert [request["body"]["state"]["id"] for request in captured["requests"]] == [1, 2]


def test_http_error_is_reported_with_status_and_detail() -> None:
    with fake_cloud({"detail": "invalid api key"}, status=401) as captured:
        engine = CloudDecisionEngine(api_key="bad", base_url=captured["base_url"])
        with pytest.raises(CloudDecisionError) as raised:
            engine.predict({"id": 1}, {"q": {"type": "noul", "instructions": "?"}})

    assert raised.value.status == 401
    assert "invalid api key" in str(raised.value)


def test_missing_answers_is_rejected() -> None:
    with fake_cloud({"model": DEFAULT_MODEL, "data": {}}, status=200) as captured:
        engine = CloudDecisionEngine(api_key="key", base_url=captured["base_url"])
        with pytest.raises(CloudDecisionError, match="answers"):
            engine.predict({"id": 1}, {"q": {"type": "noul", "instructions": "?"}})


def test_info_never_exposes_the_api_key() -> None:
    engine = CloudDecisionEngine(api_key="sk-secret", base_url="https://example.invalid")
    info = engine.info()
    assert info["provider"] == "cloud"
    assert info["model"] == DEFAULT_MODEL
    assert "sk-secret" not in json.dumps(info)


def test_api_key_is_required() -> None:
    with pytest.raises(ValueError, match="API key"):
        CloudDecisionEngine(api_key="  ")


def test_base_url_forms_resolve_to_one_systemone_endpoint() -> None:
    expected = "https://token-plan.example/compatible-mode/v1/systemone"
    for base in (
        "https://token-plan.example",
        "https://token-plan.example/",
        "https://token-plan.example/compatible-mode/v1",
        "https://token-plan.example/compatible-mode/v1/systemone",
    ):
        assert CloudDecisionEngine(api_key="key", base_url=base).url == expected


def test_stable_model_is_the_default() -> None:
    assert DEFAULT_MODEL == "decision-model"
    engine = CloudDecisionEngine(api_key="key", base_url="https://example.invalid")
    assert engine.model == "decision-model"


def test_workspace_builds_the_aliyun_regional_endpoint() -> None:
    engine = CloudDecisionEngine(
        api_key="sk-secret",
        workspace="ws-demo",
        region="ap-southeast-1",
    )
    assert engine.url == (
        "https://ws-demo.ap-southeast-1.maas.aliyuncs.com"
        "/compatible-mode/v1/systemone"
    )
    info = engine.info()
    assert info["workspace"] == "ws-demo"
    assert info["region"] == "ap-southeast-1"
    assert "sk-secret" not in json.dumps(info)


def test_workspace_and_base_url_are_mutually_exclusive() -> None:
    with pytest.raises(ValueError, match="either base_url or workspace"):
        CloudDecisionEngine(
            api_key="key",
            base_url="https://example.invalid",
            workspace="ws-demo",
        )


def test_image_is_forwarded_and_cloud_metadata_is_preserved() -> None:
    response = {
        "model": DEFAULT_MODEL,
        "request_id": "req-123",
        "latency_ms": 12.5,
        "answers": {"q1": {"type": "choice", "choice": "a"}},
        "usage": {"input_tokens": 7},
    }
    with fake_cloud(response) as captured:
        engine = CloudDecisionEngine(api_key="key", base_url=captured["base_url"])
        result = engine.predict(
            {"ticket": "receipt"},
            {"q1": {"type": "choice", "instructions": "pick",
                    "criteria": {"a": "A", "b": "B"}}},
            image={"url": "https://example.com/receipt.png"},
        )

    assert captured["requests"][0]["body"]["image"] == {
        "url": "https://example.com/receipt.png"
    }
    assert result["request_id"] == "req-123"
    assert result["latency_ms"] == 12.5


def test_images_array_is_forwarded_and_limits_are_validated() -> None:
    response = {"model": DEFAULT_MODEL, "answers": {"q1": {"choice": "a"}}}
    with fake_cloud(response) as captured:
        engine = CloudDecisionEngine(api_key="key", base_url=captured["base_url"])
        result = engine.predict(
            {"id": 1},
            {"q1": {"type": "choice", "instructions": "pick"}},
            images=[{"url": "data:image/png;base64,AAAA"}],
        )
    assert captured["requests"][0]["body"]["images"] == [
        {"url": "data:image/png;base64,AAAA"}
    ]
    assert result["answers"]["q1"]["type"] == "choice"

    engine = CloudDecisionEngine(api_key="key", base_url="https://example.invalid")
    with pytest.raises(CloudDecisionError, match="either image or images") as raised:
        engine.predict(
            {"id": 1},
            {"q1": {"type": "noul", "instructions": "?"}},
            image={"url": "https://example.com/a.png"},
            images=[{"url": "https://example.com/b.png"}],
        )
    assert raised.value.status == 400

    with pytest.raises(CloudDecisionError, match="at most 16 images") as raised:
        engine.predict(
            {"id": 1},
            {"q1": {"type": "noul", "instructions": "?"}},
            images=[{"url": "https://example.com/%d.png" % i} for i in range(17)],
        )
    assert raised.value.status == 400


def test_request_limits_are_rejected_before_network_io() -> None:
    engine = CloudDecisionEngine(api_key="key", base_url="https://example.invalid")
    questions = {
        "q%d" % i: {"type": "noul", "instructions": "?"}
        for i in range(17)
    }
    with pytest.raises(CloudDecisionError, match="at most 16 questions") as raised:
        engine.predict({"id": 1}, questions)
    assert raised.value.status == 400

    with pytest.raises(CloudDecisionError, match="choice criteria") as raised:
        engine.predict(
            {"id": 1},
            {"q": {"type": "choice", "instructions": "pick", "criteria": {}}},
        )
    assert raised.value.status == 400

