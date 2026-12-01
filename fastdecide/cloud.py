"""Cloud backend for Qianwen Token Plan's decision model.

The cloud model exposes the same *typed question* contract as the local Laya
runtime, but over ``POST /compatible-mode/v1/systemone``:

    {"state": ..., "model": "decision-model-preview",
     "questions": {"q1": {"type": "choice", "instructions": ..., "criteria": {...}}}}

It returns ``answers`` (choice / probabilities / confidence), a short structured
result with no prose. This client uses only the standard library so a cloud-only
deployment does not need torch or the local checkpoint.

Reference:
https://platform.qianwenai.com/docs/token-plan/best-practices/decision-model
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Sequence

DEFAULT_BASE_URL = "https://token-plan.maas.qianwenaiapi.com"
DEFAULT_MODEL = "decision-model-preview"
SYSTEMONE_PATH = "/compatible-mode/v1/systemone"


class CloudDecisionError(RuntimeError):
    """Cloud request or response failed in a way the caller can report."""

    def __init__(self, message: str, *, status: Optional[int] = None) -> None:
        super().__init__(message)
        self.status = status


class CloudDecisionEngine:
    """Typed-decision engine that delegates to the Qianwen cloud model."""

    name = "cloud"

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
        timeout: float = 30.0,
        endpoint: str = SYSTEMONE_PATH,
    ) -> None:
        if not api_key or not api_key.strip():
            raise ValueError("cloud decision model requires an API key")
        self.api_key = api_key.strip()
        self.base_url = (base_url or DEFAULT_BASE_URL).strip().rstrip("/")
        self.model = (model or DEFAULT_MODEL).strip()
        self.timeout = max(1.0, float(timeout))
        self.endpoint = endpoint if endpoint.startswith("/") else "/" + endpoint

    @property
    def url(self) -> str:
        if self.base_url.endswith("/systemone"):
            return self.base_url
        if self.base_url.endswith("/compatible-mode/v1"):
            return self.base_url + "/systemone"
        if "/compatible-mode/v1/systemone" in self.base_url:
            return self.base_url
        return self.base_url + self.endpoint

    def predict(self, state: Any, questions: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        if state is None or (isinstance(state, str) and not state.strip()):
            raise CloudDecisionError("'state' must not be empty")
        if not questions:
            raise CloudDecisionError("'questions' must not be empty")
        body = self._post({"state": state, "model": self.model, "questions": questions})
        answers = body.get("answers")
        if not isinstance(answers, dict) and isinstance(body.get("data"), dict):
            answers = body["data"].get("answers")
        if not isinstance(answers, dict) or not answers:
            raise CloudDecisionError("cloud response did not contain a non-empty 'answers' object")
        return {
            "model": body.get("model") or self.model,
            "provider": "cloud",
            "answers": self._with_types(answers, questions),
            "usage": body.get("usage") if isinstance(body.get("usage"), dict) else {},
        }

    @staticmethod
    def _with_types(
        answers: Dict[str, Any],
        questions: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Keep the local answer contract by filling ``type`` from each question.

        The cloud API documents ``choice``/``probabilities``/``confidence`` but
        does not require it to echo the question type. The local engines always
        include ``type``; adding it when absent lets metrics and callers switch
        providers without branching on the backend.
        """
        normalized: Dict[str, Any] = {}
        for qid, answer in answers.items():
            if not isinstance(answer, dict):
                normalized[qid] = answer
                continue
            item = dict(answer)
            question = questions.get(qid) if isinstance(questions, dict) else None
            if isinstance(question, dict) and "type" not in item:
                qtype = str(question.get("type") or question.get("t") or "").lower()
                if qtype in ("choice", "score", "noul"):
                    item["type"] = qtype
            normalized[qid] = item
        return normalized


    def predict_batch(
        self,
        states: Sequence[Any],
        questions: Dict[str, Dict[str, Any]],
        *,
        batch_size: int = 8,
    ) -> List[Dict[str, Any]]:
        # The cloud endpoint evaluates one state per request. Keep the same
        # return shape as the local engines so callers can switch providers.
        return [self.predict(state, questions) for state in states]

    def info(self) -> Dict[str, Any]:
        return {
            "engine": "cloud",
            "provider": "cloud",
            "model": self.model,
            "base_url": self.base_url,
            "endpoint": self.endpoint,
            "timeout_s": self.timeout,
        }

    def _post(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            self.url,
            data=data,
            method="POST",
            headers={
                "Authorization": "Bearer " + self.api_key,
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "laya-typed-decisions-fast/cloud",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            detail = self._error_detail(exc)
            raise CloudDecisionError(
                "cloud decision model HTTP %s: %s" % (exc.code, detail),
                status=exc.code,
            ) from exc
        except urllib.error.URLError as exc:
            raise CloudDecisionError(
                "cloud decision model is unreachable: %s" % (exc.reason,)
            ) from exc
        except TimeoutError as exc:
            raise CloudDecisionError(
                "cloud decision model timed out after %ss" % self.timeout
            ) from exc
        try:
            parsed = json.loads(raw)
        except ValueError as exc:
            raise CloudDecisionError("cloud response was not valid JSON") from exc
        if not isinstance(parsed, dict):
            raise CloudDecisionError("cloud response must be a JSON object")
        return parsed

    @staticmethod
    def _error_detail(exc: urllib.error.HTTPError) -> str:
        try:
            raw = exc.read().decode("utf-8", errors="replace")
        except Exception:  # noqa: BLE001 - best-effort error body
            return exc.reason or "request failed"
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                if isinstance(parsed.get("detail"), str):
                    return parsed["detail"][:500]
                error = parsed.get("error")
                if isinstance(error, dict) and isinstance(error.get("message"), str):
                    return error["message"][:500]
                if isinstance(parsed.get("message"), str):
                    return parsed["message"][:500]
        except ValueError:
            pass
        return raw[:500] or (exc.reason or "request failed")
