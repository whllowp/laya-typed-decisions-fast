"""Cloud backend for the Qianwen / Aliyun Model Studio decision model.

The cloud model exposes the same *typed question* contract as the local Laya
runtime, but over ``POST /compatible-mode/v1/systemone``:

    {"state": ..., "model": "decision-model",
     "questions": {"q1": {"type": "choice", "instructions": ..., "criteria": {...}}}}

It returns ``answers`` (choice / probabilities / confidence), a short structured
result with no prose. This client uses only the standard library so a cloud-only
deployment does not need torch or the local checkpoint.

Two endpoint families are supported:

* Aliyun Model Studio (workspace-specific)::

      https://{WorkspaceId}.{region}.maas.aliyuncs.com/compatible-mode/v1/systemone

  Pass ``workspace=...`` and optionally ``region=...``.

* Token Plan / a custom compatible endpoint: pass ``base_url=...``.

References:
https://help.aliyun.com/zh/model-studio/decision-model-api
https://platform.qianwenai.com/docs/token-plan/best-practices/decision-model
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Sequence

DEFAULT_BASE_URL = "https://token-plan.maas.qianwenaiapi.com"
DEFAULT_REGION = "cn-beijing"
DEFAULT_MODEL = "decision-model"
SYSTEMONE_PATH = "/compatible-mode/v1/systemone"
ALIYUN_ENDPOINT_TEMPLATE = "https://{workspace}.{region}.maas.aliyuncs.com"

MAX_QUESTIONS = 16
MAX_IMAGES = 16
MAX_OPTIONS = 255


class CloudDecisionError(RuntimeError):
    """Cloud request or response failed in a way the caller can report."""

    def __init__(self, message: str, *, status: Optional[int] = None) -> None:
        super().__init__(message)
        self.status = status


class CloudDecisionEngine:
    """Typed-decision engine that delegates to the cloud decision model."""

    name = "cloud"

    def __init__(
        self,
        *,
        api_key: str,
        base_url: Optional[str] = None,
        model: str = DEFAULT_MODEL,
        timeout: float = 30.0,
        endpoint: str = SYSTEMONE_PATH,
        workspace: Optional[str] = None,
        region: str = DEFAULT_REGION,
    ) -> None:
        if not api_key or not api_key.strip():
            raise ValueError("cloud decision model requires an API key")
        workspace = (workspace or "").strip() or None
        base_url = (base_url or "").strip() or None
        if workspace and base_url:
            raise ValueError("pass either base_url or workspace, not both")
        self.api_key = api_key.strip()
        self.workspace = workspace
        self.region = (region or DEFAULT_REGION).strip() or DEFAULT_REGION
        if self.workspace:
            if "/" in self.workspace or "://" in self.workspace:
                raise ValueError("workspace must be a workspace id, not a URL")
            self.base_url = ALIYUN_ENDPOINT_TEMPLATE.format(
                workspace=self.workspace, region=self.region
            )
        else:
            self.base_url = (base_url or DEFAULT_BASE_URL).rstrip("/")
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

    def predict(
        self,
        state: Any,
        questions: Dict[str, Dict[str, Any]],
        *,
        image: Optional[Dict[str, Any]] = None,
        images: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        self._validate_request(state, questions, image, images)
        payload: Dict[str, Any] = {
            "state": state,
            "model": self.model,
            "questions": questions,
        }
        if image is not None:
            payload["image"] = image
        if images is not None:
            payload["images"] = list(images)
        body = self._post(payload)
        answers = body.get("answers")
        if not isinstance(answers, dict) and isinstance(body.get("data"), dict):
            answers = body["data"].get("answers")
        if not isinstance(answers, dict) or not answers:
            raise CloudDecisionError("cloud response did not contain a non-empty 'answers' object")
        result: Dict[str, Any] = {
            "model": body.get("model") or self.model,
            "provider": "cloud",
            "answers": self._with_types(answers, questions),
            "usage": body.get("usage") if isinstance(body.get("usage"), dict) else {},
        }
        request_id = body.get("request_id")
        if isinstance(request_id, str) and request_id.strip():
            result["request_id"] = request_id
        latency = body.get("latency_ms")
        if isinstance(latency, (int, float)) and not isinstance(latency, bool):
            result["latency_ms"] = float(latency)
        return result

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

    @classmethod
    def _validate_request(
        cls,
        state: Any,
        questions: Any,
        image: Optional[Dict[str, Any]],
        images: Optional[Sequence[Dict[str, Any]]],
    ) -> None:
        if state is None or (isinstance(state, str) and not state.strip()):
            raise CloudDecisionError("'state' must not be empty", status=400)
        if isinstance(state, (list, dict)) and not state:
            raise CloudDecisionError("'state' must not be empty", status=400)
        if not isinstance(questions, dict) or not questions:
            raise CloudDecisionError("'questions' must be a non-empty object", status=400)
        if len(questions) > MAX_QUESTIONS:
            raise CloudDecisionError(
                "at most %d questions are allowed per request" % MAX_QUESTIONS,
                status=400,
            )
        for question in questions.values():
            if not isinstance(question, dict):
                raise CloudDecisionError("each question must be an object", status=400)
            qtype = str(question.get("type") or question.get("t") or "").strip().lower()
            if qtype not in ("choice", "score", "noul"):
                raise CloudDecisionError(
                    "question type must be choice, score, or noul", status=400
                )
            criteria = question.get("criteria")
            if criteria is None:
                continue
            if qtype == "choice":
                if not isinstance(criteria, dict) or not 1 <= len(criteria) <= MAX_OPTIONS:
                    raise CloudDecisionError(
                        "choice criteria must be an object with 1-%d options" % MAX_OPTIONS,
                        status=400,
                    )
            elif qtype == "score":
                if not isinstance(criteria, (list, tuple)) or not 2 <= len(criteria) <= MAX_OPTIONS:
                    raise CloudDecisionError(
                        "score criteria must be an array with 2-%d levels" % MAX_OPTIONS,
                        status=400,
                    )
        cls._validate_media(image, images)

    @staticmethod
    def _validate_media(
        image: Optional[Dict[str, Any]],
        images: Optional[Sequence[Dict[str, Any]]],
    ) -> None:
        if image is not None and images is not None:
            raise CloudDecisionError("pass either image or images, not both", status=400)
        selected: Any = image if image is not None else images
        if selected is None:
            return
        if image is not None:
            CloudDecisionEngine._validate_image(image)
            return
        if not isinstance(images, (list, tuple)) or not images:
            raise CloudDecisionError("'images' must be a non-empty array", status=400)
        if len(images) > MAX_IMAGES:
            raise CloudDecisionError(
                "at most %d images are allowed per request" % MAX_IMAGES,
                status=400,
            )
        for item in images:
            CloudDecisionEngine._validate_image(item)

    @staticmethod
    def _validate_image(item: Any) -> None:
        if not isinstance(item, dict):
            raise CloudDecisionError("each image must be an object with a 'url'", status=400)
        url = item.get("url")
        if not isinstance(url, str) or not url.strip():
            raise CloudDecisionError("image 'url' must be a non-empty string", status=400)

    def predict_batch(
        self,
        states: Sequence[Any],
        questions: Dict[str, Dict[str, Any]],
        *,
        batch_size: int = 8,
        image: Optional[Dict[str, Any]] = None,
        images: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        # The cloud endpoint evaluates one state per request. Keep the same
        # return shape as the local engines so callers can switch providers.
        return [
            self.predict(state, questions, image=image, images=images)
            for state in states
        ]

    def info(self) -> Dict[str, Any]:
        info: Dict[str, Any] = {
            "engine": "cloud",
            "provider": "cloud",
            "model": self.model,
            "base_url": self.base_url,
            "endpoint": self.endpoint,
            "url": self.url,
            "timeout_s": self.timeout,
        }
        if self.workspace:
            info["workspace"] = self.workspace
            info["region"] = self.region
        return info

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
