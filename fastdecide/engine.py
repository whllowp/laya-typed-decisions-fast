"""Inference engines: one `predict_batch()` interface, several CPU-first implementations.

The baseline is the upstream `laya.Agent`, which answers one state at a time and batches only the
five questions of that state. Two things here are different on purpose:

* **Cross-state batching.** `predict_batch()` puts several states in one forward pass
  (`collate_items` already takes one group per state), which is where CPU throughput comes from —
  five questions per call leaves the cores idle on a 16-thread box.
* **Deployment knobs.** Thread count, dtype and dynamic int8 quantisation of the linear layers are
  first-class options, because "run on CPU" is a different budget than "run on a T4".

The answer-building code mirrors `Agent.system_one` exactly (same temperature buckets, same
rounding) so a comparison against the baseline measures the optimisation, not a changed formula.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from laya.agent import Agent
from laya.common import QTYPES, build_sequence, collate_items, confidence_from_probs, render_options, temp_bucket


def available_engines() -> List[str]:
    """Engines that can be constructed in this environment."""
    engines = ["torch"]
    try:  # pragma: no cover - optional dependency
        import onnxruntime  # noqa: F401

        engines.append("onnx")
    except ImportError:
        pass
    return engines


class TorchEngine:
    """The upstream torch model, with the knobs a CPU deployment needs.

    Parameters
    ----------
    model_dir:
        A local checkpoint directory or a hub id.
    device:
        ``"cpu"`` or ``"cuda"``; ``None`` picks cuda when it is available.
    threads:
        ``torch.set_num_threads`` for this process. On CPU this is the single most effective
        throughput knob, and the reason CPU utilisation is reported alongside latency.
    dtype:
        ``"fp32"`` (default), ``"bf16"`` or ``"fp16"``. Only applied to the module weights; the
        encoder autocasts on cuda.
    quantize:
        Apply dynamic int8 quantisation to every ``nn.Linear`` (CPU only). Cheaper memory and
        usually faster matmuls, at a small accuracy cost that the benchmark quantifies.
    """

    name = "torch"

    def __init__(
        self,
        model_dir: str,
        *,
        device: Optional[str] = None,
        threads: Optional[int] = None,
        dtype: str = "fp32",
        quantize: bool = False,
    ) -> None:
        if threads:
            torch.set_num_threads(int(threads))
        if quantize and device not in (None, "cpu"):
            raise ValueError("dynamic int8 quantisation is CPU-only; pass device='cpu' or drop quantize")
        self.quantized = bool(quantize)
        self.dtype_name = dtype
        self.agent = Agent(model_dir, device=device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if dtype != "fp32":
            target = {"bf16": torch.bfloat16, "fp16": torch.float16}[dtype]
            self.agent.model.to(target)
            self.agent.dtype = target
        if quantize:
            self.agent.model = torch.ao.quantization.quantize_dynamic(
                self.agent.model, {torch.nn.Linear}, dtype=torch.qint8
            )
        self.agent.model.eval()
        self.cfg = self.agent.cfg
        self.tok = self.agent.tok
        self.max_len = int(self.cfg.get("max_len", 512))
        self.head_max_len = int(self.cfg.get("head_max_len", 192))

    # ------------------------------------------------------------------ helpers
    def _items_for(self, state: Any, questions: Dict[str, Dict[str, Any]], ids: Sequence[str]) -> List[Dict[str, Any]]:
        items = []
        for qid in ids:
            q = Agent._to_internal(questions[qid])
            seq, markers = build_sequence(self.tok, state, q, self.max_len, self.head_max_len)
            if len(markers) != len(render_options(q)):
                raise ValueError("question %r options exceed head_max_len=%d" % (qid, self.head_max_len))
            items.append({"ids": seq, "markers": markers, "qtype": QTYPES[q["t"]]})
        return items

    def _answers(self, ids: Sequence[str], questions: Dict[str, Dict[str, Any]], logits: np.ndarray, act: np.ndarray, offset: int) -> Dict[str, Any]:
        answers: Dict[str, Any] = {}
        for r, qid in enumerate(ids):
            q = Agent._to_internal(questions[qid])
            row = offset + r
            k = len(logits[row])
            qt = QTYPES[q["t"]]
            scale = self.agent.temperature_by_options.get(temp_bucket(qt, k), self.agent.temperature[qt])
            z = logits[row, :k] / max(1e-3, float(scale))
            p = np.exp(z - z.max())
            p = p / p.sum()
            ext = {"act_probability": round(float(act[row, 0]), 4)}
            if q["t"] == "choice":
                keys = list(q["crit"].keys())
                answers[qid] = {
                    "type": "choice",
                    "choice": keys[int(p.argmax())],
                    "probabilities": {key: round(float(value), 4) for key, value in zip(keys, p)},
                    "confidence": round(confidence_from_probs(p, k), 4),
                    "action": ext,
                }
            elif q["t"] == "score":
                answers[qid] = {
                    "type": "score",
                    "score": round(float((np.arange(k) * p).sum()), 4),
                    "legend": {str(i): c for i, c in enumerate(q["crit"])},
                    "probabilities": {str(i): round(float(v), 4) for i, v in enumerate(p)},
                    "confidence": round(confidence_from_probs(p, k), 4),
                    "action": ext,
                }
            else:
                answers[qid] = {
                    "type": "noul",
                    "noul": round(float(p[1]), 4),
                    "confidence": round(max(float(p[1]), 1.0 - float(p[1])), 4),
                    "action": ext,
                }
        return answers

    def _forward(self, batch: Dict[str, Any]) -> Any:
        device = self.agent.device
        use_amp = device.type == "cuda"
        kwargs = dict(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
            marker_pos=batch["marker_pos"].to(device),
            marker_mask=batch["marker_mask"].to(device),
            qtype=batch["qtype"].to(device),
        )
        with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=self.agent.dtype, enabled=use_amp):
            logits, act = self.agent.model(**kwargs)
        return logits.float().cpu().numpy(), torch.softmax(act.float(), -1).cpu().numpy()

    # ------------------------------------------------------------------ API
    def predict_batch(
        self,
        states: Sequence[Any],
        questions: Dict[str, Dict[str, Any]],
        *,
        batch_size: int = 8,
    ) -> List[Dict[str, Any]]:
        """Answer the same question set over several states, ``batch_size`` states per pass."""
        ids = list(questions.keys())
        if not ids:
            return []
        batch_size = max(1, int(batch_size))
        results: List[Dict[str, Any]] = []
        for start in range(0, len(states), batch_size):
            chunk = list(states[start:start + batch_size])
            groups = [self._items_for(state, questions, ids) for state in chunk]
            b = collate_items(groups, self.tok.pad_token_id)
            logits, act = self._forward(b)
            tokens = int(b["attention_mask"].sum())
            for offset in range(len(chunk)):
                results.append({
                    "model": "laya-rl-agent",
                    "answers": self._answers(ids, questions, logits, act, offset * len(ids)),
                    "usage": {"input_tokens": tokens, "output_tokens": 0},
                })
        return results

    def predict(self, state: Any, questions: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        return self.predict_batch([state], questions, batch_size=1)[0]

    # ------------------------------------------------------------------ introspection
    def info(self) -> Dict[str, Any]:
        total = sum(p.numel() for p in self.agent.model.parameters())
        return {
            "engine": "torch",
            "device": str(self.agent.device),
            "dtype": self.dtype_name,
            "quantized": self.quantized,
            "threads": torch.get_num_threads(),
            "parameters": int(total),
            "max_len": self.max_len,
            "head_max_len": self.head_max_len,
        }


def make_engine(model_dir: str, **kwargs: Any) -> TorchEngine:
    """Construct the torch engine (the only engine implemented so far)."""
    return TorchEngine(model_dir, **kwargs)


class Timer:
    """Wall-clock and CPU-time measurement around a block, for the latency/utilisation pair."""

    def __init__(self) -> None:
        self.wall = 0.0
        self.cpu = 0.0
        self.per_call: List[float] = []

    def __enter__(self) -> "Timer":
        self._wall0 = time.perf_counter()
        self._cpu0 = time.process_time()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.wall = time.perf_counter() - self._wall0
        self.cpu = time.process_time() - self._cpu0

    def mark(self) -> None:
        self.per_call.append(time.perf_counter() - self._wall0)
