"""ONNX export and int8 quantisation for the decision model.

Why this exists: torch's own dynamic quantisation cannot touch this encoder (see RESULTS.md,
iteration 3 鈥?it breaks inside `nn.TransformerEncoderLayer.forward`). ONNX Runtime quantises the
*MatMul weights* of the exported graph, which covers both the encoder and the head, and it runs
them with CPU kernels that are much better tuned than eager torch for single-row inference.

Two steps, both cached next to the checkpoint:

    python -m fastdecide.onnx export  --model-dir <dir> --out <dir>/model.onnx
    python -m fastdecide.onnx quantize --src <dir>/model.onnx --out <dir>/model.int8.onnx
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence

import numpy as np


def export(model_dir: str, out_path: str, *, max_len: int = 1024, head_max_len: int = 192, opset: int = 17) -> str:
    """Export `DecisionModel` with dynamic batch/sequence/marker axes."""
    import torch
    from laya.agent import Agent

    agent = Agent(model_dir, device="cpu")
    model = agent.model.eval()
    # The fused `_transformer_encoder_layer_fwd` kernel has no ONNX symbolic; disabling the fast
    # path makes the head export as plain MatMul/Softmax/Add nodes, which also lets ORT quantise
    # their weights.
    try:
        torch.backends.mha.set_fastpath_enabled(False)
    except Exception:  # pragma: no cover - older/newer torch
        pass
    batch, length, markers = 2, 64, 8
    dummy = (
        torch.zeros(batch, length, dtype=torch.long),
        torch.ones(batch, length, dtype=torch.long),
        torch.zeros(batch, markers, dtype=torch.long),
        torch.ones(batch, markers, dtype=torch.bool),
        torch.zeros(batch, dtype=torch.long),
    )
    dynamic = {
        "input_ids": {0: "batch", 1: "length"},
        "attention_mask": {0: "batch", 1: "length"},
        "marker_pos": {0: "batch", 1: "markers"},
        "marker_mask": {0: "batch", 1: "markers"},
        "qtype": {0: "batch"},
        "logits": {0: "batch", 1: "markers"},
        "act": {0: "batch"},
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with torch.inference_mode():
        torch.onnx.export(
            model,
            dummy,
            out_path,
            input_names=["input_ids", "attention_mask", "marker_pos", "marker_mask", "qtype"],
            output_names=["logits", "act"],
            dynamic_axes=dynamic,
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )
    return out_path


def quantize(src: str, out_path: str) -> str:
    """Dynamic int8 quantisation of the MatMul weights (QDQ-free, weight-only)."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    quantize_dynamic(src, out_path, weight_type=QuantType.QUInt8)
    return out_path


def quantize_static(src: str, out_path: str, samples: list, *, per_channel: bool = True) -> str:
    """Static int8 quantisation with a real calibration pass.

    Dynamic quantisation picks activation scales with no data, which is the worst case for a
    421M encoder whose output is a calibrated distribution. Static quantisation observes the
    activation ranges on in-domain examples first, which is what usually closes most of the
    accuracy gap.

    `samples` is a list of feed dicts (numpy arrays), produced by `calibration_samples()`.
    """
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

    class Reader(CalibrationDataReader):
        def __init__(self, rows: list) -> None:
            self._rows = rows
            self._index = 0

        def get_next(self):
            if self._index >= len(self._rows):
                return None
            row = self._rows[self._index]
            self._index += 1
            return row

        def rewind(self) -> None:
            self._index = 0

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    quantize_static(
        src,
        out_path,
        Reader(samples),
        quant_format=QuantFormat.QDQ,
        per_channel=per_channel,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
    )
    return out_path


def calibration_samples(model_dir: str, data_path: str, *, limit: int = 64, batch_size: int = 8) -> list:
    """Build calibration feed dicts from real benchmark rows (state/questions columns)."""
    from laya.agent import Agent, _fix_tokenizer_config
    from laya.common import QTYPES, build_sequence, collate_items, render_options

    import json as _json

    import pyarrow.parquet as pq

    with open(os.path.join(model_dir, "rl_agent_config.json"), encoding="utf-8") as handle:
        cfg = _json.load(handle)
    _fix_tokenizer_config(model_dir)
    from transformers import AutoTokenizer

    tok_dir = os.path.join(model_dir, "tokenizer")
    tok = AutoTokenizer.from_pretrained(tok_dir if os.path.isdir(tok_dir) else cfg.get("encoder"))
    max_len = int(cfg.get("max_len", 512))
    head_max_len = int(cfg.get("head_max_len", 192))

    table = pq.read_table(data_path)
    feeds: list = []
    groups: list = []
    for index in range(min(limit, table.num_rows)):
        state = _json.loads(table.column("state")[index].as_py())
        questions = _json.loads(table.column("questions")[index].as_py())
        items = []
        for qid, qdef in questions.items():
            q = Agent._to_internal(qdef)
            seq, markers = build_sequence(tok, state, q, max_len, head_max_len)
            if len(markers) != len(render_options(q)):
                continue
            items.append({"ids": seq, "markers": markers, "qtype": QTYPES[q["t"]]})
        if items:
            groups.append(items)
        if len(groups) == batch_size:
            batch = collate_items(groups, tok.pad_token_id)
            feeds.append({
                "input_ids": batch["input_ids"].numpy(),
                "attention_mask": batch["attention_mask"].numpy(),
                "marker_pos": batch["marker_pos"].numpy(),
                "marker_mask": batch["marker_mask"].numpy(),
                "qtype": batch["qtype"].numpy(),
            })
            groups = []
    if groups:
        batch = collate_items(groups, tok.pad_token_id)
        feeds.append({
            "input_ids": batch["input_ids"].numpy(),
            "attention_mask": batch["attention_mask"].numpy(),
            "marker_pos": batch["marker_pos"].numpy(),
            "marker_mask": batch["marker_mask"].numpy(),
            "qtype": batch["qtype"].numpy(),
        })
    return feeds


# --------------------------------------------------------------------------- runtime
class OnnxEngine:
    """Runs the exported graph with ONNX Runtime. No torch model is ever constructed.

    That is the point: the memory win from int8 weights is only real if the fp32 torch module is
    not also resident. Only the tokenizer and the small config are loaded here.
    """

    name = "onnx"

    def __init__(
        self,
        model_dir: str,
        onnx_path: str,
        *,
        threads: Optional[int] = None,
        batch_size: int = 8,
    ) -> None:
        import onnxruntime as ort
        from transformers import AutoTokenizer

        from laya.agent import _fix_tokenizer_config
        from laya.common import QTYPES  # noqa: F401  (documentation of the type ids)

        with open(os.path.join(model_dir, "rl_agent_config.json"), encoding="utf-8") as handle:
            cfg = json.load(handle)
        # The tokenizer lives in `<checkpoint>/tokenizer`, and its config needs the same repair
        # laya applies when it loads a checkpoint.
        _fix_tokenizer_config(model_dir)
        tok_dir = os.path.join(model_dir, "tokenizer")
        self.tok = AutoTokenizer.from_pretrained(tok_dir if os.path.isdir(tok_dir) else cfg.get("encoder"))
        self.cfg = cfg
        self.temperature = list(cfg.get("temperature", [1.0, 1.0, 1.0]))
        self.temperature_by_options = dict(cfg.get("temperature_by_options", {}))
        self.max_len = int(cfg.get("max_len", 512))
        self.head_max_len = int(cfg.get("head_max_len", 192))
        self.batch_size = int(batch_size)
        self.threads = int(threads) if threads else 0

        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if threads:
            options.intra_op_num_threads = int(threads)
            options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(onnx_path, options, providers=["CPUExecutionProvider"])
        self.onnx_path = onnx_path

    # -- shared answer building (mirrors fastdecide.engine.TorchEngine._answers) ------------
    def _answers(self, ids: Sequence[str], questions: Dict[str, Any], logits: np.ndarray, act: np.ndarray, offset: int) -> Dict[str, Any]:
        from laya.agent import Agent
        from laya.common import QTYPES, confidence_from_probs, temp_bucket

        answers: Dict[str, Any] = {}
        for r, qid in enumerate(ids):
            q = Agent._to_internal(questions[qid])
            row = offset + r
            k = len(logits[row])
            qt = QTYPES[q["t"]]
            scale = self.temperature_by_options.get(temp_bucket(qt, k), self.temperature[qt])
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

    def _items_for(self, state: Any, questions: Dict[str, Any], ids: Sequence[str]) -> List[Dict[str, Any]]:
        from laya.agent import Agent
        from laya.common import QTYPES, build_sequence, render_options

        items = []
        for qid in ids:
            q = Agent._to_internal(questions[qid])
            seq, markers = build_sequence(self.tok, state, q, self.max_len, self.head_max_len)
            if len(markers) != len(render_options(q)):
                raise ValueError("question %r options exceed head_max_len=%d" % (qid, self.head_max_len))
            items.append({"ids": seq, "markers": markers, "qtype": QTYPES[q["t"]]})
        return items

    def predict_batch(self, states: Sequence[Any], questions: Dict[str, Any], *, batch_size: Optional[int] = None) -> List[Dict[str, Any]]:
        from laya.common import collate_items

        ids = list(questions.keys())
        if not ids:
            return []
        size = max(1, int(batch_size or self.batch_size))
        results: List[Dict[str, Any]] = []
        for start in range(0, len(states), size):
            chunk = list(states[start:start + size])
            groups = [self._items_for(state, questions, ids) for state in chunk]
            batch = collate_items(groups, self.tok.pad_token_id)
            feeds = {
                "input_ids": batch["input_ids"].numpy(),
                "attention_mask": batch["attention_mask"].numpy(),
                "marker_pos": batch["marker_pos"].numpy(),
                "marker_mask": batch["marker_mask"].numpy(),
                "qtype": batch["qtype"].numpy(),
            }
            logits, act = self.session.run(None, feeds)
            for offset in range(len(chunk)):
                results.append({
                    "model": "laya-rl-agent",
                    "answers": self._answers(ids, questions, logits.astype(np.float32), act.astype(np.float32), offset * len(ids)),
                    "usage": {"input_tokens": int(batch["attention_mask"].sum()), "output_tokens": 0},
                })
        return results

    def predict(self, state: Any, questions: Dict[str, Any]) -> Dict[str, Any]:
        return self.predict_batch([state], questions, batch_size=1)[0]

    def info(self) -> Dict[str, Any]:
        import os as _os

        size = _os.path.getsize(self.onnx_path) / (1024 * 1024)
        return {
            "engine": "onnx",
            "path": self.onnx_path,
            "size_mb": round(size, 1),
            "int8": "int8" in _os.path.basename(self.onnx_path),
            "threads": self.threads,
            "max_len": self.max_len,
            "head_max_len": self.head_max_len,
        }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Export / quantise the decision model for ONNX Runtime")
    sub = parser.add_subparsers(dest="command", required=True)

    p_export = sub.add_parser("export")
    p_export.add_argument("--model-dir", required=True)
    p_export.add_argument("--out", required=True)

    p_quant = sub.add_parser("quantize")
    p_quant.add_argument("--src", required=True)
    p_quant.add_argument("--out", required=True)

    args = parser.parse_args(argv)
    if args.command == "export":
        path = export(args.model_dir, args.out)
        print("exported %s (%.1f MB)" % (path, os.path.getsize(path) / 1e6))
    else:
        path = quantize(args.src, args.out)
        print("quantised %s (%.1f MB)" % (path, os.path.getsize(path) / 1e6))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
