"""One benchmark run: accuracy, peak memory, CPU utilisation and latency for one configuration.

    python bench/run_bench.py --model-dir D:\\project\\laya\\models\\laya-typed-decisions \\
        --test data/all-test.parquet --device cpu --threads 8 --quantize --batch-size 8

Every optimisation report needs all four numbers: a change that halves latency while doubling
memory, or that improves accuracy by overfitting to one row, is visible here.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastdecide.bench import ResourceSampler, load_rows, parse_row  # noqa: E402
from fastdecide.engine import TorchEngine  # noqa: E402
from fastdecide.metrics import score_decisions  # noqa: E402


def percentile(values: List[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(fraction * (len(ordered) - 1)))))
    return ordered[index]


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark a Laya typed-decisions configuration")
    parser.add_argument("--model-dir", required=True, help="local checkpoint directory or hub id")
    parser.add_argument("--test", required=True, help="parquet test split")
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    parser.add_argument("--threads", type=int, default=None, help="torch intra-op threads")
    parser.add_argument("--dtype", default="fp32", choices=["fp32", "bf16", "fp16"])
    parser.add_argument("--quantize", action="store_true", help="dynamic int8 quantisation (cpu)")
    parser.add_argument("--batch-size", type=int, default=1, help="states per forward pass")
    parser.add_argument("--limit", type=int, default=None, help="use only the first N rows")
    parser.add_argument("--warmup", type=int, default=1, help="rows to run before measuring")
    parser.add_argument("--out", default=None, help="write the result JSON here")
    parser.add_argument("--label", default="", help="name for this configuration in the output")
    parser.add_argument("--engine", default="torch", choices=["torch", "onnx"], help="inference backend")
    parser.add_argument("--onnx", default=None, help="path to the exported .onnx graph (with --engine onnx)")
    args = parser.parse_args(argv)

    rows = [parse_row(row) for row in load_rows(args.test, args.limit)]
    if not rows:
        print("no rows loaded", file=sys.stderr)
        return 2
    print("rows: %d  (%d decisions)" % (len(rows), sum(len(r["questions"]) for r in rows)))

    if args.engine == "onnx":
        if not args.onnx:
            parser.error("--engine onnx needs --onnx <path>")
        from fastdecide.onnx import OnnxEngine

        engine = OnnxEngine(args.model_dir, args.onnx, threads=args.threads or None, batch_size=args.batch_size)
    else:
        engine = TorchEngine(
            args.model_dir,
            device=args.device,
            threads=args.threads,
            dtype=args.dtype,
            quantize=args.quantize,
        )
    info = engine.info()
    print("engine: %s" % json.dumps(info))

    warm = rows[: max(0, args.warmup)]
    if warm:
        engine.predict_batch([r["state"] for r in warm], warm[0]["questions"], batch_size=args.batch_size)

    measured = rows[len(warm):] if warm else rows
    questions = measured[0]["questions"]
    latencies: List[float] = []
    results: List[Dict[str, Any]] = []

    with ResourceSampler() as sampler:
        wall0, cpu0 = time.perf_counter(), time.process_time()
        for start in range(0, len(measured), args.batch_size):
            chunk = measured[start:start + args.batch_size]
            t0 = time.perf_counter()
            outputs = engine.predict_batch([r["state"] for r in chunk], questions, batch_size=args.batch_size)
            elapsed = time.perf_counter() - t0
            per_row = elapsed / max(1, len(chunk))
            latencies.extend([per_row] * len(chunk))
            for row, output in zip(chunk, outputs):
                results.append({"row": row, "output": output})
        wall = time.perf_counter() - wall0
        cpu = time.process_time() - cpu0

    triples = []
    for entry in results:
        row = entry["row"]
        for qid, question in row["questions"].items():
            gold = row["gold"].get(qid, {})
            answer = (entry["output"].get("answers") or {}).get(qid)
            triples.append((question, gold, answer))

    metrics = score_decisions(triples)
    latencies_ms = [value * 1000 for value in latencies]
    n = len(results)
    report = {
        "label": args.label or None,
        "config": {
            "device": args.device,
            "threads": info["threads"],
            "dtype": args.dtype,
            "quantize": args.quantize,
            "batch_size": args.batch_size,
        },
        "engine": info,
        "rows": n,
        "decisions": metrics["decisions"],
        "accuracy": metrics["accuracy"],
        "accuracy_by_type": metrics["accuracy_by_type"],
        "soft_accuracy": metrics["soft_accuracy"],
        "brier": metrics["brier"],
        "ece": metrics["ece"],
        "score_mae": metrics["score_mae"],
        "score_level_accuracy": metrics["score_level_accuracy"],
        "latency_ms": {
            "p50": round(percentile(latencies_ms, 0.50), 1),
            "p95": round(percentile(latencies_ms, 0.95), 1),
            "mean": round(sum(latencies_ms) / len(latencies_ms), 1) if latencies_ms else None,
        },
        "throughput_rows_per_s": round(n / wall, 3) if wall > 0 else None,
        "wall_s": round(wall, 3),
        "cpu_s": round(cpu, 3),
        "cpu_utilization_pct": round(cpu / wall * 100, 1) if wall > 0 else None,
        "memory": sampler.summary(),
    }

    print(json.dumps(report, indent=2))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
        print("wrote %s" % args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
