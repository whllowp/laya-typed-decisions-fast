"""Simplified fine-tuning: one command from a dataset to a servable checkpoint.

    python finetune/train.py --model-dir D:\\models\\laya-typed-decisions \\
        --data data/all-train.parquet --freeze-encoder --epochs 2 --limit 400 \\
        --out models\\laya-ft-v1 --eval-test data/all-test.parquet --eval-limit 40

What makes this "simplified":

* **One loss.** Cross-entropy against the gold distribution (soft labels), computed on the same
  marker layout the model already uses at inference. No RL loop, no reward shaping.
* **Head-only by default.** `--freeze-encoder` trains ~18 M parameters instead of 421 M, which
  makes a CPU fine-tune feasible (minutes per epoch on a few hundred items) and makes the result
  comparable to the baseline: only the decision head moved.
* **Self-verifying.** The script finishes by loading the saved checkpoint through the same engine
  the server uses and reporting accuracy on a held-out split, before and after.

The output directory is a normal Laya checkpoint: the encoder, tokenizer and config are copied
from the source, and `rl_agent_config.json` gets `fine_tuned: true` plus the training summary.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from laya.agent import Agent  # noqa: E402
from laya.common import QTYPES, build_sequence, collate_items, render_options  # noqa: E402

NOUL_KEYS = ["false", "true"]


# --------------------------------------------------------------------------- data
def label_index(question_type: str, crit: Any, label: str) -> Optional[int]:
    """Map a gold label onto the marker index it belongs to."""
    if question_type == "choice":
        keys = list(crit.keys()) if isinstance(crit, dict) else list(crit)
        return keys.index(label) if label in keys else None
    if question_type == "score":
        try:
            return int(label)
        except (TypeError, ValueError):
            return None
    return 1 if str(label).lower() in ("true", "1", "yes") else 0


def target_vector(question: Dict[str, Any], gold: Dict[str, Any], k: int) -> Optional[np.ndarray]:
    """Soft target distribution over the k markers, aligned with the model's option order."""
    qtype = question.get("t") or question.get("type")
    crit = question.get("crit", question.get("criteria"))
    vector = np.zeros(k, dtype=np.float32)
    probabilities = gold.get("probabilities") or {}
    used = False
    if probabilities:
        for label, value in probabilities.items():
            index = label_index(qtype, crit, str(label))
            if index is not None and 0 <= index < k:
                vector[index] += float(value)
                used = True
    if not used:
        index = label_index(qtype, crit, str(gold.get("label")))
        if index is None or not (0 <= index < k):
            return None
        vector[index] = 1.0
    total = vector.sum()
    return vector / total if total > 0 else None


def rows_from_parquet(path: str, limit: Optional[int]) -> List[Dict[str, Any]]:
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    rows = []
    for index in range(table.num_rows):
        if limit is not None and index >= limit:
            break
        rows.append({
            "state": json.loads(table.column("state")[index].as_py()),
            "questions": json.loads(table.column("questions")[index].as_py()),
            "gold": json.loads(table.column("gold")[index].as_py()),
        })
    return rows


def rows_from_feedback(path: str, limit: Optional[int]) -> List[Dict[str, Any]]:
    """Feedback JSONL: corrections are hard labels, so the gold distribution is one-hot."""
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            corrections = record.get("corrections") or {}
            answers = record.get("answers") or {}
            if not corrections or not record.get("state"):
                continue
            gold = {}
            for qid, value in corrections.items():
                question = (record.get("questions") or {}).get(qid) or {}
                qtype = str(answers.get(qid, {}).get("type") or question.get("type") or "")
                gold[qid] = {"label": value, "type": qtype}
            rows.append({"state": record["state"], "questions": record["questions"], "gold": gold})
            if limit is not None and len(rows) >= limit:
                break
    return rows


def build_items(tok: Any, rows: List[Dict[str, Any]], max_len: int, head_max_len: int) -> Tuple[List[Dict[str, Any]], List[np.ndarray], int]:
    items: List[Dict[str, Any]] = []
    targets: List[np.ndarray] = []
    skipped = 0
    for row in rows:
        state = row["state"]
        for qid, qdef in (row.get("questions") or {}).items():
            gold = (row.get("gold") or {}).get(qid)
            if not gold:
                skipped += 1
                continue
            try:
                question = Agent._to_internal(qdef)
            except Exception:
                skipped += 1
                continue
            try:
                seq, markers = build_sequence(tok, state, question, max_len, head_max_len)
            except Exception:
                skipped += 1
                continue
            k = len(markers)
            if k != len(render_options(question)) or k < 2:
                skipped += 1
                continue
            target = target_vector(question, gold, k)
            if target is None:
                skipped += 1
                continue
            items.append({"ids": seq, "markers": markers, "qtype": QTYPES[question["t"]]})
            targets.append(target)
    return items, targets, skipped


# --------------------------------------------------------------------------- training
def trainable(agent: Agent, freeze_encoder: bool) -> List[torch.nn.Parameter]:
    model = agent.model
    if not freeze_encoder:
        return [p for p in model.parameters() if p.requires_grad]
    params = []
    for name in ("head", "scorer", "type_emb", "act_head"):
        module = getattr(model, name, None)
        if module is not None:
            params.extend(list(module.parameters()))
    return params


def evaluate(engine: Any, rows: List[Dict[str, Any]], metrics_fn: Any) -> Dict[str, Any]:
    triples = []
    for start in range(0, len(rows), 8):
        chunk = rows[start:start + 8]
        outputs = engine.predict_batch([r["state"] for r in chunk], chunk[0]["questions"], batch_size=8)
        for row, output in zip(chunk, outputs):
            for qid, question in row["questions"].items():
                triples.append((question, row["gold"].get(qid, {}), (output.get("answers") or {}).get(qid)))
    return metrics_fn(triples)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Fine-tune a Laya typed-decisions checkpoint")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--data", required=True, help="parquet train split or feedback JSONL")
    parser.add_argument("--out", required=True, help="output checkpoint directory")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--limit", type=int, default=None, help="cap the number of rows used")
    parser.add_argument("--max-len", type=int, default=None, help="override the checkpoint context")
    parser.add_argument("--freeze-encoder", dest="freeze", action="store_true", default=True)
    parser.add_argument("--no-freeze-encoder", dest="freeze", action="store_false")
    parser.add_argument("--eval-test", default=None, help="parquet test split for a held-out delta")
    parser.add_argument("--eval-limit", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    data_path = args.data
    rows = (rows_from_feedback if data_path.endswith(".jsonl") else rows_from_parquet)(data_path, args.limit)
    if not rows:
        print("no usable rows in %s" % data_path, file=sys.stderr)
        return 2

    agent = Agent(args.model_dir, device=args.device)
    max_len = int(args.max_len or agent.cfg.get("max_len", 512))
    head_max_len = int(agent.cfg.get("head_max_len", 192))
    items, targets, skipped = build_items(agent.tok, rows, max_len, head_max_len)
    print("rows=%d items=%d skipped=%d max_len=%d" % (len(rows), len(items), skipped, max_len))
    if len(items) < 8:
        print("not enough usable items to train", file=sys.stderr)
        return 2

    params = trainable(agent, args.freeze)
    n_trainable = sum(p.numel() for p in params)
    print("trainable parameters: %d (%.1f%% of the model)" % (
        n_trainable, 100.0 * n_trainable / max(1, sum(p.numel() for p in agent.model.parameters()))))

    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    model = agent.model
    model.train()

    pad_id = agent.tok.pad_token_id
    order = list(range(len(items)))
    started = time.time()
    for epoch in range(args.epochs):
        random.shuffle(order)
        total_loss = 0.0
        batches = 0
        for start in range(0, len(order), args.batch_size):
            batch_indices = order[start:start + args.batch_size]
            batch_items = [items[i] for i in batch_indices]
            # k differs per question (noul=2, choice/score=3+), so pad the targets to the batch max;
            # the model masks the padded markers to -1e4 and a zero target adds no loss there.
            batch_target_list = [targets[i] for i in batch_indices]
            width = max(len(vector) for vector in batch_target_list)
            padded = np.zeros((len(batch_target_list), width), dtype=np.float32)
            for row_index, vector in enumerate(batch_target_list):
                padded[row_index, :len(vector)] = vector
            batch_targets = torch.from_numpy(padded).to(args.device)
            b = collate_items([batch_items], pad_id)
            with torch.autocast(device_type="cuda" if str(agent.device).startswith("cuda") else "cpu",
                                dtype=torch.bfloat16, enabled=str(agent.device).startswith("cuda")):
                logits, _act = model(
                    b["input_ids"].to(agent.device), b["attention_mask"].to(agent.device),
                    b["marker_pos"].to(agent.device), b["marker_mask"].to(agent.device), b["qtype"].to(agent.device),
                    detach_encoder=args.freeze,
                )
                log_probs = torch.log_softmax(logits.float(), -1)
                mask = b["marker_mask"].to(agent.device).float()
                loss_per_item = -(batch_targets * log_probs).sum(-1)
                loss = (loss_per_item * mask.sum(-1).clamp(min=1) / mask.sum(-1).clamp(min=1)).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            total_loss += float(loss.detach())
            batches += 1
        print("epoch %d/%d  loss=%.4f  (%.1fs)" % (epoch + 1, args.epochs, total_loss / max(1, batches), time.time() - started))

    # ---------------------------------------------------------------- save
    os.makedirs(args.out, exist_ok=True)
    from safetensors.torch import save_file

    state = {key: value.detach().cpu().contiguous() for key, value in model.state_dict().items()}
    save_file(state, os.path.join(args.out, "model.safetensors"))

    source = args.model_dir
    for name in os.listdir(source):
        src = os.path.join(source, name)
        if name in ("model.safetensors", ".cache"):
            continue
        dst = os.path.join(args.out, name)
        if os.path.isdir(src):
            shutil.copytree(src, dst, dirs_exist_ok=True)
        elif not os.path.exists(dst):
            shutil.copy2(src, dst)

    config_path = os.path.join(args.out, "rl_agent_config.json")
    if os.path.exists(config_path):
        with open(config_path, encoding="utf-8") as handle:
            cfg = json.load(handle)
        cfg["fine_tuned"] = True
        cfg["model_name"] = os.path.basename(os.path.abspath(args.out))
        cfg["max_len"] = max_len
        cfg["finetune"] = {
            "data": os.path.basename(data_path),
            "rows": len(rows),
            "items": len(items),
            "epochs": args.epochs,
            "lr": args.lr,
            "batch_size": args.batch_size,
            "freeze_encoder": args.freeze,
            "trainable_parameters": int(n_trainable),
            "final_loss": round(total_loss / max(1, batches), 4),
            "seconds": round(time.time() - started, 1),
            "base": os.path.abspath(source),
        }
        with open(config_path, "w", encoding="utf-8") as handle:
            json.dump(cfg, handle, indent=2)
    print("saved checkpoint -> %s (%.0f MB)" % (
        args.out, sum(os.path.getsize(os.path.join(args.out, f)) for f in os.listdir(args.out) if os.path.isfile(os.path.join(args.out, f))) / 1e6))

    # ---------------------------------------------------------------- verify
    if args.eval_test:
        from fastdecide.engine import TorchEngine
        from fastdecide.metrics import score_decisions

        eval_rows = rows_from_parquet(args.eval_test, args.eval_limit)
        question_set = eval_rows[0]["questions"]
        eval_rows = [row for row in eval_rows if row["questions"] == question_set]
        if eval_rows:
            before = evaluate(TorchEngine(source, device=args.device), eval_rows, score_decisions)
            after = evaluate(TorchEngine(args.out, device=args.device), eval_rows, score_decisions)
            print(json.dumps({
                "held_out_rows": len(eval_rows),
                "decisions": before["decisions"],
                "accuracy_before": before["accuracy"],
                "accuracy_after": after["accuracy"],
                "delta": round((after["accuracy"] or 0) - (before["accuracy"] or 0), 4),
                "ece_before": before["ece"],
                "ece_after": after["ece"],
            }, indent=2))
        else:
            print("no held-out rows share a single question set; skipping the delta")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
