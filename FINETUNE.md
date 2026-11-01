# Simplified fine-tuning

One command takes a dataset to a checkpoint that the server can load:

```powershell
python finetune\train.py `
  --model-dir D:\models\laya-typed-decisions `
  --data data\all-train.parquet `
  --out models\laya-ft-v1 `
  --freeze-encoder --epochs 2 --limit 300 `
  --eval-test data\all-test.parquet --eval-limit 40
```

Output (measured, this machine):

```
rows=300 items=1500 skipped=0 max_len=1024
trainable parameters: 26512131 (6.3% of the model)
epoch 1/2  loss=0.9391  (10.1s)
epoch 2/2  loss=0.9383  (20.0s)
saved checkpoint -> models\ft-v1 (1685 MB)
{"held_out_rows":40,"decisions":200,"accuracy_before":0.755,"accuracy_after":0.76,"delta":0.005}
```

## What was deliberately left out

The upstream notebook runs RLCD: a policy samples answers, a strictly proper scoring rule scores
them, and the model is optimised against a teacher distribution for 4–5 hours on two T4s. That is
the right tool for squeezing the last points out of the last percent, and it is the wrong tool for
"let me retrain on my own traffic this afternoon".

This script is the afternoon version:

* **One loss.** Cross-entropy against the gold distribution (soft when the dataset has one,
  one-hot when the labels come from feedback). Same marker layout as inference — no new head, no
  reward model, no sampling loop.
* **Head-only by default** (`--freeze-encoder`): 26.5 M trainable parameters instead of 421 M. On a
  laptop GPU that is 20 seconds for 500 items × 2 epochs; on CPU it is minutes, and the rest of the
  laptop stays usable.
* **The output is a normal checkpoint.** `model.safetensors` is written next to a copy of the
  encoder, tokenizer and `rl_agent_config.json` (which gains `fine_tuned: true` and a `finetune`
  block with the recipe). `TorchEngine`, `bench/run_bench.py` and `deploy/serve.py` all load it
  without a code change — the script proves that by measuring the held-out delta through the same
  engine before it exits.

## Datasets it accepts

| source | argument | labels |
|---|---|---|
| benchmark parquet (state/questions/gold JSON strings) | `--data data\all-train.parquet` | soft (gold distribution) |
| feedback JSONL from a deployed service | `--data data\evolution\feedback.jsonl` | one-hot (the operator's correction) |

The feedback path is what makes the loop self-serving: `POST /v1/feedback` accumulates labels, the
service exports them as JSONL, and this script turns them into a checkpoint.

## Honest limits

* Head-only training **re-learns the decision head, not world knowledge**. The measured gain on
  held-out rows was **+0.005 accuracy** (0.755 → 0.760); the loss plateaued after one epoch, which
  is what "the encoder already knows this" looks like numerically.
* Training on one workflow and testing on the same workflow flatters the result. Cross-workflow
  transfer is the number that decides whether this is worth deploying, and it is not measured yet.
* The 30% accuracy target in the project objective is **not** reachable this way (see
  `RESULTS.md`): with a 0.766 published ceiling and a 0.735 teacher self-agreement ceiling, no
  training recipe turns 0.744 into 0.967. What training can buy is a few points on your own
  distribution — which is exactly what the feedback path is for.
* No CPU fine-tune has been timed yet; the flag exists (`--device cpu`) but the number is unmeasured.
