# laya-typed-decisions-fast

A **CPU-first** runtime, benchmark harness, and fine-tuning loop for
[Laya](https://huggingface.co/convaiinnovations/laya-typed-decisions) typed-decision checkpoints.

Laya answers *typed questions* (`choice` / `score` / `noul`) about one piece of unstructured state
in a single forward pass and returns calibrated probabilities. The upstream runtime targets a T4;
this project targets the machine you actually have: a CPU, with the knobs and the numbers that
matter for deploying and improving it there.

```
fastdecide/     engines (torch, thread/dtype/quantisation knobs), metrics, bench helpers
bench/          one run = accuracy + peak memory + CPU utilisation + latency
deploy/         one-file HTTP server and a one-command launcher
finetune/       simplified fine-tuning over feedback data (see FINETUNE.md)
results/        committed benchmark outputs, so every claim has a file behind it
RESULTS.md      the baseline table, the iteration log, and what did not work
```

## Quick start

```powershell
# CPU, one command, no config file
deploy\start.ps1 -ModelDir D:\models\laya-typed-decisions -Threads 4 -Port 8077

# then
curl -s -X POST http://127.0.0.1:8077/decide -H "content-type: application/json" -d "{
  \"state\": {\"ticket\": \"We were billed twice and nobody answered for three days. Refund or we cancel.\"},
  \"questions\": {\"disposition\": {\"type\": \"choice\", \"instructions\": \"Which team?\", \"criteria\": {\"billing\": \"invoices\", \"technical\": \"bugs\"}},
                 \"churn\": {\"type\": \"noul\", \"instructions\": \"Does the customer threaten to cancel?\"}}}"
```

`deploy/serve.py` is the whole server: stdlib `http.server`, one lock, `GET /health` and
`POST /decide`. No FastAPI, no service package, no YAML.

## Benchmark

```powershell
python bench\run_bench.py `
  --model-dir D:\models\laya-typed-decisions `
  --test data\all-test.parquet `
  --device cpu --threads 8 --batch-size 1 `
  --label cpu-fp32-t8 --out results\cpu-fp32-t8.json
```

The parquet is the official `LocalLLaMA/typed-decisions` test split (400 rows, 2,000 decisions):

```powershell
curl -L -o data\all-test.parquet https://huggingface.co/datasets/LocalLLaMA/typed-decisions/resolve/main/all/test-00000-of-00001.parquet
```

One run reports: accuracy, per-primitive accuracy, soft accuracy, Brier, ECE, score MAE, p50/p95
per-row latency, rows/s, **peak RSS**, and **CPU utilisation** (`cpu_s / wall_s`). All four matter
together — see `RESULTS.md` for why batching looked good until the other three columns were read.

## What is measured today

40 rows / 200 decisions, `laya-typed-decisions`, full 1024-token context:

| configuration | accuracy | ECE | p50 / row | rows/s | CPU % | peak RSS |
|---|---|---|---|---|---|---|
| CPU fp32, 8 threads, batch 1 | 0.7436 | 0.5518 | 2038 ms | 0.47 | 794% | 2393 MB |
| CPU fp32, 8 threads, batch 8 | 0.7436 | 0.5518 | 2833 ms | 0.35 | 791% | 2957 MB |
| CPU fp32, 4 threads, batch 1 | — | — | 3681 ms | 0.28 | 399% | 2367 MB |
| GPU bf16 autocast, batch 8 | 0.7487 | 0.5570 | 32 ms | 30.7 | 96% | 1998 MB |

The CPU and GPU accuracies differ only because the GPU path autocasts to bf16.

## Honest status

`RESULTS.md` tracks the ten planned iterations. As of iteration 3: the harness is trustworthy,
CPU deployment is one command, and two optimisations have already been **rejected with data**
(cross-state batching costs more than it saves on CPU; dynamic int8 quantisation is incompatible
with this encoder's transformer path). The path that remains is ONNX Runtime int8 and a smaller
encoder, both of which change the accuracy baseline and are measured, not assumed.

## Licence

Apache-2.0. The checkpoints and the `laya` package are upstream work by Convai Innovations.
