# laya-typed-decisions-fast

A **CPU-first** runtime, benchmark harness, and fine-tuning loop for
[Laya](https://huggingface.co/convaiinnovations/laya-typed-decisions) typed-decision checkpoints,
plus cloud backends for Aliyun Model Studio and Qianwen Token Plan's decision model.

Laya answers *typed questions* (`choice` / `score` / `noul`) about one piece of unstructured state
in a single forward pass and returns calibrated probabilities. The upstream runtime targets a T4;
this project targets the machine you actually have: a CPU, with the knobs and the numbers that
matter for deploying and improving it there. The same HTTP contract can also be served by the
cloud model, so a caller can switch backends without changing its request shape.

```
fastdecide/     engines (torch, thread/dtype/quantisation knobs), cloud client, metrics, bench helpers
bench/          one run = accuracy + peak memory + CPU utilisation + latency
deploy/         one-file HTTP server (local and/or cloud) and a one-command launcher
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

## Cloud decision model (Aliyun Model Studio / Qianwen)

The same server can delegate typed decisions to Aliyun Model Studio's
[`decision-model`](https://help.aliyun.com/zh/model-studio/decision-model-api). This is useful
when you want the cloud model's accuracy without running a local checkpoint, or when you want to
compare local and cloud answers on the same questions. The older `decision-model-preview` is
scheduled to go offline on 2026-12-14; `decision-model` is the stable default here.

Model Studio endpoints are **workspace- and region-specific**:

```
https://{WorkspaceId}.cn-beijing.maas.aliyuncs.com/compatible-mode/v1/systemone
```

Set the workspace id (and optionally the region) and start cloud-only — no torch import, no
checkpoint download:

```powershell
$env:DASHSCOPE_API_KEY = "sk-..."       # Model Studio API key
$env:LAYA_CLOUD_WORKSPACE = "ws-..."    # WorkspaceId from the Model Studio console
$env:LAYA_CLOUD_REGION = "cn-beijing"   # optional; this is the default
python deploy\serve.py --provider cloud --port 8077
```

Or pass explicit flags:

```powershell
python deploy\serve.py --provider cloud `
  --cloud-api-key $env:DASHSCOPE_API_KEY `
  --cloud-workspace ws-... `
  --cloud-region cn-beijing `
  --cloud-model decision-model `
  --port 8077
```

`--cloud-base-url` remains available for Token Plan or another compatible endpoint; do not
combine it with `--cloud-workspace`. Supported Model Studio regions include `cn-beijing`,
`ap-southeast-1`, `us-east-1`, `eu-central-1`, `ap-northeast-1`, and `cn-hongkong`.

The request format is unchanged; add `"provider": "cloud"` to select the backend:

```powershell
curl -s -X POST http://127.0.0.1:8077/decide -H "content-type: application/json" -d '{
  "provider": "cloud",
  "state": {"ticket": "We were billed twice and nobody answered for three days."},
  "questions": {"disposition": {
    "type": "choice",
    "instructions": "Which team?",
    "criteria": {"billing": "invoices", "technical": "bugs"}
  }}
}'
```

The cloud model also accepts images for the stable model. Pass either one `image` or an `images`
array (not both); each entry is an object with a URL or a base64 data URL:

```json
{"image": {"url": "https://example.com/receipt.png"}}
```

Images are forwarded only to the cloud provider (a local request with images returns `400`).
Per the Model Studio docs, a question may carry at most 4 images and a request at most 16; this
adapter validates the 16-image request limit. A request may contain at most 16 questions,
choice criteria must have 1–255 options, and score criteria must have 2–255 levels. The stable
model's state context limit is 268,288 tokens (`decision-model-preview` was 65,536).

The response keeps the local shape (`model`, `answers`, `provider`) and additionally preserves
the cloud `usage`, `request_id`, and provider-reported `latency_ms` when present.
`server_latency_ms` reports this server's wall-clock overhead for cloud calls; for local calls
`latency_ms` is the measured wall-clock latency. `POST /systemone` and
`POST /compatible-mode/v1/systemone` are aliases for clients that already use the cloud URL.

To expose both backends from one process, run `--provider both` (this loads the local checkpoint
too) and select per request with `"provider": "local"` or `"provider": "cloud"`. The default
provider is `local`; with `--provider cloud` it is `cloud`. The cloud-shaped alias paths
(`/systemone`, `/compatible-mode/v1/systemone`) prefer `cloud` when it is enabled, so an
unchanged cloud client reaches the cloud model; an explicit `"provider"` still wins. `/health`
lists every enabled provider under `providers` without exposing the API key.

Cloud configuration environment variables:

| variable | default | meaning |
| --- | --- | --- |
| `LAYA_PROVIDER` | `local` | `local`, `cloud`, or `both` |
| `LAYA_CLOUD_API_KEY` | — | API key; `DASHSCOPE_API_KEY`, `ANTHROPIC_AUTH_TOKEN` are also accepted |
| `LAYA_CLOUD_WORKSPACE` | — | Aliyun Model Studio `WorkspaceId`; builds the regional endpoint (`DASHSCOPE_WORKSPACE` is also accepted) |
| `LAYA_CLOUD_REGION` | `cn-beijing` | Aliyun region used with the workspace |
| `LAYA_CLOUD_BASE_URL` | `https://token-plan.maas.qianwenaiapi.com` | custom/Token Plan origin when no workspace is set |
| `LAYA_CLOUD_MODEL` | `decision-model` | cloud model id (`decision-model-preview` is deprecated) |
| `LAYA_CLOUD_TIMEOUT` | `30` | request timeout in seconds |

The adapter uses only the Python standard library (`urllib`), so a cloud-only deployment does
not need `torch`, `laya`, or a downloaded checkpoint. Requests are sent to
`/compatible-mode/v1/systemone` with `Authorization: Bearer <key>`; an HTTP error from the cloud
service is surfaced as `502`/`400` with the provider's `detail` message, and the key is never
included in `/health`, logs, or error text. Model availability and quotas follow your Model
Studio account and region.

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
