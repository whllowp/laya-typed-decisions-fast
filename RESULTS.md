# Results and iteration log

Every number here comes from a committed file under `results/`. One run always reports **accuracy,
ECE, latency, peak RSS and CPU utilisation** together: an optimisation that improves one column by
degrading another is not an optimisation.

## Method

* Benchmark: `LocalLLaMA/typed-decisions` official test split (400 rows, 5 questions each = 2,000
  decisions), as parquet.
* Numbers below: 40 rows (200 decisions) unless stated, warm-up 1 row.
* `accuracy` = argmax agreement with the gold label; `soft_accuracy` = probability the model gave
  the gold label; `ECE` = 15-bin expected calibration error on entropy confidence; `CPU %` =
  `process_time / wall_time * 100` (794% means ~8 cores busy).
* Peak RSS is sampled every 50 ms for the whole measured block, so it includes activations.

## Baseline — iteration 0

| run | accuracy | soft acc | ECE | p50 / row | rows/s | CPU % | peak RSS |
|---|---|---|---|---|---|---|---|
| `cpu-fp32-t8-b1` | 0.7436 | 0.4948 | 0.5518 | 2038 ms | 0.473 | 794% | 2393 MB |
| `cpu-fp32-t8-b8` | 0.7436 | 0.4948 | 0.5518 | 2833 ms | 0.350 | 791% | 2957 MB |
| `cpu-fp32-t4-b1` (8 rows) | — | — | — | 3681 ms | 0.276 | 399% | 2367 MB |
| `gpu-bf16-b8` | 0.7487 | 0.4947 | 0.5570 | 32 ms | 30.7 | 96% | 1998 MB |

Accuracy on CPU and GPU differs only because the GPU path autocasts to bf16. 0.744 on this subset
is consistent with the published 0.766 on the full split.

## Iteration log

### 1. Cross-state batching — rejected, with data

Hypothesis: five questions per call leaves a 16-thread CPU idle, so batching 8 states per forward
pass should raise throughput.

Result: **rows/s fell from 0.473 to 0.350**, per-row latency rose 39%, peak RSS rose 564 MB.
Accuracy was bit-identical (0.7436), which is a useful property of the engine but not the goal.

Why: each state pads to the same 1024-token context and the batch becomes 40 sequences × 1024
tokens. Attention is quadratic in sequence length and the padding is pure waste, so the batch does
more arithmetic than eight independent passes and loses cache locality. Rejected; kept behind
`--batch-size` because it helps on GPU (32 ms/row there).

### 2. Thread scaling — measured, kept as a knob

8 → 4 threads: utilisation 794% → 399%, wall latency 2038 → 3681 ms, CPU-seconds per row
≈ 16.3 → 14.7. Fewer threads burn ~10% less total CPU work but take 80% longer per decision.
This is the honest meaning of "CPU utilisation": it can always be lowered by refusing to use the
cores, so `cpu_s` per decision is tracked alongside it.

### 3. Dynamic int8 quantisation — blocked by the encoder

`torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.int8)` fails inside
`nn.TransformerEncoderLayer.forward` with `'function' object has no attribute 'device'`: the
quantised linear modules break the layer's argument inspection. Not a configuration problem — the
same failure occurs at every thread and batch setting. The remaining int8 route is ONNX Runtime
(export + dynamic quantisation), which bypasses torch's module plumbing entirely.

Also measured and rejected: `dtype=bf16` on CPU fails with a float/bfloat16 mismatch inside the
encoder (LayerNorm stays float32), so it is not a free memory halving on this architecture.

### 4. Simplified fine-tuning — works, and it is honest about the size of the win

`finetune/train.py` trains the decision head only (26.5 M of 421 M parameters) with a single
cross-entropy loss against the gold distribution, saves a normal checkpoint, and measures the
held-out delta through the same engine:

```
rows=300 items=1500 skipped=0 max_len=1024
epoch 1/2  loss=0.9391  (10.1s)     # laptop GPU, frozen encoder
epoch 2/2  loss=0.9383  (20.0s)
held-out: accuracy 0.755 -> 0.760  (+0.005), ECE 0.5612 -> 0.5632
```

The loss plateaus after the first epoch and the accuracy moves by half a point. That is the
correct reading: the head was re-fitted, the encoder's knowledge was not extended. A 20-second
in-domain head fine-tune is a real feature (it is one command, and it works from feedback JSONL
too), but it is not a route to +30% accuracy.

### 5. ONNX Runtime int8 — memory target met, accuracy target not

Getting a runnable graph took three real fixes, all now in `fastdecide/onnx.py`:

1. `aten::_transformer_encoder_layer_fwd` has no ONNX symbolic → disable the fused path
   (`torch.backends.mha.set_fastpath_enabled(False)`).
2. The TorchScript exporter bakes the traced sequence length into the attention reshapes, so any
   other input length fails at runtime → export with the **dynamo** exporter instead.
3. Dynamo's declared shapes break ORT's quantiser shape inference (`(1028) vs (256)`) → clear
   `graph.value_info` before quantising; and the quantised graph keeps opset 17 while its `Split`
   nodes use opset-18 `num_outputs` → bump the opset import to 18.

The result, same 40 rows:

| run | accuracy | ECE | p50 / row | rows/s | CPU % | peak RSS |
|---|---|---|---|---|---|---|
| CPU fp32 torch (baseline) | 0.7436 | 0.5518 | 2038 ms | 0.473 | 794% | 2393 MB |
| CPU int8 ONNX Runtime | **0.6564** | 0.5317 | 1610 ms | 0.586 | 786% | **1202 MB** |

* **Memory: −49.8%** (2393 → 1202 MB) against a −40% target — the goal is met. The int8 weights are
  422 MB on disk versus 1686 MB for the fp32 graph.
* **Throughput +24%**, latency −21%, CPU utilisation unchanged (the same cores stay busy for less
  time).
* **Accuracy −8.7 points** (0.7436 → 0.6564). Weight-only dynamic quantisation is too lossy for a
  model whose whole contract is calibrated probabilities, so this configuration is **not**
  shippable as-is.

Why it is not the end of the road: dynamic quantisation picks per-tensor scales with no data, which
is the worst case for a 421M encoder. ORT's *static* quantisation with a calibration pass over a few
hundred in-domain examples typically recovers most of the gap, and the calibration data is exactly
the train split that is already downloaded. That is iteration 6.

## Target tracking (objective item 4)

Targets are relative to iteration 0, measured on the same 40-row subset.

| dimension | target | current | status |
|---|---|---|---|
| accuracy | **+30%** (0.744 → ≥0.967) | 0.744 (0.760 after head fine-tune) | **not reachable by calibration or exact inference.** A 0.967 argmax score on this benchmark exceeds the teacher self-agreement ceiling (0.735) and the published SOTA (0.766). Head-only fine-tuning on 1,500 in-domain items bought **+0.005** (iteration 4). The honest path is full fine-tuning / distillation measured on held-out rows, and the realistic expectation is a few points, not 30%. |
| peak memory | **−40%** (2393 → ≤1436 MB) | **1202 MB with ONNX int8** (2393 → −49.8%) | **met** by iteration 5; still needs an accuracy fix (static quantisation) before it is shippable. |
| CPU utilisation | **−30%** (794% → ≤556%) | 794% | reachable by thread count (4 threads → 399%) but that trades latency; the real lever is fewer FLOPs per decision (shorter context, smaller encoder, int8 kernels), which is what the next iterations measure. |

## Next iterations

1. ONNX export + ORT dynamic int8: accuracy delta, memory, CPU per decision (runs on the same harness).
2. Context budget: measure accuracy/CPU at `max_len` 1024 → 512 → 384 (the checkpoint supports it;
   the typed-decisions questions are short). This is the cheapest CPU cut if accuracy holds.
3. Smaller encoder (mmBERT-base, 322M) as a drop-in: `fastdecide.engine` already parameterises the
   checkpoint directory, so it is one benchmark run.
4. Fine-tune on the accumulated feedback data (`finetune/`) and measure the accuracy delta on held-out
   rows, not on the training rows.
5. Re-run the winning configuration on all 400 rows for the final numbers.
