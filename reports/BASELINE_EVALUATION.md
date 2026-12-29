# Baseline Evaluation (Untouched Qwen3-1.7B, 4-bit NF4)

Run via `training/evaluate.py --split validation --name speedtest --per-task 1 --batch 8` with `USE_HUB_KERNELS=NO`.
Raw JSON output: `logs/eval/speedtest_validation_report.json`.

## Runtime & Memory

| Metric | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 3050 Laptop (4,096 MiB total, ~2,776 MiB free) |
| Model loading time | ~6 s |
| Peak allocated VRAM (batch 8) | **2.31 GB** |
| Generation throughput | 36.6 – 41.2 tok/s (mean 390.4 tokens/example) |
| Elapsed time (n = 42) | 7.5 min (~10.7 s/example) |

## Accuracy Summary (n = 42 stratified: 1 per `(source, task, split)`)

> **Note:** Because `n = 1` per `(source, task, split)` (42 total examples), individual task scores are only 0.0 or 1.0 and have high variance. This run establishes throughput, VRAM headroom, and an initial baseline snapshot; paired comparisons should use a larger subset or full validation/test splits.

| Metric | Value |
|---|---:|
| Overall micro accuracy | **45.2%** (19/42) |
| `ANSWER:` line present | **83.3%** (35/42) |
| Truncated at 1,024 tokens | **14.3%** (6/42) |
| `seen` (kit difficulty 1–2, 8 families) | **62.5%** (5/8) |
| `harder` (kit difficulty 3, 8 families) | **37.5%** (3/8) |
| `ext_seen` (21 external tasks) | **52.4%** (11/21) |
| `unseen` (5 held-out proxy tasks) | **0.0%** (0/5) |
| `objective_proxy` (`seen^0.3 * harder^0.3 * unseen^0.4`) | **0.103** |

## Observations

1. **Formatting & verbosity:** 14.3% of zero-shot generations hit the 1,024-token ceiling and 16.7% failed to produce a valid `ANSWER:` line. SFT should directly improve both.
2. **Held-out proxy tasks:** Base model scored 0/5 on `clock`, `photo`, `turns`, `grid`, and `social_lookup` on this tiny sample (with `n=1` per task this is noisy, not conclusive).
3. **Throughput:** At ~10.7 s/example locally, evaluating 1,000 examples takes ~3 hours, so iteration should rely on stratified subsets and save full evaluation for the selected checkpoint.
