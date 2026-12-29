# Training Report — All-Linear LoRA-32 + Floor-Stabilized DFT + Pure On-Policy 8-Class RFT

All training ran **100% locally** on an NVIDIA GeForce RTX 3050 Laptop (`4,096 MiB` physical GDDR6 VRAM, `15.8 GB` RAM, Ryzen 7 7500HS) starting from untouched `Qwen/Qwen3-1.7B` (`models/base/Qwen3-1.7B`, `1,720,574,976` tied parameters). Base weights were never modified.

---

## 1. Environment, Hardware & 4 GB VRAM Engineering Breakthroughs

| Component | Specification / Optimization |
|---|---|
| Local GPU / RAM | NVIDIA GeForce RTX 3050 Laptop (`4,096 MiB` GDDR6, WDDM) / `15.8 GB` RAM |
| Isolated Stack (`D:\Qwen\.venv`) | Python `3.11.9`, PyTorch `2.14.1+cu126`, Transformers `5.27.1`, PEFT `0.22.0`, TRL `1.20.0`, BitsAndBytes `0.51.0`, Accelerate `1.16.0` (`USE_HUB_KERNELS=NO`) |
| **VRAM Fix #1: Checkpointed 64-Token Chunked `lm_head` + Fused DFT** | Avoids materializing `(B, T, 151,936)` full-sequence logits (`~900 MB` in FP16 + FP32 CE); computes `p_t = exp(-nll_t)` and Floor-Stabilized DFT in 64-token chunks (`~38 MB` peak), saving **~868 MB VRAM**. |
| **VRAM Fix #2: FP16 Frozen `embed_tokens`** | Prevents `prepare_model_for_kbit_training` from upcasting the frozen 311M-parameter embedding matrix to FP32, saving **~622 MB VRAM**. |
| **VRAM Fix #3: Post-Generation Chunked Confidence Scoring** | Replaces `output_scores=True` in `model.generate()` (`7.11 GB` WDDM spill) with a chunked forward pass (`2.13–2.30 GB` peak). |
| **Resulting Peak Training VRAM** | Reduced from `4.56 GB` allocated (`10.74 GB` reserved WDDM paging) in `sft_v1` down to **`2.128 GB` allocated (`2.18 GB` reserved)** — 100% inside physical GDDR6 (`298–363 tok/s`, zero paging across 240+ steps). |
| **Adapter Architecture** | **All-Linear LoRA (`r = 32, alpha = 64`, dropout `0.05`, `34,865,152` trainable params / `1.986%`)** across all 196 projection matrices (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`). Outperformed 4-bit DoRA on throughput (`12.9 s/step` vs PCIe-bound full-matrix dequantization at `3,880 MiB`). |

---

## 2. Complete Progression of Training Runs & 8-Class Ablations

All Stage-1/Stage-2 runs after `sft_v1` use **Floor-Stabilized Dynamic Fine-Tuning (`DFT`, Wu et al., ICLR 2026, `arXiv:2508.05629`):**
$$\mathcal{L}_{\text{DFT}}(y_t) = -\max\!\big(\operatorname{sg}(p_\theta(y_t)),\, \tau_{\text{floor}}\big)\log p_\theta(y_t)$$
weighted optionally by per-example importance weights $w_i$ (MaxEnt difficulty / class-balance weights), preventing low-probability phrasing tokens in multi-step `<think>` traces from destabilizing 1.7B representations while keeping full cross-entropy pressure on `</think>\n\nANSWER: <val>` formatting tokens.

| Run ID | Adapter Dir | Training Data & Coverage | Steps / LR / $\tau_{\text{floor}}$ | Loss Trajectory | Validation Micro / `Pass@K` / $S_{\text{local}}$ | Key Scientific Takeaway |
|---|---|---|---|---|---|---|
| **`sft_v1`** | `models/adapters/sft_v1` | `19,500` naive mixed `kit` + raw `Reasoning`/`Family` spoilers (`r=16`, non-thinking, standard CE) | `60` (`ckpt-60` of `200`) / `2e-4` / CE | `eval_loss = 0.67` | `28.6%` / — / `0.0871` | Raw 87-char external oracle spoilers destroy multi-step reasoning. |
| **`dft_v2`** | `models/adapters/dft_v2` | `data/train_dft.jsonl` (`5,791` verified `<think>` traces, **all 8 official classes** × 320 + 14 step/OOD tasks) | `240` (`ckpt-60` best) / `1.5e-4` / `0.15` | `train: 0.317->0.008`, `eval: 1.929` | **`64.3%`** (`s=0.35` ReASC) / `76.2%` / `0.3590` | `100%` format compliance, `0%` truncations; `s=0.35` task-vector scaling preserves native `<think>`. |
| **`rft_v3` (WINNER)** | `models/adapters/rft_v3` & **`models/final/adapter`** | `data/train_onpolicy_rft.jsonl` (`102` **100% pure on-policy** `<think>` traces across **all 8 official classes** + 14 step/OOD tasks, MaxEnt weighted) | `50` (`~3.87` ep) / `5e-5` / `0.20` | `train: 0.129->0.048`, `eval: 3.473` | **`69.05%`** / **`83.33%`** / **`0.6074`** (`5.92×` base) | **Best overall, best 8-class macro (`62.5%`, `>=50%` on every official class), best `unseen` (`60.0%`).** |
| **`master_v4`** | `models/adapters/master_v4` | `data/train_master_rft_v4.jsonl` (`756` rows: `146` pure on-policy + `610` balanced L1/L2/L3 textbook anchors across **all 8 classes + 4 HF datasets**) | `100` / `6e-5` / `0.20` | `train: 0.148->0.041`, **`eval: 1.517` (lowest!)** | `47.62%` / `71.43%` / `0.1072` | **Crucial proof:** even `0.50×`-weighted off-policy textbook rationales lower teacher-forced CE loss while crushing generative L3 CSP deduction (`harder = 0.0%`). |
| **`pure_rft_v5`** | `models/adapters/pure_rft_v5` | `data/train_pure_onpolicy_v5.jsonl` (`146` **100% pure on-policy** traces across **all 8 official classes [49 traces] + all 4 HF datasets [24 traces]** + 14 OOD/step tasks, `2.5×` class-balanced) | `55` (`~3.0` ep) / `4.5e-5` / `0.20` | `train: 0.134->0.052` | **`61.90%`** / **`80.95%`** / **`0.4890`** (`4.77×` base) | Dropping off-policy rows from `v4` immediately rebounds `+14.3 pp` micro and `+0.382` $S$; `100%` on `arith`, `calendar`, `series`. |
| **`ensemble_rft_v6`** | `models/adapters/ensemble_rft_v6` | Exact QR-SVD rank-32 subspace merge: $0.65\,\Delta W_{\text{rft\_v3}} + 0.35\,\Delta W_{\text{pure\_rft\_v5}}$ | Closed-form SVD (`0` extra GPU steps) | — | `54.76%` / **`80.95%`** / **`0.4934`** (`4.81×` base) | Combines `rft_v3` and `pure_rft_v5` in weight space, restoring **`60.0%` `unseen`** accuracy. |
| **`pure_rft_v7`** | `models/adapters/pure_rft_v7` | `data/train_pure_onpolicy_v7.jsonl` (same `146` pure on-policy 28-task traces as `v5`, uniform MaxEnt weights without `2.5×` official-class boost) | `48` / `4e-5` / `0.20` | `train: 0.106->0.049` | `50.00%` / `71.43%` / `0.3179` | Confirms `pure_rft_v5`'s `2.5×` official-8 class balancing (`+11.9 pp` micro, `+0.171` $S$) is essential when expanding to external HF corpora. |

---

## 3. Model Selection & Parameter-Cap Verification (`models/final/`)

Following strict validation-only model selection (never touching `data/test.jsonl` to pick among `v1..v7`), **`rft_v3`** (`S = 0.6074`, `69.05%` Voted, `83.33%` `Pass@K`, `62.5%` official 8-class macro with zero `0%` classes) is locked as our production model in `models/final/`, while `pure_rft_v5` (`S = 0.4890`, `80.95%` `Pass@K`) and `ensemble_rft_v6` (`S = 0.4934`, `60.0%` `unseen`) are preserved in `models/adapters/` for full reproducibility.

Verified by `training/assert_param_compliance.py` (`models/final/merged_fp16/compliance_manifest.json`):
- **`compliant`:** `true`
- **`tie_word_embeddings`:** `true` (`lm_head.weight` shares memory & safetensors storage with `model.embed_tokens.weight`)
- **`unique_parameters` (in-memory) & `on_disk_parameters`:** **`1,720,574,976` (`1.721B <= 2.000B` hard cap)**.
