<div align="center">

# 🧠 Small Brain, Big Reasoning
### Pure On-Policy Concise RFT + Floor-Stabilized DFT on `Qwen3-1.7B`

**Innov-AI-tion 2027 · Elan & nVision 2027 · IIT Hyderabad**  
*Organized by Epoch, the AI/ML Club of IIT Hyderabad*

<p>
  <img alt="Params" src="https://img.shields.io/badge/Params-1.721B%20%E2%89%A4%202.0B-0ea5e9?style=for-the-badge" />
  <img alt="Validator" src="https://img.shields.io/badge/validate.py-VALID%20(1000%2F1000)-10b981?style=for-the-badge" />
  <img alt="Objective Gain" src="https://img.shields.io/badge/Val%20Objective-5.92%C3%97%20Base-6366f1?style=for-the-badge" />
  <img alt="VRAM" src="https://img.shields.io/badge/Train%20VRAM-2.13%20GiB-f59e0b?style=for-the-badge" />
  <img alt="Offline" src="https://img.shields.io/badge/Inference-100%25%20Offline-334155?style=for-the-badge" />
  <img alt="License" src="https://img.shields.io/badge/Base%20Model-Apache--2.0-64748b?style=for-the-badge" />
</p>

**[Highlights](#-at-a-glance)** · **[How It Works](#-how-it-works)** · **[Results](#-results--visuals)** · **[Quickstart](#-quickstart-reproduce-in-4-steps)** · **[Repo Map](#-repository-structure)** · **[Compliance](#-compliance--disclosures)**

</div>

---

## ⚡ At a Glance

> **Core Discovery:** Standard LoRA SFT on 50,000 puzzles **hurts** unseen reasoning (`0.245 → 0.213`). Across 10 controlled experiments on a **4 GB laptop GPU**, we proved that **off-policy textbook explanations overwrite `Qwen3-1.7B`'s native self-correcting `<think>` scratchpad**—yielding lower validation loss (`1.517`) while crashing Level-3 reasoning (`S = 0.107`). Training **strictly on the model's own solver-verified `<think>` rollouts** with **Floor-Stabilized Dynamic Fine-Tuning (DFT)** reverses this collapse completely.

| Metric | Result | Context / Split |
| :--- | :---: | :--- |
| **Unique Inference Parameters** | **`1,720,574,976`** | Tied FP16 (`279.4M` below the `2.0B` hard cap) |
| **Val Objective Proxy ($S$)** | **`0.6074` (`5.92×` Base)** | `seen⁰·³ × harder⁰·³ × unseen⁰·⁴` (`n=42`, 34 tasks; base `0.1026`) |
| **Unseen Puzzle Families** | **`0.0% → 60.0%`** | `+60.0 pp` zero-shot transfer (`80.0%` `Pass@K`, 5 quarantined families) |
| **Official `validate.py` (`dev_unlabeled`)** | **`VALID` (`1,000 / 1,000`)** | `0` empty · `0` hedged · **`430.1` mean tok/puzzle** (Tie-Breaker #1) |
| **Official `dev.jsonl` (`evaluate.py`)** | **`33.60%` (`336 / 1,000`)** | Local 1-pass 4-bit mode (`40.85%` Seen L1–L2 · **`62.4%` `arith`**) |
| **Frozen Multi-Domain Test** | **`48.15%` (`+11.1 pp`)** | Untouched `n=54` (`68.52%` `Pass@5` · `0%` truncations) |
| **Peak Local Training VRAM** | **`2.128 GiB` / `4.00 GiB`** | RTX 3050 Laptop · Stage-2 `rft_v3` ran in **`6.8 min`** (`410.3 s`) |
| **Projected 2,000-Puzzle Server Time** | **`~18.0 min`** | `vLLM 0.32` FP16 on `RTX 4000 Ada 20 GB` (cap: `120 min`) |

---

## 🧩 How It Works

```mermaid
flowchart LR
    A["Raw Pools<br/>(50k Kit + Procedural<br/>+ 8 Exact OOD Solvers)"] -->|3-Layer Decontamination<br/>5 Unseen Quarantined| B["Stage 1: dft_v2<br/>5,791 Verified &lt;think&gt;<br/>LoRA-32 + DFT (τ=0.15)"]
    B -->|ckpt-60 @ 0.25× Prior<br/>K=3 Rollouts| C["On-Policy Filter<br/>534 Native Traces →<br/>102 Verified (≤620 tok)"]
    C -->|Fresh LoRA-32<br/>MaxEnt DFT (τ=0.20)| D["Stage 2: rft_v3<br/>50 Steps · 410s<br/>2.13 GiB VRAM"]
    D -->|Merge + Re-Tie Heads| E["weights/model.safetensors<br/>1,720,574,976 Params<br/>FP16 · Offline"]
    E -->|Zero-Inspection Firewall<br/>Adaptive 1→5 ReASC| F["out/predictions.csv<br/>VALID · 430.1 tok/puz"]
```

### Four Key Engineering Innovations
1. **Pure On-Policy Concise RFT (`rft_v3`):** Retains *only* self-generated Qwen3 `<think>...</think>` traces that close naturally within `≤ 620` tokens **and** match programmatic ground truth, weighted by MaxEnt difficulty (`1.6×` for `1/3` pass rate, `1.25×` for `2/3`, `0.85×` for `3/3`).
2. **Floor-Stabilized DFT (Wu et al., ICLR 2026):** Multiplies token NLL by $\max(\operatorname{sg}(p_\theta(y_t)), \tau_{\text{floor}})$ ($\tau_{\text{floor}} = 0.20$), eliminating unbounded $1/p_t$ gradient spikes while preserving `100.0%` `ANSWER:` formatting (`0.0%` truncations).
3. **Sub-4 GB VRAM Training (`-1.49 GiB` Saved):** Checkpointed 64-token chunked `lm_head` + fused DFT (`38 MB` vs `906 MB` full logits) and keeping frozen `311M` `embed_tokens` in FP16 completely eliminated Windows WDDM paging.
4. **Zero-Prompt-Reading Adaptive Inference (`solve.py`):** Raw puzzle text enters **one static chat template verbatim** (no regex, parsing, routing, solvers, or external tools). On `≥ 12 GB` GPUs, `solve.py` auto-enables **`vLLM 0.32` FP16** (with automatic PyTorch SDPA fallback) and **Confidence-Gated `1 → 5` ReASC Voting** (`-32%` tokens at identical `69.05%` peak validation accuracy), protected by a hard `110-minute` wall-clock governor.

---

## 📊 Results & Visuals

### 1. Controlled Ablation Ladder (`n=42` Stratified Across 34 Tasks)
<p align="center">
  <img src="docs/figures/ablation_progression.png" alt="Validation Ablation Progression" width="92%" />
</p>

### 2. Official 1,000-Puzzle `dev.jsonl` Accuracy Across All 8 Families (1-Pass 4-Bit Mode)
<p align="center">
  <img src="docs/figures/dev_per_family_accuracy.png" alt="Official Dev 1000 Per-Family Accuracy" width="92%" />
</p>

### 3. Floor-Stabilized DFT Training Loss & Cosine LR Curves
<p align="center">
  <img src="docs/figures/training_loss_lr.png" alt="Training Loss and Learning Rate Curves" width="92%" />
</p>

<details>
<summary><b>📋 Expand Full Official 1,000-Puzzle Per-Family Table (<code>evaluate.py --details</code>)</b></summary>

<br/>

| Puzzle Family | Overall (`n=125`) | Seen Tier (Diff 1–2) | Harder Tier (Diff 3) | Blank / Invalid |
| :--- | :---: | :---: | :---: | :---: |
| **`arith`** | **62.40%** (`78/125`) | **69.05%** (`58/84`) | **48.78%** (`20/41`) | 0 |
| **`calendar`** | **45.60%** (`57/125`) | **57.32%** (`47/82`) | **23.26%** (`10/43`) | 0 |
| **`scheduling`** | **36.00%** (`45/125`) | **41.67%** (`35/84`) | **24.39%** (`10/41`) | 0 |
| **`series`** | **32.00%** (`40/125`) | **50.00%** (`32/64`) | **13.11%** (`8/61`) | 0 |
| **`blood`** | **31.20%** (`39/125`) | **36.99%** (`27/73`) | **23.08%** (`12/52`) | 0 |
| **`seating`** | **26.40%** (`33/125`) | **30.95%** (`26/84`) | **17.07%** (`7/41`) | 0 |
| **`direction`** | **24.00%** (`30/125`) | **25.35%** (`18/71`) | **22.22%** (`12/54`) | 0 |
| **`coding`** | **11.20%** (`14/125`) | **15.48%** (`13/84`) | **2.44%** (`1/41`) | 0 |
| **Total / Macro** | **`33.60%` (`336/1,000`)** | **`40.85%` (`256/626`)** | **`21.79%` (`80/374`)** | **`0 / 1,000`** |

> *Note:* Local 1,000-puzzle `dev.jsonl` ran in **single-pass (`N=1`) 4-bit NF4** laptop mode. On the organisers' **20 GB RTX 4000 Ada**, `solve.py` automatically upgrades to **native FP16 + Confidence-Gated `1 → 5` ReASC Voting** (`~18 min` projected for 2,000 puzzles).

</details>

---

## 🚀 Quickstart (Reproduce in 4 Steps)

> **No `.env` file or API keys needed.** `solve.py` runs 100% offline and sets all required environment variables automatically (see [`.env.example`](.env.example) for optional local overrides).

### Step 1 — Install Lightweight Dependencies
```bash
pip install -r requirements.txt
# Optional for 4-bit QLoRA training on <= 16 GB Kaggle T4 / consumer GPUs:
# pip install "bitsandbytes>=0.45.0" "trl>=0.15.0" "datasets>=3.0.0" "pyyaml>=6.0"
```

### Step 2 — Run Offline Inference (Exact Organiser Command)
Place the downloaded submission weights inside `weights/` (containing `model.safetensors`, `config.json`, `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`, `generation_config.json`), then run:
```bash
python solve.py --input dev_unlabeled.jsonl --output-dir out/ --weights-dir weights/
```
Outputs generated in `out/`: `predictions.csv`, `generations.jsonl`, and `run_info.json`.

### Step 3 — Validate & Score
```bash
python validate.py out/predictions.csv dev_unlabeled.jsonl out/generations.jsonl
python evaluate.py logs/dev_eval_out/predictions.csv dev.jsonl --details
```

### Step 4 — Reproduce `rft_v3` Training (~5 min on Kaggle T4)
The exact decontaminated pure on-policy dataset (`data/train_onpolicy_rft.jsonl`, `102` rows) is committed directly in `data/`:
```bash
# Train final Stage-2 adapter (rft_v3) on untouched Qwen/Qwen3-1.7B
python training/train_dft.py --run rft_v3 --train-file data/train_onpolicy_rft.jsonl \
  --max-steps 50 --epochs 3.0 --lr 5e-5 --lora-r 32 --lora-alpha 64 \
  --no-dora --loss-mode dft --tau-floor 0.20 --max-seq-tokens 720 --grad-accum 8

# Merge to tied FP16 + assert <= 2.0B unique parameters + write SHA-256 manifest
python training/assert_param_compliance.py --adapter models/adapters/rft_v3 --export-dir weights/
```

<details>
<summary><b>🔬 Expand Full From-Scratch Data Pipeline (Stage 0 → Stage 1 → On-Policy Harvest)</b></summary>

<br/>

With the starter kit placed at `raw/starter/small_brain_big_reasoning_starter_kit/`:
```bash
python training/audit_data.py
python training/prepare_data.py
python training/build_verified_corpus.py
python training/train_dft.py --run dft_v2 --train-file data/train_dft.jsonl \
  --max-steps 240 --lr 1.5e-4 --lora-r 32 --lora-alpha 64 --no-dora \
  --loss-mode dft --tau-floor 0.15 --max-seq-tokens 720 --grad-accum 16
python training/build_onpolicy_rft.py \
  --init-adapter models/checkpoints/dft_v2/checkpoint-60 \
  --lora-scale 0.25 --out data/train_onpolicy_rft.jsonl
```

</details>

---

## 📁 Repository Structure

```text
.
├── solve.py                     # Offline zero-inspection inference engine (vLLM FP16 / PyTorch / 4-bit)
├── validate.py                  # Official organiser submission validator
├── evaluate.py                  # Official organiser scoring script
├── requirements.txt             # Lightweight runtime deps (respects preinstalled torch/vllm/peft)
├── .env.example                 # Optional local overrides template (NO secrets / NO .env upload needed)
├── docs/
│   ├── TECHNICAL_REPORT.md      # 4-page technical report source
│   ├── DEMO_VIDEO_SCRIPT.md     # 2:45 timestamped documentary script
│   └── figures/                 # Report plots (ablation, per-family dev, loss/LR curves)
├── logs/                        # Mandatory submission training logs (config, loss/LR, GPU hrs, SHA-256)
│   ├── train_config.json        # Complete hyperparameters, datasets, seeds & versions
│   ├── train_config.yaml        # YAML mirror of training configuration
│   ├── log_history.jsonl        # Exact step-by-step loss, LR, grad norm & peak VRAM telemetry
│   └── run_summary.json         # Hardware, GPU hours & verified SHA-256 digests
├── out/                         # Verified 1,000-puzzle dev_unlabeled.jsonl outputs (VALID)
│   ├── predictions.csv          # 1,000/1,000 single-line clean answers
│   ├── generations.jsonl        # Per-call token counts (mean 430.11 tok/puzzle)
│   └── run_info.json            # Exact 1,720,574,976 params & SHA-256 hash
├── data/                        # Committed lightweight pure on-policy RFT corpora
├── training/                    # All training, solver generation, compliance & evaluation scripts
└── reports/                     # Full dataset audit, license disclosure, baseline & model card
```

---

## ✅ Compliance & Disclosures

- **Verified Parameter Count (`n_params`):** **`1,720,574,976`** (`tie_word_embeddings = true`, asserted on disk and at runtime).
- **Verified Weight SHA-256 (`weights/model.safetensors`):**
  ```text
  41a8c22f298e928ed04e69a3ff9e4ccfe2a5c0135287951f54f734abd587a6e7
  ```
  Matches **100% identically** across `logs/run_summary.json`, `logs/config.json`, `out/run_info.json`, and `models/final/merged_fp16/compliance_manifest.json`.
- **Base Model:** `Qwen/Qwen3-1.7B` (`Apache-2.0`). Zero external APIs or teacher LLMs used.
- **Datasets & Exact Solvers** (full audit in [`reports/DATA_DISCLOSURE.md`](reports/DATA_DISCLOSURE.md)):
  - Official Starter Kit `train.jsonl` (8 families; `dev.jsonl` / `dev_unlabeled.jsonl` strictly excluded).
  - Re-solved prompts from `Reasoning-1116k` & `Family_Puzzles_588k` (raw spoilers rejected; `grid, social_lookup, clock, photo, turns` quarantined as unseen).
  - 8 custom deterministic exact-solver OOD aptitude generators (`training/build_verified_corpus.py`).
  - Permissive HF datasets evaluated in ablations (`master_v4` / `pure_rft_v5`): `MiniMaxAI/SynLogic` (MIT), `WildEval/ZebraLogic` (MIT), `openai/gsm8k` (MIT), `deepmind/aqua_rat` (Apache-2.0). *(Non-commercial `Enigmata-Data` CC-BY-NC-4.0 was rejected.)*

---

<div align="center">
  <sub>Built locally on 1× RTX 3050 Laptop (4 GB GDDR6) · Verified compliant for Innov-AI-tion 2027, IIT Hyderabad</sub>
</div>
