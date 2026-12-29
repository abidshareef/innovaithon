<div align="center">

# SMALL BRAIN, BIG REASONING

### Pure On-Policy Concise RFT & Floor-Stabilized DFT for Sub-2B Deductive Generalization

**Innov-AI-tion 2027 | Elan & nVision 2027 | IIT Hyderabad**  
Organized by Epoch, the AI/ML Club of IIT Hyderabad

<p>
  <img alt="Base Model" src="https://img.shields.io/badge/Model-Qwen3--1.7B-111827?style=flat-square" />
  <img alt="Parameters" src="https://img.shields.io/badge/Unique%20Params-1.721B%20%2F%202.000B-0284c7?style=flat-square" />
  <img alt="Validator" src="https://img.shields.io/badge/validate.py-VALID%20(1000%2F1000)-059669?style=flat-square" />
  <img alt="Objective Gain" src="https://img.shields.io/badge/Val%20Objective-5.92x%20Baseline-4f46e5?style=flat-square" />
  <img alt="Training VRAM" src="https://img.shields.io/badge/Peak%20Train%20VRAM-2.128%20GiB-d97706?style=flat-square" />
  <img alt="Inference" src="https://img.shields.io/badge/Runtime-100%25%20Offline-334155?style=flat-square" />
  <img alt="License" src="https://img.shields.io/badge/License-Apache--2.0-475569?style=flat-square" />
</p>

**[Executive Summary](#executive-summary)** | **[Architecture](#system-architecture)** | **[Results](#empirical-results)** | **[Execution Commands](#execution-commands)** | **[Reproduction](#full-reproduction-pipeline)** | **[Compliance](#compliance-and-cryptographic-manifest)**

</div>

---

## Executive Summary

Standard supervised fine-tuning on large synthetic puzzle corpora degrades out-of-distribution reasoning in sub-2B models. As reported in the competition baseline, LoRA SFT on the 50,000 starter-kit puzzles **lowers** the geometric-mean objective from `0.245` to `0.213`.

Through 10 controlled ablations executed entirely on a single **4.0 GB NVIDIA GeForce RTX 3050 Laptop GPU**, we isolate the root cause and establish a minimal, policy-aligned fix:

- **Off-Policy Scratchpad Overwrite:** Teacher-forcing `Qwen3-1.7B` on external or textbook rationales drives teacher-forced cross-entropy loss down to `1.517`, yet systematically erases the model's native self-verifying `<think>` backtracking—collapsing Level-3 CSP accuracy (`S = 0.1072`).
- **Pure On-Policy Concise RFT + Floor-Stabilized DFT (`rft_v3`):** Training a fresh Rank-32 All-Linear LoRA (`196` adapted projections, `34.87M` params) strictly on `102` solver-verified, naturally closed (`<= 620` tokens) self-generated `<think>` rollouts under Floor-Stabilized Dynamic Fine-Tuning (`tau_floor = 0.20`) and MaxEnt difficulty weighting recovers native backtracking, multiplies the validation objective proxy by **5.92x (`0.1026 -> 0.6074`)**, and lifts zero-shot accuracy on five quarantined **unseen** puzzle families from **`0.0%` to `60.0%`**.

### Key Verified Metrics

| Metric | Value | Evaluation Scope / Hardware |
| :--- | :---: | :--- |
| **Unique Inference Parameters** | `1,720,574,976` | Merged tied FP16 (`279.4M` below the `2.0B` hard cap) |
| **Validation Objective Proxy (`S`)** | `0.6074` (`5.92x` base) | `seen^0.3 * harder^0.3 * unseen^0.4` (`n=42`, 34 tasks; base `0.1026`) |
| **Validation Voted Accuracy / `Pass@K`** | `69.05%` / `83.33%` | Two-Wave ReASC voting (`29/42` voted, `35/42` oracle) |
| **Unseen Puzzle Families (Quarantined)** | `0.0% -> 60.0%` | `+60.0 pp` zero-shot transfer (`80.0%` `Pass@K`, 5 held-out families) |
| **Official `validate.py` (`dev_unlabeled`)** | `VALID` (`1000/1000`) | `0` empty, `0` hedged, **`430.11` mean tokens/puzzle** (Tie-Breaker #1) |
| **Official `dev.jsonl` (`evaluate.py`)** | `33.60%` (`336/1000`) | Single-pass `N=1` 4-bit laptop mode (`40.85%` Seen L1-L2, `62.4%` `arith`) |
| **Untouched Frozen Test (`n=54`)** | `48.15%` (`+11.11 pp`) | `68.52%` `Pass@5`, `100.0%` valid format, `0.0%` truncations |
| **Peak Local Training VRAM** | `2.128 GiB` / `4.00 GiB` | Eliminated `10.74 GiB` WDDM spill via chunked logits + FP16 embeds |
| **Stage-2 Training Time (`rft_v3`)** | `410.3 s` (`0.114 GPU-hr`) | 50 optimizer steps at `362.7 tok/s` on RTX 3050 Laptop |
| **Projected 2,000-Puzzle Server Time** | `~18.0 min` | `vLLM 0.32` FP16 on `1x RTX 4000 Ada 20 GB` (limit: `120 min`) |

---

## System Architecture

```mermaid
flowchart LR
    A["Raw Pools<br/>50k Kit + Procedural<br/>+ 8 Exact OOD Solvers"] -->|3-Layer Decontamination<br/>5 Unseen Quarantined| B["Stage 1: dft_v2<br/>5,791 Verified Traces<br/>LoRA-32 + DFT tau=0.15"]
    B -->|ckpt-60 @ 0.25x Prior<br/>K=3 Native Rollouts| C["On-Policy Filter<br/>534 Rollouts -> 102<br/>Exact Verified <=620 tok"]
    C -->|Fresh LoRA-32<br/>MaxEnt DFT tau=0.20| D["Stage 2: rft_v3<br/>50 Steps | 410.3s<br/>2.128 GiB VRAM"]
    D -->|merge_and_unload<br/>+ Re-Tie lm_head| E["weights/model.safetensors<br/>1,720,574,976 Params<br/>FP16 | Offline"]
    E -->|Zero-Inspection Firewall<br/>Adaptive 1->5 ReASC| F["out/predictions.csv<br/>VALID | 430.1 tok/puz"]
```

### Core Technical Contributions

1. **Pure On-Policy Concise RFT (`training/build_onpolicy_rft.py`):** Samples native `enable_thinking=True` rollouts directly from `Qwen3-1.7B` (zero external teacher LLMs, zero API calls). Retains only trajectories that close `</think>` naturally within `620` tokens and match deterministic ground truth. Applies MaxEnt difficulty weights (`1.60` for `1/3` pass rate, `1.25` for `2/3`, `0.85` for `3/3`).
2. **Floor-Stabilized Dynamic Fine-Tuning (`training/train_dft.py`):** Implements DFT (Wu et al., ICLR 2026) with a minimum floor `tau_floor = 0.20` to prevent unbounded `1/p_t` gradient spikes on stylistic scratchpad tokens while enforcing full convergence on `</think>\n\nANSWER: <val>`.
3. **Sub-4 GB VRAM Engineering:**
   - **Checkpointed 64-token chunked `lm_head` + fused DFT:** Replaces full-sequence `(B, T, 151936)` logits (`~906 MB`) with `64 x 151936` tiles (`~38 MB`), saving `~868 MB` VRAM.
   - **FP16 frozen token embeddings:** Prevents PEFT from upcasting the frozen `311M`-parameter `embed_tokens` table to FP32, saving `~622 MB` VRAM.
   - **GPU-vectorized loop breaker & zero-sync logprob recorder (`solve.py`):** Avoids `output_scores=True` (`4.38 GB` overhead) during multi-sample confidence scoring.
4. **Zero-Prompt-Reading Adaptive Inference (`solve.py`):** Raw puzzle text passes untouched into one static `Qwen3` chat template (`HF_HUB_OFFLINE=1`, zero regex, routing, solvers, or external tools). On `>= 12 GB` GPUs (`1x RTX 4000 Ada, 20 GB`), `solve.py` auto-enables `vLLM 0.32` FP16 (with automatic PyTorch SDPA FP16 fallback) and **Confidence-Gated Adaptive `1->5` ReASC Voting**—cutting generated tokens by `32%` (`1,969.5 -> 1,346.9`) at identical `69.05%` peak validation accuracy. Includes a hard `110-minute` wall-clock governor.

---

## Empirical Results

### 1. Controlled Ablation Ladder (`n=42` Stratified Across 34 Tasks)

<p align="center">
  <img src="docs/figures/ablation_progression.png" alt="Validation Ablation Ladder" width="94%" />
</p>

### 2. Official 1,000-Puzzle `dev.jsonl` Accuracy Across All 8 Families (Local 4-Bit `N=1`)

<p align="center">
  <img src="docs/figures/dev_per_family_accuracy.png" alt="Official Dev 1000 Per-Family Accuracy" width="94%" />
</p>

### 3. Training Loss and Cosine Learning-Rate Schedules

<p align="center">
  <img src="docs/figures/training_loss_lr.png" alt="Stage 1 and Stage 2 Training Curves" width="94%" />
</p>

<details>
<summary><b>Full Official 1,000-Puzzle <code>dev.jsonl</code> Breakdown (<code>evaluate.py --details</code>)</b></summary>

<br/>

| Puzzle Family | Overall (`n=125`) | Seen Tier (Diff 1-2) | Harder Tier (Diff 3) | Blank / Invalid |
| :--- | :---: | :---: | :---: | :---: |
| `arith` | `62.40%` (`78/125`) | `69.05%` (`58/84`) | `48.78%` (`20/41`) | `0` |
| `calendar` | `45.60%` (`57/125`) | `57.32%` (`47/82`) | `23.26%` (`10/43`) | `0` |
| `scheduling` | `36.00%` (`45/125`) | `41.67%` (`35/84`) | `24.39%` (`10/41`) | `0` |
| `series` | `32.00%` (`40/125`) | `50.00%` (`32/64`) | `13.11%` (`8/61`) | `0` |
| `blood` | `31.20%` (`39/125`) | `36.99%` (`27/73`) | `23.08%` (`12/52`) | `0` |
| `seating` | `26.40%` (`33/125`) | `30.95%` (`26/84`) | `17.07%` (`7/41`) | `0` |
| `direction` | `24.00%` (`30/125`) | `25.35%` (`18/71`) | `22.22%` (`12/54`) | `0` |
| `coding` | `11.20%` (`14/125`) | `15.48%` (`13/84`) | `2.44%` (`1/41`) | `0` |
| **Total / Macro** | **`33.60%` (`336/1000`)** | **`40.85%` (`256/626`)** | **`21.79%` (`80/374`)** | **`0 / 1000`** |

> **Hardware Scaling Note:** The local 1,000-puzzle `dev.jsonl` run executed in single-pass (`N=1`) 4-bit NF4 laptop mode with a `540`-token `<think>` cap (5 of 8 audited sample errors hit the `540`-token cutoff mid-deduction). On the target **20 GB RTX 4000 Ada server**, `solve.py` automatically upgrades to native **FP16**, **`think_budget = 780`**, and **Confidence-Gated `1->5` ReASC voting**.

</details>

<details>
<summary><b>Complete 10-Experiment Ablation Table (Stratified Validation, <code>n=42</code>)</b></summary>

<br/>

| ID | Variant | Method | Eval CE Loss | Format / Trunc | Seen | Harder | Unseen | Val Voted (`Pass@K`) | Objective `S` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `E0` | Zero-Shot Base | Untrained `Qwen3-1.7B` | - | `83.3%` / `14.3%` | `62.5%` | `37.5%` | `0.0%` | `45.24%` (`45.2%`) | `0.1026` |
| `E1` | `sft_v1` | QLoRA `r=16`, CE on raw spoilers | `0.670` | `90.5%` / `9.5%` | `25.0%` | `0.0%` | `20.0%` | `28.57%` (`28.6%`) | `0.0871` |
| `E3` | `dft_v2` (`p1`) | `5,791` verified `<think>`, greedy | `1.929` | `100%` / `0%` | `25.0%` | `12.5%` | `20.0%` | `40.48%` (`40.5%`) | `0.1857` |
| `E4` | `dft_v2` (`s=0.35`) | Task-vector scaled + ReASC | `1.929` | `100%` / `0%` | `75.0%` | `37.5%` | `20.0%` | `64.29%` (`76.2%`) | `0.3590` |
| **`E5`** | **`rft_v3` (Final)** | **102 pure on-policy, DFT `tau=0.20`** | **`3.473`** | **`100%` / `0%`** | **`75.0%`** | **`50.0%`** | **`60.0%`** | **`69.05%` (`83.3%`)** | **`0.6074`** |
| `E6` | `master_v4` | 146 on-policy + 610 textbook | `1.517` | `100%` / `0%` | `50.0%` | `0.0%` | `20.0%` | `47.62%` (`71.4%`) | `0.1072` |
| `E7` | `pure_rft_v5` | 146 pure on-policy (8-cls+4-HF, `2.5x`) | `3.410` | `100%` / `0%` | `62.5%` | `50.0%` | `40.0%` | `61.90%` (`81.0%`) | `0.4890` |
| `E8` | `ensemble_v6` | QR-SVD rank-32 merge (`0.65v3+0.35v5`) | - | `100%` / `0%` | `50.0%` | `37.5%` | `60.0%` | `54.76%` (`81.0%`) | `0.4934` |
| `E9` | `pure_rft_v7` | 146 pure on-policy (uniform weights) | `3.390` | `100%` / `0%` | `50.0%` | `37.5%` | `20.0%` | `50.00%` (`71.4%`) | `0.3179` |

</details>

---

## Execution Commands

> **No `.env` file, API keys, or external credentials are required.** `solve.py` enforces 100% offline execution internally (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `VLLM_NO_USAGE_STATS=1`). Optional overrides are documented in [`.env.example`](.env.example).

### 1. Install Dependencies

Target organizer environment already provides `Python 3.14`, `PyTorch 2.13`, `transformers 5.19`, `peft 0.22`, and `vLLM 0.32`. Install only the lightweight compatible helpers:

```bash
pip install -r requirements.txt
```

For local 4-bit QLoRA training on `<= 16 GB` GPUs (Kaggle T4 / RTX 3050):

```bash
pip install -r requirements.txt "bitsandbytes>=0.45.0" "trl>=0.15.0" "datasets>=3.0.0" "pyyaml>=6.0"
```

### 2. Place Final Weights in `weights/`

Download the fixed-version checkpoint from Hugging Face (or extract the weights archive) so the following 6 files sit directly inside `weights/`:

```text
weights/
  model.safetensors
  config.json
  tokenizer.json
  tokenizer_config.json
  chat_template.jinja
  generation_config.json
```

Verify download integrity against [`weight_sha256.json`](weight_sha256.json):

```bash
# Linux / macOS / Git Bash
sha256sum weights/model.safetensors
# Expected: 41a8c22f298e928ed04e69a3ff9e4ccfe2a5c0135287951f54f734abd587a6e7
```

```powershell
# Windows PowerShell
Get-FileHash weights\model.safetensors -Algorithm SHA256
# Expected: 41A8C22F298E928ED04E69A3FF9E4CCFE2A5C0135287951F54F734ABD587A6E7
```

### 3. Run Offline Submission Inference (Exact Organizer CLI)

```bash
python solve.py --input dev_unlabeled.jsonl --output-dir out/ --weights-dir weights/
```

Outputs written to `out/`:
- `out/predictions.csv` (`id,answer`, single-line, `<= 64` chars)
- `out/generations.jsonl` (`{id, sample, n_tokens, text}`, `n_tokens <= 1024`)
- `out/run_info.json` (`n_params: 1720574976`, `weight_sha256`, runtime telemetry)

**Optional inference overrides:**

```bash
# Force PyTorch SDPA FP16 fallback instead of vLLM 0.32 on >= 12 GB GPUs
DISABLE_VLLM=1 python solve.py --input dev_unlabeled.jsonl --output-dir out/ --weights-dir weights/

# Explicit custom wave counts (e.g., deterministic single-pass)
python solve.py --input dev_unlabeled.jsonl --output-dir out/ --weights-dir weights/ --wave1 1 --wave2 0

# Windows PowerShell single-command override
$env:DISABLE_VLLM="1"; python solve.py --input dev_unlabeled.jsonl --output-dir out/ --weights-dir weights/
```

### 4. Validate Output Format & Score Against Labeled `dev.jsonl`

```bash
# Official submission validator (checks CSV header, IDs, length, token caps, non-empty answers)
python validate.py out/predictions.csv dev_unlabeled.jsonl out/generations.jsonl

# Official scorer against labeled dev.jsonl (8-family breakdown)
python evaluate.py logs/dev_eval_out/predictions.csv dev.jsonl --details
```

### 5. Interactive Single-Puzzle Inference Test

```bash
python training/inference.py \
  --adapter models/final/adapter \
  --question "Find the next term of the sequence: 6, 13, 27, 55, 111, 223, 447, ? Answer with just the integer."
```

### 6. Verify Tied Parameter Cap (`<= 2.0B`) & SHA-256 Manifest

```bash
python training/assert_param_compliance.py \
  --adapter models/final/adapter \
  --export-dir weights/
```

---

## Full Reproduction Pipeline

### Fast Track: Reproduce Final `rft_v3` Model (~5 min on Kaggle T4)

The exact decontaminated pure on-policy training dataset (`data/train_onpolicy_rft.jsonl`, `102` rows) is committed directly in `data/`. Place base `Qwen/Qwen3-1.7B` at `models/base/Qwen3-1.7B` and run:

```bash
# 1. Train Stage-2 All-Linear LoRA-32 + Floor-Stabilized DFT (tau_floor=0.20)
python training/train_dft.py \
  --run rft_v3 \
  --train-file data/train_onpolicy_rft.jsonl \
  --max-steps 50 \
  --epochs 3.0 \
  --lr 5e-5 \
  --lora-r 32 \
  --lora-alpha 64 \
  --no-dora \
  --loss-mode dft \
  --tau-floor 0.20 \
  --max-seq-tokens 720 \
  --grad-accum 8 \
  --eval-steps 25 \
  --save-steps 25 \
  --val-limit 120

# 2. Merge LoRA into tied FP16 weights/ and assert <= 2,000,000,000 unique parameters
python training/assert_param_compliance.py \
  --adapter models/adapters/rft_v3 \
  --export-dir weights/
```

### Complete From-Scratch Track (Data Audit -> Stage 1 -> On-Policy Harvest -> Stage 2)

<details>
<summary><b>Expand From-Scratch Commands (Starting from Raw Starter Kit)</b></summary>

<br/>

With the starter kit extracted at `raw/starter/small_brain_big_reasoning_starter_kit/` (and optional public archives at `raw/reasoning/` and `raw/family/`):

```bash
# Step 1: Audit raw datasets and build leakage-free splits (5 unseen families quarantined)
python training/audit_data.py
python training/prepare_data.py

# Step 2: Generate Stage-1 solver-verified <think> corpus (5,791 traces across 22 tasks)
python training/build_verified_corpus.py

# Step 3: Train Stage-1 DFT formatting prior (checkpoint-60 selected at 0.25x scale)
python training/train_dft.py \
  --run dft_v2 \
  --train-file data/train_dft.jsonl \
  --max-steps 240 \
  --lr 1.5e-4 \
  --lora-r 32 \
  --lora-alpha 64 \
  --no-dora \
  --loss-mode dft \
  --tau-floor 0.15 \
  --max-seq-tokens 720 \
  --grad-accum 16 \
  --eval-steps 60 \
  --save-steps 60

# Step 4: Harvest pure on-policy verified <think> rollouts (K=3, <= 620 tokens)
python training/build_onpolicy_rft.py \
  --init-adapter models/checkpoints/dft_v2/checkpoint-60 \
  --lora-scale 0.25 \
  --source data/train_dft.jsonl \
  --out data/train_onpolicy_rft.jsonl \
  --per-task 9 \
  --k 3 \
  --max-keep-tokens 620

# Step 5: Run Stage-2 Fast Track command above to produce final weights/
```

</details>

---

## Repository Structure

```text
.
├── solve.py                     # Offline zero-inspection inference engine (vLLM FP16 / PyTorch / 4-bit)
├── validate.py                  # Official submission validator
├── evaluate.py                  # Official evaluation & scoring script
├── weight_sha256.json           # Standalone verified SHA-256 hash manifest for submission upload
├── requirements.txt             # Lightweight runtime dependencies (compatible with organizer stack)
├── .env.example                 # Optional local runtime overrides (no secrets / no .env required)
├── docs/
│   ├── TECHNICAL_REPORT.md      # 4-page technical report source
│   ├── DEMO_VIDEO_SCRIPT.md     # 2:45 timestamped documentary narration script
│   └── figures/                 # High-resolution report plots
├── logs/                        # Mandatory submission training logs (config, loss/LR, GPU hrs, SHA-256)
│   ├── train_config.json        # Complete hyperparameters, datasets, seeds, and versions
│   ├── train_config.yaml        # YAML mirror of training configuration
│   ├── config.json              # Compact run configuration
│   ├── log_history.jsonl        # Step-by-step loss, LR, grad norm, and peak VRAM telemetry
│   └── run_summary.json         # Hardware specs, GPU hours, and verified SHA-256 digests
├── out/                         # Verified 1,000-puzzle dev_unlabeled.jsonl outputs (VALID)
│   ├── predictions.csv          # 1,000/1,000 single-line clean answers
│   ├── generations.jsonl        # Per-call token counts (mean 430.11 tok/puzzle)
│   └── run_info.json            # Exact 1,720,574,976 params and SHA-256 hash
├── data/                        # Committed lightweight pure on-policy RFT datasets
├── training/                    # All training, solver generation, compliance, and eval scripts
└── reports/                     # Dataset audit, license disclosure, baseline report, and model card
```

---

## Compliance and Cryptographic Manifest

- **Parameter Count (`n_params`):** `1,720,574,976` (unique tied parameters; `tie_word_embeddings = true`).
- **Submitted Weight File (`weights/model.safetensors`, `3,441,185,296` bytes):**
  ```text
  41a8c22f298e928ed04e69a3ff9e4ccfe2a5c0135287951f54f734abd587a6e7
  ```
- **Source Unmerged Adapter (`models/final/adapter/adapter_model.safetensors`, `139,512,976` bytes):**
  ```text
  ab05935ca7ac584d4639a0fd42110c23f9444cc4ebe6a58236e5375ff0d9d325
  ```
- **Cross-Check Status:** Identical across `weight_sha256.json`, `out/run_info.json`, `logs/run_summary.json`, `logs/config.json`, and `models/final/merged_fp16/compliance_manifest.json`.
- **Dataset & Model Disclosures** (full audit in [`reports/DATA_DISCLOSURE.md`](reports/DATA_DISCLOSURE.md)):
  - **Base Model:** `Qwen/Qwen3-1.7B` (`Apache-2.0`). Zero external LLM APIs or teacher distillation used.
  - **Official Starter Kit:** `train.jsonl` (8 families). `dev.jsonl` and `dev_unlabeled.jsonl` strictly excluded from training.
  - **Procedural Archives:** `Reasoning-1116k` & `Family_Puzzles_588k` (raw spoilers rejected; prompts re-solved via 6 deterministic step-by-step solvers; `grid, social_lookup, clock, photo, turns` quarantined as unseen).
  - **Custom OOD Generators:** 8 deterministic Python exact-solver aptitude generators (`syllogisms`, `coded_inequalities`, `knights_knaves`, `mini_sudoku_4x4`, `venn_inclusion`, `machine_input_output`, `operator_swap_bodmas`, `combinatorics_count`).
  - **Permissive Public Datasets (Ablations Only):** `MiniMaxAI/SynLogic` (MIT), `WildEval/ZebraLogic` (MIT), `openai/gsm8k` (MIT), `deepmind/aqua_rat` (Apache-2.0). Non-commercial `BytedTsinghua-SIA/Enigmata-Data` (`CC-BY-NC-4.0`) was explicitly rejected prior to download.

---

<div align="center">
  <sub>Trained 100% locally on 1x NVIDIA GeForce RTX 3050 Laptop GPU (4,096 MiB GDDR6) | Verified compliant for Innov-AI-tion 2027, IIT Hyderabad</sub>
</div>
