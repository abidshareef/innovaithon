# Small Brain, Big Reasoning — Pure On-Policy Concise RFT + Floor-Stabilized DFT (`Qwen3-1.7B`)

**Innov-AI-tion 2027 · Elan & nVision 2027, IIT Hyderabad (Epoch, AI/ML Club of IITH)**

---

## 1. Approach Overview & Core Novelty

The competition evaluates sub-2B language models offline on ~2,000 logic and quantitative aptitude puzzles under a strict weighted geometric mean ($S = \text{seen}^{0.3} \times \text{harder}^{0.3} \times \text{unseen}^{0.4}$, `0.01` floor) with **Tie-Breaker #1 = lowest mean generated tokens per puzzle**, `<= 1,024` tokens/call, last-line `ANSWER: <answer>` extraction (`<= 64` chars), and **zero puzzle-text inspection, external solvers, or tools**.

As documented by the organisers, standard LoRA SFT on the 50,000 starter-kit puzzles **lowers** the objective (`0.245 -> 0.213`) by overfitting to familiar templates and degrading unseen families. Through 10 controlled local ablations on `Qwen/Qwen3-1.7B` (`1,720,574,976` unique tied parameters), we uncovered and solved the underlying mechanism:

1. **Mechanistic Discovery (Off-Policy Scratchpad Overwrite):** Off-policy rationales—whether compressed generator explanations (`sft_v1`) or polished human/textbook solutions (`master_v4`)—achieve lower teacher-forced cross-entropy loss (`eval_loss = 1.5170`) yet **suppress `Qwen3-1.7B`'s native `<think>` backtracking**, collapsing Level-3 CSP accuracy (`S = 0.1072`). Filtering strictly to **100% Pure On-Policy Solver-Verified `<think>` Rollouts** (`<= 620` tokens, naturally closed `</think>`) weighted by MaxEnt difficulty (`1.6x` on hard `1/3` prompts) multiplied the competition objective proxy **5.92x (`0.1026 -> 0.6074`)** and lifted never-trained `unseen` puzzle families from **`0.0%` to `60.0%` (`+60.0 pp`)**.
2. **Floor-Stabilized Dynamic Fine-Tuning (`DFT`, Wu et al., ICLR 2026):** Replaces unbounded $1/p_t$ token-level CE gradients with $\mathcal{L}_{\text{DFT}}(y_t) = -\max(\operatorname{sg}(p_\theta(y_t)), \tau_{\text{floor}})\log p_\theta(y_t)$ ($\tau_{\text{floor}} = 0.20$), stabilizing 1.7B representations while enforcing `100.0%` `ANSWER:` formatting (`0.0%` truncations).
3. **Sub-4 GB VRAM Training Architecture (`2.128 GiB` Peak):** Checkpointed 64-token chunked `lm_head` + fused DFT (`-868 MB`) and FP16 frozen `embed_tokens` (`-622 MB`) enabled Rank-32 All-Linear LoRA (`196` adapted matrices, `34.87M` params) to train on a **4.0 GB RTX 3050 Laptop GPU** with zero Windows WDDM paging (`362.7 tok/s`).
4. **Zero-Prompt-Reading Adaptive Inference (`solve.py`):** Raw puzzle text enters one static `Qwen3` chat template untouched. `solve.py` auto-selects **`vLLM 0.32` FP16** (with automatic PyTorch SDPA FP16 fallback) on `>= 12 GB` Server GPUs (`1x RTX 4000 Ada, 20 GB`) and runs **Confidence-Gated Adaptive `1->5` ReASC Voting** (matching full 6-sample accuracy at **32% fewer tokens**), backed by a hard 110-minute wall-clock governor.

---

## 2. Official Evaluation & Validation Summary

### A. Official 1,000-Puzzle `dev.jsonl` Breakdown (`evaluate.py --details`, Local 4-Bit Greedy `N=1`)

| Family | Overall (`n=125`) | Seen Tier (`Difficulty 1–2`) | Harder Tier (`Difficulty 3`) | Blank / Invalid |
|---|---:|---:|---:|---:|
| **`arith`** | **62.40%** (`78/125`) | **69.05%** (`58/84`) | **48.78%** (`20/41`) | 0 |
| **`calendar`** | **45.60%** (`57/125`) | **57.32%** (`47/82`) | **23.26%** (`10/43`) | 0 |
| **`scheduling`** | **36.00%** (`45/125`) | **41.67%** (`35/84`) | **24.39%** (`10/41`) | 0 |
| **`series`** | **32.00%** (`40/125`) | **50.00%** (`32/64`) | **13.11%** (`8/61`) | 0 |
| **`blood`** | **31.20%** (`39/125`) | **36.99%** (`27/73`) | **23.08%** (`12/52`) | 0 |
| **`seating`** | **26.40%** (`33/125`) | **30.95%** (`26/84`) | **17.07%** (`7/41`) | 0 |
| **`direction`** | **24.00%** (`30/125`) | **25.35%** (`18/71`) | **22.22%** (`12/54`) | 0 |
| **`coding`** | **11.20%** (`14/125`) | **15.48%** (`13/84`) | **2.44%** (`1/41`) | 0 |
| **Total / Macro** | **`33.60%` (`336/1,000`)** | **`40.85%` Macro (`256/626`)** | **`21.79%` Macro (`80/374`)** | **`0 / 1,000`** |

- **Official `dev_unlabeled.jsonl` (`1,000` Hidden-Format Puzzles):** `validate.py` -> **`VALID` (`rows=1000 expected=1000 empty_answers=0`, `0` hedged answers, `mean 430.11` tok/puzzle, `63.27 min` on 4 GB laptop GPU)**.
- **Stratified 34-Task Multi-Domain Validation (`n=42`, Server ReASC Voting):** **`69.05%` Voted (`83.33%` `Pass@K`)**, **`60.00%` Unseen (`+60.0 pp`)**, **`S = 0.6074` (`5.92x` baseline `0.1026`)**, `100.0%` valid `ANSWER:` rate, `0.0%` truncations.
- **Untouched Frozen Multi-Domain Test (`n=54`):** **`48.15%` Majority-Voted (`+11.11 pp` over `37.04%` base; `68.52%` `Pass@5`)**.
- **Projected 2,000-Puzzle Hidden-Test Server Runtime (`1x RTX 4000 Ada, 20 GB`):** **`~18.0 min`** (`vLLM 0.32` FP16 Adaptive `1->5`) or **`~37.5 min`** (PyTorch SDPA FP16 fallback) — safely under `120 min` and `20 GB` VRAM.

---

## 3. Complete Step-by-Step Reproduction (Kaggle / Local GPU)

### Step 1: Environment Setup
```bash
pip install -r requirements.txt
# Optional for 4-bit QLoRA training on <= 16 GB Kaggle T4 / <= 8 GB local GPUs:
pip install bitsandbytes>=0.45.0 trl>=0.15.0 datasets>=3.0.0 pyyaml>=6.0
```

### Step 2: Deterministic Data Generation & On-Policy Rollout Harvesting
Attach the official starter kit under `raw/starter/small_brain_big_reasoning_starter_kit/` (and optional procedural archives under `raw/reasoning/` and `raw/family/`), plus `Qwen/Qwen3-1.7B` at `models/base/Qwen3-1.7B`:
```bash
# 1. Audit raw splits and build leakage-free validation/test holdouts (5 sacred unseen families quarantined)
python training/audit_data.py
python training/prepare_data.py

# 2. Generate Stage-1 solver-verified multi-domain <think> corpus (5,791 traces across 22 tasks)
python training/build_verified_corpus.py

# 3. Train Stage-1 DFT formatting prior (dft_v2, 240 steps; ckpt-60 used at 0.25x scale for rollout harvesting)
python training/train_dft.py --run dft_v2 --train-file data/train_dft.jsonl --max-steps 240 --lr 1.5e-4 --lora-r 32 --lora-alpha 64 --no-dora --loss-mode dft --tau-floor 0.15 --max-seq-tokens 720 --grad-accum 16

# 4. Harvest 100% pure on-policy verified <think> trajectories (data/train_onpolicy_rft.jsonl, already included in repo!)
python training/build_onpolicy_rft.py --init-adapter models/checkpoints/dft_v2/checkpoint-60 --lora-scale 0.25 --out data/train_onpolicy_rft.jsonl
```
*(Note: The exact 102-row verified on-policy dataset `data/train_onpolicy_rft.jsonl` (`138 KB`) and 146-row 8-class+4-HF pure on-policy dataset `data/train_pure_onpolicy_v5.jsonl` (`209 KB`) are committed directly in `data/`, so Stage-2 training reproduces in **< 5 minutes on a single Kaggle T4 GPU** without needing large external downloads!)*

### Step 3: Stage-2 Pure On-Policy RFT + DFT Training & Tied FP16 Export (`<= 2.0B` Verified)
```bash
python training/train_dft.py --run rft_v3 --train-file data/train_onpolicy_rft.jsonl --max-steps 50 --epochs 3.0 --lr 5e-5 --lora-r 32 --lora-alpha 64 --no-dora --loss-mode dft --tau-floor 0.20 --max-seq-tokens 720 --grad-accum 8 --eval-steps 25 --save-steps 25 --val-limit 120

# Merge into tied FP16 checkpoint (weights/) and assert <= 2,000,000,000 unique parameters + SHA-256 manifest
python training/assert_param_compliance.py --adapter models/adapters/rft_v3 --export-dir weights/
```

### Step 4: Exact Offline Competition Inference, Validation & Scoring
```bash
# Exact organiser CLI contract (100% offline):
python solve.py --input dev_unlabeled.jsonl --output-dir out/ --weights-dir weights/

# Official submission validator & labelled dev scorer:
python validate.py out/predictions.csv dev_unlabeled.jsonl out/generations.jsonl
python evaluate.py logs/dev_eval_out/predictions.csv dev.jsonl --details
```

---

## 4. Complete Open-Weight Model, Dataset & Generator Disclosure

- **Open-Weight Base Model:** `Qwen/Qwen3-1.7B` (`Apache-2.0`, `1,720,574,976` unique tied parameters). Zero external API or teacher LLM distillation was used.
- **Submitted Weights (`weights/model.safetensors`):** SHA-256 `41a8c22f298e928ed04e69a3ff9e4ccfe2a5c0135287951f54f734abd587a6e7` (source `rft_v3` adapter SHA-256 `ab05935ca7ac584d4639a0fd42110c23f9444cc4ebe6a58236e5375ff0d9d325`). Mandatory training logs reside in `logs/` (`train_config.json`, `train_config.yaml`, `log_history.jsonl`, `run_summary.json`).
- **Datasets & Custom Exact-Solver Generators (Full audit in `reports/DATA_DISCLOSURE.md`):**
  1. **Official Starter Kit (`train.jsonl`, Competition PS):** All 8 families (`arith, blood, calendar, coding, direction, scheduling, seating, series`). `dev.jsonl` and `dev_unlabeled.jsonl` were strictly excluded from training.
  2. **Procedural Prompt Pools Re-Solved by Custom Exact Solvers:** `Reasoning-1116k` (public/unrestricted) and `Family_Puzzles_588k` (free redistribution) — raw spoiler rationales rejected; re-solved via 6 deterministic step-by-step solvers (`differences, interleaved, ranking_chain, swaps, coded_kinship, calendar_mod`), holding out `grid, social_lookup, clock, photo, turns` as sacred `unseen` evaluation tasks.
  3. **8 Custom Exact-Solver OOD Aptitude Generators (`training/build_verified_corpus.py`):** `syllogisms`, `coded_inequalities`, `knights_knaves`, `mini_sudoku_4x4`, `venn_inclusion`, `machine_input_output`, `operator_swap_bodmas`, `combinatorics_count`.
  4. **Permissive Public Hugging Face Datasets (Evaluated in `master_v4`/`pure_rft_v5` Ablations):** `MiniMaxAI/SynLogic` (**MIT**), `WildEval/ZebraLogic` (**MIT**), `openai/gsm8k` (**MIT**), `deepmind/aqua_rat` (**Apache-2.0**). *(Non-commercial `Enigmata-Data` CC-BY-NC-4.0 was audited and excluded.)*
