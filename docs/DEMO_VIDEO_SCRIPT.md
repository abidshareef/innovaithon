# Demo Video Script — *Small Brain, Big Reasoning* (Target Runtime: `2:45` / Strictly `< 3:00`)

**Competition:** Innov-AI-tion 2027 · Elan & nVision 2027, IIT Hyderabad (Epoch, AI/ML Club of IITH)  
**Target Speaking Pace:** ~145 words/minute (`~398` words total -> **`2 minutes 45 seconds`**, leaving a safe 15-second buffer under the 3:00 hard cap).

---

## `0:00 – 0:35` | Act 1: The Sub-2B Generalization Paradox & Core Novelty (35s)

- **[ON-SCREEN VISUAL `0:00–0:12`]:** *Dark `#030508` canvas. Bold cyan counter locks at `1,720,574,976 / 2,000,000,000 Unique Parameters`. Split-bar pops up (`10_VIDEO_ASSETS/02_baseline_vs_final.png`): starter-kit LoRA SFT drops `0.245 -> 0.213`, while our `rft_v3` surges `5.92x` (`0.1026 -> 0.6074`) and `0% -> 60%` on Unseen families.*
- **NARRATION (`0:00–0:18`):**  
  "In IIT Hyderabad's *Small Brain, Big Reasoning* challenge, the goal isn't memorizing puzzle templates — it's generalizing under two billion parameters to harder and completely unseen puzzle families, scored by a ruthless geometric mean. In fact, standard LoRA fine-tuning on fifty thousand puzzles actually makes unseen reasoning *worse*."
- **[ON-SCREEN VISUAL `0:18–0:35`]:** *Show `10_VIDEO_ASSETS/14_ablation_study.png` highlighting `master_v4` (`eval_loss = 1.517`, `S = 0.1072`) vs `rft_v3` (`S = 0.6074`).*
- **NARRATION (`0:18–0:35`):**  
  "Across ten controlled experiments on `Qwen3-1.7B`, we proved why: off-policy textbook explanations achieve lower cross-entropy loss, yet overwrite the model's native self-correcting `<think>` scratchpad. Training strictly on the model's *own* solver-verified `<think>` rollouts multiplied our geometric objective proxy nearly six-fold — entirely on a four-gigabyte laptop GPU."

---

## `0:35 – 1:25` | Act 2: 4 GB VRAM Engineering, Pure On-Policy RFT + DFT, & Adaptive Inference (50s)

- **[ON-SCREEN VISUAL `0:35–0:52`]:** *Show `10_VIDEO_ASSETS/11_memory_usage.png` (`10.74 GB` WDDM spill -> `2.13 GB` physical GDDR6) + code callout from `training/train_dft.py` (64-token chunked `lm_head` + FP16 frozen embeddings).*
- **NARRATION (`0:35–0:52`):**  
  "First, to train Rank-32 All-Linear LoRA across all 196 projection matrices on a 4-gigabyte RTX 3050 Laptop, we replaced full-sequence vocabulary logits with checkpointed 64-token chunks and kept 311 million frozen embeddings in FP16 — cutting memory from 10.7 gigabytes of paged spill down to 2.13 gigabytes."
- **[ON-SCREEN VISUAL `0:52–1:10`]:** *Show `10_VIDEO_ASSETS/08_training_pipeline.png` & `04_training_loss.png` (3-layer decontamination -> 534 on-policy rollouts -> Floor-Stabilized DFT $\tau=0.20$).*
- **NARRATION (`0:52–1:10`):**  
  "Next, we quarantined five sacred unseen puzzle families, built deterministic Python exact solvers across 22 tasks, and harvested concise native `<think>` rollouts from `Qwen3-1.7B` itself. We optimized with Floor-Stabilized Dynamic Fine-Tuning — weighting token gradients by $\max(p_t, 0.20)$ so rare phrasing tokens never destabilize reasoning."
- **[ON-SCREEN VISUAL `1:10–1:25`]:** *Show `10_VIDEO_ASSETS/09_inference_pipeline.png` (Zero-Prompt-Reading Firewall + Confidence-Gated `1->5` ReASC Voting).*
- **NARRATION (`1:10–1:25`):**  
  "At inference, `solve.py` enforces zero puzzle-text inspection: raw questions enter one static template offline, while Confidence-Gated Adaptive `1-to-5` voting cuts generated tokens by 32 percent — directly optimizing Tie-Breaker Number One."

---

## `1:25 – 2:05` | Act 3: Live Offline `solve.py` Execution & Official Validator Passing (40s)

- **[ON-SCREEN VISUAL `1:25–1:45`]:** *Screen recording / terminal card (`08_SCREENSHOTS/09_VALIDATION/01_official_validate_py_1000_valid.png` & `02_out_run_info_json.png`): running `python solve.py --input dev_unlabeled.jsonl --output-dir out/ --weights-dir weights/` with `HF_HUB_OFFLINE=1`.*
- **NARRATION (`1:25–1:45`):**  
  "Here is the exact offline submission command running against `weights/` — our merged, re-tied FP16 checkpoint verified at `1,720,574,976` unique parameters, saving 311 million parameters by preserving tied embeddings. Across all one thousand hidden-format puzzles in `dev_unlabeled.jsonl`, `solve.py` answers one thousand out of one thousand with zero empty or hedged lines."
- **[ON-SCREEN VISUAL `1:45–2:05`]:** *Show `10_VIDEO_ASSETS/16_model_demonstration.png` side-by-side `<think>` trace + `validate.py` printing `rows=1000 expected=1000 empty_answers=0 | mean 430.1 generated tokens/puzzle | VALID`.*
- **NARRATION (`1:45–2:05`):**  
  "The official validator passes with exit code zero at just 430.1 mean tokens per puzzle — and on puzzles where untrained `Qwen3-1.7B` loops past the 1,024-token cap, `rft_v3` self-verifies concisely inside `<think>` and emits a clean single-line `ANSWER:`."

---

## `2:05 – 2:45` | Act 4: Dev Results, Ablations, Error Insight & Reproducibility Wrap-Up (40s)

- **[ON-SCREEN VISUAL `2:05–2:25`]:** *Show `10_VIDEO_ASSETS/03_category_accuracy.png` (`33.60%` overall / `40.85%` Seen L1–L2 across 1,000 labeled `dev.jsonl` puzzles in 1-pass 4-bit laptop mode; `62.4%` `arith`, `45.6%` `calendar`, `36.0%` `scheduling`) alongside `15_generalization_comparison.png` (`69.05%` stratified validation, `83.3%` `Pass@K`, `60%` unseen).*
- **NARRATION (`2:05–2:25`):**  
  "Even in single-pass 4-bit laptop mode across all one thousand labeled dev puzzles, `rft_v3` reaches 33.6 percent overall and 40.9 percent on Difficulty 1 and 2 — hitting 62.4 percent on arithmetic and 45.6 percent on calendar — while multi-sample validation reaches 69.1 percent accuracy, 83.3 percent Pass-at-K, and 60 percent on unseen families."
- **[ON-SCREEN VISUAL `2:25–2:45`]:** *Show `10_VIDEO_ASSETS/13_runtime_comparison.png` (`~18.0 min` projected for 2,000 hidden puzzles on `20 GB RTX 4000 Ada`) + final SHA-256 verification card (`41a8c22f...a6e7`).*
- **NARRATION (`2:25–2:45`):**  
  "Our error audit shows most remaining misses occur at our 540-token laptop cap on Level-3 circular seating and cipher puzzles — where the 20-gigabyte RTX 4000 Ada server automatically unlocks FP16 precision and 1-to-5 voting in an estimated 18 minutes for two thousand puzzles. Every script, dataset disclosure, and SHA-256 digest is verified and ready to reproduce."
