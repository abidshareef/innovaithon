# Model Card — `Qwen3-1.7B` + `rft_v3` (Pure On-Policy MaxEnt RFT + Floor-Stabilized DFT)

## 1. Model & Compliance Summary
- **Base Model:** `Qwen/Qwen3-1.7B` (Apache-2.0, `Qwen3ForCausalLM`, 28 layers, GQA 16Q/8KV, untouched in `models/base/Qwen3-1.7B/`).
- **Selected Final Adapter:** `models/final/adapter/` (`rft_v3`, All-Linear LoRA `r = 32, alpha = 64`, `34,865,152` trainable parameters across `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`).
- **Companion 8-Class + 4-HF Pure On-Policy Adapters:** `models/adapters/pure_rft_v5/` (`146` pure on-policy traces across all 8 official classes + `SynLogic`, `ZebraLogic`, `GSM8K`, `AQuA-RAT`, `S = 0.4890`, `80.95%` `Pass@K`) and `models/adapters/ensemble_rft_v6/` (QR-SVD rank-32 subspace merge of `0.65 * rft_v3 + 0.35 * pure_rft_v5`, `S = 0.4934`, `60.0%` `unseen`).
- **Merged Submission Checkpoint:** `models/final/merged_fp16/` (FP16 safetensors, `tie_word_embeddings = True`, **verified exact `1,720,574,976` (`1.721B <= 2.0B` limit) unique & on-disk parameters** in `models/final/merged_fp16/compliance_manifest.json`).
- **Target Task:** *Small Brain, Big Reasoning* (Innov-AI-tion 2027, IIT Hyderabad Elan & nVision 2027) — offline logic & aptitude puzzle solving across **all 8 official classes** (`arith, blood, calendar, coding, direction, scheduling, seating, series`) plus unseen OOD families under `<= 1,024` generated tokens/call, strict `ANSWER: <answer>` extraction (`<= 64` chars), and zero puzzle-text inspection.

## 2. Training & Inference Recipe
1. **Pure On-Policy Concise `<think>` RFT + Floor-Stabilized DFT (`training/train_dft.py`):** Trained strictly on solver-verified, naturally closed `<= 620`-token native Qwen3-1.7B `<think>...</think>\n\nANSWER: <val>` rollouts using $\mathcal{L}_{\text{DFT}}(y_t) = -\max(\operatorname{sg}(p_\theta(y_t)), 0.20)\log p_\theta(y_t)$ (`lr = 5e-5`). Our controlled ablation (`master_v4` vs `pure_rft_v5` & `rft_v3`) proved that excluding off-policy textbook rationales is essential to preserve Qwen3-1.7B's self-correcting scratchpad (`S = 0.6074` vs `0.1072`).
2. **Zero-Prompt-Reading Adaptive Inference (`solve.py`):** Uses one static chat template (`enable_thinking=True`), `ThinkingBudgetProcessor` (injecting `\n</think>\n\n` at token `910` so `ANSWER:` never truncates before `1,024`), and **Two-Wave ReASC-Lite Majority + Answer-Span Confidence Tie-Breaking** (`W1 = 3` fast consensus stop; `W2 = +2` on ties/splits). Auto-selects native **FP16** on `>= 10 GB` VRAM servers and **4-bit NF4** on `4 GB` laptops.

## 3. Verified Local Performance (4-bit NF4 on 4 GB RTX 3050 Laptop)
- **Stratified Validation (`n = 42`):** **`69.05%` Voted Accuracy (`83.33%` `Pass@K`)** vs `45.2%` baseline (`+23.8 pp`); **`>= 50%` on every single one of the 8 official classes (`62.5%` 8-class macro; `100%` `arith` & `series`)**; **`60.0%` on never-trained `unseen` families** (`+60.0 pp` over `0.0%` baseline); **`100.0%` valid `ANSWER:` rate, `0.0%` truncations**; `objective_proxy = 0.6074` (`5.92×` baseline).
- **Untouched Frozen Test (`n = 54`):** **`48.1%` Majority+Conf-Voted Accuracy (`42.6%` pre-registered ReASC, `68.5%` `Pass@K`)** vs `37.0%` baseline (`+11.1 pp`); **`100.0%` valid `ANSWER:` rate, `0.0%` truncations** (vs `83.3%` valid / `16.7%` truncated baseline).

## 4. Reproducible Local Commands

```powershell
# 1. Official Offline Submission Engine (auto-uses 4-bit on 4 GB GPU, pure FP16 on >=10 GB Server GPU)
D:\Qwen\.venv\Scripts\python.exe D:\Qwen\solve.py --input D:\Qwen\logs\dryrun_inputs.jsonl --output-dir D:\Qwen\logs\dryrun_out --weights-dir D:\Qwen\models\final\merged_fp16

# 2. Validate Output Files with Official Organiser Validator
D:\Qwen\.venv\Scripts\python.exe D:\Qwen\raw\starter\small_brain_big_reasoning_starter_kit\validate.py D:\Qwen\logs\dryrun_out\predictions.csv D:\Qwen\logs\dryrun_inputs.jsonl D:\Qwen\logs\dryrun_out\generations.jsonl

# 3. Verify <= 2.0B Tied Parameter Cap & SHA-256 Hashes
D:\Qwen\.venv\Scripts\python.exe D:\Qwen\training\assert_param_compliance.py --adapter D:\Qwen\models\final\adapter --export-dir D:\Qwen\models\final\merged_fp16

# 4. Single-Puzzle Interactive CLI Inference
D:\Qwen\.venv\Scripts\python.exe D:\Qwen\training\inference.py --adapter D:\Qwen\models\final\adapter --question "At a summit of 12 delegates, every delegate shakes hands with every other delegate exactly once. How many handshakes occur? Answer with just the integer."
```
