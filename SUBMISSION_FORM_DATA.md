# Submission Form Cheat-Sheet — Innov-AI-tion 2027 ("Small Brain, Big Reasoning", IIT Hyderabad)

Copy-paste directly into the official submission form. Every hash and parameter figure below is cross-checked 100% identically across `out/run_info.json`, `logs/dev_eval_out/run_info.json`, `logs/run_summary.json`, `logs/config.json`, and `models/final/merged_fp16/compliance_manifest.json`.

---

## 1. Exact Parameter Count & Weight SHA-256 Hashes (100% Match Required)

- **Total Unique Inference Parameters (`n_params`, tied embeddings counted once):**
  ```text
  1720574976
  ```
  *(Formatted: `1,720,574,976` — `279,425,024` below the `2,000,000,000` hard cap; `tie_word_embeddings = true`.)*

- **Exact `weight_sha256` Dictionary (from `out/run_info.json` and `logs/run_summary.json`):**
  ```json
  {
    "model.safetensors": "41a8c22f298e928ed04e69a3ff9e4ccfe2a5c0135287951f54f734abd587a6e7"
  }
  ```
  - Plain SHA-256 string for `weights/model.safetensors` (`3,441,185,296` bytes, merged tied FP16):
    ```text
    41a8c22f298e928ed04e69a3ff9e4ccfe2a5c0135287951f54f734abd587a6e7
    ```
  - Companion supporting files inside `weights/` (if requested):
    - `config.json`: `169d1fe7ff4d03083f863ef8bb9bbbc5395406395890963e9010996802f63b19`
    - `tokenizer.json`: `be75606093db2094d7cd20f3c2f385c212750648bd6ea4fb2bf507a6a4c55506`
    - `tokenizer_config.json`: `b3d4aae9670f7c2de3e3b32675b0118e7e7b517544f5ab32efe04bd74f2238c1`
    - `chat_template.jinja`: `51fa65c79bb57f058dc7ef8734884bd325fe9d45bb03a61bfef59785d3bc2da9`
    - `generation_config.json`: `b5fbb516f840d7b68e32fa500d1a0651ab8904349c7278855dd23b946c76a54f`
  - Source unmerged `rft_v3` LoRA-32 adapter (`models/final/adapter/adapter_model.safetensors`, `139,512,976` bytes, `34,865,152` params — already merged into `weights/model.safetensors`):
    ```text
    ab05935ca7ac584d4639a0fd42110c23f9444cc4ebe6a58236e5375ff0d9d325
    ```

---

## 2. Official Validator, Dev Score Breakdown, Tie-Breaker Tokens & Projected Runtime

- **Exact Inference CLI Verified Offline:**
  ```bash
  python solve.py --input dev_unlabeled.jsonl --output-dir out/ --weights-dir weights/
  ```
- **Official Submission Validator (`validate.py out/predictions.csv dev_unlabeled.jsonl out/generations.jsonl`):**
  - Status: **`VALID` (Exit Code `0`)** — `rows=1000 expected=1000 empty_answers=0` (`0` hedged/malformed answers).
  - **Mean Generated Tokens / Puzzle (Tie-Breaker #1):** **`430.11` tokens/puzzle** on `dev_unlabeled.jsonl` (`428.93` tokens/puzzle on labeled `dev.jsonl`; **`1,346.9` tokens/puzzle** in Server Confidence-Gated Adaptive `1->5` voting mode).
- **Official Labeled `dev.jsonl` Score (`evaluate.py logs/dev_eval_out/predictions.csv dev.jsonl --details`, 1,000 puzzles, Local 4-Bit Single-Pass `N=1`):**
  - **Official `OBJECTIVE` / Overall Accuracy:** **`0.3360` (`336 / 1,000 = 33.60%`)**
  - **Difficulty 1–2 (`Seen` Tier, `n=626`):** **`40.85%` macro** (`256 / 626`)
  - **Difficulty 3 (`Harder` Tier, `n=374`):** **`21.79%` macro** (`80 / 374`)
  - **Per-Family Exact-Match (`125` puzzles each):**
    - `arith`: `78/125 = 62.40%` (`69.05%` L1–L2, `48.78%` L3)
    - `calendar`: `57/125 = 45.60%` (`57.32%` L1–L2, `23.26%` L3)
    - `scheduling`: `45/125 = 36.00%` (`41.67%` L1–L2, `24.39%` L3)
    - `series`: `40/125 = 32.00%` (`50.00%` L1–L2, `13.11%` L3)
    - `blood`: `39/125 = 31.20%` (`36.99%` L1–L2, `23.08%` L3)
    - `seating`: `33/125 = 26.40%` (`30.95%` L1–L2, `17.07%` L3)
    - `direction`: `30/125 = 24.00%` (`25.35%` L1–L2, `22.22%` L3)
    - `coding`: `14/125 = 11.20%` (`15.48%` L1–L2, `2.44%` L3)
- **Multi-Sample Generalization Benchmarks (Server Voting Mode on `rft_v3`):**
  - Stratified 34-Task Validation (`n=42`): **`69.05%` Voted (`83.33%` `Pass@K`), `60.00%` Unseen (`+60.0 pp`), `S = 0.6074` (`5.92x` baseline `0.1026`)**.
  - Untouched Frozen Multi-Domain Test (`n=54`): **`48.15%` Majority-Voted (`+11.11 pp` over `37.04%` baseline; `68.52%` `Pass@5`)**.
- **Runtime & Hardware Footprint:**
  - **Training Hardware & GPU Hours:** `1x NVIDIA GeForce RTX 3050 Laptop GPU (4.0 GB GDDR6, 2.128 GiB peak VRAM)` + `AMD Ryzen 7 7435HS`; **`0.114 GPU-hours` (`410.3 s`)** for submitted Stage-2 `rft_v3` (**`1.734 GPU-hours`** full Stage-1 + Rollout Harvest + Stage-2 lineage).
  - **Measured Local 1,000-Puzzle Inference Runtime (4 GB Laptop, 4-bit NF4):** `3,796.4 s` (`63.27 min` on `dev_unlabeled.jsonl`) / `4,242.2 s` (`70.70 min` on `dev.jsonl`).
  - **Projected 2,000-Puzzle Hidden-Test Server Runtime (`1x NVIDIA RTX 4000 Ada, 20 GB`):** **`~18.0 minutes`** in `vLLM 0.32` FP16 Adaptive `1->5` mode (`~14.2 GB` VRAM `<= 20 GB`), or **`~37.5 minutes`** in PyTorch SDPA FP16 fallback (`~7.8 GB` VRAM), guarded by a hard `110-minute` wall-clock cutoff (`<< 120-minute` limit).

---

## 3. Complete Models, Datasets & Generators Disclosure (Copy-Paste Block)

```text
Base Open-Weight Model:
- Qwen/Qwen3-1.7B (Apache-2.0, 1,720,574,976 unique tied parameters; no external LLM APIs or teacher distillation used).

Datasets & Custom Exact-Solver Generators Used:
1. Official Competition Starter Kit (data/train.jsonl, 8 official puzzle families; dev.jsonl & dev_unlabeled.jsonl strictly excluded from training).
2. Reasoning-1116k (Public / unrestricted redistribution) & Family_Puzzles_588k (Free redistribution) — raw explanations excluded; prompts re-solved via 6 deterministic Python step-by-step exact solvers (differences, interleaved, ranking_chain, swaps, coded_kinship, calendar_mod), with 5 families (grid, social_lookup, clock, photo, turns) strictly quarantined as never-trained unseen evaluation tasks.
3. 8 Custom Deterministic Python Exact-Solver Aptitude Generators (training/build_verified_corpus.py): syllogisms, coded_inequalities, knights_knaves, mini_sudoku_4x4, venn_inclusion, machine_input_output, operator_swap_bodmas, combinatorics_count.
4. On-Policy Rollout Corpus (data/train_onpolicy_rft.jsonl, 102 trajectories): Self-generated by local Qwen3-1.7B in native <think> mode and filtered by programmatic exact-match verifiers.
5. Permissive Public Hugging Face Datasets Evaluated in Documented Ablations (master_v4 / pure_rft_v5): MiniMaxAI/SynLogic (MIT), WildEval/ZebraLogic (MIT), openai/gsm8k (MIT), deepmind/aqua_rat (Apache-2.0). (Non-commercial BytedTsinghua-SIA/Enigmata-Data CC-BY-NC-4.0 was audited and excluded.)
```

---

## 4. Git Audit & Exact Commands to Commit, Push Privately, and Get Your Final Commit Hash

- **Pre-Commit Audit Verified:** `.gitignore` excludes all `.safetensors`/`.bin`/`.zip`/`.parquet` weights, `.venv/`, `raw/`, `models/`, `weights/`, and `IITH_REASONING_VIDEO_HANDOFF.zip`. **Zero tracked/untracked Git-visible files exceed `5 MB` (well below GitHub's `95 MB` / `100 MB` limit).**

Run these exact commands when you are ready to push to your **private** GitHub repository:

```powershell
cd D:\Qwen
git status
git add .
git commit -m "Final submission: Qwen3-1.7B Pure On-Policy RFT + Floor-Stabilized DFT (1.721B tied)"
git remote add origin https://github.com/<YOUR-USERNAME>/<YOUR-PRIVATE-REPO>.git
git push -u origin main
git rev-parse HEAD
```
Copy the 40-character SHA printed by `git rev-parse HEAD` into the **Commit Hash** field of the submission form.

---

## 5. Manual Checklist Before Clicking Submit
1. **Upload `D:\Qwen\weights\` Contents (`model.safetensors` + `config.json` + `tokenizer*` + `chat_template.jinja` + `generation_config.json`)** to a **fixed-version** Hugging Face Model repo (pin commit revision URL) or Kaggle Dataset/Model Version, so `--weights-dir weights/` downloads those files directly into `weights/`.
2. **Invite the Official Organiser GitHub Collaborator Account** (per Problem Statement instructions) to your **private** GitHub repository.
3. **Export `docs/TECHNICAL_REPORT.md` to PDF (`<= 4` pages)** (e.g., via VS Code Markdown PDF / Pandoc / Typora; figures in `docs/figures/` link relatively).
4. **Upload the `<= 3:00` Demo Video** (using `docs/DEMO_VIDEO_SCRIPT.md` + `IITH_REASONING_VIDEO_HANDOFF.zip`) and paste the viewable link into the submission form.
