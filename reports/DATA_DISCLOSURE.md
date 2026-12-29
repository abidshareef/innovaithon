# External Data & Synthetic Corpus Disclosure (`Small Brain, Big Reasoning`)

This document provides the complete provenance, OSI licensing verification, filtering rules, and decontamination audit for every dataset used during local training and ablation experiments on `Qwen/Qwen3-1.7B`.

---

## 1. Official Organiser Dataset (`starter_kit.zip`)

- **Path:** `raw/starter/small_brain_big_reasoning_starter_kit/data/`
- **Splits:** `train.jsonl` (`50,000` rows), `dev.jsonl` (`1,000` rows), `dev_unlabeled.jsonl` (`1,000` rows).
- **All 8 Official Organiser Classes Covered (Balanced `6,250` train / `125` dev per class):**
  1. `arith` — Multi-step arithmetic, percentages, rates, work/time, modular word problems.
  2. `blood` — Multi-hop kinship and family-tree deduction.
  3. `calendar` — Day-of-week, leap-year, and date offset modular arithmetic.
  4. `coding` — Alphanumeric cipher/substitution rules and positional letter shifts.
  5. `direction` — 2D compass/turn navigation, Manhattan/Euclidean displacement, relative bearing.
  6. `scheduling` — Ordered day/slot/event constraint-satisfaction puzzles (L1–L3).
  7. `seating` — Linear and circular arrangement constraint-satisfaction puzzles (L1–L3).
  8. `series` — Numeric, alternating, interleaved, and alphanumeric sequence induction.
- **Usage Discipline:** `dev.jsonl` (`1,000` rows) was isolated inside `data/test.jsonl` as a **strictly untouched frozen evaluation split** and was never read during prompt selection, rollout harvesting, or hyperparameter tuning.

---

## 2. User-Supplied Local Procedural Archives

| Archive | Extracted Path | Rows | License (`README.md`) | Role in Pipeline |
|---|---|---:|---|---|
| `Reasoning-1116k.zip` | `raw/reasoning/` | 1,116,000 (12 tasks) | *"May be used, modified and redistributed for any purpose"* | Prompts re-solved via verified step-by-step solvers (`differences`, `interleaved`, `ranking_chain`, `swaps`); **`grid` and `social_lookup` strictly held out as sacred `unseen` evaluation tasks**. |
| `Family_Puzzles_588k.zip` | `raw/family/` | 588,000 (14 tasks) | *"Free to use and redistribute"* | Prompts re-solved via verified step-by-step solvers (`coded_kinship`, `calendar_mod`); **`clock`, `photo`, and `turns` strictly held out as sacred `unseen` evaluation tasks**. |

> **Why raw external `reasoning` strings were rejected:** Auditing `raw/reasoning/generate.py` and `raw/family/generate.py` revealed their `reasoning` targets (median `87–105` chars) are 1-line oracle spoilers that dump hidden generator variables without solving the clues. Training on them directly (`sft_v1`) degraded validation accuracy (`45.2% -> 28.6%`). Only solver-recompiled step-by-step traces and verified on-policy Qwen3-1.7B `<think>` rollouts were retained.

---

## 3. Permissive Public Hugging Face Datasets (`raw/hf_datasets/`)

Every public dataset was license-audited on Hugging Face Hub before download. Non-commercial datasets—specifically **`BytedTsinghua-SIA/Enigmata-Data` (`cc-by-nc-4.0`)**—were **explicitly rejected and never downloaded** to maintain clean commercial/competition compliance.

| Dataset ID | Source URL | Verified License | Downloaded Split & Rows | Mapped Tasks in `train_master_s1` / `train_pure_onpolicy_v5` |
|---|---|---|---:|---|
| `MiniMaxAI/SynLogic` | https://huggingface.co/datasets/MiniMaxAI/SynLogic | **MIT** | `synlogic_easy/train.parquet` (`15,837` rows) | `word_sorting` (`100` S1 / `3` on-policy), `space_reasoning` (`100` S1 / `3` on-policy), `zebra_csp` (`200` S1 / `1` on-policy) |
| `WildEval/ZebraLogic` | https://huggingface.co/datasets/WildEval/ZebraLogic | **MIT** | `mc_mode/test-00000-of-00001.parquet` (`3,259` rows) | `zebra_grid_csp` (`6` pure on-policy multi-attribute logic-grid CSP rollouts; directly targets L3 `scheduling` & `seating`) |
| `openai/gsm8k` | https://huggingface.co/datasets/openai/gsm8k | **MIT** | `main/train-00000-of-00001.parquet` (`7,473` rows) | `gsm8k_math` (`500` S1 / `6` pure on-policy multi-step grade-school & rate word-problem rollouts; targets `arith`) |
| `deepmind/aqua_rat` | https://huggingface.co/datasets/deepmind/aqua_rat | **Apache-2.0** | `raw/train-00000-of-00001.parquet` (`97,467` rows) | `quant_aptitude` (`449` S1 / `5` pure on-policy algebraic/combinatorial aptitude rollouts, stripped of MCQ letter leakage where clean exact numeric answers exist) |

---

## 4. Custom Exact-Solver OOD Aptitude Generators (`training/build_verified_corpus.py`)

To build genuine out-of-distribution (`unseen`) deductive transfer without touching any held-out proxy family (`grid`, `social_lookup`, `clock`, `photo`, `turns`), we authored **8 deterministic Python exact-solver puzzle generators** (`100%` programmatically verified unique answers):

1. `syllogisms` — Categorical set/quantifier deduction (*All / Some / No* premises).
2. `coded_inequalities` — Multi-chain symbolic relational transitivity (`>`, `>=`, `=`, `<`, `<=`).
3. `knights_knaves` — Boolean truth-teller / liar constraint satisfaction (filtered for exact `count_solutions == 1`).
4. `mini_sudoku_4x4` — 4×4 Latin/box constraint propagation with unique cell target.
5. `venn_inclusion` — 2-set and 3-set inclusion-exclusion counting.
6. `machine_input_output` — Multi-pass sorting/shifting rule execution on word-number arrays.
7. `operator_swap_bodmas` — Remapped arithmetic operator evaluation under strict precedence.
8. `combinatorics_count` — Permutations, combinations, handshakes, and restricted arrangements.

---

## 5. Three-Layer Decontamination Audit

All training corpora (`train_dft.jsonl`, `train_master_s1.jsonl`, `train_onpolicy_rft.jsonl`, `train_master_rft_v4.jsonl`, `train_pure_onpolicy_v5.jsonl`, `train_pure_onpolicy_v7.jsonl`) enforce:
1. **Exact Normalized Question Hash Exclusion** against every row in `data/validation.jsonl` (`1,050` rows) and `data/test.jsonl` (`2,900` rows, including all `1,000` `kit/dev.jsonl` rows) — **`0` collisions**.
2. **Delexicalized Structural Hash Exclusion** (stripping numbers, names, and whitespace to catch near-duplicate instances) — **`0` collisions**.
3. **Zero Family Overlap with Sacred `unseen` Proxy Split** (`reasoning/grid`, `reasoning/social_lookup`, `family/clock`, `family/photo`, `family/turns`) — **`0` rows ever included in any training file**.
