# Phase 1: Findings and blockers

Every item below was checked against the actual files on 2026-12-28. Raw extracts are in `D:\Qwen\raw\`, and the original ZIPs were left unchanged.

## 1. The local model does not match what the starter kit requires

| | Local `D:\Qwen\Qwen3-ASR-1.7B` | Starter kit requires |
|---|---|---|
| Architecture | `Qwen3ASRForConditionalGeneration` (`model_type: qwen3_asr`) | `AutoModelForCausalLM`: `Qwen/Qwen3-1.7B` |
| Modality | Speech-to-text: a 24-layer audio encoder (128 mel bins) plus a Qwen3 text decoder | Text-only chat LLM |
| Files | 2 safetensors shards, 4.70 GB, chat template for audio | — |

None of the three downloaded models (`Qwen3-ASR-1.7B`, `Qwen3-ASR-0.6B`, `Qwen3-ForcedAligner-0.6B`) is a text LLM. Pulling the text decoder out of the ASR checkpoint is non-standard. Its weights are tuned for transcription, and the organisers' `solve.py` would not load it as `weights/base`.

## 2. The starter kit is a reasoning-puzzle task, not an NDR task

From `small_brain_big_reasoning_starter_kit` (Innov-AI-tion 2027, IIT Hyderabad):

- **Task:** solve logic and aptitude puzzles. The answer is read from the last `ANSWER:` line, which must be one line of 64 characters or fewer.
- **Data:** 50,000 training puzzles and 1,000 dev puzzles across 8 families: arith, blood, calendar, coding, direction, scheduling, seating, series. Each puzzle has `id, family, difficulty, answer_type, question, answer, solution`.
- **Metric:** `seen^0.3 × harder^0.3 × unseen^0.4`. Accuracy is macro-averaged per family, and the **hidden test includes unseen puzzle families**.
- **Constraints:** 2.0B parameters or fewer; 1,024 generated tokens or fewer; no tools or solvers at inference; offline; 120 minutes on an RTX 4000 Ada (20 GB).
- **Organiser baseline** (Qwen3-1.7B): zero-shot 0.245; LoRA SFT on the kit data **0.213** (*"Fine-tuning on this data alone hurts unseen puzzle types"*).

There is **no NDR, delivery, customer-message, Hindi/Tamil or action-schema content** in the starter kit or in either dataset. Following your rule that the starter files are the authority, Phases 2, 6 and 7 must target the puzzle task, not NDR rescue.

## 3. Datasets (first pass; full audit pending)

| Dataset | Rows | Format | Tasks | Licence |
|---|---|---|---|---|
| Starter kit | 50,000 train / 1,000 dev / 1,000 dev_unlabeled | JSONL with `solution` | 8 families | Hackathon PS |
| Reasoning-1116k | 1.08M train / 12k val / 12k test / 12k challenge | JSONL `messages` (chat), final `Answer:` line | 12: differences, alternating, interleaved, grid, ranking, navigation, swaps, assignment, kinship, shared_ancestor, family_lookup, social_lookup | Free for any use; verifier passed |
| Family_Puzzles_588k | 560k train / 14k val / 14k test | JSONL `task, question, reasoning, answer` | 14: in_laws, coded_family, photo, branch, inverse, generation, seating, scheduling, turns, clock, series, substitution, arithmetic, calendar | Free to use; verifier passed |

All three are English, synthetic and procedural, with fictional names, so I don't expect any PII. The external sets use `Answer:`, while the kit's scorer wants `ANSWER:`, so they need reformatting. Both external READMEs warn: *"Check the organizer's rules before using external data."*

## 4. Environment and hardware

| Item | Status |
|---|---|
| GPU | RTX 3050 Laptop, 4,096 MiB total, about 1,460 MiB already used by the desktop, so **about 2.6 GB is free** |
| RAM | 15.8 GB |
| Python | 3.11.9 |
| PyTorch | **2.12.0+cpu (no CUDA)** |
| transformers / peft / trl / bitsandbytes | **Not installed** |
| Disk `D:` | About 30 GB free |

**Feasibility:** QLoRA (4-bit NF4) of a 1.7B model needs about 1.2 GB for weights. On top of that come LoRA, optimiser state and checkpointed activations at sequence length 512–768, so it should just fit in about 2.6 GB. It will be slow (my rough estimate is 0.3–1 sample/s). Generating 1,000 dev puzzles at up to 1,024 tokens each will take hours locally, so iteration will use evaluation subsets.

## 5. The 80% target

On the official objective, 80% is not realistic for a 1.7B model. The organisers' own zero-shot baseline is 0.245, and the hidden test penalises unseen families. 80% per-task accuracy on **in-distribution** families (for example, the Reasoning-1116k validation set) is plausible. I will report both numbers separately and won't present one as the other.
