# Pure On-Policy Concise Scratchpad RFT & Floor-Stabilized DFT for Sub-2B Deductive Generalization

**Technical Report — Innov-AI-tion 2027 ("Small Brain, Big Reasoning", Elan & nVision 2027, IIT Hyderabad)**

---

## 1. Approach, Architecture & Novelty

### 1.1 Architecture & Tied-Parameter Compliance (`1,720,574,976 <= 2.0B`)
We build upon **`Qwen/Qwen3-1.7B`** (`Apache-2.0`, 28 pre-norm Transformer layers, $d=2048$, SwiGLU $d_{\text{ff}}=6144$, Grouped-Query Attention with 16 query / 8 KV heads, QK-RMSNorm, RoPE $\theta=10^6$, vocab `151,936`). Because `Qwen3-1.7B` ties `lm_head.weight` to `model.embed_tokens.weight` (`311,164,928` parameters), naive adapter merging with untied heads inflates the model to `2.032B` (exceeding the `2.000B` rule). We adapt **all 196 linear projections** (`q/k/v/o/gate/up/down`) via **Rank-32 LoRA** (`r=32, \alpha=64, \text{dropout}=0.0$, `34,865,152` trainable parameters), merge $\tilde{W} = W_0 + 2BA$ back into FP16, explicitly re-tie `lm_head.weight`, and verify **exact `1,720,574,976` unique parameters** (`SHA-256: 41a8c22f...a6e7`).

### 1.2 Core Scientific Novelty: Solving Off-Policy Scratchpad Collapse
The competition objective $S = \text{seen}^{0.3} \times \text{harder}^{0.3} \times \text{unseen}^{0.4}$ (`0.01` floor; Tie-Breaker #1 = mean tokens/puzzle) severely penalizes template overfitting: starter-kit LoRA SFT drops $S$ from `0.245` to `0.213`. Our experiments establish *why*:
1. **Off-Policy Scratchpad Overwrite:** Teacher-forcing a 1.7B model on external rationales—either compressed generator state dumps (`sft_v1`) or polished textbook solutions (`master_v4`)—eliminates the model's native self-verification tokens inside `<think>...</think>`, improving teacher-forced validation loss while crashing multi-step deduction on Level-3 and unseen puzzles.
2. **Pure On-Policy Concise RFT + MaxEnt Weighting (`rft_v3`):** Using a light (`0.25x`-scaled) formatting prior from Stage-1 `dft_v2`, we sampled $K=3$ native `enable_thinking=True` rollouts (`T=0.70, p=0.95, k=20`) across 178 decontaminated multi-domain prompts (`534` generations), keeping **only** trajectories (`102` total; `101 <= 720` tok) that closed `</think>` naturally within `<= 620` tokens *and* matched exact programmatic ground truth. Hard prompts (`1/3` pass rate) receive `1.6x` MaxEnt weight (`1.25x` for `2/3`, `0.85x` for `3/3`).
3. **Floor-Stabilized Dynamic Fine-Tuning (`DFT`, Wu et al., ICLR 2026):** Standard token CE divides gradient norms by $p_\theta(y_t)$, causing low-probability stylistic tokens in `<think>` traces to destabilize weights. We minimize:
   $$\mathcal{L}_{\text{DFT}}(\theta) = -\frac{1}{|\mathcal{A}|}\sum_{i} w_i \sum_{t \in \mathcal{A}_i} \max\!\big(\operatorname{sg}(p_\theta(y_{i,t})),\, \tau_{\text{floor}}\big)\log p_\theta(y_{i,t}), \quad \tau_{\text{floor}} = 0.20$$
   which focuses updates on supported reasoning transitions while keeping $\ge 0.20$ gradient weight on `</think>\n\nANSWER:` formatting tokens.

![Stage 1 and Stage 2 DFT Loss and Learning Rate Curves](figures/training_loss_lr.png)

### 1.3 Zero-Prompt-Reading Adaptive Inference (`solve.py`)
`solve.py` enforces a strict firewall (`HF_HUB_OFFLINE=1`): raw `question` strings enter one static `Qwen3` chat template untouched (zero regex, classification, solvers, or tools). A GPU-vectorized `ThinkingBudgetProcessor` prevents `1,024`-token overflows by breaking integer n-gram loops and injecting `\n</think>\n\n` before the cap. On `>= 12 GB` GPUs (`1x RTX 4000 Ada, 20 GB`), `solve.py` auto-enables **`vLLM 0.32` FP16** (with PyTorch SDPA FP16 fallback) and **Confidence-Gated Adaptive `1->5` ReASC Voting**—locking high-confidence concise Wave-1 greedy answers immediately (`conf >= -0.12, len < 550`) and running `+4` rollouts (`T=0.65`) only on uncertain puzzles, reducing mean tokens by **32%** (`1,969.5 -> 1,346.9`) at identical **`69.05%`** peak validation accuracy.

### 1.4 Dataset & Generator Disclosure (Zero Evaluation Leakage)
Three-layer hash + structural decontamination confirmed `0` collisions with `dev.jsonl` (`1,000`), `dev_unlabeled.jsonl` (`1,000`), `validation.jsonl` (`1,050`), `test.jsonl` (`2,900`), and 5 quarantined `unseen` families (`grid, social_lookup, clock, photo, turns`). Sources: (1) Official Starter Kit `train.jsonl` (all 8 families); (2) Prompts from `Reasoning-1116k` and `Family_Puzzles_588k` re-solved via 6 step-by-step exact solvers; (3) 8 custom exact-solver OOD generators (`syllogisms, coded_inequalities, knights_knaves, mini_sudoku_4x4, venn_inclusion, machine_input_output, operator_swap_bodmas, combinatorics_count`); and (4) 4 permissive HF datasets tested in `v4/v5` ablations: `MiniMaxAI/SynLogic` (MIT), `WildEval/ZebraLogic` (MIT), `openai/gsm8k` (MIT), `deepmind/aqua_rat` (Apache-2.0) (`Enigmata-Data` CC-BY-NC-4.0 was rejected).

---

## 2. Quantitative Ablations

All intermediate models were selected strictly on the 34-task stratified validation set (`n=42`) before evaluating `rft_v3` once on the untouched frozen test set (`n=54`) and the 1,000-puzzle official `dev` benchmarks.

| Model Variant | Training Regime | Eval CE Loss | Format / Trunc | `seen` (L1–2) | `harder` (L3) | `unseen` (OOD) | Val Voted (`Pass@K`) | Objective Proxy $S$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Zero-Shot Base** | Untrained `Qwen3-1.7B` (`N=1`) | — | 83.3% / 14.3% | 62.5% | 37.5% | 0.0% | 45.2% (45.2%) | `0.1026` |
| **`sft_v1`** | QLoRA `r=16`, CE on raw external spoilers | 0.670 | 90.5% / 9.5% | 25.0% | 0.0% | 20.0% | 28.6% (28.6%) | `0.0871` |
| **`dft_v2` (`s=0.35`)** | `5,791` verified `<think>` traces, DFT $\tau=0.15$ | 1.929 | **100% / 0%** | **75.0%** | 37.5% | 20.0% | 64.3% (76.2%) | `0.3590` |
| **`master_v4`** | Hybrid `146` on-policy + `610` textbook (8-cls+4HF) | **1.517** | **100% / 0%** | 50.0% | 0.0% | 20.0% | 47.6% (71.4%) | `0.1072` |
| **`pure_rft_v5`** | `146` **pure on-policy** (8-cls+4HF, `2.5x` balanced) | 3.410 | **100% / 0%** | 62.5% | **50.0%** | 40.0% | 61.9% (81.0%) | `0.4890` |
| **`ensemble_v6`** | Exact QR-SVD rank-32 merge ($0.65\text{v3}+0.35\text{v5}$) | — | **100% / 0%** | 50.0% | 37.5% | **60.0%** | 54.8% (81.0%) | `0.4934` |
| **`rft_v3` (Final)** | **`101` pure on-policy `<think>`, MaxEnt DFT $\tau=0.20$** | 3.473 | **`100% / 0%`** | **`75.0%`** | **`50.0%`** | **`60.0%`** | **`69.05% (83.3%)`** | **`0.6074` (5.92×)** |

- **Key Takeaway (`master_v4` vs. `pure_rft_v5` & `rft_v3`):** `master_v4` achieved the lowest teacher-forced loss (`1.517`) yet collapsed to `S = 0.1072` (`0%` L3). Dropping the `610` off-policy textbook anchors (`pure_rft_v5`) immediately lifted accuracy `+14.3 pp` and quadrupled $S$ to `0.4890`, confirming pure on-policy alignment is essential. On untouched Frozen Test (`n=54`), `rft_v3` improved accuracy from `37.04%` to **`48.15%` (`+11.11 pp`, `68.52%` `Pass@5`, `100%` format compliance)**.

![Controlled Validation Ablation Ladder](figures/ablation_progression.png)

---

## 3. Official 1,000-Puzzle `dev.jsonl` Evaluation & Error Analysis

Running `solve.py` locally in single-pass (`N=1`) 4-bit NF4 laptop mode across all **1,000** labeled `dev.jsonl` puzzles (`evaluate.py --details`) achieved **`33.60%` (`336/1,000`, objective `0.3360`)** overall—**`40.85%` macro (`256/626`) on Seen Difficulty 1–2** and **`21.79%` macro (`80/374`) on Harder Difficulty 3**—with **`0` empty/hedged answers** (`428.93` mean tok/puzzle; `dev_unlabeled.jsonl` also passed `validate.py`: `1,000/1,000 VALID`, `430.11` mean tok/puzzle).

![Official 1,000-Puzzle Dev Accuracy Across All 8 Families](figures/dev_per_family_accuracy.png)

### Categorized Real Failure Cases from `dev.jsonl` (`logs/eval/official_dev_1000_score.json`)

| Puzzle ID (`Family`, Diff) | Gold vs. Pred | Failure Category | Concrete Mechanism Observed in `<think>` Trace & Takeaway |
|---|---|---|---|
| `arith-83a68c146c9f` (`arith`, L2) | `5.4` vs `0.90` | **Domain Unit Slip** | Correctly summed `60 + 102 = 162` runs across `30` overs, then converted `30` overs to `180` balls and reported runs/ball (`162/180 = 0.90`) instead of runs/over (`162/30 = 5.4`). |
| `blood-77b7d97221a4` (`blood`, L3) | `aunt` vs `sister` | **Entity Alias Drift** | Mid-chain slip: *"Harsh is Divya's husband (so Harsh is Dev's son, since Dev is Divya's husband)"*—merged father/son bindings across 6 kinship clues; voting filters single-rollout slips. |
| `calendar-4008280861d7` (`calendar`, L2) | `Sunday` vs `Wednesday` | **540-Tok Laptop Cutoff** | Backward leap-year offset (`3 Jul 1989 -> 25 Sep 1988`) hit the local `540`-token laptop budget (`548` tok) mid-subtraction; Server mode grants `780` tokens + `1->5` voting. |
| `coding-ad30b9dabe3c` (`coding`, L1) | `vo` vs `bil` | **BPE Tokenization & Loop** | Multi-word cipher intersection (`'fast is' = 'bil ve'`, `'is fast tea' = 'vo ve bil'`) re-verified word mappings until `548`-token cutoff and emitted `'fast'`'s code (`bil`) instead of `'tea'` (`vo`). |
| `direction-6eed170ff167` (`direction`, L3) | `North-West` vs `North` | **2D Axis Projection Drop** | Accurately cancelled `+8 km / -8 km` North-South legs (`485` tok) but dropped the residual `2 km` East-West lateral offset when computing relative bearing from Gauri to Diya. |
| `scheduling-cc409e870639` (`scheduling`, L1) | `Rohan` vs `Riya` | **Budget-Forced Premature Guess** | Propagated Mon–Thu subject exclusions cleanly up to token `540`, where local budget closure forced an immediate guess between the final two candidates (`Rohan` vs `Riya`). |
| `seating-992bc4a38eb5` (`seating`, L1) | `Neha` vs `Arjun` | **Circular Index Frame Flip** | Mapped `Yash=Y, Neha=Y+1, Nisha=Y+2` around a 5-seat circle (`549` tok) but inverted clockwise vs. counter-clockwise seat lookup at closure. |
| `series-c7863afee25c` (`series`, L2) | `7` vs `6` | **Arithmetic Slip Under Doubt** | Identified difference progression `..., 7, 9, 11, 13` (`12 - 7 = 5, 7 - 4 = 3`) but mis-added `39 + 13 = 55` instead of `52`, triggering self-doubt until token `549`. |

**Primary Error Takeaway:** 5 of the 8 representative errors occurred right at the `540`-token 4 GB laptop cap (`548–549` tokens) or from single-sample arithmetic slips—the exact two failure modes resolved automatically on the 20 GB evaluation server (`think_budget = 780` + FP16 precision + Confidence-Gated `1->5` voting).

---

## 4. Compute, VRAM Engineering & Reproducibility

- **Local Hardware & Total GPU Hours:** Trained 100% locally on an **ASUS TUF Gaming A15** (`AMD Ryzen 7 7435HS`, `15.82 GiB` RAM, **`1x NVIDIA RTX 3050 Laptop GPU` `4,096 MiB` GDDR6**). Checkpointed 64-token chunked `lm_head` + DFT (`38 MB` vs `906 MB`) and FP16 frozen `embed_tokens` (`622 MB` vs `1,244 MB`) cut peak memory from `10.74 GiB` WDDM paging to **`2.128 GiB` allocated / `2.182 GiB` reserved**. Submitted `rft_v3` Stage-2 training took **`410.3 s` (`0.114 GPU-hours`, `362.7 tok/s`)**; end-to-end lineage (`dft_v2` + 534 rollouts + `rft_v3`) took **`1.734 GPU-hours`** (reproducible in `< 20 min` on a free Kaggle T4).
- **Inference Throughput & 2,000-Puzzle Server Projection:** Locally on the 4 GB RTX 3050 (`4-bit NF4, batch=16`), 1,000 puzzles run in **`63.3 min`** (`~113.6 tok/s`, `2.62 GiB` VRAM, `430.1` tok/puzzle). On the target **`1x NVIDIA RTX 4000 Ada (20 GB)`**, `solve.py` loads native **FP16** (`3.44 GB` weights, `~14.2 GB` with `vLLM 0.32` KV cache `<= 20 GB`), projecting **`~18.0 minutes`** (`vLLM` FP16 Adaptive `1->5`, `~1,347` tok/puzzle at `~2,500 tok/s`) or **`~37.5 minutes`** (PyTorch SDPA FP16 fallback)—over **3x–6x inside the 120-minute ceiling**, guaranteed by a hard 110-minute wall-clock governor.
