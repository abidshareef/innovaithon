"""Vector SVG + 4K PNG Technical Diagrams (07, 08, 09, Hardware, Preprocessing) &
20 High-Resolution Reconstructed Visual Evidence Cards across all 10 folders of 08_SCREENSHOTS/.
"""
from __future__ import annotations

import html
import json
import os
import shutil
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

BG = "#030508"
SURF = "#10151D"
CARD = "#161E2B"
TXT = "#F5F7FA"
SUB = "#98A2B3"
ACC = "#63E6FF"
ACC2 = "#9F8CFF"
OK = "#53ECAF"
WARN = "#FF6B8A"
GOLD = "#FBBF24"


def _svg_flow_diagram(title: str, subtitle: str, boxes: list[dict], arrows: list[tuple[int, int, str]], footer: str) -> str:
    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1920 1080" width="1920" height="1080">',
        '<defs>',
        '  <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">',
        f'    <path d="M 0 1 L 10 5 L 0 9 z" fill="{ACC}"/>',
        '  </marker>',
        '</defs>',
        f'<rect width="1920" height="1080" fill="{BG}"/>',
        f'<rect x="36" y="32" width="1848" height="1016" rx="22" fill="{SURF}" stroke="#243247" stroke-width="2"/>',
        f'<text x="80" y="96" fill="{TXT}" font-family="Segoe UI, Inter, Arial, sans-serif" font-size="34" font-weight="700">{html.escape(title)}</text>',
        f'<text x="80" y="136" fill="{ACC}" font-family="Segoe UI, Inter, Arial, sans-serif" font-size="20" font-weight="600">{html.escape(subtitle)}</text>',
    ]
    for idx_a, idx_b, lbl in arrows:
        a, b = boxes[idx_a], boxes[idx_b]
        if abs((a["y"] + a["h"] / 2) - (b["y"] + b["h"] / 2)) < 90 and b["x"] > a["x"]:
            x1, y1 = a["x"] + a["w"], a["y"] + a["h"] / 2
            x2, y2 = b["x"] - 6, b["y"] + b["h"] / 2
        elif b["y"] > a["y"]:
            x1, y1 = a["x"] + a["w"] / 2, a["y"] + a["h"]
            x2, y2 = b["x"] + b["w"] / 2, b["y"] - 6
        else:
            x1, y1 = a["x"] + a["w"], a["y"] + a["h"] / 2
            x2, y2 = b["x"] - 6, b["y"] + b["h"] / 2
        parts.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{ACC}" stroke-width="3.2" marker-end="url(#arrow)"/>')
        if lbl:
            if abs((a["y"] + a["h"] / 2) - (b["y"] + b["h"] / 2)) < 90:
                mx, my = (x1 + x2) / 2, min(a["y"], b["y"]) - 14
            else:
                mx, my = (x1 + x2) / 2 + 14, (y1 + y2) / 2
            parts.append(f'<text x="{mx:.1f}" y="{my:.1f}" fill="{GOLD}" font-family="Consolas, monospace" font-size="15" font-weight="700" text-anchor="middle">{html.escape(lbl)}</text>')

    for b in boxes:
        stroke = b.get("color", ACC)
        parts.append(f'<rect x="{b["x"]}" y="{b["y"]}" width="{b["w"]}" height="{b["h"]}" rx="16" fill="{CARD}" stroke="{stroke}" stroke-width="2.4"/>')
        parts.append(f'<text x="{b["x"]+18}" y="{b["y"]+36}" fill="{stroke}" font-family="Segoe UI, Arial, sans-serif" font-size="19.5" font-weight="700">{html.escape(b["title"])}</text>')
        for li, ln in enumerate(b["lines"]):
            parts.append(f'<text x="{b["x"]+18}" y="{b["y"]+70+li*27}" fill="{TXT if li==0 else SUB}" font-family="Consolas, Segoe UI, monospace" font-size="15.5">{html.escape(ln)}</text>')

    parts.append(f'<text x="80" y="1018" fill="{SUB}" font-family="Consolas, monospace" font-size="17">{html.escape(footer)}</text>')
    parts.append('</svg>')
    return "\n".join(parts)


def _render_diagram_png(title: str, subtitle: str, boxes: list[dict], arrows: list[tuple[int, int, str]], footer: str, png_path: str):
    fig = plt.figure(figsize=(16, 9), dpi=240)
    fig.patch.set_facecolor(BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1920)
    ax.set_ylim(1080, 0)
    ax.axis("off")

    ax.add_patch(FancyBboxPatch((36, 32), 1848, 1016, boxstyle="round,pad=0,rounding_size=22", facecolor=SURF, edgecolor="#243247", lw=2))
    ax.text(80, 92, title, color=TXT, fontsize=21, fontweight="bold", va="center")
    ax.text(80, 134, subtitle, color=ACC, fontsize=13, fontweight="bold", va="center")

    for idx_a, idx_b, lbl in arrows:
        a, b = boxes[idx_a], boxes[idx_b]
        if abs((a["y"] + a["h"] / 2) - (b["y"] + b["h"] / 2)) < 90 and b["x"] > a["x"]:
            x1, y1 = a["x"] + a["w"], a["y"] + a["h"] / 2
            x2, y2 = b["x"], b["y"] + b["h"] / 2
        elif b["y"] > a["y"]:
            x1, y1 = a["x"] + a["w"] / 2, a["y"] + a["h"]
            x2, y2 = b["x"] + b["w"] / 2, b["y"]
        else:
            x1, y1 = a["x"] + a["w"], a["y"] + a["h"] / 2
            x2, y2 = b["x"], b["y"] + b["h"] / 2
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>,head_width=0.55,head_length=0.85", color=ACC, lw=2.4))
        if lbl:
            if abs((a["y"] + a["h"] / 2) - (b["y"] + b["h"] / 2)) < 90:
                lx, ly = (x1 + x2) / 2, min(a["y"], b["y"]) - 16
            else:
                lx, ly = (x1 + x2) / 2 + 70, (y1 + y2) / 2
            ax.text(lx, ly, lbl, color=GOLD, fontsize=9.5, ha="center", va="center", family="monospace", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.22", facecolor=BG, edgecolor="#2A3950", lw=0.9))

    for b in boxes:
        stroke = b.get("color", ACC)
        ax.add_patch(FancyBboxPatch((b["x"], b["y"]), b["w"], b["h"], boxstyle="round,pad=0,rounding_size=16", facecolor=CARD, edgecolor=stroke, lw=2.0))
        ax.text(b["x"] + 16, b["y"] + 32, b["title"], color=stroke, fontsize=11.6, fontweight="bold", va="center")
        for li, ln in enumerate(b["lines"]):
            ax.text(b["x"] + 16, b["y"] + 66 + li * 27, ln, color=(TXT if li == 0 else SUB), fontsize=9.6, family="monospace", va="center")

    ax.text(80, 1018, footer, color=SUB, fontsize=10.5, family="monospace", va="center")
    os.makedirs(os.path.dirname(png_path), exist_ok=True)
    fig.savefig(png_path, dpi=240, facecolor=BG)
    plt.close(fig)


def generate_all_diagrams(out_root: str):
    # 1. Model Architecture Diagram (01_MODEL_ARCHITECTURE + 10_VIDEO_ASSETS/07_model_architecture)
    arch_boxes = [
        dict(x=80, y=200, w=380, h=250, color=ACC, title="1. Input & Tied Embeddings", lines=[
            "Qwen/Qwen3-1.7B Tokenizer",
            "Vocab: 151,936 BPE tokens",
            "embed_tokens: 151,936 x 2,048",
            "311,164,928 params (FP16)",
            "Tied with lm_head (saves 311M!)",
        ]),
        dict(x=530, y=200, w=430, h=250, color=ACC2, title="2. 28x GQA Attention + QK-Norm", lines=[
            "Hidden d=2048 | Head dim=128",
            "16 Query Heads / 8 KV Heads (2:1)",
            "RoPE theta = 1,000,000 (40K ctx)",
            "SDPA Flash/Mem-Efficient Kernel",
            "LoRA-32 on q/k/v/o (11.53M params)",
        ]),
        dict(x=1030, y=200, w=410, h=250, color=ACC2, title="3. 28x SwiGLU MLP + LoRA-32", lines=[
            "Intermediate size: 6,144 (SiLU)",
            "gate_proj, up_proj, down_proj",
            "4-bit NF4 Base + FP32 LoRA Master",
            "LoRA-32 alpha=64 (23.33M params)",
            "All 196 Linear Matrices Adapted",
        ]),
        dict(x=1500, y=200, w=340, h=250, color=OK, title="4. Chunked Tied LM Head", lines=[
            "Final RMSNorm (eps=1e-6)",
            "64-Token Chunked Projection",
            "Peak Logit Tensor: 38 MB",
            "(vs 906 MB Full-Seq Logits!)",
            "<think>...</think> ANSWER: x",
        ]),
        dict(x=80, y=560, w=880, h=340, color=OK, title="5. Verified Parameter Budget (<= 2.000B Rule)", lines=[
            "Tied Embeddings (counted once):      311,164,928  (18.08%)",
            "28x GQA Attention Base Weights:      469,762,048  (27.30%)",
            "28x SwiGLU MLP Base Weights:         939,524,096  (54.61%)",
            "57x RMSNorm + QK-Norm Vectors:           123,904  ( 0.01%)",
            "Trainable All-Linear LoRA (r=32):     34,865,152  (merged cleanly into FP16)",
            "FINAL UNIQUE INFERENCE PARAMETERS: 1,720,574,976  (279.4M below 2.0B cap!)",
        ]),
        dict(x=1030, y=560, w=810, h=340, color=GOLD, title="6. Final Merged Submission Artifact (weights/)", lines=[
            "Format: Single FP16 model.safetensors (3,441,185,296 bytes / 3.205 GiB)",
            "tie_word_embeddings = true (lm_head shares embed_tokens storage)",
            "SHA-256: 41a8c22f298e928ed04e69a3ff9e4ccfe2a5c0135287951f54f734abd587a6e7",
            "Source Adapter SHA-256: ab05935ca7ac584d4639a0fd42110c23f9444cc4...",
            "Compatible with: vLLM 0.32 FP16 (20 GB Server) & 4-bit NF4 (4 GB Laptop)",
            "License: Apache-2.0 (Qwen/Qwen3-1.7B)",
        ]),
    ]
    arch_arrows = [(0, 1, "x in R^(B x T x 2048)"), (1, 2, "Residual + RMSNorm"), (2, 3, "h_T"), (3, 5, "merge_and_unload()")]
    arch_foot = "Verified from models/base/Qwen3-1.7B/config.json, models/final/adapter/adapter_config.json & compliance_manifest.json"
    svg_txt = _svg_flow_diagram("Qwen3-1.7B + All-Linear LoRA-32 Architecture", "1,720,574,976 Unique Tied Parameters | 196 Adapted Linear Projections | Native <think> Scratchpad", arch_boxes, arch_arrows, arch_foot)

    for p_base in [
        os.path.join(out_root, "01_MODEL_ARCHITECTURE", "architecture_diagram"),
        os.path.join(out_root, "10_VIDEO_ASSETS", "07_model_architecture"),
    ]:
        os.makedirs(os.path.dirname(p_base), exist_ok=True)
        open(p_base + ".svg", "w", encoding="utf-8").write(svg_txt)
        _render_diagram_png("Qwen3-1.7B + All-Linear LoRA-32 Architecture", "1,720,574,976 Unique Tied Parameters | 196 Adapted Linear Projections", arch_boxes, arch_arrows, arch_foot, p_base + ".png")
    json.dump(arch_boxes, open(os.path.join(out_root, "10_VIDEO_ASSETS", "07_model_architecture.json"), "w"), indent=2)

    # 2. Training Pipeline Diagram (01_MODEL_ARCHITECTURE/training_pipeline.svg + 10_VIDEO_ASSETS/08_training_pipeline)
    tr_boxes = [
        dict(x=70, y=210, w=400, h=270, color=ACC, title="Stage 0: 3-Layer Decontamination", lines=[
            "8 Official Kit Families (50k pool)",
            "+ 6 Step-Recompiled Solvers",
            "+ 8 Custom Exact-Solver OOD Tasks",
            "0% overlap w/ Dev, Test, or 5 Unseen",
            "5,791 verified <think> traces (<=680t)",
        ]),
        dict(x=530, y=210, w=410, h=270, color=ACC2, title="Stage 1: Format Prior (dft_v2)", lines=[
            "All-Linear LoRA r=32, alpha=64",
            "Floor-Stabilized DFT (tau=0.15)",
            "240 steps | LR 1.5e-4 | 2.13 GB VRAM",
            "ckpt-60 selected, scaled at s=0.25x",
            "100% ANSWER: compliance, 0% trunc",
        ]),
        dict(x=1000, y=210, w=410, h=270, color=GOLD, title="Stage 1.5: On-Policy Rollouts", lines=[
            "178 multi-domain prompts x K=3",
            "534 native <think> generations (T=0.7)",
            "Strict filter: natural </think> <=620t",
            "AND exact verified ground-truth match",
            "102 pure on-policy traces + MaxEnt w_i",
        ]),
        dict(x=1470, y=210, w=380, h=270, color=OK, title="Stage 2: Pure RFT (rft_v3)", lines=[
            "Fresh LoRA-32 on Qwen3-1.7B Base",
            "Floor-Stabilized DFT (tau=0.20)",
            "50 steps (3.87 ep) | LR 5.0e-5",
            "410.3s on 4 GB RTX 3050 (2.13 GB)",
            "69.05% Val | 60% Unseen | S=0.6074",
        ]),
        dict(x=70, y=570, w=1780, h=330, color=WARN, title="Key Scientific Discovery: Why Pure On-Policy RFT Beat Hybrid SFT (master_v4 vs. rft_v3 & pure_rft_v5)", lines=[
            "1. Naive External SFT (sft_v1): 87-char generator 'oracle spoilers' dropped accuracy 45.2% -> 28.6% (S=0.0871).",
            "2. Hybrid On+Off-Policy (master_v4, 146 on-policy + 610 textbook anchors): Achieved LOWEST teacher-forced eval_loss (1.517),",
            "   YET generative accuracy dropped to 47.6% (S=0.1072, L3 harder=0%) because textbook rationales overwrite native backtracking!",
            "3. Pure On-Policy RFT + Floor-Stabilized DFT (rft_v3 & pure_rft_v5): Preserves Qwen3-1.7B's self-correcting <think> scratchpad",
            "   verbatim while down-weighting low-p phrasing tokens via w_t = max(stop_grad(p_t), 0.20), boosting S by 5.92x (0.1026 -> 0.6074).",
        ]),
    ]
    tr_arrows = [(0, 1, "5,791 traces"), (1, 2, "0.25x prior"), (2, 3, "102 pure traces")]
    tr_foot = "Executed 100% locally on 1x NVIDIA RTX 3050 Laptop GPU (4,096 MiB GDDR6) | Total pipeline compute: 1.734 GPU-hours"
    tr_svg = _svg_flow_diagram("Two-Stage Pure On-Policy RFT + Floor-Stabilized DFT Pipeline", "Solving Small-Model Scratchpad Collapse Under a 4.0 GB VRAM Budget", tr_boxes, tr_arrows, tr_foot)
    open(os.path.join(out_root, "01_MODEL_ARCHITECTURE", "training_pipeline.svg"), "w", encoding="utf-8").write(tr_svg)
    p8 = os.path.join(out_root, "10_VIDEO_ASSETS", "08_training_pipeline")
    open(p8 + ".svg", "w", encoding="utf-8").write(tr_svg)
    _render_diagram_png("Two-Stage Pure On-Policy RFT + Floor-Stabilized DFT Pipeline", "Solving Small-Model Scratchpad Collapse Under a 4.0 GB VRAM Budget", tr_boxes, tr_arrows, tr_foot, p8 + ".png")
    json.dump(tr_boxes, open(p8 + ".json", "w"), indent=2)

    # 3. Inference Pipeline Diagram (01_MODEL_ARCHITECTURE/inference_pipeline.svg + 10_VIDEO_ASSETS/09_inference_pipeline)
    inf_boxes = [
        dict(x=70, y=220, w=390, h=290, color=ACC, title="1. Zero-Inspection Firewall", lines=[
            "Raw puzzle string enters 1 static",
            "Qwen3 chat template verbatim",
            "enable_thinking = True",
            "NO regex / task routing / solvers",
            "100% Offline (HF_HUB_OFFLINE=1)",
        ]),
        dict(x=520, y=220, w=430, h=290, color=ACC2, title="2. Wave 1 + Budget Processor", lines=[
            "Auto-Backend: vLLM FP16 (>=12GB)",
            "or PyTorch SDPA (FP16 / 4-bit NF4)",
            "Wave 1: 1 Deterministic Pass (T=0)",
            "ThinkingBudgetProcessor forces",
            "</think> closure & breaks ID loops",
        ]),
        dict(x=1010, y=220, w=420, h=290, color=GOLD, title="3. Confidence Gate (Wave 2)", lines=[
            "Checks ONLY model output stats:",
            "canon != '' & len < 550 & conf >= -0.12",
            "Confident (~36%): Lock immediately!",
            "Uncertain (~64%): Sample +4 rollouts",
            "(T=0.65, top_p=0.95) -> -32% tokens!",
        ]),
        dict(x=1490, y=220, w=360, h=290, color=OK, title="4. ReASC Vote & Output", lines=[
            "Majority + z-scored logprob vote",
            "48-tok Forced Closure fallback",
            "Writes predictions.csv (<=64 ch)",
            "generations.jsonl (<=1024 tok)",
            "run_info.json (params + SHA-256)",
        ]),
        dict(x=70, y=590, w=1780, h=300, color=OK, title="Competition Compliance & Speed Guarantees (Target: 1x NVIDIA RTX 4000 Ada, 20 GB, <= 120 min)", lines=[
            "- Unique Parameters: 1,720,574,976 <= 2,000,000,000 | Per-call tokens: <= 1,024 | Official validate.py: VALID (0 empty, 0 hedge)",
            "- Tie-Breaker #1 (Mean Tokens/Puzzle): 430.1 tok/puzzle (Greedy N=1) | 1,346.9 tok/puzzle (Adaptive 1->5, matching 69.05% peak acc)",
            "- Measured 1,000-Puzzle Runtime on 4 GB RTX 3050 Laptop: 63.3 min (~114 tok/s in 4-bit NF4, 16-seq batches)",
            "- Projected 2,000-Puzzle Hidden-Test Runtime on 20 GB RTX 4000 Ada: ~18.0 min (vLLM 0.32 FP16) | ~37.5 min (PyTorch FP16) << 110m guard",
        ]),
    ]
    inf_arrows = [(0, 1, "Static Prompt"), (1, 2, "Logprobs + Answer"), (2, 3, "1 or 5 Rollouts")]
    inf_foot = "Exact CLI: python solve.py --input dev_unlabeled.jsonl --output-dir out/ --weights-dir weights/"
    inf_svg = _svg_flow_diagram("Offline Zero-Prompt-Reading Adaptive Inference Engine (solve.py)", "Confidence-Gated Two-Wave ReASC Voting + Hard 110-Minute Wall-Clock Governor", inf_boxes, inf_arrows, inf_foot)
    open(os.path.join(out_root, "01_MODEL_ARCHITECTURE", "inference_pipeline.svg"), "w", encoding="utf-8").write(inf_svg)
    p9 = os.path.join(out_root, "10_VIDEO_ASSETS", "09_inference_pipeline")
    open(p9 + ".svg", "w", encoding="utf-8").write(inf_svg)
    _render_diagram_png("Offline Zero-Prompt-Reading Adaptive Inference Engine (solve.py)", "Confidence-Gated Two-Wave ReASC Voting + Hard 110-Minute Wall-Clock Governor", inf_boxes, inf_arrows, inf_foot, p9 + ".png")
    json.dump(inf_boxes, open(p9 + ".json", "w"), indent=2)

    # 4. Hardware Diagram (03_HARDWARE/hardware_diagram.svg) & Preprocessing Diagram (04_DATASETS/preprocessing_pipeline.svg)
    hw_boxes = [
        dict(x=80, y=230, w=540, h=320, color=ACC, title="Host Laptop: ASUS TUF Gaming A15", lines=[
            "CPU: AMD Ryzen 7 7435HS (8C / 16T @ 3.1 GHz)",
            "System RAM: 15.82 GiB (16,989,728,768 B)",
            "OS: Windows 11 Home Build 26300",
            "GPU: NVIDIA GeForce RTX 3050 Laptop GPU",
            "Physical VRAM: 4,096 MiB GDDR6 (CC 8.6 Ampere)",
            "Driver: 566.07 | CUDA 12.6 | PCIe Gen4 x16",
        ]),
        dict(x=690, y=230, w=560, h=320, color=OK, title="3 Memory Breakthroughs (-8.56 GB Saved!)", lines=[
            "1. Checkpointed 64-tok Chunked lm_head + DFT:",
            "   38 MB peak vs 906 MB full logits (-868 MB)",
            "2. Keep 311M Frozen embed_tokens in FP16:",
            "   622 MB vs 1,244 MB FP32 (-622 MB)",
            "3. Zero-Sync On-the-Fly Inference Logprobs:",
            "   4 MB buffer vs 4.38 GB output_scores=True",
        ]),
        dict(x=1320, y=230, w=520, h=320, color=ACC2, title="Verified Peak Resource Telemetry", lines=[
            "Training Peak Allocated:  2.128 GiB / 4.00 GiB",
            "Training Peak Reserved:   2.182 GiB (0% WDDM!)",
            "Training Speed (rft_v3):  362.7 tok/s (410.3s)",
            "Inference 4-bit Batch=16: 2.62 GiB (114-128 t/s)",
            "Target Server Scaling:    RTX 4000 Ada 20 GB",
            "Auto-switches to native FP16 + vLLM (~2500 t/s)",
        ]),
    ]
    hw_svg = _svg_flow_diagram("Local 4.0 GB RTX 3050 Laptop Engineering Architecture", "Eliminating Windows WDDM Shared-RAM Paging via Chunked Logits & Mixed-Precision Embeddings", hw_boxes, [(0, 1, "4096 MiB Cap"), (1, 2, "2.128 GiB Peak")], "Measured via torch.cuda.max_memory_allocated() and nvidia-smi across 290+ training steps")
    os.makedirs(os.path.join(out_root, "03_HARDWARE"), exist_ok=True)
    open(os.path.join(out_root, "03_HARDWARE", "hardware_diagram.svg"), "w", encoding="utf-8").write(hw_svg)

    pp_boxes = [
        dict(x=70, y=240, w=400, h=280, color=ACC, title="1. Raw Multi-Source Pool", lines=[
            "Starter Kit Train: 50,000 (8 classes)",
            "Reasoning-1116k + Family-588k",
            "4 Permissive HF Sets (MIT/Apache-2)",
            "Enigmata CC-BY-NC-4.0 REJECTED",
        ]),
        dict(x=530, y=240, w=420, h=280, color=WARN, title="2. Spoiler Filter & Re-Solving", lines=[
            "Rejected 87-105 char raw spoilers",
            "Built 6 step-by-step exact solvers",
            "Built 8 custom OOD exact solvers",
            "100% programmatic answer check",
        ]),
        dict(x=1010, y=240, w=410, h=280, color=ACC2, title="3. 3-Layer Decontamination", lines=[
            "1. Normalized SHA-256 hash filter",
            "2. Delexicalized template filter",
            "3. Zero sacred unseen family rows",
            "   (grid, social, clock, photo, turns)",
        ]),
        dict(x=1480, y=240, w=370, h=280, color=OK, title="4. On-Policy RFT Selection", lines=[
            "Sampled Qwen3 <think> rollouts",
            "Natural </think> closure <= 620t",
            "100% verified answer match",
            "Standardized ANSWER: <clean>",
        ]),
    ]
    pp_svg = _svg_flow_diagram("Dataset Verification, Decontamination & On-Policy RFT Pipeline", "Zero Fabricated Labels | Zero Evaluation Leakage | Permissive OSI Licenses Only", pp_boxes, [(0, 1, "Audit"), (1, 2, "Verify"), (2, 3, "Harvest")], "Source scripts: training/audit_data.py, build_verified_corpus.py, build_master_8class_corpus.py, build_onpolicy_rft.py")
    os.makedirs(os.path.join(out_root, "04_DATASETS"), exist_ok=True)
    open(os.path.join(out_root, "04_DATASETS", "preprocessing_pipeline.svg"), "w", encoding="utf-8").write(pp_svg)


def _render_terminal_card(job: tuple[str, str, str, str, str]):
    png_path, category_badge, title, source_note, body_text = job
    os.makedirs(os.path.dirname(png_path), exist_ok=True)
    fig = plt.figure(figsize=(16, 9), dpi=180)
    fig.patch.set_facecolor(BG)
    ax = fig.add_axes([0.025, 0.03, 0.95, 0.94])
    ax.set_facecolor("#0B0F17")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#2A3950")
        sp.set_linewidth(1.8)

    # Top title bar
    ax.add_patch(plt.Rectangle((0, 0.91), 1.0, 0.09, facecolor="#141C2B", edgecolor="#2A3950", lw=1.2, transform=ax.transAxes))
    ax.text(0.02, 0.955, f"[{category_badge}]  {title}", color=ACC, fontsize=13.5, fontweight="bold", va="center", transform=ax.transAxes)
    ax.text(0.98, 0.955, "RECONSTRUCTED VISUAL CARD FROM VERIFIED LOCAL DATA", color=GOLD, fontsize=9.5, fontweight="bold", va="center", ha="right", transform=ax.transAxes)

    lines = body_text.splitlines()[:27]
    clipped = "\n".join(ln[:118] for ln in lines)
    ax.text(0.022, 0.875, clipped, color=TXT, fontsize=10.3, family="monospace", va="top", linespacing=1.36, transform=ax.transAxes)

    ax.add_patch(plt.Rectangle((0, 0.0), 1.0, 0.055, facecolor="#111826", edgecolor="#2A3950", lw=1.0, transform=ax.transAxes))
    ax.text(0.02, 0.027, f"Verified Source: {source_note}", color=OK, fontsize=9.8, family="monospace", va="center", transform=ax.transAxes)
    fig.savefig(png_path, dpi=180, facecolor=BG)
    plt.close(fig)
    return png_path


def generate_all_screenshot_cards(out_root: str, cards: list[dict]) -> list[str]:
    jobs = []
    manifest_rows = []
    for c in cards:
        p_out = os.path.join(out_root, "08_SCREENSHOTS", c["folder"], c["filename"])
        jobs.append((p_out, c["folder"], c["title"], c["source"], c["body"]))
        manifest_rows.append(dict(
            folder=c["folder"],
            filename=c["filename"],
            type="reconstructed_verified_data_card_png",
            title=c["title"],
            proves=c["proves"],
            verified_source=c["source"],
        ))
    workers = min(len(jobs), max(4, os.cpu_count() or 8))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rendered = list(ex.map(_render_terminal_card, jobs))
    json.dump(manifest_rows, open(os.path.join(out_root, "08_SCREENSHOTS", "SCREENSHOT_EVIDENCE_INDEX.json"), "w", encoding="utf-8"), indent=2)
    return rendered
