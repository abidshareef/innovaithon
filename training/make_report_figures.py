"""Generate publication-quality matplotlib figures in docs/figures/ for docs/TECHNICAL_REPORT.md."""
from __future__ import annotations

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(ROOT, "docs", "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def plot_training_curves():
    s1_path = os.path.join(ROOT, "logs", "train", "dft_v2", "log_history.jsonl")
    s2_path = os.path.join(ROOT, "logs", "log_history.jsonl")

    s1 = [json.loads(l) for l in open(s1_path, encoding="utf-8") if "loss" in json.loads(l)]
    s2 = [json.loads(l) for l in open(s2_path, encoding="utf-8") if "loss" in json.loads(l)]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), dpi=220)

    # Panel A: Stage-1 DFT (240 steps)
    st1 = [r["step"] for r in s1]
    ls1 = [r["loss"] for r in s1]
    lr1 = [r["learning_rate"] * 1e4 for r in s1]
    ax = axes[0]
    c1, c2 = "#1f5aa6", "#d95f02"
    ax.plot(st1, ls1, color=c1, lw=2.0, marker="o", ms=3, label="DFT Train Loss")
    ax.axvline(60, color="#2ca02c", ls="--", lw=1.3, label="Selected Prior (step 60)")
    ax.set_xlabel("Global Step (Stage-1 Format & Solver Prior, dft_v2)", fontsize=9.5)
    ax.set_ylabel("Floor-Stabilized DFT Loss (tau=0.15)", color=c1, fontsize=9.5)
    ax.tick_params(axis="y", labelcolor=c1)
    ax.grid(True, alpha=0.25)
    ax_r = ax.twinx()
    ax_r.plot(st1, lr1, color=c2, ls=":", lw=1.7, label="LR (x1e-4)")
    ax_r.set_ylabel("Learning Rate (x1e-4)", color=c2, fontsize=9.0)
    ax_r.tick_params(axis="y", labelcolor=c2)
    ax.set_title("Stage 1: Verified Multi-Domain DFT (5,791 traces)", fontsize=10, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8)

    # Panel B: Stage-2 Pure On-Policy RFT (rft_v3, 50 steps)
    st2 = [r["step"] for r in s2]
    ls2 = [r["loss"] for r in s2]
    lr2 = [r["learning_rate"] * 1e5 for r in s2]
    ax2 = axes[1]
    ax2.plot(st2, ls2, color=c1, lw=2.2, marker="s", ms=4, label="On-Policy DFT Loss")
    ax2.set_xlabel("Global Step (Stage-2 Pure On-Policy RFT, rft_v3)", fontsize=9.5)
    ax2.set_ylabel("Floor-Stabilized DFT Loss (tau=0.20)", color=c1, fontsize=9.5)
    ax2.tick_params(axis="y", labelcolor=c1)
    ax2.grid(True, alpha=0.25)
    ax2_r = ax2.twinx()
    ax2_r.plot(st2, lr2, color=c2, ls=":", lw=1.8, label="LR (x1e-5)")
    ax2_r.set_ylabel("Learning Rate (x1e-5)", color=c2, fontsize=9.0)
    ax2_r.tick_params(axis="y", labelcolor=c2)
    ax2.set_title("Stage 2: Submitted Pure On-Policy RFT (rft_v3)", fontsize=10, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    out = os.path.join(FIG_DIR, "training_loss_lr.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def plot_ablation_progression():
    names = [
        "Zero-Shot\nBase",
        "sft_v1\n(Spoiler CE)",
        "master_v4\n(On+Off Mix)",
        "dft_v2\n(s=0.35)",
        "pure_rft_v5\n(8-Cls+4HF)",
        "ensemble_v6\n(QR-SVD)",
        "rft_v3\n(Submitted)",
    ]
    micro = [45.2, 28.6, 47.6, 64.3, 61.9, 54.8, 69.05]
    unseen = [0.0, 20.0, 20.0, 20.0, 40.0, 60.0, 60.0]
    obj_s = [10.26, 8.71, 10.72, 35.90, 48.90, 49.34, 60.74]

    x = range(len(names))
    w = 0.27
    fig, ax = plt.subplots(figsize=(9.6, 3.8), dpi=220)
    ax.bar([i - w for i in x], micro, width=w, color="#4c78a8", label="Voted Micro Acc (%)")
    ax.bar(list(x), unseen, width=w, color="#72b7b2", label="Unseen Split Acc (%)")
    b3 = ax.bar([i + w for i in x], obj_s, width=w, color="#f58518", label="Objective Proxy S (x100)")

    for rect in b3:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2.0, h + 1.0, f"{h/100:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax.set_xticks(list(x))
    ax.set_xticklabels(names, fontsize=8.5)
    ax.set_ylim(0, 82)
    ax.set_ylabel("Percentage / Scaled Objective (x100)", fontsize=9.5)
    ax.set_title("Controlled Validation Ablation Ladder (n=42 Stratified Across 34 Tasks)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left", fontsize=8.5, ncol=3)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "ablation_progression.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def plot_dev_breakdown():
    dev_score_path = os.path.join(ROOT, "logs", "eval", "official_dev_1000_score.json")
    if not os.path.exists(dev_score_path):
        return
    d = json.load(open(dev_score_path, encoding="utf-8"))
    fams = sorted(d["per_family"].keys())
    accs = [100.0 * d["per_family"][f]["accuracy"] for f in fams]
    l12 = [100.0 * d["per_family"][f].get("seen_l1_l2_acc", 0.0) for f in fams]
    l3 = [100.0 * d["per_family"][f].get("harder_l3_acc", 0.0) for f in fams]

    x = range(len(fams))
    w = 0.27
    fig, ax = plt.subplots(figsize=(9.6, 3.8), dpi=220)
    b_all = ax.bar([i - w for i in x], accs, width=w, color="#1f5aa6", label="Overall Dev (n=125/fam)")
    ax.bar(list(x), l12, width=w, color="#59a14f", label="Difficulty 1-2 (Seen)")
    ax.bar([i + w for i in x], l3, width=w, color="#e15759", label="Difficulty 3 (Harder)")

    for rect in b_all:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2.0, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax.set_xticks(list(x))
    ax.set_xticklabels(fams, fontsize=9)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Exact-Match Accuracy (%)", fontsize=9.5)
    ax.set_title(f"Official 1,000-Puzzle Dev Breakdown Across All 8 Organiser Families (Overall = {100.0*d['overall_accuracy']:.2f}%)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", fontsize=8.5, ncol=3)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "dev_per_family_accuracy.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


if __name__ == "__main__":
    plot_training_curves()
    plot_ablation_progression()
    plot_dev_breakdown()
