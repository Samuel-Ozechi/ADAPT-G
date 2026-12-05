"""Generate all paper figures from logged results.

Each figure is deterministic — reads from specific run JSONs, writes PDF.
Fails if any required run is missing.

Usage:
  python scripts/generate_paper_figures.py \
    --runs-dir runs \
    --out-dir paper/figures
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# Fixed run IDs (frozen references for the paper).
RUNS = {
    "unified": "unified-2026-11-28-153756-3fbb8b",
    "ablations": "ablations-2026-12-02-133035-ddbf72",
    "error_analysis": "error-analysis-2026-12-03-154224-77da39",
    "seed_variance": "seed-variance-2026-12-05-095016-ddf83c",
    "extrapolation_near": "generator-extrapolation-2026-12-05-130822-2ebe33",
    "extrapolation_far": "generator-extrapolation-far-2026-12-01-171539-060328",
    "robustness": "robustness-2026-12-02-103446-57dd10",
    "efficiency": "efficiency-2026-12-05-123137-3510f1",
}


def _load(runs_dir: Path, key: str, filename: str) -> dict:
    path = runs_dir / RUNS[key] / filename
    if not path.exists():
        raise FileNotFoundError(f"required file missing: {path}")
    return json.loads(path.read_text())


# ----------------------------------------------------------------------
# Figure 1: Architecture (static diagram placeholder)
# ----------------------------------------------------------------------
def fig_architecture(out_path: Path) -> None:
    """Architecture diagram. We render a schematic with matplotlib."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.set_xlim(0, 10); ax.set_ylim(0, 5)
    ax.axis("off")

    boxes = [
        (0.5, 3.5, "Sequence\n(prior txns)", "#e8f4f8"),
        (0.5, 1.5, "Graph\n(neighbourhood)", "#e8f4f8"),
        (2.8, 3.5, "Transformer\nEncoder", "#bde0fe"),
        (2.8, 1.5, "GraphSAGE\nEncoder", "#bde0fe"),
        (5.3, 2.5, "Attention\nFusion", "#a2d2ff"),
        (7.3, 2.5, "Probabilistic\nHead (MC Dropout)", "#cdb4db"),
        (9.0, 2.5, "Fraud\nScore + Std", "#ffc8dd"),
    ]
    for x, y, label, color in boxes:
        rect = plt.Rectangle((x - 0.5, y - 0.6), 1.8, 1.2, facecolor=color,
                              edgecolor="black", linewidth=1.2, zorder=2)
        ax.add_patch(rect)
        ax.text(x + 0.4, y, label, ha="center", va="center",
                fontsize=9, zorder=3)

    arrows = [
        (1.4, 3.5, 2.3, 3.5),
        (1.4, 1.5, 2.3, 1.5),
        (3.6, 3.5, 4.8, 2.9),
        (3.6, 1.5, 4.8, 2.1),
        (6.2, 2.5, 6.8, 2.5),
        (8.1, 2.5, 8.5, 2.5),
    ]
    for x1, y1, x2, y2 in arrows:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", lw=1.4, color="black"))

    ax.set_title("Adapt-G: Attention-Fused Transformer-Graph Model",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------
# Figure 2: Training curve
# ----------------------------------------------------------------------
def fig_training_curve(runs_dir: Path, out_path: Path) -> None:
    data = _load(runs_dir, "unified", "loss_balance_report.json")
    epochs = [d["epoch"] for d in data]
    loss = [d["mean_loss"] for d in data]
    val_pr = [d["val_pr_auc"] for d in data]

    fig, ax1 = plt.subplots(figsize=(7, 4))
    color1 = "#1f77b4"
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Training Loss", color=color1)
    ax1.plot(epochs, loss, marker="o", color=color1, label="Training Loss")
    ax1.tick_params(axis="y", labelcolor=color1)
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    color2 = "#d62728"
    ax2.set_ylabel("Validation PR-AUC", color=color2)
    ax2.plot(epochs, val_pr, marker="s", color=color2, label="Validation PR-AUC")
    ax2.tick_params(axis="y", labelcolor=color2)

    best = max(range(len(val_pr)), key=lambda i: val_pr[i])
    ax2.axvline(epochs[best], color="gray", linestyle="--", alpha=0.7)
    ax2.text(epochs[best] + 0.1, max(val_pr) * 0.95,
             f"best epoch {epochs[best]}", fontsize=8, color="gray")

    fig.suptitle("Unified Adapt-G Training Curve (Frozen Full Model)",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------
# Figure 3: Extrapolation horizon
# ----------------------------------------------------------------------
def fig_extrapolation_horizon(runs_dir: Path, out_path: Path) -> None:
    near = _load(runs_dir, "extrapolation_near", "near_future_report.json")
    far = _load(runs_dir, "extrapolation_far", "far_future_report.json")

    methods = ["smote", "copula", "diffusion"]
    w1_gaps = [near["extrapolation_gaps"][m]["gap"] for m in methods]
    w3_gaps = [far["gaps_W3"][m] for m in methods]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(methods))
    width = 0.35
    bars1 = ax.bar(x - width/2, w1_gaps, width, label="W1 (near-future)",
                   color="#2ca02c", edgecolor="black", alpha=0.8)
    bars2 = ax.bar(x + width/2, w3_gaps, width, label="W3 (far-future)",
                   color="#d62728", edgecolor="black", alpha=0.8)

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(["SMOTE", "Copula", "Diffusion"])
    ax.set_ylabel("PR-AUC gap vs. real-only (W0-trained)")
    ax.set_title("Extrapolation Gap Decays from Near-Future to Far-Future",
                 fontsize=11, fontweight="bold")
    ax.legend(loc="upper right")
    ax.grid(True, axis="y", alpha=0.3)

    for bars, label in [(bars1, "W1"), (bars2, "W3")]:
        for bar in bars:
            height = bar.get_height()
            offset = 0.001 if height >= 0 else -0.003
            ax.text(bar.get_x() + bar.get_width()/2, height + offset,
                    f"{height:+.3f}", ha="center", va="bottom" if height >= 0 else "top",
                    fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------
# Figure 4: Ablation bar chart
# ----------------------------------------------------------------------
def fig_ablation_bar(runs_dir: Path, out_path: Path) -> None:
    table = _load(runs_dir, "ablations", "ablation_table.json")

    # Filter out deprecated variants if present.
    variants = ["full", "no_graph", "no_temporal", "attention_fusion", "deterministic_head"]
    row_by_name = {r["variant"]: r for r in table}
    available = [v for v in variants if v in row_by_name]

    pr_auc = [row_by_name[v]["pr_auc"] for v in available]
    roc_auc = [row_by_name[v]["roc_auc"] for v in available]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(available))
    width = 0.35
    bars1 = ax.bar(x - width/2, pr_auc, width, label="PR-AUC",
                   color="#1f77b4", edgecolor="black", alpha=0.8)
    bars2 = ax.bar(x + width/2, roc_auc, width, label="ROC-AUC",
                   color="#ff7f0e", edgecolor="black", alpha=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels(available, rotation=20, ha="right")
    ax.set_ylabel("Score")
    ax.set_title("Ablation Study: Removing the Graph Branch Improves PR-AUC",
                 fontsize=11, fontweight="bold")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_ylim(0, 1.0)

    for bars in (bars1, bars2):
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, height + 0.01,
                    f"{height:.3f}", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------
# Figure 5: Error taxonomy
# ----------------------------------------------------------------------
def fig_error_taxonomy(runs_dir: Path, out_path: Path) -> None:
    data = _load(runs_dir, "error_analysis", "error_analysis.json")

    product_data = data["partitions"]["product_code"]
    identity_data = data["partitions"]["has_identity"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # Product code.
    products = ["C", "H", "R", "S", "W"]
    p_prec = [product_data[p]["precision"] for p in products]
    p_rec = [product_data[p]["recall"] for p in products]
    x = np.arange(len(products))
    width = 0.35
    axes[0].bar(x - width/2, p_prec, width, label="Precision", color="#1f77b4",
                edgecolor="black", alpha=0.8)
    axes[0].bar(x + width/2, p_rec, width, label="Recall", color="#d62728",
                edgecolor="black", alpha=0.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(products)
    axes[0].set_xlabel("Product Code")
    axes[0].set_ylabel("Score")
    axes[0].set_title("Product Code Dependence", fontweight="bold")
    axes[0].legend()
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].set_ylim(0, 1.0)

    # Identity.
    identities = ["0", "1"]
    i_prec = [identity_data[i]["precision"] for i in identities]
    i_rec = [identity_data[i]["recall"] for i in identities]
    x = np.arange(len(identities))
    axes[1].bar(x - width/2, i_prec, width, label="Precision", color="#1f77b4",
                edgecolor="black", alpha=0.8)
    axes[1].bar(x + width/2, i_rec, width, label="Recall", color="#d62728",
                edgecolor="black", alpha=0.8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["No identity", "Has identity"])
    axes[1].set_xlabel("Identity Availability")
    axes[1].set_ylabel("Score")
    axes[1].set_title("Identity Dependence", fontweight="bold")
    axes[1].legend()
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].set_ylim(0, 1.0)

    fig.suptitle("Error Taxonomy: Attention Fusion Model",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------
# Figure 6: Seed variance
# ----------------------------------------------------------------------
def fig_seed_variance(runs_dir: Path, out_path: Path) -> None:
    data = _load(runs_dir, "seed_variance", "seed_variance.json")

    metrics = ["pr_auc", "roc_auc", "precision", "recall"]
    labels = ["PR-AUC", "ROC-AUC", "Precision", "Recall"]
    means = [data["variance"][m]["mean"] for m in metrics]
    stds = [data["variance"][m]["std"] for m in metrics]
    mins = [data["variance"][m]["min"] for m in metrics]
    maxes = [data["variance"][m]["max"] for m in metrics]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(metrics))
    ax.bar(x, means, yerr=stds, capsize=6, color="#4c72b0",
           edgecolor="black", alpha=0.8)
    for i, (lo, hi) in enumerate(zip(mins, maxes)):
        ax.plot([i, i], [lo, hi], color="black", linewidth=0.8, alpha=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Score (mean ± std across 3 seeds)")
    ax.set_title("Reproducibility: Ranking Metrics Stable, Recall Variable",
                 fontsize=11, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_ylim(0, 1.0)

    for i, (m, s) in enumerate(zip(means, stds)):
        ax.text(i, m + s + 0.02, f"{m:.3f}±{s:.3f}",
                ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, format="pdf", bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--out-dir", default="paper/figures")
    args = ap.parse_args()

    runs_dir = Path(args.runs_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Generating figures...")
    fig_architecture(out_dir / "fig_architecture.pdf")
    print("  ✓ architecture")

    fig_training_curve(runs_dir, out_dir / "fig_training_curve.pdf")
    print("  ✓ training_curve")

    fig_extrapolation_horizon(runs_dir, out_dir / "fig_extrapolation_horizon.pdf")
    print("  ✓ extrapolation_horizon")

    fig_ablation_bar(runs_dir, out_dir / "fig_ablation_bar.pdf")
    print("  ✓ ablation_bar")

    fig_error_taxonomy(runs_dir, out_dir / "fig_error_taxonomy.pdf")
    print("  ✓ error_taxonomy")

    fig_seed_variance(runs_dir, out_dir / "fig_seed_variance.pdf")
    print("  ✓ seed_variance")

    print(f"\nAll figures written to {out_dir}")


if __name__ == "__main__":
    main()