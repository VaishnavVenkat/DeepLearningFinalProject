"""Generate publication & presentation-ready figures for class slides."""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

# Set clean aesthetic style
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams.update({
    "font.size": 12,
    "axes.labelsize": 13,
    "axes.titlesize": 14,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
    "figure.titlesize": 16,
    "font.family": "sans-serif",
})

OUTPUTS_DIR = Path("outputs")
FIGURES_DIR = Path("figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

TEXTURE_CATEGORIES = {"carpet", "grid", "leather", "tile", "wood"}
OBJECT_CATEGORIES = {
    "bottle", "cable", "capsule", "hazelnut", "metal_nut",
    "pill", "screw", "toothbrush", "transistor", "zipper"
}


def load_all_metrics():
    summary_path = OUTPUTS_DIR / "pipeline_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing {summary_path}")
    return json.loads(summary_path.read_text())["results"]


# ---------------------------------------------------------------------------
# Figure 1: AUROC Across All 15 Categories (Ranked Bar Chart)
# ---------------------------------------------------------------------------
def plot_figure_1_auroc_comparison(results):
    categories = sorted(results.keys(), key=lambda c: results[c]["auroc_top1"], reverse=True)
    top1_aurocs = [results[c]["auroc_top1"] for c in categories]
    mean_aurocs = [results[c]["auroc_mean"] for c in categories]
    pixel_aurocs = [results[c]["pixel_auroc"] for c in categories]

    # Format category names
    display_names = [f"{c.replace('_', ' ').title()}" for c in categories]

    fig, ax = plt.subplots(figsize=(12, 7.5), dpi=300)
    y = np.arange(len(categories))
    height = 0.28

    rects1 = ax.barh(y + height, top1_aurocs, height, label="Image AUROC (Top-1% Pixels)", color="#2563eb", alpha=0.9)
    rects2 = ax.barh(y, mean_aurocs, height, label="Image AUROC (Whole-Image Mean)", color="#93c5fd", alpha=0.9)
    rects3 = ax.barh(y - height, pixel_aurocs, height, label="Pixel-Level AUROC", color="#f59e0b", alpha=0.85)

    ax.axvline(0.5, color="#dc2626", linestyle="--", linewidth=1.5, label="Random Guess (0.50)")
    ax.axvline(0.8, color="#16a34a", linestyle=":", linewidth=1.2, label="Strong Detection (0.80)")

    ax.set_yticks(y)
    ax.set_yticklabels(display_names)
    ax.invert_yaxis()
    ax.set_xlabel("Area Under ROC Curve (AUROC)")
    ax.set_xlim(0.0, 1.05)
    ax.set_title("Defect Detection Performance Across All 15 MVTec AD Categories (VAE $\\beta=1$)", pad=15, fontweight="bold")
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#e5e7eb")
    ax.grid(axis="x", linestyle="--", alpha=0.5)

    plt.tight_layout()
    out_path = FIGURES_DIR / "fig1_all_categories_auroc.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")


# ---------------------------------------------------------------------------
# Figure 2: Training Convergence Curves (MSE & KL Warmup)
# ---------------------------------------------------------------------------
def plot_figure_2_training_curves():
    # Pick 4 representative categories
    show_cats = ["wood", "carpet", "bottle", "cable"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), dpi=300)
    axes = axes.flatten()

    for idx, cat in enumerate(show_cats):
        hist_file = OUTPUTS_DIR / cat / "vae_1_seed0" / "history.json"
        if not hist_file.is_file():
            continue
        history = json.loads(hist_file.read_text())
        epochs = [r["epoch"] for r in history]
        train_recon = [r["train_reconstruction_mse"] for r in history]
        val_recon = [r["validation_reconstruction_mse"] for r in history]
        train_kl = [r["train_kl_per_image_value"] for r in history]

        ax1 = axes[idx]
        ax2 = ax1.twinx()

        l1 = ax1.plot(epochs, train_recon, color="#2563eb", linewidth=2.2, label="Train Recon MSE")
        l2 = ax1.plot(epochs, val_recon, color="#059669", linewidth=2.0, linestyle="--", label="Val Recon MSE")
        l3 = ax2.plot(epochs, train_kl, color="#dc2626", linewidth=1.8, linestyle=":", label="KL Loss / Image Value")

        # Mark KL warmup period
        ax1.axvspan(1, 5, color="#fef3c7", alpha=0.45, label="KL Warmup (Epochs 1-5)" if idx == 0 else "")

        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Reconstruction MSE", color="#1e3a8a")
        ax2.set_ylabel("KL Divergence", color="#991b1b")
        ax1.set_title(f"{cat.replace('_', ' ').title()} Training Dynamics", fontweight="bold")
        ax1.grid(True, linestyle="--", alpha=0.5)

        lines = l1 + l2 + l3
        labels = [l.get_label() for l in lines]
        ax1.legend(lines, labels, loc="upper right", frameon=True, facecolor="white", fontsize=9.5)

    plt.suptitle("VAE Training Convergence & KL Regularization Warmup (25 Epochs)", fontsize=16, fontweight="bold", y=1.00)
    plt.tight_layout()
    out_path = FIGURES_DIR / "fig2_training_curves.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")


# ---------------------------------------------------------------------------
# Figure 3: ROC Curves with Operating Points
# ---------------------------------------------------------------------------
def plot_figure_3_roc_curves():
    import csv

    sample_cats = ["wood", "carpet", "bottle", "hazelnut", "cable"]
    colors = ["#16a34a", "#2563eb", "#8b5cf6", "#f59e0b", "#dc2626"]

    fig, ax = plt.subplots(figsize=(8.5, 7.5), dpi=300)

    for cat, color in zip(sample_cats, colors):
        pred_file = OUTPUTS_DIR / cat / "vae_1_seed0" / "evaluation" / "predictions.csv"
        metrics_file = OUTPUTS_DIR / cat / "vae_1_seed0" / "evaluation" / "metrics.json"
        if not pred_file.is_file() or not metrics_file.is_file():
            continue

        metrics = json.loads(metrics_file.read_text())
        auroc = metrics["image"]["top1"]["auroc"]
        defect_recall = metrics["image"]["top1"]["defect_recall"]
        normal_fpr = metrics["image"]["top1"]["normal_false_positive_rate"]

        rows = list(csv.DictReader(pred_file.open()))
        y_true = np.array([int(r["is_defective"]) for r in rows], dtype=bool)
        scores = np.array([float(r["top1_score"]) for r in rows], dtype=float)

        # Compute empirical ROC curve
        order = np.argsort(-scores)
        sorted_scores = scores[order]
        sorted_labels = y_true[order]
        pos = int(y_true.sum())
        neg = len(y_true) - pos

        tp = np.cumsum(sorted_labels)
        fp = np.arange(1, len(y_true) + 1) - tp
        tpr = np.r_[0, tp / pos]
        fpr = np.r_[0, fp / neg]

        label = f"{cat.title()} (AUROC = {auroc:.3f})"
        ax.plot(fpr, tpr, color=color, linewidth=2.2, label=label)

        # Mark calibrated threshold operating point
        ax.plot(normal_fpr, defect_recall, marker="*", markersize=13, color=color,
                markeredgecolor="black", markeredgewidth=0.8, zorder=5)

    ax.plot([0, 1], [0, 1], color="#9ca3af", linestyle="--", linewidth=1.5, label="Random (AUROC = 0.50)")
    # Marker for legend
    ax.plot([], [], marker="*", markersize=10, color="gray", markeredgecolor="black", linestyle="None",
            label="95% Normal Cutoff")


    ax.set_xlabel("False Positive Rate (FPR)")
    ax.set_ylabel("True Positive Rate (Recall / TPR)")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.05)
    ax.set_title("Receiver Operating Characteristic (ROC) Curves", pad=12, fontweight="bold")
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#e5e7eb")
    ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    out_path = FIGURES_DIR / "fig3_roc_curves.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")


# ---------------------------------------------------------------------------
# Figure 4: Anomaly Score Distribution & Calibrated Threshold
# ---------------------------------------------------------------------------
def plot_figure_4_score_distributions():
    import csv

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)
    demo_cats = ["wood", "bottle"]

    for ax, cat in zip(axes, demo_cats):
        pred_file = OUTPUTS_DIR / cat / "vae_1_seed0" / "evaluation" / "predictions.csv"
        cal_file = OUTPUTS_DIR / cat / "vae_1_seed0" / "calibration.json"
        if not pred_file.is_file() or not cal_file.is_file():
            continue

        rows = list(csv.DictReader(pred_file.open()))
        cal = json.loads(cal_file.read_text())
        threshold = cal["thresholds"]["top1"]

        normal_scores = [float(r["top1_score"]) for r in rows if int(r["is_defective"]) == 0]
        defect_scores = [float(r["top1_score"]) for r in rows if int(r["is_defective"]) == 1]

        bins = np.linspace(
            min(normal_scores + defect_scores),
            max(normal_scores + defect_scores),
            30
        )

        ax.hist(normal_scores, bins=bins, color="#10b981", alpha=0.75, label=f"Normal Test ({len(normal_scores)})", density=True)
        ax.hist(defect_scores, bins=bins, color="#ef4444", alpha=0.65, label=f"Defective Test ({len(defect_scores)})", density=True)

        ax.axvline(threshold, color="#1e3a8a", linestyle="--", linewidth=2.5,
                   label=f"Calibrated 95% Cutoff ({threshold:.4f})")

        ax.set_title(f"{cat.title()}: Anomaly Score Separation", fontweight="bold")
        ax.set_xlabel("Reconstruction Anomaly Score (Top-1% Error)")
        ax.set_ylabel("Probability Density")
        ax.legend(frameon=True, facecolor="white")
        ax.grid(True, linestyle="--", alpha=0.5)

    plt.suptitle("Separation of Normal vs. Defective Samples & 95th Percentile Threshold", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    out_path = FIGURES_DIR / "fig4_score_distributions.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")


# ---------------------------------------------------------------------------
# Figure 5: Texture vs. Rigid Object Performance Breakdown
# ---------------------------------------------------------------------------
def plot_figure_5_texture_vs_object(results):
    texture_aurocs = [results[c]["auroc_top1"] for c in TEXTURE_CATEGORIES if c in results]
    object_aurocs = [results[c]["auroc_top1"] for c in OBJECT_CATEGORIES if c in results]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6), dpi=300)

    # Boxplot / Violin-like comparison
    bplot = ax1.boxplot([texture_aurocs, object_aurocs],
                        tick_labels=["Texture Categories\n(Carpet, Grid, Leather, Tile, Wood)",
                                     "Object Categories\n(Bottle, Cable, Capsule, etc.)"],
                        patch_artist=True, widths=0.45,
                        medianprops=dict(color="black", linewidth=2))


    colors = ["#60a5fa", "#f87171"]
    for patch, color in zip(bplot["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)

    # Overlay scatter points
    for idx, vals in enumerate([texture_aurocs, object_aurocs], start=1):
        x = np.random.normal(idx, 0.04, size=len(vals))
        ax1.scatter(x, vals, alpha=0.9, color="#1e293b", edgecolors="white", s=65, zorder=4)

    ax1.set_ylabel("Image AUROC (Top-1%)")
    ax1.set_ylim(0.2, 1.05)
    ax1.set_title("Performance Distribution: Textures vs. Objects", fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.5)

    # Add mean annotation
    ax1.text(1, np.mean(texture_aurocs) + 0.03, f"Mean: {np.mean(texture_aurocs):.3f}",
             ha="center", fontweight="bold", color="#1e40af", bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#93c5fd"))
    ax1.text(2, np.mean(object_aurocs) + 0.03, f"Mean: {np.mean(object_aurocs):.3f}",
             ha="center", fontweight="bold", color="#991b1b", bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#fca5a5"))

    # Breakdown summary bar
    tex_sorted = sorted(TEXTURE_CATEGORIES, key=lambda c: results[c]["auroc_top1"])
    obj_sorted = sorted(OBJECT_CATEGORIES, key=lambda c: results[c]["auroc_top1"])

    y_pos = np.arange(len(results))
    all_sorted = tex_sorted + obj_sorted
    bar_colors = ["#2563eb" if c in TEXTURE_CATEGORIES else "#dc2626" for c in all_sorted]
    vals = [results[c]["auroc_top1"] for c in all_sorted]
    names = [c.replace("_", " ").title() for c in all_sorted]

    ax2.barh(y_pos, vals, color=bar_colors, alpha=0.85)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(names)
    ax2.set_xlabel("Image AUROC")
    ax2.set_xlim(0, 1.05)
    ax2.set_title("Detailed Breakdown (Blue: Textures, Red: Objects)", fontweight="bold")
    ax2.grid(axis="x", linestyle="--", alpha=0.5)

    plt.suptitle("Deep Learning Insight: VAE Representation on Structural Textures vs. Rigid 3D Geometries",
                 fontsize=14, fontweight="bold", y=1.00)
    plt.tight_layout()
    out_path = FIGURES_DIR / "fig5_texture_vs_object.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")


def main():
    print("Loading metrics...")
    results = load_all_metrics()
    print(f"Loaded results for {len(results)} categories.")

    print("\nGenerating Figure 1: Overall AUROC Bar Chart...")
    plot_figure_1_auroc_comparison(results)

    print("\nGenerating Figure 2: Training Convergence & KL Warmup Curves...")
    plot_figure_2_training_curves()

    print("\nGenerating Figure 3: ROC Curves...")
    plot_figure_3_roc_curves()

    print("\nGenerating Figure 4: Score Distributions & Threshold Calibration...")
    plot_figure_4_score_distributions()

    print("\nGenerating Figure 5: Textures vs. Objects Deep Learning Analysis...")
    plot_figure_5_texture_vs_object(results)

    print("\nAll figures generated successfully in folder: figures/")


if __name__ == "__main__":
    main()
