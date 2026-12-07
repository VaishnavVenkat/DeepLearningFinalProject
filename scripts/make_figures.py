"""Regenerate README/report figures from stored run outputs (requires matplotlib).

Usage:
    python scripts/make_figures.py --runs-dir outputs_all --results-dir results --out-dir docs/figures

Reads ``results/full_200ep_by_category_model.csv`` (from export_results.py), per-run
``history.json`` / ``predictions.csv`` and, for the qualitative figure, checkpoints + dataset.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from mvtec_vae.checkpoints import RunPaths, load_checkpoint  # noqa: E402
from mvtec_vae.config import CATEGORIES, TEXTURE_CATEGORIES, resolve_paths  # noqa: E402
from mvtec_vae.data import MVTecDataset  # noqa: E402
from mvtec_vae.inference import infer  # noqa: E402
from mvtec_vae.utils import configure_logging, get_logger  # noqa: E402
from mvtec_vae.visualization import heatmap, outline_mask, tensor_to_image  # noqa: E402

log = get_logger("figures")
MODELS = ("ae", "vae_0.1", "vae_1", "vae_4")
LABELS = {"ae": "AE", "vae_0.1": "β-VAE β=0.1", "vae_1": "VAE β=1", "vae_4": "β-VAE β=4"}
COLORS = {"ae": "#0072B2", "vae_0.1": "#009E73", "vae_1": "#E69F00", "vae_4": "#CC79A7"}  # Okabe-Ito
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})


def read_csv(path: Path) -> list[dict]:
    with path.open() as handle:
        return list(csv.DictReader(handle))


def fig_auroc_grid(rows: list[dict], out: Path) -> None:
    by = {(r["category"], r["model"]): r for r in rows}
    order = sorted(CATEGORIES, key=lambda c: -np.mean([float(by[(c, m)]["auroc_top1_mean"]) for m in MODELS]))
    fig, ax = plt.subplots(figsize=(11, 4.2))
    width = 0.2
    for i, m in enumerate(MODELS):
        means = [float(by[(c, m)]["auroc_top1_mean"]) for c in order]
        stds = [float(by[(c, m)]["auroc_top1_std"]) for c in order]
        ax.bar(np.arange(len(order)) + (i - 1.5) * width, means, width, yerr=stds, capsize=1.5,
               color=COLORS[m], label=LABELS[m], error_kw={"lw": 0.8})
    ax.axhline(0.5, color="k", ls="--", lw=0.8)
    ax.text(len(order) - 0.5, 0.51, "chance", ha="right", va="bottom", fontsize=8)
    ax.set_xticks(range(len(order)), [c.replace("_", " ") + ("*" if c in TEXTURE_CATEGORIES else "") for c in order],
                  rotation=40, ha="right")
    ax.set_ylabel("Image AUROC (top-1% score)")
    ax.set_ylim(0, 1.05)
    ax.set_title("Image-level AUROC per category, mean ± std over 3 seeds (* = texture category)")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.32), frameon=False)
    fig.savefig(out / "auroc_by_category_model.png")
    plt.close(fig)


def fig_model_summary(rows: list[dict], out: Path) -> None:
    by = {(r["category"], r["model"]): r for r in rows}
    groups = {"All 15": CATEGORIES, "Texture (5)": [c for c in CATEGORIES if c in TEXTURE_CATEGORIES],
              "Object (10)": [c for c in CATEGORIES if c not in TEXTURE_CATEGORIES]}
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    width = 0.2
    for i, m in enumerate(MODELS):
        vals = [np.mean([float(by[(c, m)]["auroc_top1_mean"]) for c in cats]) for cats in groups.values()]
        ax.bar(np.arange(3) + (i - 1.5) * width, vals, width, color=COLORS[m], label=LABELS[m])
        for x, v in zip(np.arange(3) + (i - 1.5) * width, vals):
            ax.text(x, v + 0.005, f"{v:.3f}", ha="center", fontsize=7, rotation=90)
    ax.set_xticks(range(3), list(groups))
    ax.set_ylim(0.5, 0.85)
    ax.set_ylabel("Mean image AUROC (top-1% score)")
    ax.set_title("Effect of the KL weight β (mean over categories)")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.savefig(out / "beta_comparison.png")
    plt.close(fig)


def fig_training_curves(runs_dir: Path, out: Path, categories=("bottle", "hazelnut", "tile")) -> None:
    fig, axes = plt.subplots(1, len(categories), figsize=(11, 3.2), sharey=False)
    for ax, category in zip(axes, categories):
        for seed, style in zip(range(3), ("-", "--", ":")):
            h = json.loads((runs_dir / category / f"vae_1_seed{seed}/history.json").read_text())
            ep = [r["epoch"] for r in h]
            ax.plot(ep, [r["train_reconstruction_mse"] for r in h], style, color="#0072B2",
                    label="train" if seed == 0 else None)
            ax.plot(ep, [r["validation_reconstruction_mse"] for r in h], style, color="#D55E00",
                    label="validation" if seed == 0 else None)
        ax.axvspan(0, 20, color="#999999", alpha=0.12, lw=0)
        ax.set_yscale("log")
        ax.set_xlabel("epoch")
        ax.set_title(f"{category} (VAE β=1, seeds 0–2)")
    axes[0].set_ylabel("reconstruction MSE (log)")
    axes[0].legend(frameon=False)
    fig.suptitle("Training curves (shaded: 20-epoch KL warm-up; line style = seed)", y=1.02, fontsize=10)
    fig.savefig(out / "training_curves.png")
    plt.close(fig)


def fig_score_distributions(runs_dir: Path, out: Path, categories=("bottle", "hazelnut", "tile", "screw")) -> None:
    fig, axes = plt.subplots(1, len(categories), figsize=(12, 2.9))
    for ax, category in zip(axes, categories):
        rows = read_csv(runs_dir / category / "vae_1_seed0/evaluation/predictions.csv")
        good = [float(r["top1_score"]) for r in rows if r["is_defective"] == "0"]
        bad = [float(r["top1_score"]) for r in rows if r["is_defective"] == "1"]
        bins = np.linspace(0, max(good + bad), 25)
        ax.hist(good, bins, alpha=0.7, color="#009E73", label="normal test")
        ax.hist(bad, bins, alpha=0.6, color="#D55E00", label="defective test")
        ax.axvline(float(rows[0]["top1_threshold"]), color="k", ls="--", lw=1, label="threshold")
        ax.set_title(category)
        ax.set_xlabel("top-1% anomaly score")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Score distributions, VAE β=1 seed 0 (threshold = 95th percentile of normal calibration scores)",
                 y=1.03, fontsize=10)
    fig.savefig(out / "score_distributions.png")
    plt.close(fig)


def fig_qualitative(runs_dir: Path, out: Path, categories=("bottle", "hazelnut", "toothbrush", "tile", "metal_nut")) -> None:
    paths = resolve_paths()
    fig, axes = plt.subplots(3, len(categories), figsize=(2.4 * len(categories), 7.4))
    for col, category in enumerate(categories):
        rp = RunPaths(runs_dir / category / "vae_1_seed0")
        model, _ = load_checkpoint(rp.best, "cpu")
        calibration = json.loads(rp.calibration.read_text())
        root = paths.category_root(category)
        dataset = MVTecDataset(root, paths.manifest(category), "test")
        index = next(i for i, r in enumerate(dataset.records) if r["defect_type"] != "good")
        record = dataset[index]
        result = infer(model, record["image"], calibration, "top1")
        with Image.open(root / record["image_path"]) as src:
            original = outline_mask(src.convert("RGB"), root / dataset.records[index]["mask"])
        for row, (image, label) in enumerate(((original, "original + GT outline"),
                                              (tensor_to_image(result.reconstruction), "reconstruction"),
                                              (heatmap(result.error_map, result.heatmap_max), "error heatmap"))):
            ax = axes[row, col]
            ax.imshow(image)
            ax.set_xticks([]); ax.set_yticks([])
            if row == 0:
                ax.set_title(f"{category}\n{record['defect_type'].replace('_', ' ')}", fontsize=9)
            if col == 0:
                ax.set_ylabel(label)
            if row == 2:
                ax.set_xlabel(f"score {result.score:.3f} / thr {result.threshold:.3f}\n"
                              f"{'flagged' if result.defective else 'missed'}", fontsize=8)
    fig.suptitle("First defective test image per category (VAE β=1, seed 0, 200-epoch run)", fontsize=10)
    fig.savefig(out / "qualitative_examples.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-dir", type=Path, default=Path("outputs_all"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out-dir", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()
    configure_logging()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = read_csv(args.results_dir / "full_200ep_by_category_model.csv")
    fig_auroc_grid(rows, args.out_dir)
    fig_model_summary(rows, args.out_dir)
    fig_training_curves(args.runs_dir, args.out_dir)
    fig_score_distributions(args.runs_dir, args.out_dir)
    fig_qualitative(args.runs_dir, args.out_dir)
    log.info("wrote figures to %s", args.out_dir)


if __name__ == "__main__":
    main()
