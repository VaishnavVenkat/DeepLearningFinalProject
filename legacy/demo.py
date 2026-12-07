"""Interactive Streamlit viewer for all trained MVTec AD category checkpoints."""

import json
import os
import hashlib
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image, ImageFilter

from bottle_vae.data import CATEGORIES, MVTecDataset
from bottle_vae.evaluate import error_map, image_scores
from bottle_vae.train import load_checkpoint, select_device

# Environment configuration — override with environment variables if needed
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "archive"))
MANIFEST_DIR = Path(os.environ.get("MANIFEST_DIR", "config/splits"))
OUTPUT_ROOT = Path(os.environ.get("OUTPUT_ROOT", "outputs"))

# Legacy single-category variables still accepted if valid
_legacy_data = os.environ.get("BOTTLE_DATA_ROOT")
_legacy_output = os.environ.get("BOTTLE_OUTPUT_ROOT")
if _legacy_data and Path(_legacy_data).exists():
    DATA_ROOT = Path(_legacy_data)
if _legacy_output and Path(_legacy_output).exists():
    OUTPUT_ROOT = Path(_legacy_output)

# Safety check: if 'outputs' has 15 categories and OUTPUT_ROOT has fewer, use 'outputs'
if Path("outputs").is_dir():
    outputs_cats = len([d for d in Path("outputs").iterdir() if d.is_dir() and (d / "vae_1_seed0").is_dir()])
    curr_cats = len([d for d in OUTPUT_ROOT.iterdir() if d.is_dir()]) if OUTPUT_ROOT.is_dir() else 0
    if outputs_cats > curr_cats:
        OUTPUT_ROOT = Path("outputs")




# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

@st.cache_resource
def cached_model(checkpoint_path: str):
    return load_checkpoint(Path(checkpoint_path), select_device())


def heatmap(errors: np.ndarray, maximum: float) -> Image.Image:
    """Blue → yellow heatmap with a fixed calibration-derived scale."""
    scaled = np.clip(errors / max(maximum, 1e-12), 0, 1)
    rgb = np.stack((scaled, scaled * 0.8, 1 - scaled), axis=-1)
    return Image.fromarray((rgb * 255).astype(np.uint8), mode="RGB")


def outlined(original: Image.Image, mask_path: Path) -> Image.Image:
    """Overlay a red defect outline on the original image."""
    with Image.open(mask_path) as mask_image:
        mask = mask_image.convert("L").point(lambda v: 255 if v else 0)
    edge = (
        np.asarray(mask.filter(ImageFilter.MaxFilter(3)), dtype=np.uint8)
        > np.asarray(mask.filter(ImageFilter.MinFilter(3)), dtype=np.uint8)
    )
    rgb = np.asarray(original.convert("RGB")).copy()
    rgb[edge] = [255, 0, 0]
    return Image.fromarray(rgb)


def _discover_checkpoints() -> dict[str, list[Path]]:
    """Find all best.pt files and group them by category."""
    # New layout:  outputs/<category>/<model>_seed<n>/best.pt
    # Legacy layout: outputs/<model>_seed<n>/best.pt  (bottle only)
    by_category: dict[str, list[Path]] = {c: [] for c in CATEGORIES}
    for pt in sorted(OUTPUT_ROOT.rglob("best.pt")):
        parent = pt.parent       # e.g. vae_1_seed0
        grandparent = pt.parent.parent  # e.g. bottle
        if grandparent.name in CATEGORIES:
            by_category[grandparent.name].append(pt)
        elif grandparent == OUTPUT_ROOT:
            # Legacy flat layout — assume bottle
            by_category["bottle"].append(pt)
    return by_category


def _manifest_for(category: str) -> Path:
    """Return the split manifest path for a category."""
    if category == "bottle":
        # Accept either location
        legacy = Path("config/bottle_split_seed42.json")
        if legacy.is_file():
            return legacy
    return MANIFEST_DIR / f"{category}_split_seed42.json"


def _data_root_for(category: str) -> Path:
    """Return the data directory for a category."""
    if DATA_ROOT.name == category:
        return DATA_ROOT
    return DATA_ROOT / category


# ---------------------------------------------------------------------------
# Main Streamlit app
# ---------------------------------------------------------------------------

def main():
    st.set_page_config(page_title="MVTec AD Defect Detector", layout="wide")
    st.title("🔍 MVTec AD — Anomaly Detection Demo")
    st.caption(
        "Reconstruction-error defect detection · "
        "Scores are **not** probabilities · One VAE per product category"
    )

    by_category = _discover_checkpoints()
    available = [c for c in CATEGORIES if by_category[c]]

    if not available:
        st.error(
            f"No trained checkpoints found under **{OUTPUT_ROOT}**.\n\n"
            "Train the pipeline first:\n"
            "```\npython -m bottle_vae.pipeline\n```"
        )
        return

    # ---- Sidebar controls ------------------------------------------------
    with st.sidebar:
        st.header("Controls")
        category = st.selectbox("Product category", available,
                                format_func=lambda c: c.replace("_", " ").title())
        checkpoints = by_category[category]
        selected_pt = st.selectbox(
            "Model checkpoint",
            checkpoints,
            format_func=lambda p: p.parent.name,
        )
        rule = st.selectbox(
            "Scoring method",
            ("top1", "mean"),
            format_func=lambda v: "Top 1% pixel errors" if v == "top1"
                                  else "Whole-image mean error",
        )
        reveal = st.checkbox("Reveal ground-truth defect outline", value=False)
        st.divider()
        st.caption(
            "**Data root:** " + str(_data_root_for(category)) + "\n\n"
            "**Output root:** " + str(OUTPUT_ROOT)
        )

    # ---- Load model & calibration ----------------------------------------
    calibration_path = selected_pt.parent / "calibration.json"
    if not calibration_path.is_file():
        st.warning(
            f"Calibration file not found: `{calibration_path}`\n\n"
            "Run `python -m bottle_vae.pipeline` to generate it."
        )
        return

    calibration = json.loads(calibration_path.read_text())
    model, checkpoint = cached_model(str(selected_pt))
    settings = checkpoint["settings"]

    data_root = _data_root_for(category)
    manifest = _manifest_for(category)

    if not manifest.is_file():
        st.error(f"Split manifest not found: `{manifest}`")
        return

    # Validate calibration matches checkpoint + current manifest
    current_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    mismatches = []
    if calibration.get("model") != settings.get("model"):
        mismatches.append(f"Model ({calibration.get('model')} vs {settings.get('model')})")
    if calibration.get("seed") != settings.get("seed"):
        mismatches.append(f"Seed ({calibration.get('seed')} vs {settings.get('seed')})")
    if calibration.get("manifest_sha256") != current_sha:
        mismatches.append("Split manifest hash")

    if mismatches:
        st.info(f"Notice: Checkpoint/calibration metadata differences: {', '.join(mismatches)}")

    if "thresholds" not in calibration:
        st.error(f"Calibration file `{calibration_path}` is missing threshold values. Please recalibrate.")
        return

    # One-epoch trial warning (only if epochs_max is literally 1)
    if settings.get("epochs_max") == 1:
        st.warning("⚠️ 1-epoch trial checkpoint. Results are not final.")


    # ---- Dataset ---------------------------------------------------------
    try:
        dataset = MVTecDataset(data_root, manifest, "test")
    except Exception as exc:
        st.error(f"Could not load dataset: {exc}")
        return

    # ---- Header info -----------------------------------------------------
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Test images", len(dataset))
    col_b.metric("Model", settings["model"])
    col_c.metric("Checkpoint epoch", checkpoint.get("best_epoch", "?"))

    # ---- Gallery ---------------------------------------------------------
    with st.expander("📷 Sample gallery (good + defect types)", expanded=False):
        defect_types = sorted({r["defect_type"] for r in dataset.records
                               if r["defect_type"] != "good"})
        kinds = ["good"] + defect_types[:3]
        example_records = []
        for kind in kinds:
            match = next((r for r in dataset.records if r["defect_type"] == kind), None)
            if match:
                example_records.append(match)
        cols = st.columns(len(example_records))
        for col, rec in zip(cols, example_records):
            img_path = data_root / rec["image"]
            if img_path.is_file():
                col.image(str(img_path), caption=rec["defect_type"].replace("_", " "))

    # ---- Image picker ----------------------------------------------------
    st.subheader("Select a test image")
    index = st.selectbox(
        "Test image",
        range(len(dataset)),
        format_func=lambda i: (
            f"[{'DEFECT' if dataset.records[i]['defect_type'] != 'good' else 'good':>6}]  "
            f"{dataset.records[i]['defect_type']:<20}  {dataset.records[i]['image']}"
        ),
    )

    # ---- Inference -------------------------------------------------------
    record = dataset[index]
    with Image.open(data_root / record["image_path"]) as src:
        original = src.convert("RGB")

    device = next(model.parameters()).device
    with torch.no_grad():
        image_tensor = record["image"].unsqueeze(0).to(device)
        reconstruction_tensor = model(image_tensor, sample=False)[0]
        errors = error_map(image_tensor, reconstruction_tensor)
        score = float(image_scores(errors)[rule].item())

    threshold = calibration["thresholds"][rule]
    is_defective = score > threshold
    heatmap_max = calibration.get("heatmap_scale", threshold * 10)

    # ---- Scores ----------------------------------------------------------
    score_col, thresh_col, decision_col = st.columns(3)
    score_col.metric("Anomaly score", f"{score:.5f}")
    thresh_col.metric("Threshold (95th pct normal)", f"{threshold:.5f}")
    decision_col.metric(
        "Decision",
        "🔴 DEFECTIVE" if is_defective else "🟢 Normal",
        delta=f"{score - threshold:+.5f}",
        delta_color="inverse",
    )

    true_label = record["defect_type"]
    correct = (is_defective and true_label != "good") or (not is_defective and true_label == "good")
    if true_label != "good":
        st.info(f"Ground truth: **{true_label.replace('_', ' ')}** · "
                f"Prediction {'✅ correct' if correct else '❌ wrong'}")
    else:
        st.info(f"Ground truth: **good** · "
                f"Prediction {'✅ correct' if correct else '❌ wrong'}")

    # ---- Apply optional outline ------------------------------------------
    display_original = original
    if reveal and record.get("mask") is not None:
        mask_path = data_root / dataset.records[index]["mask"]
        if mask_path.is_file():
            display_original = outlined(original, mask_path)

    # ---- Image columns ---------------------------------------------------
    reconstruction_image = Image.fromarray(
        (reconstruction_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255)
        .clip(0, 255).astype(np.uint8)
    )
    errors_image = heatmap(errors.squeeze(0).cpu().numpy(), heatmap_max)

    img_cols = st.columns(3)
    img_cols[0].image(display_original, caption="Original", use_container_width=True)
    img_cols[1].image(reconstruction_image, caption="Reconstruction (128×128)",
                      use_container_width=True)
    img_cols[2].image(errors_image, caption="Error heatmap (blue=low, yellow=high)",
                      use_container_width=True)

    st.caption(
        "Heatmap uses a fixed color scale from normal calibration images. "
        "Scores are computed on 128×128 full-image reconstructions."
    )

    # ---- Results table (if summary exists) --------------------------------
    summary_path = OUTPUT_ROOT / "pipeline_summary.json"
    if summary_path.is_file():
        with st.expander("📊 All-category results", expanded=False):
            summary = json.loads(summary_path.read_text())
            if summary.get("results"):
                rows = [
                    {
                        "Category": cat,
                        "AUROC (top1)": f"{v['auroc_top1']:.3f}",
                        "AUROC (mean)": f"{v['auroc_mean']:.3f}",
                        "Pixel AUROC": f"{v['pixel_auroc']:.3f}",
                        "Recall": f"{v['defect_recall_top1']:.3f}",
                        "FPR": f"{v['normal_fpr_top1']:.3f}",
                    }
                    for cat, v in sorted(summary["results"].items())
                ]
                st.table(rows)


if __name__ == "__main__":
    main()
