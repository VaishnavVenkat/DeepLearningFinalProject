"""Streamlit viewer: browse MVTec AD test images and inspect VAE anomaly detection.

Run from the repository root::

    streamlit run app/streamlit_app.py

Locations come from MVTEC_DATA_ROOT, MVTEC_SPLITS_DIR and MVTEC_RUNS_DIR (see README).
"""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st
from PIL import Image

from mvtec_vae.checkpoints import load_checkpoint
from mvtec_vae.config import CATEGORIES, SPLIT_SEED, resolve_paths
from mvtec_vae.data import MVTecDataset
from mvtec_vae.inference import discover_checkpoints, infer
from mvtec_vae.utils import select_device, sha256_file
from mvtec_vae.visualization import heatmap, outline_mask, tensor_to_image

PATHS = resolve_paths()
IMAGE_WIDTH = 360  # px; fixed width works on every supported Streamlit version


@st.cache_resource
def cached_model(checkpoint_path: str):
    return load_checkpoint(Path(checkpoint_path), select_device())


@st.cache_data
def cached_calibration(path: str) -> dict:
    return json.loads(Path(path).read_text())


def main() -> None:
    st.set_page_config(page_title="MVTec AD Defect Detector", layout="wide")
    st.title("MVTec AD - Unsupervised Defect Detection (VAE)")
    st.caption("Reconstruction-error anomaly detection. Scores are not probabilities. "
               "One model per product category, trained on defect-free images only.")

    by_category = discover_checkpoints(PATHS.runs_dir)
    available = [c for c in CATEGORIES if by_category[c]]
    if not available:
        st.error(f"No checkpoints found under `{PATHS.runs_dir}/<category>/<run>/best.pt`.\n\n"
                 "Train with `python -m mvtec_vae run --config configs/quick_25ep.json`, or set "
                 "`MVTEC_RUNS_DIR` to an existing runs folder (see the README).")
        return

    with st.sidebar:
        st.header("Controls")
        category = st.selectbox("Product category", available,
                                format_func=lambda c: c.replace("_", " ").title())
        checkpoint_path = st.selectbox("Run", by_category[category], format_func=lambda p: p.parent.name)
        rule = st.selectbox("Scoring rule", ("top1", "mean"), format_func=lambda v: (
            "Top 1% pixel errors" if v == "top1" else "Whole-image mean error"))
        reveal = st.checkbox("Reveal ground-truth defect outline", value=False)
        st.divider()
        st.caption(f"Data root: `{PATHS.data_root}`  \nRuns: `{PATHS.runs_dir}`")

    calibration_path = checkpoint_path.parent / "calibration.json"
    if not calibration_path.is_file():
        st.warning(f"Missing `{calibration_path}`. Run `python -m mvtec_vae calibrate ...`.")
        return
    calibration = cached_calibration(str(calibration_path))
    model, checkpoint = cached_model(str(checkpoint_path))
    settings = checkpoint["settings"]

    manifest, root = PATHS.manifest(category), PATHS.category_root(category)
    if not manifest.is_file():
        st.error(f"Split manifest not found: `{manifest}` (expected seed {SPLIT_SEED}).")
        return
    if calibration.get("manifest_sha256") != sha256_file(manifest):
        st.warning("The split manifest differs from the one this run was calibrated with; "
                   "thresholds may not correspond to this data.")
    if settings.get("epochs_max", 0) < 10:
        st.warning("Very short training run - for pipeline checks only, not final results.")
    try:
        dataset = MVTecDataset(root, manifest, "test")
    except (FileNotFoundError, ValueError) as exc:
        st.error(f"Could not load the dataset at `{root}`: {exc}")
        return

    a, b, c = st.columns(3)
    a.metric("Test images", len(dataset))
    b.metric("Model", settings["model"])
    c.metric("Selected epoch", checkpoint.get("best_epoch", "?"))

    index = st.selectbox("Test image", range(len(dataset)), format_func=lambda i: (
        f"[{'DEFECT' if dataset.records[i]['defect_type'] != 'good' else 'good'}] "
        f"{dataset.records[i]['defect_type']} - {dataset.records[i]['image']}"))
    record = dataset[index]
    result = infer(model, record["image"], calibration, rule)

    s, t, d = st.columns(3)
    s.metric("Anomaly score", f"{result.score:.5f}")
    t.metric("Threshold (95th pct. of normal calibration)", f"{result.threshold:.5f}")
    d.metric("Decision", "DEFECTIVE" if result.defective else "Normal",
             delta=f"{result.score - result.threshold:+.5f}", delta_color="inverse")
    truth = record["defect_type"]
    correct = result.defective == (truth != "good")
    st.info(f"Ground truth: **{truth.replace('_', ' ')}** - prediction "
            f"{'correct' if correct else 'wrong'}")

    with Image.open(root / record["image_path"]) as source:
        original = source.convert("RGB")
    if reveal and record["mask"] is not None:
        mask_path = root / dataset.records[index]["mask"]
        original = outline_mask(original, mask_path)
    left, middle, right = st.columns(3)
    left.image(original, caption="Original", width=IMAGE_WIDTH)
    middle.image(tensor_to_image(result.reconstruction), caption="Reconstruction (128x128)",
                 width=IMAGE_WIDTH)
    right.image(heatmap(result.error_map, result.heatmap_max),
                caption="Error heatmap (blue = low, yellow = high)", width=IMAGE_WIDTH)
    st.caption("Heatmap colour scale is fixed per run (99th percentile of calibration pixel errors).")

    table = PATHS.runs_dir / "results_table.csv"
    if table.is_file():
        with st.expander("Results table for this runs folder"):
            import csv
            with table.open() as handle:
                st.dataframe(list(csv.DictReader(handle)))


main()
