"""Normal-only threshold calibration and held-out test evaluation."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .checkpoints import load_checkpoint, verify_manifest
from .config import (BOOTSTRAP_SEED, DEFAULT_BOOTSTRAP_REPLICATES, HEATMAP_QUANTILE,
                     QUANTILE_METHOD, SCORING_RULES, THRESHOLD_QUANTILE)
from .data import MVTecDataset
from .metrics import binary_metrics, stratified_bootstrap_auc
from .scoring import heatmap_scale, quantile_threshold, score_batch
from .utils import get_logger, select_device

log = get_logger("evaluation")


@torch.no_grad()
def calibrate(checkpoint_path: str | Path, category_root: str | Path,
              manifest_path: str | Path, output_path: str | Path, *,
              device: str = "auto") -> dict[str, Any]:
    """Compute per-rule thresholds from the normal *calibration* split.

    The threshold is the 95th percentile of calibration scores; the heatmap scale is
    the 99th percentile of calibration pixel errors. Test data is never touched.
    """
    target = select_device(device)
    model, checkpoint = load_checkpoint(checkpoint_path, target)
    verify_manifest(checkpoint, manifest_path)
    dataset = MVTecDataset(category_root, manifest_path, "calibration")
    scores: dict[str, list[float]] = {rule: [] for rule in SCORING_RULES}
    maps: list[np.ndarray] = []
    for record in dataset:
        image = record["image"].unsqueeze(0).to(target)
        _, errors, current = score_batch(model, image)
        for rule in SCORING_RULES:
            scores[rule].append(float(current[rule].item()))
        maps.append(errors.squeeze(0).cpu().numpy())
    settings = checkpoint["settings"]
    result = {"checkpoint": str(checkpoint_path), "manifest_sha256": settings["manifest_sha256"],
              "category": dataset.root.name, "model": settings["model"], "seed": settings["seed"],
              "calibration_count": len(dataset), "quantile_method": QUANTILE_METHOD,
              "threshold_quantile": THRESHOLD_QUANTILE,
              "thresholds": {rule: quantile_threshold(scores[rule]) for rule in SCORING_RULES},
              "heatmap_scale_quantile": HEATMAP_QUANTILE, "heatmap_scale": heatmap_scale(maps),
              "calibration_scores": scores,
              "calibration_images": [r["image"] for r in dataset.records]}
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n")
    return result


def validate_calibration(calibration: dict[str, Any], checkpoint: dict[str, Any],
                         category_root: str | Path, manifest_path: str | Path) -> None:
    """Raise ``ValueError`` unless ``calibration`` belongs to this checkpoint and manifest."""
    expected = MVTecDataset(category_root, manifest_path, "calibration")
    settings = checkpoint["settings"]
    if (calibration["manifest_sha256"] != settings["manifest_sha256"]
            or calibration.get("category", "bottle") != expected.root.name
            or calibration["model"] != settings["model"]
            or calibration["seed"] != settings["seed"]
            or calibration["calibration_count"] != len(expected)
            or calibration["calibration_images"] != [r["image"] for r in expected.records]
            or calibration["quantile_method"] != QUANTILE_METHOD
            or calibration["threshold_quantile"] != THRESHOLD_QUANTILE):
        raise ValueError("Calibration does not match checkpoint")
    for rule in SCORING_RULES:
        values = calibration["calibration_scores"][rule]
        if len(values) != len(expected) or not np.isclose(calibration["thresholds"][rule],
                                                          quantile_threshold(values)):
            raise ValueError("Calibration threshold or score count is inconsistent")


@torch.no_grad()
def evaluate(checkpoint_path: str | Path, calibration_path: str | Path,
             category_root: str | Path, manifest_path: str | Path, output_dir: str | Path, *,
             bootstrap_replicates: int = DEFAULT_BOOTSTRAP_REPLICATES,
             device: str = "auto") -> dict[str, Any]:
    """Evaluate on the official test set with the calibrated thresholds.

    Writes ``predictions.csv`` (per image) and ``metrics.json`` (image AUROC/AP with
    stratified-bootstrap CIs, thresholded recall / false-positive rate, recall by defect
    type, and secondary pixel AUROC/AP at original resolution) to ``output_dir``.
    """
    target = select_device(device)
    model, checkpoint = load_checkpoint(checkpoint_path, target)
    verify_manifest(checkpoint, manifest_path)
    calibration = json.loads(Path(calibration_path).read_text())
    validate_calibration(calibration, checkpoint, category_root, manifest_path)
    dataset = MVTecDataset(category_root, manifest_path, "test")

    rows: list[dict[str, Any]] = []
    pixel_scores: list[np.ndarray] = []
    pixel_labels: list[np.ndarray] = []
    for record in dataset:
        image = record["image"].unsqueeze(0).to(target)
        _, errors, scores = score_batch(model, image)
        row: dict[str, Any] = {"image_path": record["image_path"],
                               "defect_type": record["defect_type"],
                               "is_defective": int(record["defect_type"] != "good")}
        for rule in SCORING_RULES:
            value = float(scores[rule].item())
            threshold = calibration["thresholds"][rule]
            row.update({f"{rule}_score": value, f"{rule}_threshold": threshold,
                        f"{rule}_predicted_defect": int(value > threshold)})
        width, height = record["original_size"]
        resized = F.interpolate(errors.unsqueeze(1), size=(height, width),
                                mode="bilinear", align_corners=False)
        pixel_scores.append(resized.squeeze().cpu().numpy().astype(np.float32).ravel())
        pixel_labels.append(record["mask"].numpy().ravel() if record["mask"] is not None
                            else np.zeros(width * height, dtype=np.bool_))
        rows.append(row)

    labels = np.asarray([r["is_defective"] for r in rows], dtype=np.bool_)
    defect_types = tuple(sorted({r["defect_type"] for r in rows if r["defect_type"] != "good"}))
    settings = checkpoint["settings"]
    metrics: dict[str, Any] = {
        "category": dataset.root.name, "model": settings["model"], "seed": settings["seed"],
        "checkpoint": str(checkpoint_path), "calibration": str(calibration_path),
        "test_count": len(rows), "bootstrap_unit": "image", "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_replicates": bootstrap_replicates, "image": {}}
    for rule in SCORING_RULES:
        values = np.asarray([r[f"{rule}_score"] for r in rows])
        decisions = np.asarray([r[f"{rule}_predicted_defect"] for r in rows], dtype=np.bool_)
        auc, ap = binary_metrics(labels, values)
        metrics["image"][rule] = {
            "auroc": auc, "average_precision": ap,
            "auroc_ci95": stratified_bootstrap_auc(labels, values, replicates=bootstrap_replicates),
            "defect_recall": float(decisions[labels].mean()),
            "normal_false_positive_rate": float(decisions[~labels].mean()),
            "recall_by_defect_type": {d: float(np.mean([r[f"{rule}_predicted_defect"] for r in rows
                                                        if r["defect_type"] == d]))
                                      for d in defect_types},
            "threshold": calibration["thresholds"][rule]}
    all_scores, all_labels = np.concatenate(pixel_scores), np.concatenate(pixel_labels)
    auc, ap = binary_metrics(all_labels, all_scores)
    metrics["pixel"] = {"auroc": auc, "average_precision": ap,
                        "positive_pixels": int(all_labels.sum()), "total_pixels": len(all_labels),
                        "error_map_resize": "bilinear to original image dimensions, align_corners=False"}

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "predictions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    log.info("%s %s seed%s: image AUROC top1=%.3f mean=%.3f, pixel AUROC=%.3f", dataset.root.name,
             settings["model"], settings["seed"], metrics["image"]["top1"]["auroc"],
             metrics["image"]["mean"]["auroc"], auc)
    return metrics
