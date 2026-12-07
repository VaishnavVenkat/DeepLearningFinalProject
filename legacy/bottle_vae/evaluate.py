"""Normal-only calibration and held-out bottle evaluation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import BottleDataset
from .models import BETAS
from .train import load_checkpoint, select_device

RULES = ("top1", "mean")


def error_map(image: torch.Tensor, reconstruction: torch.Tensor) -> torch.Tensor:
    return (image - reconstruction).square().mean(dim=1)


def image_scores(errors: torch.Tensor) -> dict[str, torch.Tensor]:
    if errors.ndim != 3:
        raise ValueError("Expected [batch, height, width] error maps")
    flattened = errors.flatten(1)
    count = math.ceil(flattened.shape[1] * 0.01)
    return {"top1": flattened.topk(count, dim=1).values.mean(1),
            "mean": flattened.mean(1)}


def _verify_checkpoint(checkpoint: dict, manifest_path: Path) -> None:
    actual = hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest()
    if checkpoint["settings"]["manifest_sha256"] != actual:
        raise ValueError("Checkpoint and split manifest differ")


@torch.no_grad()
def calibrate(checkpoint_path: Path, data_root: Path, manifest_path: Path,
              output_path: Path) -> dict:
    device = select_device()
    model, checkpoint = load_checkpoint(checkpoint_path, device)
    _verify_checkpoint(checkpoint, manifest_path)
    dataset = BottleDataset(data_root, manifest_path, "calibration")
    scores = {rule: [] for rule in RULES}
    maps = []
    for record in dataset:
        image = record["image"].unsqueeze(0).to(device)
        reconstruction = model(image, sample=False)[0]
        errors = error_map(image, reconstruction)
        current = image_scores(errors)
        for rule in RULES:
            scores[rule].append(float(current[rule].item()))
        maps.append(errors.squeeze(0).cpu().numpy())
    thresholds = {rule: float(np.quantile(scores[rule], 0.95, method="linear")) for rule in RULES}
    heatmap_scale = float(np.quantile(np.concatenate([m.ravel() for m in maps]),
                                      0.99, method="linear"))
    result = {"checkpoint": str(checkpoint_path), "manifest_sha256":
              checkpoint["settings"]["manifest_sha256"], "category": dataset.root.name,
              "model": checkpoint["settings"]["model"],
              "seed": checkpoint["settings"]["seed"], "calibration_count": len(dataset),
              "quantile_method": "NumPy linear interpolation (method='linear')",
              "threshold_quantile": 0.95, "thresholds": thresholds,
              "heatmap_scale_quantile": 0.99, "heatmap_scale": heatmap_scale,
              "calibration_scores": scores,
              "calibration_images": [record["image"] for record in dataset.records]}
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n")
    return result


def binary_metrics(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Exact AUROC and average precision with grouped ties."""
    labels = np.asarray(labels, dtype=np.bool_)
    scores = np.asarray(scores, dtype=np.float64)
    if labels.shape != scores.shape or labels.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("Invalid metric inputs")
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        raise ValueError("Both classes are needed")
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    ends = np.r_[np.flatnonzero(np.diff(sorted_scores) != 0), len(scores) - 1]
    true_positive = np.cumsum(sorted_labels, dtype=np.int64)[ends]
    false_positive = ends + 1 - true_positive
    tpr = np.r_[0, true_positive / positives]
    fpr = np.r_[0, false_positive / negatives]
    auc = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))
    previous_tp = np.r_[0, true_positive[:-1]]
    ap = float(np.sum((true_positive - previous_tp) / positives *
                      (true_positive / (true_positive + false_positive))))
    return auc, ap


def stratified_bootstrap_auc(labels: np.ndarray, scores: np.ndarray,
                             *, seed: int = 42, replicates: int = 2000) -> list[float]:
    if replicates < 1:
        raise ValueError("Bootstrap replicates must be positive")
    labels = np.asarray(labels, dtype=np.bool_)
    scores = np.asarray(scores, dtype=np.float64)
    normal = np.flatnonzero(~labels)
    defective = np.flatnonzero(labels)
    rng = np.random.default_rng(seed)
    values = np.empty(replicates)
    for i in range(replicates):
        indices = np.r_[rng.choice(normal, len(normal), replace=True),
                        rng.choice(defective, len(defective), replace=True)]
        values[i] = binary_metrics(labels[indices], scores[indices])[0]
    return [float(value) for value in np.quantile(values, [0.025, 0.975], method="linear")]


@torch.no_grad()
def evaluate(checkpoint_path: Path, calibration_path: Path, data_root: Path,
             manifest_path: Path, output_dir: Path, *, bootstrap_replicates: int = 2000) -> dict:
    device = select_device()
    model, checkpoint = load_checkpoint(checkpoint_path, device)
    _verify_checkpoint(checkpoint, manifest_path)
    calibration = json.loads(Path(calibration_path).read_text())
    dataset = BottleDataset(data_root, manifest_path, "test")
    expected_calibration = BottleDataset(data_root, manifest_path, "calibration")
    if (calibration["manifest_sha256"] != checkpoint["settings"]["manifest_sha256"]
            or calibration.get("category", "bottle") != dataset.root.name
            or calibration["model"] != checkpoint["settings"]["model"]
            or calibration["seed"] != checkpoint["settings"]["seed"]
            or calibration["calibration_count"] != len(expected_calibration)
            or calibration["calibration_images"] != [r["image"] for r in expected_calibration.records]
            or calibration["quantile_method"] != "NumPy linear interpolation (method='linear')"
            or calibration["threshold_quantile"] != 0.95):
        raise ValueError("Calibration does not match checkpoint")
    for rule in RULES:
        if (len(calibration["calibration_scores"][rule]) != len(expected_calibration) or
                not np.isclose(calibration["thresholds"][rule],
                               np.quantile(calibration["calibration_scores"][rule],
                                           0.95, method="linear"))):
            raise ValueError("Calibration threshold or score count is inconsistent")
    rows = []
    pixel_scores = []
    pixel_labels = []
    for record in dataset:
        image = record["image"].unsqueeze(0).to(device)
        reconstruction = model(image, sample=False)[0]
        errors = error_map(image, reconstruction)
        scores = image_scores(errors)
        row = {"image_path": record["image_path"], "defect_type": record["defect_type"],
               "is_defective": int(record["defect_type"] != "good")}
        for rule in RULES:
            value = float(scores[rule].item())
            threshold = calibration["thresholds"][rule]
            row[f"{rule}_score"] = value
            row[f"{rule}_threshold"] = threshold
            row[f"{rule}_predicted_defect"] = int(value > threshold)
        original_width, original_height = record["original_size"]
        resized = F.interpolate(errors.unsqueeze(1), size=(original_height, original_width),
                                mode="bilinear", align_corners=False)
        pixel_scores.append(resized.squeeze().cpu().numpy().astype(np.float32).ravel())
        pixel_labels.append(record["mask"].numpy().ravel() if record["mask"] is not None
                            else np.zeros(original_width * original_height, dtype=np.bool_))
        rows.append(row)
    labels = np.asarray([row["is_defective"] for row in rows], dtype=np.bool_)
    defect_types = tuple(sorted({row["defect_type"] for row in rows if row["defect_type"] != "good"}))
    if any(not any(row["defect_type"] == defect for row in rows) for defect in defect_types):
        raise ValueError("Test set lacks a predefined defect type")
    metrics = {"category": dataset.root.name, "model": checkpoint["settings"]["model"],
               "seed": checkpoint["settings"]["seed"],
               "checkpoint": str(checkpoint_path), "calibration": str(calibration_path),
               "test_count": len(rows), "bootstrap_unit": "image", "bootstrap_seed": 42,
               "bootstrap_replicates": bootstrap_replicates, "image": {}}
    for rule in RULES:
        values = np.asarray([row[f"{rule}_score"] for row in rows])
        decisions = np.asarray([row[f"{rule}_predicted_defect"] for row in rows], dtype=np.bool_)
        auc, ap = binary_metrics(labels, values)
        by_type = {defect: float(np.mean([row[f"{rule}_predicted_defect"] for row in rows
                                           if row["defect_type"] == defect]))
                   for defect in defect_types}
        metrics["image"][rule] = {"auroc": auc, "average_precision": ap,
                                   "auroc_ci95": stratified_bootstrap_auc(
                                       labels, values, replicates=bootstrap_replicates),
                                   "defect_recall": float(decisions[labels].mean()),
                                   "normal_false_positive_rate": float(decisions[~labels].mean()),
                                   "recall_by_defect_type": by_type,
                                   "threshold": calibration["thresholds"][rule]}
    all_pixel_scores = np.concatenate(pixel_scores)
    all_pixel_labels = np.concatenate(pixel_labels)
    auc, ap = binary_metrics(all_pixel_labels, all_pixel_scores)
    metrics["pixel"] = {"auroc": auc, "average_precision": ap,
                        "positive_pixels": int(all_pixel_labels.sum()),
                        "total_pixels": len(all_pixel_labels),
                        "error_map_resize": "bilinear to original image dimensions, align_corners=False"}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "predictions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def summarize(metric_paths: list[Path], output_path: Path) -> dict:
    """Aggregate all predefined configurations without selecting on test scores."""
    runs = [json.loads(Path(path).read_text()) for path in metric_paths]
    expected = {(model, seed) for model in BETAS for seed in (0, 1, 2)}
    actual = {(run["model"], run["seed"]) for run in runs}
    if len(runs) != len(expected) or actual != expected:
        raise ValueError("Exactly one metric file per predefined model and seed is required")
    categories = {run.get("category", "bottle") for run in runs}
    if len(categories) != 1:
        raise ValueError("Cannot combine metrics from different object categories")
    result = {"category": categories.pop(), "runs": len(runs), "models": {}}
    for model in BETAS:
        selected = [run for run in runs if run["model"] == model]
        result["models"][model] = {}
        for rule in RULES:
            entries = selected[0]["image"][rule]
            names = ("auroc", "average_precision", "defect_recall", "normal_false_positive_rate")
            aggregate = {}
            for name in names:
                values = [run["image"][rule][name] for run in selected]
                aggregate[name] = {"mean": float(np.mean(values)),
                                   "std": float(np.std(values, ddof=1))}
            for defect in entries["recall_by_defect_type"]:
                values = [run["image"][rule]["recall_by_defect_type"][defect] for run in selected]
                aggregate[f"recall_{defect}"] = {"mean": float(np.mean(values)),
                                                  "std": float(np.std(values, ddof=1))}
            result["models"][model][rule] = aggregate
        for name in ("auroc", "average_precision"):
            values = [run["pixel"][name] for run in selected]
            result["models"][model].setdefault("pixel", {})[name] = {
                "mean": float(np.mean(values)), "std": float(np.std(values, ddof=1))}
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description="Calibrate or evaluate bottle checkpoints")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("calibrate", "evaluate"):
        action = sub.add_parser(name)
        action.add_argument("--checkpoint", type=Path, required=True)
        action.add_argument("--data-root", type=Path, default=Path("archive/bottle"))
        action.add_argument("--manifest", type=Path, default=Path("config/bottle_split_seed42.json"))
        if name == "calibrate":
            action.add_argument("--output", type=Path, required=True)
        else:
            action.add_argument("--calibration", type=Path, required=True)
            action.add_argument("--output-dir", type=Path, required=True)
            action.add_argument("--bootstrap-replicates", type=int, default=2000)
    summary = sub.add_parser("summarize")
    summary.add_argument("--metrics", nargs="+", type=Path, required=True)
    summary.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "calibrate":
        result = calibrate(args.checkpoint, args.data_root, args.manifest, args.output)
    elif args.command == "evaluate":
        result = evaluate(args.checkpoint, args.calibration, args.data_root,
                          args.manifest, args.output_dir,
                          bootstrap_replicates=args.bootstrap_replicates)
    else:
        result = summarize(args.metrics, args.output)
    print(json.dumps(result if args.command != "calibrate" else
                     {key: value for key, value in result.items() if key != "calibration_scores"}, indent=2))


if __name__ == "__main__":
    main()
