"""Simple all-category defect detection pipeline.

Trains one VAE (beta=1) per MVTec AD category, then calibrates thresholds and
evaluates on the official test set. Reuses any already-completed runs.

Usage:
    # Check environment and planned runs (no training)
    python -m bottle_vae.pipeline --check

    # Run training + calibration + evaluation for all 15 categories
    python -m bottle_vae.pipeline

    # Run a single category
    python -m bottle_vae.pipeline --category bottle

    # Launch interactive demo after training
    streamlit run demo.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from .data import CATEGORIES, load_manifest
from .evaluate import calibrate, evaluate
from .models import BETAS
from .train import load_checkpoint, select_device, train

DEFAULT_DATA_ROOT = Path("archive")
DEFAULT_MANIFEST_DIR = Path("config/splits")
DEFAULT_OUTPUT_DIR = Path("outputs")
DEFAULT_CONFIG = Path("config/simple_experiment.json")


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------

def read_config(path: Path) -> dict:
    """Load and validate the simple experiment config."""
    cfg = json.loads(Path(path).read_text())
    if cfg["model"] not in BETAS:
        raise ValueError(f"Unknown model in config: {cfg['model']}")
    if cfg["seed"] < 0:
        raise ValueError("Seed must be non-negative")
    return cfg


def _run_dir_name(model: str, seed: int) -> str:
    return f"{model}_seed{seed}"


# ---------------------------------------------------------------------------
# Single-run status
# ---------------------------------------------------------------------------

def run_status(run_dir: Path, model: str, seed: int, cfg: dict,
               manifest_sha256: str) -> str:
    """Return one of: 'pending', 'in_progress', 'trained', 'calibrated', 'complete'.

    * pending     — run directory is empty or absent
    * in_progress — training was interrupted; a resume.pt exists and can be continued
    * trained     — training finished (best.pt + history), but not yet calibrated
    * calibrated  — calibration done, evaluation still pending
    * complete    — all outputs present and settings match
    """
    if not run_dir.exists() or not any(run_dir.iterdir()):
        return "pending"

    # An in-progress (interrupted) training run — resume.pt is the signal.
    if (run_dir / "resume.pt").is_file():
        return "in_progress"

    has_training = (run_dir / "best.pt").is_file() and (run_dir / "history.json").is_file()
    has_calibration = (run_dir / "calibration.json").is_file()
    has_evaluation = ((run_dir / "evaluation/metrics.json").is_file()
                      and (run_dir / "evaluation/predictions.csv").is_file())

    if not has_training:
        raise ValueError(
            f"Unexpected partial contents in run directory: {run_dir}\n"
            "Delete it or choose a new --output-dir to restart."
        )

    if not has_calibration:
        return "trained"

    if not has_evaluation:
        return "calibrated"

    # All files present — this run is complete. We only enforce strict settings
    # matching if settings.json exists (best-effort; avoids blocking runs trained
    # with a previous config version that are already fully evaluated).
    settings_file = run_dir / "settings.json"
    if settings_file.is_file():
        settings = json.loads(settings_file.read_text())
        training_cfg = cfg["training"]
        expected = {
            "model": model, "seed": seed,
            "manifest_sha256": manifest_sha256,
        }
        mismatches = {k: (settings.get(k), v) for k, v in expected.items()
                      if settings.get(k) != v}
        if mismatches:
            raise ValueError(f"Run model/seed/manifest do not match config {mismatches}: {run_dir}")

    return "complete"


# ---------------------------------------------------------------------------
# Preflight / status report
# ---------------------------------------------------------------------------

def preflight(data_root: Path, manifest_dir: Path,
              output_dir: Path, cfg: dict) -> dict:
    """Return a status dict for all categories without training."""
    model, seed = cfg["model"], cfg["seed"]
    device = select_device()
    category_status: dict[str, dict] = {}

    for category in CATEGORIES:
        manifest = manifest_dir / f"{category}_split_seed42.json"
        run_dir = output_dir / category / _run_dir_name(model, seed)
        status_entry: dict = {"manifest": str(manifest)}

        if not (data_root / category).is_dir():
            status_entry["status"] = "data_missing"
            category_status[category] = status_entry
            continue
        if not manifest.is_file():
            status_entry["status"] = "manifest_missing"
            category_status[category] = status_entry
            continue

        try:
            manifest_data = load_manifest(manifest, data_root / category)
            sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
            status = run_status(run_dir, model, seed, cfg, sha)
            status_entry["status"] = status
            status_entry["train_count"] = len(manifest_data["splits"]["train"])
            status_entry["test_count"] = len(manifest_data["test"])
        except ValueError as exc:
            status_entry["status"] = f"error: {exc}"

        category_status[category] = status_entry

    pending = sum(1 for s in category_status.values() if s.get("status") == "pending")
    in_progress = sum(1 for s in category_status.values() if s.get("status") == "in_progress")
    complete = sum(1 for s in category_status.values() if s.get("status") == "complete")
    return {
        "device": str(device),
        "model": model,
        "seed": seed,
        "total_categories": len(CATEGORIES),
        "pending": pending,
        "in_progress": in_progress,
        "complete": complete,
        "ready_to_train": device.type != "cpu",
        "categories": category_status,
    }


# ---------------------------------------------------------------------------
# Single-category run
# ---------------------------------------------------------------------------

def run_category(category: str, data_root: Path, manifest_dir: Path,
                 output_dir: Path, cfg: dict) -> dict:
    """Train, calibrate, and evaluate one category.

    Automatically skips stages that are already done and resumes
    interrupted training via resume.pt.
    """
    model, seed = cfg["model"], cfg["seed"]
    manifest = manifest_dir / f"{category}_split_seed42.json"
    run_dir = output_dir / category / _run_dir_name(model, seed)
    checkpoint_path = run_dir / "best.pt"
    calibration_path = run_dir / "calibration.json"
    eval_dir = run_dir / "evaluation"
    sha = hashlib.sha256(manifest.read_bytes()).hexdigest()

    status = run_status(run_dir, model, seed, cfg, sha)

    if status == "complete":
        print(f"[{category}] Already complete — skipping.", flush=True)
        return json.loads((eval_dir / "metrics.json").read_text())

    print(f"\n{'='*60}", flush=True)
    print(f"[{category}] Status: {status}", flush=True)

    # --- Training (or resume) ---
    if status in ("pending", "in_progress"):
        if status == "in_progress":
            print(f"[{category}] Resuming interrupted training…", flush=True)
        else:
            print(f"[{category}] Training {model} seed={seed}…", flush=True)
        train(model, seed, data_root / category, manifest, output_dir / category,
              **cfg["training"])
        status = "trained"

    # --- Calibration ---
    if status == "trained":
        print(f"[{category}] Calibrating threshold…", flush=True)
        calibrate(checkpoint_path, data_root / category, manifest, calibration_path)
        status = "calibrated"

    # --- Evaluation ---
    if status == "calibrated":
        print(f"[{category}] Evaluating on test set…", flush=True)
        metrics = evaluate(
            checkpoint_path, calibration_path,
            data_root / category, manifest, eval_dir,
            bootstrap_replicates=cfg["auroc_bootstrap_replicates"],
        )
        return metrics

    raise RuntimeError(f"Unexpected status after pipeline steps: {status}")


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def run_all(data_root: Path, manifest_dir: Path, output_dir: Path,
            cfg: dict, categories: list[str] | None = None) -> dict:
    """Run the full pipeline for all (or selected) categories."""
    device = select_device()
    if device.type == "cpu":
        raise RuntimeError(
            "Full training requires a GPU (MPS or CUDA). "
            "Current device is CPU. Use Kaggle with GPU enabled."
        )

    targets = categories or list(CATEGORIES)
    results: dict[str, dict] = {}
    failed: list[str] = []

    for category in targets:
        manifest = manifest_dir / f"{category}_split_seed42.json"
        if not (data_root / category).is_dir():
            print(f"[{category}] SKIPPED — data not found at {data_root / category}",
                  flush=True)
            continue
        if not manifest.is_file():
            print(f"[{category}] SKIPPED — manifest not found: {manifest}",
                  flush=True)
            continue
        try:
            metrics = run_category(category, data_root, manifest_dir,
                                   output_dir, cfg)
            results[category] = {
                "auroc_top1": metrics["image"]["top1"]["auroc"],
                "auroc_mean": metrics["image"]["mean"]["auroc"],
                "pixel_auroc": metrics["pixel"]["auroc"],
                "defect_recall_top1": metrics["image"]["top1"]["defect_recall"],
                "normal_fpr_top1": metrics["image"]["top1"]["normal_false_positive_rate"],
            }
            print(f"[{category}] Done  AUROC={results[category]['auroc_top1']:.3f}",
                  flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[{category}] ERROR: {exc}", flush=True)
            failed.append(f"{category}: {exc}")

    summary = {
        "model": cfg["model"],
        "seed": cfg["seed"],
        "categories_attempted": len(targets),
        "categories_succeeded": len(results),
        "failed": failed,
        "results": results,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "pipeline_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    _print_table(results)
    return summary


def _print_table(results: dict) -> None:
    if not results:
        return
    print("\n" + "=" * 70)
    print(f"{'Category':<15} {'AUROC(top1)':>11} {'AUROC(mean)':>11} "
          f"{'Pixel AUROC':>11} {'Recall':>8} {'FPR':>6}")
    print("-" * 70)
    for cat, m in sorted(results.items()):
        print(f"{cat:<15} {m['auroc_top1']:>11.3f} {m['auroc_mean']:>11.3f} "
              f"{m['pixel_auroc']:>11.3f} {m['defect_recall_top1']:>8.3f} "
              f"{m['normal_fpr_top1']:>6.3f}")
    print("=" * 70 + "\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="All-category VAE defect detection pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT,
                        help="Root folder containing one sub-directory per MVTec AD category")
    parser.add_argument("--manifest-dir", type=Path, default=DEFAULT_MANIFEST_DIR,
                        help="Folder containing *_split_seed42.json manifest files")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help="Where to save checkpoints, calibration, and results")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help="Simple experiment config JSON")
    parser.add_argument("--check", action="store_true",
                        help="Print status for all categories without training")
    parser.add_argument("--category", type=str, default=None,
                        help="Run only this one category (e.g. bottle)")
    args = parser.parse_args()

    cfg = read_config(args.config)

    if args.check:
        plan = preflight(args.data_root, args.manifest_dir, args.output_dir, cfg)
        print(json.dumps(plan, indent=2))
        return

    categories = [args.category] if args.category else None
    result = run_all(args.data_root, args.manifest_dir, args.output_dir,
                     cfg, categories)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
