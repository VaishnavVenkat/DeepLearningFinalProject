"""Run the fixed 12-run comparison locally or on Kaggle."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch

from .data import CATEGORIES, load_manifest
from .evaluate import calibrate, evaluate, summarize
from .models import BETAS
from .train import load_checkpoint, select_device, train


def read_experiment(path: Path) -> dict:
    config = json.loads(Path(path).read_text())
    if (config["models"] != list(BETAS)
            or config["seeds"] != [0, 1, 2]
            or config["training"] != {"epochs": 200, "batch_size": 16,
                                      "learning_rate": 0.001, "warmup_epochs": 20,
                                      "patience": 25}
            or config["image_scoring_rules"] != ["top1", "mean"]
            or config["normal_calibration_quantile"] != 0.95
            or config["auroc_bootstrap_replicates"] != 2000):
        raise ValueError("Experiment configuration differs from the predefined protocol")
    return config


def run_status(run_dir: Path, model: str, seed: int, config: dict,
               manifest_sha256: str, calibration_count: int = 42,
               test_count: int = 83, category: str = "bottle") -> str:
    """Accept only empty or fully verified run directories."""
    if not run_dir.exists() or not any(run_dir.iterdir()):
        return "pending"
    required = ("settings.json", "history.json", "best.pt", "calibration.json",
                "evaluation/predictions.csv", "evaluation/metrics.json")
    if any(not (run_dir / name).is_file() for name in required):
        raise ValueError(f"Incomplete run directory: {run_dir}. Preserve it and use a new output directory.")
    settings = json.loads((run_dir / "settings.json").read_text())
    expected = {"model": model, "seed": seed, "manifest_sha256": manifest_sha256,
                "epochs_max": config["training"]["epochs"],
                "batch_size": config["training"]["batch_size"],
                "learning_rate": config["training"]["learning_rate"],
                "warmup_epochs": config["training"]["warmup_epochs"],
                "patience": config["training"]["patience"]}
    if any(settings.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Run settings do not match the fixed experiment: {run_dir}")
    if settings.get("category", "bottle") != category:
        raise ValueError(f"Run category differs: {run_dir}")
    _, checkpoint = load_checkpoint(run_dir / "best.pt", torch.device("cpu"))
    history = json.loads((run_dir / "history.json").read_text())
    if (checkpoint["settings"] != settings or not history
            or checkpoint.get("best_epoch") not in [row["epoch"] for row in history]
            or checkpoint.get("best_validation_mse") != min(
                row["validation_reconstruction_mse"] for row in history)):
        raise ValueError(f"Checkpoint and settings differ: {run_dir}")
    calibration = json.loads((run_dir / "calibration.json").read_text())
    metrics = json.loads((run_dir / "evaluation/metrics.json").read_text())
    if (any(calibration.get(key) != value for key, value in
            (("model", model), ("seed", seed), ("manifest_sha256", manifest_sha256)))
            or calibration.get("category", "bottle") != category
            or calibration.get("calibration_count") != calibration_count
            or any(len(calibration.get("calibration_scores", {}).get(rule, [])) != calibration_count
                   or rule not in calibration.get("thresholds", {}) for rule in ("top1", "mean"))
            or metrics.get("model") != model or metrics.get("seed") != seed
            or metrics.get("category", "bottle") != category
            or metrics.get("test_count") != test_count
            or any(rule not in metrics.get("image", {}) for rule in ("top1", "mean"))
            or "pixel" not in metrics
            or metrics.get("bootstrap_replicates") != config["auroc_bootstrap_replicates"]):
        raise ValueError(f"Calibration or metrics do not match this run: {run_dir}")
    with (run_dir / "evaluation/predictions.csv").open(newline="") as handle:
        if sum(1 for _ in csv.DictReader(handle)) != test_count:
            raise ValueError(f"Prediction count is not {test_count}: {run_dir}")
    return "complete"


def preflight(data_root: Path, manifest: Path, config_path: Path, output_dir: Path) -> dict:
    config = read_experiment(config_path)
    split = load_manifest(manifest, data_root)
    device = select_device()
    fingerprint = hashlib.sha256(Path(manifest).read_bytes()).hexdigest()
    calibration_count = len(split["splits"]["calibration"])
    test_count = len(split["test"])
    status = {f"{model}_seed{seed}": run_status(Path(output_dir) / f"{model}_seed{seed}",
                                                 model, seed, config, fingerprint,
                                                 calibration_count, test_count, split["category"])
              for model in config["models"] for seed in config["seeds"]}
    plan = {"device": str(device), "category": split["category"], "counts": split["counts"],
            "models": config["models"], "seeds": config["seeds"],
            "run_count": len(config["models"]) * len(config["seeds"]),
            "output_dir": str(output_dir), "run_status": status,
            "full_training_ready": device.type != "cpu"}
    return plan


def run(data_root: Path, manifest: Path, config_path: Path, output_dir: Path) -> dict:
    plan = preflight(data_root, manifest, config_path, output_dir)
    print(json.dumps(plan, indent=2), flush=True)
    if not plan["full_training_ready"]:
        raise RuntimeError("Full 12-run experiment requires CUDA or MPS; use Kaggle GPU if needed")
    config = read_experiment(config_path)
    metric_paths = []
    for model_name in config["models"]:
        for seed in config["seeds"]:
            run_dir = Path(output_dir) / f"{model_name}_seed{seed}"
            if plan["run_status"][run_dir.name] == "complete":
                print(f"Reusing completed run: {run_dir}", flush=True)
            else:
                train(model_name, seed, data_root, manifest, output_dir,
                      **config["training"])
                checkpoint = run_dir / "best.pt"
                calibration_path = run_dir / "calibration.json"
                calibrate(checkpoint, data_root, manifest, calibration_path)
                evaluate(checkpoint, calibration_path, data_root, manifest,
                         run_dir / "evaluation",
                         bootstrap_replicates=config["auroc_bootstrap_replicates"])
            metric_paths.append(run_dir / "evaluation/metrics.json")
    return summarize(metric_paths, Path(output_dir) / "summary.json")


def all_categories_preflight(data_root: Path, manifest_dir: Path,
                             config_path: Path, output_dir: Path) -> dict:
    plans = {}
    for category in CATEGORIES:
        plans[category] = preflight(data_root / category,
                                    manifest_dir / f"{category}_split_seed42.json",
                                    config_path, output_dir / category)
    return {"category_count": len(CATEGORIES), "planned_runs": 12 * len(CATEGORIES),
            "categories": plans}


def run_all_categories(data_root: Path, manifest_dir: Path,
                       config_path: Path, output_dir: Path) -> dict:
    plan = all_categories_preflight(data_root, manifest_dir, config_path, output_dir)
    if any(not item["full_training_ready"] for item in plan["categories"].values()):
        raise RuntimeError("All-category training requires CUDA or MPS; use Kaggle GPU if needed")
    result = {"dataset": "MVTec AD", "category_count": len(CATEGORIES),
              "runs_per_category": 12, "categories": {}}
    for category in CATEGORIES:
        result["categories"][category] = run(
            data_root / category, manifest_dir / f"{category}_split_seed42.json",
            config_path, output_dir / category)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "all_categories_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description="Preflight or run the predefined 12-run bottle experiment")
    parser.add_argument("--data-root", type=Path, default=Path("archive/bottle"))
    parser.add_argument("--manifest", type=Path, default=Path("config/bottle_split_seed42.json"))
    parser.add_argument("--config", type=Path, default=Path("config/experiment.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--check", action="store_true", help="Verify data and settings without training")
    parser.add_argument("--all-categories", action="store_true",
                        help="Use all 15 MVTec AD categories (180 runs)")
    parser.add_argument("--manifest-dir", type=Path, default=Path("config/splits"))
    args = parser.parse_args()
    if args.all_categories:
        root = Path("archive") if args.data_root == Path("archive/bottle") else args.data_root
        result = (all_categories_preflight(root, args.manifest_dir,
                                           args.config, args.output_dir) if args.check
                  else run_all_categories(root, args.manifest_dir,
                                          args.config, args.output_dir))
    else:
        result = (preflight(args.data_root, args.manifest, args.config, args.output_dir)
                  if args.check else run(args.data_root, args.manifest,
                                         args.config, args.output_dir))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
