"""Run grids: status checks, train -> calibrate -> evaluate orchestration, result tables.

One implementation serves every protocol (the 12-run/200-epoch study, the single-run
25-epoch pipeline, or a smoke test); they differ only in the ``ExperimentConfig`` JSON.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

from .checkpoints import RunPaths, load_checkpoint
from .config import CATEGORIES, ExperimentConfig, Paths, SCORING_RULES
from .data import load_manifest
from .evaluation import calibrate, evaluate
from .metrics import aggregate_runs
from .training import train
from .utils import get_logger, select_device, sha256_file

log = get_logger("experiment")
STATES = ("pending", "in_progress", "trained", "calibrated", "complete")


def run_status(paths: RunPaths, model: str, seed: int, config: ExperimentConfig,
               manifest_sha256: str, calibration_count: int, test_count: int,
               category: str) -> str:
    """Classify a run directory; raise ``ValueError`` if it is inconsistent with ``config``.

    States: ``pending`` (absent/empty), ``in_progress`` (resumable ``resume.pt``),
    ``trained``, ``calibrated`` and ``complete`` (fully verified). Existing results are
    never overwritten: anything unexpected raises so it can be preserved and inspected.
    """
    run_dir = paths.run_dir
    if not run_dir.exists() or not any(run_dir.iterdir()):
        return "pending"
    if paths.settings.is_file():
        settings = json.loads(paths.settings.read_text())
        expected = {"model": model, "seed": seed, "manifest_sha256": manifest_sha256,
                    "epochs_max": config.training.epochs, "batch_size": config.training.batch_size,
                    "learning_rate": config.training.learning_rate,
                    "warmup_epochs": config.training.warmup_epochs,
                    "patience": config.training.patience}
        # Fields added by the corrected protocol default to the original behaviour, so the
        # 180 original runs (which lack them) still validate against the original configs.
        expected |= {"checkpoint_selection": config.training.checkpoint_selection,
                     "free_bits": config.training.free_bits}
        defaults = {"checkpoint_selection": "all_epochs", "free_bits": 0.0}
        mismatched = {k: (settings.get(k, defaults.get(k)), v) for k, v in expected.items()
                      if settings.get(k, defaults.get(k)) != v}
        if mismatched or settings.get("category", "bottle") != category:
            raise ValueError(f"Run settings do not match the experiment config "
                             f"{mismatched or 'category'}: {run_dir}")
    if paths.resume.is_file():
        return "in_progress"
    if not (paths.best.is_file() and paths.history.is_file() and paths.settings.is_file()):
        raise ValueError(f"Incomplete run directory: {run_dir}. Preserve it and use a new "
                         "output directory.")
    if not paths.calibration.is_file():
        return "trained"
    if not (paths.metrics.is_file() and paths.predictions.is_file()):
        return "calibrated"
    _verify_complete(paths, model, seed, config, manifest_sha256, calibration_count,
                     test_count, category)
    return "complete"


def selectable_history(history: list[dict[str, Any]], settings: dict[str, Any]
                       ) -> list[dict[str, Any]]:
    """History rows eligible for checkpoint selection under the run's recorded protocol."""
    if settings.get("checkpoint_selection", "all_epochs") == "post_warmup" and settings["beta"] > 0:
        return [r for r in history if r["epoch"] >= settings["warmup_epochs"]]
    return history


def _verify_complete(paths: RunPaths, model: str, seed: int, config: ExperimentConfig,
                     manifest_sha256: str, calibration_count: int, test_count: int,
                     category: str) -> None:
    settings = json.loads(paths.settings.read_text())
    _, checkpoint = load_checkpoint(paths.best, "cpu")
    history = json.loads(paths.history.read_text())
    if (checkpoint["settings"] != settings or not history
            or checkpoint.get("best_epoch") not in [r["epoch"] for r in history]
            or checkpoint.get("best_validation_mse")
            != min(r["validation_reconstruction_mse"] for r in selectable_history(history, settings))):
        raise ValueError(f"Checkpoint and settings differ: {paths.run_dir}")
    calibration = json.loads(paths.calibration.read_text())
    metrics = json.loads(paths.metrics.read_text())
    bad_calibration = (
        any(calibration.get(k) != v for k, v in (("model", model), ("seed", seed),
                                                 ("manifest_sha256", manifest_sha256)))
        or calibration.get("category", "bottle") != category
        or calibration.get("calibration_count") != calibration_count
        or any(len(calibration.get("calibration_scores", {}).get(r, [])) != calibration_count
               or r not in calibration.get("thresholds", {}) for r in SCORING_RULES))
    bad_metrics = (metrics.get("model") != model or metrics.get("seed") != seed
                   or metrics.get("category", "bottle") != category
                   or metrics.get("test_count") != test_count
                   or any(r not in metrics.get("image", {}) for r in SCORING_RULES)
                   or "pixel" not in metrics
                   or metrics.get("bootstrap_replicates") != config.bootstrap_replicates)
    if bad_calibration or bad_metrics:
        raise ValueError(f"Calibration or metrics do not match this run: {paths.run_dir}")
    with paths.predictions.open(newline="") as handle:
        if sum(1 for _ in csv.DictReader(handle)) != test_count:
            raise ValueError(f"Prediction count is not {test_count}: {paths.run_dir}")


def _category_plan(category: str, config: ExperimentConfig, paths: Paths) -> dict[str, Any]:
    root, manifest = paths.category_root(category), paths.manifest(category)
    if not root.is_dir():
        return {"status": "data_missing", "path": str(root)}
    if not manifest.is_file():
        return {"status": "manifest_missing", "path": str(manifest)}
    split = load_manifest(manifest, root)
    sha = sha256_file(manifest)
    status = {f"{m}_seed{s}": run_status(RunPaths(paths.run_dir(category, m, s)), m, s, config,
                                         sha, len(split["splits"]["calibration"]),
                                         len(split["test"]), category)
              for m in config.models for s in config.seeds}
    return {"status": "ok", "counts": split["counts"], "run_status": status}


def preflight(config: ExperimentConfig, paths: Paths, categories: Sequence[str] = CATEGORIES,
              *, device: str = "auto") -> dict[str, Any]:
    """Report data availability and per-run state without training anything."""
    target = select_device(device)
    plan = {c: _category_plan(c, config, paths) for c in categories}
    runs = [s for p in plan.values() for s in p.get("run_status", {}).values()]
    return {"experiment": config.name, "device": str(target), "runs_dir": str(paths.runs_dir),
            "categories": plan,
            "runs_total": len(categories) * len(config.models) * len(config.seeds),
            **{state: runs.count(state) for state in STATES},
            "gpu_available": target.type != "cpu"}


def run_category(category: str, config: ExperimentConfig, paths: Paths, *,
                 device: str = "auto") -> list[dict[str, Any]]:
    """Train/calibrate/evaluate every (model, seed) of one category, resuming what exists.

    Returns the per-run ``metrics.json`` records (reused ones are read back from disk).
    Writes ``<runs_dir>/<category>/summary.json`` when the grid has >= 2 seeds.
    """
    root, manifest = paths.category_root(category), paths.manifest(category)
    split = load_manifest(manifest, root)
    sha = sha256_file(manifest)
    results: list[dict[str, Any]] = []
    for model in config.models:
        for seed in config.seeds:
            rp = RunPaths(paths.run_dir(category, model, seed))
            state = run_status(rp, model, seed, config, sha, len(split["splits"]["calibration"]),
                               len(split["test"]), category)
            log.info("[%s] %s seed%d: %s", category, model, seed, state)
            if state in ("pending", "in_progress"):
                train(model, seed, root, manifest, rp.run_dir.parent, config.training,
                      device=device)
                state = "trained"
            if state == "trained":
                calibrate(rp.best, root, manifest, rp.calibration, device=device)
                state = "calibrated"
            if state == "calibrated":
                evaluate(rp.best, rp.calibration, root, manifest, rp.evaluation,
                         bootstrap_replicates=config.bootstrap_replicates, device=device)
            results.append(json.loads(rp.metrics.read_text()))
    if len(config.seeds) >= 2:
        summary = aggregate_runs(results, config.models, config.seeds)
        (paths.runs_dir / category / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return results


def run_experiment(config: ExperimentConfig, paths: Paths, categories: Sequence[str] = CATEGORIES,
                   *, device: str = "auto", allow_cpu: bool = False) -> dict[str, Any]:
    """Run an experiment over ``categories``; a failing category is logged and skipped."""
    plan = preflight(config, paths, categories, device=device)
    if not plan["gpu_available"] and not allow_cpu:
        raise RuntimeError("No CUDA/MPS device found; full runs are impractically slow on CPU. "
                           "Pass --allow-cpu to override (e.g. for smoke tests).")
    failed: dict[str, str] = {}
    for category in categories:
        if plan["categories"][category]["status"] != "ok":
            log.warning("[%s] skipped: %s", category, plan["categories"][category])
            failed[category] = plan["categories"][category]["status"]
            continue
        try:
            run_category(category, config, paths, device=device)
        except Exception as exc:  # keep going so one bad category does not lose the rest
            log.exception("[%s] failed", category)
            failed[category] = f"{type(exc).__name__}: {exc}"
    rows = result_rows(paths.runs_dir, categories, config.models, config.seeds)
    write_results_table(rows, paths.runs_dir / "results_table.csv")
    return {"experiment": config.name, "completed_runs": len(rows), "failed": failed}


# --- Result tables --------------------------------------------------------------------
ROW_FIELDS = ("category", "model", "seed", "epochs_completed", "best_epoch", "auroc_top1",
              "auroc_top1_ci_low", "auroc_top1_ci_high", "auroc_mean", "ap_top1", "recall_top1",
              "fpr_top1", "pixel_auroc", "pixel_ap")


def result_rows(runs_dir: str | Path, categories: Iterable[str] = CATEGORIES,
                models: Optional[Sequence[str]] = None,
                seeds: Optional[Sequence[int]] = None) -> list[dict[str, Any]]:
    """Flat per-run metric rows read from ``<runs_dir>/<category>/<model>_seed<n>/``."""
    rows: list[dict[str, Any]] = []
    for category in categories:
        for run_dir in sorted((Path(runs_dir) / category).glob("*_seed*")):
            rp = RunPaths(run_dir)
            if not rp.metrics.is_file():
                continue
            m = json.loads(rp.metrics.read_text())
            if (models and m["model"] not in models) or (seeds and m["seed"] not in seeds):
                continue
            history = json.loads(rp.history.read_text())
            best = min(selectable_history(history, json.loads(rp.settings.read_text())),
                       key=lambda r: r["validation_reconstruction_mse"])
            top1 = m["image"]["top1"]
            rows.append({"category": category, "model": m["model"], "seed": m["seed"],
                         "epochs_completed": len(history), "best_epoch": best["epoch"],
                         "auroc_top1": top1["auroc"], "auroc_top1_ci_low": top1["auroc_ci95"][0],
                         "auroc_top1_ci_high": top1["auroc_ci95"][1],
                         "auroc_mean": m["image"]["mean"]["auroc"],
                         "ap_top1": top1["average_precision"], "recall_top1": top1["defect_recall"],
                         "fpr_top1": top1["normal_false_positive_rate"],
                         "pixel_auroc": m["pixel"]["auroc"], "pixel_ap": m["pixel"]["average_precision"]})
    return rows


def write_results_table(rows: list[dict[str, Any]], destination: str | Path) -> None:
    """Write ``rows`` (from :func:`result_rows`) as CSV."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ROW_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
