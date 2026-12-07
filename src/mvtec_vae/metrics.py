"""Exact ranking metrics, bootstrap intervals and cross-seed aggregation."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from .config import BOOTSTRAP_SEED, DEFAULT_BOOTSTRAP_REPLICATES, SCORING_RULES


def binary_metrics(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Exact AUROC (trapezoidal) and average precision, with tied scores grouped.

    Raises:
        ValueError: shape mismatch, non-finite scores, or only one class present.
    """
    labels = np.asarray(labels, dtype=np.bool_)
    scores = np.asarray(scores, dtype=np.float64)
    if labels.shape != scores.shape or labels.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("Invalid metric inputs")
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        raise ValueError("Both classes are needed")
    order = np.argsort(-scores, kind="stable")
    sorted_scores, sorted_labels = scores[order], labels[order]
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


def stratified_bootstrap_auc(labels: np.ndarray, scores: np.ndarray, *,
                             seed: int = BOOTSTRAP_SEED,
                             replicates: int = DEFAULT_BOOTSTRAP_REPLICATES) -> list[float]:
    """95% percentile bootstrap interval for AUROC, resampling normal and defective images."""
    if replicates < 1:
        raise ValueError("Bootstrap replicates must be positive")
    labels = np.asarray(labels, dtype=np.bool_)
    scores = np.asarray(scores, dtype=np.float64)
    normal, defective = np.flatnonzero(~labels), np.flatnonzero(labels)
    rng = np.random.default_rng(seed)
    values = np.empty(replicates)
    for i in range(replicates):
        indices = np.r_[rng.choice(normal, len(normal), replace=True),
                        rng.choice(defective, len(defective), replace=True)]
        values[i] = binary_metrics(labels[indices], scores[indices])[0]
    return [float(v) for v in np.quantile(values, [0.025, 0.975], method="linear")]


def _mean_std(values: Sequence[float]) -> dict[str, float]:
    return {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1))}


def aggregate_runs(runs: Sequence[Mapping[str, Any]], models: Sequence[str],
                   seeds: Sequence[int]) -> dict[str, Any]:
    """Mean and sample std (ddof=1) over seeds for every model, from per-run ``metrics.json``.

    Requires exactly one metrics record per (model, seed) of one category.
    """
    expected = {(m, s) for m in models for s in seeds}
    actual = {(r["model"], r["seed"]) for r in runs}
    if len(runs) != len(expected) or actual != expected:
        raise ValueError("Exactly one metric file per configured model and seed is required")
    categories = {r.get("category", "bottle") for r in runs}
    if len(categories) != 1:
        raise ValueError("Cannot combine metrics from different object categories")
    result: dict[str, Any] = {"category": categories.pop(), "runs": len(runs), "models": {}}
    for model in models:
        selected = [r for r in runs if r["model"] == model]
        result["models"][model] = {}
        for rule in SCORING_RULES:
            aggregate = {name: _mean_std([r["image"][rule][name] for r in selected])
                         for name in ("auroc", "average_precision", "defect_recall",
                                      "normal_false_positive_rate")}
            for defect in selected[0]["image"][rule]["recall_by_defect_type"]:
                aggregate[f"recall_{defect}"] = _mean_std(
                    [r["image"][rule]["recall_by_defect_type"][defect] for r in selected])
            result["models"][model][rule] = aggregate
        result["models"][model]["pixel"] = {
            name: _mean_std([r["pixel"][name] for r in selected])
            for name in ("auroc", "average_precision")}
    return result
