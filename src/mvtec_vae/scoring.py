"""Anomaly scoring: pixel error maps, image-level scores and calibrated thresholds."""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import torch

from .config import HEATMAP_QUANTILE, THRESHOLD_QUANTILE, TOP_FRACTION
from .models import ConvAutoencoder


def error_map(image: torch.Tensor, reconstruction: torch.Tensor) -> torch.Tensor:
    """Squared reconstruction error averaged over colour channels: ``[B, H, W]``."""
    return (image - reconstruction).square().mean(dim=1)


def image_scores(errors: torch.Tensor) -> dict[str, torch.Tensor]:
    """Image-level anomaly scores from ``[B, H, W]`` error maps.

    * ``top1``: mean of the highest 1% of pixel errors (count rounded up) - the primary rule.
    * ``mean``: whole-image mean error.
    """
    if errors.ndim != 3:
        raise ValueError("Expected [batch, height, width] error maps")
    flattened = errors.flatten(1)
    count = math.ceil(flattened.shape[1] * TOP_FRACTION)
    return {"top1": flattened.topk(count, dim=1).values.mean(1), "mean": flattened.mean(1)}


@torch.no_grad()
def score_batch(model: ConvAutoencoder, images: torch.Tensor
                ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Reconstruct ``images`` and return ``(reconstruction, error_maps, scores)``."""
    reconstruction = model.reconstruct(images)
    errors = error_map(images, reconstruction)
    return reconstruction, errors, image_scores(errors)


def quantile_threshold(scores: Iterable[float], quantile: float = THRESHOLD_QUANTILE) -> float:
    """Empirical normal-score quantile (NumPy ``linear`` interpolation) used as threshold."""
    return float(np.quantile(list(scores), quantile, method="linear"))


def heatmap_scale(error_maps: Iterable[np.ndarray], quantile: float = HEATMAP_QUANTILE) -> float:
    """Fixed colour-scale maximum: a high quantile of all calibration pixel errors."""
    return float(np.quantile(np.concatenate([m.ravel() for m in error_maps]), quantile,
                             method="linear"))


def is_defective(score: float, threshold: float) -> bool:
    """Decision rule: a score strictly above the threshold is called defective."""
    return score > threshold
