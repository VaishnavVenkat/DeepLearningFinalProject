"""UI-independent inference helpers used by the Streamlit app (and testable without it)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import CATEGORIES
from .models import ConvAutoencoder
from .scoring import is_defective, score_batch


def discover_checkpoints(runs_dir: str | Path) -> dict[str, list[Path]]:
    """Find ``<runs_dir>/<category>/<run>/best.pt`` files, grouped by category."""
    found: dict[str, list[Path]] = {c: [] for c in CATEGORIES}
    for checkpoint in sorted(Path(runs_dir).glob("*/*/best.pt")):
        category = checkpoint.parent.parent.name
        if category in found:
            found[category].append(checkpoint)
    return found


@dataclass(frozen=True)
class InferenceResult:
    """Outcome of scoring one image."""

    reconstruction: torch.Tensor  # [3, 128, 128]
    error_map: np.ndarray  # [128, 128]
    score: float
    threshold: float
    heatmap_max: float
    defective: bool


def infer(model: ConvAutoencoder, image: torch.Tensor, calibration: dict[str, Any],
          rule: str = "top1") -> InferenceResult:
    """Score a single preprocessed ``[3, 128, 128]`` image against calibrated thresholds."""
    if "thresholds" not in calibration or rule not in calibration["thresholds"]:
        raise KeyError(f"Calibration has no threshold for rule '{rule}'; recalibrate the run.")
    device = next(model.parameters()).device
    reconstruction, errors, scores = score_batch(model, image.unsqueeze(0).to(device))
    threshold = calibration["thresholds"][rule]
    score = float(scores[rule].item())
    return InferenceResult(
        reconstruction=reconstruction.squeeze(0).cpu(), error_map=errors.squeeze(0).cpu().numpy(),
        score=score, threshold=threshold,
        heatmap_max=calibration.get("heatmap_scale", threshold * 10),
        defective=is_defective(score, threshold))
