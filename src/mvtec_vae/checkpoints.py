"""Checkpoint IO and run-directory layout."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .models import ConvAutoencoder
from .utils import select_device, sha256_file


@dataclass(frozen=True)
class RunPaths:
    """File layout of one run directory (identical to the original experiment outputs)."""

    run_dir: Path

    @property
    def best(self) -> Path: return self.run_dir / "best.pt"
    @property
    def resume(self) -> Path: return self.run_dir / "resume.pt"
    @property
    def settings(self) -> Path: return self.run_dir / "settings.json"
    @property
    def history(self) -> Path: return self.run_dir / "history.json"
    @property
    def summary(self) -> Path: return self.run_dir / "training_summary.json"
    @property
    def calibration(self) -> Path: return self.run_dir / "calibration.json"
    @property
    def evaluation(self) -> Path: return self.run_dir / "evaluation"
    @property
    def metrics(self) -> Path: return self.evaluation / "metrics.json"
    @property
    def predictions(self) -> Path: return self.evaluation / "predictions.csv"


def load_checkpoint(path: str | Path, device: torch.device | str | None = None, *,
                    trusted: bool = False) -> tuple[ConvAutoencoder, dict[str, Any]]:
    """Load a ``best.pt`` checkpoint into an eval-mode model.

    Uses ``torch.load(weights_only=True)`` so a checkpoint cannot execute code. All
    checkpoints produced by this project (tensors, numbers and strings) load that way.
    Set ``trusted=True`` only for files you created yourself and that fail to load.

    Returns:
        ``(model, checkpoint)`` where ``checkpoint["settings"]`` holds the training metadata.
    """
    target = select_device() if device is None else torch.device(device)
    checkpoint = torch.load(path, map_location=target, weights_only=not trusted)
    model = ConvAutoencoder(checkpoint["settings"]["model"]).to(target)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint


def verify_manifest(checkpoint: dict[str, Any], manifest_path: str | Path) -> None:
    """Ensure the checkpoint was trained with exactly this split manifest."""
    if checkpoint["settings"]["manifest_sha256"] != sha256_file(manifest_path):
        raise ValueError("Checkpoint and split manifest differ")
