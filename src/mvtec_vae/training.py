"""Training loop with validation-based checkpoint selection and crash-safe resume."""

from __future__ import annotations

import json
import platform
from pathlib import Path
from typing import Any

import PIL
import numpy as np
import torch
from torch.utils.data import DataLoader

from .checkpoints import RunPaths
from .config import BETAS, IMAGE_SIZE, SELECTION_RULE, TrainingConfig
from .data import MVTecDataset, collate_images
from .models import ConvAutoencoder, loss_components
from .utils import get_logger, select_device, set_seed, sha256_file

log = get_logger("training")

#: Recorded in ``settings.json``. Runs trained before the seeding fix (the 195
#: checkpoints shipped with the original experiments) have no such field.
RNG_PROTOCOL = ("v2: set_seed(seed) before model init; per-epoch torch.manual_seed"
                "(seed * 100003 + epoch) controls shuffling and latent sampling")


def epoch_seed(seed: int, epoch: int) -> int:
    """Deterministic RNG seed for one epoch (makes resume equivalent to an uninterrupted run)."""
    return seed * 100003 + epoch


@torch.no_grad()
def validation_mse(model: ConvAutoencoder, loader: DataLoader, device: torch.device) -> float:
    """Mean per-image reconstruction MSE using deterministic (posterior-mean) decoding."""
    model.eval()
    error_sum, count = 0.0, 0
    for images in loader:
        images = images.to(device)
        reconstruction = model(images, sample=False)[0]
        error_sum += (reconstruction - images).square().flatten(1).mean(1).sum().item()
        count += len(images)
    return error_sum / count


def _metadata(category: str, model_name: str, seed: int, device: torch.device,
              manifest_path: Path, config: TrainingConfig) -> dict[str, Any]:
    return {"category": category, "model": model_name, "beta": BETAS[model_name], "seed": seed,
            "device": str(device), "python": platform.python_version(),
            "torch": str(torch.__version__), "pillow": PIL.__version__,
            "numpy": np.__version__, "manifest_sha256": sha256_file(manifest_path),
            "epochs_max": config.epochs, "batch_size": config.batch_size,
            "learning_rate": config.learning_rate, "warmup_epochs": config.warmup_epochs,
            "patience": config.patience, "input_size": [3, IMAGE_SIZE, IMAGE_SIZE],
            "selection": SELECTION_RULE, "rng_protocol": RNG_PROTOCOL}


def train(model_name: str, seed: int, category_root: str | Path, manifest_path: str | Path,
          output_dir: str | Path, config: TrainingConfig = TrainingConfig(), *,
          device: str = "auto") -> dict[str, Any]:
    """Train one model on one category; the run lands in ``output_dir/<model>_seed<seed>``.

    The checkpoint with the lowest normal-validation reconstruction MSE is saved as
    ``best.pt``. A ``resume.pt`` is written every epoch; re-invoking with identical
    settings continues an interrupted run, and it is deleted on normal completion.

    Raises:
        ValueError: invalid model name or seed.
        FileExistsError: the run directory holds results (not just a resumable run).
        FloatingPointError: the loss became non-finite.
    """
    if model_name not in BETAS or seed < 0:
        raise ValueError(f"Invalid model/seed: {model_name!r}, {seed}")
    paths = RunPaths(Path(output_dir) / f"{model_name}_seed{seed}")
    if paths.run_dir.exists() and any(paths.run_dir.iterdir()) and not paths.resume.is_file():
        raise FileExistsError(f"Run directory already contains files: {paths.run_dir}. "
                              "Choose a new output directory (or remove it to start fresh).")
    torch_device = select_device(device)
    category_root = Path(category_root)

    # Seed BEFORE building the model so weight initialisation is reproducible.
    set_seed(seed)
    train_loader = DataLoader(MVTecDataset(category_root, manifest_path, "train"),
                              batch_size=config.batch_size, shuffle=True,
                              collate_fn=collate_images, num_workers=0)
    validation_loader = DataLoader(MVTecDataset(category_root, manifest_path, "validation"),
                                   batch_size=config.batch_size, shuffle=False,
                                   collate_fn=collate_images, num_workers=0)
    model = ConvAutoencoder(model_name).to(torch_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    metadata = _metadata(category_root.name, model_name, seed, torch_device,
                         Path(manifest_path), config)

    start_epoch, best_mse, best_epoch = 1, float("inf"), 0
    history: list[dict[str, Any]] = []
    if paths.resume.is_file():
        resume = torch.load(paths.resume, map_location=torch_device, weights_only=True)
        comparable = {k: v for k, v in metadata.items() if k not in ("python", "torch", "pillow", "numpy")}
        saved = {k: v for k, v in resume["settings"].items() if k in comparable}
        if saved == comparable:
            model.load_state_dict(resume["model_state"])
            optimizer.load_state_dict(resume["optimizer_state"])
            start_epoch, best_mse = resume["epoch"] + 1, resume["best_mse"]
            best_epoch, history = resume["best_epoch"], resume["history"]
            log.info("Resuming from epoch %d (best so far: epoch %d, val_mse=%.6f)",
                     start_epoch, best_epoch, best_mse)
        else:
            log.warning("resume.pt settings differ from the current configuration; starting fresh.")
            paths.resume.unlink()

    paths.run_dir.mkdir(parents=True, exist_ok=True)
    paths.settings.write_text(json.dumps(metadata, indent=2) + "\n")

    for epoch in range(start_epoch, config.epochs + 1):
        torch.manual_seed(epoch_seed(seed, epoch))
        model.train()
        effective_beta = BETAS[model_name] * min(epoch / config.warmup_epochs, 1.0)
        total = reconstruction_total = kl_total = 0.0
        seen = 0
        for images in train_loader:
            images = images.to(torch_device)
            optimizer.zero_grad(set_to_none=True)
            reconstruction, mean, log_variance = model(images, sample=True)
            loss, reconstruction_loss, kl_loss = loss_components(
                images, reconstruction, mean, log_variance, effective_beta)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}")
            loss.backward()
            optimizer.step()
            n = len(images)
            total += loss.item() * n
            reconstruction_total += reconstruction_loss.item() * n
            kl_total += kl_loss.item() * n
            seen += n

        val_mse = validation_mse(model, validation_loader, torch_device)
        row = {"epoch": epoch, "train_loss": total / seen,
               "train_reconstruction_mse": reconstruction_total / seen,
               "train_kl_per_image_value": kl_total / seen,
               "effective_beta": effective_beta, "validation_reconstruction_mse": val_mse}
        history.append(row)
        log.info("epoch %d/%d train_loss=%.5f val_mse=%.6f", epoch, config.epochs,
                 row["train_loss"], val_mse)

        if val_mse < best_mse:
            best_mse, best_epoch = val_mse, epoch
            torch.save({"model_state": model.state_dict(), "settings": metadata,
                        "best_epoch": best_epoch, "best_validation_mse": best_mse}, paths.best)
        torch.save({"model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                    "epoch": epoch, "best_mse": best_mse, "best_epoch": best_epoch,
                    "history": history, "settings": metadata}, paths.resume)
        if epoch - best_epoch >= config.patience:
            log.info("Early stopping at epoch %d (no improvement for %d epochs).",
                     epoch, config.patience)
            break

    paths.history.write_text(json.dumps(history, indent=2) + "\n")
    if paths.resume.is_file():
        paths.resume.unlink()
    return {"run_dir": str(paths.run_dir), "best_epoch": best_epoch,
            "best_validation_mse": best_mse, "epochs_completed": len(history)}
