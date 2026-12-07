"""Shared training entry point; selects checkpoints on normal validation MSE."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .data import BottleDataset
from .models import BETAS, BottleAutoencoder, loss_components


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _image_batch(records):
    return torch.stack([record["image"] for record in records])


@torch.no_grad()
def validation_mse(model: BottleAutoencoder, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    error_sum = 0.0
    image_count = 0
    for images in loader:
        images = images.to(device)
        reconstruction, _, _ = model(images, sample=False)
        error_sum += (reconstruction - images).square().flatten(1).mean(1).sum().item()
        image_count += len(images)
    return error_sum / image_count


def train(model_name: str, seed: int, data_root: Path, manifest_path: Path,
          output_dir: Path, *, epochs: int = 25, batch_size: int = 16,
          learning_rate: float = 0.001, warmup_epochs: int = 5,
          patience: int = 8) -> dict:
    """Train one model run, saving a resume checkpoint after every epoch.

    If a ``resume.pt`` file already exists in the run directory (from a
    previous interrupted run with the same settings), training automatically
    continues from where it left off.  The file is deleted once training
    finishes normally.
    """
    if model_name not in BETAS or seed < 0 or epochs < 1 or batch_size < 1 or warmup_epochs < 1 or patience < 1:
        raise ValueError("Invalid training configuration")

    run_dir = Path(output_dir) / f"{model_name}_seed{seed}"
    resume_path = run_dir / "resume.pt"

    # Allow resuming an interrupted run; block other non-empty directories.
    if run_dir.exists() and any(run_dir.iterdir()) and not resume_path.is_file():
        raise FileExistsError(
            f"Run directory already contains files: {run_dir}. "
            "Choose a new output directory (or delete it to start fresh)."
        )

    device = select_device()
    train_data = BottleDataset(data_root, manifest_path, "train")
    validation_data = BottleDataset(data_root, manifest_path, "validation")
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True,
                              collate_fn=_image_batch, num_workers=0)
    validation_loader = DataLoader(validation_data, batch_size=batch_size, shuffle=False,
                                   collate_fn=_image_batch, num_workers=0)

    model = BottleAutoencoder(model_name).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    manifest_sha256 = hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest()
    metadata = {"category": Path(data_root).name,
                "model": model_name, "beta": BETAS[model_name], "seed": seed,
                "device": str(device), "python": platform.python_version(),
                "torch": str(torch.__version__), "pillow": _pillow_version(),
                "numpy": _numpy_version(), "manifest_sha256": manifest_sha256,
                "epochs_max": epochs, "batch_size": batch_size,
                "learning_rate": learning_rate, "warmup_epochs": warmup_epochs,
                "patience": patience, "input_size": [3, 128, 128],
                "selection": "minimum deterministic normal-validation reconstruction MSE"}

    # --- Resume from a previous interrupted run if possible ---
    start_epoch = 1
    best_mse = float("inf")
    best_epoch = 0
    history: list[dict] = []

    if resume_path.is_file():
        resume = torch.load(resume_path, map_location=device, weights_only=False)
        # Only resume if the saved settings exactly match the current config.
        if resume.get("settings") == metadata:
            model.load_state_dict(resume["model_state"])
            optimizer.load_state_dict(resume["optimizer_state"])
            start_epoch = resume["epoch"] + 1
            best_mse = resume["best_mse"]
            best_epoch = resume["best_epoch"]
            history = resume["history"]
            print(f"Resuming from epoch {start_epoch} "
                  f"(best so far: epoch {best_epoch}, val_mse={best_mse:.6f})", flush=True)
        else:
            print("resume.pt settings mismatch — starting fresh.", flush=True)
            resume_path.unlink()

    # Seed after potential resume so dataloader shuffle is deterministic from start_epoch.
    seed_everything(seed + start_epoch)

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "settings.json").write_text(json.dumps(metadata, indent=2) + "\n")

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        effective_beta = BETAS[model_name] * min(epoch / warmup_epochs, 1.0)
        total = reconstruction_total = kl_total = 0.0
        seen = 0
        for images in train_loader:
            images = images.to(device)
            optimizer.zero_grad(set_to_none=True)
            reconstruction, mean, log_variance = model(images, sample=True)
            loss, reconstruction_loss, kl_loss = loss_components(
                images, reconstruction, mean, log_variance, effective_beta)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at epoch {epoch}")
            loss.backward()
            optimizer.step()
            count = len(images)
            total += loss.item() * count
            reconstruction_total += reconstruction_loss.item() * count
            kl_total += kl_loss.item() * count
            seen += count

        val_mse = validation_mse(model, validation_loader, device)
        row = {"epoch": epoch, "train_loss": total / seen,
               "train_reconstruction_mse": reconstruction_total / seen,
               "train_kl_per_image_value": kl_total / seen,
               "effective_beta": effective_beta, "validation_reconstruction_mse": val_mse}
        history.append(row)
        print(json.dumps(row), flush=True)

        if val_mse < best_mse:
            best_mse, best_epoch = val_mse, epoch
            torch.save({"model_state": model.state_dict(), "settings": metadata,
                        "best_epoch": best_epoch, "best_validation_mse": best_mse},
                       run_dir / "best.pt")

        # Save a resume checkpoint after every epoch so we can pick up here
        # if the process is interrupted (Ctrl-C, timeout, crash, etc.).
        torch.save({
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "epoch": epoch,
            "best_mse": best_mse,
            "best_epoch": best_epoch,
            "history": history,
            "settings": metadata,
        }, resume_path)

        if epoch - best_epoch >= patience:
            print(f"Early stopping at epoch {epoch} (no improvement for {patience} epochs).",
                  flush=True)
            break

    (run_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n")

    # Clean up the resume checkpoint now that training finished cleanly.
    if resume_path.is_file():
        resume_path.unlink()

    return {"run_dir": str(run_dir), "best_epoch": best_epoch,
            "best_validation_mse": best_mse, "epochs_completed": len(history)}


def _pillow_version():
    import PIL
    return PIL.__version__


def _numpy_version():
    import numpy
    return numpy.__version__


def load_checkpoint(path: Path, device: torch.device | None = None):
    device = select_device() if device is None else device
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = BottleAutoencoder(checkpoint["settings"]["model"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint


def main():
    parser = argparse.ArgumentParser(description="Train one predefined bottle autoencoder run")
    parser.add_argument("--model", required=True, choices=BETAS)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--data-root", type=Path, default=Path("archive/bottle"))
    parser.add_argument("--manifest", type=Path, default=Path("config/bottle_split_seed42.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--warmup-epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=25)
    args = parser.parse_args()
    result = train(args.model, args.seed, args.data_root, args.manifest,
                   args.output_dir, epochs=args.epochs, batch_size=args.batch_size,
                   learning_rate=args.learning_rate, warmup_epochs=args.warmup_epochs,
                   patience=args.patience)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
