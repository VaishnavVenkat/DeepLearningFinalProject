"""Device selection, seeding, logging and hashing helpers."""

from __future__ import annotations

import hashlib
import logging
import random
import sys
from pathlib import Path

import numpy as np
import torch

LOGGER_NAME = "mvtec_vae"


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a logger under the package namespace."""
    return logging.getLogger(f"{LOGGER_NAME}.{name}" if name else LOGGER_NAME)


def configure_logging(level: int | str = "INFO") -> None:
    """Configure package logging once (stderr, so stdout stays machine-readable JSON)."""
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(level)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s",
                                               "%H:%M:%S"))
        logger.addHandler(handler)
        logger.propagate = False


def available_devices() -> list[str]:
    """Names of the compute backends usable on this machine."""
    found = ["cpu"]
    if torch.cuda.is_available():
        found.append("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        found.append("mps")
    return found


def select_device(preference: str = "auto") -> torch.device:
    """Pick a device: ``auto`` prefers CUDA, then Apple MPS, then CPU.

    Raises:
        RuntimeError: if an explicitly requested backend is unavailable.
    """
    if preference == "auto":
        for name in ("cuda", "mps"):
            if name in available_devices():
                return torch.device(name)
        return torch.device("cpu")
    if preference not in ("cpu", "cuda", "mps"):
        raise ValueError(f"Unknown device '{preference}' (use auto, cpu, cuda or mps)")
    if preference not in available_devices():
        raise RuntimeError(f"Requested device '{preference}' is not available "
                           f"(available: {available_devices()})")
    return torch.device(preference)


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (all devices) for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256_file(path: str | Path) -> str:
    """SHA-256 hex digest of a file, read in chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
