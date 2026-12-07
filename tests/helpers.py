"""Synthetic MVTec-AD-like data so tests run anywhere without the real dataset."""

from __future__ import annotations

import contextlib
import os
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from mvtec_vae import config
from mvtec_vae.config import Paths

REPO = Path(__file__).resolve().parents[1]
CATEGORY = "hazelnut"  # any official name; counts are patched below
N_TRAIN, N_GOOD, N_DEFECT = 20, 4, 4


def _image(rng: np.random.Generator, defect: bool) -> tuple[Image.Image, Image.Image | None]:
    base = np.linspace(40, 180, 64)[None, :].repeat(64, 0) + rng.normal(0, 3, (64, 64))
    rgb = np.stack([base, base * 0.8, base * 0.6], axis=-1)
    mask = np.zeros((64, 64), dtype=np.uint8)
    if defect:
        rgb[20:36, 20:36] = 250
        mask[20:36, 20:36] = 255
    image = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
    return image, Image.fromarray(mask) if defect else None


def build_dataset(root: Path, seed: int = 0) -> Path:
    """Create ``root/hazelnut`` with train/good, test/good, test/crack and ground_truth/crack."""
    rng = np.random.default_rng(seed)
    cat = root / CATEGORY
    for sub in ("train/good", "test/good", "test/crack", "ground_truth/crack"):
        (cat / sub).mkdir(parents=True, exist_ok=True)
    for i in range(N_TRAIN):
        _image(rng, False)[0].save(cat / f"train/good/{i:03d}.png")
    for i in range(N_GOOD):
        _image(rng, False)[0].save(cat / f"test/good/{i:03d}.png")
    for i in range(N_DEFECT):
        image, mask = _image(rng, True)
        image.save(cat / f"test/crack/{i:03d}.png")
        mask.save(cat / f"ground_truth/crack/{i:03d}_mask.png")
    return cat


@contextlib.contextmanager
def official_counts_patched() -> Iterator[None]:
    """Temporarily declare the synthetic counts as the official ones for ``CATEGORY``."""
    original = config.OFFICIAL_COUNTS[CATEGORY]
    config.OFFICIAL_COUNTS[CATEGORY] = (N_TRAIN, N_GOOD, N_DEFECT)
    try:
        yield
    finally:
        config.OFFICIAL_COUNTS[CATEGORY] = original


def make_paths(tmp: Path) -> Paths:
    """Dataset + manifest on disk under ``tmp``; call within ``official_counts_patched``."""
    from mvtec_vae.data import write_manifest
    data = tmp / "data"
    cat = build_dataset(data)
    paths = Paths(data, tmp / "splits", tmp / "runs")
    write_manifest(cat, paths.manifest(CATEGORY))
    return paths


def real_data_available() -> bool:
    root = Path(os.environ.get("MVTEC_DATA_ROOT", REPO / "data/mvtec_ad"))
    return (root / "bottle").is_dir()
