"""MVTec AD inventory, fixed normal-only splits and image loading."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from PIL import Image

from .config import (CATEGORIES, IMAGE_SIZE, OFFICIAL_COUNTS, SPLIT_FRACTIONS, SPLIT_NAMES,
                     SPLIT_SEED)
from .utils import get_logger

log = get_logger("data")
Record = dict[str, Any]


def _pngs(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Missing directory: {directory}")
    return sorted(directory.glob("*.png"))


def inventory(category_root: str | Path, *, check_official_counts: bool = True) -> dict[str, Any]:
    """Validate an MVTec AD category directory and list its files.

    Checks the official layout, that every defective test image has exactly one
    ``<stem>_mask.png`` ground-truth mask, and (optionally) that the image counts
    equal the official ones.

    Returns:
        dict with ``counts``, ``discrepancies``, ``defect_types``, ``development``
        (relative paths of defect-free training images) and ``test`` (records).
    """
    root = Path(category_root)
    if root.name not in CATEGORIES:
        raise ValueError(f"Unknown MVTec AD category directory: {root}")
    development = _pngs(root / "train/good")
    good_test = _pngs(root / "test/good")
    defect_types = tuple(sorted(p.name for p in (root / "test").iterdir()
                                if p.is_dir() and p.name != "good"))
    truth_types = tuple(sorted(p.name for p in (root / "ground_truth").iterdir() if p.is_dir()))
    if not defect_types or defect_types != truth_types:
        raise ValueError(f"Test/ground-truth defect directories differ: {root}")
    counts: dict[str, int] = {"development_good": len(development), "test_good": len(good_test)}
    cases: list[Record] = []
    for defect in defect_types:
        images = _pngs(root / "test" / defect)
        masks = _pngs(root / "ground_truth" / defect)
        expected = {f"{p.stem}_mask.png" for p in images}
        actual = {p.name for p in masks}
        if expected != actual:
            raise ValueError(f"Mask mismatch for {defect}: missing={sorted(expected - actual)}, "
                             f"extra={sorted(actual - expected)}")
        counts[f"test_{defect}"] = len(images)
        for image in images:
            mask = root / "ground_truth" / defect / f"{image.stem}_mask.png"
            cases.append({"image": image.relative_to(root).as_posix(),
                          "mask": mask.relative_to(root).as_posix(), "defect_type": defect})
    counts["test_defective"] = len(cases)
    discrepancies: dict[str, dict[str, int]] = {}
    if check_official_counts:
        official = dict(zip(("development_good", "test_good", "test_defective"),
                            OFFICIAL_COUNTS[root.name]))
        discrepancies = {k: {"expected": v, "actual": counts[k]}
                         for k, v in official.items() if counts[k] != v}
    return {"counts": counts, "discrepancies": discrepancies, "defect_types": defect_types,
            "development": [p.relative_to(root).as_posix() for p in development],
            "test": [{"image": p.relative_to(root).as_posix(), "mask": None,
                      "defect_type": "good"} for p in good_test] + cases}


def split_sizes(count: int) -> dict[str, int]:
    """Rounded 60/20/20 split sizes (calibration takes the remainder)."""
    train = round(count * SPLIT_FRACTIONS[0])
    validation = round(count * SPLIT_FRACTIONS[1])
    return {"train": train, "validation": validation, "calibration": count - train - validation}


def _shuffled(development: list[str], seed: int) -> list[str]:
    shuffled = development.copy()  # inventory() sorts filenames first
    random.Random(seed).shuffle(shuffled)
    return shuffled


def build_manifest(category_root: str | Path, *, seed: int = SPLIT_SEED,
                   check_official_counts: bool = True) -> dict[str, Any]:
    """Build (without writing) the disjoint normal-only split manifest.

    The official test set is left intact; only ``train/good`` is split.
    """
    root = Path(category_root)
    info = inventory(root, check_official_counts=check_official_counts)
    if info["discrepancies"]:
        raise ValueError(f"Official count discrepancies: {info['discrepancies']}")
    shuffled = _shuffled(info["development"], seed)
    splits: dict[str, list[str]] = {}
    start = 0
    for name, size in split_sizes(len(shuffled)).items():
        splits[name] = shuffled[start:start + size]
        start += size
    return {"dataset": "MVTec AD", "category": root.name, "split_seed": seed,
            "split_algorithm": "Python random.Random(seed).shuffle on sorted train/good filenames",
            "counts": info["counts"], "splits": splits, "test": info["test"]}


def write_manifest(category_root: str | Path, destination: str | Path, *,
                   seed: int = SPLIT_SEED, force: bool = False) -> dict[str, Any]:
    """Write a split manifest, refusing to replace a *different* existing file.

    Manifests are hashed into every checkpoint, so overwriting one silently would
    orphan existing runs. An identical rewrite is a no-op.

    Raises:
        FileExistsError: if ``destination`` exists with different content and ``force`` is False.
    """
    manifest = build_manifest(category_root, seed=seed)
    text = json.dumps(manifest, indent=2) + "\n"
    destination = Path(destination)
    if destination.exists() and destination.read_text() != text and not force:
        raise FileExistsError(f"{destination} exists and differs from the regenerated manifest; "
                              "pass force=True / --force only if you accept invalidating "
                              "checkpoints trained with it.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists() or destination.read_text() != text:
        destination.write_text(text)
    return manifest


def load_manifest(path: str | Path, category_root: str | Path) -> dict[str, Any]:
    """Load a manifest and reject stale or modified ones against the dataset on disk."""
    manifest = json.loads(Path(path).read_text())
    root = Path(category_root)
    info = inventory(root)
    if manifest["category"] != root.name:
        raise ValueError("Manifest category and data directory differ")
    if info["discrepancies"]:
        raise ValueError(f"Official count discrepancies: {info['discrepancies']}")
    splits = manifest["splits"]
    if {n: len(splits[n]) for n in SPLIT_NAMES} != split_sizes(len(info["development"])):
        raise ValueError("Incorrect split sizes")
    flat = [item for n in SPLIT_NAMES for item in splits[n]]
    if len(set(flat)) != len(flat) or set(flat) != set(info["development"]):
        raise ValueError("Development splits overlap or omit images")
    if flat != _shuffled(info["development"], int(manifest["split_seed"])):
        raise ValueError("Development split differs from the recorded-seed shuffle")
    if manifest["test"] != info["test"]:
        raise ValueError("Official test listing changed")
    if manifest["counts"] != info["counts"]:
        raise ValueError("Dataset counts changed")
    return manifest


def load_rgb_tensor(image: Image.Image, size: int = IMAGE_SIZE) -> torch.Tensor:
    """PIL image -> float ``[3, size, size]`` tensor in [0, 1] (bilinear whole-image resize)."""
    rgb = image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    array = np.asarray(rgb, dtype=np.uint8)
    return torch.from_numpy(array.copy()).permute(2, 0, 1).float().div_(255)


def load_mask(path: str | Path, expected_size: Optional[tuple[int, int]] = None) -> torch.Tensor:
    """Binary ground-truth mask at its original resolution (``[H, W]`` bool tensor)."""
    with Image.open(path) as image:
        if expected_size is not None and image.size != expected_size:
            raise ValueError(f"Mask size mismatch: {path}")
        return torch.from_numpy(np.asarray(image.convert("L"), dtype=np.uint8).copy()) > 0


class MVTecDataset:
    """One split of one MVTec AD category.

    Items are dicts with ``image`` (``[3, 128, 128]`` float in [0, 1]), ``image_path``,
    ``defect_type`` (``"good"`` or a defect name), ``mask`` (original-resolution bool
    tensor, or ``None`` for good images) and ``original_size`` (width, height).
    ``split`` is ``train``, ``validation``, ``calibration`` or ``test``.
    """

    def __init__(self, category_root: str | Path, manifest_path: str | Path, split: str,
                 size: int = IMAGE_SIZE) -> None:
        if split not in (*SPLIT_NAMES, "test"):
            raise ValueError(f"Unknown split: {split}")
        self.root = Path(category_root)
        manifest = load_manifest(manifest_path, self.root)
        self.records: list[Record] = (manifest["test"] if split == "test" else
                                      [{"image": item, "mask": None, "defect_type": "good"}
                                       for item in manifest["splits"][split]])
        self.size = size

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Record:
        record = self.records[index]
        with Image.open(self.root / record["image"]) as image:
            original_size = image.size
            tensor = load_rgb_tensor(image, self.size)
        mask = load_mask(self.root / record["mask"], original_size) if record["mask"] else None
        return {**record, "image_path": record["image"], "image": tensor,
                "mask": mask, "original_size": original_size}


def collate_images(records: list[Record]) -> torch.Tensor:
    """DataLoader collate function that stacks only the image tensors."""
    return torch.stack([record["image"] for record in records])
