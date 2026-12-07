"""MVTec AD category inventory, fixed splits, and image loading."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

EXPECTED = {"development_good": 209, "test_good": 20, "test_defective": 63}
SPLIT_SIZES = {"train": 125, "validation": 42, "calibration": 42}
DEFECT_TYPES = ("broken_large", "broken_small", "contamination")
CATEGORIES = ("bottle", "cable", "capsule", "carpet", "grid", "hazelnut",
              "leather", "metal_nut", "pill", "screw", "tile", "toothbrush",
              "transistor", "wood", "zipper")


def _pngs(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Missing directory: {directory}")
    return sorted(directory.glob("*.png"))


def inventory(bottle_root: Path) -> dict:
    """Check the official layout and exact defect image/mask pairing."""
    root = Path(bottle_root)
    if root.name not in CATEGORIES:
        raise ValueError(f"Unknown MVTec AD category directory: {root}")
    development = _pngs(root / "train/good")
    good_test = _pngs(root / "test/good")
    cases = []
    counts = {"development_good": len(development), "test_good": len(good_test)}
    defect_types = tuple(sorted(p.name for p in (root / "test").iterdir()
                                if p.is_dir() and p.name != "good"))
    ground_truth_types = tuple(sorted(p.name for p in (root / "ground_truth").iterdir()
                                      if p.is_dir()))
    if not defect_types or defect_types != ground_truth_types:
        raise ValueError(f"Test/ground-truth defect directories differ: {root}")
    for defect in defect_types:
        images = _pngs(root / "test" / defect)
        masks = _pngs(root / "ground_truth" / defect)
        expected_masks = {f"{p.stem}_mask.png" for p in images}
        actual_masks = {p.name for p in masks}
        if expected_masks != actual_masks:
            raise ValueError(
                f"Mask mismatch for {defect}: missing={sorted(expected_masks - actual_masks)}, "
                f"extra={sorted(actual_masks - expected_masks)}"
            )
        counts[f"test_{defect}"] = len(images)
        for image in images:
            cases.append({"image": image.relative_to(root).as_posix(),
                          "mask": (root / "ground_truth" / defect / f"{image.stem}_mask.png").relative_to(root).as_posix(),
                          "defect_type": defect})
    counts["test_defective"] = len(cases)
    discrepancies = ({key: {"expected": value, "actual": counts[key]}
                      for key, value in EXPECTED.items() if counts[key] != value}
                     if root.name == "bottle" else {})
    return {"counts": counts, "discrepancies": discrepancies,
            "defect_types": defect_types,
            "development": [p.relative_to(root).as_posix() for p in development],
            "test": [{"image": p.relative_to(root).as_posix(), "mask": None,
                      "defect_type": "good"} for p in good_test] + cases}


def make_manifest(bottle_root: Path, destination: Path, *, seed: int = 42) -> dict:
    """Save disjoint development splits; the official test set stays intact."""
    if seed != 42:
        raise ValueError("The predefined experiment requires split seed 42")
    info = inventory(bottle_root)
    if info["discrepancies"]:
        raise ValueError(f"Official count discrepancies: {info['discrepancies']}")
    shuffled = info["development"].copy()  # inventory sorts filenames first
    random.Random(seed).shuffle(shuffled)
    sizes = split_sizes(len(shuffled), Path(bottle_root).name)
    splits = {}
    start = 0
    for name, size in sizes.items():
        splits[name] = shuffled[start:start + size]
        start += size
    assert start == len(shuffled)
    manifest = {"dataset": "MVTec AD", "category": Path(bottle_root).name, "split_seed": seed,
                "split_algorithm": "Python random.Random(seed).shuffle on sorted train/good filenames",
                "counts": info["counts"], "splits": splits, "test": info["test"]}
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def split_sizes(count: int, category: str) -> dict[str, int]:
    """Keep the predefined bottle split; use rounded 60/20/20 elsewhere."""
    if category == "bottle":
        return SPLIT_SIZES.copy()
    train_count = round(count * 0.6)
    validation_count = round(count * 0.2)
    return {"train": train_count, "validation": validation_count,
            "calibration": count - train_count - validation_count}


def load_manifest(path: Path, bottle_root: Path) -> dict:
    """Reject stale or modified manifests before any training or evaluation."""
    manifest = json.loads(Path(path).read_text())
    info = inventory(bottle_root)
    if manifest["category"] != Path(bottle_root).name:
        raise ValueError("Manifest category and data directory differ")
    if info["discrepancies"]:
        raise ValueError(f"Official count discrepancies: {info['discrepancies']}")
    splits = manifest["splits"]
    if {name: len(splits[name]) for name in SPLIT_SIZES} != split_sizes(
            len(info["development"]), Path(bottle_root).name):
        raise ValueError("Incorrect split sizes")
    flat = [item for name in SPLIT_SIZES for item in splits[name]]
    if len(set(flat)) != len(flat) or set(flat) != set(info["development"]):
        raise ValueError("Development splits overlap or omit images")
    expected_order = info["development"].copy()
    random.Random(42).shuffle(expected_order)
    if flat != expected_order:
        raise ValueError("Development split differs from the seed-42 shuffle")
    if manifest["test"] != info["test"]:
        raise ValueError("Official test listing changed")
    if manifest["split_seed"] != 42 or manifest["counts"] != info["counts"]:
        raise ValueError("Split seed or dataset counts changed")
    return manifest


class MVTecDataset:
    """Loads RGB tensors in [0,1]; masks remain at original resolution."""

    def __init__(self, bottle_root: Path, manifest_path: Path, split: str, size: int = 128):
        if split not in (*SPLIT_SIZES, "test"):
            raise ValueError(f"Unknown split: {split}")
        self.root = Path(bottle_root)
        manifest = load_manifest(manifest_path, self.root)
        self.records = ([{"image": item, "mask": None, "defect_type": "good"}
                         for item in manifest["splits"][split]] if split != "test" else manifest["test"])
        self.size = size

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        from PIL import Image
        import torch

        record = self.records[index]
        with Image.open(self.root / record["image"]) as image:
            original_size = image.size
            rgb = image.convert("RGB").resize((self.size, self.size), Image.Resampling.BILINEAR)
            tensor = torch.tensor(bytearray(rgb.tobytes()), dtype=torch.uint8).reshape(self.size, self.size, 3)
            tensor = tensor.permute(2, 0, 1).float().div_(255)
        mask = None
        if record["mask"]:
            with Image.open(self.root / record["mask"]) as image:
                if image.size != original_size:
                    raise ValueError(f"Mask size mismatch: {record['mask']}")
                mask = torch.tensor(bytearray(image.convert("L").tobytes()), dtype=torch.uint8)
                mask = mask.reshape(original_size[1], original_size[0]) > 0
        return {**record, "image_path": record["image"], "image": tensor,
                "mask": mask, "original_size": original_size}


BottleDataset = MVTecDataset  # Backward-compatible name for the original bottle workflow.


def main():
    parser = argparse.ArgumentParser(description="Inventory MVTec AD bottle and save fixed splits")
    parser.add_argument("--data-root", type=Path, default=Path("archive/bottle"))
    parser.add_argument("--manifest", type=Path, default=Path("config/bottle_split_seed42.json"))
    parser.add_argument("--all-categories", action="store_true")
    args = parser.parse_args()
    if args.all_categories:
        results = {}
        for category in CATEGORIES:
            root = args.data_root / category
            destination = Path("config/splits") / f"{category}_split_seed42.json"
            manifest = make_manifest(root, destination)
            results[category] = {"counts": manifest["counts"],
                                 "split_sizes": {name: len(items) for name, items in manifest["splits"].items()},
                                 "manifest": str(destination)}
        print(json.dumps(results, indent=2))
        return
    manifest = make_manifest(args.data_root, args.manifest)
    print(json.dumps({"counts": manifest["counts"], "split_sizes":
                      {key: len(value) for key, value in manifest["splits"].items()},
                      "manifest": str(args.manifest)}, indent=2))


if __name__ == "__main__":
    main()
