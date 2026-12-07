import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from mvtec_vae.data import (MVTecDataset, build_manifest, inventory, load_manifest,
                            load_rgb_tensor, split_sizes, write_manifest)
from tests.helpers import (CATEGORY, N_DEFECT, N_GOOD, N_TRAIN, build_dataset, make_paths,
                           official_counts_patched)


class DataTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self._patch = official_counts_patched()
        self._patch.__enter__()
        self.paths = make_paths(self.tmp)
        self.root = self.paths.category_root(CATEGORY)
        self.manifest = self.paths.manifest(CATEGORY)

    def tearDown(self):
        self._patch.__exit__(None, None, None)
        self._tmp.cleanup()

    def test_split_sizes_match_original_bottle_protocol(self):
        self.assertEqual(split_sizes(209), {"train": 125, "validation": 42, "calibration": 42})
        for n in (60, 213, 391):
            self.assertEqual(sum(split_sizes(n).values()), n)

    def test_inventory_counts_and_mask_pairing(self):
        info = inventory(self.root)
        self.assertEqual(info["counts"]["development_good"], N_TRAIN)
        self.assertEqual(info["counts"]["test_defective"], N_DEFECT)
        self.assertEqual(len(info["test"]), N_GOOD + N_DEFECT)
        (self.root / "ground_truth/crack/000_mask.png").unlink()
        with self.assertRaisesRegex(ValueError, "Mask mismatch"):
            inventory(self.root)

    def test_official_count_check_flags_discrepancy(self):
        (self.root / "train/good/000.png").unlink()
        self.assertTrue(inventory(self.root)["discrepancies"])
        with self.assertRaisesRegex(ValueError, "discrepancies"):
            build_manifest(self.root)

    def test_manifest_is_deterministic_disjoint_and_complete(self):
        manifest = build_manifest(self.root)
        self.assertEqual(manifest, build_manifest(self.root))
        flat = [x for v in manifest["splits"].values() for x in v]
        self.assertEqual(len(flat), len(set(flat)))
        self.assertEqual(set(flat), {f"train/good/{i:03d}.png" for i in range(N_TRAIN)})
        self.assertEqual(load_manifest(self.manifest, self.root)["splits"], manifest["splits"])

    def test_tampered_manifest_is_rejected(self):
        data = json.loads(self.manifest.read_text())
        data["splits"]["train"][0], data["splits"]["validation"][0] = (
            data["splits"]["validation"][0], data["splits"]["train"][0])
        bad = self.tmp / "bad.json"
        bad.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "split differs"):
            load_manifest(bad, self.root)

    def test_write_manifest_never_silently_overwrites(self):
        write_manifest(self.root, self.manifest)  # identical -> no-op
        self.manifest.write_text("{}\n")
        with self.assertRaises(FileExistsError):
            write_manifest(self.root, self.manifest)
        write_manifest(self.root, self.manifest, force=True)
        self.assertIn("splits", json.loads(self.manifest.read_text()))

    def test_preprocessing_shape_range_and_resize(self):
        with Image.open(self.root / "train/good/000.png") as image:
            tensor = load_rgb_tensor(image)
            expected = np.asarray(image.convert("RGB").resize((128, 128),
                                                              Image.Resampling.BILINEAR))
        self.assertEqual(tensor.dtype, torch.float32)
        self.assertEqual(tuple(tensor.shape), (3, 128, 128))
        self.assertTrue(0.0 <= tensor.min() and tensor.max() <= 1.0)
        self.assertTrue(np.allclose(tensor.permute(1, 2, 0).numpy() * 255, expected, atol=1e-4))

    def test_dataset_items_masks_and_splits(self):
        test = MVTecDataset(self.root, self.manifest, "test")
        good, defect = test[0], test[len(test) - 1]
        self.assertIsNone(good["mask"])
        self.assertEqual(defect["defect_type"], "crack")
        self.assertEqual(tuple(defect["mask"].shape), (64, 64))  # original resolution
        self.assertTrue(defect["mask"].any())
        self.assertEqual(defect["original_size"], (64, 64))
        sizes = {s: len(MVTecDataset(self.root, self.manifest, s))
                 for s in ("train", "validation", "calibration")}
        self.assertEqual(sum(sizes.values()), N_TRAIN)
        with self.assertRaises(ValueError):
            MVTecDataset(self.root, self.manifest, "nonsense")

    def test_category_must_be_official(self):
        other = build_dataset(self.tmp / "other")
        renamed = other.parent / "not_a_category"
        other.rename(renamed)
        with self.assertRaisesRegex(ValueError, "Unknown MVTec AD category"):
            inventory(renamed)


if __name__ == "__main__":
    unittest.main()
