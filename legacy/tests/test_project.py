"""Small regression checks for the fixed experiment protocol."""

import json
import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from bottle_vae.data import CATEGORIES, BottleDataset, load_manifest
from bottle_vae.evaluate import binary_metrics, image_scores
from bottle_vae.experiment import preflight, read_experiment, run_status
from bottle_vae.models import BETAS, BottleAutoencoder, loss_components
from bottle_vae.train import load_checkpoint, train


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "archive/bottle"
MANIFEST = ROOT / "config/bottle_split_seed42.json"
CONFIG = ROOT / "config/experiment.json"


class ProtocolTests(unittest.TestCase):
    def test_scoring_and_metrics(self):
        errors = torch.arange(100, dtype=torch.float32).reshape(1, 10, 10)
        scores = image_scores(errors)
        self.assertEqual(scores["top1"].item(), 99)
        self.assertEqual(scores["mean"].item(), 49.5)
        errors = torch.arange(101, dtype=torch.float32).reshape(1, 1, 101)
        self.assertEqual(image_scores(errors)["top1"].item(), 99.5)  # ceil(1.01) = 2
        auc, ap = binary_metrics(np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.35, 0.8]))
        self.assertAlmostEqual(auc, 0.75)
        self.assertAlmostEqual(ap, (1 + 2 / 3) / 2)
        self.assertEqual(binary_metrics(np.array([0, 1]), np.array([1, 1])), (0.5, 0.5))
        self.assertAlmostEqual(np.quantile([0, 1, 2, 3], 0.95, method="linear"), 2.85)

    def test_models_and_checkpoint(self):
        image = torch.rand(1, 3, 128, 128)
        for name, beta in BETAS.items():
            with self.subTest(name=name):
                model = BottleAutoencoder(name)
                reconstruction, mean, log_variance = model(image)
                self.assertEqual(tuple(reconstruction.shape), tuple(image.shape))
                self.assertEqual(tuple(mean.shape), (1, 32))
                loss, reconstruction_loss, kl_loss = loss_components(
                    image, reconstruction, mean, log_variance, beta)
                self.assertTrue(all(torch.isfinite(value) for value in
                                    (loss, reconstruction_loss, kl_loss)))
                loss.backward()
                self.assertTrue(all(parameter.grad is not None and
                                    torch.isfinite(parameter.grad).all()
                                    for parameter in model.parameters()))
                model.eval()
                with tempfile.TemporaryDirectory() as folder:
                    path = Path(folder) / "best.pt"
                    torch.save({"model_state": model.state_dict(),
                                "settings": {"model": name, "torch": str(torch.__version__)}}, path)
                    restored, _ = load_checkpoint(path, torch.device("cpu"))
                    with torch.no_grad():
                        self.assertTrue(torch.equal(model(image)[0], restored(image)[0]))

    @unittest.skipUnless(DATA.is_dir(), "Original bottle dataset not installed")
    def test_saved_splits_and_masks(self):
        manifest = load_manifest(MANIFEST, DATA)
        self.assertEqual([len(manifest["splits"][name]) for name in
                          ("train", "validation", "calibration")], [125, 42, 42])
        self.assertEqual(len(manifest["test"]), 83)
        dataset = BottleDataset(DATA, MANIFEST, "test")
        case = next(i for i, record in enumerate(dataset.records)
                    if record["defect_type"] == "broken_small")
        sample = dataset[case]
        self.assertEqual(tuple(sample["image"].shape), (3, 128, 128))
        self.assertEqual(tuple(sample["mask"].shape), sample["original_size"][::-1])

    @unittest.skipUnless(DATA.is_dir(), "Original MVTec AD dataset not installed")
    def test_all_category_manifests_and_masks(self):
        for category in CATEGORIES:
            with self.subTest(category=category):
                root = ROOT / "archive" / category
                manifest_path = ROOT / "config/splits" / f"{category}_split_seed42.json"
                manifest = load_manifest(manifest_path, root)
                self.assertEqual(sum(len(items) for items in manifest["splits"].values()),
                                 manifest["counts"]["development_good"])
                dataset = BottleDataset(root, manifest_path, "test")
                index = next(i for i, record in enumerate(dataset.records)
                             if record["mask"] is not None)
                sample = dataset[index]
                self.assertEqual(tuple(sample["mask"].shape), sample["original_size"][::-1])

    @unittest.skipUnless(DATA.is_dir(), "Original bottle dataset not installed")
    def test_preflight_and_overwrite_guard(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            plan = preflight(DATA, MANIFEST, CONFIG, output)
            self.assertEqual(plan["run_count"], 12)
            self.assertTrue(all(state == "pending" for state in plan["run_status"].values()))
            run_dir = output / "ae_seed0"
            run_dir.mkdir()
            (run_dir / "best.pt").write_bytes(b"incomplete")
            with self.assertRaisesRegex(ValueError, "Incomplete run"):
                preflight(DATA, MANIFEST, CONFIG, output)
            with self.assertRaises(FileExistsError):
                train("ae", 0, DATA, MANIFEST, output, epochs=1)

    def test_fixed_config(self):
        config = read_experiment(CONFIG)
        self.assertEqual(len(config["models"]) * len(config["seeds"]), 12)

    def test_completed_run_can_be_reused(self):
        config = read_experiment(CONFIG)
        fingerprint = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
        with tempfile.TemporaryDirectory() as folder:
            run_dir = Path(folder) / "ae_seed0"
            (run_dir / "evaluation").mkdir(parents=True)
            settings = {"model": "ae", "seed": 0, "manifest_sha256": fingerprint,
                        "epochs_max": 200, "batch_size": 16, "learning_rate": 0.001,
                        "warmup_epochs": 20, "patience": 25}
            (run_dir / "settings.json").write_text(json.dumps(settings))
            (run_dir / "history.json").write_text(json.dumps([
                {"epoch": 1, "validation_reconstruction_mse": 0.1}]))
            torch.save({"settings": settings,
                        "model_state": BottleAutoencoder("ae").state_dict(),
                        "best_epoch": 1, "best_validation_mse": 0.1},
                       run_dir / "best.pt")
            (run_dir / "calibration.json").write_text(json.dumps({"model": "ae", "seed": 0,
                "manifest_sha256": fingerprint, "calibration_count": 42,
                "calibration_scores": {"top1": [0.1] * 42, "mean": [0.1] * 42},
                "thresholds": {"top1": 0.1, "mean": 0.1}}))
            (run_dir / "evaluation/metrics.json").write_text(json.dumps({"model": "ae",
                "seed": 0, "test_count": 83, "bootstrap_replicates": 2000,
                "image": {"top1": {}, "mean": {}}, "pixel": {}}))
            (run_dir / "evaluation/predictions.csv").write_text("image_path\n" + "image.png\n" * 83)
            self.assertEqual(run_status(run_dir, "ae", 0, config, fingerprint), "complete")
            settings["epochs_max"] = 1
            (run_dir / "settings.json").write_text(json.dumps(settings))
            with self.assertRaisesRegex(ValueError, "settings do not match"):
                run_status(run_dir, "ae", 0, config, fingerprint)


if __name__ == "__main__":
    unittest.main()
