"""Training, checkpointing, calibration, evaluation and run-grid tests on synthetic data (CPU)."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from mvtec_vae import training
from mvtec_vae.checkpoints import RunPaths, load_checkpoint, verify_manifest
from mvtec_vae.config import ExperimentConfig, TrainingConfig
from mvtec_vae.evaluation import calibrate, evaluate
from mvtec_vae.experiment import preflight, run_experiment, run_status
from mvtec_vae.models import ConvAutoencoder
from mvtec_vae.scoring import quantile_threshold
from mvtec_vae.utils import select_device, set_seed, sha256_file
from tests.helpers import CATEGORY, N_DEFECT, N_GOOD, make_paths, official_counts_patched

FAST = TrainingConfig(epochs=2, batch_size=8, learning_rate=0.001, warmup_epochs=1, patience=5)


class PipelineBase(unittest.TestCase):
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

    def train(self, out, model="vae_1", seed=0, config=FAST):
        return training.train(model, seed, self.root, self.manifest, out, config, device="cpu")


class TrainingTests(PipelineBase):
    def test_outputs_and_settings(self):
        out = self.tmp / "a"
        result = self.train(out)
        rp = RunPaths(out / "vae_1_seed0")
        for f in (rp.best, rp.settings, rp.history):
            self.assertTrue(f.is_file(), f)
        self.assertFalse(rp.resume.exists())
        settings = json.loads(rp.settings.read_text())
        self.assertEqual(settings["manifest_sha256"], sha256_file(self.manifest))
        self.assertEqual((settings["model"], settings["seed"], settings["beta"]), ("vae_1", 0, 1.0))
        history = json.loads(rp.history.read_text())
        self.assertEqual(len(history), result["epochs_completed"])
        self.assertAlmostEqual(history[0]["effective_beta"], 1.0)  # warmup_epochs=1
        model, ckpt = load_checkpoint(rp.best, "cpu")
        self.assertEqual(ckpt["best_validation_mse"],
                         min(r["validation_reconstruction_mse"] for r in history))
        verify_manifest(ckpt, self.manifest)

    def test_seeded_runs_are_bit_reproducible_and_seeds_differ(self):
        weights = []
        for name, seed in (("a", 0), ("b", 0), ("c", 1)):
            self.train(self.tmp / name, seed=seed)
            state = torch.load(self.tmp / name / f"vae_1_seed{seed}/best.pt", weights_only=True)
            weights.append(state["model_state"])
        same = all(torch.equal(weights[0][k], weights[1][k]) for k in weights[0])
        differ = any(not torch.equal(weights[0][k], weights[2][k]) for k in weights[0])
        self.assertTrue(same, "same seed must give identical weights (init is seeded)")
        self.assertTrue(differ)

    def test_interrupted_run_resumes_to_the_same_result(self):
        cfg = TrainingConfig(epochs=3, batch_size=8, warmup_epochs=1, patience=9)
        self.train(self.tmp / "full", config=cfg)
        real = training.validation_mse
        calls = {"n": 0}

        def crash_in_epoch_two(*a, **k):
            calls["n"] += 1
            if calls["n"] == 2:
                raise KeyboardInterrupt
            return real(*a, **k)

        with mock.patch.object(training, "validation_mse", crash_in_epoch_two):
            with self.assertRaises(KeyboardInterrupt):
                self.train(self.tmp / "resumed", config=cfg)
        self.assertTrue(RunPaths(self.tmp / "resumed/vae_1_seed0").resume.is_file())
        self.train(self.tmp / "resumed", config=cfg)  # resumes after epoch 1
        a = torch.load(self.tmp / "full/vae_1_seed0/best.pt", weights_only=True)["model_state"]
        b = torch.load(self.tmp / "resumed/vae_1_seed0/best.pt", weights_only=True)["model_state"]
        self.assertTrue(all(torch.equal(a[k], b[k]) for k in a))
        self.assertFalse(RunPaths(self.tmp / "resumed/vae_1_seed0").resume.exists())

    def test_refuses_to_overwrite_a_finished_run(self):
        self.train(self.tmp / "a")
        with self.assertRaises(FileExistsError):
            self.train(self.tmp / "a")

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            self.train(self.tmp / "x", model="nope")
        with self.assertRaises(ValueError):
            TrainingConfig(epochs=0)

    def test_early_stopping(self):
        cfg = TrainingConfig(epochs=30, batch_size=8, warmup_epochs=1, patience=1)
        with mock.patch.object(training, "validation_mse", side_effect=[0.1, 0.2, 0.3] + [0.4] * 30):
            result = self.train(self.tmp / "es", config=cfg)
        self.assertEqual(result["epochs_completed"], 2)  # epoch 2 did not improve, patience=1
        self.assertEqual(result["best_epoch"], 1)


class EvaluationTests(PipelineBase):
    def test_end_to_end_calibrate_evaluate(self):
        out = self.tmp / "runs" / CATEGORY
        self.train(out, model="ae")
        rp = RunPaths(out / "ae_seed0")
        cal = calibrate(rp.best, self.root, self.manifest, rp.calibration, device="cpu")
        for rule in ("top1", "mean"):
            self.assertAlmostEqual(cal["thresholds"][rule], quantile_threshold(cal["calibration_scores"][rule]))
        self.assertGreater(cal["heatmap_scale"], 0)
        metrics = evaluate(rp.best, rp.calibration, self.root, self.manifest, rp.evaluation,
                           bootstrap_replicates=20, device="cpu")
        self.assertEqual(metrics["test_count"], N_GOOD + N_DEFECT)
        for rule in ("top1", "mean"):
            m = metrics["image"][rule]
            self.assertTrue(0 <= m["auroc"] <= 1 and m["auroc_ci95"][0] <= m["auroc_ci95"][1])
            self.assertEqual(set(m["recall_by_defect_type"]), {"crack"})
        self.assertGreater(metrics["pixel"]["positive_pixels"], 0)
        with rp.predictions.open() as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), N_GOOD + N_DEFECT)
        self.assertEqual(sum(int(r["is_defective"]) for r in rows), N_DEFECT)
        # predicted_defect must equal score > threshold
        self.assertTrue(all(int(float(r["top1_score"]) > float(r["top1_threshold"])) ==
                            int(r["top1_predicted_defect"]) for r in rows))
        # the synthetic defect is a bright square on a smooth image, so it must be detectable
        self.assertGreater(metrics["image"]["top1"]["auroc"], 0.9)

    def test_mismatched_calibration_is_rejected(self):
        out = self.tmp / "runs" / CATEGORY
        self.train(out, model="ae")
        self.train(out, model="ae", seed=1)
        a, b = RunPaths(out / "ae_seed0"), RunPaths(out / "ae_seed1")
        calibrate(b.best, self.root, self.manifest, b.calibration, device="cpu")
        with self.assertRaisesRegex(ValueError, "does not match"):
            evaluate(a.best, b.calibration, self.root, self.manifest, a.evaluation,
                     bootstrap_replicates=5, device="cpu")

    def test_checkpoint_manifest_mismatch_is_rejected(self):
        out = self.tmp / "runs"
        self.train(out, model="ae")
        other = self.tmp / "other_manifest.json"
        other.write_text(self.manifest.read_text() + "\n")
        _, ckpt = load_checkpoint(out / "ae_seed0/best.pt", "cpu")
        with self.assertRaisesRegex(ValueError, "differ"):
            verify_manifest(ckpt, other)


class Evil:  # arbitrary pickled object: must not be loadable by default
    pass


class CheckpointSafetyTests(unittest.TestCase):
    def test_roundtrip_is_exact_and_pickled_objects_are_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            model = ConvAutoencoder("vae_1").eval()
            path = Path(folder) / "best.pt"
            torch.save({"model_state": model.state_dict(), "settings": {"model": "vae_1"}}, path)
            restored, _ = load_checkpoint(path, "cpu")
            image = torch.rand(1, 3, 128, 128)
            self.assertTrue(torch.equal(model.reconstruct(image), restored.reconstruct(image)))
            self.assertFalse(restored.training)

            torch.save({"model_state": model.state_dict(), "settings": {"model": "vae_1"},
                        "x": Evil()}, path)
            with self.assertRaises(Exception):
                load_checkpoint(path, "cpu")


class ExperimentTests(PipelineBase):
    def config(self, **kw):
        return ExperimentConfig(name="t", models=("ae", "vae_1"), seeds=(0, 1), training=FAST,
                                bootstrap_replicates=10, **kw)

    def test_grid_run_resume_and_status(self):
        cfg = self.config()
        plan = preflight(cfg, self.paths, [CATEGORY], device="cpu")
        self.assertEqual((plan["pending"], plan["runs_total"]), (4, 4))
        with self.assertRaisesRegex(RuntimeError, "CUDA/MPS"):
            run_experiment(cfg, self.paths, [CATEGORY], device="cpu")
        out = run_experiment(cfg, self.paths, [CATEGORY], device="cpu", allow_cpu=True)
        self.assertEqual((out["completed_runs"], out["failed"]), (4, {}))
        self.assertEqual(preflight(cfg, self.paths, [CATEGORY], device="cpu")["complete"], 4)
        summary = json.loads((self.paths.runs_dir / CATEGORY / "summary.json").read_text())
        self.assertEqual(set(summary["models"]), {"ae", "vae_1"})
        self.assertTrue((self.paths.runs_dir / "results_table.csv").is_file())
        # re-running reuses complete runs and leaves checkpoints untouched
        before = sha256_file(self.paths.run_dir(CATEGORY, "ae", 0) / "best.pt")
        run_experiment(cfg, self.paths, [CATEGORY], device="cpu", allow_cpu=True)
        self.assertEqual(before, sha256_file(self.paths.run_dir(CATEGORY, "ae", 0) / "best.pt"))

    def test_status_detects_partial_and_incompatible_runs(self):
        cfg = self.config()
        rp = RunPaths(self.paths.run_dir(CATEGORY, "ae", 0))
        sha = sha256_file(self.manifest)
        args = ("ae", 0, cfg, sha, 4, N_GOOD + N_DEFECT, CATEGORY)
        self.assertEqual(run_status(rp, *args), "pending")
        rp.run_dir.mkdir(parents=True)
        rp.best.write_bytes(b"x")
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            run_status(rp, *args)
        rp.best.unlink()
        self.train(self.paths.runs_dir / CATEGORY, model="ae")
        self.assertEqual(run_status(rp, *args), "trained")
        other = cfg.with_overrides(epochs=7)
        with self.assertRaisesRegex(ValueError, "do not match"):
            run_status(rp, "ae", 0, other, sha, 4, N_GOOD + N_DEFECT, CATEGORY)

    def test_config_validation_and_loading(self):
        with self.assertRaises(ValueError):
            ExperimentConfig(name="x", models=("bad",), seeds=(0,))
        repo = Path(__file__).resolve().parents[1] / "configs"
        full = ExperimentConfig.from_json(repo / "full_200ep.json")
        self.assertEqual((len(full.models), len(full.seeds), full.training.epochs), (4, 3, 200))
        quick = ExperimentConfig.from_json(repo / "quick_25ep.json")
        self.assertEqual((quick.models, quick.training.warmup_epochs, quick.training.patience),
                         (("vae_1",), 5, 8))


class UtilsTests(unittest.TestCase):
    def test_device_selection_and_seed(self):
        self.assertEqual(select_device("cpu").type, "cpu")
        self.assertIn(select_device("auto").type, ("cpu", "cuda", "mps"))
        with self.assertRaises(ValueError):
            select_device("tpu")
        set_seed(3); a = torch.rand(3); set_seed(3); b = torch.rand(3)
        self.assertTrue(torch.equal(a, b))
        set_seed(3); x = np.random.rand(); set_seed(3)
        self.assertEqual(x, np.random.rand())


if __name__ == "__main__":
    unittest.main()
