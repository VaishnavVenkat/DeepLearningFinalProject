"""Corrected training protocol: free bits, post-warm-up selection, seeding order, summaries."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from mvtec_vae import training
from mvtec_vae.checkpoints import RunPaths, load_checkpoint
from mvtec_vae.config import IMAGE_VALUES, LATENT_DIM, TrainingConfig
from mvtec_vae.experiment import run_status, selectable_history
from mvtec_vae.config import ExperimentConfig
from mvtec_vae.models import ConvAutoencoder, loss_components
from tests.test_pipeline import PipelineBase


def original_loss(image, reconstruction, mean, log_variance, beta):
    """Verbatim copy of the pre-free-bits implementation (the backward-compatibility oracle)."""
    reconstruction_sum = (reconstruction - image).square().flatten(1).sum(1)
    kl_sum = -0.5 * (1 + log_variance - mean.square() - log_variance.exp()).sum(1)
    recon = (reconstruction_sum / IMAGE_VALUES).mean()
    kl = (kl_sum / IMAGE_VALUES).mean()
    return recon + beta * kl, recon, kl


class FreeBitsTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.image = torch.rand(5, 3, 128, 128)
        self.recon = torch.rand(5, 3, 128, 128)
        self.mean = torch.randn(5, LATENT_DIM)
        self.logvar = torch.randn(5, LATENT_DIM) * 0.5

    def test_lambda_zero_recovers_original_loss_exactly(self):
        out = loss_components(self.image, self.recon, self.mean, self.logvar, 1.7, free_bits=0.0)
        ref_loss, ref_recon, ref_kl = original_loss(self.image, self.recon, self.mean, self.logvar, 1.7)
        self.assertTrue(torch.equal(out.loss, ref_loss))
        self.assertTrue(torch.equal(out.reconstruction, ref_recon))
        self.assertTrue(torch.equal(out.kl, ref_kl))
        self.assertTrue(torch.equal(out.kl_penalty, ref_kl))
        # default argument == lambda 0
        self.assertTrue(torch.equal(loss_components(self.image, self.recon, self.mean,
                                                    self.logvar, 1.7).loss, ref_loss))

    def test_closed_form_per_dimension_batch_mean_then_max_then_sum(self):
        # dim 0: KL 0.5 per image (batch mean 0.5 > lambda); other dims: exactly 0 (< lambda)
        mean = torch.zeros(2, LATENT_DIM)
        mean[:, 0] = 1.0
        logvar = torch.zeros(2, LATENT_DIM)
        lam = 0.1
        out = loss_components(torch.zeros(2, 3, 128, 128), torch.zeros(2, 3, 128, 128),
                              mean, logvar, 3.0, free_bits=lam)
        expected_penalty = (0.5 + (LATENT_DIM - 1) * lam) / IMAGE_VALUES
        self.assertAlmostEqual(out.kl_penalty.item(), expected_penalty, places=10)
        self.assertAlmostEqual(out.kl.item(), 0.5 / IMAGE_VALUES, places=12)  # raw, unadjusted
        self.assertAlmostEqual(out.loss.item(), 3.0 * expected_penalty, places=9)

    def test_batch_mean_is_taken_before_the_floor(self):
        # one dim: per-image KL 0.0 and 0.4 -> batch mean 0.2 > lambda 0.1 => penalty uses 0.2,
        # not mean(max(0.1, 0.0), max(0.1, 0.4)) = 0.25.
        mean = torch.zeros(2, LATENT_DIM)
        mean[1, 0] = (2 * 0.4) ** 0.5  # KL = 0.5 * mu^2 = 0.4 for logvar = 0
        logvar = torch.zeros(2, LATENT_DIM)
        out = loss_components(torch.zeros(2, 3, 128, 128), torch.zeros(2, 3, 128, 128),
                              mean, logvar, 1.0, free_bits=0.1)
        self.assertAlmostEqual(out.kl_penalty.item() * IMAGE_VALUES, 0.2 + 31 * 0.1, places=5)

    def test_gradient_zero_below_floor_and_standard_above(self):
        mean = torch.zeros(4, LATENT_DIM)
        mean[:, 0] = 1.0  # dim 0 above lambda; dim 1 below lambda (tiny non-zero KL)
        mean[:, 1] = 0.1  # KL_1 = 0.005 < 0.1
        mean.requires_grad_(True)
        logvar = torch.zeros(4, LATENT_DIM, requires_grad=True)
        img = torch.zeros(4, 3, 128, 128)
        loss_components(img, img, mean, logvar, 1.0, free_bits=0.1).loss.backward()
        self.assertTrue(torch.all(mean.grad[:, 1] == 0))
        self.assertTrue(torch.all(logvar.grad[:, 1] == 0))
        self.assertTrue(torch.all(mean.grad[:, 0] != 0))
        # above-floor gradient equals the standard-KL gradient
        mean2 = mean.detach().clone().requires_grad_(True)
        logvar2 = torch.zeros(4, LATENT_DIM, requires_grad=True)
        loss_components(img, img, mean2, logvar2, 1.0).loss.backward()
        self.assertTrue(torch.allclose(mean.grad[:, 0], mean2.grad[:, 0]))
        self.assertTrue(torch.allclose(logvar.grad[:, 0], logvar2.grad[:, 0]))
        self.assertTrue(torch.isfinite(mean.grad).all() and torch.isfinite(logvar.grad).all())

    def test_floor_never_lowers_the_penalty_and_plain_ae_is_unaffected(self):
        out = loss_components(self.image, self.recon, self.mean, self.logvar, 1.0, free_bits=0.1)
        self.assertGreaterEqual(out.kl_penalty.item(), out.kl.item() - 1e-9)
        ae = loss_components(self.image, self.recon, self.mean, None, 1.0, free_bits=0.1)
        self.assertEqual(ae.kl.item(), 0.0)
        self.assertEqual(ae.kl_penalty.item(), 0.0)
        self.assertAlmostEqual(ae.loss.item(), ae.reconstruction.item())
        with self.assertRaises(ValueError):
            loss_components(self.image, self.recon, self.mean, self.logvar, 1.0, free_bits=-1.0)


class ConfigTests(unittest.TestCase):
    def test_defaults_are_the_original_protocol(self):
        c = TrainingConfig()
        self.assertEqual((c.checkpoint_selection, c.free_bits), ("all_epochs", 0.0))
        with self.assertRaises(ValueError):
            TrainingConfig(checkpoint_selection="nope")
        with self.assertRaises(ValueError):
            TrainingConfig(free_bits=-0.1)

    def test_eligibility(self):
        orig, post = TrainingConfig(warmup_epochs=20), TrainingConfig(
            warmup_epochs=20, checkpoint_selection="post_warmup")
        self.assertTrue(training.is_eligible_epoch("vae_1", 1, orig))
        self.assertFalse(training.is_eligible_epoch("vae_1", 19, post))
        self.assertTrue(training.is_eligible_epoch("vae_1", 20, post))  # beta_eff == beta here
        self.assertTrue(training.is_eligible_epoch("ae", 1, post))


class SelectionTests(PipelineBase):
    """Uses a scripted validation-MSE sequence so selection logic is tested exactly."""

    def run_with_mse(self, name, config, values, model="vae_1"):
        it = iter(values)
        with mock.patch.object(training, "validation_mse", lambda *a, **k: next(it)):
            out = self.tmp / name
            result = self.train(out, model=model, config=config)
        return result, RunPaths(out / f"{model}_seed0")

    def test_original_selection_picks_warmup_epoch_and_may_stop_early(self):
        cfg = TrainingConfig(epochs=12, batch_size=8, warmup_epochs=4, patience=2)
        result, rp = self.run_with_mse("orig", cfg, [0.1 + 0.1 * i for i in range(12)])
        self.assertEqual(result["best_epoch"], 1)  # baseline behaviour preserved
        self.assertEqual(result["epochs_completed"], 3)  # stopped inside warm-up

    def test_post_warmup_selection_and_early_stopping_guard(self):
        cfg = TrainingConfig(epochs=12, batch_size=8, warmup_epochs=4, patience=2,
                             checkpoint_selection="post_warmup")
        result, rp = self.run_with_mse("post", cfg, [0.1 + 0.1 * i for i in range(12)])
        self.assertEqual(result["best_epoch"], 4)  # first eligible epoch, not warm-up epoch 1
        self.assertEqual(result["epochs_completed"], 6)  # patience counts from epoch 4
        history = json.loads(rp.history.read_text())
        self.assertGreater(len(history), 3, "early stopping fired before an eligible checkpoint")
        _, ckpt = load_checkpoint(rp.best, "cpu")
        self.assertEqual(ckpt["best_epoch"], 4)
        self.assertAlmostEqual(ckpt["effective_beta_at_best"], 1.0)
        summary = json.loads(rp.summary.read_text())
        self.assertEqual((summary["selected_epoch"], summary["nominal_beta"], summary["seed"]),
                         (4, 1.0, 0))
        self.assertAlmostEqual(summary["effective_beta_at_selected_epoch"], 1.0)
        self.assertEqual(summary["checkpoint_selection"], "post_warmup")
        self.assertEqual(summary["free_bits"], 0.0)
        settings = json.loads(rp.settings.read_text())
        self.assertEqual((settings["checkpoint_selection"], settings["warmup_epochs"]),
                         ("post_warmup", 4))
        # selectable_history mirrors the rule used in training
        self.assertEqual([r["epoch"] for r in selectable_history(history, settings)][0], 4)

    def test_post_warmup_selects_best_of_eligible_epochs_not_the_first(self):
        cfg = TrainingConfig(epochs=8, batch_size=8, warmup_epochs=3, patience=50,
                             checkpoint_selection="post_warmup")
        values = [0.01, 0.02, 0.9, 0.8, 0.3, 0.6, 0.7, 0.5]  # epochs 1-2 best overall, ineligible
        result, _ = self.run_with_mse("best", cfg, values)
        self.assertEqual(result["best_epoch"], 5)

    def test_autoencoder_is_unaffected_by_post_warmup_mode(self):
        cfg = TrainingConfig(epochs=5, batch_size=8, warmup_epochs=4, patience=50,
                             checkpoint_selection="post_warmup")
        result, _ = self.run_with_mse("ae", cfg, [0.1, 0.2, 0.3, 0.4, 0.5], model="ae")
        self.assertEqual(result["best_epoch"], 1)

    def test_post_warmup_requires_enough_epochs(self):
        cfg = TrainingConfig(epochs=3, batch_size=8, warmup_epochs=5,
                             checkpoint_selection="post_warmup")
        with self.assertRaises(ValueError):
            self.train(self.tmp / "bad", config=cfg)

    def test_history_logs_raw_and_adjusted_kl_and_active_units(self):
        cfg = TrainingConfig(epochs=2, batch_size=8, warmup_epochs=1, patience=5, free_bits=0.1)
        self.train(self.tmp / "fb", config=cfg)
        history = json.loads(RunPaths(self.tmp / "fb/vae_1_seed0").history.read_text())
        row = history[0]
        for key in ("train_kl_per_image_value", "train_kl_penalty_per_image_value",
                    "train_kl_nats", "validation_kl_nats", "validation_active_units"):
            self.assertIn(key, row)
        # the penalty is floored at lambda per dimension; raw KL is not
        self.assertGreaterEqual(row["train_kl_penalty_per_image_value"] * IMAGE_VALUES,
                                0.1 * LATENT_DIM - 1e-6)
        self.assertAlmostEqual(row["train_kl_nats"], row["train_kl_per_image_value"] * IMAGE_VALUES)

    def test_free_bits_zero_reproduces_baseline_training_bit_for_bit(self):
        base = TrainingConfig(epochs=2, batch_size=8, warmup_epochs=1, patience=5)
        self.train(self.tmp / "p", config=base)
        self.train(self.tmp / "q", config=TrainingConfig(epochs=2, batch_size=8, warmup_epochs=1,
                                                         patience=5, free_bits=0.0))
        a = torch.load(self.tmp / "p/vae_1_seed0/best.pt", weights_only=True)["model_state"]
        b = torch.load(self.tmp / "q/vae_1_seed0/best.pt", weights_only=True)["model_state"]
        self.assertTrue(all(torch.equal(a[k], b[k]) for k in a))

    def test_seed_is_set_before_model_initialisation(self):
        order = []
        real_seed, real_init = training.set_seed, ConvAutoencoder.__init__

        def seed(s):
            order.append("seed")
            real_seed(s)

        def init(self, *a, **k):
            order.append("init")
            real_init(self, *a, **k)

        with mock.patch.object(training, "set_seed", seed), \
                mock.patch.object(ConvAutoencoder, "__init__", init):
            self.train(self.tmp / "o")
        self.assertEqual(order[:2], ["seed", "init"])

    def test_run_status_accepts_original_settings_without_new_fields(self):
        # An original (pre-fix) settings.json lacks the new keys and must still validate
        # against an original-protocol config but not against a post_warmup one.
        out = self.tmp / "legacy"
        self.train(out)
        rp = RunPaths(out / "vae_1_seed0")
        settings = json.loads(rp.settings.read_text())
        for k in ("checkpoint_selection", "free_bits"):
            settings.pop(k)
        rp.settings.write_text(json.dumps(settings))
        rp.resume.write_text("x")  # forces the in_progress branch after the settings check
        base = ExperimentConfig("t", ("vae_1",), (0,), TrainingConfig(
            epochs=2, batch_size=8, warmup_epochs=1, patience=5))
        sha = settings["manifest_sha256"]
        self.assertEqual(run_status(rp, "vae_1", 0, base, sha, 4, 8, "hazelnut"), "in_progress")
        changed = ExperimentConfig("t", ("vae_1",), (0,), TrainingConfig(
            epochs=2, batch_size=8, warmup_epochs=1, patience=5, free_bits=0.1))
        with self.assertRaises(ValueError):
            run_status(rp, "vae_1", 0, changed, sha, 4, 8, "hazelnut")


class PosteriorStatsTests(PipelineBase):
    def test_active_units_and_kl_use_only_the_given_loader(self):
        torch.manual_seed(0)
        model = ConvAutoencoder("vae_1")
        data = [torch.rand(8, 3, 128, 128)]
        stats = training.posterior_statistics(model, data, torch.device("cpu"))
        self.assertIn("validation_active_units", stats)
        self.assertTrue(0 <= stats["validation_active_units"] <= LATENT_DIM)
        self.assertGreaterEqual(stats["validation_kl_nats"], 0.0)
        # a model whose encoder ignores its input has zero variance of means -> 0 active units
        with torch.no_grad():
            model.mean.weight.zero_()
        self.assertEqual(training.posterior_statistics(
            model, data, torch.device("cpu"))["validation_active_units"], 0)
        self.assertEqual(training.posterior_statistics(
            ConvAutoencoder("ae"), data, torch.device("cpu"))["validation_active_units"], 0)


if __name__ == "__main__":
    unittest.main()
