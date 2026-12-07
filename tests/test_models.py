import unittest

import torch

from mvtec_vae.config import BETAS, IMAGE_VALUES, LATENT_DIM
from mvtec_vae.models import ConvAutoencoder, loss_components


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.image = torch.rand(2, 3, 128, 128)

    def test_output_dimensions_for_every_model(self):
        for name in BETAS:
            with self.subTest(name):
                model = ConvAutoencoder(name)
                reconstruction, mean, log_variance = model(self.image)
                self.assertEqual(tuple(reconstruction.shape), (2, 3, 128, 128))
                self.assertEqual(tuple(mean.shape), (2, LATENT_DIM))
                if name == "ae":
                    self.assertIsNone(log_variance)
                else:
                    self.assertEqual(tuple(log_variance.shape), (2, LATENT_DIM))
                self.assertGreaterEqual(reconstruction.min().item(), 0.0)  # sigmoid output
                self.assertLessEqual(reconstruction.max().item(), 1.0)

    def test_rejects_wrong_input_shape(self):
        model = ConvAutoencoder("vae_1")
        for bad in (torch.rand(3, 128, 128), torch.rand(1, 3, 64, 64), torch.rand(1, 1, 128, 128)):
            with self.assertRaises(ValueError):
                model(bad)
        with self.assertRaises(ValueError):
            ConvAutoencoder("vae_2")

    def test_sampling_only_in_training_and_eval_is_deterministic(self):
        model = ConvAutoencoder("vae_1")
        model.train()
        self.assertFalse(torch.equal(model(self.image)[0], model(self.image)[0]))
        self.assertTrue(torch.equal(model(self.image, sample=False)[0],
                                    model(self.image, sample=False)[0]))
        model.eval()
        self.assertTrue(torch.equal(model(self.image)[0], model(self.image)[0]))

    def test_state_dict_keys_are_the_checkpoint_format(self):
        vae = set(ConvAutoencoder("vae_1").state_dict())
        ae = set(ConvAutoencoder("ae").state_dict())
        self.assertIn("log_variance.weight", vae)
        self.assertNotIn("log_variance.weight", ae)
        self.assertEqual(vae - ae, {"log_variance.weight", "log_variance.bias"})
        self.assertEqual({k.split(".")[0] for k in vae},
                         {"encoder", "mean", "log_variance", "project", "decoder"})


class LossTests(unittest.TestCase):
    def test_kl_is_zero_for_standard_normal_posterior(self):
        z = torch.zeros(4, LATENT_DIM)
        loss = loss_components(torch.zeros(4, 3, 128, 128), torch.zeros(4, 3, 128, 128), z, z, 1.0)
        self.assertAlmostEqual(loss.kl.item(), 0.0)
        self.assertAlmostEqual(loss.loss.item(), 0.0)

    def test_closed_form_values_and_normalisation(self):
        image = torch.zeros(2, 3, 128, 128)
        reconstruction = torch.full_like(image, 0.5)  # squared error 0.25 everywhere
        mean = torch.ones(2, LATENT_DIM)  # KL = 0.5 * 32 * 1 per image
        log_variance = torch.zeros(2, LATENT_DIM)
        out = loss_components(image, reconstruction, mean, log_variance, 2.0)
        self.assertAlmostEqual(out.reconstruction.item(), 0.25, places=6)
        self.assertAlmostEqual(out.kl.item(), 16.0 / IMAGE_VALUES, places=9)
        self.assertAlmostEqual(out.loss.item(), 0.25 + 2.0 * 16.0 / IMAGE_VALUES, places=6)

    def test_autoencoder_has_no_kl_and_gradients_flow(self):
        for name, beta in BETAS.items():
            with self.subTest(name):
                model = ConvAutoencoder(name)
                image = torch.rand(2, 3, 128, 128)
                reconstruction, mean, log_variance = model(image, sample=True)
                loss = loss_components(image, reconstruction, mean, log_variance, beta)
                if name == "ae":
                    self.assertEqual(loss.kl.item(), 0.0)
                loss.loss.backward()
                for parameter in model.parameters():
                    self.assertTrue(torch.isfinite(parameter.grad).all())


if __name__ == "__main__":
    unittest.main()
