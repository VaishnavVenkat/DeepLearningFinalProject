"""Shared convolutional autoencoder and variational autoencoder."""

from __future__ import annotations

import torch
from torch import nn

IMAGE_VALUES = 3 * 128 * 128
LATENT_DIM = 32
BETAS = {"ae": 0.0, "vae_0.1": 0.1, "vae_1": 1.0, "vae_4": 4.0}


class BottleAutoencoder(nn.Module):
    def __init__(self, model_name: str):
        super().__init__()
        if model_name not in BETAS:
            raise ValueError(f"Unknown model: {model_name}")
        self.model_name = model_name
        self.beta = BETAS[model_name]
        layers = []
        for input_channels, output_channels in zip((3, 32, 64, 128), (32, 64, 128, 256)):
            layers.extend((nn.Conv2d(input_channels, output_channels, 4, 2, 1), nn.ReLU()))
        self.encoder = nn.Sequential(*layers)
        self.mean = nn.Linear(256 * 8 * 8, LATENT_DIM)
        self.log_variance = nn.Linear(256 * 8 * 8, LATENT_DIM) if self.beta else None
        self.project = nn.Linear(LATENT_DIM, 256 * 8 * 8)
        decoder = []
        for input_channels, output_channels in zip((256, 128, 64, 32), (128, 64, 32, 3)):
            decoder.append(nn.Upsample(scale_factor=2, mode="nearest"))
            decoder.append(nn.Conv2d(input_channels, output_channels, 3, padding=1))
            if output_channels == 3:
                decoder.append(nn.Sigmoid())
            else:
                decoder.append(nn.ReLU())
        self.decoder = nn.Sequential(*decoder)

    def forward(self, image: torch.Tensor, *, sample: bool | None = None):
        if image.ndim != 4 or image.shape[1:] != (3, 128, 128):
            raise ValueError("Expected batches of RGB 128x128 images")
        hidden = self.encoder(image).flatten(1)
        mean = self.mean(hidden)
        log_variance = self.log_variance(hidden) if self.log_variance is not None else None
        if sample is None:
            sample = self.training
        if sample and log_variance is not None:
            latent = mean + torch.exp(0.5 * log_variance) * torch.randn_like(mean)
        else:
            latent = mean
        reconstruction = self.decoder(self.project(latent).reshape(-1, 256, 8, 8))
        return reconstruction, mean, log_variance


def loss_components(image: torch.Tensor, reconstruction: torch.Tensor,
                    mean: torch.Tensor, log_variance: torch.Tensor | None,
                    effective_beta: float):
    """Return loss, reconstruction, KL, all averaged per image and image value."""
    reconstruction_sum = (reconstruction - image).square().flatten(1).sum(1)
    if log_variance is None:
        kl_sum = torch.zeros_like(reconstruction_sum)
    else:
        kl_sum = -0.5 * (1 + log_variance - mean.square() - log_variance.exp()).sum(1)
    reconstruction_loss = (reconstruction_sum / IMAGE_VALUES).mean()
    kl_loss = (kl_sum / IMAGE_VALUES).mean()
    return reconstruction_loss + effective_beta * kl_loss, reconstruction_loss, kl_loss
