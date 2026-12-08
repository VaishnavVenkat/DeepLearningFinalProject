"""Convolutional autoencoder / variational autoencoder and its loss.

Layer attribute names (``encoder``, ``mean``, ``log_variance``, ``project``,
``decoder``) are part of the checkpoint format and must not be renamed.
"""

from __future__ import annotations

from typing import NamedTuple, Optional

import torch
from torch import nn

from .config import BETAS, IMAGE_CHANNELS, IMAGE_SIZE, IMAGE_VALUES, LATENT_DIM

_FEATURE_MAP = IMAGE_SIZE // 16  # four stride-2 convolutions
_ENCODER_CHANNELS = (IMAGE_CHANNELS, 32, 64, 128, 256)
_FLAT = _ENCODER_CHANNELS[-1] * _FEATURE_MAP * _FEATURE_MAP


class LossComponents(NamedTuple):
    """Total loss and its per-image-value-normalised terms.

    ``kl`` is always the *raw* KL divergence (used for diagnostics). ``kl_penalty`` is the
    term actually multiplied by beta; it equals ``kl`` unless free bits is enabled.
    """

    loss: torch.Tensor
    reconstruction: torch.Tensor
    kl: torch.Tensor
    kl_penalty: torch.Tensor


class ConvAutoencoder(nn.Module):
    """Shared conv AE (``ae``, beta = 0) and conv VAE (``vae_*``) for 128x128 RGB.

    Encoder: four stride-2 4x4 convolutions (32-64-128-256) with ReLU, then
    linear heads for the latent mean (and log-variance for VAEs).
    Decoder: linear projection to 256x8x8, then four nearest-neighbour
    upsample + 3x3 convolution stages ending in a sigmoid.

    Args:
        model_name: one of ``config.BETAS`` (``ae``, ``vae_0.1``, ``vae_1``, ``vae_4``).
    """

    def __init__(self, model_name: str) -> None:
        super().__init__()
        if model_name not in BETAS:
            raise ValueError(f"Unknown model: {model_name} (valid: {list(BETAS)})")
        self.model_name = model_name
        self.beta = BETAS[model_name]
        layers: list[nn.Module] = []
        for c_in, c_out in zip(_ENCODER_CHANNELS[:-1], _ENCODER_CHANNELS[1:]):
            layers.extend((nn.Conv2d(c_in, c_out, 4, 2, 1), nn.ReLU()))
        self.encoder = nn.Sequential(*layers)
        self.mean = nn.Linear(_FLAT, LATENT_DIM)
        self.log_variance: Optional[nn.Linear] = (nn.Linear(_FLAT, LATENT_DIM)
                                                  if self.beta else None)
        self.project = nn.Linear(LATENT_DIM, _FLAT)
        decoder: list[nn.Module] = []
        for c_in, c_out in zip(reversed(_ENCODER_CHANNELS[1:]),
                               tuple(reversed(_ENCODER_CHANNELS[1:-1])) + (IMAGE_CHANNELS,)):
            decoder.append(nn.Upsample(scale_factor=2, mode="nearest"))
            decoder.append(nn.Conv2d(c_in, c_out, 3, padding=1))
            decoder.append(nn.Sigmoid() if c_out == IMAGE_CHANNELS else nn.ReLU())
        self.decoder = nn.Sequential(*decoder)

    def forward(self, image: torch.Tensor, *, sample: bool | None = None
                ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Encode and decode a batch.

        Args:
            image: float tensor ``[B, 3, 128, 128]`` in [0, 1].
            sample: draw the latent with the reparameterisation trick. Defaults to
                ``self.training``; ``False`` decodes the posterior mean (used for
                validation, scoring and the app). Ignored for the plain AE.

        Returns:
            ``(reconstruction, mean, log_variance)``; ``log_variance`` is ``None`` for ``ae``.
        """
        if image.ndim != 4 or tuple(image.shape[1:]) != (IMAGE_CHANNELS, IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError(f"Expected batches of RGB {IMAGE_SIZE}x{IMAGE_SIZE} images, "
                             f"got shape {tuple(image.shape)}")
        hidden = self.encoder(image).flatten(1)
        mean = self.mean(hidden)
        log_variance = self.log_variance(hidden) if self.log_variance is not None else None
        if sample is None:
            sample = self.training
        if sample and log_variance is not None:
            latent = mean + torch.exp(0.5 * log_variance) * torch.randn_like(mean)
        else:
            latent = mean
        reconstruction = self.decoder(self.project(latent).reshape(
            -1, _ENCODER_CHANNELS[-1], _FEATURE_MAP, _FEATURE_MAP))
        return reconstruction, mean, log_variance

    @torch.no_grad()
    def reconstruct(self, image: torch.Tensor) -> torch.Tensor:
        """Deterministic reconstruction (posterior mean), without gradient tracking."""
        return self(image, sample=False)[0]


def loss_components(image: torch.Tensor, reconstruction: torch.Tensor, mean: torch.Tensor,
                    log_variance: Optional[torch.Tensor], effective_beta: float,
                    free_bits: float = 0.0) -> LossComponents:
    """beta-VAE objective, normalised per image value, with optional free bits.

    ``L = recon + beta_eff * KL_penalty`` where ``recon`` is the squared error summed over
    all 3x128x128 values and the raw ``KL = -1/2 sum(1 + logvar - mu^2 - exp(logvar))`` is
    summed over the latent dimensions; both are divided by the number of image
    values and averaged over the batch. For the plain AE (``log_variance is None``)
    the KL term is zero.

    Free bits (``free_bits = lambda > 0``, nats per latent dimension): the KL of each
    latent dimension is first averaged over the minibatch, then replaced by
    ``max(lambda, KL_j)``, then summed over dimensions. Dimensions whose batch-mean KL is
    below ``lambda`` therefore receive no KL gradient. ``free_bits = 0`` takes the
    original code path, so it reproduces the original loss exactly. ``kl`` stays the raw
    (unadjusted) KL and ``kl_penalty`` is the adjusted one.
    """
    if free_bits < 0:
        raise ValueError("free_bits must be >= 0")
    reconstruction_sum = (reconstruction - image).square().flatten(1).sum(1)
    reconstruction_loss = (reconstruction_sum / IMAGE_VALUES).mean()
    if log_variance is None:
        zero = torch.zeros_like(reconstruction_loss)
        return LossComponents(reconstruction_loss, reconstruction_loss, zero, zero)
    per_dim = -0.5 * (1 + log_variance - mean.square() - log_variance.exp())  # [B, latent]
    kl_loss = (per_dim.sum(1) / IMAGE_VALUES).mean()
    if free_bits > 0:
        kl_penalty = per_dim.mean(0).clamp(min=free_bits).sum() / IMAGE_VALUES
    else:
        kl_penalty = kl_loss
    return LossComponents(reconstruction_loss + effective_beta * kl_penalty,
                          reconstruction_loss, kl_loss, kl_penalty)
