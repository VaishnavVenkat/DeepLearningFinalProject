"""Image helpers shared by the Streamlit app and the figure scripts (PIL/NumPy only)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter


def heatmap(errors: np.ndarray, maximum: float) -> Image.Image:
    """Blue (low) to yellow (high) heatmap with a fixed, calibration-derived scale."""
    scaled = np.clip(errors / max(maximum, 1e-12), 0, 1)
    rgb = np.stack((scaled, scaled * 0.8, 1 - scaled), axis=-1)
    return Image.fromarray((rgb * 255).astype(np.uint8), mode="RGB")


def outline_mask(original: Image.Image, mask_path: str | Path) -> Image.Image:
    """Overlay a red outline of the ground-truth defect mask on ``original``."""
    with Image.open(mask_path) as mask_image:
        mask = mask_image.convert("L").point(lambda v: 255 if v else 0)
    edge = (np.asarray(mask.filter(ImageFilter.MaxFilter(3)), dtype=np.uint8)
            > np.asarray(mask.filter(ImageFilter.MinFilter(3)), dtype=np.uint8))
    rgb = np.asarray(original.convert("RGB")).copy()
    rgb[edge] = [255, 0, 0]
    return Image.fromarray(rgb)


def tensor_to_image(tensor: torch.Tensor) -> Image.Image:
    """``[3, H, W]`` float tensor in [0, 1] -> RGB PIL image."""
    array = (tensor.detach().cpu().permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
    return Image.fromarray(array)
