"""
Helper utilities: logging, image grids, checkpointing.
"""

import os
import math
from typing import List, Optional, Tuple

import torch
import numpy as np


def save_image_grid(
    images: torch.Tensor,
    path: str,
    nrow: Optional[int] = None,
    denormalize: bool = True,
    value_range: Tuple[float, float] = (-1.0, 1.0),
) -> None:
    """
    Save a grid of images to path.
    images: (N, C, H, W) in normalized space (e.g. CIFAR mean/std).
    If denormalize is True, assume CIFAR-10 normalization and clip to [0,1] for saving.
    """
    try:
        import torchvision
        from torchvision.utils import make_grid, save_image
    except ImportError:
        raise ImportError("torchvision required for save_image_grid")

    if denormalize:
        # CIFAR-10 inverse norm
        mean = torch.tensor(
            (0.4914, 0.4822, 0.4465), device=images.device
        ).view(1, 3, 1, 1)
        std = torch.tensor(
            (0.2470, 0.2435, 0.2616), device=images.device
        ).view(1, 3, 1, 1)
        images = images * std + mean
        images = torch.clamp(images, 0.0, 1.0)
    if nrow is None:
        nrow = int(math.ceil(math.sqrt(images.size(0))))
    grid = make_grid(images, nrow=nrow, padding=2, normalize=False)
    save_image(grid, path)


def get_latest_checkpoint(checkpoint_dir: str, ext: str = ".pt") -> Optional[str]:
    """Return path to latest checkpoint by step number in filename."""
    if not os.path.isdir(checkpoint_dir):
        return None
    files = [
        f
        for f in os.listdir(checkpoint_dir)
        if f.endswith(ext) and os.path.isfile(os.path.join(checkpoint_dir, f))
    ]
    if not files:
        return None
    # Assume format like 0001000.pt
    def step_from_name(name):
        try:
            return int(name.replace(ext, ""))
        except ValueError:
            return -1

    files.sort(key=step_from_name)
    return os.path.join(checkpoint_dir, files[-1])


def load_config(config_path: str) -> dict:
    import yaml

    with open(config_path, "r") as f:
        return yaml.safe_load(f)
