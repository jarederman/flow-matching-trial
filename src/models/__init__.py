"""
Model registry: LightningDiT and variants for flow matching.
Use LightningDiT-B/2 for CIFAR-10 (Base, patch_size=2).
"""

from .lightningdit import (
    LightningDiT,
    LightningDiT_B_1,
    LightningDiT_B_2,
    LightningDiT_L_2,
    LightningDiT_XL_2,
    LightningDiT_models,
)

# Dict of model classes for training script
MODEL_REGISTRY = {
    "LightningDiT-B/1": LightningDiT_B_1,
    "LightningDiT-B/2": LightningDiT_B_2,
    "LightningDiT-L/2": LightningDiT_L_2,
    "LightningDiT-XL/2": LightningDiT_XL_2,
}

__all__ = [
    "LightningDiT",
    "LightningDiT_B_1",
    "LightningDiT_B_2",
    "LightningDiT_L_2",
    "LightningDiT_XL_2",
    "LightningDiT_models",
    "MODEL_REGISTRY",
]
