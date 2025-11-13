"""
Loss functions for training.
"""

from .base import BaseLoss
from .categorical_loss import CategoricalCrossEntropyLoss
from .registry import LossRegistry

__all__ = [
    "BaseLoss",
    "CategoricalCrossEntropyLoss",
    "LossRegistry",
]
