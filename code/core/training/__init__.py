"""
Training module containing trainer, callbacks, and metrics.
"""

from .categorical_trainer import CategoricalTrainer
from .callbacks import EarlyStoppingCallback
from .categorical_metrics import compute_categorical_metrics

__all__ = [
    "CategoricalTrainer",
    "EarlyStoppingCallback",
    "compute_categorical_metrics",
]
