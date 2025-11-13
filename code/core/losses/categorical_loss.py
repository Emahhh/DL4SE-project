"""
Categorical Cross-Entropy Loss for single-label classification.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any
import logging

from .base import BaseLoss

logger = logging.getLogger(__name__)


class CategoricalCrossEntropyLoss(BaseLoss):
    """
    Categorical Cross-Entropy Loss for single-label classification.
    
    This is a wrapper around nn.CrossEntropyLoss for consistency with the loss registry.
    
    Args:
        num_classes: Number of classes
        reduction: 'mean', 'sum', or 'none' (default: 'mean')
        label_smoothing: Label smoothing factor (default: 0.0)
    
    Example:
        >>> loss_fn = CategoricalCrossEntropyLoss(num_classes=6)
        >>> logits = torch.randn(32, 6)  # Model output (B, C)
        >>> targets = torch.randint(0, 6, (32,))  # Class indices
        >>> loss = loss_fn(logits, targets)
    """
    
    def __init__(
        self,
        num_classes: int,
        reduction: str = 'mean',
        label_smoothing: float = 0.0
    ):
        super().__init__(num_classes)
        self.reduction = reduction
        self.label_smoothing = label_smoothing
        
        self.loss_fn = nn.CrossEntropyLoss(
            reduction=reduction,
            label_smoothing=label_smoothing
        )
        
        logger.info(
            f"Initialized CategoricalCrossEntropyLoss: "
            f"num_classes={num_classes}, reduction={reduction}, "
            f"label_smoothing={label_smoothing}"
        )
    
    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute categorical cross-entropy loss.
        
        Args:
            predictions: Model predictions (logits) of shape (B, C)
            targets: Class indices of shape (B,) - integers from 0 to C-1
        
        Returns:
            Scalar loss value
        """
        # Ensure targets are long type (required for CrossEntropyLoss)
        if targets.dtype != torch.long:
            targets = targets.long()
        
        return self.loss_fn(predictions, targets)
    
    def get_params(self) -> Dict[str, Any]:
        """Get loss hyperparameters for logging."""
        return {
            "reduction": self.reduction,
            "label_smoothing": self.label_smoothing,
            "num_classes": self.num_classes
        }


if __name__ == "__main__":
    # Test categorical cross-entropy loss
    B, C = 32, 6
    
    # Create synthetic data
    logits = torch.randn(B, C)
    targets = torch.randint(0, C, (B,))
    
    # Create loss function
    loss_fn = CategoricalCrossEntropyLoss(num_classes=C)
    
    # Compute loss
    loss = loss_fn(logits, targets)
    print(f"Loss: {loss.item():.4f}")
    print(f"Loss params: {loss_fn.get_params()}")
    print(f"Loss info: {loss_fn.log_info()}")
