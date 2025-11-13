"""
DataLoader creation utilities.
"""

import torch
from torch.utils.data import DataLoader, Subset
from typing import Tuple, Optional
import logging
import platform

logger = logging.getLogger(__name__)


def create_dataloaders(
    train_dataset,
    val_dataset,
    test_dataset,
    batch_size: int = 4,
    num_workers: int = 0,
    pin_memory: bool = False,
    shuffle_train: bool = True,
    shuffle_val: bool = False,
    shuffle_test: bool = False,
    persistent_workers: bool = None
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create DataLoaders for train, validation, and test sets.
    
    Args:
        train_dataset: Training dataset
        val_dataset: Validation dataset
        test_dataset: Test dataset
        batch_size: Batch size for all loaders
        num_workers: Number of worker processes
        pin_memory: Pin tensors to GPU memory (recommended for GPU)
        shuffle_train: Shuffle training data
        shuffle_val: Shuffle validation data
        shuffle_test: Shuffle test data
        persistent_workers: Keep workers alive between epochs (faster with num_workers > 0)
    
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    
    # Auto-enable persistent workers if num_workers > 0 and not explicitly set
    # Disable on macOS to prevent semaphore leaks
    if persistent_workers is None:
        persistent_workers = num_workers > 0 and platform.system() != 'Darwin'
    
    # Common DataLoader kwargs
    loader_kwargs = {
        'batch_size': batch_size,
        'num_workers': num_workers,
        'pin_memory': pin_memory,
        'drop_last': False,
        'persistent_workers': persistent_workers if num_workers > 0 else False,
        'prefetch_factor': 2 if num_workers > 0 else None,  # Prefetch batches for speed
    }
    
    train_loader = DataLoader(
        train_dataset,
        shuffle=shuffle_train,
        **loader_kwargs
    )
    
    val_loader = DataLoader(
        val_dataset,
        shuffle=shuffle_val,
        **loader_kwargs
    )
    
    test_loader = DataLoader(
        test_dataset,
        shuffle=shuffle_test,
        **loader_kwargs
    )
    
    logger.info(
        f"Created DataLoaders:"
        f" train={len(train_loader)} batches, "
        f"val={len(val_loader)} batches, "
        f"test={len(test_loader)} batches"
    )
    logger.info(
        f"DataLoader settings: batch_size={batch_size}, num_workers={num_workers}, "
        f"pin_memory={pin_memory}, persistent_workers={persistent_workers if num_workers > 0 else False}"
    )
    
    return train_loader, val_loader, test_loader
