"""
Training script for NEU Surface Defect Classification.

Downloads dataset using kagglehub and trains ConvNext-Tiny + CBAM model.

Usage:
    python code/train.py
    python code/train.py model.name=convnext_tiny_cbam data.batch_size=32
"""

import os
import sys
import logging
from pathlib import Path
import shutil

import torch
import numpy as np
import kagglehub
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

# Add code directory to path
sys.path.insert(0, str(Path(__file__).parent))

from core.models.registry import get_registry as get_model_registry
from core.losses.registry import get_registry as get_loss_registry
from core.augmentation import get_augmentation_pipeline
from core.data import NEUDataset, create_dataloaders
from core.training.categorical_trainer import CategoricalTrainer
import torch.optim as optim

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    logger.info(f"Random seed set to {seed}")


def setup_device() -> torch.device:
    """Setup compute device with automatic detection (MPS for M1/M2/M3, CUDA for NVIDIA, CPU fallback)."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info(f"Using NVIDIA GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f}GB")
        logger.info(f"CUDA Version: {torch.version.cuda}")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        logger.info("Using Apple Silicon GPU (MPS)")
        logger.info("Metal Performance Shaders backend enabled")
    else:
        device = torch.device("cpu")
        logger.info("Using CPU (no GPU acceleration available)")
        logger.warning("Training will be slower on CPU. Consider using a machine with GPU.")
    
    return device


def download_neu_dataset(dataset_id: str, project_root: Path) -> Path:
    """
    Download NEU dataset using kagglehub.
    
    Args:
        dataset_id: Kaggle dataset ID
        project_root: Project root directory
    
    Returns:
        Path to downloaded dataset
    """
    logger.info(f"\n{'='*60}")
    logger.info(f"Downloading NEU dataset from Kaggle...")
    logger.info(f"{'='*60}")
    
    try:
        # Download dataset
        download_path = kagglehub.dataset_download(dataset_id)
        logger.info(f"Dataset downloaded to: {download_path}")
        
        # Create organized structure in project
        neu_data_dir = project_root / "data" / "neu"
        neu_data_dir.mkdir(parents=True, exist_ok=True)
        
        # Find the NEU-DET directory
        download_path_obj = Path(download_path)
        neu_det_path = None
        
        # Search for NEU-DET directory
        for item in download_path_obj.rglob("NEU-DET"):
            if item.is_dir():
                neu_det_path = item
                break
        
        if neu_det_path is None:
            # Try alternative: look for train/validation directories
            for item in download_path_obj.rglob("train"):
                if item.is_dir() and (item.parent / "validation").exists():
                    neu_det_path = item.parent.parent
                    break
        
        if neu_det_path is None:
            logger.warning("NEU-DET directory not found, using download path directly")
            neu_det_path = download_path_obj
        
        logger.info(f"NEU-DET path: {neu_det_path}")
        
        return neu_det_path
        
    except Exception as e:
        logger.error(f"Error downloading dataset: {e}")
        raise


def organize_dataset(source_path: Path, target_path: Path) -> tuple:
    """
    Organize NEU dataset into train/val directories.
    
    Args:
        source_path: Path to downloaded dataset
        target_path: Target directory for organized dataset
    
    Returns:
        Tuple of (train_dir, val_dir)
    """
    logger.info(f"\n{'='*60}")
    logger.info(f"Organizing dataset...")
    logger.info(f"{'='*60}")
    
    # Check if NEU-DET structure exists
    neu_det_train = source_path / "NEU-DET" / "train" / "images"
    neu_det_val = source_path / "NEU-DET" / "validation" / "images"
    
    if neu_det_train.exists() and neu_det_val.exists():
        logger.info("Found pre-split NEU-DET dataset")
        return neu_det_train, neu_det_val
    
    # Alternative structure: train/images and validation/images
    alt_train = source_path / "train" / "images"
    alt_val = source_path / "validation" / "images"
    
    if alt_train.exists() and alt_val.exists():
        logger.info("Found alternative structure")
        return alt_train, alt_val
    
    # If neither exists, look for any images directory
    logger.warning("Standard structure not found, searching for images...")
    
    # Search for any directory containing class subdirectories
    for item in source_path.rglob("images"):
        if item.is_dir():
            # Check if it has class subdirectories
            subdirs = [d for d in item.iterdir() if d.is_dir()]
            if len(subdirs) >= 6:  # Should have 6 classes
                logger.info(f"Found images directory with {len(subdirs)} classes: {item}")
                # Assume this is the full dataset, we'll split it manually
                return item, None
    
    raise RuntimeError(f"Could not find NEU dataset structure in {source_path}")


def load_data(cfg: DictConfig, device: torch.device, dataset_path: Path) -> tuple:
    """
    Load and prepare NEU dataset.
    
    Args:
        cfg: Configuration
        device: Compute device
        dataset_path: Path to NEU dataset
    
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    logger.info(f"\n{'='*60}")
    logger.info(f"Loading Data")
    logger.info(f"{'='*60}")
    
    # Organize dataset
    train_dir, val_dir = organize_dataset(dataset_path, Path(cfg.data.img_dir).parent)
    
    logger.info(f"Train directory: {train_dir}")
    logger.info(f"Val directory: {val_dir}")
    
    # Setup augmentations
    transform = get_augmentation_pipeline(
        image_size=tuple(cfg.data.image_size),
        augmentation_config=OmegaConf.to_container(cfg.augmentation)
    )
    
    # Create datasets
    train_dataset = NEUDataset(
        root_dir=str(train_dir),
        class_names=cfg.data.class_names,
        transform=transform,
        grayscale=True
    )
    
    val_dataset = NEUDataset(
        root_dir=str(val_dir),
        class_names=cfg.data.class_names,
        transform=transform,
        grayscale=True
    )
    
    # Use validation set as test set for NEU (or can split further if needed)
    test_dataset = val_dataset
    
    logger.info(f"Train set: {len(train_dataset)} samples")
    logger.info(f"Val set: {len(val_dataset)} samples")
    logger.info(f"Test set: {len(test_dataset)} samples")
    
    # Create dataloaders
    train_loader, val_loader, test_loader = create_dataloaders(
        train_dataset,
        val_dataset,
        test_dataset,
        batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory
    )
    
    return train_loader, val_loader, test_loader


def build_model(cfg: DictConfig, device: torch.device) -> torch.nn.Module:
    """Build model from configuration."""
    logger.info(f"\n{'='*60}")
    logger.info(f"Building Model")
    logger.info(f"{'='*60}")
    
    model_registry = get_model_registry()
    
    logger.info(f"Model: {cfg.model.name}")
    logger.info(f"Available models: {list(model_registry.list_models().keys())}")
    
    model = model_registry.get(
        cfg.model.name,
        num_classes=cfg.model.num_classes,
        pretrained=cfg.model.pretrained,
        cbam_stages=cfg.model.cbam_stages
    )
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Total parameters: {total_params:,}")
    logger.info(f"Trainable parameters: {trainable_params:,}")
    
    return model


def build_loss(cfg: DictConfig) -> torch.nn.Module:
    """Build loss function from configuration."""
    logger.info(f"\n{'='*60}")
    logger.info(f"Building Loss Function")
    logger.info(f"{'='*60}")
    
    loss_registry = get_loss_registry()
    
    logger.info(f"Loss: {cfg.loss.type}")
    logger.info(f"Available losses: {list(loss_registry.list_losses().keys())}")
    
    # Build loss parameters
    loss_params = {
        "num_classes": cfg.data.num_classes,
        "reduction": cfg.loss.reduction,
        "label_smoothing": cfg.loss.get("label_smoothing", 0.0)
    }
    
    loss_fn = loss_registry.get(cfg.loss.type, **loss_params)
    
    logger.info(f"Loss configuration: {loss_fn.log_info()}")
    
    return loss_fn


def build_optimizer(cfg: DictConfig, model: torch.nn.Module) -> torch.optim.Optimizer:
    """Build optimizer from configuration."""
    logger.info(f"\n{'='*60}")
    logger.info(f"Building Optimizer")
    logger.info(f"{'='*60}")
    
    if cfg.optimizer.type.lower() == "adamw":
        optimizer = optim.AdamW(
            model.parameters(),
            lr=cfg.optimizer.lr,
            weight_decay=cfg.optimizer.weight_decay,
            betas=cfg.optimizer.betas
        )
    elif cfg.optimizer.type.lower() == "adam":
        optimizer = optim.Adam(
            model.parameters(),
            lr=cfg.optimizer.lr,
            weight_decay=cfg.optimizer.weight_decay
        )
    elif cfg.optimizer.type.lower() == "sgd":
        optimizer = optim.SGD(
            model.parameters(),
            lr=cfg.optimizer.lr,
            weight_decay=cfg.optimizer.weight_decay,
            momentum=0.9
        )
    else:
        raise ValueError(f"Unknown optimizer: {cfg.optimizer.type}")
    
    logger.info(f"Optimizer: {cfg.optimizer.type}")
    logger.info(f"Learning rate: {cfg.optimizer.lr}")
    logger.info(f"Weight decay: {cfg.optimizer.weight_decay}")
    
    return optimizer


def main(cfg: DictConfig) -> None:
    """Main training pipeline."""
    logger.info(f"\n{'='*70}")
    logger.info(f"NEU SURFACE DEFECT CLASSIFICATION - TRAINING PIPELINE")
    logger.info(f"{'='*70}")
    
    # Print configuration
    logger.info("\nConfiguration:")
    logger.info(OmegaConf.to_yaml(cfg))
    
    # Set seed
    set_seed(cfg.experiment.seed)
    
    # Setup device
    device = setup_device()
    
    # Download dataset
    project_root = Path(__file__).parent.parent
    dataset_path = download_neu_dataset(cfg.data.dataset_id, project_root)
    
    # Load data
    train_loader, val_loader, test_loader = load_data(cfg, device, dataset_path)
    
    # Build model
    model = build_model(cfg, device)
    
    # Build loss
    loss_fn = build_loss(cfg)
    
    # Build optimizer
    optimizer = build_optimizer(cfg, model)
    
    # Create trainer
    logger.info(f"\n{'='*60}")
    logger.info(f"Initializing Trainer")
    logger.info(f"{'='*60}")
    
    experiment_dir = project_root / cfg.experiment.save_dir
    
    # Convert OmegaConf to dict for JSON serialization
    config_dict = OmegaConf.to_container(cfg, resolve=True)
    
    trainer = CategoricalTrainer(
        model=model,
        loss_fn=loss_fn,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        optimizer=optimizer,
        scheduler=None,
        device=device,
        experiment_dir=str(experiment_dir),
        class_names=cfg.data.class_names,
        config=config_dict
    )
    
    # Train
    results = trainer.train(
        num_epochs=cfg.training.num_epochs,
        early_stopping_patience=cfg.training.early_stopping_patience,
        warmup_epochs=cfg.training.warmup_epochs,
        log_interval=cfg.training.log_interval
    )
    
    logger.info(f"\n{'='*70}")
    logger.info(f"TRAINING COMPLETED SUCCESSFULLY")
    logger.info(f"{'='*70}")
    logger.info(f"Experiment directory: {trainer.experiment_dir}")
    logger.info(f"Best F1 (macro): {results['best_val_metrics']['f1_macro']:.4f}")
    logger.info(f"Test F1 (macro): {results['test_metrics']['f1_macro']:.4f}")
    logger.info(f"Test Accuracy: {results['test_metrics']['accuracy']:.4f}")


if __name__ == "__main__":
    # Load config using Hydra
    config_dir = Path(__file__).parent.parent / "config"
    
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        cfg = compose(config_name="train_config")
        main(cfg)
