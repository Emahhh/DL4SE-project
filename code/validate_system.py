"""
System validation script for NEU Surface Defect Classification.

Checks that all dependencies are installed and system is ready for training.
"""

import sys
from pathlib import Path

# Add code directory to path
sys.path.insert(0, str(Path(__file__).parent))


def check_imports():
    """Check that all required packages can be imported."""
    print("\n" + "="*60)
    print("Checking Python Package Imports...")
    print("="*60)
    
    packages = {
        "torch": "PyTorch",
        "torchvision": "TorchVision",
        "numpy": "NumPy",
        "PIL": "Pillow",
        "sklearn": "scikit-learn",
        "kagglehub": "KaggleHub",
        "hydra": "Hydra",
        "omegaconf": "OmegaConf",
    }
    
    failed = []
    
    for package, name in packages.items():
        try:
            __import__(package)
            print(f"✓ {name}")
        except ImportError as e:
            print(f"✗ {name} - {e}")
            failed.append(name)
    
    if failed:
        print(f"\n⚠️  Missing packages: {', '.join(failed)}")
        print("Install with: pip install -r requirements.txt")
        return False
    else:
        print("\n✓ All packages installed successfully")
        return True


def check_cuda():
    """Check GPU availability (CUDA, MPS, or CPU)."""
    print("\n" + "="*60)
    print("Checking GPU Availability...")
    print("="*60)
    
    try:
        import torch
        
        if torch.cuda.is_available():
            print(f"✓ NVIDIA CUDA GPU is available")
            print(f"  Device: {torch.cuda.get_device_name(0)}")
            print(f"  CUDA Version: {torch.version.cuda}")
            print(f"  GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f}GB")
            return True
        elif torch.backends.mps.is_available():
            print(f"✓ Apple Silicon GPU (MPS) is available")
            print(f"  Metal Performance Shaders backend enabled")
            print(f"  Recommended for M1/M2/M3 Macs")
            return True
        else:
            print("⚠️  No GPU available - will use CPU (slower)")
            print("  For best performance:")
            print("    - Mac: Ensure PyTorch with MPS support (torch >= 1.12)")
            print("    - NVIDIA: Install CUDA and GPU-enabled PyTorch")
            return True
    except Exception as e:
        print(f"✗ Error checking GPU: {e}")
        return False


def check_model_registry():
    """Check that model registry works."""
    print("\n" + "="*60)
    print("Checking Model Registry...")
    print("="*60)
    
    try:
        from core.models.registry import get_registry
        
        registry = get_registry()
        models = registry.list_models()
        
        print(f"✓ Model registry loaded")
        print(f"  Available models: {', '.join(models.keys())}")
        
        # Try to instantiate a model
        model = registry.get("convnext_tiny_cbam", num_classes=6, pretrained=False)
        print(f"✓ Successfully instantiated ConvNext-Tiny-CBAM")
        
        return True
    except Exception as e:
        print(f"✗ Error with model registry: {e}")
        return False


def check_loss_registry():
    """Check that loss registry works."""
    print("\n" + "="*60)
    print("Checking Loss Registry...")
    print("="*60)
    
    try:
        from core.losses.registry import get_registry
        
        registry = get_registry()
        losses = registry.list_losses()
        
        print(f"✓ Loss registry loaded")
        print(f"  Available losses: {', '.join(losses.keys())}")
        
        # Try to instantiate categorical cross-entropy
        loss_fn = registry.get("categorical_crossentropy", num_classes=6)
        print(f"✓ Successfully instantiated Categorical Cross-Entropy")
        
        return True
    except Exception as e:
        print(f"✗ Error with loss registry: {e}")
        return False


def check_config():
    """Check that configuration files exist and are valid."""
    print("\n" + "="*60)
    print("Checking Configuration Files...")
    print("="*60)
    
    try:
        from hydra import compose, initialize_config_dir
        from omegaconf import OmegaConf
        
        config_dir = Path(__file__).parent.parent / "config"
        
        if not config_dir.exists():
            print(f"✗ Config directory not found: {config_dir}")
            return False
        
        with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
            cfg = compose(config_name="train_config")
        
        print(f"✓ Configuration loaded successfully")
        print(f"  Model: {cfg.model.name}")
        print(f"  Loss: {cfg.loss.type}")
        print(f"  Num classes: {cfg.data.num_classes}")
        print(f"  Batch size: {cfg.data.batch_size}")
        
        return True
    except Exception as e:
        print(f"✗ Error loading configuration: {e}")
        return False


def check_kaggle_credentials():
    """Check if Kaggle credentials are set up."""
    print("\n" + "="*60)
    print("Checking Kaggle Credentials...")
    print("="*60)
    
    import os
    
    kaggle_config = Path.home() / ".kaggle" / "kaggle.json"
    
    if kaggle_config.exists():
        print(f"✓ Kaggle credentials found at {kaggle_config}")
        return True
    elif "KAGGLE_USERNAME" in os.environ and "KAGGLE_KEY" in os.environ:
        print("✓ Kaggle credentials found in environment variables")
        return True
    else:
        print("⚠️  Kaggle credentials not found")
        print("  To download datasets, set up credentials:")
        print("  1. Go to https://www.kaggle.com/settings")
        print("  2. Create new API token")
        print("  3. Place kaggle.json in ~/.kaggle/")
        print("  Or set KAGGLE_USERNAME and KAGGLE_KEY environment variables")
        return False


def main():
    """Run all validation checks."""
    print("\n" + "="*60)
    print("NEU SURFACE DEFECT CLASSIFICATION - SYSTEM VALIDATION")
    print("="*60)
    
    checks = [
        ("Imports", check_imports),
        ("CUDA", check_cuda),
        ("Model Registry", check_model_registry),
        ("Loss Registry", check_loss_registry),
        ("Configuration", check_config),
        ("Kaggle Credentials", check_kaggle_credentials),
    ]
    
    results = {}
    for name, check_fn in checks:
        try:
            results[name] = check_fn()
        except Exception as e:
            print(f"\n✗ Unexpected error in {name}: {e}")
            results[name] = False
    
    # Summary
    print("\n" + "="*60)
    print("VALIDATION SUMMARY")
    print("="*60)
    
    all_passed = all(results.values())
    
    for name, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status:8} {name}")
    
    print("="*60)
    
    if all_passed:
        print("\n✓ System validation passed! Ready to train.")
        print("\nRun: python code/train_neu.py")
        return 0
    else:
        print("\n⚠️  Some checks failed. Please fix the issues above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
