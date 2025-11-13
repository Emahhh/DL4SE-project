# ConvNext-Tiny with CBAM for NEU Surface Defect Detection

Deep learning model for categorical classification of steel surface defects using ConvNext-Tiny backbone enhanced with CBAM (Convolutional Block Attention Module) attention mechanisms.

## 🎯 Features

- **ConvNext-Tiny + CBAM**: Modern CNN with spatial and channel attention at stages 3-4
- **Categorical Classification**: Single-label classification for 6 defect types
- **Kaggle Dataset Integration**: Automated download using kagglehub
- **Modular Architecture**: Registry pattern for easy model/loss swapping
- **Production Ready**: Type hints, logging, checkpointing, early stopping

## 📊 NEU Surface Defect Database

The dataset contains 6 types of typical surface defects on hot-rolled steel strips:
- **Crazing (Cr)**: 300 samples
- **Inclusion (In)**: 300 samples
- **Patches (Pa)**: 300 samples
- **Pitted Surface (PS)**: 300 samples
- **Rolled-in Scale (RS)**: 300 samples
- **Scratches (Sc)**: 300 samples

**Total**: 1,800 grayscale images (200x200 pixels)
**Split**: 240 training + 60 validation per class

## 🚀 Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Validate system
python code/validate_system.py

# Train (dataset auto-downloads from Kaggle)
python code/train.py

# Customize training
python code/train.py data.batch_size=32 training.num_epochs=50
```

## 📁 Project Structure

```
├── code/
│   ├── core/                 # Core modules
│   │   ├── models/          # ConvNext-Tiny + CBAM
│   │   ├── losses/          # Categorical Cross-Entropy
│   │   ├── data/            # NEU Dataset loader
│   │   ├── augmentation/    # Image transforms
│   │   └── training/        # Trainer, callbacks, metrics
│   ├── train.py             # Training entry point
│   └── validate_system.py   # System validation
├── config/
│   ├── train_config.yaml    # Main configuration
│   └── data/
│       └── neu.yaml         # NEU dataset config
└── data/                    # Auto-downloaded dataset
```

## 📊 Model Architecture

- **Backbone**: ConvNext-Tiny (28M parameters, ImageNet pretrained)
- **Attention**: CBAM modules at stages 3-4 (semantic level)
- **Head**: Dropout(0.5) → Linear(num_features → 6)
- **Output**: 6 logits for categorical classification (with softmax via CrossEntropyLoss)

## 🔧 Configuration

All parameters in `config/train_config.yaml`:

```yaml
model:
  name: convnext_tiny_cbam
  num_classes: 6
  cbam_stages: [3, 4]
  
loss:
  type: categorical_crossentropy
  
training:
  num_epochs: 100
  early_stopping_patience: 15
```

Override via command line:
```bash
python code/train.py data.batch_size=32 training.num_epochs=50
```

## 📚 Key Design Decisions

1. **CBAM at stages 3-4 only**: Optimal receptive field for defect features
2. **Categorical Cross-Entropy**: Single-label classification (one defect type per image)
3. **Kaggle Dataset Integration**: Automated download using kagglehub
4. **Registry pattern**: UI-ready architecture for model/loss selection
5. **Simplified augmentation**: Basic transforms suitable for grayscale defect images

## 📈 Expected Performance

Training on NEU dataset (6 balanced defect classes):
- **Per-class accuracy**: ~95%+ (balanced dataset)
- **Overall accuracy**: ~95%+
- **Macro F1**: ~95%+

The balanced nature of the NEU dataset (300 samples per class) makes it ideal for achieving high and consistent performance across all defect types.

## 🛠️ Requirements

- Python 3.8+
- PyTorch 2.0+
- **GPU Support**: 
  - **Apple Silicon (M1/M2/M3)**: MPS backend (automatic, torch >= 1.12)
  - **NVIDIA GPU**: CUDA-capable GPU (4GB+ VRAM recommended)
  - **CPU**: Fallback (slower training)
- Kaggle API credentials (for dataset download)
- See `requirements.txt` for full list

## ⚡ GPU Performance Optimization

### Automatic GPU Detection
The code automatically detects and uses the best available hardware:
1. **NVIDIA CUDA** (if available) - Best for high-end GPUs
2. **Apple MPS** (Metal Performance Shaders) - Optimized for M1/M2/M3 Macs
3. **CPU** (fallback) - Works but slower

### Performance Tips

**For Apple Silicon (M1/M2/M3):**
```bash
# Ensure PyTorch with MPS support
pip install torch torchvision --extra-index-url https://download.pytorch.org/whl/cpu

# Recommended batch size
python code/train.py data.batch_size=32 data.num_workers=4
```

**For NVIDIA GPU:**
```bash
# Install CUDA-enabled PyTorch
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Larger batch size for high-end GPUs
python code/train.py data.batch_size=64 data.num_workers=8
```

**For CPU (no GPU):**
```bash
# Reduce batch size to avoid memory issues
python code/train.py data.batch_size=8 data.num_workers=0
```

### Optimizations Included
- ✅ Automatic device selection (MPS/CUDA/CPU)
- ✅ cuDNN benchmark mode for NVIDIA GPUs
- ✅ Non-blocking GPU transfers
- ✅ Persistent workers for faster data loading
- ✅ Prefetching for pipeline efficiency
- ✅ Optimized gradient clearing (`set_to_none=True`)
- ✅ Pin memory for faster GPU transfers

## 🙏 Acknowledgments

- NEU Surface Defect Database from Kaggle
- ConvNext architecture from Facebook Research
- CBAM attention module from "CBAM: Convolutional Block Attention Module" (Woo et al., 2018)
