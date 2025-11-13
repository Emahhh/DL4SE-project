# NEU Surface Defect Classification - Quick Reference

## 🚀 Getting Started (3 Steps)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set up Kaggle credentials (if not already done)
# Download kaggle.json from https://www.kaggle.com/settings
# Place in ~/.kaggle/kaggle.json

# 3. Train!
python code/train.py
```

---

## 📊 Dataset: NEU Surface Defects

- **6 classes**: crazing, inclusion, patches, pitted_surface, rolled_in_scale, scratches
- **1,800 images**: 300 per class (perfectly balanced)
- **Image size**: 200×200 grayscale
- **Split**: 240 train + 60 validation per class
- **Source**: Kaggle (auto-downloads on first run)

---

## 🎯 Model Architecture

```
Input (200×200×3)
    ↓
ConvNext-Tiny Backbone (ImageNet pretrained)
    ↓
CBAM Attention (stages 3-4)
    ↓
Global Average Pooling
    ↓
Dropout(0.5)
    ↓
Linear → 6 classes
    ↓
Output (6 logits) → CrossEntropyLoss
```

**Parameters**: ~28M total, all trainable

---

## ⚙️ Configuration

### Main Config (`config/train_config.yaml`)

```yaml
model:
  name: convnext_tiny_cbam
  num_classes: 6
  pretrained: true
  cbam_stages: [3, 4]

loss:
  type: categorical_crossentropy

data:
  batch_size: 16
  image_size: [200, 200]
  num_classes: 6

training:
  num_epochs: 100
  early_stopping_patience: 15
  learning_rate: 0.001

optimizer:
  type: adamw
  lr: 0.001
  weight_decay: 0.0001
```

### Override via CLI

```bash
# Change batch size
python code/train_neu.py data.batch_size=32

# Change epochs
python code/train_neu.py training.num_epochs=50

# Multiple overrides
python code/train_neu.py data.batch_size=32 training.num_epochs=50 optimizer.lr=0.0005
```

---

## 📈 Training

### Standard Training
```bash
python code/train.py
```

### With Custom Settings
```bash
# Larger batch size for faster training
python code/train.py data.batch_size=32

# Longer training
python code/train.py training.num_epochs=150

# Lower learning rate
python code/train.py optimizer.lr=0.0005
```

### Monitor Training
- Logs are printed to console
- Results saved to `code/experiments/results/experiment_TIMESTAMP/`
- Includes:
  - `results.json` - Full training history and metrics
  - `model_final.pt` - Trained model weights
  - `checkpoints/` - Best model checkpoints

---

## 🎨 Data Augmentation

Default augmentations (in `config/train_config.yaml`):
```yaml
augmentation:
  horizontal_flip: 0.5
  vertical_flip: 0.3
  rotation_degrees: 10
  brightness: 0.15
  contrast: 0.15
```

Disable augmentation:
```bash
python code/train.py augmentation.horizontal_flip=0.0 augmentation.vertical_flip=0.0
```

---

## 📊 Expected Results

### Balanced Dataset Advantage
- All 6 classes have 300 samples each
- No class imbalance issues
- Should achieve consistent performance across all classes

### Expected Metrics
- **Overall Accuracy**: 95%+
- **Macro F1 Score**: 95%+
- **Per-class F1**: 95%+ for all 6 classes
- **Training Time**: ~20-30 minutes on GPU (100 epochs)

### Per-Class Performance
All classes should perform similarly due to balanced dataset:
- Crazing: ~95% F1
- Inclusion: ~95% F1
- Patches: ~95% F1
- Pitted Surface: ~95% F1
- Rolled-in Scale: ~95% F1
- Scratches: ~95% F1

---

## 🔧 Troubleshooting

### Issue: Kaggle credentials not found
**Solution**: Set up Kaggle API credentials
```bash
# Download kaggle.json from https://www.kaggle.com/settings
mkdir -p ~/.kaggle
cp /path/to/kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

### Issue: CUDA out of memory
**Solution**: Reduce batch size
```bash
python code/train.py data.batch_size=8
```

### Issue: Import errors
**Solution**: Install dependencies
```bash
pip install -r requirements.txt
```

### Issue: Dataset not downloading
**Solution**: Check Kaggle credentials and internet connection
```bash
# Test kagglehub manually
python -c "import kagglehub; print(kagglehub.dataset_download('kaustubhdikshit/neu-surface-defect-database'))"
```

---

## 📁 Project Structure

```
DL4SE-project/
├── code/
│   ├── train_neu.py              # Main training script
│   ├── validate_system_neu.py    # System validation
│   └── core/
│       ├── models/               # ConvNext + CBAM
│       ├── losses/               # Cross-Entropy loss
│       ├── data/                 # NEU dataset loader
│       ├── augmentation/         # Image transforms
│       └── training/             # Trainer + metrics
├── config/
│   ├── train_config.yaml         # Main config
│   └── data/
│       └── neu.yaml              # Dataset config
├── data/                         # Auto-downloaded dataset
└── experiments/
    └── results/                  # Training results
```

---

## 🎓 Model Registry

Available models (via registry pattern):
```python
from core.models.registry import get_registry

registry = get_registry()
models = registry.list_models()  # ['convnext_tiny_cbam', ...]

# Instantiate
model = registry.get('convnext_tiny_cbam', num_classes=6, pretrained=True)
```

Available losses:
```python
from core.losses.registry import get_registry

registry = get_registry()
losses = registry.list_losses()  # ['categorical_crossentropy', 'focal_loss', ...]

# Instantiate
loss_fn = registry.get('categorical_crossentropy', num_classes=6)
```

---

## 💡 Tips

1. **First run**: Dataset download takes ~5-10 minutes
2. **GPU**: 4GB+ VRAM recommended, but can run on CPU
3. **Validation**: Run `python code/validate_system_neu.py` before training
4. **Reproducibility**: Set seed in config for reproducible results
5. **Experimentation**: Use command-line overrides to test different hyperparameters

---

## 📚 Key Files

- **Train**: `code/train.py`
- **Validate**: `code/validate_system.py`
- **Config**: `config/train_config.yaml`
- **Dataset**: `code/core/data/neu_dataset.py`
- **Model**: `code/core/models/backbones.py`
- **Trainer**: `code/core/training/categorical_trainer.py`
- **Metrics**: `code/core/training/categorical_metrics.py`

---

## ✅ Pre-flight Checklist

Before training:
- [ ] Python 3.8+ installed
- [ ] Dependencies installed (`pip install -r requirements.txt`)
- [ ] Kaggle credentials configured
- [ ] System validation passed (`python code/validate_system.py`)
- [ ] CUDA available (optional)

Ready to train:
```bash
python code/train.py
```

---

**Happy Training! 🚀**
