# Migration from Severstal to NEU Surface Defect Dataset

## Summary of Changes

This project has been successfully migrated from the Severstal Steel Defect Detection dataset to the NEU Surface Defect Database. The migration involved changing from **multi-label classification** (multiple defects per image) to **categorical classification** (single defect per image), along with substantial code simplification.

---

## 🔄 Key Changes

### 1. **Dataset Change**
- **From**: Severstal Steel Defect Dataset (4 defect classes, multi-label, 256×1600 images)
- **To**: NEU Surface Defect Database (6 defect classes, single-label, 200×200 grayscale images)

### 2. **Classification Type**
- **From**: Multi-label classification (image can have multiple defect types)
- **To**: Categorical classification (each image has exactly one defect type)

### 3. **Dataset Structure**
- **From**: JSON annotations with bounding boxes
- **To**: Directory-based structure (each class in separate folder)

### 4. **Classes**
- **From**: 4 classes (defect_1, defect_2, defect_3, defect_4) + no_defect
- **To**: 6 balanced classes (crazing, inclusion, patches, pitted_surface, rolled_in_scale, scratches)

---

## 📦 New Files Created

### Core Components
1. **`code/core/data/neu_dataset.py`**
   - Simple directory-based dataset loader for NEU
   - Handles grayscale images converted to 3-channel for pretrained models
   - Categorical labels (single class index per image)

2. **`code/core/losses/categorical_loss.py`**
   - Categorical Cross-Entropy loss wrapper
   - Compatible with the loss registry pattern

3. **`code/core/training/categorical_metrics.py`**
   - Metrics for single-label classification
   - Accuracy, precision, recall, F1 (macro and weighted)
   - Per-class confusion matrix statistics

4. **`code/core/training/categorical_trainer.py`**
   - Simplified trainer for categorical classification
   - Removed multi-label specific code (threshold optimization, sigmoid, etc.)
   - Uses argmax for predictions instead of threshold-based binary classification

### Entry Points
5. **`code/train.py`**
   - Main training script with kagglehub integration
   - Automatic dataset download from Kaggle
   - Organizes dataset into train/val splits
   - Uses CategoricalTrainer

6. **`code/validate_system.py`**
   - System validation for NEU setup
   - Checks Kaggle credentials
   - Validates model/loss registries for categorical classification

### Configuration
7. **`config/data/neu.yaml`**
   - NEU dataset configuration
   - 6 classes, 200×200 images
   - Simplified augmentation settings

---

## 🗑️ Code Removed/Simplified

### Removed Files (Severstal-specific)
- `code/core/data/dataset.py` - Complex annotation-based loader (replaced by simple directory loader)
- `code/core/data/splitting.py` - Stratified splitting for imbalanced data (not needed, dataset pre-split)
- `code/core/data/upsampling.py` - Upsampling for imbalanced classes (not needed, balanced dataset)
- `code/core/augmentation/cutmix.py` - CutMix augmentation (Severstal-specific)
- `code/core/augmentation/defect_blackout.py` - Defect masking augmentation (Severstal-specific)

### Simplified Components
- **Augmentation Pipeline**: Removed complex defect-specific augmentations, kept basic transforms
- **Loss Function**: Changed from Focal Loss (for imbalanced multi-label) to Cross-Entropy (for balanced categorical)
- **Metrics**: Simplified from multi-label metrics to standard classification metrics
- **Trainer**: Removed threshold optimization, multi-label specific code

---

## 🔧 Modified Files

### Configuration Files
1. **`config/config.yaml`**
   - Changed project name from "severstal_steel_defect_classification" to "neu_surface_defect_classification"
   - Updated data config reference from "severstal" to "neu"

2. **`config/train_config.yaml`**
   - Changed `num_classes: 5` → `num_classes: 6`
   - Changed `loss.type: focal_loss` → `loss.type: categorical_crossentropy`
   - Removed focal loss parameters (alpha, gamma, etc.)
   - Updated class_names to NEU defect types
   - Changed image_size from [256, 1600] to [200, 200]
   - Simplified augmentation config

### Core Modules
3. **`code/core/data/__init__.py`**
   - Removed SeverstalFullImageDataset, StratifiedSplitter
   - Added NEUDataset

4. **`code/core/models/backbones.py`**
   - Updated docstring to support both multi-label and categorical
   - Model architecture unchanged (still outputs raw logits)

5. **`code/core/losses/registry.py`**
   - Added categorical_crossentropy to registry

6. **`code/core/augmentation/pipelines.py`**
   - Added support for simple augmentation parameters (rotation_degrees, brightness, contrast)

### Documentation
7. **`README.md`**
   - Updated for NEU dataset
   - Changed quick start commands
   - Updated expected performance metrics
   - Removed Severstal-specific documentation references

8. **`requirements.txt`**
   - Added kagglehub for dataset downloading

---

## 🚀 How to Use

### Quick Start
```bash
# Install dependencies
pip install -r requirements.txt

# Validate system
python code/validate_system.py

# Train model (dataset downloads automatically)
python code/train.py
```

### Custom Training
```bash
# Modify hyperparameters via command line
python code/train.py data.batch_size=32 training.num_epochs=50

# Use different model
python code/train.py model.name=convnext_tiny_cbam model.num_classes=6
```

---

## 📊 Model Details

### Architecture
- **Backbone**: ConvNext-Tiny (28M parameters, ImageNet pretrained)
- **Attention**: CBAM at stages 3-4
- **Output**: 6 logits (no softmax, applied by CrossEntropyLoss)

### Training Configuration
- **Loss**: Categorical Cross-Entropy
- **Optimizer**: AdamW
- **Learning Rate**: 0.001 with cosine annealing
- **Batch Size**: 16
- **Image Size**: 200×200
- **Augmentation**: Horizontal/vertical flip, rotation, brightness/contrast

### Expected Performance
- **Accuracy**: ~95%+ (balanced dataset)
- **Macro F1**: ~95%+
- **Per-class F1**: ~95%+ for all 6 classes

---

## 🔍 Key Differences: Multi-label vs Categorical

| Aspect | Severstal (Multi-label) | NEU (Categorical) |
|--------|------------------------|-------------------|
| **Labels per Image** | Multiple (0-4 defects) | Single (1 defect) |
| **Output Activation** | Sigmoid per class | Softmax over classes |
| **Loss Function** | Focal Loss / BCE | Cross-Entropy |
| **Prediction** | Threshold-based (>0.5) | Argmax |
| **Metrics** | Per-class F1, Hamming loss | Accuracy, Macro F1 |
| **Class Balance** | Highly imbalanced | Perfectly balanced |
| **Special Handling** | Class weights, threshold optimization | None needed |

---

## ✅ Validation Checklist

Before training, ensure:
- [ ] Python 3.8+ installed
- [ ] PyTorch 2.0+ installed
- [ ] CUDA available (optional, but recommended)
- [ ] Kaggle credentials configured (~/.kaggle/kaggle.json)
- [ ] All dependencies installed (`pip install -r requirements.txt`)
- [ ] System validation passes (`python code/validate_system.py`)

---

## 📝 Notes

1. **Kaggle Credentials**: Required for automatic dataset download. Set up at https://www.kaggle.com/settings
2. **Dataset Download**: First run will download ~300MB dataset from Kaggle
3. **GPU Memory**: 4GB+ VRAM recommended, but can run on CPU
4. **Grayscale Images**: NEU images are grayscale, converted to 3-channel for pretrained models

---

## 🎯 Next Steps

1. Run system validation to ensure everything is set up correctly
2. Start training with default configuration
3. Monitor training metrics and adjust hyperparameters if needed
4. Experiment with different augmentation strategies
5. Try different model architectures (registry supports easy swapping)

---

**Migration completed successfully!** The codebase is now simpler, cleaner, and ready for NEU surface defect classification.
