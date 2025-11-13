this is the output so far.
explain what is going on and what the file is doing.
is there any problem? something we should fix?
something we can optimize?
is it going well?
can we estimate how much time is it gonna take?
are we trying different configurations of hyperparameters? or just one?

python code/train.py
2025-11-13 20:16:51,240 - __main__ - INFO - 
======================================================================
2025-11-13 20:16:51,240 - __main__ - INFO - NEU SURFACE DEFECT CLASSIFICATION - TRAINING PIPELINE
2025-11-13 20:16:51,240 - __main__ - INFO - ======================================================================
2025-11-13 20:16:51,240 - __main__ - INFO - 
Configuration:
2025-11-13 20:16:51,242 - __main__ - INFO - model:
  name: convnext_tiny_cbam
  num_classes: 6
  pretrained: true
  cbam_stages:
  - 3
  - 4
loss:
  type: categorical_crossentropy
  reduction: mean
data:
  dataset_id: kaustubhdikshit/neu-surface-defect-database
  img_dir: data/neu/images
  batch_size: 16
  num_workers: 4
  pin_memory: true
  image_size:
  - 200
  - 200
  num_classes: 6
  class_names:
  - crazing
  - inclusion
  - patches
  - pitted_surface
  - rolled_in_scale
  - scratches
  split_strategy: directory
augmentation:
  horizontal_flip: 0.5
  vertical_flip: 0.3
  rotation_degrees: 10
  brightness: 0.15
  contrast: 0.15
training:
  num_epochs: 100
  learning_rate: 0.001
  weight_decay: 0.0001
  warmup_epochs: 5
  early_stopping_patience: 15
  early_stopping_metric: f1_macro
  log_interval: 10
  threshold: 0.5
  freeze_backbone: false
  freeze_early_stages: null
optimizer:
  type: adamw
  lr: 0.001
  weight_decay: 0.0001
  betas:
  - 0.9
  - 0.999
scheduler:
  type: cosine
  warmup_epochs: 5
experiment:
  name: null
  seed: 42
  save_dir: code/experiments/results

2025-11-13 20:16:51,244 - __main__ - INFO - Random seed set to 42
2025-11-13 20:16:51,279 - __main__ - INFO - Using Apple Silicon GPU (MPS)
2025-11-13 20:16:51,279 - __main__ - INFO - Metal Performance Shaders backend enabled
2025-11-13 20:16:51,279 - __main__ - INFO - 
============================================================
2025-11-13 20:16:51,279 - __main__ - INFO - Downloading NEU dataset from Kaggle...
2025-11-13 20:16:51,279 - __main__ - INFO - ============================================================
2025-11-13 20:16:51,501 - __main__ - INFO - Dataset downloaded to: /Users/ema/.cache/kagglehub/datasets/kaustubhdikshit/neu-surface-defect-database/versions/1
2025-11-13 20:16:51,501 - __main__ - INFO - NEU-DET path: /Users/ema/.cache/kagglehub/datasets/kaustubhdikshit/neu-surface-defect-database/versions/1/NEU-DET
2025-11-13 20:16:51,501 - __main__ - INFO - 
============================================================
2025-11-13 20:16:51,501 - __main__ - INFO - Loading Data
2025-11-13 20:16:51,501 - __main__ - INFO - ============================================================
2025-11-13 20:16:51,501 - __main__ - INFO - 
============================================================
2025-11-13 20:16:51,501 - __main__ - INFO - Organizing dataset...
2025-11-13 20:16:51,501 - __main__ - INFO - ============================================================
2025-11-13 20:16:51,502 - __main__ - INFO - Found alternative structure
2025-11-13 20:16:51,502 - __main__ - INFO - Train directory: /Users/ema/.cache/kagglehub/datasets/kaustubhdikshit/neu-surface-defect-database/versions/1/NEU-DET/train/images
2025-11-13 20:16:51,502 - __main__ - INFO - Val directory: /Users/ema/.cache/kagglehub/datasets/kaustubhdikshit/neu-surface-defect-database/versions/1/NEU-DET/validation/images
2025-11-13 20:16:51,503 - core.augmentation.pipelines - INFO - Building augmentation pipeline...
2025-11-13 20:16:51,503 - core.augmentation.pipelines - INFO - Built augmentation pipeline with 7 transforms
2025-11-13 20:16:51,511 - core.data.neu_dataset - WARNING - Class directory not found: /Users/ema/.cache/kagglehub/datasets/kaustubhdikshit/neu-surface-defect-database/versions/1/NEU-DET/train/images/rolled_in_scale
2025-11-13 20:16:51,512 - core.data.neu_dataset - INFO - Loaded 1200 samples from 6 classes
2025-11-13 20:16:51,512 - core.data.neu_dataset - INFO - Class distribution:
2025-11-13 20:16:51,513 - core.data.neu_dataset - INFO -   crazing: 240 samples
2025-11-13 20:16:51,513 - core.data.neu_dataset - INFO -   inclusion: 240 samples
2025-11-13 20:16:51,513 - core.data.neu_dataset - INFO -   patches: 240 samples
2025-11-13 20:16:51,513 - core.data.neu_dataset - INFO -   pitted_surface: 240 samples
2025-11-13 20:16:51,513 - core.data.neu_dataset - INFO -   rolled_in_scale: 0 samples
2025-11-13 20:16:51,513 - core.data.neu_dataset - INFO -   scratches: 240 samples
2025-11-13 20:16:51,515 - core.data.neu_dataset - WARNING - Class directory not found: /Users/ema/.cache/kagglehub/datasets/kaustubhdikshit/neu-surface-defect-database/versions/1/NEU-DET/validation/images/rolled_in_scale
2025-11-13 20:16:51,515 - core.data.neu_dataset - INFO - Loaded 300 samples from 6 classes
2025-11-13 20:16:51,515 - core.data.neu_dataset - INFO - Class distribution:
2025-11-13 20:16:51,515 - core.data.neu_dataset - INFO -   crazing: 60 samples
2025-11-13 20:16:51,515 - core.data.neu_dataset - INFO -   inclusion: 60 samples
2025-11-13 20:16:51,515 - core.data.neu_dataset - INFO -   patches: 60 samples
2025-11-13 20:16:51,515 - core.data.neu_dataset - INFO -   pitted_surface: 60 samples
2025-11-13 20:16:51,515 - core.data.neu_dataset - INFO -   rolled_in_scale: 0 samples
2025-11-13 20:16:51,515 - core.data.neu_dataset - INFO -   scratches: 60 samples
2025-11-13 20:16:51,515 - __main__ - INFO - Train set: 1200 samples
2025-11-13 20:16:51,515 - __main__ - INFO - Val set: 300 samples
2025-11-13 20:16:51,515 - __main__ - INFO - Test set: 300 samples
2025-11-13 20:16:51,516 - core.data.loaders - INFO - Created DataLoaders: train=75 batches, val=19 batches, test=19 batches
2025-11-13 20:16:51,516 - core.data.loaders - INFO - DataLoader settings: batch_size=16, num_workers=4, pin_memory=True, persistent_workers=True
2025-11-13 20:16:51,516 - __main__ - INFO - 
============================================================
2025-11-13 20:16:51,516 - __main__ - INFO - Building Model
2025-11-13 20:16:51,516 - __main__ - INFO - ============================================================
2025-11-13 20:16:51,516 - core.models.registry - INFO - Registered model: convnext_tiny_cbam
2025-11-13 20:16:51,516 - __main__ - INFO - Model: convnext_tiny_cbam
2025-11-13 20:16:51,516 - __main__ - INFO - Available models: ['convnext_tiny_cbam']
2025-11-13 20:16:51,957 - core.models.registry - INFO - Instantiated model: convnext_tiny_cbam with kwargs: {'num_classes': 6, 'pretrained': True, 'cbam_stages': [3, 4]}
2025-11-13 20:16:51,958 - __main__ - INFO - Total parameters: 28,616,978
2025-11-13 20:16:51,958 - __main__ - INFO - Trainable parameters: 28,616,978
2025-11-13 20:16:51,958 - __main__ - INFO - 
============================================================
2025-11-13 20:16:51,958 - __main__ - INFO - Building Loss Function
2025-11-13 20:16:51,958 - __main__ - INFO - ============================================================
2025-11-13 20:16:51,958 - core.losses.registry - INFO - Registered loss function: categorical_crossentropy
2025-11-13 20:16:51,958 - __main__ - INFO - Loss: categorical_crossentropy
2025-11-13 20:16:51,958 - __main__ - INFO - Available losses: ['categorical_crossentropy']
2025-11-13 20:16:51,958 - core.losses.categorical_loss - INFO - Initialized CategoricalCrossEntropyLoss: num_classes=6, reduction=mean, label_smoothing=0.0
2025-11-13 20:16:51,958 - core.losses.registry - INFO - Instantiated loss: categorical_crossentropy
2025-11-13 20:16:51,958 - __main__ - INFO - Loss configuration: CategoricalCrossEntropyLoss(reduction=mean, label_smoothing=0.0, num_classes=6)
2025-11-13 20:16:51,958 - __main__ - INFO - 
============================================================
2025-11-13 20:16:51,958 - __main__ - INFO - Building Optimizer
2025-11-13 20:16:51,958 - __main__ - INFO - ============================================================
2025-11-13 20:16:51,959 - __main__ - INFO - Optimizer: adamw
2025-11-13 20:16:51,959 - __main__ - INFO - Learning rate: 0.001
2025-11-13 20:16:51,959 - __main__ - INFO - Weight decay: 0.0001
2025-11-13 20:16:51,959 - __main__ - INFO - 
============================================================
2025-11-13 20:16:51,959 - __main__ - INFO - Initializing Trainer
2025-11-13 20:16:51,959 - __main__ - INFO - ============================================================
2025-11-13 20:16:52,022 - core.training.categorical_trainer - INFO - Using MPS backend for Apple Silicon GPU
2025-11-13 20:16:52,022 - core.training.categorical_trainer - INFO - Trainer initialized. Experiment: experiment_20251113_201651
2025-11-13 20:16:52,022 - core.training.categorical_trainer - INFO - Model: ConvNextTinyCBAM
2025-11-13 20:16:52,022 - core.training.categorical_trainer - INFO - Loss: CategoricalCrossEntropyLoss
2025-11-13 20:16:52,022 - core.training.categorical_trainer - INFO - Device: mps
2025-11-13 20:16:52,022 - core.training.categorical_trainer - INFO - Starting training for 100 epochs...
2025-11-13 20:16:52,022 - core.training.categorical_trainer - INFO - Warmup: 5, Early stopping patience: 15
2025-11-13 20:16:52,022 - core.training.categorical_trainer - INFO - 
============================================================
2025-11-13 20:16:52,022 - core.training.categorical_trainer - INFO - Epoch 1/100
2025-11-13 20:16:52,022 - core.training.categorical_trainer - INFO - ============================================================
/Users/ema/projects/DL4SE-project/venv/lib/python3.11/site-packages/torch/utils/data/dataloader.py:692: UserWarning: 'pin_memory' argument is set as true but not supported on MPS now, device pinned memory won't be used.
  warnings.warn(warn_msg)
2025-11-13 20:17:54,666 - core.training.categorical_trainer - INFO - Train Loss: 0.6898
2025-11-13 20:18:01,503 - core.training.categorical_trainer - INFO - Val Loss: 0.0501
2025-11-13 20:18:01,504 - core.training.categorical_trainer - INFO - Val Accuracy: 0.9867, F1 (macro): 0.9867
2025-11-13 20:18:01,504 - core.training.categorical_trainer - INFO - 
===============================================================================================
2025-11-13 20:18:01,504 - core.training.categorical_trainer - INFO - PER-CLASS METRICS (Categorical Classification)
2025-11-13 20:18:01,504 - core.training.categorical_trainer - INFO - ===============================================================================================
2025-11-13 20:18:01,504 - core.training.categorical_trainer - INFO - Class                 Precision     Recall         F1    Support     TP     FP     FN
2025-11-13 20:18:01,504 - core.training.categorical_trainer - INFO - -----------------------------------------------------------------------------------------------
2025-11-13 20:18:01,504 - core.training.categorical_trainer - INFO - crazing                  1.0000     1.0000     1.0000         60     60      0      0
2025-11-13 20:18:01,504 - core.training.categorical_trainer - INFO - inclusion                0.9375     1.0000     0.9677         60     60      4      0
2025-11-13 20:18:01,504 - core.training.categorical_trainer - INFO - patches                  1.0000     1.0000     1.0000         60     60      0      0
2025-11-13 20:18:01,504 - core.training.categorical_trainer - INFO - pitted_surface           1.0000     1.0000     1.0000         60     60      0      0
2025-11-13 20:18:01,504 - core.training.categorical_trainer - INFO - rolled_in_scale          0.0000     0.0000     0.0000          0      0      0      0
2025-11-13 20:18:01,504 - core.training.categorical_trainer - INFO - scratches                1.0000     0.9333     0.9655         60     56      0      4
2025-11-13 20:18:01,504 - core.training.categorical_trainer - INFO - -----------------------------------------------------------------------------------------------
2025-11-13 20:18:01,504 - core.training.categorical_trainer - INFO - MACRO AVG                0.9875     0.9867     0.9867
2025-11-13 20:18:01,504 - core.training.categorical_trainer - INFO - WEIGHTED AVG             0.9875     0.9867     0.9867
2025-11-13 20:18:01,504 - core.training.categorical_trainer - INFO - ACCURACY                 0.9867
2025-11-13 20:18:01,504 - core.training.categorical_trainer - INFO - ===============================================================================================

2025-11-13 20:18:01,504 - core.training.categorical_trainer - INFO - 
Epoch 1 Summary: Train Loss: 0.6898, Val Loss: 0.0501, Val Accuracy: 0.9867, F1 (macro): 0.9867
2025-11-13 20:18:01,761 - core.training.callbacks - INFO - Saved checkpoint: /Users/ema/projects/DL4SE-project/code/experiments/results/experiment_20251113_201651/checkpoints/best_model_epoch1_val_f1_macro_0.9867.pt
2025-11-13 20:18:01,761 - core.training.callbacks - INFO - Epoch 1: val_f1_macro improved to 0.9867
2025-11-13 20:18:01,761 - core.training.categorical_trainer - INFO - 
============================================================
2025-11-13 20:18:01,761 - core.training.categorical_trainer - INFO - Epoch 2/100
2025-11-13 20:18:01,761 - core.training.categorical_trainer - INFO - ============================================================
2025-11-13 20:18:54,519 - core.training.categorical_trainer - INFO - Train Loss: 0.1844
2025-11-13 20:18:57,120 - core.training.categorical_trainer - INFO - Val Loss: 0.0417
2025-11-13 20:18:57,120 - core.training.categorical_trainer - INFO - Val Accuracy: 0.9767, F1 (macro): 0.9767
2025-11-13 20:18:57,120 - core.training.categorical_trainer - INFO - 
===============================================================================================
2025-11-13 20:18:57,120 - core.training.categorical_trainer - INFO - PER-CLASS METRICS (Categorical Classification)
2025-11-13 20:18:57,120 - core.training.categorical_trainer - INFO - ===============================================================================================
2025-11-13 20:18:57,120 - core.training.categorical_trainer - INFO - Class                 Precision     Recall         F1    Support     TP     FP     FN
2025-11-13 20:18:57,120 - core.training.categorical_trainer - INFO - -----------------------------------------------------------------------------------------------
2025-11-13 20:18:57,120 - core.training.categorical_trainer - INFO - crazing                  1.0000     0.9833     0.9916         60     59      0      1
2025-11-13 20:18:57,120 - core.training.categorical_trainer - INFO - inclusion                0.9500     0.9500     0.9500         60     57      3      3
2025-11-13 20:18:57,120 - core.training.categorical_trainer - INFO - patches                  1.0000     1.0000     1.0000         60     60      0      0
2025-11-13 20:18:57,120 - core.training.categorical_trainer - INFO - pitted_surface           0.9344     0.9500     0.9421         60     57      4      3
2025-11-13 20:18:57,120 - core.training.categorical_trainer - INFO - rolled_in_scale          0.0000     0.0000     0.0000          0      0      0      0
2025-11-13 20:18:57,120 - core.training.categorical_trainer - INFO - scratches                1.0000     1.0000     1.0000         60     60      0      0
2025-11-13 20:18:57,120 - core.training.categorical_trainer - INFO - -----------------------------------------------------------------------------------------------
2025-11-13 20:18:57,120 - core.training.categorical_trainer - INFO - MACRO AVG                0.9769     0.9767     0.9767
2025-11-13 20:18:57,120 - core.training.categorical_trainer - INFO - WEIGHTED AVG             0.9769     0.9767     0.9767
2025-11-13 20:18:57,121 - core.training.categorical_trainer - INFO - ACCURACY                 0.9767
2025-11-13 20:18:57,121 - core.training.categorical_trainer - INFO - ===============================================================================================

2025-11-13 20:18:57,121 - core.training.categorical_trainer - INFO - 
Epoch 2 Summary: Train Loss: 0.1844, Val Loss: 0.0417, Val Accuracy: 0.9767, F1 (macro): 0.9767
2025-11-13 20:18:57,121 - core.training.callbacks - INFO - Epoch 2: No improvement (0.9767). Patience: 1/15
2025-11-13 20:18:57,121 - core.training.categorical_trainer - INFO - 
============================================================
2025-11-13 20:18:57,121 - core.training.categorical_trainer - INFO - Epoch 3/100
2025-11-13 20:18:57,121 - core.training.categorical_trainer - INFO - ============================================================
2025-11-13 20:19:55,308 - core.training.categorical_trainer - INFO - Train Loss: 0.1278
2025-11-13 20:19:59,000 - core.training.categorical_trainer - INFO - Val Loss: 0.0228
2025-11-13 20:19:59,000 - core.training.categorical_trainer - INFO - Val Accuracy: 1.0000, F1 (macro): 1.0000
2025-11-13 20:19:59,000 - core.training.categorical_trainer - INFO - 
===============================================================================================
2025-11-13 20:19:59,000 - core.training.categorical_trainer - INFO - PER-CLASS METRICS (Categorical Classification)
2025-11-13 20:19:59,000 - core.training.categorical_trainer - INFO - ===============================================================================================
2025-11-13 20:19:59,000 - core.training.categorical_trainer - INFO - Class                 Precision     Recall         F1    Support     TP     FP     FN
2025-11-13 20:19:59,000 - core.training.categorical_trainer - INFO - -----------------------------------------------------------------------------------------------
2025-11-13 20:19:59,000 - core.training.categorical_trainer - INFO - crazing                  1.0000     1.0000     1.0000         60     60      0      0
2025-11-13 20:19:59,000 - core.training.categorical_trainer - INFO - inclusion                1.0000     1.0000     1.0000         60     60      0      0
2025-11-13 20:19:59,000 - core.training.categorical_trainer - INFO - patches                  1.0000     1.0000     1.0000         60     60      0      0
2025-11-13 20:19:59,000 - core.training.categorical_trainer - INFO - pitted_surface           1.0000     1.0000     1.0000         60     60      0      0
2025-11-13 20:19:59,001 - core.training.categorical_trainer - INFO - rolled_in_scale          0.0000     0.0000     0.0000          0      0      0      0
2025-11-13 20:19:59,001 - core.training.categorical_trainer - INFO - scratches                1.0000     1.0000     1.0000         60     60      0      0
2025-11-13 20:19:59,001 - core.training.categorical_trainer - INFO - -----------------------------------------------------------------------------------------------
2025-11-13 20:19:59,001 - core.training.categorical_trainer - INFO - MACRO AVG                1.0000     1.0000     1.0000
2025-11-13 20:19:59,001 - core.training.categorical_trainer - INFO - WEIGHTED AVG             1.0000     1.0000     1.0000
2025-11-13 20:19:59,010 - core.training.categorical_trainer - INFO - ACCURACY                 1.0000
2025-11-13 20:19:59,010 - core.training.categorical_trainer - INFO - ===============================================================================================

2025-11-13 20:19:59,011 - core.training.categorical_trainer - INFO - 
Epoch 3 Summary: Train Loss: 0.1278, Val Loss: 0.0228, Val Accuracy: 1.0000, F1 (macro): 1.0000
2025-11-13 20:20:01,219 - core.training.callbacks - INFO - Saved checkpoint: /Users/ema/projects/DL4SE-project/code/experiments/results/experiment_20251113_201651/checkpoints/best_model_epoch3_val_f1_macro_1.0000.pt
2025-11-13 20:20:01,219 - core.training.callbacks - INFO - Epoch 3: val_f1_macro improved to 1.0000
2025-11-13 20:20:01,244 - core.training.categorical_trainer - INFO - 
============================================================
2025-11-13 20:20:01,244 - core.training.categorical_trainer - INFO - Epoch 4/100
2025-11-13 20:20:01,244 - core.training.categorical_trainer - INFO - ============================================================
2025-11-13 20:21:02,614 - core.training.categorical_trainer - INFO - Train Loss: 0.4826
2025-11-13 20:21:06,331 - core.training.categorical_trainer - INFO - Val Loss: 0.2500
2025-11-13 20:21:06,331 - core.training.categorical_trainer - INFO - Val Accuracy: 0.9000, F1 (macro): 0.9000
2025-11-13 20:21:06,331 - core.training.categorical_trainer - INFO - 
===============================================================================================
2025-11-13 20:21:06,331 - core.training.categorical_trainer - INFO - PER-CLASS METRICS (Categorical Classification)
2025-11-13 20:21:06,331 - core.training.categorical_trainer - INFO - ===============================================================================================
2025-11-13 20:21:06,331 - core.training.categorical_trainer - INFO - Class                 Precision     Recall         F1    Support     TP     FP     FN
2025-11-13 20:21:06,331 - core.training.categorical_trainer - INFO - -----------------------------------------------------------------------------------------------
2025-11-13 20:21:06,331 - core.training.categorical_trainer - INFO - crazing                  0.9524     1.0000     0.9756         60     60      3      0
2025-11-13 20:21:06,331 - core.training.categorical_trainer - INFO - inclusion                0.7833     0.7833     0.7833         60     47     13     13
2025-11-13 20:21:06,331 - core.training.categorical_trainer - INFO - patches                  1.0000     0.9500     0.9744         60     57      0      3
2025-11-13 20:21:06,331 - core.training.categorical_trainer - INFO - pitted_surface           0.7667     0.7667     0.7667         60     46     14     14
2025-11-13 20:21:06,331 - core.training.categorical_trainer - INFO - rolled_in_scale          0.0000     0.0000     0.0000          0      0      0      0
2025-11-13 20:21:06,331 - core.training.categorical_trainer - INFO - scratches                1.0000     1.0000     1.0000         60     60      0      0
2025-11-13 20:21:06,331 - core.training.categorical_trainer - INFO - -----------------------------------------------------------------------------------------------
2025-11-13 20:21:06,331 - core.training.categorical_trainer - INFO - MACRO AVG                0.9005     0.9000     0.9000
2025-11-13 20:21:06,331 - core.training.categorical_trainer - INFO - WEIGHTED AVG             0.9005     0.9000     0.9000
2025-11-13 20:21:06,331 - core.training.categorical_trainer - INFO - ACCURACY                 0.9000
2025-11-13 20:21:06,331 - core.training.categorical_trainer - INFO - ===============================================================================================

2025-11-13 20:21:06,331 - core.training.categorical_trainer - INFO - 
Epoch 4 Summary: Train Loss: 0.4826, Val Loss: 0.2500, Val Accuracy: 0.9000, F1 (macro): 0.9000
2025-11-13 20:21:06,331 - core.training.callbacks - INFO - Epoch 4: No improvement (0.9000). Patience: 1/15
2025-11-13 20:21:06,333 - core.training.categorical_trainer - INFO - 
============================================================
2025-11-13 20:21:06,333 - core.training.categorical_trainer - INFO - Epoch 5/100
2025-11-13 20:21:06,333 - core.training.categorical_trainer - INFO - ============================================================
2025-11-13 20:22:19,880 - core.training.categorical_trainer - INFO - Train Loss: 0.4551
2025-11-13 20:22:24,692 - core.training.categorical_trainer - INFO - Val Loss: 0.5004
2025-11-13 20:22:24,692 - core.training.categorical_trainer - INFO - Val Accuracy: 0.8400, F1 (macro): 0.8353
2025-11-13 20:22:24,692 - core.training.categorical_trainer - INFO - 
===============================================================================================
2025-11-13 20:22:24,692 - core.training.categorical_trainer - INFO - PER-CLASS METRICS (Categorical Classification)
2025-11-13 20:22:24,692 - core.training.categorical_trainer - INFO - ===============================================================================================
2025-11-13 20:22:24,692 - core.training.categorical_trainer - INFO - Class                 Precision     Recall         F1    Support     TP     FP     FN
2025-11-13 20:22:24,692 - core.training.categorical_trainer - INFO - -----------------------------------------------------------------------------------------------
2025-11-13 20:22:24,692 - core.training.categorical_trainer - INFO - crazing                  1.0000     0.9833     0.9916         60     59      0      1
2025-11-13 20:22:24,693 - core.training.categorical_trainer - INFO - inclusion                0.7805     0.5333     0.6337         60     32      9     28
2025-11-13 20:22:24,693 - core.training.categorical_trainer - INFO - patches                  0.8169     0.9667     0.8855         60     58     13      2
2025-11-13 20:22:24,693 - core.training.categorical_trainer - INFO - pitted_surface           0.6377     0.7333     0.6822         60     44     25     16
2025-11-13 20:22:24,693 - core.training.categorical_trainer - INFO - rolled_in_scale          0.0000     0.0000     0.0000          0      0      0      0
2025-11-13 20:22:24,693 - core.training.categorical_trainer - INFO - scratches                0.9833     0.9833     0.9833         60     59      1      1
2025-11-13 20:22:24,693 - core.training.categorical_trainer - INFO - -----------------------------------------------------------------------------------------------
2025-11-13 20:22:24,693 - core.training.categorical_trainer - INFO - MACRO AVG                0.8437     0.8400     0.8353
2025-11-13 20:22:24,693 - core.training.categorical_trainer - INFO - WEIGHTED AVG             0.8437     0.8400     0.8353
2025-11-13 20:22:24,693 - core.training.categorical_trainer - INFO - ACCURACY                 0.8400
2025-11-13 20:22:24,693 - core.training.categorical_trainer - INFO - ===============================================================================================

2025-11-13 20:22:24,693 - core.training.categorical_trainer - INFO - 
Epoch 5 Summary: Train Loss: 0.4551, Val Loss: 0.5004, Val Accuracy: 0.8400, F1 (macro): 0.8353
2025-11-13 20:22:24,693 - core.training.callbacks - INFO - Epoch 5: No improvement (0.8353). Patience: 2/15
2025-11-13 20:22:24,694 - core.training.categorical_trainer - INFO - 
============================================================
2025-11-13 20:22:24,694 - core.training.categorical_trainer - INFO - Epoch 6/100
2025-11-13 20:22:24,694 - core.training.categorical_trainer - INFO - ============================================================

