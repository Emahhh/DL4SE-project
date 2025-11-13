"""
Metric computation for categorical (single-label) classification.
"""

import numpy as np
import torch
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    accuracy_score, confusion_matrix, classification_report
)
from typing import Dict
import logging

logger = logging.getLogger(__name__)


def compute_categorical_metrics(
    predictions: np.ndarray,
    targets: np.ndarray,
    class_names: list = None
) -> Dict:
    """
    Compute categorical (single-label) classification metrics.
    
    Args:
        predictions: Predicted class indices (shape: N) or probabilities (N x C)
        targets: True class indices (shape: N)
        class_names: Optional names for classes
    
    Returns:
        Dictionary with metrics
    """
    
    # Convert probabilities to class predictions if needed
    if predictions.ndim == 2:
        # Probabilities or logits - take argmax
        predictions = np.argmax(predictions, axis=1)
    
    # Ensure integer format
    predictions = predictions.astype(int)
    targets = targets.astype(int)
    
    n_classes = len(class_names) if class_names else max(targets.max(), predictions.max()) + 1
    
    # Overall metrics
    accuracy = accuracy_score(targets, predictions)
    
    # Macro-average (unweighted mean of per-class metrics)
    precision_macro = precision_score(targets, predictions, average='macro', zero_division=0)
    recall_macro = recall_score(targets, predictions, average='macro', zero_division=0)
    f1_macro = f1_score(targets, predictions, average='macro', zero_division=0)
    
    # Weighted-average (weighted by support)
    precision_weighted = precision_score(targets, predictions, average='weighted', zero_division=0)
    recall_weighted = recall_score(targets, predictions, average='weighted', zero_division=0)
    f1_weighted = f1_score(targets, predictions, average='weighted', zero_division=0)
    
    # Confusion matrix
    cm = confusion_matrix(targets, predictions, labels=list(range(n_classes)))
    
    # Per-class metrics
    per_class_metrics = {}
    precision_per_class = precision_score(targets, predictions, average=None, zero_division=0, labels=list(range(n_classes)))
    recall_per_class = recall_score(targets, predictions, average=None, zero_division=0, labels=list(range(n_classes)))
    f1_per_class = f1_score(targets, predictions, average=None, zero_division=0, labels=list(range(n_classes)))
    
    for c in range(n_classes):
        class_name = class_names[c] if class_names else f"class_{c}"
        
        # Extract from confusion matrix
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        tn = cm.sum() - tp - fp - fn
        support = cm[c, :].sum()
        
        per_class_metrics[f"{class_name}_precision"] = float(precision_per_class[c])
        per_class_metrics[f"{class_name}_recall"] = float(recall_per_class[c])
        per_class_metrics[f"{class_name}_f1"] = float(f1_per_class[c])
        per_class_metrics[f"{class_name}_tp"] = int(tp)
        per_class_metrics[f"{class_name}_fp"] = int(fp)
        per_class_metrics[f"{class_name}_tn"] = int(tn)
        per_class_metrics[f"{class_name}_fn"] = int(fn)
        per_class_metrics[f"{class_name}_support"] = int(support)
    
    metrics = {
        "accuracy": accuracy,
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "f1_macro": f1_macro,
        "precision_weighted": precision_weighted,
        "recall_weighted": recall_weighted,
        "f1_weighted": f1_weighted,
        **per_class_metrics
    }
    
    return metrics


def get_predictions_from_logits(
    logits: torch.Tensor
) -> np.ndarray:
    """
    Convert logits to class predictions for categorical classification.
    
    Args:
        logits: Tensor of shape (N, C)
    
    Returns:
        Class predictions array (N,)
    """
    # Take argmax to get predicted class
    predictions = torch.argmax(logits, dim=1).detach().cpu().numpy()
    return predictions


def log_per_class_metrics(metrics: Dict, class_names: list, logger_obj=None):
    """
    Pretty print per-class metrics for categorical classification.
    
    Args:
        metrics: Dictionary with metrics
        class_names: List of class names
        logger_obj: Logger to use (defaults to module logger)
    """
    if logger_obj is None:
        logger_obj = logger
    
    logger_obj.info("\n" + "="*95)
    logger_obj.info("PER-CLASS METRICS (Categorical Classification)")
    logger_obj.info("="*95)
    
    # Header
    logger_obj.info(
        f"{'Class':<20} {'Precision':>10} {'Recall':>10} {'F1':>10} "
        f"{'Support':>10} {'TP':>6} {'FP':>6} {'FN':>6}"
    )
    logger_obj.info("-"*95)
    
    for class_name in class_names:
        precision = metrics.get(f"{class_name}_precision", 0)
        recall = metrics.get(f"{class_name}_recall", 0)
        f1 = metrics.get(f"{class_name}_f1", 0)
        support = metrics.get(f"{class_name}_support", 0)
        tp = metrics.get(f"{class_name}_tp", 0)
        fp = metrics.get(f"{class_name}_fp", 0)
        fn = metrics.get(f"{class_name}_fn", 0)
        
        logger_obj.info(
            f"{class_name:<20} {precision:>10.4f} {recall:>10.4f} {f1:>10.4f} "
            f"{support:>10} {tp:>6} {fp:>6} {fn:>6}"
        )
    
    logger_obj.info("-"*95)
    logger_obj.info(
        f"{'MACRO AVG':<20} {metrics['precision_macro']:>10.4f} "
        f"{metrics['recall_macro']:>10.4f} {metrics['f1_macro']:>10.4f}"
    )
    logger_obj.info(
        f"{'WEIGHTED AVG':<20} {metrics['precision_weighted']:>10.4f} "
        f"{metrics['recall_weighted']:>10.4f} {metrics['f1_weighted']:>10.4f}"
    )
    logger_obj.info(f"{'ACCURACY':<20} {metrics['accuracy']:>10.4f}")
    logger_obj.info("="*95 + "\n")


if __name__ == "__main__":
    # Test metrics
    n_samples = 100
    n_classes = 6
    
    # Random predictions and targets
    predictions = np.random.randint(0, n_classes, n_samples)
    targets = np.random.randint(0, n_classes, n_samples)
    
    class_names = [f"class_{i}" for i in range(n_classes)]
    
    metrics = compute_categorical_metrics(predictions, targets, class_names)
    log_per_class_metrics(metrics, class_names)
    
    print("Metrics test completed successfully")
