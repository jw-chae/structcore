"""Evaluation metrics for anomaly detection."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

try:
    from sklearn import metrics as sk_metrics
except ImportError as exc:
    raise ImportError("scikit-learn is required for metrics.") from exc

try:
    from scipy import ndimage
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


def _compute_f1_max(scores: np.ndarray, labels: np.ndarray) -> Tuple[float, float, float, float]:
    """Compute F1-max (best F1 across all thresholds).
    
    Returns:
        f1_max: Best F1 score
        f1_threshold: Threshold at best F1
        f1_precision: Precision at best F1
        f1_recall: Recall at best F1
    """
    precision, recall, thresholds = sk_metrics.precision_recall_curve(labels, scores)
    
    if precision.size <= 1:
        return 0.0, 0.0, 0.0, 0.0
    
    # F1 = 2 * precision * recall / (precision + recall)
    # Skip last point (precision=1, recall=0)
    denom = precision[:-1] + recall[:-1]
    f1 = np.zeros_like(denom, dtype=np.float32)
    np.divide(
        2 * precision[:-1] * recall[:-1],
        denom,
        out=f1,
        where=denom > 0,
    )
    
    if f1.size == 0:
        return 0.0, 0.0, 0.0, 0.0
    
    best_idx = int(np.argmax(f1))
    f1_max = float(f1[best_idx])
    f1_threshold = float(thresholds[best_idx]) if best_idx < len(thresholds) else 0.0
    f1_precision = float(precision[best_idx])
    f1_recall = float(recall[best_idx])
    
    return f1_max, f1_threshold, f1_precision, f1_recall


def _compute_pro(
    maps: np.ndarray,
    masks: np.ndarray,
    fpr_limit: float = 0.3,
    num_thresholds: int = 200,
) -> float:
    """Compute Per-Region Overlap (PRO) score.
    
    PRO evaluates localization quality by computing overlap per connected component,
    averaging across all anomaly regions. This penalizes methods that only detect
    part of an anomaly region.
    """
    if not HAS_SCIPY:
        return 0.0
    
    # Compute thresholds
    all_scores = maps.flatten()
    thresholds = np.linspace(all_scores.min(), all_scores.max(), num_thresholds)
    
    fprs = []
    pros = []
    
    for thresh in thresholds:
        binary_pred = (maps > thresh).astype(np.int32)
        
        # Compute FPR
        n_neg = (masks == 0).sum()
        n_fp = ((binary_pred == 1) & (masks == 0)).sum()
        fpr = n_fp / max(n_neg, 1)
        
        if fpr > fpr_limit:
            continue
        
        # Compute per-region overlap for each image
        region_overlaps = []
        for i in range(maps.shape[0]):
            mask_i = masks[i] if masks.ndim == 3 else masks
            pred_i = binary_pred[i] if binary_pred.ndim == 3 else binary_pred
            
            # Find connected components in ground truth
            labeled, n_regions = ndimage.label(mask_i > 0)
            
            for region_id in range(1, n_regions + 1):
                region_mask = (labeled == region_id)
                region_size = region_mask.sum()
                if region_size == 0:
                    continue
                overlap = (pred_i[region_mask] > 0).sum() / region_size
                region_overlaps.append(overlap)
        
        if region_overlaps:
            pro = np.mean(region_overlaps)
            fprs.append(fpr)
            pros.append(pro)
    
    if len(fprs) < 2:
        return 0.0
    
    # Sort by FPR and compute area under PRO curve
    sorted_indices = np.argsort(fprs)
    fprs = np.array(fprs)[sorted_indices]
    pros = np.array(pros)[sorted_indices]
    
    # Normalize by fpr_limit
    aupro = float(np.trapz(pros, fprs) / fpr_limit)
    return aupro


def image_metrics(scores: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    """Compute image-level metrics including F1-max."""
    auroc = float(sk_metrics.roc_auc_score(labels, scores))
    ap = float(sk_metrics.average_precision_score(labels, scores))
    
    # Compute F1-max
    f1_max, f1_threshold, f1_precision, f1_recall = _compute_f1_max(scores, labels)
    
    return {
        "image_auroc": auroc,
        "image_ap": ap,
        "image_f1_max": f1_max,
        "image_f1_threshold": f1_threshold,
        "image_f1_precision": f1_precision,
        "image_f1_recall": f1_recall,
    }


def pixel_metrics(
    maps: np.ndarray,
    masks: np.ndarray,
    fpr_limit: float = 0.3,
    compute_pro: bool = True,
) -> Dict[str, float]:
    """Compute pixel-level metrics including F1-max and PRO."""
    maps_flat = maps.flatten()
    masks_flat = (masks.flatten() > 0).astype(np.int32)
    
    if masks_flat.sum() == 0 or masks_flat.sum() == len(masks_flat):
        return {
            "pixel_auroc": 0.0,
            "pixel_ap": 0.0,
            "pixel_f1_max": 0.0,
            "pixel_aupro": 0.0,
            "pixel_pro": 0.0,
        }
    
    auroc = float(sk_metrics.roc_auc_score(masks_flat, maps_flat))
    ap = float(sk_metrics.average_precision_score(masks_flat, maps_flat))
    
    # Compute pixel-level F1-max
    f1_max, f1_threshold, _, _ = _compute_f1_max(maps_flat, masks_flat)
    
    # AUPRO computation (simplified version)
    fpr, tpr, _ = sk_metrics.roc_curve(masks_flat, maps_flat)
    valid = fpr <= fpr_limit
    if valid.sum() > 1:
        aupro = float(np.trapz(tpr[valid], fpr[valid]) / fpr_limit)
    else:
        aupro = 0.0
    
    # Compute PRO (Per-Region Overlap)
    pro = 0.0
    if compute_pro:
        pro = _compute_pro(maps, masks, fpr_limit=fpr_limit)
    
    return {
        "pixel_auroc": auroc,
        "pixel_ap": ap,
        "pixel_f1_max": f1_max,
        "pixel_f1_threshold": f1_threshold,
        "pixel_aupro": aupro,
        "pixel_pro": pro,
    }


def industrial_metrics(
    scores: np.ndarray,
    labels: np.ndarray,
    threshold: float | None = None,
) -> Dict[str, float]:
    """Compute industrial-relevant metrics."""
    if threshold is None:
        # Use threshold at 95% TPR
        fpr, tpr, thresholds = sk_metrics.roc_curve(labels, scores)
        idx = np.searchsorted(tpr, 0.95, side="left")
        idx = min(idx, len(thresholds) - 1)
        threshold = float(thresholds[idx])
    
    preds = (scores >= threshold).astype(np.int32)
    
    precision = float(sk_metrics.precision_score(labels, preds, zero_division=0))
    recall = float(sk_metrics.recall_score(labels, preds, zero_division=0))
    f1 = float(sk_metrics.f1_score(labels, preds, zero_division=0))
    
    # Compute FP per 1000
    n_neg = (labels == 0).sum()
    n_fp = ((preds == 1) & (labels == 0)).sum()
    fp_per_1k = float(n_fp / max(n_neg, 1) * 1000)
    
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fp_per_1k": fp_per_1k,
        "threshold": threshold,
    }
