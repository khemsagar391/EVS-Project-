"""Pixel-count based segmentation metrics and cover percentages (binary & multi-class)."""
import numpy as np

from greencover import CLASS_NAMES, NUM_CLASSES

COUNT_KEYS = ("tp", "fp", "fn", "tn")


def confusion_counts(pred, gt):
    """Return pixel counts of a predicted boolean mask against ground truth."""
    pred = np.asarray(pred, dtype=bool)
    gt = np.asarray(gt, dtype=bool)
    return {
        "tp": int(np.count_nonzero(pred & gt)),
        "fp": int(np.count_nonzero(pred & ~gt)),
        "fn": int(np.count_nonzero(~pred & gt)),
        "tn": int(np.count_nonzero(~pred & ~gt)),
    }


def add_counts(a, b):
    """Sum two count dictionaries key by key."""
    return {k: a.get(k, 0) + b.get(k, 0) for k in COUNT_KEYS}


def segmentation_scores(counts, eps=1e-8):
    """IoU, F1, precision, recall and pixel accuracy from pixel counts."""
    tp, fp, fn, tn = (counts[k] for k in COUNT_KEYS)
    return {
        "IoU": tp / (tp + fp + fn + eps),
        "F1": 2 * tp / (2 * tp + fp + fn + eps),
        "Precision": tp / (tp + fp + eps),
        "Recall": tp / (tp + fn + eps),
        "PixelAccuracy": (tp + tn) / (tp + fp + fn + tn + eps),
    }


def cover_percent(mask):
    """Percentage of True pixels in a boolean mask."""
    mask = np.asarray(mask, dtype=bool)
    return 100.0 * float(mask.mean()) if mask.size else 0.0


def multiclass_confusion_matrix(pred, gt, num_classes=NUM_CLASSES):
    """Return (num_classes, num_classes) confusion matrix where rows=gt, cols=pred."""
    pred = np.asarray(pred, dtype=np.int64).ravel()
    gt = np.asarray(gt, dtype=np.int64).ravel()
    valid = (gt >= 0) & (gt < num_classes) & (pred >= 0) & (pred < num_classes)
    idx = gt[valid] * num_classes + pred[valid]
    return np.bincount(idx, minlength=num_classes * num_classes).reshape(num_classes, num_classes)


def multiclass_scores(cm, class_names=CLASS_NAMES, eps=1e-8):
    """Compute per-class IoU/F1/Precision/Recall and macro mIoU, mF1, PixelAccuracy."""
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    iou = tp / (tp + fp + fn + eps)
    f1 = 2.0 * tp / (2.0 * tp + fp + fn + eps)
    prec = tp / (tp + fp + eps)
    rec = tp / (tp + fn + eps)
    total = cm.sum()
    pixel_acc = float(tp.sum() / (total + eps))
    per_class = {}
    for i, name in enumerate(class_names[: len(tp)]):
        per_class[name] = {
            "IoU": float(iou[i]),
            "F1": float(f1[i]),
            "Precision": float(prec[i]),
            "Recall": float(rec[i]),
        }
    return {
        "mIoU": float(np.mean(iou)),
        "mF1": float(np.mean(f1)),
        "PixelAccuracy": pixel_acc,
        "per_class": per_class,
    }
