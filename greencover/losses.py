"""Training losses for binary and multi-class semantic segmentation."""
import torch
import torch.nn.functional as F


def soft_dice_loss(logits, targets, eps=1e-6):
    """1 - mean soft Dice over the batch. Expects logits and targets (B, 1, H, W)."""
    probs = torch.sigmoid(logits).flatten(1)
    tgt = targets.flatten(1)
    intersection = (probs * tgt).sum(dim=1)
    denom = probs.sum(dim=1) + tgt.sum(dim=1)
    return 1.0 - ((2.0 * intersection + eps) / (denom + eps)).mean()


def bce_dice_loss(logits, targets):
    """Pixel-wise BCE plus soft Dice."""
    return F.binary_cross_entropy_with_logits(logits, targets) + soft_dice_loss(logits, targets)


def multiclass_soft_dice_loss(logits, targets, num_classes=5, eps=1e-6):
    """Macro-averaged soft Dice loss across all classes.

    logits: (B, C, H, W), targets: (B, H, W) int64 class indices.
    """
    probs = torch.softmax(logits, dim=1)
    one_hot = F.one_hot(targets.clamp(0, num_classes - 1), num_classes=num_classes)
    one_hot = one_hot.permute(0, 3, 1, 2).float()

    # Compute Dice per class over the entire batch for stability on rare classes
    dims = (0, 2, 3)
    intersection = (probs * one_hot).sum(dim=dims)
    denom = probs.sum(dim=dims) + one_hot.sum(dim=dims)
    dice = (2.0 * intersection + eps) / (denom + eps)
    return 1.0 - dice.mean()


def ce_dice_loss(logits, targets, num_classes=5, label_smoothing=0.02):
    """Cross-Entropy (with mild label smoothing) + Macro Soft Dice."""
    ce = F.cross_entropy(logits, targets, label_smoothing=label_smoothing)
    dice = multiclass_soft_dice_loss(logits, targets, num_classes=num_classes)
    return ce + dice
