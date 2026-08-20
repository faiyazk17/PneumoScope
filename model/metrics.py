import torch


def dice_coeff(
    preds: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    smooth: float = 1.0,
) -> torch.Tensor:
    """Dice on binarized predictions. preds may be logits or probabilities."""
    if preds.dtype.is_floating_point and preds.max() <= 1.0 and preds.min() >= 0.0:
        probs = preds
    else:
        probs = torch.sigmoid(preds)

    preds_bin = (probs > threshold).float()
    preds_flat = preds_bin.view(-1)
    targets_flat = targets.view(-1)
    intersection = (preds_flat * targets_flat).sum()
    return (2.0 * intersection + smooth) / (
        preds_flat.sum() + targets_flat.sum() + smooth
    )


def iou_coeff(
    preds: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    smooth: float = 1.0,
) -> torch.Tensor:
    if preds.dtype.is_floating_point and preds.max() <= 1.0 and preds.min() >= 0.0:
        probs = preds
    else:
        probs = torch.sigmoid(preds)

    preds_bin = (probs > threshold).float()
    preds_flat = preds_bin.view(-1)
    targets_flat = targets.view(-1)
    intersection = (preds_flat * targets_flat).sum()
    union = preds_flat.sum() + targets_flat.sum() - intersection
    return (intersection + smooth) / (union + smooth)
