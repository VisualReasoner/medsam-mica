from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

try:
    from scipy.ndimage import binary_erosion, distance_transform_edt
except Exception:  # pragma: no cover - scipy is optional at runtime
    binary_erosion = None
    distance_transform_edt = None


def _as_tensor(mask: torch.Tensor | np.ndarray) -> torch.Tensor:
    if isinstance(mask, torch.Tensor):
        return mask.float()
    return torch.as_tensor(mask, dtype=torch.float32)


def binarize_mask(
    mask: torch.Tensor | np.ndarray,
    *,
    threshold: float = 0.5,
    from_logits: bool = False,
) -> torch.Tensor:
    tensor = _as_tensor(mask)
    if from_logits:
        tensor = torch.sigmoid(tensor)
    return (tensor >= threshold).float()


def dice_score(
    prediction: torch.Tensor | np.ndarray,
    target: torch.Tensor | np.ndarray,
    *,
    threshold: float = 0.5,
    from_logits: bool = False,
    eps: float = 1e-6,
) -> float:
    pred = binarize_mask(prediction, threshold=threshold, from_logits=from_logits)
    truth = binarize_mask(target, threshold=threshold, from_logits=False)
    pred = pred.reshape(-1)
    truth = truth.reshape(-1)
    intersection = torch.sum(pred * truth)
    denom = torch.sum(pred) + torch.sum(truth)
    return float(((2.0 * intersection + eps) / (denom + eps)).item())


def iou_score(
    prediction: torch.Tensor | np.ndarray,
    target: torch.Tensor | np.ndarray,
    *,
    threshold: float = 0.5,
    from_logits: bool = False,
    eps: float = 1e-6,
) -> float:
    pred = binarize_mask(prediction, threshold=threshold, from_logits=from_logits)
    truth = binarize_mask(target, threshold=threshold, from_logits=False)
    pred = pred.reshape(-1)
    truth = truth.reshape(-1)
    intersection = torch.sum(pred * truth)
    union = torch.sum((pred + truth) > 0)
    return float(((intersection + eps) / (union + eps)).item())


def false_negative_rate(
    prediction: torch.Tensor | np.ndarray,
    target: torch.Tensor | np.ndarray,
    *,
    threshold: float = 0.5,
    from_logits: bool = False,
    eps: float = 1e-6,
) -> float:
    pred = binarize_mask(prediction, threshold=threshold, from_logits=from_logits).reshape(-1)
    truth = binarize_mask(target).reshape(-1)
    false_negatives = torch.sum((truth == 1) & (pred == 0))
    positives = torch.sum(truth == 1)
    return float(((false_negatives + eps) / (positives + eps)).item())


def false_positive_rate(
    prediction: torch.Tensor | np.ndarray,
    target: torch.Tensor | np.ndarray,
    *,
    threshold: float = 0.5,
    from_logits: bool = False,
    eps: float = 1e-6,
) -> float:
    pred = binarize_mask(prediction, threshold=threshold, from_logits=from_logits).reshape(-1)
    truth = binarize_mask(target).reshape(-1)
    false_positives = torch.sum((truth == 0) & (pred == 1))
    negatives = torch.sum(truth == 0)
    return float(((false_positives + eps) / (negatives + eps)).item())


def _boundary_map(mask: np.ndarray) -> np.ndarray:
    if binary_erosion is None:
        raise RuntimeError("boundary_f1_score requires scipy to be installed.")
    mask = mask.astype(bool)
    if not np.any(mask):
        return np.zeros_like(mask, dtype=bool)
    eroded = binary_erosion(mask)
    return mask ^ eroded


def boundary_f1_score(
    prediction: torch.Tensor | np.ndarray,
    target: torch.Tensor | np.ndarray,
    *,
    threshold: float = 0.5,
    from_logits: bool = False,
    eps: float = 1e-6,
) -> float:
    pred = binarize_mask(prediction, threshold=threshold, from_logits=from_logits).cpu().numpy()
    truth = binarize_mask(target).cpu().numpy()
    pred_boundary = _boundary_map(pred.squeeze())
    truth_boundary = _boundary_map(truth.squeeze())
    true_positive = np.logical_and(pred_boundary, truth_boundary).sum()
    precision = (true_positive + eps) / (pred_boundary.sum() + eps)
    recall = (true_positive + eps) / (truth_boundary.sum() + eps)
    return float((2.0 * precision * recall) / (precision + recall + eps))


def hausdorff95(
    prediction: torch.Tensor | np.ndarray,
    target: torch.Tensor | np.ndarray,
    *,
    threshold: float = 0.5,
    from_logits: bool = False,
) -> Optional[float]:
    if distance_transform_edt is None:
        return None

    pred = binarize_mask(prediction, threshold=threshold, from_logits=from_logits).cpu().numpy().astype(bool)
    truth = binarize_mask(target).cpu().numpy().astype(bool)
    pred = np.squeeze(pred)
    truth = np.squeeze(truth)

    if not np.any(pred) or not np.any(truth):
        return None

    pred_boundary = _boundary_map(pred)
    truth_boundary = _boundary_map(truth)
    dist_pred = distance_transform_edt(~pred_boundary)
    dist_truth = distance_transform_edt(~truth_boundary)
    distances = np.concatenate(
        [
            dist_pred[truth_boundary],
            dist_truth[pred_boundary],
        ]
    )
    if distances.size == 0:
        return 0.0
    return float(np.percentile(distances, 95.0))


def resize_mask(mask: torch.Tensor, size: tuple[int, int], *, mode: str = "nearest") -> torch.Tensor:
    tensor = _as_tensor(mask)
    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0).unsqueeze(0)
    elif tensor.ndim == 3:
        tensor = tensor.unsqueeze(0)
    return F.interpolate(tensor, size=size, mode=mode).squeeze(0)
