"""Streaming evaluation metrics for classification and segmentation."""

from __future__ import annotations

import numpy as np
import torch


class MetricAccumulator:
    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = threshold
        self.probs: list[np.ndarray] = []
        self.labels: list[np.ndarray] = []
        self.seg_tp = self.seg_fp = self.seg_fn = 0

    @torch.no_grad()
    def update(self, outputs: dict[str, torch.Tensor], batch: dict) -> None:
        prob = outputs["cls_logits"].float().softmax(dim=1)[:, -1]
        self.probs.append(prob.cpu().numpy())
        self.labels.append(batch["label"].cpu().numpy())

        pred_mask = outputs["seg_logits"].float().sigmoid() > self.threshold
        true_mask = batch["mask"] > 0.5
        self.seg_tp += int((pred_mask & true_mask).sum())
        self.seg_fp += int((pred_mask & ~true_mask).sum())
        self.seg_fn += int((~pred_mask & true_mask).sum())

    def compute(self) -> dict[str, float]:
        probs = np.concatenate(self.probs) if self.probs else np.zeros(0)
        labels = np.concatenate(self.labels) if self.labels else np.zeros(0, dtype=int)
        pred = probs >= self.threshold
        tp = int(np.sum(pred & (labels == 1)))
        fp = int(np.sum(pred & (labels == 0)))
        fn = int(np.sum(~pred & (labels == 1)))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        seg_denominator = self.seg_tp + self.seg_fp + self.seg_fn
        out = {
            "accuracy": float(np.mean(pred == labels)) if labels.size else 0.0,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "seg_iou": self.seg_tp / seg_denominator if seg_denominator else 0.0,
        }
        out["auroc"] = _auroc(probs, labels)
        return out


def _auroc(probs: np.ndarray, labels: np.ndarray) -> float:
    """Rank-based AUROC (Mann-Whitney U). Returns NaN when only one class is present."""
    n_pos = int(np.sum(labels == 1))
    n_neg = labels.size - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(probs, kind="mergesort")
    ranks = np.empty(probs.size, dtype=np.float64)
    sorted_probs = probs[order]
    # Average ranks for ties.
    i = 0
    while i < probs.size:
        j = i
        while j + 1 < probs.size and sorted_probs[j + 1] == sorted_probs[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))
