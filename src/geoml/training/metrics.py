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

    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        probs = np.concatenate(self.probs) if self.probs else np.zeros(0)
        labels = np.concatenate(self.labels) if self.labels else np.zeros(0, dtype=int)
        return probs, labels

    def compute(self, threshold: float | None = None) -> dict[str, float]:
        """Metrics at `threshold` (default: the one given at construction).

        Precision, recall and F1 are for the positive (deformation) class. AUPRC is the
        threshold-free summary that matters most when positives are rare.
        """
        probs, labels = self.arrays()
        thr = self.threshold if threshold is None else threshold
        seg_denominator = self.seg_tp + self.seg_fp + self.seg_fn
        out = _binary_metrics(probs, labels, thr)
        out["seg_iou"] = self.seg_tp / seg_denominator if seg_denominator else 0.0
        out["auroc"] = _auroc(probs, labels)
        out["auprc"] = _auprc(probs, labels)
        out["threshold"] = thr
        return out

    def best_f1_threshold(self) -> tuple[float, float]:
        """The threshold that maximises F1 on the data seen so far, and that F1."""
        probs, labels = self.arrays()
        n_pos = int(np.sum(labels == 1))
        if n_pos == 0:
            return 0.5, 0.0
        order = np.argsort(-probs, kind="mergesort")
        sorted_probs = probs[order]
        tp = np.cumsum(labels[order] == 1)
        predicted = np.arange(1, probs.size + 1)
        # Only cut where the next probability differs, so ties stay together.
        last_of_run = np.r_[sorted_probs[1:] != sorted_probs[:-1], True]
        f1 = 2 * tp / (predicted + n_pos)
        f1 = np.where(last_of_run, f1, -1.0)
        k = int(np.argmax(f1))
        return float(sorted_probs[k]), float(f1[k])


def _binary_metrics(probs: np.ndarray, labels: np.ndarray, threshold: float) -> dict[str, float]:
    pred = probs >= threshold
    tp = int(np.sum(pred & (labels == 1)))
    fp = int(np.sum(pred & (labels == 0)))
    fn = int(np.sum(~pred & (labels == 1)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": float(np.mean(pred == labels)) if labels.size else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _auprc(probs: np.ndarray, labels: np.ndarray) -> float:
    """Average precision: mean precision at the rank of each positive."""
    n_pos = int(np.sum(labels == 1))
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-probs, kind="mergesort")
    hits = labels[order] == 1
    precision_at_k = np.cumsum(hits) / np.arange(1, hits.size + 1)
    return float(precision_at_k[hits].sum() / n_pos)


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
