"""Multitask loss: classification cross-entropy plus segmentation BCE and Dice."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from geoml.config import LossConfig


def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    """Soft Dice over the whole batch. Stable when most masks are empty."""
    prob = logits.sigmoid().flatten()
    target = target.flatten()
    intersection = (prob * target).sum()
    return 1.0 - (2.0 * intersection + eps) / (prob.sum() + target.sum() + eps)


class MultiTaskLoss(torch.nn.Module):
    def __init__(self, cfg: LossConfig, num_classes: int) -> None:
        super().__init__()
        self.cfg = cfg
        weight = torch.ones(num_classes)
        if num_classes == 2:
            weight[1] = cfg.positive_class_weight
        self.register_buffer("class_weight", weight)

    def forward(self, outputs: dict[str, torch.Tensor], batch: dict) -> dict[str, torch.Tensor]:
        cls_logits = outputs["cls_logits"].float()
        seg_logits = outputs["seg_logits"].float()
        mask = batch["mask"].float()
        cls = F.cross_entropy(cls_logits, batch["label"], weight=self.class_weight)
        seg = F.binary_cross_entropy_with_logits(seg_logits, mask) + dice_loss(seg_logits, mask)
        total = self.cfg.cls_weight * cls + self.cfg.seg_weight * seg
        return {"loss": total, "loss_cls": cls.detach(), "loss_seg": seg.detach()}
