"""Model registry: maps `model.name` in the config to a constructor."""

from __future__ import annotations

from collections.abc import Callable

from torch import nn

from geoml.config import ModelConfig
from geoml.models.fusion import MultiBranchFusionNet

MODELS: dict[str, Callable[[ModelConfig], nn.Module]] = {
    "multibranch_fusion": MultiBranchFusionNet,
}


def build_model(cfg: ModelConfig) -> nn.Module:
    try:
        return MODELS[cfg.name](cfg)
    except KeyError:
        raise ValueError(f"unknown model {cfg.name!r}; known: {sorted(MODELS)}") from None


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


__all__ = ["MODELS", "MultiBranchFusionNet", "build_model", "count_parameters"]
