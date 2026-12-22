"""Datasets and the registry that builds them from config.

Every dataset returns the same sample layout, so models and training code do not care
where the data came from:

    {
        "inputs": {"phase": float[2, H, W], "coherence": float[1, H, W]},
        "mask":   float[1, H, W],   # segmentation target
        "label":  int64 scalar,     # classification target
    }
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch
from torch.utils.data import Dataset

from geoml.config import DataConfig
from geoml.data.synthetic import SyntheticConfig, generate_sample
from geoml.data.transforms import PhaseAugment, encode_phase

Sample = dict[str, object]


def to_sample(
    phase: torch.Tensor, coherence: torch.Tensor, mask: torch.Tensor, label: int
) -> Sample:
    return {
        "inputs": {"phase": encode_phase(phase), "coherence": coherence.unsqueeze(0)},
        "mask": mask.float().unsqueeze(0),
        "label": torch.tensor(label, dtype=torch.long),
    }


class SyntheticInSARDataset(Dataset[Sample]):
    """Deterministic synthetic interferograms: item `i` is the same on every machine."""

    def __init__(
        self,
        length: int,
        seed: int,
        config: SyntheticConfig | None = None,
        augment: PhaseAugment | None = None,
    ) -> None:
        self.length = length
        self.seed = seed
        self.config = config or SyntheticConfig()
        self.augment = augment

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> Sample:
        if not 0 <= index < self.length:
            raise IndexError(index)
        rng = np.random.default_rng([self.seed, index])
        s = generate_sample(rng, self.config)
        fields = {
            "phase": torch.from_numpy(s.phase),
            "coherence": torch.from_numpy(s.coherence),
            "mask": torch.from_numpy(s.mask),
        }
        if self.augment is not None:
            fields = self.augment(fields)
        return to_sample(fields["phase"], fields["coherence"], fields["mask"], s.label)


_SPLIT_SEED_OFFSET = {"train": 0, "val": 1_000_003, "test": 2_000_029}


def _build_synthetic(cfg: DataConfig, split: str) -> Dataset[Sample]:
    length = {"train": cfg.n_train, "val": cfg.n_val, "test": cfg.n_test}[split]
    synth = SyntheticConfig(size=cfg.image_size, p_deformation=cfg.p_deformation)
    augment = PhaseAugment() if (split == "train" and cfg.augment) else None
    return SyntheticInSARDataset(length, cfg.seed + _SPLIT_SEED_OFFSET[split], synth, augment)


def _build_hephaestus(cfg: DataConfig, split: str) -> Dataset[Sample]:
    from geoml.data.hephaestus import HephaestusDataset

    if not cfg.root:
        raise ValueError("data.root must point to the Hephaestus Zarr store")
    augment = PhaseAugment() if (split == "train" and cfg.augment) else None
    return HephaestusDataset(cfg.root, split, augment=augment, normalize=cfg.normalize)


def _build_licsar(cfg: DataConfig, split: str) -> Dataset[Sample]:
    from geoml.data.licsar import LicsarDataset

    if not cfg.root:
        raise ValueError("data.root must point to the LiCSAR Zarr store")
    augment = PhaseAugment() if (split == "train" and cfg.augment) else None
    return LicsarDataset(
        cfg.root, split, inputs=tuple(cfg.inputs), augment=augment, normalize=cfg.normalize
    )


DATASETS: dict[str, Callable[[DataConfig, str], Dataset[Sample]]] = {
    "synthetic": _build_synthetic,
    "hephaestus": _build_hephaestus,
    "licsar": _build_licsar,
}


def build_dataset(cfg: DataConfig, split: str) -> Dataset[Sample]:
    if split not in _SPLIT_SEED_OFFSET:
        raise ValueError(f"unknown split {split!r}")
    try:
        builder = DATASETS[cfg.kind]
    except KeyError:
        raise ValueError(f"unknown dataset kind {cfg.kind!r}; known: {sorted(DATASETS)}") from None
    return builder(cfg, split)
