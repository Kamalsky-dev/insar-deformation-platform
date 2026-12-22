"""Typed experiment configuration loaded from YAML.

One `ExperimentConfig` describes a full run (data, model, training, tracking). It is
validated by pydantic, logged to MLflow as both flat params and the original document,
and can be overridden from the command line with dotted keys: `train.epochs=5`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DataConfig(_Strict):
    kind: str = "synthetic"
    root: str | None = None  # for on-disk datasets
    image_size: int = 224
    n_train: int = 4096
    n_val: int = 512
    n_test: int = 512
    p_deformation: float = Field(0.5, ge=0.0, le=1.0)
    augment: bool = True
    # Input normalisation for RGB data: the dataset's own band statistics, or the
    # ImageNet mean and std that ImageNet-pretrained encoders expect.
    normalize: Literal["dataset", "imagenet"] = "dataset"
    # LiCSAR datacube only: which inputs each sample carries ("phase", "coherence",
    # "insar" for the RGB preview). They must match the model's modality names.
    inputs: list[str] = Field(default_factory=lambda: ["phase", "coherence"])
    seed: int = 0

    @field_validator("image_size")
    @classmethod
    def _divisible_by_32(cls, v: int) -> int:
        if v % 32:
            raise ValueError("image_size must be divisible by 32 (the encoder downsamples 32x)")
        return v


class ModalitySpec(_Strict):
    name: str
    channels: int
    required: bool = False  # required modalities are never dropped


class ModelConfig(_Strict):
    name: str = "multibranch_fusion"
    # "residual" is the small CNN trained from scratch (sized by `widths` and `depths`).
    # Any other value is a timm model name, e.g. "resnet18.tv_in1k"; its own stage widths
    # then replace `widths`, and `depths` is ignored.
    encoder: str = "residual"
    pretrained: bool = False  # load the timm weights (downloaded once, then cached)
    modalities: list[ModalitySpec] = Field(
        default_factory=lambda: [
            ModalitySpec(name="phase", channels=2, required=True),
            ModalitySpec(name="coherence", channels=1),
        ]
    )
    widths: tuple[int, int, int, int] = (32, 64, 128, 256)
    depths: tuple[int, int, int, int] = (1, 1, 2, 1)
    fusion_heads: int = 4
    fusion_depth: int = 1
    modality_dropout: float = Field(0.3, ge=0.0, le=1.0)
    decoder_dim: int = 64
    num_classes: int = 2

    @model_validator(mode="after")
    def _check(self) -> ModelConfig:
        if not any(m.required for m in self.modalities):
            raise ValueError("at least one modality must be required")
        if len({m.name for m in self.modalities}) != len(self.modalities):
            raise ValueError("modality names must be unique")
        if self.pretrained and self.encoder == "residual":
            raise ValueError("pretrained weights need a timm encoder, not 'residual'")
        # timm encoders bring their own widths; those are checked when the model is built.
        for w in self.widths[2:] if self.encoder == "residual" else ():
            if w % self.fusion_heads:
                raise ValueError(f"fusion width {w} is not divisible by fusion_heads")
        return self


class LossConfig(_Strict):
    cls_weight: float = 1.0
    seg_weight: float = 1.0
    positive_class_weight: float = 1.0  # raise for imbalanced real data


class TrainConfig(_Strict):
    epochs: int = 10
    batch_size: int = 16
    lr: float = 1e-3
    weight_decay: float = 0.05
    # Learning rate of the encoders relative to `lr`. Below 1 fine-tunes pretrained
    # weights gently while the new fusion layers and heads learn at the full rate.
    backbone_lr_scale: float = Field(1.0, gt=0.0, le=1.0)
    warmup_fraction: float = 0.05
    grad_clip: float = 1.0
    amp: bool = True  # bf16 autocast on CUDA
    num_workers: int = 4
    device: Literal["auto", "cuda", "cpu"] = "auto"
    seed: int = 42
    log_every_n_steps: int = 20
    # Imbalanced data: oversample positives to this fraction of each epoch (None = off).
    positive_fraction: float | None = Field(None, gt=0.0, lt=1.0)
    samples_per_epoch: int | None = None  # default: the size of the training split
    select_metric: str = "auprc"  # val metric used to keep the best checkpoint
    evaluate_test: bool = True
    output_dir: str = "artifacts"


class TrackingConfig(_Strict):
    enabled: bool = True
    tracking_uri: str = "sqlite:///mlflow.db"
    experiment: str = "insar-deformation"
    run_name: str | None = None
    system_metrics: bool = True  # CPU, RAM, GPU utilisation and memory in MLflow
    register_model_as: str | None = None


class ExperimentConfig(_Strict):
    task: str = "insar_deformation"
    data: DataConfig = Field(default_factory=DataConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    loss: LossConfig = Field(default_factory=LossConfig)
    train: TrainConfig = Field(default_factory=TrainConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)


def _parse_scalar(text: str) -> Any:
    return yaml.safe_load(text)


def apply_overrides(doc: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Apply `a.b.c=value` overrides to a nested dict, in place, and return it."""
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"override {item!r} must look like key.path=value")
        key, value = item.split("=", 1)
        node = doc
        *parents, leaf = key.strip().split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = _parse_scalar(value)
    return doc


def load_config(
    path: str | Path | None = None, overrides: list[str] | None = None
) -> ExperimentConfig:
    doc: dict[str, Any] = {}
    if path is not None:
        doc = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    apply_overrides(doc, overrides or [])
    return ExperimentConfig.model_validate(doc)


def flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """{'a': {'b': 1}} -> {'a.b': 1}, used for MLflow params."""
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, f"{key}."))
        else:
            out[key] = v
    return out
