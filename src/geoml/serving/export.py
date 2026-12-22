"""Export a trained checkpoint to ONNX, with a model card, and check it against PyTorch.

    geoml export --checkpoint artifacts/best.pt --out models/insar-licsar

writes two files:

    model.onnx   inputs are the model's modalities in config order, each float32
                 [batch, channels, height, width] with height and width multiples of 32;
                 outputs `cls_logits` [batch, 2] and `seg_logits` [batch, 1, height, width]
    model.json   the model card: inputs and how to preprocess them, the decision
                 threshold tuned on val, the training run, and the measured parity

Serving reads only these two files and needs neither PyTorch nor the training data.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from geoml.config import ExperimentConfig, ModelConfig
from geoml.data.hephaestus import IMAGENET_MEAN, IMAGENET_STD
from geoml.models import build_model

log = logging.getLogger(__name__)

PARITY_ATOL = 1e-3  # on logits; bf16 is not used at export, so float32 should agree to ~1e-5


class _PositionalModel(nn.Module):
    """The fusion network with positional inputs, which ONNX needs."""

    def __init__(self, model: nn.Module, names: list[str]) -> None:
        super().__init__()
        self.model = model
        self.names = names

    def forward(self, *inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.model(dict(zip(self.names, inputs, strict=True)))
        return out["cls_logits"], out["seg_logits"]


def _preprocessing(cfg: ExperimentConfig, store_attrs: dict[str, Any]) -> dict[str, Any]:
    """How each input is built from raw values. Mirrors the training datasets."""
    spec: dict[str, Any] = {}
    for m in cfg.model.modalities:
        if m.name == "phase":
            spec["phase"] = {"from": "wrapped phase, radians", "encoding": "sin_cos"}
        elif m.name == "coherence":
            spec["coherence"] = {
                "from": "coherence, uint8 0-255 (0 = no data)",
                "scale": 255.0,
                "mean": float(store_attrs.get("coherence_mean", 0.5)),
                "std": float(store_attrs.get("coherence_std", 0.25)) or 1.0,
            }
        elif m.name == "insar":
            imagenet = cfg.data.normalize == "imagenet"
            spec["insar"] = {
                "from": "RGB rendering, uint8",
                "scale": 255.0,
                "mean": list(IMAGENET_MEAN) if imagenet else store_attrs.get("band_mean"),
                "std": list(IMAGENET_STD) if imagenet else store_attrs.get("band_std"),
            }
        else:
            spec[m.name] = {"from": "unknown; feed the network input directly"}
    return spec


def load_checkpoint(path: Path) -> tuple[nn.Module, ExperimentConfig, dict[str, Any]]:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ExperimentConfig.model_validate(ckpt["config"])
    # Weights come from the checkpoint; never download pretrained ones again.
    model_cfg = ModelConfig.model_validate(cfg.model.model_dump() | {"pretrained": False})
    model = build_model(model_cfg)
    model.load_state_dict(ckpt["model"])
    return model.eval(), cfg, ckpt


def export_onnx(
    checkpoint: Path,
    out_dir: Path,
    store_attrs: dict[str, Any] | None = None,
    tile: int | None = None,
    opset: int = 18,
) -> Path:
    """Export, then run both runtimes on random inputs and record the largest difference."""
    import onnxruntime as ort

    model, cfg, ckpt = load_checkpoint(checkpoint)
    names = [m.name for m in cfg.model.modalities]
    channels = [m.channels for m in cfg.model.modalities]
    tile = tile or cfg.data.image_size
    if store_attrs is None:
        store_attrs = {}
        if cfg.data.root and Path(cfg.data.root).exists():
            import zarr

            store_attrs = zarr.open_group(cfg.data.root, mode="r").attrs.asdict()
        else:
            log.warning("training data not found; preprocessing stats fall back to defaults")

    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "model.onnx"
    wrapper = _PositionalModel(model, names).eval()
    # Batch 2 in the example: a batch of 1 would be fixed into the graph.
    example = tuple(torch.randn(2, c, tile, tile) for c in channels)
    batch = torch.export.Dim("batch", min=1, max=256)
    h = torch.export.Dim("h32", min=1, max=256)
    w = torch.export.Dim("w32", min=1, max=256)
    dynamic = {"inputs": tuple({0: batch, 2: 32 * h, 3: 32 * w} for _ in names)}
    program = torch.onnx.export(
        wrapper,
        example,
        input_names=names,
        output_names=["cls_logits", "seg_logits"],
        dynamic_shapes=dynamic,
        dynamo=True,
        opset_version=opset,
        external_data=False,
        verbose=False,
    )
    program.save(str(onnx_path))

    # Parity: two batch sizes and a non-square size, so the dynamic axes are exercised.
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    worst = 0.0
    rng = np.random.default_rng(0)
    for b, hh, ww in ((1, tile, tile), (3, tile // 2, tile + 64)):
        xs = [rng.standard_normal((b, c, hh, ww)).astype(np.float32) for c in channels]
        with torch.no_grad():
            ref = wrapper(*(torch.from_numpy(x) for x in xs))
        got = session.run(None, dict(zip(names, xs, strict=True)))
        worst = max(
            worst, *(float(np.abs(g - r.numpy()).max()) for g, r in zip(got, ref, strict=True))
        )
    if worst > PARITY_ATOL:
        raise RuntimeError(f"ONNX and PyTorch differ by {worst:.2e} (limit {PARITY_ATOL:.0e})")

    card = {
        "format": "geoml-onnx-v1",
        "task": cfg.task,
        "run_name": cfg.tracking.run_name,
        "inputs": [
            {"name": n, "channels": c, "required": m.required}
            for n, c, m in zip(names, channels, cfg.model.modalities, strict=True)
        ],
        "outputs": {
            "cls_logits": "[batch, 2]; softmax, column 1 is P(deformation in the window)",
            "seg_logits": "[batch, 1, h, w]; sigmoid gives P(deformation) per pixel",
        },
        "preprocessing": _preprocessing(cfg, store_attrs),
        "tile": tile,
        "size_multiple": 32,
        "multilook": int(store_attrs.get("multilook", 1)),
        "pixel_size_note": "LiCSAR pixels (0.001 deg) multilooked by `multilook`",
        "threshold": float(ckpt.get("threshold", 0.5)),
        "threshold_note": "tuned for F1 on val; used for the window decision and the mask",
        "parity_max_abs_diff": worst,
        "opset": opset,
    }
    (out_dir / "model.json").write_text(json.dumps(card, indent=2))
    log.info("exported %s (parity %.1e)", onnx_path, worst)
    return out_dir
