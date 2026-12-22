"""Shrink the exported model and measure what that costs, on the held-out test windows.

    geoml quantize --model models/insar-licsar --out models

Two smaller variants of `model.onnx`, each with its own model card:

    fp16-weights  weights stored as float16 and cast back to float32 when the model loads:
                  half the size, float32 arithmetic, runs on every ONNX Runtime backend
    int8          static post-training quantization (QDQ): int8 weights per output channel,
                  uint8 activations with ranges calibrated on training windows

`evaluate_onnx` runs any variant over a split of the LiCSAR cube with the same metrics as
training, and `benchmark` times one tile on a single thread (close to a browser's WASM
runtime). `geoml quantize` writes all of it to `quantization.json`.
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)


# ------------------------------------------------------------------------------- variants


def fp16_weights(src: Path, dst: Path, min_elements: int = 16) -> Path:
    """Store float32 weights as float16, with a Cast back to float32 in the graph."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(str(src))
    graph = model.graph
    casts = []
    keep = []
    for init in graph.initializer:
        arr = numpy_helper.to_array(init)
        if init.data_type != TensorProto.FLOAT or arr.size < min_elements:
            keep.append(init)
            continue
        half = numpy_helper.from_array(arr.astype(np.float16), init.name + "__fp16")
        keep.append(half)
        casts.append(
            helper.make_node(
                "Cast", [half.name], [init.name], to=TensorProto.FLOAT, name=init.name + "__cast"
            )
        )
    del graph.initializer[:]
    graph.initializer.extend(keep)
    nodes = list(graph.node)
    del graph.node[:]
    graph.node.extend(casts + nodes)
    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst))
    return dst


class _Calibration:
    """Feeds calibration batches to onnxruntime.quantization."""

    def __init__(self, batches: list[dict[str, np.ndarray]]) -> None:
        self._it = iter(batches)

    def get_next(self) -> dict[str, np.ndarray] | None:
        return next(self._it, None)


def calibration_batches(
    store: Path, inputs: list[str], n: int = 128, batch: int = 8, seed: int = 0
) -> list[dict[str, np.ndarray]]:
    """Training windows, half of them positive, preprocessed exactly as in training."""
    from geoml.data.licsar import LicsarDataset

    ds = LicsarDataset(store, "train", inputs=tuple(inputs))
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(ds.labels == 1)
    neg = np.flatnonzero(ds.labels == 0)
    pick = np.concatenate(
        [rng.choice(pos, n // 2, replace=False), rng.choice(neg, n - n // 2, replace=False)]
    )
    rng.shuffle(pick)
    samples = [ds[int(i)]["inputs"] for i in pick]
    return [
        {k: np.stack([s[k].numpy() for s in samples[i : i + batch]]) for k in inputs}
        for i in range(0, len(samples), batch)
    ]


def int8_static(
    src: Path,
    dst: Path,
    calibration: list[dict[str, np.ndarray]],
    method: str = "minmax",
    op_types: list[str] | None = None,
) -> Path:
    """Static QDQ quantization: per-channel int8 weights, uint8 activations."""
    from onnxruntime.quantization import (
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    dst.parent.mkdir(parents=True, exist_ok=True)
    prepped = dst.with_name(dst.stem + ".prep.onnx")
    quant_pre_process(str(src), str(prepped), skip_symbolic_shape=True)
    methods = {
        "minmax": CalibrationMethod.MinMax,
        "percentile": CalibrationMethod.Percentile,
        "entropy": CalibrationMethod.Entropy,
    }
    quantize_static(
        str(prepped),
        str(dst),
        _Calibration(calibration),
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=methods[method],
        op_types_to_quantize=op_types,
        extra_options={"CalibMovingAverage": True} if method == "minmax" else {},
    )
    prepped.unlink(missing_ok=True)
    return dst


# ----------------------------------------------------------------------------- measuring


def _session(model_path: Path, threads: int | None = None):
    import onnxruntime as ort

    options = ort.SessionOptions()
    if threads:
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
    return ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])


def evaluate_onnx(
    model_path: Path,
    store: Path,
    split: str,
    inputs: list[str],
    threshold: float,
    batch: int = 8,
) -> tuple[dict[str, float], np.ndarray]:
    """Training metrics (F1, AUROC, AUPRC, IoU) for an ONNX model on one split."""
    import torch

    from geoml.data.licsar import LicsarDataset
    from geoml.training.metrics import MetricAccumulator

    session = _session(model_path)
    ds = LicsarDataset(store, split, inputs=tuple(inputs))
    acc = MetricAccumulator(threshold)
    for i in range(0, len(ds), batch):
        items = [ds[j] for j in range(i, min(i + batch, len(ds)))]
        feed = {k: np.stack([s["inputs"][k].numpy() for s in items]) for k in inputs}
        cls_logits, seg_logits = session.run(None, feed)
        acc.update(
            {
                "cls_logits": torch.from_numpy(cls_logits),
                "seg_logits": torch.from_numpy(seg_logits),
            },
            {
                "label": torch.stack([s["label"] for s in items]),
                "mask": torch.stack([s["mask"] for s in items]),
            },
        )
    probs, _ = acc.arrays()
    return acc.compute(), probs


def benchmark(
    model_path: Path, channels: dict[str, int], tile: int, threads: int = 1, runs: int = 5
) -> float:
    """Median seconds for one tile."""
    session = _session(model_path, threads)
    rng = np.random.default_rng(0)
    feed = {
        k: rng.standard_normal((1, c, tile, tile)).astype(np.float32) for k, c in channels.items()
    }
    session.run(None, feed)  # warm-up
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        session.run(None, feed)
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


def quantize_and_report(model_dir: Path, store: Path, out_root: Path, split: str = "test") -> dict:
    """Write the fp16-weights and int8 variants and compare all three on `split`."""
    card = json.loads((model_dir / "model.json").read_text())
    inputs = [i["name"] for i in card["inputs"]]
    channels = {i["name"]: i["channels"] for i in card["inputs"]}
    base = out_root / model_dir.name
    variants: dict[str, Path] = {"fp32": model_dir / "model.onnx"}

    variants["fp16-weights"] = fp16_weights(
        model_dir / "model.onnx", base.with_name(base.name + "-fp16w") / "model.onnx"
    )
    calib = calibration_batches(store, inputs)
    variants["int8"] = int8_static(
        model_dir / "model.onnx", base.with_name(base.name + "-int8") / "model.onnx", calib
    )

    report: dict[str, Any] = {"split": split, "threshold": card["threshold"], "variants": {}}
    reference = None
    for name, path in variants.items():
        log.info("evaluating %s", name)
        metrics, probs = evaluate_onnx(path, store, split, inputs, card["threshold"])
        if reference is None:
            reference = probs
        decided = probs >= card["threshold"]
        entry = {
            "size_mb": round(path.stat().st_size / 2**20, 1),
            "seconds_per_tile_1_thread": round(benchmark(path, channels, card["tile"]), 3),
            "max_abs_prob_diff_vs_fp32": float(np.abs(probs - reference).max()),
            "decisions_changed_vs_fp32": int((decided != (reference >= card["threshold"])).sum()),
            **{k: round(float(v), 4) for k, v in metrics.items()},
        }
        report["variants"][name] = entry
        if name != "fp32":
            variant_card = dict(card, quantization=name, test_metrics=entry)
            (path.parent / "model.json").write_text(json.dumps(variant_card, indent=2))
    report["windows"] = len(reference)
    (out_root / "quantization.json").write_text(json.dumps(report, indent=2))
    return report


def copy_variant(src_dir: Path, dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for name in ("model.onnx", "model.json"):
        shutil.copy2(src_dir / name, dst_dir / name)
