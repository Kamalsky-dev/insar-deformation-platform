"""Inference with ONNX Runtime: preprocessing, tiling and stitching. No PyTorch needed.

A LiCSAR interferogram is much larger than the training windows, so `predict_raster`
multilooks it as in training, cuts it into overlapping tiles of the training size, runs the
tiles in batches and stitches the per-pixel probabilities back together (a weighted average
where tiles overlap, each tile weighted down towards its edges). The score of the whole
raster is the highest tile score.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from geoml.data.licsar import multilook


@dataclass
class TileResult:
    row: int  # top-left corner on the multilooked grid
    col: int
    probability: float


@dataclass
class RasterPrediction:
    probability: float  # P(deformation somewhere in the raster): the highest tile score
    detected: bool
    threshold: float
    deformation_map: np.ndarray  # float32 [h, w] on the multilooked grid, P per pixel
    tiles: list[TileResult] = field(default_factory=list)
    seconds: float = 0.0

    @property
    def deformation_fraction(self) -> float:
        return float((self.deformation_map >= self.threshold).mean())


def _softmax_positive(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return (e[:, -1] / e.sum(axis=1)).astype(np.float32)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-x))).astype(np.float32)


def _feather(tile: int, overlap: int) -> np.ndarray:
    """Tile weights that fall towards the edges, so overlapping tiles blend without seams.

    Inside the overlap band the weight ramps linearly; it never reaches zero, so a pixel
    covered by one tile only (the raster border) still gets that tile's value.
    """
    ramp = np.minimum(np.arange(tile) + 1, tile - np.arange(tile)).astype(np.float32)
    ramp = np.clip(ramp / max(overlap, 1), 0.05, 1.0)
    return np.outer(ramp, ramp)


def _starts(length: int, tile: int, stride: int) -> list[int]:
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


class Predictor:
    """Loads `model.onnx` and `model.json` from a directory written by `export_onnx`."""

    def __init__(self, model_dir: Path, threads: int | None = None) -> None:
        import onnxruntime as ort

        self.model_dir = Path(model_dir)
        self.card = json.loads((self.model_dir / "model.json").read_text())
        options = ort.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(
            str(self.model_dir / "model.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self.inputs = [i["name"] for i in self.card["inputs"]]
        self.tile = int(self.card["tile"])
        self.threshold = float(self.card["threshold"])
        self.multilook = int(self.card.get("multilook", 1))

    # ---------------------------------------------------------------- preprocessing

    def preprocess(self, raw: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Raw arrays ([..., h, w], or [..., h, w, 3] for RGB) -> network inputs [..., c, h, w].

        Matches `LicsarDataset`: phase -> (sin, cos); coherence and RGB scaled to [0, 1]
        and standardised with the training statistics stored in the model card.
        """
        out = {}
        for name in self.inputs:
            spec = self.card["preprocessing"].get(name, {})
            x = np.asarray(raw[name], dtype=np.float32)
            if spec.get("encoding") == "sin_cos":
                out[name] = np.stack((np.sin(x), np.cos(x)), axis=-3)
            elif name == "insar":
                x = np.moveaxis(x, -1, -3) / spec["scale"]
                mean = np.asarray(spec["mean"], np.float32)[:, None, None]
                std = np.asarray(spec["std"], np.float32)[:, None, None]
                out[name] = (x - mean) / std
            elif "mean" in spec:
                out[name] = ((x / spec["scale"] - spec["mean"]) / spec["std"])[..., None, :, :]
            else:
                out[name] = x
            out[name] = out[name].astype(np.float32)
        return out

    # ---------------------------------------------------------------- inference

    def run(self, batch: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """Network inputs [b, c, h, w] -> (P(window), P(pixel) [b, h, w])."""
        cls_logits, seg_logits = self.session.run(None, {k: batch[k] for k in self.inputs})
        return _softmax_positive(cls_logits), _sigmoid(seg_logits[:, 0])

    def predict_raster(
        self,
        raw: dict[str, np.ndarray],
        multilook_factor: int | None = None,
        overlap: int | None = None,
        batch_size: int = 8,
    ) -> RasterPrediction:
        """Full-resolution LiCSAR arrays (phase in radians, coherence uint8) -> prediction."""
        t0 = time.perf_counter()
        factor = self.multilook if multilook_factor is None else multilook_factor
        if set(self.inputs) - {"phase", "coherence"}:
            raise ValueError(f"raster prediction supports phase and coherence, not {self.inputs}")
        phase = np.asarray(raw["phase"], np.float32)
        coherence = np.asarray(raw.get("coherence", np.full(phase.shape, 255, np.uint8)), np.uint8)
        if phase.shape != coherence.shape:
            raise ValueError(f"phase {phase.shape} and coherence {coherence.shape} differ")
        if factor > 1:
            phase, coherence = multilook(phase, coherence, factor)
        else:
            phase = np.where(coherence > 0, phase, 0.0).astype(np.float32)

        h, w = phase.shape
        t = self.tile
        overlap = t // 6 if overlap is None else overlap  # 64 pixels for 384 tiles
        if not 0 <= overlap < t:
            raise ValueError(f"overlap must be in [0, {t})")
        # Pad to at least one tile; padding looks like no data (phase 0, coherence 0).
        ph, pw = max(h, t), max(w, t)
        phase_p = np.zeros((ph, pw), np.float32)
        coh_p = np.zeros((ph, pw), np.uint8)
        phase_p[:h, :w], coh_p[:h, :w] = phase, coherence

        corners = [(r, c) for r in _starts(ph, t, t - overlap) for c in _starts(pw, t, t - overlap)]
        feather = _feather(t, overlap)
        prob_sum = np.zeros((ph, pw), np.float32)
        weight = np.zeros((ph, pw), np.float32)
        tiles: list[TileResult] = []
        for i in range(0, len(corners), batch_size):
            chunk = corners[i : i + batch_size]
            raw_batch = {
                "phase": np.stack([phase_p[r : r + t, c : c + t] for r, c in chunk]),
                "coherence": np.stack([coh_p[r : r + t, c : c + t] for r, c in chunk]),
            }
            cls_p, seg_p = self.run(self.preprocess(raw_batch))
            for (r, c), p, s in zip(chunk, cls_p, seg_p, strict=True):
                prob_sum[r : r + t, c : c + t] += s * feather
                weight[r : r + t, c : c + t] += feather
                tiles.append(TileResult(r, c, float(p)))
        deformation_map = (prob_sum / np.maximum(weight, 1e-6))[:h, :w]
        probability = max(tile.probability for tile in tiles)
        return RasterPrediction(
            probability=probability,
            detected=probability >= self.threshold,
            threshold=self.threshold,
            deformation_map=deformation_map,
            tiles=tiles,
            seconds=time.perf_counter() - t0,
        )
