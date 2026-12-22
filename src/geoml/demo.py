"""Build the static assets of the browser demo in `web/`.

    geoml demo --model models/insar-licsar-int8

writes

    web/model/          the ONNX model the browser runs, and its card
    web/data/pairs.json every test-split interferogram, with the expert label and outline,
                        so the page can fetch any of them from CEDA and run the model
    web/data/gallery.json and web/gallery/*
                        a few test windows rendered ahead of time: hits, a miss and a
                        false alarm, chosen by fixed rules so the selection is not curated
                        by eye
    web/data/metrics.json
                        the quantization report, for the results table

Only the held-out test split is used: none of it was seen in training or used to pick the
checkpoint or the threshold.
"""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path

import numpy as np

from geoml.data.licsar import SPLIT_CODES, TYPE_BITS, phase_to_rgb

log = logging.getLogger(__name__)

REGIONS = {
    "087D_07004_060904": "Hawai\u02bbi: K\u012blauea and Mauna Loa",
    "022D_04826_121209": "Central Italy: Campi Flegrei, Vesuvius, Colli Albani",
    "124D_04854_171313": "Southern Italy: Campi Flegrei and Vesuvius",
}


def type_names(bits: int) -> list[str]:
    return [name for name, b in TYPE_BITS.items() if bits & (1 << b)]


def build_pairs(manifest: Path, out: Path) -> int:
    doc = json.loads(manifest.read_text())
    pairs = [
        {
            "frame": it["frame"],
            "primary": it["primary"],
            "secondary": it["secondary"],
            "label": int(it["label"]),
            "types": type_names(it["types"]),
            "polygons": [[round(v, 1) for v in p] for p in it["polygons"]],
        }
        for it in doc["items"]
        if it["split"] == "test"
    ]
    pairs.sort(key=lambda p: (p["frame"], -p["label"], p["primary"], p["secondary"]))
    frames = {
        f: {"region": REGIONS.get(f, f), "count": sum(p["frame"] == f for p in pairs)}
        for f in sorted({p["frame"] for p in pairs})
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "preview_scale": 0.3,
                "frames": frames,
                "pairs": pairs,
            },
            separators=(",", ":"),
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return len(pairs)


def _heat_rgba(prob: np.ndarray, threshold: float) -> np.ndarray:
    """Probability -> warm colours, transparent where the model sees nothing."""
    p = np.clip(prob, 0, 1)
    r = np.clip(1.5 * p + 0.2, 0, 1)
    g = np.clip(1.6 * p - 0.5, 0, 1)
    b = np.clip(0.3 - p, 0, 1) * 0.6
    a = np.clip((p - 0.15) / 0.5, 0, 1) * 0.6
    rgba = np.stack([r, g, b, a], -1)
    edge = _edge(p >= threshold)
    rgba[edge] = (1, 1, 1, 1)
    return (rgba * 255).astype(np.uint8)


def _edge(mask: np.ndarray) -> np.ndarray:
    m = mask.astype(bool)
    inner = m.copy()
    inner[1:] &= m[:-1]
    inner[:-1] &= m[1:]
    inner[:, 1:] &= m[:, :-1]
    inner[:, :-1] &= m[:, 1:]
    return m & ~inner


def _outline_rgba(mask: np.ndarray) -> np.ndarray:
    edge = _edge(mask > 0)
    rgba = np.zeros((*mask.shape, 4), np.uint8)
    rgba[_dilate(edge, 2)] = (0, 0, 0, 200)  # dark halo so the line reads on any colour
    rgba[_dilate(edge, 1)] = (0, 229, 255, 255)
    return rgba


def _dilate(mask: np.ndarray, r: int) -> np.ndarray:
    out = mask.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            out |= np.roll(np.roll(mask, dy, 0), dx, 1)
    return out


def _pick(probs, labels, ious, frames, threshold, rng) -> list[tuple[int, str]]:
    """Fixed rules: the best hit per frame, the next best hits, a typical miss, the worst
    false alarm and two quiet negatives."""
    tp = np.flatnonzero((labels == 1) & (probs >= threshold))
    fn = np.flatnonzero((labels == 1) & (probs < threshold))
    fp = np.flatnonzero((labels == 0) & (probs >= threshold))
    tn = np.flatnonzero((labels == 0) & (probs < threshold))
    chosen: list[tuple[int, str]] = []
    for f in sorted(set(frames[tp])):
        best = tp[frames[tp] == f][np.argmax(ious[tp][frames[tp] == f])]
        chosen.append((int(best), "hit"))
    for i in tp[np.argsort(-ious[tp])]:
        if len(chosen) >= 5:
            break
        if int(i) not in {c for c, _ in chosen}:
            chosen.append((int(i), "hit"))
    if fn.size:
        chosen.append((int(fn[np.argsort(probs[fn])[fn.size // 2]]), "missed"))
    if fp.size:
        chosen.append((int(fp[np.argmax(probs[fp])]), "false alarm"))
    for i in rng.choice(tn, min(2, tn.size), replace=False):
        chosen.append((int(i), "correctly quiet"))
    return chosen


def build_gallery(model_dir: Path, store: Path, web: Path, seed: int = 0) -> int:
    import zarr
    from PIL import Image

    from geoml.serving.engine import Predictor

    predictor = Predictor(model_dir)
    root = zarr.open_group(str(store), mode="r")
    idx = np.flatnonzero(root["split"][:] == SPLIT_CODES["test"])
    labels = root["label"][:][idx].astype(int)
    frames = root["frame_id"][:][idx]

    probs = np.zeros(idx.size, np.float32)
    ious = np.zeros(idx.size, np.float32)
    maps: dict[int, np.ndarray] = {}
    batch = 16
    for s in range(0, idx.size, batch):
        j = idx[s : s + batch]
        raw = {
            "phase": np.asarray(root["phase"].get_orthogonal_selection((j,)), np.float32),
            "coherence": np.asarray(root["coherence"].get_orthogonal_selection((j,))),
        }
        cls_p, seg_p = predictor.run(predictor.preprocess(raw))
        masks = np.asarray(root["mask"].get_orthogonal_selection((j,))) > 0
        for k in range(len(j)):
            pred = seg_p[k] >= predictor.threshold
            union = (pred | masks[k]).sum()
            ious[s + k] = (pred & masks[k]).sum() / union if union else 0.0
            probs[s + k] = cls_p[k]
            maps[s + k] = seg_p[k]

    rng = np.random.default_rng(seed)
    chosen = _pick(probs, labels, ious, frames, predictor.threshold, rng)
    gdir = web / "gallery"
    shutil.rmtree(gdir, ignore_errors=True)
    gdir.mkdir(parents=True)
    items = []
    for k, outcome in chosen:
        j = int(idx[k])
        uid = int(root["uid"][j])
        phase = np.asarray(root["phase"][j], np.float32)
        coherence = np.asarray(root["coherence"][j])
        rgb = phase_to_rgb(phase)
        rgb[coherence == 0] = 24
        Image.fromarray(rgb).save(gdir / f"{uid}_phase.webp", quality=88, method=6)
        Image.fromarray(_heat_rgba(maps[k], predictor.threshold)).save(
            gdir / f"{uid}_model.png", optimize=True
        )
        Image.fromarray(_outline_rgba(np.asarray(root["mask"][j]))).save(
            gdir / f"{uid}_expert.png", optimize=True
        )
        t = root["transform"][j]
        size = phase.shape[0]
        items.append(
            {
                "uid": uid,
                "frame": str(root["frame_id"][j]),
                "region": REGIONS.get(str(root["frame_id"][j]), ""),
                "primary": str(root["primary_date"][j]),
                "secondary": str(root["secondary_date"][j]),
                "label": int(labels[k]),
                "types": type_names(int(root["types"][j])),
                "probability": round(float(probs[k]), 4),
                "detected": bool(probs[k] >= predictor.threshold),
                "iou": round(float(ious[k]), 3) if labels[k] == 1 else None,
                "outcome": outcome,
                "center": [round(t[5] + t[4] * size / 2, 4), round(t[2] + t[0] * size / 2, 4)],
                "km": round(abs(t[0]) * size * 111.0, 1),
            }
        )
    pos = labels == 1
    det = probs >= predictor.threshold
    summary = {
        "windows": int(idx.size),
        "positives": int(pos.sum()),
        "true_positives": int((pos & det).sum()),
        "false_negatives": int((pos & ~det).sum()),
        "false_positives": int((~pos & det).sum()),
        "true_negatives": int((~pos & ~det).sum()),
        "threshold": predictor.threshold,
    }
    (web / "data").mkdir(parents=True, exist_ok=True)
    (web / "data" / "gallery.json").write_text(
        json.dumps({"summary": summary, "items": items}, indent=1, ensure_ascii=False),
        encoding="utf-8",
    )
    log.info("gallery: %s", summary)
    return len(items)


def build_demo(model_dir: Path, store: Path, manifest: Path, report: Path, web: Path) -> None:
    mdir = web / "model"
    mdir.mkdir(parents=True, exist_ok=True)
    for name in ("model.onnx", "model.json"):
        shutil.copy2(model_dir / name, mdir / name)
    n_pairs = build_pairs(manifest, web / "data" / "pairs.json")
    n_items = build_gallery(model_dir, store, web)
    if report.exists():
        shutil.copy2(report, web / "data" / "metrics.json")
    log.info("demo: %d pairs, %d gallery items", n_pairs, n_items)
