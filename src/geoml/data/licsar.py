"""True wrapped phase and coherence from LiCSAR for the Hephaestus annotations.

Hephaestus annotates LiCSAR interferograms: each annotation names a frame and a date pair,
and gives deformation polygons in pixels of the frame's PNG preview (`*.geo.diff.png`).
LiCSAR serves the same interferogram as GeoTIFFs on the CEDA archive:

    https://data.ceda.ac.uk/neodc/comet/data/licsar_products/<track>/<frame>/<pair>/
        <pair>.geo.diff_pha.tif   wrapped phase, float32 radians, 0 = no data
        <pair>.geo.cc.tif         coherence, uint8 0-255, 0 = no data
        <pair>.geo.diff.png       the preview the annotators drew on

The preview is the GeoTIFF scaled to 30 % (`round(0.3 * width)`), so polygons map onto the
GeoTIFF grid by the ratio of the two sizes. That was checked by eye on a Sierra Negra sill:
the polygon sits on the fringes in the true phase.

Two steps, both resumable:

1. `fetch_licsar` picks the interferograms (all positives, a seeded sample of negatives),
   then reads a square window around the volcano from each GeoTIFF over HTTP (only the
   rows of the window are transferred) and caches one small `.npz` per interferogram.
2. `convert_licsar` stacks the cache into one Zarr v3 datacube:

    phase      float16 [sample, y, x]        wrapped phase after multilooking, radians
    coherence  uint8   [sample, y, x]        0-255, 0 = no data
    insar      uint8   [sample, y, x, band]  the PNG preview on the same grid (RGB baseline)
    mask       uint8   [sample, y, x]        1 inside an annotated deformation polygon
    label, types, split, frame_id, primary_date, secondary_date, uid, transform

Windows: a positive's window is centred on its polygons; a negative's on a polygon centre
drawn from its frame (the frame centre when the frame has no polygons), so negatives show
the same volcanoes. Both get a random shift so deformation is not always in the middle.

Split: the public Hephaestus split holds out three frames; their interferograms go to val
and test (half each, stratified by label, whole interferograms so the two never share one).
The other 35 frames are training data.
"""

from __future__ import annotations

import io
import json
import logging
import math
import random
import time
import urllib.error
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from geoml.data.hephaestus import IMAGENET_MEAN, IMAGENET_STD, SPLIT_CODES
from geoml.data.transforms import encode_phase

log = logging.getLogger(__name__)

CEDA = "https://data.ceda.ac.uk/neodc/comet/data/licsar_products"
# The Hephaestus polygons were drawn on LiCSAR previews that are the GeoTIFF at 30 %
# (licsar_proc bin/bashlib/create_preview_wrapped). Since 2026-08-21 LiCSAR caps preview
# width, and some previews on CEDA have been regenerated, so the served PNG can no longer be
# trusted for the polygon scale: always take it from `annotation_scale`.
PREVIEW_SCALE = 0.3
TYPE_BITS = {"Mogi": 1, "Dyke": 2, "Sill": 3, "Spheroid": 4, "Earthquake": 5, "Unidentified": 6}
GDAL_ENV = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
    "GDAL_HTTP_MAX_RETRY": "3",
    "GDAL_HTTP_RETRY_DELAY": "2",
    "GDAL_HTTP_USERAGENT": "geoml-licsar",
}


@dataclass
class Item:
    uid: int
    frame: str
    primary: str
    secondary: str
    label: int
    types: int
    split: str
    polygons: list[list[float]] = field(default_factory=list)  # preview pixels, x y x y ...

    @property
    def pair(self) -> str:
        return f"{self.primary}_{self.secondary}"

    def url(self, suffix: str) -> str:
        return f"{CEDA}/{int(self.frame[:3])}/{self.frame}/{self.pair}/{self.pair}.geo.{suffix}"


# --------------------------------------------------------------------------- selection


def _polygons(doc: dict) -> list[list[float]]:
    polys = doc.get("segmentation_mask") or []
    if polys and not isinstance(polys[0], list):
        polys = [polys]
    return [p for p in polys if len(p) >= 6]


def _held_out_frames(split_path: Path, frame_of_uid: dict[int, str]) -> set[str]:
    doc = json.loads(Path(split_path).read_text())
    frames = set()
    for name in ("val", "test"):
        for ids in doc[name].values():
            for f in ids:
                uid = Path(f).stem.split("_")[0]
                if uid.isdigit() and int(uid) in frame_of_uid:
                    frames.add(frame_of_uid[int(uid)])
    return frames


def select_interferograms(
    annotations_zip: Path,
    split_path: Path,
    train_negatives: int,
    heldout_negatives: int,
    seed: int = 0,
) -> tuple[list[Item], dict[str, list[list[float]]]]:
    """All usable positives plus a seeded sample of negatives, with a split for each.

    Returns the items and, per frame, the polygon centres (preview pixels) that negatives
    use as window anchors. Annotations flagged corrupted or "no info" are skipped, and so
    are positives without a polygon (there is nothing to locate them by).
    """
    with zipfile.ZipFile(annotations_zip) as zf:
        docs = [json.loads(zf.read(n)) for n in zf.namelist() if n.endswith(".json")]
    docs.sort(key=lambda d: int(d["uniqueID"]))
    held_out = _held_out_frames(split_path, {int(d["uniqueID"]): d["frameID"] for d in docs})

    anchors: dict[str, list[list[float]]] = defaultdict(list)
    positives, negatives = [], []
    for d in docs:
        if d.get("corrupted") or d.get("no_info"):
            continue
        polys = _polygons(d)
        positive = any(lab != "Non_Deformation" for lab in d["label"])
        types = 0
        for t in d.get("activity_type") or []:
            types |= 1 << TYPE_BITS.get(t, 6)
        if "Earthquake" in d["label"]:
            types |= 1 << TYPE_BITS["Earthquake"]
        item = Item(
            uid=int(d["uniqueID"]),
            frame=d["frameID"],
            primary=d["primary_date"],
            secondary=d["secondary_date"],
            label=int(positive),
            types=types,
            split="heldout" if d["frameID"] in held_out else "train",
            polygons=polys if positive else [],
        )
        for p in polys:
            anchors[item.frame].append([float(np.mean(p[0::2])), float(np.mean(p[1::2]))])
        if positive and polys:
            positives.append(item)
        elif not positive:
            negatives.append(item)

    rng = random.Random(seed)
    chosen = list(positives)
    for split, n in (("train", train_negatives), ("heldout", heldout_negatives)):
        pool = [it for it in negatives if it.split == split]
        chosen += rng.sample(pool, min(n, len(pool)))

    # Held-out interferograms: half to val, half to test, stratified by label.
    for label in (0, 1):
        group = [it for it in chosen if it.split == "heldout" and it.label == label]
        rng.shuffle(group)
        for i, it in enumerate(group):
            it.split = "val" if i % 2 == 0 else "test"
    chosen.sort(key=lambda it: (SPLIT_CODES[it.split], it.frame, it.pair, it.uid))
    return chosen, dict(anchors)


# --------------------------------------------------------------------------- fetching


def annotation_scale(width: int) -> float:
    """GeoTIFF pixels per preview pixel for the previews the polygons were drawn on."""
    return width / round(PREVIEW_SCALE * width)


def _window_origin(
    item: Item,
    anchors: list[list[float]],
    width: int,
    height: int,
    window: int,
    jitter: int,
) -> tuple[int, int]:
    """Top-left corner (col, row) of the window in GeoTIFF pixels."""
    rng = random.Random(item.uid)
    s = annotation_scale(width)
    if item.polygons:
        xs = np.concatenate([np.asarray(p[0::2]) for p in item.polygons])
        ys = np.concatenate([np.asarray(p[1::2]) for p in item.polygons])
        cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
        # Keep the whole bounding box inside the window while shifting it.
        half_w = (xs.max() - xs.min()) * s / 2
        half_h = (ys.max() - ys.min()) * s / 2
        jx = max(0.0, min(jitter, window / 2 - half_w - 8))
        jy = max(0.0, min(jitter, window / 2 - half_h - 8))
    elif anchors:
        cx, cy = rng.choice(anchors)
        jx = jy = jitter
    else:
        cx, cy = round(PREVIEW_SCALE * width) / 2, round(PREVIEW_SCALE * height) / 2
        jx = jy = jitter
    col = (cx + 0.5) * s - 0.5 + rng.uniform(-jx, jx)
    row = (cy + 0.5) * s - 0.5 + rng.uniform(-jy, jy)
    col0 = round(col - window / 2)
    row0 = round(row - window / 2)
    col0 = min(max(col0, 0), max(width - window, 0))
    row0 = min(max(row0, 0), max(height - window, 0))
    return col0, row0


def multilook(phase: np.ndarray, coherence: np.ndarray, factor: int) -> tuple[np.ndarray, ...]:
    """Average `factor x factor` blocks: complex mean for phase, plain mean for coherence.

    Pixels with coherence 0 (no data) are left out of both averages.
    """
    h, w = phase.shape[0] // factor, phase.shape[1] // factor
    valid = coherence[: h * factor, : w * factor] > 0
    z = np.exp(1j * phase[: h * factor, : w * factor]) * valid
    z = z.reshape(h, factor, w, factor).sum(axis=(1, 3))
    n = valid.reshape(h, factor, w, factor).sum(axis=(1, 3))
    c = (coherence[: h * factor, : w * factor] * valid).reshape(h, factor, w, factor).sum((1, 3))
    out_phase = np.where(n > 0, np.angle(z), 0.0).astype(np.float32)
    out_coh = np.where(n > 0, np.round(c / np.maximum(n, 1)), 0).astype(np.uint8)
    return out_phase, out_coh


def rasterize(
    polygons: list[list[float]], scale: float, col0: int, row0: int, factor: int, size: int
) -> np.ndarray:
    """Polygons in preview pixels -> mask on the multilooked window grid."""
    from PIL import Image, ImageDraw

    img = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(img)
    for p in polygons:
        xs = ((np.asarray(p[0::2]) + 0.5) * scale - col0) / factor - 0.5
        ys = ((np.asarray(p[1::2]) + 0.5) * scale - row0) / factor - 0.5
        draw.polygon(list(zip(xs.tolist(), ys.tolist(), strict=True)), fill=1)
    return np.asarray(img, dtype=np.uint8)


def _get(url: str, retries: int = 3) -> bytes:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "geoml-licsar"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise
            if attempt == retries - 1:
                raise
        except OSError:
            if attempt == retries - 1:
                raise
        time.sleep(2 * (attempt + 1))
    raise RuntimeError("unreachable")


def fetch_one(
    item: Item,
    anchors: list[list[float]],
    out: Path,
    window: int = 768,
    factor: int = 2,
    jitter: int = 192,
) -> str:
    """Read one interferogram's window and cache it.

    Returns "ok", "cached", "missing" (not on CEDA) or "regenerated": the served preview is
    not the 30 % image the polygons were drawn on, which means LiCSAR has reprocessed the
    product since annotation (some even changed footprint), so the labels cannot be placed
    on today's GeoTIFF with confidence and the interferogram is skipped.
    """
    import rasterio
    from PIL import Image
    from rasterio.windows import Window

    if out.exists():
        return "cached"
    try:
        with rasterio.Env(**GDAL_ENV):
            with rasterio.open("/vsicurl/" + item.url("diff_pha.tif")) as src:
                width, height = src.width, src.height
                col0, row0 = _window_origin(item, anchors, width, height, window, jitter)
                win = Window(col0, row0, window, window)
                phase = src.read(1, window=win, boundless=True, fill_value=0).astype(np.float32)
                transform = src.window_transform(win)
            with rasterio.open("/vsicurl/" + item.url("cc.tif")) as src:
                if (src.width, src.height) != (width, height):
                    raise ValueError("phase and coherence grids differ")
                coherence = src.read(1, window=win, boundless=True, fill_value=0)
        preview = Image.open(io.BytesIO(_get(item.url("diff.png")))).convert("RGB")
    except (urllib.error.HTTPError, rasterio.errors.RasterioIOError) as e:
        if isinstance(e, urllib.error.HTTPError) and e.code != 404:
            raise
        if isinstance(e, rasterio.errors.RasterioIOError) and "404" not in str(e):
            raise
        return "missing"

    expected = (round(PREVIEW_SCALE * width), round(PREVIEW_SCALE * height))
    if any(abs(a - b) > 1 for a, b in zip(preview.size, expected, strict=True)):
        return "regenerated"
    phase, coherence = multilook(phase, coherence.astype(np.uint8), factor)
    size = window // factor
    # The RGB crop uses the served preview's own size, which can differ from 30 % by a
    # rounding pixel; the polygons use the scale they were drawn at.
    scale = width / preview.size[0]
    box = (col0 / scale, row0 / scale, (col0 + window) / scale, (row0 + window) / scale)
    rgb = np.asarray(
        preview.transform((size, size), Image.Transform.EXTENT, box, Image.Resampling.NEAREST)
    )
    mask = rasterize(item.polygons, annotation_scale(width), col0, row0, factor, size)
    t = transform * transform.scale(factor, factor)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        phase=phase.astype(np.float16),
        coherence=coherence,
        insar=rgb,
        mask=mask,
        origin=np.array([row0, col0, height, width], np.int32),
        transform=np.array([t.a, t.b, t.c, t.d, t.e, t.f]),
    )
    tmp.replace(out)
    return "ok"


def fetch_licsar(
    annotations_zip: Path,
    split_path: Path,
    out_dir: Path,
    train_negatives: int = 2500,
    heldout_negatives: int = 1500,
    window: int = 768,
    factor: int = 2,
    workers: int = 8,
    limit: int | None = None,
    seed: int = 0,
) -> Path:
    """Select interferograms, then fetch and cache a window of each. Safe to rerun."""
    from tqdm import tqdm

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists():
        doc = json.loads(manifest_path.read_text())
        items = [Item(**it) for it in doc["items"]]
        anchors = doc["anchors"]
        window, factor = doc["window"], doc["factor"]
        log.info("resuming from %s (%d interferograms)", manifest_path, len(items))
    else:
        items, anchors = select_interferograms(
            annotations_zip, split_path, train_negatives, heldout_negatives, seed
        )
        manifest_path.write_text(
            json.dumps(
                {
                    "window": window,
                    "factor": factor,
                    "seed": seed,
                    "items": [asdict(it) for it in items],
                    "anchors": anchors,
                }
            )
        )
    todo = items[:limit] if limit is not None else items
    status: dict[str, int] = defaultdict(int)
    missing = []
    regenerated = []
    with ThreadPoolExecutor(workers) as pool:
        futures = {
            pool.submit(
                fetch_one,
                it,
                anchors.get(it.frame, []),
                out_dir / "cache" / it.frame / f"{it.uid}.npz",
                window,
                factor,
            ): it
            for it in todo
        }
        for fut in tqdm(as_completed(futures), total=len(futures), desc="interferograms"):
            it = futures[fut]
            try:
                result = fut.result()
            except Exception as e:  # keep going; a rerun retries the failures
                log.warning("%s %s failed: %s", it.frame, it.pair, e)
                result = "failed"
            status[result] += 1
            if result == "missing":
                missing.append(it.uid)
            elif result == "regenerated":
                regenerated.append(it.uid)
    (out_dir / "missing.json").write_text(json.dumps(sorted(missing)))
    if regenerated or limit is None:
        (out_dir / "regenerated.json").write_text(json.dumps(sorted(regenerated)))
    log.info("fetch done: %s", dict(status))
    if status.get("failed"):
        log.warning("%d interferograms failed; rerun to retry them", status["failed"])
    return out_dir


# --------------------------------------------------------------------------- datacube


def convert_licsar(src_dir: Path, out_path: Path, shard: int = 64) -> Path:
    """Stack the cached windows into one Zarr v3 datacube."""
    import zarr
    from tqdm import tqdm

    doc = json.loads((src_dir / "manifest.json").read_text())
    items = [Item(**it) for it in doc["items"]]
    cached = [(it, src_dir / "cache" / it.frame / f"{it.uid}.npz") for it in items]
    cached = [(it, p) for it, p in cached if p.exists()]
    n = len(cached)
    if not n:
        raise FileNotFoundError(f"no cached interferograms under {src_dir / 'cache'}")
    size = doc["window"] // doc["factor"]
    log.info("writing %d of %d interferograms to %s", n, len(items), out_path)

    root = zarr.open_group(str(out_path), mode="w", zarr_format=3)
    codec = zarr.codecs.BloscCodec(cname="zstd", clevel=3, shuffle="bitshuffle")

    def image(name, dtype, extra=()):
        shape = (n, size, size, *extra)
        dims = ("sample", "y", "x", *(["band"] if extra else []))
        return root.create_array(
            name,
            shape=shape,
            dtype=dtype,
            chunks=(1, size, size, *extra),
            shards=(shard, size, size, *extra),
            compressors=codec,
            dimension_names=dims,
            fill_value=0,
        )

    arrays = {
        "phase": image("phase", "float16"),
        "coherence": image("coherence", "uint8"),
        "insar": image("insar", "uint8", (3,)),
        "mask": image("mask", "uint8"),
    }
    labels = np.zeros(n, np.int8)
    transforms = np.zeros((n, 6), np.float64)
    origins = np.zeros((n, 4), np.int32)
    for start in tqdm(range(0, n, shard), desc="shards"):
        block = cached[start : start + shard]
        data = []
        for _, path in block:
            with np.load(path) as f:
                data.append({k: f[k] for k in f.files})
        for k, arr in arrays.items():
            arr[start : start + len(block)] = np.stack([d[k] for d in data])
        for j, d in enumerate(data):
            # The window may cut a polygon off; the label follows what is inside it.
            labels[start + j] = int(d["mask"].any())
            transforms[start + j] = d["transform"]
            origins[start + j] = d["origin"]

    def vector(name, values, dtype, dims=("sample",)):
        arr = root.create_array(
            name,
            shape=values.shape,
            dtype=dtype,
            chunks=values.shape,
            compressors=codec,
            dimension_names=dims,
            fill_value=0 if np.dtype(dtype).kind != "U" else "",
        )
        arr[...] = values

    vector("label", labels, "int8")
    vector("types", np.array([it.types for it, _ in cached], np.uint8), "uint8")
    vector("split", np.array([SPLIT_CODES[it.split] for it, _ in cached], np.int8), "int8")
    vector("uid", np.array([it.uid for it, _ in cached], np.int32), "int32")
    for name, get in (
        ("frame_id", lambda it: it.frame),
        ("primary_date", lambda it: it.primary),
        ("secondary_date", lambda it: it.secondary),
    ):
        vector(name, np.array([get(it) for it, _ in cached], dtype="U24"), "U24")
    vector("transform", transforms, "float64", ("sample", "affine"))
    vector("origin", origins, "int32", ("sample", "rowcol_hw"))

    split = np.array([SPLIT_CODES[it.split] for it, _ in cached])
    counts = {
        name: {
            "total": int((split == code).sum()),
            "positive": int(((split == code) & (labels == 1)).sum()),
        }
        for name, code in SPLIT_CODES.items()
    }
    train_idx = np.flatnonzero(split == 0)
    rng = np.random.default_rng(0)
    sample = np.sort(rng.choice(train_idx, size=min(500, train_idx.size), replace=False))
    rgb = arrays["insar"].oindex[sample].reshape(-1, 3) / 255.0
    coh = arrays["coherence"].oindex[sample].astype(np.float32) / 255.0
    root.attrs.update(
        {
            "source": "COMET LiCSAR interferograms (contains modified Copernicus Sentinel-1 "
            "data) for the Hephaestus annotations (Bountos et al., CVPRW 2022)",
            "crs": "EPSG:4326",
            "window_pixels": doc["window"],
            "multilook": doc["factor"],
            "deformation_types": {str(v): k for k, v in TYPE_BITS.items()},
            "counts": counts,
            "band_mean": rgb.mean(0).tolist(),
            "band_std": rgb.std(0).tolist(),
            "coherence_mean": float(coh.mean()),
            "coherence_std": float(coh.std()),
        }
    )
    log.info("done: %s", counts)
    return out_path


# --------------------------------------------------------------------------- dataset


class LicsarDataset(Dataset):
    """Windows from the LiCSAR datacube, as named modalities for the fusion network.

    `inputs` picks what each sample carries: "phase" (sin, cos of the wrapped phase),
    "coherence" (standardised) and "insar" (the RGB preview, normalised like Hephaestus).
    """

    def __init__(
        self,
        store: str | Path,
        split: str,
        inputs: tuple[str, ...] = ("phase", "coherence"),
        augment=None,
        normalize: str = "dataset",
    ) -> None:
        import zarr

        unknown = set(inputs) - {"phase", "coherence", "insar"}
        if unknown:
            raise ValueError(f"unknown LiCSAR inputs {sorted(unknown)}")
        self.store = str(store)
        self.inputs = tuple(inputs)
        self.augment = augment
        root = zarr.open_group(self.store, mode="r")
        self.indices = np.flatnonzero(root["split"][:] == SPLIT_CODES[split])
        self.labels = root["label"][:][self.indices].astype(np.int64)
        attrs = root.attrs.asdict()
        if normalize == "imagenet":
            mean, std = IMAGENET_MEAN, IMAGENET_STD
        elif normalize == "dataset":
            mean, std = attrs.get("band_mean", [0.5] * 3), attrs.get("band_std", [0.25] * 3)
        else:
            raise ValueError(f"unknown normalize {normalize!r}")
        self.mean = torch.tensor(mean, dtype=torch.float32)[:, None, None]
        self.std = torch.tensor(std, dtype=torch.float32)[:, None, None]
        self.coh_mean = float(attrs.get("coherence_mean", 0.5))
        self.coh_std = float(attrs.get("coherence_std", 0.25)) or 1.0
        self._root = None

    def __len__(self) -> int:
        return len(self.indices)

    def _open(self):
        if self._root is None:
            import zarr

            self._root = zarr.open_group(self.store, mode="r")
        return self._root

    def __getitem__(self, i: int) -> dict:
        root = self._open()
        j = int(self.indices[i])
        fields: dict[str, torch.Tensor] = {
            "mask": torch.from_numpy(np.asarray(root["mask"][j])),
        }
        if "phase" in self.inputs:
            fields["phase"] = torch.from_numpy(np.asarray(root["phase"][j], dtype=np.float32))
        if "coherence" in self.inputs:
            fields["coherence"] = torch.from_numpy(np.asarray(root["coherence"][j]))
        if "insar" in self.inputs:
            fields["insar"] = torch.from_numpy(np.asarray(root["insar"][j])).permute(2, 0, 1)
        if self.augment is not None:
            fields = self.augment(fields)

        inputs: dict[str, torch.Tensor] = {}
        if "phase" in fields:
            inputs["phase"] = encode_phase(fields["phase"].float())
        if "coherence" in fields:
            c = fields["coherence"].float() / 255.0
            inputs["coherence"] = ((c - self.coh_mean) / self.coh_std).unsqueeze(0)
        if "insar" in fields:
            inputs["insar"] = (fields["insar"].float() / 255.0 - self.mean) / self.std
        return {
            "inputs": inputs,
            "mask": fields["mask"].float().unsqueeze(0),
            "label": torch.tensor(int(self.labels[i]), dtype=torch.long),
        }


def phase_to_rgb(phase: np.ndarray) -> np.ndarray:
    """Cyclic colouring for previews: phase -> hue."""
    hue = (phase + math.pi) / (2 * math.pi)
    k = (np.array([5.0, 3.0, 1.0]) + hue[..., None] * 6) % 6
    rgb = 1 - np.clip(np.minimum(k, 4 - k), 0, 1)
    return (rgb * 255).astype(np.uint8)
