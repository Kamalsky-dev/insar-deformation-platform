"""Hephaestus: convert the cropped-patch archive to one Zarr datacube, and read it back.

The archive (Hephaestus_Classification.zip, 11.9 GB) holds 434k small files:

    InSARLabelled/<type>/<patch>.png   224x224 RGB rendering of the wrapped interferogram
    masks/<type>/<patch>.png           deformation mask, pixel value = deformation type
    cls_labels/<patch>.json            {"Deformation": [types], "Intensity", "Phase", ...}

Type 0 is "no deformation"; types 1-6 are kinds of deformation (Mogi, dyke, sill, ...).
The split file maps each patch to train, val or test.

`convert_hephaestus` reads the zip directly (nothing is extracted) and writes one Zarr v3
store with these variables, all indexed by `sample`:

    insar    uint8 [sample, y, x, band]   sharded: 256 samples per file, 1 sample per chunk
    mask     uint8 [sample, y, x]         1 where there is deformation
    label    int8, types (bit mask), intensity, phase, split, empty, frame_id, dates, patch_id

Sharding keeps the file count small (about 850 files instead of 434k) while one sample can
still be read on its own, which is what a shuffled DataLoader needs. The store opens with
`xarray.open_zarr` and reads the same from local disk or object storage.
"""

from __future__ import annotations

import io
import json
import logging
import zipfile
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

log = logging.getLogger(__name__)

PATCH = 224
SPLIT_CODES = {"train": 0, "val": 1, "test": 2}
UNASSIGNED = -1
# What ImageNet-pretrained encoders expect, for RGB in [0, 1].
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class _Entry:
    patch_id: str
    image: str
    label_json: str | None
    mask: str | None
    split: int


def index_archive(zip_path: Path, split_path: Path) -> list[_Entry]:
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
    images: dict[str, str] = {}
    masks: dict[str, str] = {}
    labels: dict[str, str] = {}
    for name in names:
        parts = name.split("/")
        if not name.endswith((".png", ".json")) or len(parts) < 3:
            continue
        stem = Path(name).stem
        kind = parts[-3] if name.endswith(".png") else parts[-2]
        if kind == "InSARLabelled":
            images[stem] = name
        elif kind == "masks":
            masks[stem] = name
        elif kind == "cls_labels":
            labels[stem] = name

    split_doc = json.loads(Path(split_path).read_text())
    split_of: dict[str, int] = {}
    conflicts = 0
    for split_name, by_class in split_doc.items():
        for ids in by_class.values():
            for file_name in ids:
                stem = Path(file_name).stem
                code = SPLIT_CODES[split_name]
                if split_of.get(stem, code) != code:
                    conflicts += 1
                split_of[stem] = code
    if conflicts:
        log.warning("%d patches appear in more than one split; the last one wins", conflicts)

    entries = [
        _Entry(stem, path, labels.get(stem), masks.get(stem), split_of.get(stem, UNASSIGNED))
        for stem, path in images.items()
    ]

    # Group by split so each split reads contiguous shards, then by numeric id.
    def key(e: _Entry) -> tuple[int, int, int]:
        head, _, tail = e.patch_id.partition("_")
        order = e.split if e.split != UNASSIGNED else 9
        return order, int(head) if head.isdigit() else 0, int(tail) if tail.isdigit() else -1

    entries.sort(key=key)
    return entries


_ZIP: zipfile.ZipFile | None = None


def _init_worker(zip_path: str) -> None:
    global _ZIP
    _ZIP = zipfile.ZipFile(zip_path)


def _decode_block(entries: list[_Entry]) -> dict[str, np.ndarray]:
    from PIL import Image

    assert _ZIP is not None
    n = len(entries)
    insar = np.zeros((n, PATCH, PATCH, 3), np.uint8)
    mask = np.zeros((n, PATCH, PATCH), np.uint8)
    meta = {k: np.zeros(n, np.int8) for k in ("label", "intensity", "phase", "has_mask", "empty")}
    types = np.zeros(n, np.uint8)
    text = {k: [] for k in ("frame_id", "primary_date", "secondary_date")}
    for i, e in enumerate(entries):
        img = Image.open(io.BytesIO(_ZIP.read(e.image))).convert("RGB")
        if img.size != (PATCH, PATCH):
            img = img.resize((PATCH, PATCH), Image.Resampling.NEAREST)
        insar[i] = np.asarray(img)
        meta["empty"][i] = int(insar[i].max() == 0 or insar[i].min() == 255)

        doc = json.loads(_ZIP.read(e.label_json)) if e.label_json else {}
        deformation = [int(t) for t in doc.get("Deformation", [0])]
        for t in deformation:
            if 0 < t < 8:
                types[i] |= 1 << t
        meta["label"][i] = int(any(t > 0 for t in deformation))
        meta["intensity"][i] = int(doc.get("Intensity", 0))
        meta["phase"][i] = int(doc.get("Phase", 0))
        for k in text:
            text[k].append(str(doc.get({"frame_id": "frameID"}.get(k, k), "")))

        if e.mask:
            m = np.asarray(Image.open(io.BytesIO(_ZIP.read(e.mask))).convert("L"))
            if m.shape != (PATCH, PATCH):
                m = np.asarray(Image.fromarray(m).resize((PATCH, PATCH), Image.Resampling.NEAREST))
            mask[i] = m > 0
            meta["has_mask"][i] = 1
    out = {"insar": insar, "mask": mask, "types": types, **meta}
    out.update({k: np.array(v, dtype="U24") for k, v in text.items()})
    return out


def _blocks(entries: list[_Entry], size: int) -> Iterator[tuple[int, list[_Entry]]]:
    for start in range(0, len(entries), size):
        yield start, entries[start : start + size]


def convert_hephaestus(
    zip_path: Path,
    split_path: Path,
    out_path: Path,
    workers: int = 8,
    shard: int = 256,
    limit: int | None = None,
) -> Path:
    import zarr
    from tqdm import tqdm

    entries = index_archive(zip_path, split_path)
    if limit is not None:
        entries = entries[:limit]
    n = len(entries)
    log.info("converting %d patches to %s", n, out_path)

    root = zarr.open_group(str(out_path), mode="w", zarr_format=3)
    compressor = zarr.codecs.BloscCodec(cname="zstd", clevel=3, shuffle="bitshuffle")

    def array(name, shape, dtype, dims, chunks=None, shards=None):
        return root.create_array(
            name,
            shape=shape,
            dtype=dtype,
            chunks=chunks or (shard, *shape[1:]),
            shards=shards,
            compressors=compressor,
            dimension_names=dims,
            fill_value=0 if np.dtype(dtype).kind != "U" else "",
        )

    arrays = {
        "insar": array(
            "insar",
            (n, PATCH, PATCH, 3),
            "uint8",
            ("sample", "y", "x", "band"),
            chunks=(1, PATCH, PATCH, 3),
            shards=(shard, PATCH, PATCH, 3),
        ),
        "mask": array(
            "mask",
            (n, PATCH, PATCH),
            "uint8",
            ("sample", "y", "x"),
            chunks=(1, PATCH, PATCH),
            shards=(shard, PATCH, PATCH),
        ),
    }
    for k in ("label", "intensity", "phase", "has_mask", "empty"):
        arrays[k] = array(k, (n,), "int8", ("sample",))
    arrays["types"] = array("types", (n,), "uint8", ("sample",))
    for k in ("frame_id", "primary_date", "secondary_date", "patch_id"):
        arrays[k] = array(k, (n,), "U24", ("sample",))
    arrays["split"] = array("split", (n,), "int8", ("sample",))

    arrays["split"][:] = np.array([e.split for e in entries], np.int8)
    arrays["patch_id"][:] = np.array([e.patch_id for e in entries], dtype="U24")

    with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(str(zip_path),)) as pool:
        starts, blocks = zip(*_blocks(entries, shard), strict=True) if n else ((), ())
        for start, block in tqdm(
            zip(starts, pool.map(_decode_block, blocks), strict=True),
            total=len(starts),
            desc="shards",
        ):
            end = start + len(block["label"])
            for k, v in block.items():
                arrays[k][start:end] = v

    split = arrays["split"][:]
    label = arrays["label"][:]
    empty = arrays["empty"][:]
    counts = {
        name: {
            "total": int((split == code).sum()),
            "positive": int(((split == code) & (label == 1)).sum()),
        }
        for name, code in SPLIT_CODES.items()
    }
    # Per-band mean/std of the training split, sampled, for input normalisation.
    train_idx = np.flatnonzero((split == 0) & (empty == 0))
    rng = np.random.default_rng(0)
    sample_idx = np.sort(rng.choice(train_idx, size=min(2000, train_idx.size), replace=False))
    pixels = (
        arrays["insar"].oindex[sample_idx].reshape(-1, 3) / 255.0
        if sample_idx.size
        else np.full((1, 3), 0.5)
    )
    root.attrs.update(
        {
            "source": "Hephaestus (Bountos et al., CVPRW 2022), Hephaestus_Classification.zip",
            "license": "MIT",
            "encoding": "insar is the RGB rendering of LiCSAR wrapped phase; white = no data",
            "deformation_types": {
                "1": "Mogi",
                "2": "Dyke",
                "3": "Sill",
                "4": "Spheroid",
                "5": "Earthquake",
                "6": "Unidentified",
            },
            "counts": counts,
            "n_empty": int(empty.sum()),
            "band_mean": pixels.mean(0).tolist(),
            "band_std": pixels.std(0).tolist(),
        }
    )
    log.info("done: %s, %d empty patches", counts, int(empty.sum()))
    return out_path


class HephaestusDataset(Dataset):
    """Reads one split of the Zarr store. Opens the store lazily, once per DataLoader worker."""

    def __init__(
        self,
        store: str | Path,
        split: str,
        augment=None,
        drop_empty: bool = True,
        normalize: str = "dataset",
    ) -> None:
        import zarr

        self.store = str(store)
        self.augment = augment
        root = zarr.open_group(self.store, mode="r")
        split_arr = root["split"][:]
        keep = split_arr == SPLIT_CODES[split]
        if drop_empty:
            keep &= root["empty"][:] == 0
        self.indices = np.flatnonzero(keep)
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
        insar = torch.from_numpy(np.ascontiguousarray(root["insar"][j])).permute(2, 0, 1)
        mask = torch.from_numpy(np.ascontiguousarray(root["mask"][j]))
        if self.augment is not None:
            fields = self.augment({"insar": insar, "mask": mask})
            insar, mask = fields["insar"], fields["mask"]
        x = (insar.float() / 255.0 - self.mean) / self.std
        return {
            "inputs": {"insar": x},
            "mask": mask.float().unsqueeze(0),
            "label": torch.tensor(int(self.labels[i]), dtype=torch.long),
        }
