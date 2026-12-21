"""Conversion and loading, on a small fake archive with the real Hephaestus layout."""

import io
import json
import zipfile

import numpy as np
import pytest
import torch
from PIL import Image

pytest.importorskip("zarr")

from geoml.config import load_config
from geoml.data import build_dataset
from geoml.data.hephaestus import HephaestusDataset, convert_hephaestus, index_archive
from geoml.training.trainer import build_sampler

ROOT = "Hephaestus_Classification"


def _png(array: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(array).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def fake_archive(tmp_path):
    rng = np.random.default_rng(0)
    zip_path = tmp_path / "Hephaestus_Classification.zip"
    split = {"train": {"0": [], "1": []}, "val": {"0": [], "1": []}, "test": {"0": [], "1": []}}
    patches = (
        [(f"{i}_{k}", 0, "train") for i in range(10, 13) for k in range(3)]
        + [("20", 3, "train"), ("21_1", 1, "train"), ("30_0", 0, "val"), ("31", 2, "val")]
        + [("40_0", 0, "test"), ("41", 3, "test"), ("50_0", 0, "nowhere")]
    )
    with zipfile.ZipFile(zip_path, "w") as zf:
        for stem, dtype, split_name in patches:
            image = rng.integers(0, 255, (224, 224, 3), dtype=np.uint8)
            if stem == "12_2":
                image[:] = 0  # an empty patch, as in the real data
            zf.writestr(f"{ROOT}/InSARLabelled/{dtype}/{stem}.png", _png(image))
            label = {
                "Deformation": [dtype],
                "Intensity": int(dtype > 0),
                "Phase": int(dtype > 0),
                "frameID": "124D_05291_081406",
                "primary_date": "20181128",
                "secondary_date": "20181204",
            }
            zf.writestr(f"{ROOT}/cls_labels/{stem}.json", json.dumps(label))
            if dtype:
                mask = np.zeros((224, 224), np.uint8)
                mask[100:120, 50:90] = dtype
                zf.writestr(f"{ROOT}/masks/{dtype}/{stem}.png", _png(mask))
            if split_name in split:
                split[split_name][str(int(dtype > 0))].append(f"{stem}.json")
    split_path = tmp_path / "train_test_split.json"
    split_path.write_text(json.dumps(split))
    return zip_path, split_path


def test_index_archive_groups_by_split(fake_archive):
    entries = index_archive(*fake_archive)
    assert len(entries) == 16
    order = [e.split if e.split >= 0 else 9 for e in entries]
    assert order == sorted(order)
    positive = next(e for e in entries if e.patch_id == "20")
    assert positive.mask is not None and positive.label_json is not None


def test_convert_and_read(fake_archive, tmp_path):
    import xarray as xr
    import zarr

    out = convert_hephaestus(*fake_archive, tmp_path / "h.zarr", workers=2, shard=4)

    root = zarr.open_group(str(out), mode="r")
    counts = root.attrs["counts"]
    assert counts["train"] == {"total": 11, "positive": 2}
    assert counts["val"] == {"total": 2, "positive": 1}
    assert root.attrs["n_empty"] == 1
    assert int(root["types"][:].max()) == 1 << 3

    ds = xr.open_zarr(str(out), consolidated=False)  # readable as a labelled datacube
    assert ds["insar"].dims == ("sample", "y", "x", "band")

    train = HephaestusDataset(out, "train")
    assert len(train) == 10  # the empty patch is dropped
    assert int(train.labels.sum()) == 2
    sample = train[int(np.flatnonzero(train.labels)[0])]
    assert sample["inputs"]["insar"].shape == (3, 224, 224)
    assert sample["mask"].shape == (1, 224, 224) and sample["mask"].sum() == 20 * 40
    assert sample["label"].item() == 1

    imagenet = HephaestusDataset(out, "train", normalize="imagenet")
    torch.testing.assert_close(imagenet.mean.flatten(), torch.tensor([0.485, 0.456, 0.406]))
    assert not torch.equal(imagenet.mean, train.mean)
    with pytest.raises(ValueError):
        HephaestusDataset(out, "train", normalize="nope")


def test_registry_and_balanced_sampler(fake_archive, tmp_path):
    out = convert_hephaestus(*fake_archive, tmp_path / "h.zarr", workers=1, shard=4)
    cfg = load_config(
        "configs/hephaestus.yaml",
        [
            f"data.root={out.as_posix()}",
            "train.positive_fraction=0.5",
            "train.samples_per_epoch=2000",
        ],
    )
    train = build_dataset(cfg.data, "train")
    torch.manual_seed(0)
    picks = np.array(list(build_sampler(train, cfg)))
    assert len(picks) == 2000
    assert 0.4 < train.labels[picks].mean() < 0.6
