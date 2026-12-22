"""LiCSAR selection, geometry and datacube, offline (no network)."""

import json
import zipfile

import numpy as np
import pytest
import torch

pytest.importorskip("zarr")

from geoml.config import load_config
from geoml.data import build_dataset
from geoml.data.licsar import (
    Item,
    LicsarDataset,
    _window_origin,
    annotation_scale,
    convert_licsar,
    multilook,
    rasterize,
    select_interferograms,
)

SQUARE = [100.0, 100.0, 120.0, 100.0, 120.0, 120.0, 100.0, 120.0]  # preview pixels


def _annotation(uid, frame, positive, polygons=(), **flags):
    return {
        "uniqueID": uid,
        "frameID": frame,
        "primary_date": "20200101",
        "secondary_date": "20200113",
        "corrupted": flags.get("corrupted", 0),
        "no_info": 0,
        "label": ["Deformation"] if positive else ["Non_Deformation"],
        "activity_type": ["Sill"] if positive else [],
        "segmentation_mask": list(polygons),
        "is_crowd": int(len(polygons) > 1),
    }


@pytest.fixture
def annotations(tmp_path):
    docs = []
    uid = 1
    for frame in ("111A_TRAIN_000000", "222D_HELD_000000"):
        for k in range(12):
            positive = k < 4
            docs.append(_annotation(uid, frame, positive, [SQUARE] if positive else []))
            uid += 1
    docs.append(_annotation(uid, "111A_TRAIN_000000", False, corrupted=1))
    docs.append(_annotation(uid + 1, "111A_TRAIN_000000", True))  # positive, no polygon
    zip_path = tmp_path / "annotations_hephaestus.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for d in docs:
            zf.writestr(f"annotations/{d['uniqueID']}.json", json.dumps(d))
    # The public split lists patches; the held-out frame's patches are in val and test.
    split = {"train": {"0": ["1_0.png"]}, "val": {"0": ["13_0.png"]}, "test": {"1": ["14.png"]}}
    split_path = tmp_path / "train_test_split.json"
    split_path.write_text(json.dumps(split))
    return zip_path, split_path


def test_selection_and_split(annotations):
    items, anchors = select_interferograms(*annotations, train_negatives=5, heldout_negatives=6)
    by = {(it.split, it.label): 0 for it in items}
    for it in items:
        by[(it.split, it.label)] += 1
    assert by[("train", 1)] == 4 and by[("train", 0)] == 5  # positive without polygon skipped
    assert by[("val", 1)] + by[("test", 1)] == 4 and by[("val", 1)] == 2
    assert by[("val", 0)] + by[("test", 0)] == 6
    assert all(it.frame == "222D_HELD_000000" for it in items if it.split != "train")
    assert all(it.uid != 25 for it in items)  # corrupted
    assert anchors["111A_TRAIN_000000"][0] == [110.0, 110.0]
    assert all(it.types == 1 << 3 for it in items if it.label)  # Sill
    again, _ = select_interferograms(*annotations, train_negatives=5, heldout_negatives=6)
    assert [it.uid for it in again] == [it.uid for it in items]  # seeded


def test_multilook_ignores_no_data():
    phase = np.full((4, 4), 3.0, np.float32)
    phase[0, 0] = -3.0  # no data below; must not pull the average
    coherence = np.full((4, 4), 200, np.uint8)
    coherence[0, 0] = 0
    p, c = multilook(phase, coherence, 2)
    assert p.shape == (2, 2) and np.allclose(p, 3.0, atol=1e-5)
    assert c[0, 0] == 200
    # Phase near +pi and -pi is one angle: the complex mean stays at pi, not 0.
    p, _ = multilook(np.array([[3.1, -3.1], [3.1, -3.1]], np.float32), np.full((2, 2), 9), 2)
    assert abs(abs(p[0, 0]) - np.pi) < 1e-3


def test_rasterize_and_window_keep_polygon_inside():
    item = Item(1, "111A_X", "20200101", "20200113", 1, 0, "train", polygons=[SQUARE])
    width = height = 1000  # preview is 300 x 300, so the scale is 1000 / 300
    for uid in range(20):
        item.uid = uid
        col0, row0 = _window_origin(item, [], width, height, window=256, jitter=200)
        mask = rasterize(item.polygons, width / 300, col0, row0, factor=2, size=128)
        side = 20 * (1000 / 300) / 2  # polygon side on the multilooked grid
        assert abs(mask.sum() - side**2) / side**2 < 0.2  # whole polygon inside
        assert 0 <= col0 <= width - 256 and 0 <= row0 <= height - 256


def test_annotation_scale_ignores_regenerated_previews():
    # Polygons were drawn on 30 % previews: a 2796-pixel-wide GeoTIFF had an 839-pixel
    # preview, whatever size CEDA serves today (some are full size or capped at 400 px).
    assert annotation_scale(2796) == 2796 / 839
    assert annotation_scale(1000) == 1000 / 300


def _fake_cache(tmp_path, n=6, size=64):
    rng = np.random.default_rng(0)
    items = []
    for i in range(n):
        split = ("train", "train", "train", "train", "val", "test")[i]
        it = Item(i + 1, "111A_X", "20200101", f"2020011{i}", i % 2, 0, split)
        items.append(it)
        mask = np.zeros((size, size), np.uint8)
        if it.label:
            mask[20:30, 20:30] = 1
        path = tmp_path / "cache" / it.frame / f"{it.uid}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            phase=rng.uniform(-np.pi, np.pi, (size, size)).astype(np.float16),
            coherence=rng.integers(1, 255, (size, size), dtype=np.uint8),
            insar=rng.integers(0, 255, (size, size, 3), dtype=np.uint8),
            mask=mask,
            origin=np.array([0, 0, 500, 500], np.int32),
            transform=np.array([0.002, 0, 10.0, 0, -0.002, 5.0]),
        )
    from dataclasses import asdict

    doc = {"window": size * 2, "factor": 2, "items": [asdict(it) for it in items], "anchors": {}}
    (tmp_path / "manifest.json").write_text(json.dumps(doc))
    return convert_licsar(tmp_path, tmp_path / "licsar.zarr", shard=4)


def test_convert_and_dataset(tmp_path):
    import xarray as xr

    store = _fake_cache(tmp_path)
    ds = xr.open_zarr(str(store), consolidated=False)
    assert ds["phase"].dims == ("sample", "y", "x")
    train = LicsarDataset(store, "train", inputs=("phase", "coherence", "insar"))
    assert len(train) == 4 and int(train.labels.sum()) == 2
    s = train[1]
    assert s["inputs"]["phase"].shape == (2, 64, 64)
    assert s["inputs"]["coherence"].shape == (1, 64, 64)
    assert s["inputs"]["insar"].shape == (3, 64, 64)
    assert s["mask"].sum() == 100 and s["label"].item() == 1
    torch.testing.assert_close(
        s["inputs"]["phase"].pow(2).sum(0), torch.ones(64, 64), atol=1e-3, rtol=0
    )
    only_rgb = LicsarDataset(store, "val", inputs=("insar",))
    assert set(only_rgb[0]["inputs"]) == {"insar"}

    cfg = load_config(
        None,
        ["data.kind=licsar", f"data.root={store.as_posix()}", "data.image_size=64"],
    )
    augmented = build_dataset(cfg.data, "train")[1]
    assert augmented["mask"].sum() == 100  # augmentation moves the mask, never loses it


def test_repo_configs_load():
    for name in ("licsar-rgb", "licsar-phase"):
        cfg = load_config(f"configs/{name}.yaml")
        assert cfg.data.kind == "licsar"
        assert {m.name for m in cfg.model.modalities} == set(cfg.data.inputs)
