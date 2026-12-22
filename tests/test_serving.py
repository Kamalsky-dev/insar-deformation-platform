"""ONNX export parity, the inference engine and the HTTP API, on a tiny model (CPU only)."""

import json

import numpy as np
import pytest
import torch

pytest.importorskip("onnxruntime")
pytest.importorskip("onnxscript")
pytest.importorskip("fastapi")
pytest.importorskip("rasterio")

from fastapi.testclient import TestClient
from rasterio.io import MemoryFile
from rasterio.transform import from_origin

from geoml.config import ExperimentConfig
from geoml.models import build_model
from geoml.serving.app import create_app
from geoml.serving.engine import Predictor, _feather
from geoml.serving.export import export_onnx

TILE = 64
ATTRS = {"coherence_mean": 0.3, "coherence_std": 0.2, "multilook": 2}


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("serving")
    cfg = ExperimentConfig.model_validate(
        {
            "data": {"kind": "licsar", "image_size": TILE, "inputs": ["phase", "coherence"]},
            "model": {
                "widths": [16, 32, 64, 64],
                "depths": [1, 1, 1, 1],
                "decoder_dim": 16,
                "modality_dropout": 0.0,
            },
            "tracking": {"run_name": "tiny-test"},
        }
    )
    torch.manual_seed(0)
    model = build_model(cfg.model)
    ckpt = tmp / "best.pt"
    torch.save(
        {"model": model.state_dict(), "config": cfg.model_dump(mode="json"), "threshold": 0.5},
        ckpt,
    )
    return export_onnx(ckpt, tmp / "model", store_attrs=ATTRS)


def test_export_writes_card_and_matches_pytorch(model_dir):
    card = json.loads((model_dir / "model.json").read_text())
    assert [i["name"] for i in card["inputs"]] == ["phase", "coherence"]
    assert card["parity_max_abs_diff"] < 1e-3
    assert card["preprocessing"]["coherence"]["mean"] == 0.3
    assert card["tile"] == TILE and card["multilook"] == 2 and card["run_name"] == "tiny-test"


def test_preprocessing_matches_training_dataset(model_dir, tmp_path):
    from geoml.data.licsar import LicsarDataset
    from test_licsar import _fake_cache

    store = _fake_cache(tmp_path, size=TILE)
    ds = LicsarDataset(store, "train", inputs=("phase", "coherence"))
    predictor = Predictor(model_dir)
    predictor.card["preprocessing"]["coherence"].update(mean=ds.coh_mean, std=ds.coh_std)

    import zarr

    root = zarr.open_group(str(store), mode="r")
    j = int(ds.indices[0])
    raw = {
        "phase": np.asarray(root["phase"][j], np.float32),
        "coherence": np.asarray(root["coherence"][j]),
    }
    ours = predictor.preprocess(raw)
    theirs = ds[0]["inputs"]
    for k in ("phase", "coherence"):
        np.testing.assert_allclose(ours[k], theirs[k].numpy(), atol=1e-5)


def test_predict_raster_tiles_and_stitches(model_dir):
    predictor = Predictor(model_dir)
    rng = np.random.default_rng(0)
    raw = {
        "phase": rng.uniform(-np.pi, np.pi, (300, 410)).astype(np.float32),
        "coherence": rng.integers(0, 255, (300, 410), dtype=np.uint8),
    }
    result = predictor.predict_raster(raw)  # multilook 2 from the card -> 150 x 205
    assert result.deformation_map.shape == (150, 205)
    assert len(result.tiles) == 3 * 4  # stride 54 over 150 and 205, last tile aligned
    assert 0.0 <= result.probability <= 1.0
    assert result.probability == max(t.probability for t in result.tiles)
    small = predictor.predict_raster({k: v[:40, :50] for k, v in raw.items()}, 1)
    assert small.deformation_map.shape == (40, 50) and len(small.tiles) == 1


def test_feather_never_zero_and_peaks_inside():
    w = _feather(64, 16)
    assert w.min() > 0 and w[32, 32] == 1.0 and w[0, 0] < w[8, 8]


def _geotiff(array: np.ndarray) -> bytes:
    profile = {
        "driver": "GTiff",
        "height": array.shape[0],
        "width": array.shape[1],
        "count": 1,
        "dtype": array.dtype.name,
        "crs": "EPSG:4326",
        "transform": from_origin(-155.5, 19.6, 0.001, 0.001),
    }
    with MemoryFile() as mem:
        with mem.open(**profile) as dst:
            dst.write(array, 1)
        return mem.read()


def test_http_api(model_dir):
    rng = np.random.default_rng(1)
    phase = _geotiff(rng.uniform(-np.pi, np.pi, (200, 260)).astype(np.float32))
    coherence = _geotiff(rng.integers(1, 255, (200, 260), dtype=np.uint8))
    files = {"phase": ("p.tif", phase), "coherence": ("c.tif", coherence)}
    with TestClient(create_app(model_dir)) as client:
        assert client.get("/healthz").json() == {"status": "ok"}
        assert client.get("/readyz").status_code == 200
        assert client.get("/model").json()["run_name"] == "tiny-test"

        r = client.post("/predict", files=files)
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["grid"]["height"] == 100 and body["grid"]["multilook"] == 2
        assert body["grid"]["transform"][0] == pytest.approx(0.002)
        assert isinstance(body["deformation_detected"], bool)

        r = client.post("/predict/map", files=files, params={"multilook": 1})
        assert r.status_code == 200 and "cloud-optimized" in r.headers["content-type"]
        with MemoryFile(r.content) as mem, mem.open() as src:
            assert (src.height, src.width) == (200, 260)
            assert src.crs.to_epsg() == 4326
            prob = src.read(1)
            assert prob.min() >= 0.0 and prob.max() <= 1.0

        swapped = {"phase": ("p.tif", phase), "coherence": ("c.tif", phase)}
        assert client.post("/predict", files=swapped).status_code == 422
        other = _geotiff(np.zeros((10, 10), np.uint8))
        mismatch = {"phase": ("p.tif", phase), "coherence": ("c.tif", other)}
        assert client.post("/predict", files=mismatch).status_code == 422

        text = client.get("/metrics").text
        assert 'geoml_predict_requests_total{endpoint="predict",outcome="ok"} 1.0' in text
        assert 'outcome="http_422"' in text
        assert "geoml_model_ready 1.0" in text


def test_fp16_weights_and_int8_variants_stay_close(model_dir, tmp_path):
    import onnxruntime as ort

    from geoml.serving.quantize import fp16_weights, int8_static

    rng = np.random.default_rng(2)

    def feed(b):
        return {
            "phase": rng.standard_normal((b, 2, TILE, TILE)).astype(np.float32),
            "coherence": rng.standard_normal((b, 1, TILE, TILE)).astype(np.float32),
        }

    src = model_dir / "model.onnx"
    half = fp16_weights(src, tmp_path / "fp16" / "model.onnx")
    int8 = int8_static(src, tmp_path / "int8" / "model.onnx", [feed(2) for _ in range(4)])
    assert half.stat().st_size < 0.75 * src.stat().st_size  # graph overhead in a tiny model
    assert int8.stat().st_size < 0.4 * src.stat().st_size

    x = feed(3)
    run = {
        p: ort.InferenceSession(str(p), providers=["CPUExecutionProvider"]).run(None, x)
        for p in (src, half, int8)
    }
    np.testing.assert_allclose(run[half][0], run[src][0], atol=1e-2)
    assert all(
        np.isfinite(o).all() and o.shape == r.shape
        for o, r in zip(run[int8], run[src], strict=True)
    )
