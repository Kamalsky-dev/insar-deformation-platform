"""Dask batch jobs and the API under load, on a tiny model (CPU only)."""

import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("distributed")
pytest.importorskip("onnxruntime")
pytest.importorskip("onnxscript")
pytest.importorskip("rasterio")
pytest.importorskip("fastapi")

import rasterio

from geoml.cli import main
from geoml.serving.batch import connect, load_scenes, run_batch, score_scene
from geoml.serving.bench import write_frames
from test_serving import model_dir  # noqa: F401  (the tiny exported model, a fixture)


@pytest.fixture(scope="module")
def frames(tmp_path_factory):
    return write_frames(tmp_path_factory.mktemp("frames"), 3, (150, 200))


@pytest.fixture(scope="module")
def client():
    with connect(workers=2) as c:
        yield c


def _csv(path, header, rows):
    path.write_text("\n".join([header, *(",".join(r) for r in rows)]) + "\n")
    return path


def test_serving_does_not_import_torch():
    """The serving image has no PyTorch; importing it anywhere here would break the image."""
    code = (
        "import sys; sys.modules['torch'] = None\n"
        "import geoml.cli, geoml.serving.app, geoml.serving.batch, geoml.data.synthetic\n"
        "import geoml.serving.bench"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_load_scenes(tmp_path):
    pairs = _csv(
        tmp_path / "pairs.csv",
        "frame,primary,secondary",
        [("087D_07004_060904", "20190313", "20190921")],
    )
    (scene,) = load_scenes(pairs)
    assert scene.id == "087D_07004_060904_20190313_20190921"
    assert scene.phase.endswith(
        "/87/087D_07004_060904/20190313_20190921/20190313_20190921.geo.diff_pha.tif"
    )
    files = _csv(tmp_path / "files.csv", "phase,coherence", [("s3://b/x/a.pha.tif", "c.tif")])
    assert load_scenes(files)[0].id == "a"
    twice = _csv(tmp_path / "twice.csv", "id,phase,coherence", [("a", "p", "c")] * 2)
    with pytest.raises(ValueError, match="unique"):
        load_scenes(twice)
    escape = _csv(tmp_path / "escape.csv", "id,phase,coherence", [("../a", "p", "c")])
    with pytest.raises(ValueError, match="ids may only"):
        load_scenes(escape)
    with pytest.raises(ValueError, match="needs columns"):
        load_scenes(_csv(tmp_path / "wrong.csv", "a,b", [("1", "2")]))


def test_batch_matches_single_process_and_resumes(client, frames, model_dir, tmp_path):  # noqa: F811
    out = str(tmp_path / "out")
    seen = []
    records = run_batch(client, frames, str(model_dir), out, on_result=seen.append)
    assert [r["id"] for r in records] == [s.id for s in frames] and len(seen) == 3
    alone = score_scene(frames[1], str(model_dir))
    assert records[1]["probability"] == alone["probability"]
    with rasterio.open(records[1]["map"]) as src:  # multilooked by 2, on the same ground
        assert (src.height, src.width) == (75, 100)
        assert src.transform.a == pytest.approx(0.002) and src.crs.to_epsg() == 4326

    # A second run only does what has no record yet.
    (tmp_path / "out" / f"{frames[2].id}.json").unlink()
    seen.clear()
    again = run_batch(client, frames, str(model_dir), out, on_result=seen.append)
    assert [r["id"] for r in seen] == [frames[2].id]
    assert [r["probability"] for r in again] == [r["probability"] for r in records]


def test_synthetic_scenes_need_no_files(model_dir):  # noqa: F811
    scenes = load_scenes("synthetic:2")
    assert [s.id for s in scenes] == ["synthetic-00000", "synthetic-00001"]
    record = score_scene(scenes[1], str(model_dir), batch_size=64)
    assert record["status"] == "ok" and record["tiles"] > 1


def test_one_bad_scene_does_not_stop_the_run(client, frames, model_dir, tmp_path):  # noqa: F811
    good = frames[0]
    swapped = type(good)("swapped", good.coherence, good.phase)
    missing = type(good)("missing", str(tmp_path / "no.tif"), good.coherence)
    records = run_batch(client, [swapped, good, missing], str(model_dir))
    assert [r["status"] for r in records] == ["invalid", "ok", "failed"]
    assert "float radians" in records[0]["error"] and "no.tif" in records[2]["error"]


def test_scenes_of_a_lost_worker_are_redone(frames, model_dir):  # noqa: F811
    """Kill a worker that holds finished results, as when a cloud machine is taken away."""
    import psutil

    scenes = [type(s)(f"{i}-{s.id}", s.phase, s.coherence) for i in range(8) for s in frames]

    def held(dask_worker):
        return len(dask_worker.data), os.getpid()

    with connect(workers=2) as c:
        killed = []

        def kill_one(_):
            if killed:
                return
            deadline = time.monotonic() + 60
            while (fullest := max(c.run(held).values()))[0] < 6:
                assert time.monotonic() < deadline, "no worker collected 6 results"
                time.sleep(0.05)
            killed.append(fullest[1])
            psutil.Process(fullest[1]).kill()
            # Go on at the moment the client hears that results are gone, before they are redone.
            while not any(f.status == "lost" for f in list(c.futures.values())):
                assert time.monotonic() < deadline, "no result was lost"
                time.sleep(0.001)

        records = run_batch(c, scenes, str(model_dir), on_result=kill_one)
    assert killed and [r["status"] for r in records] == ["ok"] * len(scenes)


def test_batch_command(frames, model_dir, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.delenv("DASK_SCHEDULER_ADDRESS", raising=False)
    scenes = _csv(
        tmp_path / "scenes.csv",
        "id,phase,coherence",
        [(s.id, s.phase, s.coherence) for s in frames],
    )
    out = tmp_path / "results"
    main(["batch", str(scenes), "--model", str(model_dir), "--out", str(out), "--workers", "1"])
    lines = (out / "results.csv").read_text().splitlines()
    assert lines[0].startswith("id,status,probability") and len(lines) == 4
    assert json.loads((out / "frame0.json").read_text())["status"] == "ok"


def test_api_sheds_load_when_the_queue_is_full(frames, model_dir):  # noqa: F811
    import httpx

    from geoml.serving.app import create_app

    files = {
        "phase": ("p.tif", Path(frames[0].phase).read_bytes()),
        "coherence": ("c.tif", Path(frames[0].coherence).read_bytes()),
    }

    async def burst():
        app = create_app(model_dir, threads=1, concurrency=1, max_queue=2)
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://t") as http,
        ):
            replies = await asyncio.gather(*(http.post("/predict", files=files) for _ in range(12)))
            after = await http.post("/predict", files=files)
            metrics = (await http.get("/metrics")).text
        return replies, after, metrics

    replies, after, metrics = asyncio.run(burst())
    codes = np.array([r.status_code for r in replies])
    assert set(codes) == {200, 503}
    assert (codes == 200).sum() >= 3  # one running and two waiting at the least
    assert all(r.headers["retry-after"] for r in replies if r.status_code == 503)
    assert after.status_code == 200  # it recovers
    assert "geoml_queue_depth 0.0" in metrics
