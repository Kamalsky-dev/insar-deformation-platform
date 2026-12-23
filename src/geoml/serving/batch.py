"""Batch detection over many interferograms with Dask, on a laptop or a cluster.

    geoml batch scenes.csv --out results --workers 6                      # this machine
    geoml batch scenes.csv --out results --min-workers 1 --max-workers 6  # grow with the queue
    geoml batch scenes.csv --out s3://bucket/run1 --scheduler tcp://scheduler:8786  # a cluster

The same function runs in all three cases; only the address of the scheduler changes. Each
scene is one task: read the two GeoTIFFs, run the ONNX model, write the map and a small JSON
record. Tasks share nothing and can be repeated safely, so

- workers can join or leave at any time: a lost worker's scenes are given to another one;
- a run can be stopped and started again: scenes that already have a record are skipped.

`scenes.csv` has a header and either of these column sets:

    frame,primary,secondary      a LiCSAR interferogram, read from the CEDA archive
    phase,coherence[,id]         GeoTIFF paths, https:// URLs, or s3:// and gs:// objects

Paths and `--out` are seen by the workers, so on a cluster they must be on shared storage.
`synthetic:100` instead of a file scores 100 generated interferograms of LiCSAR size: a way to
try a cluster, or load it, with no data and no storage.
"""

from __future__ import annotations

import csv
import io
import json
import logging
import os
import re
import socket
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from geoml.raster import licsar_url, read_pair, to_cog
from geoml.serving.engine import Predictor

log = logging.getLogger(__name__)
FIELDS = ("id", "status", "probability", "detected", "deformation_fraction", "seconds", "map")
SYNTHETIC = "synthetic:"
FRAME = (2553, 2796)  # rows and columns of a LiCSAR frame, here the Hawaii test frame


@dataclass(frozen=True)
class Scene:
    id: str  # names the output files
    phase: str
    coherence: str


def load_scenes(path: str | Path) -> list[Scene]:
    if str(path).startswith(SYNTHETIC):
        seeds = range(int(str(path).removeprefix(SYNTHETIC)))
        return [Scene(f"synthetic-{i:05d}", *[f"{SYNTHETIC}{i}"] * 2) for i in seeds]
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        rows, columns = list(reader), set(reader.fieldnames or ())
    scenes = []
    if {"frame", "primary", "secondary"} <= columns:
        for r in rows:
            pair = f"{r['primary']}_{r['secondary']}"
            urls = (licsar_url(r["frame"], pair, s) for s in ("diff_pha.tif", "cc.tif"))
            scenes.append(Scene(f"{r['frame']}_{pair}", *urls))
    elif {"phase", "coherence"} <= columns:
        for r in rows:
            name = r.get("id") or re.split(r"[\\/]", r["phase"])[-1].split(".")[0]
            scenes.append(Scene(name, r["phase"], r["coherence"]))
    else:
        raise ValueError(
            f"{path}: needs columns frame,primary,secondary or phase,coherence[,id], "
            f"got {sorted(columns)}"
        )
    bad = [s.id for s in scenes if not re.fullmatch(r"[\w.-]+", s.id)]
    if bad:
        raise ValueError(f"{path}: ids may only use letters, digits, _ . and -, got {bad[0]!r}")
    if len({s.id for s in scenes}) != len(scenes):
        raise ValueError(f"{path}: scene ids must be unique")
    return scenes


# ------------------------------------------------------------------------- on the workers


@lru_cache(maxsize=2)
def _predictor(model_dir: str, threads: int) -> Predictor:
    """The model, loaded once per worker process."""
    return Predictor(Path(model_dir), threads)


def _source(uri: str) -> bytes | str:
    """Object storage is read through fsspec; GDAL opens paths and HTTP URLs itself."""
    if uri.startswith(("s3://", "gs://", "gcs://")):
        import fsspec

        with fsspec.open(uri, "rb") as f:
            return f.read()
    return uri


def synthetic_pair(seed: int, shape: tuple[int, int] = FRAME) -> tuple[Any, Any, Any, Any]:
    """A generated interferogram in the form `read_pair` returns."""
    import numpy as np
    from rasterio.crs import CRS
    from rasterio.transform import from_origin

    from geoml.data.synthetic import SyntheticConfig, generate_sample

    h, w = shape
    sample = generate_sample(np.random.default_rng(seed), SyntheticConfig(size=max(shape)))
    coherence = np.maximum(sample.coherence[:h, :w] * 255, 1).astype(np.uint8)
    grid = from_origin(-156.0, 20.5, 0.001, 0.001)
    return sample.phase[:h, :w], coherence, grid, CRS.from_epsg(4326)


def _write(uri: str, data: bytes) -> None:
    import fsspec

    with fsspec.open(uri, "wb", auto_mkdir=True) as f:
        f.write(data)


def score_scene(
    scene: Scene, model_dir: str, out: str | None = None, threads: int = 1, batch_size: int = 4
) -> dict[str, Any]:
    """Score one interferogram; with `out`, write `<id>.tif` (the map) and `<id>.json`.

    The record is written last, so it marks a scene as finished. Files that can be read but
    are not a phase and coherence pair give status "invalid" at once. A file that cannot be
    read raises, so Dask tries it again, and `run_batch` reports "failed" if that never works.
    """
    start = time.perf_counter()
    model = _predictor(model_dir, threads)
    record: dict[str, Any] = {"id": scene.id, "status": "ok"}
    try:
        if scene.phase.startswith(SYNTHETIC):
            pair = synthetic_pair(int(scene.phase.removeprefix(SYNTHETIC)))
        else:
            pair = read_pair(_source(scene.phase), _source(scene.coherence))
        phase, coherence, transform, crs = pair
    except ValueError as e:
        return {**record, "status": "invalid", "error": str(e)}
    result = model.predict_raster({"phase": phase, "coherence": coherence}, batch_size=batch_size)
    record |= {
        "probability": round(result.probability, 4),
        "detected": bool(result.detected),
        "deformation_fraction": round(result.deformation_fraction, 5),
        "tiles": len(result.tiles),
        "model": model.card.get("run_name"),
        "worker": f"{socket.gethostname()}:{os.getpid()}",
    }
    if out:
        factor = model.multilook
        grid = transform * transform.scale(factor, factor)
        record["map"] = f"{out}/{scene.id}.tif"
        _write(record["map"], to_cog(result.deformation_map, grid, crs))
    record["seconds"] = round(time.perf_counter() - start, 3)
    if out:
        _write(f"{out}/{scene.id}.json", json.dumps(record).encode())
    return record


# -------------------------------------------------------------------------- on the client


@contextmanager
def connect(
    scheduler: str | None = None,
    workers: int = 1,
    max_workers: int | None = None,
) -> Iterator[Any]:
    """A Dask client: an existing cluster, or worker processes on this machine.

    With `max_workers`, the local cluster starts at `workers` and adds processes while tasks
    are waiting. On Kubernetes the autoscaler in deploy/k8s does the same with machines.
    """
    from distributed import Client, LocalCluster

    if scheduler:
        with Client(scheduler) as client:
            log.info("connected to %s", scheduler)
            client.wait_for_workers(1, timeout=300)
            yield client
        return
    # Dask logs a traceback for every local worker that leaves; `run_batch` reports failures.
    logging.getLogger("distributed").setLevel(logging.CRITICAL)
    with (
        LocalCluster(
            n_workers=workers,
            threads_per_worker=1,
            dashboard_address=":0",
        ) as cluster,
        Client(cluster) as client,
    ):
        if max_workers:
            cluster.adapt(minimum=workers, maximum=max_workers, interval="1s")
        log.info("local cluster, dashboard at %s", cluster.dashboard_link)
        yield client


def finished(out: str) -> dict[str, dict[str, Any]]:
    """Records already in `out`, by scene id."""
    import fsspec

    fs, root = fsspec.core.url_to_fs(out)
    if not fs.exists(root):
        return {}
    paths = fs.glob(f"{root}/*.json")
    records = [json.loads(data) for data in fs.cat(paths).values()] if paths else []
    return {r["id"]: r for r in records}


def run_batch(
    client: Any,
    scenes: list[Scene],
    model_dir: str,
    out: str | None = None,
    threads: int = 1,
    on_result: Callable[[dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """Score every scene on the cluster behind `client`; one record per scene, in order."""
    from distributed import as_completed

    done = finished(out) if out else {}
    todo = [s for s in scenes if s.id not in done]
    if len(todo) < len(scenes):
        log.info("%d of %d scenes already done", len(scenes) - len(todo), len(scenes))
    futures = client.map(
        score_scene, todo, model_dir=model_dir, out=out, threads=threads, retries=2, pure=False
    )
    ids = {f.key: s.id for f, s in zip(futures, todo, strict=True)}
    queue = as_completed(futures)
    del futures  # so a finished scene's result is freed on the cluster right away
    for future in queue:
        try:
            # Not `future.status`: a worker can die between finishing a scene and handing over
            # the result. Dask then redoes the scene, and `result` waits for it.
            record = future.result()
        except Exception as e:  # still failing after the retries, e.g. storage is down
            record = {"id": ids[future.key], "status": "failed", "error": repr(e)}
        done[record["id"]] = record
        if on_result:
            on_result(record)
    return [done[s.id] for s in scenes]


def to_csv(records: list[dict[str, Any]]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, FIELDS, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return buffer.getvalue()
