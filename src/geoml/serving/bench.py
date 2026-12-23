"""How batch jobs and the API scale with workers, measured on one machine.

    geoml bench batch autoscale api --steps 1 2 4 6

- **batch:** the same full-size frames scored by 1, 2, 4, ... Dask workers.
- **autoscale:** a burst of frames on a cluster that starts with one worker; records how many
  workers there were at each moment, up under load and down again afterwards.
- **api:** a fixed number of clients sending requests non-stop to 1, 2, 4, ... API replicas,
  each request going to the next replica as a load balancer would do.

Every worker and replica uses one ONNX Runtime thread, like the one-CPU containers in
`deploy/`. Inputs are synthetic interferograms at LiCSAR size on local disk, so the numbers
measure the software and the CPU, not the network to CEDA. The first scene of every worker
(model loading) is not timed. Every row is the median of `--repeats` runs; the repeats go
through all steps in turn, so a slow minute on the machine does not hit one step only.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import platform
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from geoml.serving.batch import FRAME, Scene, connect, run_batch, score_scene, synthetic_pair

log = logging.getLogger(__name__)
WINDOW = (768, 768)  # one training window at full resolution: one tile, about 77 km
CLIENTS = 12


def write_frames(folder: Path, n: int, shape: tuple[int, int]) -> list[Scene]:
    """`n` synthetic interferograms as LiCSAR-style GeoTIFF pairs."""
    import rasterio

    scenes = []
    for i in range(n):
        phase, coherence, transform, crs = synthetic_pair(i, shape)
        layers = {"phase": phase, "coherence": coherence}
        paths = {}
        for name, array in layers.items():
            paths[name] = str(folder / f"frame{i}.{name}.tif")
            with rasterio.open(
                paths[name],
                "w",
                driver="GTiff",
                height=shape[0],
                width=shape[1],
                count=1,
                dtype=array.dtype.name,
                crs=crs,
                transform=transform,
                compress="deflate",
            ) as dst:
                dst.write(array, 1)
        scenes.append(Scene(f"frame{i}", **paths))
    return scenes


def _repeat(scenes: list[Scene], n: int) -> list[Scene]:
    picks = (scenes[i % len(scenes)] for i in range(n))
    return [Scene(f"{i:04d}", s.phase, s.coherence) for i, s in enumerate(picks)]


def _warm_up(client: Any, scene: Scene, model: str) -> None:
    client.run(score_scene, scene, model)


def _peak_memory_mb() -> float:
    import psutil

    info = psutil.Process().memory_info()
    return getattr(info, "peak_wset", info.rss) / 2**20


# --------------------------------------------------------------------------------- batch


def _median(runs: list[dict[str, Any]], key: str) -> dict[str, Any]:
    return sorted(runs, key=lambda r: r[key])[len(runs) // 2]


def bench_batch(
    model: str, frames: list[Scene], steps: list[int], n: int, repeats: int, folder: Path
) -> list[dict[str, Any]]:
    runs: dict[int, list[dict[str, Any]]] = {workers: [] for workers in steps}
    for i, workers in [(i, w) for i in range(repeats) for w in steps]:
        with connect(workers=workers) as client:
            _warm_up(client, frames[0], model)
            out = str(folder / f"out-{i}-{workers}")
            start = time.perf_counter()
            records = run_batch(client, _repeat(frames, n), model, out)
            seconds = time.perf_counter() - start
            memory = max(client.run(_peak_memory_mb).values())
        assert all(r["status"] == "ok" for r in records)
        work = sum(r["seconds"] for r in records)
        runs[workers].append(
            {
                "workers": workers,
                "frames": n,
                "seconds": round(seconds, 2),
                "frames_per_hour": round(3600 * n / seconds),
                "seconds_per_frame_on_a_worker": round(work / n, 2),
                "workers_busy": round(work / (workers * seconds), 3),
                "peak_memory_mb_per_worker": round(memory),
            }
        )
        log.info("batch %s", runs[workers][-1])
    rows = [_median(runs[w], "seconds") for w in steps]
    return [
        {
            **row,
            "speedup": round(rows[0]["seconds"] / row["seconds"], 2),
            "all_runs_seconds": [r["seconds"] for r in runs[row["workers"]]],
        }
        for row in rows
    ]


def bench_autoscale(model: str, frames: list[Scene], most: int, n: int) -> dict[str, Any]:
    from distributed import as_completed

    samples: list[dict[str, float]] = []
    with connect(workers=1, max_workers=most) as client:
        _warm_up(client, frames[0], model)
        start = time.perf_counter()
        done, finished_at = 0, None

        def sample() -> int:
            workers = len(client.scheduler_info(n_workers=-1)["workers"])
            samples.append(
                {"t": round(time.perf_counter() - start, 1), "workers": workers, "done": done}
            )
            return workers

        time.sleep(3)  # idle first
        sample()
        submitted_at = time.perf_counter() - start
        futures = client.map(score_scene, _repeat(frames, n), model_dir=model, pure=False)
        waiting = as_completed(futures)
        while finished_at is None or sample() > 1:
            if finished_at is None:
                done += len(waiting.next_batch(block=False))
                sample()
                if done == n:
                    finished_at = time.perf_counter() - start
                    futures.clear()
            elif time.perf_counter() - start > finished_at + 120:
                break
            time.sleep(0.5)
    return {
        "min_workers": 1,
        "max_workers": most,
        "frames": n,
        "submitted_at": round(submitted_at, 1),
        "finished_at": round(finished_at, 1),
        "samples": samples,
    }


# ----------------------------------------------------------------------------------- API


def _free_ports(n: int) -> list[int]:
    sockets = [socket.socket() for _ in range(n)]
    for s in sockets:
        s.bind(("127.0.0.1", 0))
    ports = [s.getsockname()[1] for s in sockets]
    for s in sockets:
        s.close()
    return ports


async def load(
    urls: list[str], files: dict[str, tuple[str, bytes]], requests: int, clients: int
) -> dict[str, Any]:
    """`clients` callers send `requests` in total, each waiting for its answer."""
    import httpx

    latencies: list[float] = []
    errors = 0
    todo = iter(range(requests))

    async def caller(http: httpx.AsyncClient) -> None:
        nonlocal errors
        for i in todo:
            start = time.perf_counter()
            r = await http.post(f"{urls[i % len(urls)]}/predict", files=files)
            if r.status_code == 200:
                latencies.append(time.perf_counter() - start)
            else:
                errors += 1

    async with httpx.AsyncClient(timeout=120) as http:
        start = time.perf_counter()
        await asyncio.gather(*(caller(http) for _ in range(clients)))
        seconds = time.perf_counter() - start
    p50, p95 = np.percentile(latencies, [50, 95])
    return {
        "requests": requests,
        "clients": clients,
        "errors": errors,
        "requests_per_s": round(len(latencies) / seconds, 2),
        "p50_ms": round(1000 * p50),
        "p95_ms": round(1000 * p95),
    }


def _wait_ready(urls: list[str], timeout: float = 90) -> None:
    import httpx

    deadline = time.monotonic() + timeout
    for url in urls:
        while True:
            try:
                if httpx.get(f"{url}/readyz").status_code == 200:
                    break
            except httpx.TransportError:
                pass
            if time.monotonic() > deadline:
                raise TimeoutError(f"{url} did not become ready")
            time.sleep(0.3)


def bench_api(
    model: str, scene: Scene, steps: list[int], requests: int, repeats: int
) -> list[dict[str, Any]]:
    files = {
        "phase": ("phase.tif", Path(scene.phase).read_bytes()),
        "coherence": ("coherence.tif", Path(scene.coherence).read_bytes()),
    }
    runs: dict[int, list[dict[str, Any]]] = {replicas: [] for replicas in steps}
    for replicas in steps * repeats:
        ports = _free_ports(replicas)
        urls = [f"http://127.0.0.1:{p}" for p in ports]
        command = [sys.executable, "-m", "geoml.cli", "serve", "--model", model, "--threads", "1"]
        servers = [
            subprocess.Popen(
                [*command, "--port", str(p)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            )
            for p in ports
        ]
        try:
            _wait_ready(urls)
            asyncio.run(load(urls, files, 2 * replicas, replicas))  # warm-up
            row = {"replicas": replicas, **asyncio.run(load(urls, files, requests, CLIENTS))}
        finally:
            for s in servers:
                s.terminate()
            for s in servers:
                s.wait()
        runs[replicas].append(row)
        log.info("api %s", row)
    rows = [_median(runs[r], "requests_per_s") for r in steps]
    return [
        {
            **row,
            "speedup": round(row["requests_per_s"] / rows[0]["requests_per_s"], 2),
            "all_runs_requests_per_s": [r["requests_per_s"] for r in runs[row["replicas"]]],
        }
        for row in rows
    ]


# ------------------------------------------------------------------------------------ all


def machine() -> dict[str, Any]:
    import psutil

    name = platform.processor()
    if sys.platform == "win32":
        import winreg

        path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as key:
            name = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return {
        "cpu": name,
        "cores": psutil.cpu_count(logical=False),
        "threads": os.cpu_count(),
        "memory_gb": round(psutil.virtual_memory().total / 2**30),
        "system": f"{platform.system()} {platform.release()}",
    }


def run_benchmarks(
    what: list[str], model: Path, steps: list[int], n: int, requests: int, repeats: int = 3
) -> dict[str, Any]:
    logging.getLogger("httpx").setLevel(logging.WARNING)
    model_dir = str(Path(model).resolve())
    card = json.loads((Path(model) / "model.json").read_text())
    report: dict[str, Any] = {
        "machine": machine(),
        "date": time.strftime("%Y-%m-%d"),
        "model": f"{card['run_name']} ({card.get('quantization', 'fp32')})",
        "frame": list(FRAME),
        "window": list(WINDOW),
        "repeats": repeats,
    }
    with tempfile.TemporaryDirectory(prefix="geoml-bench-") as tmp:
        folder = Path(tmp)
        if {"batch", "autoscale"} & set(what):
            log.info("writing synthetic frames")
            frames = write_frames(folder, 4, FRAME)
        if "batch" in what:
            report["batch"] = bench_batch(model_dir, frames, steps, n, repeats, folder)
        if "autoscale" in what:
            report["autoscale"] = bench_autoscale(model_dir, frames, max(steps), 3 * n)
        if "api" in what:
            (folder / "window").mkdir()
            window = write_frames(folder / "window", 1, WINDOW)[0]
            report["api"] = bench_api(model_dir, window, steps, requests, repeats)
    return report
