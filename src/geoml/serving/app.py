"""HTTP service: deformation detection on uploaded LiCSAR GeoTIFFs.

    geoml serve --model models/insar-licsar --port 8000

Endpoints:

    GET  /healthz       liveness: the process is up
    GET  /readyz        readiness: the model is loaded (503 until it is)
    GET  /metrics       Prometheus metrics
    GET  /model         the model card
    POST /predict       phase + coherence GeoTIFFs -> JSON verdict and per-tile scores
    POST /predict/map   the same inputs -> Cloud-Optimized GeoTIFF of P(deformation)

Inputs are LiCSAR products as published (`*.geo.diff_pha.tif` and `*.geo.cc.tif`), or any
window cut from them. They are multilooked as in training (`multilook`, default from the
model card) and tiled, so a whole frame works. Decoding and inference run in a worker thread
so the event loop keeps answering health checks while a large raster is processed.

Load: a replica scores `concurrency` rasters at a time and lets `max_queue` more wait. Past
that it answers 503 with Retry-After instead of queueing until it runs out of memory. The
service keeps no state, so capacity grows by adding replicas (deploy/k8s/api.yaml does that
from CPU load). Run one process per container: each process has its own metrics.
"""

from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, Response, UploadFile
from fastapi.concurrency import run_in_threadpool

from geoml.raster import read_pair, to_cog
from geoml.serving.engine import Predictor, RasterPrediction

log = logging.getLogger(__name__)
MAX_UPLOAD_BYTES = 256 * 2**20
PhaseFile = Annotated[UploadFile, File(description="wrapped phase GeoTIFF, radians")]
CoherenceFile = Annotated[UploadFile, File(description="coherence GeoTIFF, uint8 0-255")]
Multilook = Annotated[int | None, Query(ge=1, le=16, description="default: as in training")]


class _Metrics:
    def __init__(self) -> None:
        from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, Info

        self.registry = CollectorRegistry()
        self.requests = Counter(
            "geoml_predict_requests",
            "Prediction requests by endpoint and outcome",
            ["endpoint", "outcome"],
            registry=self.registry,
        )
        self.latency = Histogram(
            "geoml_predict_seconds",
            "End-to-end prediction latency",
            ["endpoint"],
            buckets=(0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60),
            registry=self.registry,
        )
        self.inference = Histogram(
            "geoml_inference_seconds",
            "Model time per raster (multilook, tiling, ONNX Runtime)",
            buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30),
            registry=self.registry,
        )
        self.tiles = Counter("geoml_tiles", "Tiles run through the model", registry=self.registry)
        self.detections = Counter(
            "geoml_detections", "Rasters where deformation was detected", registry=self.registry
        )
        self.probability = Histogram(
            "geoml_predicted_probability",
            "Distribution of raster scores, for drift monitoring",
            buckets=tuple(np.round(np.linspace(0.1, 1.0, 10), 2)),
            registry=self.registry,
        )
        self.ready = Gauge(
            "geoml_model_ready", "1 when the model is loaded", registry=self.registry
        )
        self.queue = Gauge(
            "geoml_queue_depth", "Requests waiting for a free slot", registry=self.registry
        )
        self.model = Info("geoml_model", "The loaded model", registry=self.registry)


def create_app(
    model_dir: Path,
    threads: int | None = None,
    concurrency: int = 1,
    max_queue: int = 32,
) -> FastAPI:
    metrics = _Metrics()
    state: dict[str, Predictor] = {}
    slots = asyncio.Semaphore(concurrency)
    waiting = 0

    @asynccontextmanager
    async def slot():
        """One of the `concurrency` inference slots, or 503 when the queue is full."""
        nonlocal waiting
        if slots.locked() and waiting >= max_queue:
            raise HTTPException(503, "busy, try again", headers={"Retry-After": "5"})
        waiting += 1
        metrics.queue.set(waiting)
        try:
            await slots.acquire()
        finally:
            waiting -= 1
            metrics.queue.set(waiting)
        try:
            yield
        finally:
            slots.release()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        loaded = await run_in_threadpool(Predictor, model_dir, threads)
        state["predictor"] = loaded
        metrics.ready.set(1)
        metrics.model.info({"run_name": str(loaded.card.get("run_name")), "dir": str(model_dir)})
        log.info("model loaded from %s", model_dir)
        yield
        state.clear()
        metrics.ready.set(0)

    app = FastAPI(title="geoml: InSAR deformation detection", version="0.1.0", lifespan=lifespan)

    def predictor() -> Predictor:
        if "predictor" not in state:
            raise HTTPException(503, "model not loaded yet")
        return state["predictor"]

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz() -> dict[str, str]:
        predictor()
        return {"status": "ready"}

    @app.get("/metrics")
    def prometheus() -> Response:
        from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    @app.get("/model")
    def model_card() -> dict[str, Any]:
        return predictor().card

    async def _predict(
        endpoint: str, phase: UploadFile, coherence: UploadFile, multilook: int | None
    ) -> tuple[RasterPrediction, Any, Any, int]:
        start = time.perf_counter()
        model = predictor()
        factor = model.multilook if multilook is None else multilook

        def score(blobs: list[bytes]) -> tuple[RasterPrediction, Any, Any]:
            pha, coh, transform, crs = read_pair(*blobs)
            result = model.predict_raster({"phase": pha, "coherence": coh}, factor)
            return result, transform, crs

        try:
            async with slot():
                blobs = []
                for upload in (phase, coherence):
                    data = await upload.read(MAX_UPLOAD_BYTES + 1)
                    if len(data) > MAX_UPLOAD_BYTES:
                        raise HTTPException(413, f"{upload.filename}: larger than 256 MB")
                    blobs.append(data)
                result, transform, crs = await run_in_threadpool(score, blobs)
        except HTTPException as e:
            metrics.requests.labels(endpoint, f"http_{e.status_code}").inc()
            raise
        except ValueError as e:
            metrics.requests.labels(endpoint, "http_422").inc()
            raise HTTPException(422, str(e)) from None
        metrics.requests.labels(endpoint, "ok").inc()
        metrics.latency.labels(endpoint).observe(time.perf_counter() - start)
        metrics.inference.observe(result.seconds)
        metrics.tiles.inc(len(result.tiles))
        metrics.probability.observe(result.probability)
        if result.detected:
            metrics.detections.inc()
        return result, transform, crs, factor

    @app.post("/predict")
    async def predict(
        phase: PhaseFile,
        coherence: CoherenceFile,
        multilook: Multilook = None,
    ) -> dict[str, Any]:
        result, transform, crs, factor = await _predict("predict", phase, coherence, multilook)
        t = transform * transform.scale(factor, factor)
        top = max(result.tiles, key=lambda tile: tile.probability)
        half = predictor().tile / 2
        return {
            "deformation_detected": bool(result.detected),
            "probability": round(result.probability, 4),
            "threshold": round(result.threshold, 4),
            "deformation_fraction": round(result.deformation_fraction, 5),
            "grid": {
                "height": int(result.deformation_map.shape[0]),
                "width": int(result.deformation_map.shape[1]),
                "multilook": factor,
                "crs": crs.to_string() if crs else None,
                "transform": [t.a, t.b, t.c, t.d, t.e, t.f],
            },
            "strongest_tile": {
                "row": top.row,
                "col": top.col,
                "size": predictor().tile,
                "probability": round(top.probability, 4),
                "center_xy": list(t * (top.col + half, top.row + half)),
            },
            "tiles": [
                {"row": x.row, "col": x.col, "probability": round(x.probability, 4)}
                for x in result.tiles
            ],
            "model": predictor().card.get("run_name"),
            "seconds": round(result.seconds, 3),
        }

    @app.post("/predict/map")
    async def predict_map(
        phase: PhaseFile,
        coherence: CoherenceFile,
        multilook: Multilook = None,
    ) -> Response:
        result, transform, crs, factor = await _predict("predict_map", phase, coherence, multilook)
        t = transform * transform.scale(factor, factor)
        body = await run_in_threadpool(to_cog, result.deformation_map, t, crs)
        return Response(
            body,
            media_type="image/tiff; application=geotiff; profile=cloud-optimized",
            headers={
                "X-Deformation-Probability": f"{result.probability:.4f}",
                "X-Deformation-Detected": str(bool(result.detected)).lower(),
            },
        )

    return app
