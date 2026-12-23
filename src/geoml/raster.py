"""Raster code shared by training data, the API and batch jobs.

Nothing here (or in `geoml.serving.engine`, `app` and `batch`) imports PyTorch, so the
serving image stays small. `tests/test_batch.py` checks that.
"""

from __future__ import annotations

from typing import Any

import numpy as np

CEDA = "https://data.ceda.ac.uk/neodc/comet/data/licsar_products"
GDAL_ENV = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
    "GDAL_HTTP_MAX_RETRY": "3",
    "GDAL_HTTP_RETRY_DELAY": "2",
    "GDAL_HTTP_USERAGENT": "geoml-licsar",
}


def licsar_url(frame: str, pair: str, suffix: str) -> str:
    """URL of one LiCSAR product, e.g. suffix `diff_pha.tif`, `cc.tif` or `diff.png`."""
    return f"{CEDA}/{int(frame[:3])}/{frame}/{pair}/{pair}.geo.{suffix}"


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


def read_geotiff(source: bytes | str, name: str) -> tuple[np.ndarray, Any, Any]:
    """First band, transform and CRS of a GeoTIFF given as bytes, a path or an HTTP URL.

    Bytes that are not a GeoTIFF raise ValueError. A path or URL that cannot be read raises
    OSError, because it may be a network problem and worth another try.
    """
    import rasterio
    from rasterio.io import MemoryFile

    if isinstance(source, str):
        with rasterio.Env(**GDAL_ENV), rasterio.open(source) as src:
            return src.read(1), src.transform, src.crs
    if not source:
        raise ValueError(f"{name}: empty file")
    try:
        with MemoryFile(source) as mem, mem.open() as src:
            return src.read(1), src.transform, src.crs
    except rasterio.errors.RasterioIOError as e:
        raise ValueError(f"{name}: not a readable GeoTIFF ({e})") from None


def read_pair(
    phase: bytes | str, coherence: bytes | str
) -> tuple[np.ndarray, np.ndarray, Any, Any]:
    """Phase, coherence, transform and CRS of one interferogram, checked for mix-ups.

    LiCSAR phase is float radians in [-pi, pi] and coherence is uint8, so swapped or wrong
    files are caught here instead of giving a confident wrong answer.
    """
    pha, transform, crs = read_geotiff(phase, "phase")
    coh, coh_transform, _ = read_geotiff(coherence, "coherence")
    if pha.shape != coh.shape or not np.allclose(tuple(transform), tuple(coh_transform)):
        raise ValueError("phase and coherence must share one grid")
    if not np.issubdtype(pha.dtype, np.floating):
        raise ValueError(f"phase must be float radians, got {pha.dtype}")
    finite = pha[np.isfinite(pha)]
    if finite.size and (finite.min() < -3.2 or finite.max() > 3.2):
        raise ValueError("phase must be wrapped, in [-pi, pi] radians")
    if coh.dtype != np.uint8:
        raise ValueError(f"coherence must be uint8 0-255 like LiCSAR *.geo.cc.tif, got {coh.dtype}")
    return pha, coh, transform, crs


def to_cog(prob: np.ndarray, transform: Any, crs: Any) -> bytes:
    """A probability map as a Cloud-Optimized GeoTIFF."""
    from rasterio.io import MemoryFile

    profile = {
        "driver": "COG",
        "height": prob.shape[0],
        "width": prob.shape[1],
        "count": 1,
        "dtype": "float32",
        "crs": crs,
        "transform": transform,
        "compress": "deflate",
        "nodata": None,
    }
    with MemoryFile() as mem:
        with mem.open(**profile) as dst:
            dst.write(prob.astype(np.float32), 1)
            dst.update_tags(1, quantity="P(deformation)")
        return mem.read()
