"""Resumable downloads of public datasets, checked against known sizes.

    geoml download hephaestus --parts annotations split patches

The 100 GB raw Hephaestus archive is listed but never downloaded unless asked for by name.
"""

from __future__ import annotations

import logging
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class RemoteFile:
    url: str
    filename: str
    size: int  # bytes, as served on 2026-12-21


DATASET_FILES: dict[str, dict[str, RemoteFile]] = {
    "hephaestus": {
        "annotations": RemoteFile(
            "https://www.dropbox.com/s/i08mz5514gczksz/annotations_hephaestus.zip?dl=1",
            "annotations_hephaestus.zip",
            11_713_807,
        ),
        "split": RemoteFile(
            "https://github.com/Orion-AI-Lab/Hephaestus/raw/refs/heads/master/train_test_split.json",
            "train_test_split.json",
            3_410_712,
        ),
        "patches": RemoteFile(
            "https://www.dropbox.com/s/2bkpj79jepk0vks/Hephaestus_Classification.zip?dl=1",
            "Hephaestus_Classification.zip",
            11_924_003_664,
        ),
        "raw": RemoteFile(
            "https://www.dropbox.com/s/uhyr4gefregqvdx/Hephaestus_Raw.zip?dl=1",
            "Hephaestus_Raw.zip",
            100_620_726_107,
        ),
    }
}


def download_file(remote: RemoteFile, dest_dir: Path, chunk_bytes: int = 8 * 2**20) -> Path:
    """Download with resume. A file that already has the expected size is skipped."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / remote.filename
    partial = target.with_suffix(target.suffix + ".part")
    if target.exists() and target.stat().st_size == remote.size:
        log.info("%s already complete", target.name)
        return target

    have = partial.stat().st_size if partial.exists() else 0
    request = urllib.request.Request(remote.url, headers={"User-Agent": "geoml-downloader"})
    if have:
        request.add_header("Range", f"bytes={have}-")
    log.info(
        "downloading %s (%.2f GB), resuming at %d bytes", remote.filename, remote.size / 1e9, have
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        if have and response.status != 206:
            have = 0  # server ignored the range; start again
        with open(partial, "ab" if have else "wb") as f:
            shutil.copyfileobj(response, f, length=chunk_bytes)

    size = partial.stat().st_size
    if size != remote.size:
        raise OSError(
            f"{remote.filename}: got {size} bytes, expected {remote.size}; rerun to resume"
        )
    partial.replace(target)
    return target


def download_dataset(name: str, parts: list[str], dest_dir: Path) -> list[Path]:
    files = DATASET_FILES[name]
    unknown = set(parts) - files.keys()
    if unknown:
        raise ValueError(f"unknown parts {sorted(unknown)}; available: {sorted(files)}")
    return [download_file(files[p], dest_dir) for p in parts]
