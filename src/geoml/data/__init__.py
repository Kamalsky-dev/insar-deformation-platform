"""Datasets and data pipelines."""

from typing import Any

__all__ = ["DATASETS", "SyntheticInSARDataset", "build_dataset"]


def __getattr__(name: str) -> Any:
    # Imported on first use: the datasets need PyTorch, the synthetic generator does not, and
    # the serving image has the generator without PyTorch.
    if name in __all__:
        from geoml.data import datasets

        return getattr(datasets, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
