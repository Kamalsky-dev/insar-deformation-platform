"""Thin wrapper around MLflow so training code works with tracking on or off."""

from __future__ import annotations

import os
import subprocess
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Any

from geoml.config import ExperimentConfig, TrackingConfig, flatten


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=5
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, check=True, timeout=5
        ).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return None


class Tracker:
    def __init__(self, cfg: TrackingConfig) -> None:
        self.cfg = cfg
        self.enabled = cfg.enabled
        self._mlflow: Any = None
        if self.enabled:
            os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
            import mlflow

            self._mlflow = mlflow
            mlflow.set_tracking_uri(cfg.tracking_uri)
            mlflow.set_experiment(cfg.experiment)

    def start_run(
        self, experiment: ExperimentConfig, tags: dict[str, str]
    ) -> AbstractContextManager[Any]:
        if not self.enabled:
            return nullcontext()
        run = self._mlflow.start_run(
            run_name=self.cfg.run_name, log_system_metrics=self.cfg.system_metrics
        )
        doc = experiment.model_dump(mode="json")
        self._mlflow.log_params({k: str(v)[:500] for k, v in flatten(doc).items()})
        self._mlflow.log_dict(doc, "config.json")
        commit = _git_commit()
        all_tags = {"task": experiment.task, **tags}
        if commit:
            all_tags["git_commit"] = commit
        self._mlflow.set_tags(all_tags)
        return run

    def log_metrics(self, metrics: dict[str, float], step: int) -> None:
        if self.enabled:
            self._mlflow.log_metrics({k: float(v) for k, v in metrics.items()}, step=step)

    def log_artifact(self, path: str | Path, artifact_path: str | None = None) -> None:
        if self.enabled:
            self._mlflow.log_artifact(str(path), artifact_path=artifact_path)

    def log_model(self, model: Any, register_as: str | None) -> None:
        if self.enabled:
            import geoml

            # MLflow 3 defaults to the traced "pt2" format, which needs tensor inputs; this
            # model takes a dict of modalities, so store a pickle and ship the geoml source
            # with it so the registered model loads anywhere. Serving uses ONNX instead.
            self._mlflow.pytorch.log_model(
                model,
                name="model",
                registered_model_name=register_as,
                serialization_format="pickle",
                code_paths=[str(Path(geoml.__file__).parent)],
            )
