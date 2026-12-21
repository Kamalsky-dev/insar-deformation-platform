"""End-to-end: a tiny run on CPU that writes to a throwaway MLflow store."""

import pytest

from geoml.config import load_config
from geoml.training import train


@pytest.mark.slow
def test_train_one_epoch_with_mlflow(tmp_path):
    mlflow = pytest.importorskip("mlflow")
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    cfg = load_config(
        None,
        [
            "data.image_size=64",
            "data.n_train=16",
            "data.n_val=8",
            "model.widths=[16,32,64,64]",
            "model.depths=[1,1,1,1]",
            "model.decoder_dim=16",
            "train.epochs=1",
            "train.batch_size=4",
            "train.num_workers=0",
            "train.device=cpu",
            f"train.output_dir={(tmp_path / 'out').as_posix()}",
            f"tracking.tracking_uri={uri}",
            "tracking.experiment=pytest",
            "tracking.system_metrics=false",
            "tracking.register_model_as=pytest-model",
        ],
    )
    metrics = train(cfg)
    assert {"f1", "auroc", "seg_iou", "loss"} <= metrics.keys()
    assert (tmp_path / "out" / "best.pt").exists()

    mlflow.set_tracking_uri(uri)
    runs = mlflow.search_runs(experiment_names=["pytest"])
    assert len(runs) == 1
    assert "metrics.best/f1" in runs.columns
    assert "metrics.best_without_coherence/f1" in runs.columns

    # The registered model loads back and runs on phase alone.
    import torch

    model = mlflow.pytorch.load_model("models:/pytest-model/1").eval()
    out = model({"phase": torch.zeros(1, 2, 64, 64)})
    assert out["cls_logits"].shape == (1, 2)
