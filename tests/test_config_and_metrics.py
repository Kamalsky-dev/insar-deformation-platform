import numpy as np
import pytest
import torch
from pydantic import ValidationError

from geoml.config import ExperimentConfig, apply_overrides, flatten, load_config
from geoml.training.metrics import MetricAccumulator, _auroc


def test_overrides_are_typed():
    doc = apply_overrides({}, ["train.epochs=3", "train.amp=false", "data.kind=synthetic"])
    cfg = ExperimentConfig.model_validate(doc)
    assert cfg.train.epochs == 3 and cfg.train.amp is False


def test_unknown_keys_rejected():
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate({"train": {"epoch": 3}})


def test_image_size_must_divide_by_32():
    with pytest.raises(ValidationError):
        load_config(None, ["data.image_size=100"])


def test_repo_config_loads():
    cfg = load_config("configs/synthetic.yaml")
    assert cfg.model.modalities[0].name == "phase"


def test_flatten():
    assert flatten({"a": {"b": 1, "c": {"d": 2}}}) == {"a.b": 1, "a.c.d": 2}


def test_auroc_matches_known_values():
    assert _auroc(np.array([0.1, 0.4, 0.35, 0.8]), np.array([0, 0, 1, 1])) == pytest.approx(0.75)
    assert _auroc(np.array([0.5, 0.5]), np.array([0, 1])) == pytest.approx(0.5)
    assert np.isnan(_auroc(np.array([0.5]), np.array([1])))


def test_auprc_and_threshold_tuning():
    from geoml.training.metrics import _auprc

    probs = np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.1])
    labels = np.array([1, 0, 1, 0, 0, 0])
    assert _auprc(probs, labels) == pytest.approx((1 / 1 + 2 / 3) / 2)

    acc = MetricAccumulator()
    logits = torch.log(torch.tensor(np.stack([1 - probs, probs], 1), dtype=torch.float32))
    empty = torch.zeros(6, 1, 2, 2)
    acc.update(
        {"cls_logits": logits, "seg_logits": empty - 5},
        {"label": torch.tensor(labels), "mask": empty},
    )
    thr, f1 = acc.best_f1_threshold()
    assert thr == pytest.approx(0.7, abs=1e-6) and f1 == pytest.approx(0.8)
    assert acc.compute(thr)["f1"] == pytest.approx(f1)


def test_metric_accumulator_perfect_prediction():
    acc = MetricAccumulator()
    mask = torch.zeros(2, 1, 4, 4)
    mask[1, 0, :2, :2] = 1
    outputs = {
        "cls_logits": torch.tensor([[5.0, -5.0], [-5.0, 5.0]]),
        "seg_logits": (mask * 2 - 1) * 10,
    }
    acc.update(outputs, {"label": torch.tensor([0, 1]), "mask": mask})
    m = acc.compute()
    assert m["f1"] == 1.0 and m["seg_iou"] == 1.0 and m["auroc"] == 1.0


def test_pretrained_config_loads():
    cfg = load_config("configs/hephaestus-pretrained.yaml")
    assert cfg.model.pretrained and cfg.model.encoder != "residual"
    assert cfg.data.normalize == "imagenet"
    assert cfg.train.backbone_lr_scale < 1


def test_backbone_lr_scale():
    from geoml.models import build_model
    from geoml.training.trainer import build_param_groups

    cfg = ExperimentConfig()
    cfg.model.widths, cfg.model.depths, cfg.model.decoder_dim = (16, 32, 64, 64), (1, 1, 1, 1), 16
    model = build_model(cfg.model)
    head, backbone = build_param_groups(model, 1e-3, 0.1)
    assert head["lr"] == 1e-3 and backbone["lr"] == pytest.approx(1e-4)
    assert len(head["params"]) + len(backbone["params"]) == len(list(model.parameters()))
    (single,) = build_param_groups(model, 1e-3, 1.0)
    assert len(single["params"]) == len(list(model.parameters()))
