import pytest
import torch

from geoml.config import ModalitySpec, ModelConfig
from geoml.models import build_model, count_parameters


@pytest.fixture
def cfg():
    return ModelConfig(widths=(16, 32, 64, 64), depths=(1, 1, 1, 1), decoder_dim=16)


def _inputs(b=2, size=64):
    return {"phase": torch.randn(b, 2, size, size), "coherence": torch.rand(b, 1, size, size)}


def test_output_shapes(cfg):
    model = build_model(cfg)
    out = model(_inputs())
    assert out["cls_logits"].shape == (2, 2)
    assert out["seg_logits"].shape == (2, 1, 64, 64)


def test_runs_without_optional_modality(cfg):
    model = build_model(cfg).eval()
    out = model({"phase": torch.randn(1, 2, 64, 64)})
    assert torch.isfinite(out["cls_logits"]).all()


def test_missing_required_modality_raises(cfg):
    model = build_model(cfg)
    with pytest.raises(KeyError):
        model({"coherence": torch.rand(1, 1, 64, 64)})


def test_eval_is_deterministic(cfg):
    model = build_model(cfg).eval()
    x = _inputs(1)
    torch.testing.assert_close(model(x)["cls_logits"], model(x)["cls_logits"])


def test_full_modality_dropout_matches_absent_input():
    """With dropout forced on, the optional branch must not influence the output."""
    cfg = ModelConfig(
        widths=(16, 32, 64, 64), depths=(1, 1, 1, 1), decoder_dim=16, modality_dropout=1.0
    )
    model = build_model(cfg)
    for m in model.modules():  # freeze batch-norm statistics so train mode is deterministic
        if isinstance(m, torch.nn.BatchNorm2d):
            m.eval()
    x = _inputs(1)
    with torch.no_grad():
        a = model(x)["cls_logits"]
        b = model({"phase": x["phase"], "coherence": torch.rand_like(x["coherence"])})["cls_logits"]
    torch.testing.assert_close(a, b)


def test_gradients_reach_every_encoder(cfg):
    cfg.modality_dropout = 0.0
    model = build_model(cfg)
    out = model(_inputs())
    (out["cls_logits"].sum() + out["seg_logits"].mean()).backward()
    for name, enc in model.encoders.items():
        grads = [p.grad for p in enc.parameters() if p.grad is not None]
        assert grads and any(g.abs().sum() > 0 for g in grads), name


def test_extra_modality_is_config_only():
    cfg = ModelConfig(
        widths=(16, 32, 64, 64),
        depths=(1, 1, 1, 1),
        decoder_dim=16,
        modalities=[
            ModalitySpec(name="phase", channels=2, required=True),
            ModalitySpec(name="coherence", channels=1),
            ModalitySpec(name="dem", channels=1),
        ],
    )
    model = build_model(cfg)
    out = model({**_inputs(), "dem": torch.randn(2, 1, 64, 64)})
    assert out["seg_logits"].shape == (2, 1, 64, 64)
    assert count_parameters(model) > 0


def _timm_cfg(**kw):
    pytest.importorskip("timm")
    base = {"encoder": "resnet18", "fusion_heads": 8, "decoder_dim": 16}
    return ModelConfig(**(base | kw))


def test_timm_encoder_shapes_and_widths():
    """Random timm weights: offline, but the same layout as the pretrained model."""
    model = build_model(_timm_cfg())
    assert model.encoders["phase"].out_channels == (64, 128, 256, 512)
    out = model(_inputs())  # 2-channel phase and 1-channel coherence: timm adapts the stem
    assert out["cls_logits"].shape == (2, 2)
    assert out["seg_logits"].shape == (2, 1, 64, 64)


def test_parameter_groups_split_encoders_from_heads():
    model = build_model(_timm_cfg())
    groups = model.parameter_groups()
    backbone = {id(p) for p in groups["backbone"]}
    encoder = {id(p) for p in model.encoders.parameters()}
    assert backbone == encoder
    assert len(groups["head"]) + len(groups["backbone"]) == len(list(model.parameters()))


def test_timm_width_must_divide_by_heads():
    with pytest.raises(ValueError, match="fusion_heads"):
        build_model(_timm_cfg(fusion_heads=6))  # 256 is not divisible by 6


def test_pretrained_needs_timm_encoder():
    with pytest.raises(ValueError, match="timm encoder"):
        ModelConfig(pretrained=True)
