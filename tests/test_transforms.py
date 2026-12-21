import math

import torch

from geoml.data.transforms import PhaseAugment, encode_phase, wrap


def test_encode_phase_unit_circle():
    phase = torch.rand(3, 8, 8) * 2 * math.pi - math.pi
    enc = encode_phase(phase)
    assert enc.shape == (3, 2, 8, 8)
    torch.testing.assert_close(enc.pow(2).sum(dim=1), torch.ones(3, 8, 8))


def test_encoding_is_continuous_across_the_wrap():
    a = encode_phase(torch.tensor([[math.pi - 1e-4]]))
    b = encode_phase(torch.tensor([[-math.pi]]))
    assert (a - b).abs().max() < 1e-3


def test_augment_keeps_fields_aligned_and_phase_wrapped():
    g = torch.Generator().manual_seed(0)
    aug = PhaseAugment(generator=g)
    marker = torch.zeros(16, 16)
    marker[2, 5] = 1.0
    for _ in range(20):
        out = aug(
            {"phase": torch.zeros(16, 16), "coherence": marker.clone(), "mask": marker.clone()}
        )
        assert torch.equal(out["coherence"], out["mask"])  # moved together
        assert out["phase"].min() >= -math.pi and out["phase"].max() < math.pi
        assert out["phase"].std() < 1e-6  # a constant offset stays constant


def test_wrap_matches_angle():
    x = torch.linspace(-15, 15, 301)
    torch.testing.assert_close(
        torch.polar(torch.ones_like(x), wrap(x)),
        torch.polar(torch.ones_like(x), x),
        atol=1e-5,
        rtol=0,
    )
