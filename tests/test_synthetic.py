import numpy as np
import pytest

from geoml.data.synthetic import SyntheticConfig, fractal_noise, generate_sample, wrap


def test_wrap_range():
    x = np.linspace(-20, 20, 1001)
    w = wrap(x)
    assert w.min() >= -np.pi and w.max() < np.pi
    np.testing.assert_allclose(np.exp(1j * w), np.exp(1j * x), atol=1e-9)


def test_fractal_noise_is_standardised():
    n = fractal_noise(64, 8 / 3, np.random.default_rng(0))
    assert n.shape == (64, 64)
    assert abs(n.mean()) < 1e-6 and abs(n.std() - 1) < 1e-6


@pytest.mark.parametrize("p", [0.0, 1.0])
def test_label_follows_probability(p):
    cfg = SyntheticConfig(size=64, p_deformation=p)
    labels = [generate_sample(np.random.default_rng(i), cfg).label for i in range(20)]
    assert all(lbl == int(p) for lbl in labels)


def test_sample_shapes_and_ranges():
    s = generate_sample(np.random.default_rng(1), SyntheticConfig(size=96, p_deformation=1.0))
    assert s.phase.shape == s.coherence.shape == s.mask.shape == (96, 96)
    assert s.phase.dtype == np.float32
    assert s.phase.min() >= -np.pi and s.phase.max() < np.pi
    assert s.coherence.min() >= 0 and s.coherence.max() <= 1
    assert s.label == 1 and s.mask.sum() > 0


def test_negative_samples_have_empty_masks():
    s = generate_sample(np.random.default_rng(2), SyntheticConfig(size=64, p_deformation=0.0))
    assert s.mask.sum() == 0


def test_deterministic_per_seed():
    a = generate_sample(np.random.default_rng([7, 3]), SyntheticConfig(size=64))
    b = generate_sample(np.random.default_rng([7, 3]), SyntheticConfig(size=64))
    np.testing.assert_array_equal(a.phase, b.phase)
