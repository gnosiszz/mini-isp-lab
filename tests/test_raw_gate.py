import numpy as np
import pytest

from mini_isp.algorithms import PATTERNS, mosaic
from mini_isp.raw_gate import NAMES, raw_gate


@pytest.mark.parametrize("phase", PATTERNS)
def test_gate_conserves_samples(phase):
    raw = np.random.default_rng(66).random((49, 51), dtype=np.float32)
    out, weights = raw_gate(raw, phase, diagnostics=True)
    np.testing.assert_array_equal(mosaic(out, phase), raw)
    assert out.dtype == np.float32 and np.isfinite(out).all()
    assert weights.shape == (*raw.shape, len(NAMES)) and weights.min() >= 0
    np.testing.assert_allclose(weights.sum(-1), 1, atol=1e-6)


@pytest.mark.parametrize("phase", PATTERNS)
def test_color_vs_alias_is_not_identifiable(phase):
    color = np.full((48, 48, 3), [.25, .5, .7], dtype=np.float32)
    raw = mosaic(color, phase)
    gray = np.repeat(raw[..., None], 3, axis=-1)
    np.testing.assert_array_equal(mosaic(gray, phase), raw)
    # Explicit prior: recover a constant color for this ambiguous pair.
    np.testing.assert_allclose(raw_gate(raw, phase), color, atol=1e-5)
