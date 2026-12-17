import numpy as np
import pytest

from mini_isp.adaptive import adaptive
from mini_isp.algorithms import PATTERNS, ahd, mosaic
from mini_isp.sources import synthetic_rgb


@pytest.mark.parametrize("pattern", PATTERNS)
def test_experimental_preserves_samples(pattern):
    raw = mosaic(synthetic_rgb("fabric", 65), pattern)
    for out in (adaptive(raw, pattern), ahd(raw, pattern, passes=0),
                ahd(raw, pattern, directional=False)):
        assert out.dtype == np.float32 and np.isfinite(out).all()
        np.testing.assert_array_equal(mosaic(out, pattern), raw)
    np.testing.assert_array_equal(ahd(raw, pattern), ahd(raw, pattern, passes=2, directional=True))


def test_adaptive_flat_color():
    rgb = np.full((48, 48, 3), [.25, .5, .7], dtype=np.float32)
    np.testing.assert_allclose(adaptive(mosaic(rgb))[8:-8, 8:-8], rgb[8:-8, 8:-8], atol=1e-5)
