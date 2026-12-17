import numpy as np
import pytest

from mini_isp.algorithms import PATTERNS, mosaic
from mini_isp.bayer_gate import bayer_gate
from mini_isp.v41 import noise_floor, v41


@pytest.mark.parametrize("phase", PATTERNS)
def test_noise_adaptation(phase):
    truth = np.full((99, 103, 3), [.34,.46,.52], dtype=np.float32)
    raw = mosaic(truth,phase) + .01*np.random.default_rng(77).standard_normal(truth.shape[:2]).astype(np.float32)
    before = raw.copy()
    assert .007 < noise_floor(raw) < .012
    out = v41(raw,phase)
    np.testing.assert_array_equal(mosaic(out,phase),raw)
    np.testing.assert_array_equal(before,raw)
    assert np.mean((out-truth)**2) < np.mean((bayer_gate(raw,phase)-truth)**2)


def test_periodic_rejection():
    y,x = np.indices((128,128))
    raw = (.5+.1*np.sin(1.3*x+.68*y)).astype(np.float32)
    assert noise_floor(raw)==0
    np.testing.assert_array_equal(v41(raw),bayer_gate(raw))
    with pytest.raises(ValueError):
        v41(raw,sigma=-1)
