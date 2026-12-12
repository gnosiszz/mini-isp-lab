import numpy as np
import pytest
from scipy.special import ndtr
from mini_isp import iq


@pytest.mark.parametrize("sigma", [.8, 1.5, 2.0])
def test_gaussian_sfr(sigma):
    y, x = np.indices((96, 96))
    img = ndtr((x-43-y*.1)/np.hypot(1, .1)/sigma)
    for patch in (img, 1-img.T, img[::-1]):
        geo, angle, _, _ = iq.fit_edge(patch)
        assert abs(angle) == pytest.approx(5.71, abs=.05)
        stats, (_, _, mtf) = iq.measure(patch, geo)
        assert mtf[0] == 1
        expected = np.sqrt(np.log(2)/2)/np.pi/sigma
        assert stats["MTF50 (cy/px)"] == pytest.approx(expected, rel=.09)


def test_reject_flat_and_axis_aligned():
    for patch in (np.ones((64, 64)), np.indices((64, 64))[1] > 30):
        with pytest.raises(ValueError):
            iq.fit_edge(patch)


def test_maps():
    ramp = np.indices((64, 64))[0]/64
    sigma, power = iq.power_spectrum(ramp)
    assert sigma < 1e-12 and power.max() < 1e-20
    rgb = np.random.default_rng(1).random((64, 64, 3))
    assert not iq.chroma(rgb, rgb).any()
    assert iq.chroma(rgb, None).mean() > 0
