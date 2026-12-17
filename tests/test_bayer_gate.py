import numpy as np
import pytest

from mini_isp.algorithms import PATTERNS, mosaic
from mini_isp.bayer_gate import bayer_gate, carriers
from mini_isp.raw_gate import raw_gate


@pytest.mark.parametrize("phase", PATTERNS)
def test_modulation_identity_and_samples(phase):
    rgb = np.random.default_rng(31).random((49, 53, 3), dtype=np.float32)
    raw = mosaic(rgb, phase)
    r, g, b = np.moveaxis(rgb, -1, 0)
    sx, sy = carriers(raw, phase)
    recovered = (r+2*g+b+(r-b)*(sx+sy)+(r-2*g+b)*sx*sy)/4
    np.testing.assert_allclose(raw, recovered, atol=2e-7)
    out, *weights = bayer_gate(raw, phase, diagnostics=True)
    np.testing.assert_array_equal(mosaic(out, phase), raw)
    assert out.dtype == np.float32 and np.isfinite(out).all()
    for w in weights:
        assert w.min() >= 0 and w.max() <= 1


@pytest.mark.parametrize("phase", PATTERNS)
def test_constant_color_and_blank_margin(phase):
    rgb = np.full((65, 64, 3), [.25,.45,.8], np.float32)
    np.testing.assert_allclose(bayer_gate(mosaic(rgb, phase), phase), rgb, atol=1e-5)
    rgb[20:40, 20:40] = 0
    with np.errstate(invalid="raise", divide="raise"):
        assert np.isfinite(bayer_gate(mosaic(rgb, phase), phase)).all()


def test_alias_and_color_protection():
    y, x = np.indices((112, 112))
    for u, vec in ((.42*x, [1,1,1]), (.12*x+.08*y, [.8,-.37,-1])):
        rgb = (.5+.3*np.sin(2*np.pi*u+.4)[...,None]*vec).astype(np.float32)
        raw = mosaic(rgb)
        def mse(out):
            return np.mean((out[16:-16,16:-16]-rgb[16:-16,16:-16])**2)
        assert mse(bayer_gate(raw)) < mse(raw_gate(raw))


def test_two_ink_diagonal_strokes():
    y, x = np.indices((96,96))
    alpha = np.clip(1.15-abs((x*.92+y*.39)%12-6),0,1)
    rgb = ([.85,.13,.28]+alpha[...,None]*[-.6,.78,.48]).astype(np.float32)
    raw = mosaic(rgb)
    assert np.mean((bayer_gate(raw)-rgb)**2) < np.mean((raw_gate(raw)-rgb)**2)


def test_checker_carrier_preserves_green_magenta():
    y, x = np.indices((104, 104))
    stripe = np.sin(2*np.pi*(.18*x+.1*y))
    rgb = (.5+.32*stripe[...,None]*[1,-1,1]).astype(np.float32)
    raw = mosaic(rgb, "GRBG")
    v3 = raw_gate(raw, "GRBG")
    v4, gray, _, _ = bayer_gate(raw, "GRBG", diagnostics=True)
    assert gray[12:-12,12:-12].max() < .001
    np.testing.assert_allclose(v4[12:-12,12:-12], v3[12:-12,12:-12], atol=1e-5)
