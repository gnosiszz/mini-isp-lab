import numpy as np
from mini_isp.virtual_olpf import virtual_olpf


def test_olpf_isolated_edge():
    rgb = np.zeros((64,64,3),np.float32)
    rgb[:,32:] = 1
    np.testing.assert_array_equal(virtual_olpf(rgb)[0],rgb)


def test_olpf_pattern_and_color():
    x = np.arange(96)
    rgb = np.broadcast_to((.5+.2*np.sin(2*np.pi*.43*x))[:,None]+[.1,0,-.1],
                          (96,96,3)).astype(np.float32)
    np.testing.assert_array_equal(virtual_olpf(rgb,0)[0],rgb)
    out, risk = virtual_olpf(rgb)
    assert risk.min() >= 0 and risk.max() <= 1
    assert out[:,8:-8,1].std() < rgb[...,1].std()*.1
    np.testing.assert_allclose(np.diff(out,axis=2),np.diff(rgb,axis=2),atol=1e-6)
