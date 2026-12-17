import numpy as np
import pytest

torch = pytest.importorskip('torch')
from mini_isp.algorithms import PATTERNS, mosaic
from mini_isp.sr2x import (ARCH, area2, candidates, features, infer, make_model,
                           project_cfa_consistency, project_train, reconstruct, training_input)


@pytest.mark.parametrize('pattern', PATTERNS)
def test_observed_sites_and_candidates(pattern):
    raw = np.random.default_rng(8).uniform(0, 1, (17, 19)).astype(np.float32)
    x = features(raw, pattern, sigma=.01)
    assert x.shape == (17, 19, 10) and np.isfinite(x).all()
    for offset in (0, 3):
        np.testing.assert_array_equal(mosaic(x[..., offset:offset+3], pattern), raw)


def test_zero_initialized_residual():
    model = make_model(width=8, blocks=1).eval()
    x = torch.rand(1, 10, 16, 18)
    with torch.no_grad():
        y = model(x)
    base = torch.nn.functional.interpolate(x[:, 3:6], scale_factor=2, mode='bicubic', align_corners=False)
    assert y.shape == (1, 3, 32, 36)
    torch.testing.assert_close(y, base)


def test_reject_invalid_raw():
    with pytest.raises(ValueError):
        candidates(np.ones((4, 4), np.float32), 'RGGB')
    with pytest.raises(ValueError):
        features(np.ones((10, 10)), 'RGGB', -.01)
    with pytest.raises(ValueError):
        area2(np.zeros((21, 20, 3)))


@pytest.mark.parametrize('pattern', PATTERNS)
@pytest.mark.parametrize('sigma', [0., .005])
def test_measurement_projection_matches_training(pattern, sigma):
    rng = np.random.default_rng(2)
    raw = rng.random((9, 11), dtype=np.float32)
    hr = rng.random((18, 22, 3), dtype=np.float32)
    out = project_cfa_consistency(hr, raw, pattern, sigma)
    assert np.max(abs(mosaic(area2(out), pattern)-raw)) <= 2.5*sigma + 2e-7
    x = features(raw, pattern, sigma)
    tensor = lambda a: torch.from_numpy(a.transpose(2, 0, 1))[None]
    pred = project_train(tensor(hr), tensor(x))[0].permute(1, 2, 0).numpy()
    np.testing.assert_allclose(pred, out, atol=3e-7)
    # Training projection must use only the measured channel, not V4's missing colors.
    measured = mosaic(area2(pred), pattern)
    assert np.max(abs(measured - raw)) <= 2.5*sigma + 2e-7
    if sigma:
        assert np.max(abs(measured - raw)) > sigma


def test_box_sampling_and_seams():
    rng = np.random.default_rng(13)
    hr = rng.random((66, 90, 3), dtype=np.float32)
    x, low = training_input(hr, 'BGGR')
    np.testing.assert_allclose(low, (hr[::2, ::2]+hr[::2, 1::2]+hr[1::2, ::2]+hr[1::2, 1::2])/4,
                               atol=1e-7)
    net = make_model().eval()
    torch.nn.init.normal_(net.tail.weight, std=.02)
    np.testing.assert_allclose(reconstruct(net, x, tile=13), reconstruct(net, x, tile=160), atol=1e-6)


def test_checkpoint_inference_and_flat_field(tmp_path):
    path = tmp_path/'net.pt'
    net = make_model()
    torch.nn.init.normal_(net.tail.weight, std=.02)
    torch.save(dict(architecture=ARCH, model_config={}, state_dict=net.state_dict(), metadata={}), path)
    raw = np.full((21, 19), .25, np.float32)
    out = infer(raw, 'GRBG', 0., path)
    assert out.shape == (42, 38, 3) and out.dtype == np.float32
    np.testing.assert_allclose(out, .25, atol=2e-6)
