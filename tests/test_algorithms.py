import numpy as np
import pytest

from mini_isp.algorithms import ALGORITHMS,PATTERNS,masks,mosaic,demosaic
from mini_isp.neural import DEFAULT_CHECKPOINT

FLOAT_METHODS=[m for m in ALGORITHMS if not m.startswith("opencv_")]


@pytest.mark.parametrize("method",list(ALGORITHMS))
@pytest.mark.parametrize("pattern",PATTERNS)
def test_constant_color_and_sensor_sample_preservation(method,pattern):
    rgb=np.empty((39,43,3),np.float32)
    rgb[:]=[.18,.42,.75]
    raw=mosaic(rgb,pattern)
    out=demosaic(raw,pattern,method)
    tolerance={"opencv_ea":2e-5,"opencv_vng":.003}.get(method,2e-6)
    np.testing.assert_allclose(out,rgb,atol=tolerance)
    rng=np.random.default_rng(37)
    raw=rng.uniform(0,1,(35,41)).astype(np.float32)
    out=demosaic(raw,pattern,method)
    mask=masks(raw.shape,pattern)
    np.testing.assert_array_equal(out[mask],np.broadcast_to(raw[...,None],out.shape)[mask])
    assert out.dtype==np.float32 and np.isfinite(out).all()


@pytest.mark.parametrize("method",FLOAT_METHODS)
@pytest.mark.parametrize("pattern",PATTERNS)
def test_linear_rgb_ramps_reconstruct_interior(method,pattern):
    yy,xx=np.mgrid[:40,:44].astype(np.float32)
    rgb=np.stack([.1+.007*xx,.2+.005*yy,.1+.002*xx+.003*yy],-1)
    out=demosaic(mosaic(rgb,pattern),pattern,method)
    np.testing.assert_allclose(out[8:-8,8:-8],rgb[8:-8,8:-8],atol=3e-6)


@pytest.mark.parametrize("method",FLOAT_METHODS)
def test_channel_orientation_covariance(method):
    # A 90-degree rotation of RGGB is GBRG. Detect swapped color/axis kernels.
    raw=np.random.default_rng(18).random((40,44),dtype=np.float32)
    a=np.rot90(demosaic(raw,"RGGB",method))
    b=demosaic(np.rot90(raw),"GBRG",method)
    np.testing.assert_allclose(a[8:-8,8:-8],b[8:-8,8:-8],atol=3e-6)


def test_mhc_green_impulse_kernel():
    raw=np.zeros((21,21),np.float32)
    raw[10,10]=1
    rgb=demosaic(raw,"RGGB","mhc")
    assert rgb[10,10,1]==pytest.approx(.5)
    assert rgb[10,12,1]==pytest.approx(-.125)
    # Opposite-color correction at R: center coefficient 6/8.
    assert rgb[10,10,2]==pytest.approx(.75)


@pytest.mark.parametrize("method",list(ALGORITHMS))
def test_rejects_nonfinite_input(method):
    raw=np.zeros((16,16),np.float32)
    raw[5,5]=np.nan
    with pytest.raises(ValueError):
        demosaic(raw,"RGGB",method)


@pytest.mark.skipif(not DEFAULT_CHECKPOINT.exists(),reason="Optional CNN weights are absent")
@pytest.mark.parametrize("pattern",PATTERNS)
def test_cnn_odd_shapes_and_preserves_samples(pattern):
    pytest.importorskip("torch")
    raw=np.random.default_rng(8).random((37,43),dtype=np.float32)*2.5
    out=demosaic(raw,pattern,"cnn")
    mask=masks(raw.shape,pattern)
    assert out.shape==(37,43,3) and np.isfinite(out).all()
    np.testing.assert_array_equal(out[mask],np.broadcast_to(raw[...,None],out.shape)[mask])


@pytest.mark.skipif(not DEFAULT_CHECKPOINT.exists(),reason="Optional CNN weights are absent")
@pytest.mark.parametrize("shape",[(400,404),(403,407)])
def test_cnn_tiling_matches_full_frame(shape):
    torch=pytest.importorskip("torch")
    from mini_isp.neural import _load,pack
    raw=np.random.default_rng(3).random(shape,dtype=np.float32)
    tiled=demosaic(raw,"GRBG","cnn")
    model,device,_=_load(str(DEFAULT_CHECKPOINT.resolve()),DEFAULT_CHECKPOINT.stat().st_mtime_ns)
    with torch.inference_mode(), torch.backends.cudnn.flags(allow_tf32=False):
        full=model(torch.from_numpy(pack(raw,"GRBG"))[None].to(device))[0].permute(1,2,0).cpu().numpy()
    # CUDA may choose different convolution kernels for full frames and tiles.
    # A 1e-5 float32 tolerance is far below a single 16-bit display code value.
    np.testing.assert_allclose(tiled,full,atol=1e-5)
