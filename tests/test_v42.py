import numpy as np
import pytest
from mini_isp.algorithms import PATTERNS, mosaic
from mini_isp.bayer_gate import bayer_gate
from mini_isp.v41 import noise_floor
from mini_isp.v42 import v42, adjust


@pytest.mark.parametrize("pattern", PATTERNS)
@pytest.mark.parametrize("shape", [(8,8), (9,11), (65,67)])
def test_contract(pattern, shape):
    raw=np.random.default_rng(23).uniform(-.2,1.4,shape).astype(np.float32)
    before=raw.copy()
    out=v42(raw,pattern,sigma=.01)
    assert out.shape==(*shape,3) and out.dtype==np.float32
    assert np.isfinite(out).all() and out.min()<0 and out.max()>1
    np.testing.assert_array_equal(mosaic(out,pattern),raw)
    np.testing.assert_array_equal(raw,before)


@pytest.mark.parametrize("pattern",PATTERNS)
def test_flat_noise_improves_rgb_and_v41_chroma(pattern):
    truth=np.full((97,101,3),[.34,.46,.52],np.float32)
    raw=mosaic(truth,pattern)+np.random.default_rng(77).normal(0,.01,truth.shape[:2]).astype(np.float32)
    assert .007<noise_floor(raw)<.012
    base=bayer_gate(raw,pattern); out=v42(raw,pattern)
    err=lambda a:(a-truth)[12:-12,12:-12]
    chroma=lambda a:np.mean((err(a)[...,[0,2]]-err(a)[...,1:2])**2)
    assert np.mean(err(out)**2)<np.mean(err(base)**2)
    from mini_isp.v41 import adjust as adjust41
    # Flat-field V4 is already highly correlated. V4.2 can be slightly worse
    # than V4 in chroma, so the regression compares the actual V4.1 defect.
    assert chroma(out)<chroma(adjust41(raw,pattern,base,noise_floor(raw)))
    assert chroma(out)<1.03*chroma(base)


@pytest.mark.parametrize("pattern",PATTERNS)
def test_zero_fallback_and_constant(pattern):
    rgb=np.full((49,53,3),[-.1,.6,1.2],np.float32)
    raw=mosaic(rgb,pattern); base=bayer_gate(raw,pattern)
    np.testing.assert_array_equal(v42(raw,pattern,sigma=0),base)
    np.testing.assert_array_equal(v42(raw,pattern,sigma=.01,strength=0),base)
    np.testing.assert_allclose(v42(raw,pattern,sigma=.01),rgb,atol=2e-6)


def test_periodic_abstention():
    y,x=np.indices((128,128)); raw=(.5+.1*np.sin(1.3*x+.68*y)).astype(np.float32)
    assert noise_floor(raw)==0
    np.testing.assert_array_equal(v42(raw),bayer_gate(raw))


def test_site_sigma_and_quadratic_solution():
    raw=np.random.default_rng(1).normal(.4,.02,(31,35)).astype(np.float32)
    base=bayer_gate(raw)
    np.testing.assert_allclose(adjust(raw,"RGGB",base,.02),adjust(raw,"RGGB",base,[.02]*4),atol=1e-7)
    out=adjust(raw,"RGGB",base,[.01,.02,.03,.04])
    assert np.isfinite(out).all()
    np.testing.assert_array_equal(mosaic(out),raw)


@pytest.mark.parametrize("sigma",[-1,np.nan,np.inf,[.1,.2],[0,0,-.1,0]])
def test_bad_sigma(sigma):
    with pytest.raises(ValueError): v42(np.ones((8,8),np.float32),sigma=sigma)


def test_tile_halo_fixed_sigma():
    # 4*sigma Gaussian truncation in V4 plus following finite supports.
    raw=np.random.default_rng(19).normal(.3,.01,(208,216)).astype(np.float32)
    full=v42(raw,sigma=.01)
    for top,left in ((1,1),(0,0),(1,0),(0,1)):
        tile=raw[top:top+200,left:left+204]
        pattern="".join("RGGB"[((i//2+top)%2)*2+(i%2+left)%2] for i in range(4))
        out=v42(tile,pattern,sigma=.01)
        np.testing.assert_allclose(out[80:-80,80:-80],full[top+80:top+120,left+80:left+124],atol=3e-6)
