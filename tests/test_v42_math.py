"""Independent normal-equation and finite-difference checks for V4.2."""
import numpy as np
import pytest
from scipy.ndimage import uniform_filter
from mini_isp.algorithms import validate, mosaic
from mini_isp.v42 import adjust


@pytest.mark.parametrize("pattern",["RGGB","BGGR","GRBG","GBRG"])
@pytest.mark.parametrize("weight",[0.,.3,1.,2.])
def test_quadratic_stationarity(pattern,weight):
    # Constant RAW per channel forces gain=1. An independently chosen base
    # chroma prior exercises the constrained solve without duplicating its code.
    rgb=np.full((17,19,3),[.2,.4,.7],np.float32)
    raw=mosaic(rgb,pattern); _,mask=validate(raw,pattern)
    base=np.full_like(rgb,[.3,.2,.8])
    out=adjust(raw,pattern,base,.1,chroma_weight=weight)
    prior=uniform_filter(base,(5,5,1),mode="mirror")
    D=np.array([[1,-1,0],[0,-1,1]],float)
    grad=out-rgb+weight*np.einsum("ij,hwj->hwi",D.T@D,out-prior)
    assert np.max(abs(grad[~mask]))<3e-6
    np.testing.assert_array_equal(mosaic(out,pattern),raw)


@pytest.mark.parametrize("kw",[{"strength":-1},{"strength":np.nan},{"chroma_weight":-1},{"chroma_weight":np.inf}])
def test_invalid_controls(kw):
    raw=np.full((8,8),.3,np.float32); base=np.repeat(raw[...,None],3,-1)
    with pytest.raises(ValueError): adjust(raw,"RGGB",base,.01,**kw)
