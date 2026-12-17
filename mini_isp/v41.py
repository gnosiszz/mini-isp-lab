"""V4.1 experimental noise-adaptive interpolation of missing channels."""
import numpy as np
from scipy.ndimage import uniform_filter
from .algorithms import validate
from .bayer_gate import bayer_gate


def noise_floor(raw):
    # Mixed second differences on a single CFA lattice. Unit-variance
    # white noise has standard deviation 2 after this four-tap filter.
    d = raw[2:,2:]-raw[2:,:-2]-raw[:-2,2:]+raw[:-2,:-2]
    h, w = (n//16*16 for n in d.shape)
    if not h or not w:
        return 0.
    tiles = d[:h,:w].reshape(h//16,16,w//16,16)
    sigma = float(np.percentile(np.median(abs(tiles),axis=(1,3)),15)/1.34898)
    # Do not treat a highly textured field as known white noise. Require
    # independent support from near-flat blocks on all four sublattices.
    blocks = raw[:h,:w].reshape(h//16,8,2,w//16,8,2)
    scatter = np.sqrt(blocks.var(axis=(1,4)).mean(axis=(1,3)))
    flat = scatter < 1.45*sigma
    if sigma < .002 or np.mean(flat) < .10:
        return 0.
    # Periodic fabrics can have low variance and strong lag correlations.
    patches = blocks.transpose(0,3,2,5,1,4)[flat]
    residual = patches - patches.mean(axis=(-2,-1),keepdims=True)
    power = np.mean(residual**2)
    if power <= 1e-12:
        return 0.
    for axis in (-1,-2):
        for lag in (1,2):
            a = np.moveaxis(residual,axis,-1)
            if abs(np.mean(a[...,lag:]*a[...,:-lag])) > .25*power:
                return 0.
    if abs(np.mean(residual[:,0,1]*residual[:,1,0])) > .25*power:
        return 0.
    return sigma


def adjust(raw, pattern, base, sigma):
    raw, mask = validate(raw, pattern)
    if sigma <= 0:
        return base.copy()
    # Estimate variance using only same-channel neighbors. Red and blue have
    # one sample per 2x2; both green sites contribute to their green plane.
    def blur(x):
        return uniform_filter(x, (5,5,1), mode="mirror")
    n = blur(mask.astype(np.float32))
    mu = blur(raw[...,None]*mask)/n
    var = np.maximum(0,blur((raw**2)[...,None]*mask)/n-mu**2)
    texture = np.maximum(0,var-sigma**2*(1-1/(25*n)))
    gain = sigma**2/(sigma**2+texture.mean(-1,keepdims=True)+1e-10)
    # Keep structured areas close to the original directional estimate.
    gain *= np.minimum(1., 4*gain)
    # Preserve most of the cross-channel correlation of measured-site noise.
    # Independent channel averages alone leave colored speckle around it.
    corrected = base+.45*gain*(mu-base)
    return np.where(mask,raw[...,None],corrected).astype(np.float32)


def v41(raw, pattern="RGGB", *, sigma=None):
    raw,_ = validate(raw,pattern)
    if sigma is None:
        sigma = noise_floor(raw)
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("Expected nonnegative finite noise standard deviation")
    return adjust(raw,pattern,bayer_gate(raw,pattern),sigma)
