"""V4.2 experimental constrained RGB/chroma interpolation.

The V4 reconstruction remains the structured-region estimate. In noise-dominated
regions a local RGB prior and a local color-difference prior are reconciled
with the measured CFA value by a two-variable quadratic solve. No output range
clipping, measured-sample denoising, or model training is performed.
"""
import numpy as np
from scipy.ndimage import uniform_filter

from .algorithms import validate
from .bayer_gate import bayer_gate
from .v41 import noise_floor

# D maps RGB to (R-G, B-G). Equal RGB and color-difference penalties are fixed
# before the multiseed/holdout study. The local support is inherited from V4.1.
_D = np.array([[1., -1., 0.], [0., -1., 1.]], np.float32)
_C = _D.T @ _D
_Q = np.eye(3, dtype=np.float32) + _C
_FREE = tuple(tuple(j for j in range(3) if j != c) for c in range(3))
_INV = tuple(np.linalg.inv(_Q[np.ix_(j, j)]) for j in _FREE)


def _noise_variance(raw, sigma):
    value = np.asarray(sigma, dtype=np.float32)
    if value.shape not in ((), (4,)) or not np.isfinite(value).all() or (value < 0).any():
        raise ValueError("sigma must be finite nonnegative scalar or four CFA-site standard deviations")
    if value.ndim == 0:
        return np.full(raw.shape, value**2, np.float32)
    yy, xx = np.indices(raw.shape)
    return (value.reshape(2, 2)[yy % 2, xx % 2]**2).astype(np.float32)


def adjust(raw, pattern, base, sigma, *, strength=1.0, chroma_weight=1.0):
    """Reuse a V4 estimate. sigma is RAW-domain std, scalar or row-major CFA tuple.

    strength=0 is the exact V4 ablation. chroma_weight=0 is the full-strength
    independent-channel-mean ablation. Defaults use equal quadratic penalties.
    The four sigma entries follow the input array origin, including G1/G2.
    """
    raw, mask = validate(raw, pattern)
    base = np.asarray(base, dtype=np.float32)
    if base.shape != (*raw.shape, 3) or not np.isfinite(base).all():
        raise ValueError("base must be a finite H x W x 3 V4 estimate")
    if not np.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError("strength must lie in [0, 1]")
    if not np.isfinite(chroma_weight) or chroma_weight < 0:
        raise ValueError("chroma_weight must be finite and nonnegative")
    variance = _noise_variance(raw, sigma)
    if not variance.any() or strength == 0:
        return base.copy()

    def blur(x):
        return uniform_filter(x, (5, 5, 1), mode="mirror")

    sites = mask.astype(np.float32)
    density = blur(sites)
    mean = blur(raw[..., None]*sites)/density
    scatter = np.maximum(0., blur(raw[..., None]**2*sites)/density-mean**2)
    noise = blur(variance[..., None]*sites)/density
    texture = np.maximum(0., scatter-noise*(1-1/(25*density)))
    noise_level = noise.mean(-1, keepdims=True)
    gain = noise_level/(noise_level+texture.mean(-1, keepdims=True)+1e-10)
    gain *= np.minimum(1., 4*gain)

    # A local color-difference prior is extracted from V4. Only its difference
    # component enters the solve. It does not replace structured RGB detail.
    prior = blur(base)
    if chroma_weight == 1:
        q, inverses = _Q, _INV
    else:
        q = np.eye(3, dtype=np.float32)+chroma_weight*_C
        inverses = tuple(np.linalg.inv(q[np.ix_(j, j)]) for j in _FREE)
    rhs = mean+chroma_weight*np.einsum("ij,hwj->hwi", _C, prior)
    candidate = np.empty_like(base)
    for c, (free, inverse) in enumerate(zip(_FREE, inverses)):
        j = list(free)
        # min ||x-mean||^2 + lambda ||D(x-prior)||^2, x[c]=raw.
        missing = np.einsum("ij,hwj->hwi", inverse, rhs[..., j]-raw[..., None]*q[j, c])
        local = np.empty_like(base)
        local[..., c] = raw
        local[..., j] = missing
        where = mask[..., c]
        candidate[where] = local[where]
    out = base+strength*gain*(candidate-base)
    return np.where(mask, raw[..., None], out).astype(np.float32)


def v42(raw, pattern="RGGB", *, sigma=None, strength=1.0, chroma_weight=1.0):
    """Return float32 linear camera RGB and preserve all measured CFA values.

    Automatic estimation deliberately inherits V4.1 confidence rejection. An
    automatic zero means insufficient evidence and falls back exactly to V4.
    For tiled processing estimate sigma on the whole frame and supply it to all
    tiles, with a sufficient halo for the existing V4 finite-support filters.
    """
    raw, _ = validate(raw, pattern)
    if sigma is None:
        sigma = noise_floor(raw)
    # Validate the noise model before the relatively expensive reconstruction.
    _noise_variance(raw, sigma)
    return adjust(raw, pattern, bayer_gate(raw, pattern), sigma,
                  strength=strength, chroma_weight=chroma_weight)
