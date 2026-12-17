"""Post-demosaic adaptive luma low-pass in linear RGB."""
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter

LUMA = np.array([.2126, .7152, .0722], np.float32)


def smoothstep(x, lo, hi):
    t = np.clip((x-lo)/(hi-lo), 0, 1)
    return t*t*(3-2*t)


def virtual_olpf(rgb, strength=1.0):
    """Return filtered linear RGB and risk, preserving signed channel differences."""
    rgb = np.asarray(rgb, np.float32)
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or not np.isfinite(rgb).all():
        raise ValueError("Expected finite H x W x 3 linear RGB")
    if not 0 <= strength <= 1:
        raise ValueError("Strength must lie in [0, 1]")
    y = rgb @ LUMA
    pad = np.pad(y, 1, mode="reflect")
    local = gaussian_filter(abs(y), 3)
    risk = np.zeros_like(y)
    for prev, nxt in ((pad[:-2,1:-1], pad[2:,1:-1]), (pad[1:-1,:-2], pad[1:-1,2:])):
        a, b = y-prev, nxt-y
        power = gaussian_filter((a*a+b*b)*.5, 2.4)
        # Alternating gradients imply a short period. Isolated edges have low support.
        alternating = -gaussian_filter(a*b, 2.4)/(power+1e-10)
        support = gaussian_filter((abs(a)+abs(b))*.5, 2.4)**2/(power+1e-10)
        contrast = np.sqrt(power)/(.04+local)
        score = (smoothstep(alternating,.02,.48)*smoothstep(support,.32,.60)
                 *smoothstep(contrast,.038,.103))
        risk = np.maximum(risk,score)
    risk = np.clip(gaussian_filter(maximum_filter(risk, 5), 1.45),0,1)*strength
    mild = gaussian_filter(y, .85)
    heavy = gaussian_filter(y, 2.1)
    delta = risk*(mild-y) + risk**2*(heavy-mild)
    return rgb+delta[...,None], risk
