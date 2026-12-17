"""Bayer carrier agreement and local two-color line reconstruction."""
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter

from .algorithms import bilinear, validate
from .raw_gate import box, raw_gate


def ramp(x, low, high):
    return np.clip((x-low)/(high-low), 0, 1)


def carriers(raw, pattern):
    # Axes are positive on R, negative on B. The two G sites have opposite signs.
    r = pattern.index("R")
    sx = np.where(np.arange(raw.shape[1]) % 2 == r%2, 1, -1).astype(np.float32)
    sy = np.where(np.arange(raw.shape[0]) % 2 == r//2, 1, -1).astype(np.float32)[:, None]
    return sx, sy


def alias_weight(raw, pattern, sigma=8):
    sx, sy = carriers(raw, pattern)
    # Common offsets cancel. Compare first and second moments of all four phases.
    def low(x):
        return gaussian_filter(x, sigma, mode="mirror")
    mean = low(raw)
    centered = raw - mean
    energy = centered**2
    std = np.sqrt(low(energy))
    def spread(x):
        return np.sqrt(sum(low(x*s)**2 for s in (sx, sy, sx*sy)))
    mismatch = spread(centered)/(std+.002) + .5*spread(energy)/(std**2+.0001)
    # At shorter support, disagreements of the two R-B carriers indicate leakage.
    horizontal = box(centered*sx, 5)
    vertical = box(centered*sy, 5)
    leakage = box(np.abs(horizontal-vertical), 7)
    high = box(np.abs(raw-box(raw, 3)), 7)
    evidence = ramp((high+leakage)/(std+.005), .22, .62)
    # Equal marginal variance can hide unrelated RGB waves. Check phase
    # agreement in spatial derivatives and retain low-frequency chroma.
    p = np.pad(raw, 1, mode="reflect")
    disagreement = np.zeros_like(std)
    for delta in (p[2:,1:-1]-p[:-2,1:-1], p[1:-1,2:]-p[1:-1,:-2]):
        disagreement += spread(delta**2)
    consistency = 1-ramp(disagreement/(std**2+.001), .13, .52)
    coherence = 1-ramp(mismatch,.02,.115)
    # A slow checkerboard envelope can instead be green-magenta detail.
    diagonal = centered*sx*sy
    q = np.pad(diagonal, 1, mode="reflect")
    neighbors = (q[:-2,1:-1]+q[2:,1:-1]+q[1:-1,:-2]+q[1:-1,2:])*.25
    # For a plane wave this ratio is (cos(wx)+cos(wy))/2 after demodulation.
    coherence_xy = box(diagonal*neighbors, 9)/(box(energy, 9)+1e-5)
    protection = 1-ramp(coherence_xy, .35, .46)
    return evidence*ramp(std,.035,.095)*coherence*consistency*protection


def line_candidate(raw, mask, linear):
    # Two inks with spatially varying coverage give an affine line in RGB.
    # Infer each channel's endpoints from its own lattice, never from the target.
    size = (27, 27, 1)
    lo = minimum_filter(linear, size, mode="mirror")
    hi = maximum_filter(linear, size, mode="mirror")
    span = hi-lo
    mu = box(linear, 27)
    pos = (mu-lo)/np.maximum(span,.001)
    flip = pos > .5
    start = np.where(flip, hi, lo)
    delta = np.where(flip, -span, span)
    selected = (delta*mask).sum(-1)
    coverage = (raw-(start*mask).sum(-1))/np.where(abs(selected)>.001, selected, 1)
    pred = start + delta*coverage[..., None]
    # A shared sparse foreground should give matching normalized occupancies.
    occupancy = np.minimum(pos, 1-pos)
    agreement = 1-ramp(np.ptp(occupancy, axis=-1), .035, .13)
    sparse = 1-ramp(occupancy.max(-1), .27, .43)
    contrast = ramp(span.min(-1), .04, .12)
    color = ramp(np.ptp(mu,axis=-1), .12,.28)
    stable = 1-ramp(box(abs(start-box(start, 5)), 11).max(-1), .001, .012)
    paper = box((abs(coverage)<.025).astype(np.float32), 17)
    opposite = (delta.min(-1)<0) & (delta.max(-1)>0)
    return pred, agreement*sparse*contrast*color*stable*ramp(paper,.36,.61)*opposite


def periodic_candidate(raw, mask):
    """Shared periodic detail with signed channel amplitudes, anchored on green."""
    sites = mask.astype(np.float32)
    density = np.array([4, 2, 4], np.float32)

    def smooth(x):
        return gaussian_filter(x, (5, 5, 0), mode="mirror")

    mean = smooth(raw[..., None]*sites)*density
    centered = (raw[..., None]-mean)*sites
    std = np.sqrt(smooth(centered**2)*density + 1e-9)
    z = centered / std
    # Pair sums along an axis cancel the odd part of a sinusoid. Prefer
    # the stronger green pair; its unknown sign is fixed by the low-pass prior.
    g = np.pad(z[..., 1], 1, mode="reflect")
    pair = .5*np.stack([g[1:-1, 2:]+g[1:-1, :-2], g[2:, 1:-1]+g[:-2, 1:-1]], -1)
    strength = smooth(pair**2)*2
    axis = (strength[..., 1] > strength[..., 0]).astype(int)
    response = np.take_along_axis(pair, axis[..., None], axis=2)
    corr = 4*smooth(z[..., ::2]*response)/np.sqrt(strength.max(-1, keepdims=True)+1e-6)
    signs = np.stack([np.sign(corr[..., 0]), np.ones_like(raw), np.sign(corr[..., 1])], -1)
    latent = (z*signs).sum(-1, keepdims=True)
    pred = mean + std*signs*latent
    # Require coherent opposite red/blue modulation, with a usable green carrier.
    reliable = ramp(abs(corr).min(-1), .91, .985)*ramp(std.min(-1), .012, .035)
    # Opposing green pair signs can mean folding across the green diamond.
    # Abstain unless at least one axis is almost constant.
    cross = smooth((pair[..., 0]*pair[..., 1])[...,None])[...,0]
    peak = strength.max(-1)
    safe = np.where(cross < 0, ramp(peak,.91,.99), ramp(peak,.18,.38))
    reliable *= safe*(corr[..., 0]*corr[..., 1]<0)
    return pred, reliable


def refine(raw, pattern, base, linear, *, stages=None):
    raw, mask = validate(raw, pattern)
    alias = np.maximum(alias_weight(raw, pattern, 5), alias_weight(raw, pattern, 8))
    line, ink = line_candidate(raw, mask, linear)
    gray = base + alias[...,None]*(raw[...,None]-base)
    out = gray + ink[...,None]*(line-gray)
    if stages is not None:
        stages.update(alias_only=gray, with_ink=out.copy())
    periodic, weight = periodic_candidate(raw, mask)
    weight *= 1-ink
    out += weight[...,None]*(periodic-out)
    return np.where(mask, raw[...,None], out), alias, ink, weight


def bayer_gate(raw, pattern="RGGB", *, diagnostics=False):
    raw, _ = validate(raw, pattern)
    out = refine(raw, pattern, raw_gate(raw, pattern), bilinear(raw, pattern))
    return out if diagnostics else out[0]
