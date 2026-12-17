"""Chroma Collapse Debayer (CCD) — an experimental digital-OLPF demosaic.

The algorithm deliberately trades local color/detail resolution for clean,
stable color on Bayer-aliased texture.  It is kept separate from the regular
ALGORITHMS registry because it intentionally does not preserve measured CFA
samples unless the optional CFA mode is requested.

Pipeline:
  Bayer RAW -> AHD/MHC base luma (always un-prefiltered)
            -> four 2x2 superpixel phases (optional CFA-aware RAW
               sublattice prefilter when aa=True, chroma path only)
            -> risk maps always from un-prefiltered phases
            -> aligned phase chroma -> risk map (six base features plus
               HF/mid-frequency chroma detail and coarse luma periodicity)
            -> 1x..16x anti-aliased chroma pyramid -> chroma collapse
            -> confidence-weighted neighbourhood colour fill
            -> virtual optical low-pass on luma (sigma up to 6*scale)
            -> bounded residual moire re-detection and local cleanup
            -> RGB inversion (Y, Cr, Cb) -> optional CFA restoration

All math is NumPy/SciPy, float32, normalized linear Bayer input.
"""
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np
from scipy.ndimage import (convolve1d, gaussian_filter, grey_closing, map_coordinates,
                           maximum_filter, uniform_filter)

from .algorithms import PATTERNS, ahd, mhc, masks, validate


PRESET_ORDER = ("balanced", "clean", "extreme")
METHOD_ORDER = (
    "ccd_balanced", "ccd_clean", "ccd_extreme",
    "ccd_balanced_cfa", "ccd_clean_cfa", "ccd_extreme_cfa",
)
CCD_METHODS = METHOD_ORDER
BASE_LABELS = {
    "balanced": "CCD · Balanced",
    "clean": "CCD · Clean",
    "extreme": "CCD · Extreme · Digital OLPF",
}
DESCRIPTIONS = {
    "balanced": "色度坍缩去马赛克 · 适度抑制彩色摩尔纹，保留更多细节",
    "clean": "色度坍缩去马赛克 · 优先消除摩尔纹与伪色",
    "extreme": "色度坍缩去马赛克 · Digital OLPF，允许强烈降低局部色度与亮度分辨率",
}

# Chroma pyramid levels (effective chroma resolution is 1/scale).
SCALES = (1, 2, 4, 8, 16)
RISK_KNOTS = (0.2, 0.4, 0.6, 0.8)
OLPF_SIGMAS = (0.0, 0.45, 0.9, 1.6, 2.6, 4.0, 6.0)
OLPF_RISK = (0.0, 0.18, 0.36, 0.54, 0.72, 0.88, 1.0)
PERIOD_LAGS = ((-1, 0), (1, 0), (0, -1), (0, 1), (-2, 0), (2, 0), (0, -2), (0, 2),
               (-1, -1), (-1, 1), (1, -1), (1, 1))

# Visual-first additions on top of the six base risk features.
CHROMA_HF_GAIN = 0.55      # additive saturated high-frequency chroma-detail prior
SYNERGY_GAIN = 0.30        # green-lattice x periodicity synergy
LUMA_CHROMA_GAIN = 0.15    # small chroma-detail contribution to luma OLPF risk
HOLE_SAT_LOW, HOLE_SAT_HIGH = 0.62, 0.95
HOLE_EXPAND = 5            # support expansion around saturated folded blobs
HOLE_FINAL_ATTEN = 0.95    # final chroma clamp inside high-risk folded cores

# Risk feature weights (sum to 1).
WEIGHTS = {
    "divergence": 0.24,
    "green": 0.10,
    "hf": 0.08,
    "alternation": 0.18,
    "carrier": 0.22,
    "periodic": 0.18,
}


@dataclass(frozen=True)
class CCDConfig:
    """Tunable preset.  Strengths are deliberately relative to one another."""
    risk_gain: float = 0.95
    k_chroma: float = 80.0
    low_sigma: float = 8.0
    low_collapse: float = 0.45
    low_start: float = 0.45
    risk_close: int = 21       # grey-closing window: fill low-risk holes of folded colour blobs
    luma_close: int = 17       # grey-closing window for the OLPF risk map
    olpf_scale: float = 0.8
    olpf_mix: float = 0.85
    olpf_lo: float = 0.78     # OLPF only engages above this risk
    olpf_hi: float = 0.98
    chroma_collapse: float = 0.90  # extra low-frequency chroma collapse for saturated HF chroma
    mid_chroma_gain: float = 0.25  # mid-frequency chroma-wave risk weight
    luma_moire_gain: float = 0.0   # coarse luminance periodicity weight in luma risk
    chroma_fill_gain: float = 0.55  # blend toward neighbourhood colour reconstruction
    chroma_fill_sigma: float = 8.0   # base scale of confidence-weighted colour fill
    residual_passes: int = 0   # bounded post-pass residual artifact cleanup
    residual_chroma_mix: float = 0.70
    residual_luma_mix: float = 0.65
    residual_luma_sigma: float = 3.5
    base_keep_sigma: float = 14.0  # coarse luma structure preserved by residual cleanup
    aa_sigma: float = 0.75    # per-sublattice RAW prefilter for chroma phases when aa=True
    base: str = "ahd"
    halo: int = 32            # even, preserves CFA phase under padding


PRESETS = {
    "balanced": CCDConfig(risk_gain=0.98, k_chroma=85.0, low_collapse=0.58, low_start=0.30,
                         olpf_scale=0.85, olpf_mix=0.85, olpf_lo=0.62, olpf_hi=0.88,
                         chroma_collapse=0.98, aa_sigma=0.65,
                         mid_chroma_gain=0.0, luma_moire_gain=0.0,
                         chroma_fill_gain=0.45, residual_passes=0),
    "clean": CCDConfig(risk_gain=1.12, k_chroma=115.0, low_collapse=0.78, low_start=0.25,
                       olpf_scale=1.05, olpf_mix=0.95, olpf_lo=0.52, olpf_hi=0.80,
                       chroma_collapse=0.92, aa_sigma=0.80,
                       mid_chroma_gain=0.06, luma_moire_gain=0.0,
                       chroma_fill_gain=0.60, residual_passes=1,
                       residual_chroma_mix=0.70, residual_luma_mix=0.35),
    "extreme": CCDConfig(risk_gain=1.34, k_chroma=160.0, low_collapse=0.93, low_start=0.18,
                         olpf_scale=1.30, olpf_mix=0.95, olpf_lo=0.52, olpf_hi=0.82,
                         chroma_collapse=0.99, aa_sigma=0.95,
                         mid_chroma_gain=0.10, luma_moire_gain=0.0,
                         chroma_fill_gain=0.70, residual_passes=2,
                         residual_chroma_mix=0.80, residual_luma_mix=0.45),
}


def method_preset(method: str) -> tuple[str, bool]:
    """Return (preset, preserve_cfa) for a ccd_* method id."""
    if not isinstance(method, str) or not method.startswith("ccd_"):
        raise ValueError(f"Unknown CCD method: {method}")
    tail = method[4:]
    preserve = tail.endswith("_cfa")
    preset = tail[:-4] if preserve else tail
    if preset not in PRESETS:
        raise ValueError(f"Unknown CCD method: {method}")
    return preset, preserve


def ccd_method_info(method: str) -> dict[str, Any]:
    preset, preserve = method_preset(method)
    cfg = PRESETS[preset]
    name = BASE_LABELS[preset] + (" / CFA 对照" if preserve else "")
    return {
        "id": method,
        "name": name,
        "description": DESCRIPTIONS[preset] + ("；最终恢复 CFA 实测采样作对照" if preserve else "；不强制保留 CFA 实测采样"),
        "backend": "NumPy/SciPy",
        "precision": "float32",
        "experimental": True,
        "preset": preset,
        "preserve_cfa": preserve,
        "config": asdict(cfg),
        "scales": list(SCALES),
        "risk_weights": dict(WEIGHTS),
        "risk_terms": {
            "chroma_hf_gain": CHROMA_HF_GAIN,
            "synergy_gain": SYNERGY_GAIN,
            "luma_chroma_gain": LUMA_CHROMA_GAIN,
            "mid_chroma_gain": cfg.mid_chroma_gain,
            "luma_moire_gain": cfg.luma_moire_gain,
            "hole_saturation_range": [HOLE_SAT_LOW, HOLE_SAT_HIGH],
            "hole_expand": HOLE_EXPAND,
            "hole_final_atten": HOLE_FINAL_ATTEN,
        },
    }


def ccd_method_label(method: str) -> str:
    preset, preserve = method_preset(method)
    return BASE_LABELS[preset] + (" / CFA" if preserve else "")


def ccd_from_method(raw, pattern="RGGB", method="ccd_balanced", *, return_diagnostics=False):
    preset, preserve = method_preset(method)
    return ccd(raw, pattern, preset, preserve_cfa=preserve, return_diagnostics=return_diagnostics)


# ---------------------------------------------------------------------------
# Small numerical helpers
# ---------------------------------------------------------------------------
def ramp(x, low, high):
    return np.clip((x - low) / (high - low), 0.0, 1.0).astype(np.float32)


def _box(x, size):
    return uniform_filter(x, size=(size, size) + (1,) * (x.ndim - 2), mode="mirror")


def _shift(x, dy=0, dx=0):
    p = max(abs(dy), abs(dx))
    if not p:
        return x
    pads = ((p, p), (p, p)) + ((0, 0),) * (x.ndim - 2)
    return np.pad(x, pads, mode="reflect")[p + dy:p + dy + x.shape[0],
                                             p + dx:p + dx + x.shape[1]]


def _fast_gaussian(x, sigma):
    """Isotropic blur; O(N) triple box for large sigma, exact Gaussian below 5.

    Both cases are symmetric and 90-degree rotation covariant.
    """
    sigma = float(sigma)
    if sigma <= 0.0:
        return np.asarray(x, dtype=np.float32).copy()
    if sigma <= 5.0:
        return gaussian_filter(x, (sigma, sigma) + (0,) * (x.ndim - 2),
                               mode="mirror").astype(np.float32)
    size = max(3, int(round(2.0 * sigma)) | 1)
    sizes = (size, size) + (1,) * (x.ndim - 2)
    out = uniform_filter(x, size=sizes, mode="mirror")
    out = uniform_filter(out, size=sizes, mode="mirror")
    out = uniform_filter(out, size=sizes, mode="mirror")
    return out.astype(np.float32)


def _max_autocorr(field, box_size, lags=PERIOD_LAGS):
    """Return (max normalized autocorrelation over lags, local energy)."""
    field = np.asarray(field, dtype=np.float32)
    energy = _box(field * field, box_size)
    rho = np.zeros(field.shape[:2], dtype=np.float32)
    for dy, dx in lags:
        nbr = _shift(field, dy, dx)
        denom = np.sqrt(np.maximum(energy * _box(nbr * nbr, box_size), 0.0)) + 1e-9
        rho = np.maximum(rho, np.abs(_box(field * nbr, box_size) / denom))
    return rho.astype(np.float32), energy.astype(np.float32)


def _carriers(shape, pattern):
    """+1 on R sites, -1 on B sites; the two G phases have opposite signs."""
    r = pattern.index("R")
    sx = np.where(np.arange(shape[1]) % 2 == r % 2, 1.0, -1.0).astype(np.float32)
    sy = np.where(np.arange(shape[0]) % 2 == r // 2, 1.0, -1.0).astype(np.float32)[:, None]
    return sx, sy


# ---------------------------------------------------------------------------
# Four-phase 2x2 superpixels
# ---------------------------------------------------------------------------
def _sublattices(raw, aa_sigma):
    """Split RAW into four CFA sublattices; optionally low-pass each separately."""
    raw_sub = [[raw[ci::2, cj::2] for cj in (0, 1)] for ci in (0, 1)]
    if aa_sigma and aa_sigma > 0:
        sub = [[gaussian_filter(p, aa_sigma, mode="mirror").astype(np.float32)
                for p in row] for row in raw_sub]
    else:
        sub = [[p.astype(np.float32, copy=True) for p in row] for row in raw_sub]
    return raw_sub, sub


def raw_prefilter(raw, pattern, sigma):
    """CFA-aware RAW-domain prefilter: blur each sublattice separately."""
    raw = np.asarray(raw, dtype=np.float32)
    if not sigma or sigma <= 0:
        return raw.copy()
    out = raw.copy()
    for idx in range(4):
        cy, cx = divmod(idx, 2)
        out[cy::2, cx::2] = gaussian_filter(raw[cy::2, cx::2], float(sigma), mode="mirror")
    return out.astype(np.float32)


def _phase_windows(sub, pattern, py, px):
    """Extract R, (G1+G2)/2 and B for 2x2 windows starting at (py, px) mod 2.

    Also returns the in-tile (a, b) offsets of the R and B sites so each plane
    can later be aligned using its own sub-lattice origin.
    """
    ny = min(sub[(py + a) % 2][0].shape[0] - (py + a) // 2 for a in (0, 1))
    nx = min(sub[0][(px + b) % 2].shape[1] - (px + b) // 2 for b in (0, 1))
    values = {"R": [], "G": [], "B": []}
    rpos = bpos = None
    for a in (0, 1):
        for b in (0, 1):
            cy, cx = (py + a) % 2, (px + b) % 2
            oy, ox = (py + a) // 2, (px + b) // 2
            color = pattern[cy * 2 + cx]
            values[color].append(sub[cy][cx][oy:oy + ny, ox:ox + nx])
            if color == "R":
                rpos = (a, b)
            elif color == "B":
                bpos = (a, b)
    g = 0.5 * (values["G"][0] + values["G"][1])
    return (values["R"][0].astype(np.float32), g.astype(np.float32),
            values["B"][0].astype(np.float32), rpos, bpos)


def _phase_coords(shape, origin_y, origin_x):
    """Coordinates for a phase lattice whose sample (i, j) sits at
    (origin_y + 2*i, origin_x + 2*j) in full-resolution pixel-centre indices."""
    h, w = shape
    yy = (np.arange(h, dtype=np.float32) - origin_y) * 0.5
    xx = (np.arange(w, dtype=np.float32) - origin_x) * 0.5
    return np.meshgrid(yy, xx, indexing="ij")


def _align_plane(plane, coords):
    yy, xx = coords
    return map_coordinates(plane, [yy, xx], order=1, mode="nearest",
                           prefilter=False).astype(np.float32)


def phase_superpixels(raw, pattern, aa_sigma=0.0, rgb=False):
    """Return the four aligned full-resolution phase reconstructions.

    A window starting at (py+2i, px+2j) contains R and B at tile corners and
    the two greens at the other corners.  Each plane is bilinearly aligned from
    its own sub-lattice origin to the original pixel grid (the G1/G2 average is
    centred at the window centre); planes are never blurred across different
    CFA colours.  Chroma planes are always returned; full RGB planes are only
    aligned when rgb=True.
    """
    raw, _ = validate(raw, pattern)
    raw_sub, sub = _sublattices(raw, aa_sigma)
    h, w = raw.shape
    phases = []
    for py in (0, 1):
        for px in (0, 1):
            r, g, b, rpos, bpos = _phase_windows(sub, pattern, py, px)
            # R and B sit at opposite corners of the 2x2 window; G1/G2 average
            # sits at the window centre.  Align each plane from its own origin.
            coords_r = _phase_coords((h, w), py + rpos[0], px + rpos[1])
            coords_b = _phase_coords((h, w), py + bpos[0], px + bpos[1])
            coords_g = _phase_coords((h, w), py + 0.5, px + 0.5)
            ar = _align_plane(r, coords_r)
            ag = _align_plane(g, coords_g)
            ab = _align_plane(b, coords_b)
            item = {"cr": (ar - ag).astype(np.float32), "cb": (ab - ag).astype(np.float32)}
            if rgb:
                item["rgb"] = np.stack([ar, ag, ab], axis=-1)
            phases.append(item)
    return phases


def green_inconsistency(raw, pattern):
    """Cubic interpolation of each green sub-lattice to a common full-res grid.

    Comparing raw G1/G2 at adjacent pixels would mostly measure real image
    gradients; interpolating both lattices first isolates their disagreement.
    """
    kernel = np.array([-1, 0, 9, 16, 9, 0, -1], np.float32) / 16.0
    green = []
    for idx, color in enumerate(pattern):
        if color != "G":
            continue
        cy, cx = divmod(idx, 2)
        plane = np.zeros(raw.shape, np.float32)
        plane[cy::2, cx::2] = raw[cy::2, cx::2]
        for axis in (0, 1):
            plane = convolve1d(plane, kernel, axis=axis, mode="mirror")
        green.append(plane)
    return np.abs(green[0] - green[1]).astype(np.float32)


# ---------------------------------------------------------------------------
# Multi-scale chroma
# ---------------------------------------------------------------------------
def chroma_level(chroma, scale):
    """Anti-aliased down/up-sampling of a two-channel chroma field to 1/scale."""
    if scale == 1:
        return chroma.astype(np.float32, copy=True)
    h, w = chroma.shape[:2]
    sigma = 0.5 * np.sqrt(max(scale * scale - 1.0, 0.0))
    smooth = gaussian_filter(chroma, (sigma, sigma, 0), mode="mirror")
    ny, nx = int(np.ceil(h / scale)), int(np.ceil(w / scale))

    # Centred coarse grids: for a given length n, positions are
    #   start + i*scale,  start = ((n-1) - (m-1)*scale)/2
    # so reflecting the axis (as np.rot90 does) maps the grid onto itself.
    # This keeps the pyramid exactly rotation-covariant even when n is not a
    # multiple of scale (e.g. 52/8 = 6.5).
    sy = 0.5 * ((h - 1) - (ny - 1) * scale)
    sx = 0.5 * ((w - 1) - (nx - 1) * scale)
    cy = sy + np.arange(ny, dtype=np.float32) * scale
    cx = sx + np.arange(nx, dtype=np.float32) * scale
    yy, xx = np.meshgrid(cy, cx, indexing="ij")
    coarse = np.stack([map_coordinates(smooth[..., c], [yy, xx], order=1,
                                       mode="nearest", prefilter=False)
                       for c in range(2)], axis=-1)
    fy = np.clip((np.arange(h, dtype=np.float32) - sy) / scale, 0, ny - 1)
    fx = np.clip((np.arange(w, dtype=np.float32) - sx) / scale, 0, nx - 1)
    yy, xx = np.meshgrid(fy, fx, indexing="ij")
    up = np.stack([map_coordinates(coarse[..., c], [yy, xx], order=1,
                                   mode="nearest", prefilter=False)
                   for c in range(2)], axis=-1)
    return up.astype(np.float32)


def chroma_pyramid(chroma):
    return [chroma_level(chroma, s) for s in SCALES]


def _select_scale(levels, risk):
    """Continuous blending between adjacent pyramid levels (knots 0.2..0.8)."""
    pos = np.clip((risk - RISK_KNOTS[0]) / 0.2, 0.0, float(len(SCALES) - 1))
    out = np.zeros_like(levels[0], dtype=np.float32)
    scale_map = np.zeros(risk.shape, dtype=np.float32)
    scale_weights = []
    for i, level in enumerate(levels):
        w = np.clip(1.0 - np.abs(pos - i), 0.0, 1.0).astype(np.float32)
        out += w[..., None] * level
        scale_map += w * SCALES[i]
        scale_weights.append(w)
    return out, scale_map, pos, np.stack(scale_weights, axis=-1)


# ---------------------------------------------------------------------------
# Risk estimation
# ---------------------------------------------------------------------------
def _risk_maps(raw, pattern, y, chroma, phase_chroma, cfg):
    """Moire / false-color risk in [0, 1] plus intermediates.

    Six base features are combined with a saturated high-frequency chroma
    detail prior, a green/periodic synergy term and saturation-gated hole
    closing.  Visual-first tuning allows stronger chroma/luma loss on risky
    texture while protecting plain color blocks and text edges.
    """
    v_c = 0.5 * (phase_chroma[..., 0].var(axis=0) + phase_chroma[..., 1].var(axis=0))
    phase_spread = np.sqrt(np.maximum(v_c, 0.0)).astype(np.float32)

    # 1. Four-phase chroma disagreement.
    f_div = ramp(gaussian_filter(phase_spread, 1.0, mode="mirror"), 0.012, 0.10)

    # 2. Disagreement between the two cubic-interpolated green sub-lattices.
    gdiff_s = gaussian_filter(green_inconsistency(raw, pattern), 1.0, mode="mirror")
    y_pos = np.maximum(y, 0.0)
    g_norm = gdiff_s / (0.03 + 0.25 * gaussian_filter(y_pos, 4.0, mode="mirror"))
    f_green_raw = ramp(g_norm, 0.08, 0.55)

    # 3. High-frequency luminance energy, relative to local level.
    hp_y = y - gaussian_filter(y, 1.3, mode="mirror")
    hf_rms = np.sqrt(gaussian_filter(hp_y * hp_y, 4.0, mode="mirror"))
    local_y = gaussian_filter(y_pos, 5.0, mode="mirror")
    rel_hf = hf_rms / (0.04 + local_y)
    f_hf = ramp(rel_hf, 0.025, 0.16)
    # A smooth ramp has green-lattice differences but no high-frequency energy.
    f_green = f_green_raw * ramp(rel_hf, 0.012, 0.06)

    # 4. Fast chroma sign alternation (neighbour anti-correlation).
    hp_c = chroma - gaussian_filter(chroma, (1.5, 1.5, 0), mode="mirror")
    hp_energy = np.maximum(_box((hp_c * hp_c).sum(-1), 7), 0.0)

    def anti_corr(dy, dx):
        nbr = _shift(hp_c, dy, dx)
        return _box((hp_c * nbr).sum(-1), 7) / (hp_energy + 1e-9)

    anti = np.clip(np.maximum(-anti_corr(0, 1), -anti_corr(1, 0)), 0.0, 1.0)
    hp_mag = np.sqrt(np.maximum(hp_energy, 0.0))
    f_alt = (anti * ramp(hp_mag, 0.002, 0.022)).astype(np.float32)
    # 4b. Saturated high-frequency chroma detail.  Four phases can agree on a
    # folded false colour (e.g. beyond-Nyquist corners of a zone plate); strong
    # rapidly-varying chroma is then still visually untrustworthy.
    chroma_mag = np.sqrt(np.maximum(_box((chroma * chroma).sum(-1), 7), 0.0))
    f_chroma_hf = (ramp(hp_mag, 0.045, 0.16) *
                   (0.35 + 0.65 * ramp(chroma_mag, 0.25, 0.60))).astype(np.float32)
    hole_sat = ramp(chroma_mag, HOLE_SAT_LOW, HOLE_SAT_HIGH)

    # 5. Bayer H/V carrier demodulation: strength and H/V mismatch.
    sx, sy = _carriers(raw.shape, pattern)
    centered = raw - gaussian_filter(raw, 5.0, mode="mirror")
    demod_h = gaussian_filter(centered * sx, 5.0, mode="mirror")
    demod_v = gaussian_filter(centered * sy, 5.0, mode="mirror")
    demod_d = gaussian_filter(centered * sx * sy, 5.0, mode="mirror")
    local_std = np.sqrt(gaussian_filter(centered * centered, 5.0, mode="mirror") + 1e-8)
    strength = np.sqrt(demod_h ** 2 + demod_v ** 2 + demod_d ** 2) / (local_std + 0.003)
    # Compare carrier magnitudes: a 90-degree rotation may flip the relative
    # sign of the H/V carriers, which is physically equivalent.
    hv_mismatch = np.abs(np.abs(demod_h) - np.abs(demod_v)) / (np.abs(demod_h) + np.abs(demod_v) + 0.002)
    diag_share = np.abs(demod_d) / (np.abs(demod_h) + np.abs(demod_v) + np.abs(demod_d) + 0.002)
    # A constant colour has strong but perfectly consistent H/V carriers;
    # risk comes from H/V disagreement, not from carrier amplitude alone.
    f_carrier = (ramp(strength, 0.22, 0.75) *
                 ramp(hv_mismatch, 0.12, 0.75)).astype(np.float32)

    # 6. Local periodicity via normalised high-pass autocorrelation.
    hp1 = y - gaussian_filter(y, 1.0, mode="mirror")
    energy = _box(hp1 * hp1, 9)
    rho = np.zeros_like(y, dtype=np.float32)
    # Rotation-complete lag set (all axis/diagonal signs) keeps the map 90-degree covariant.
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-2, 0), (2, 0), (0, -2), (0, 2),
                   (-1, -1), (-1, 1), (1, -1), (1, 1)):
        nbr = _shift(hp1, dy, dx)
        denom = np.sqrt(np.maximum(energy * _box(nbr * nbr, 9), 0.0)) + 1e-9
        rho = np.maximum(rho, np.abs(_box(hp1 * nbr, 9) / denom))
    f_periodic = (ramp(rho, 0.22, 0.68) * ramp(rel_hf, 0.015, 0.075)).astype(np.float32)

    # Structured texture gate separates periodic aliasing from random noise:
    # random noise produces little carrier/autocorrelation/sign-alternation.
    structure = np.maximum.reduce([f_carrier, f_periodic, f_alt])

    # 7. Coarse luminance periodicity: visible stripe/moire bands at ~2-8 px.
    y_mid = (gaussian_filter(y, 2.0, mode="mirror") -
             gaussian_filter(y, 8.0, mode="mirror")).astype(np.float32)
    rho_mid, mid_energy = _max_autocorr(y_mid, 11)
    mid_rel = np.sqrt(np.maximum(mid_energy, 0.0)) / (
        0.03 + gaussian_filter(y_pos, 8.0, mode="mirror"))
    f_luma_moire = (ramp(rho_mid, 0.22, 0.66) * ramp(mid_rel, 0.018, 0.10)).astype(np.float32)

    # 8. Mid-frequency chroma waves/patches (~2-8 px), only where structured
    # aliasing evidence exists (keeps random noise and smooth colour safe).
    c_mid = (gaussian_filter(chroma, (2.0, 2.0, 0), mode="mirror") -
             gaussian_filter(chroma, (8.0, 8.0, 0), mode="mirror")).astype(np.float32)
    c_mid_rms = np.sqrt(np.maximum(_box((c_mid * c_mid).sum(-1), 11), 0.0)).astype(np.float32)
    f_chroma_mid = (ramp(c_mid_rms, 0.035, 0.14) *
                    ramp(structure, 0.35, 0.80)).astype(np.float32)

    features = {
        "divergence": f_div,
        "green": f_green,
        "hf": f_hf,
        "alternation": f_alt,
        "chroma_hf": f_chroma_hf,
        "chroma_mid": f_chroma_mid,
        "luma_moire": f_luma_moire,
        "carrier": f_carrier,
        "periodic": f_periodic,
    }
    evidence = sum(WEIGHTS[k] * features[k] for k in WEIGHTS)
    base_risk = evidence * (0.45 + 0.55 * structure)
    # Synergy for patterns where all phases can agree on the same false colour
    # (e.g. near-Nyquist horizontal bars): green-lattice disagreement together
    # with periodic detail is strong evidence even when phase spread is zero.
    synergy = f_green * f_periodic * (1.0 - 0.55 * f_div)
    # High-synergy gate isolates near-Nyquist aliased bars from ordinary text
    # strokes (text synergy ~0.24, bars ~0.88) before it can drive luma OLPF.
    f_luma_alias = (ramp(synergy, 0.35, 0.75) * synergy).astype(np.float32)
    features["luma_alias"] = f_luma_alias

    # Low-frequency true-colour protection: strong, phase-consistent, smooth
    # chroma is unlikely to be a Bayer beat pattern.
    c_low = gaussian_filter(chroma, (6.0, 6.0, 0), mode="mirror")
    lp_mag = np.sqrt(np.maximum((c_low * c_low).sum(-1), 0.0))
    local_mag = np.sqrt(np.maximum(_box((chroma * chroma).sum(-1), 13), 0.0)) + 0.01
    v_low = gaussian_filter(v_c, 6.0, mode="mirror")
    lp_stable = np.exp(-cfg.k_chroma * v_low)
    protect = (ramp(lp_mag, 0.025, 0.16) *
               ramp(lp_mag / local_mag, 0.55, 0.90) * lp_stable)
    guard = (1.0 - 0.45 * protect)
    f_chroma_mid = (f_chroma_mid * (1.0 - 0.75 * protect)).astype(np.float32)
    features["chroma_mid"] = f_chroma_mid
    chroma_risk = (base_risk + CHROMA_HF_GAIN * f_chroma_hf + SYNERGY_GAIN * synergy +
                   cfg.mid_chroma_gain * f_chroma_mid)

    # Low-luminance protection; avoid collapsing near-black noise.
    lum_gate = 0.10 + 0.90 * ramp(gaussian_filter(y_pos, 2.0, mode="mirror"), 0.006, 0.035)

    risk_raw = np.clip(chroma_risk * cfg.risk_gain * guard * lum_gate, 0.0, 1.0)
    # Folded colour blobs have low-risk holes where local gradients vanish.
    # A grey closing fills enclosed valleys without expanding open boundaries,
    # then a light blur keeps the transition continuous.
    risk_base = gaussian_filter(risk_raw, 1.2, mode="mirror").astype(np.float32)
    if cfg.risk_close and cfg.risk_close > 1:
        risk_closed = gaussian_filter(
            grey_closing(risk_raw, size=(cfg.risk_close, cfg.risk_close), mode="mirror"),
            1.2, mode="mirror").astype(np.float32)
    else:
        risk_closed = risk_base
    # Grey closing fills low-risk holes inside folded blobs, but only where
    # superpixel chroma is unusually saturated (outside normal sRGB gamut
    # range); ordinary colored blocks and text edges keep their local risk.
    hole_weight = maximum_filter(hole_sat, size=(HOLE_EXPAND, HOLE_EXPAND), mode="mirror")
    risk = np.clip(risk_base + (risk_closed - risk_base) * hole_weight, 0.0, 1.0)

    # Luma OLPF also sees a little saturated chroma detail, but not the
    # green/periodic synergy term; hole filling keeps folded-luma cores soft.
    luma_raw = np.clip((base_risk + LUMA_CHROMA_GAIN * f_chroma_hf +
                        cfg.luma_moire_gain * f_luma_alias) * cfg.risk_gain * guard * lum_gate,
                       0.0, 1.0)
    luma_base = gaussian_filter(luma_raw, 1.2, mode="mirror").astype(np.float32)
    if cfg.luma_close and cfg.luma_close > 1:
        luma_closed = gaussian_filter(
            grey_closing(luma_raw, size=(cfg.luma_close, cfg.luma_close), mode="mirror"),
            1.2, mode="mirror").astype(np.float32)
    else:
        luma_closed = luma_base
    risk_luma = np.clip(luma_base + (luma_closed - luma_base) * hole_weight, 0.0, 1.0)
    features.update(phase_spread=phase_spread, v_c=v_c.astype(np.float32),
                    protection=protect.astype(np.float32), structure=structure.astype(np.float32),
                    synergy=synergy.astype(np.float32), chroma_mag=chroma_mag.astype(np.float32),
                    hole_sat=hole_sat.astype(np.float32), hole_weight=hole_weight.astype(np.float32))
    return risk, risk_luma, features


# ---------------------------------------------------------------------------
# Virtual optical low-pass filter on luma
# ---------------------------------------------------------------------------
def _virtual_olpf(y, risk, cfg):
    # Only genuinely high-risk areas receive luma blur; otherwise ordinary
    # sub-Nyquist texture (e.g. sharp sine bars) would be softened needlessly.
    luma_risk = ramp(risk, cfg.olpf_lo, cfg.olpf_hi)
    sigmas = np.asarray(OLPF_SIGMAS, dtype=np.float32) * float(cfg.olpf_scale)
    assert sigmas[0] == 0.0
    blurs = [y.astype(np.float32, copy=False)]
    for s in sigmas[1:]:
        blurs.append(_fast_gaussian(y, float(s)))
    target = np.interp(luma_risk, OLPF_RISK, sigmas).astype(np.float32)
    idx = np.clip(np.searchsorted(sigmas, target, side="right") - 1, 0, len(sigmas) - 2)
    low_s, high_s = sigmas[idx], sigmas[idx + 1]
    t = np.clip((target - low_s) / np.maximum(high_s - low_s, 1e-6), 0.0, 1.0).astype(np.float32)
    y_blur = (1.0 - t) * np.choose(idx, blurs) + t * np.choose(idx + 1, blurs)
    mix = (cfg.olpf_mix * luma_risk).astype(np.float32)
    y_out = (1.0 - mix) * y + mix * y_blur
    return y_out.astype(np.float32), mix, target, luma_risk


def _neighborhood_chroma(chroma, weights, sigma):
    """Confidence-weighted multi-scale diffusion of trustworthy colour.

    Risky areas borrow smooth colour from confident surroundings instead of
    collapsing to grey holes.  All kernels are isotropic so the result stays
    rotation covariant.
    """
    chroma = np.asarray(chroma, dtype=np.float32)
    w = np.asarray(weights, dtype=np.float32)
    w3 = w[..., None]
    fill = np.zeros_like(chroma, dtype=np.float32)
    filled = np.zeros(chroma.shape[:2], dtype=np.float32)
    for s in (float(sigma), float(sigma) * 2.0, float(sigma) * 4.0):
        num = _fast_gaussian(chroma * w3, s)
        den = _fast_gaussian(w, s)
        cand = num / np.maximum(den, 1e-6)[..., None]
        conf = ramp(den, 0.01, 0.10)
        take = conf * (1.0 - filled)
        fill += take[..., None] * cand
        filled = np.clip(filled + take, 0.0, 1.0)
    wsum = float(w.sum())
    if wsum > 1e-6:
        global_mean = (chroma * w3).sum(axis=(0, 1)) / wsum
    else:
        global_mean = chroma.mean(axis=(0, 1))
    # If almost no confident pixels exist (e.g. whole-frame stripes), do not
    # inject an arbitrary global colour: report low reliability instead.
    global_conf = float(ramp(np.asarray(np.mean(w), dtype=np.float32), 0.01, 0.12))
    fill += ((1.0 - filled) * global_conf)[..., None] * global_mean[None, None, :]
    reliability = np.clip(filled + (1.0 - filled) * global_conf, 0.0, 1.0).astype(np.float32)
    return fill.astype(np.float32), reliability


def _residual_risk(y, chroma, base_risk, luma_risk=None, synergy=None):
    """Residual moire risk re-measured on the *output* of a CCD pass.

    Returns (chroma_residual_risk, luma_residual_risk) in [0, 1].  The chroma
    branch uses both high and mid bands and is gated by existing risk so plain
    fine colour detail is not progressively erased across passes.
    """
    y = np.asarray(y, dtype=np.float32)
    chroma = np.asarray(chroma, dtype=np.float32)
    y_pos = np.maximum(y, 0.0)

    hp_y = (y - _fast_gaussian(y, 1.2)).astype(np.float32)
    rho, energy = _max_autocorr(hp_y, 9)
    rel = np.sqrt(np.maximum(energy, 0.0)) / (0.04 + _fast_gaussian(y_pos, 5.0))
    luma_fine = ramp(rho, 0.24, 0.68) * ramp(rel, 0.014, 0.075)

    y_mid = (_fast_gaussian(y, 2.0) - _fast_gaussian(y, 8.0)).astype(np.float32)
    rho_mid, mid_energy = _max_autocorr(y_mid, 11)
    rel_mid = np.sqrt(np.maximum(mid_energy, 0.0)) / (0.03 + _fast_gaussian(y_pos, 8.0))
    luma_coarse = ramp(rho_mid, 0.22, 0.66) * ramp(rel_mid, 0.016, 0.10)
    luma = np.maximum(luma_fine, luma_coarse).astype(np.float32)

    c_hp = (chroma - _fast_gaussian(chroma, 1.5)).astype(np.float32)
    c_mid = (_fast_gaussian(chroma, 2.0) - _fast_gaussian(chroma, 8.0)).astype(np.float32)
    e_hp = np.sqrt(np.maximum(_box((c_hp * c_hp).sum(-1), 9), 0.0))
    e_mid = np.sqrt(np.maximum(_box((c_mid * c_mid).sum(-1), 11), 0.0))
    c_energy = (e_hp + 0.8 * e_mid).astype(np.float32)
    gate = ramp(_fast_gaussian(np.asarray(base_risk, dtype=np.float32), 2.0), 0.62, 0.88)
    if luma_risk is None:
        luma_gate = gate
    else:
        # Luma cleanup only continues where the primary OLPF already judged the
        # area to be moire-prone, OR where strong spatially-coherent green/
        # periodic synergy marks a texture (fabric) that is clearly not text.
        luma_gate = ramp(_fast_gaussian(np.asarray(luma_risk, dtype=np.float32), 2.0),
                         0.30, 0.68)
        if synergy is not None:
            syn_gate = (ramp(_fast_gaussian(np.asarray(synergy, dtype=np.float32), 3.0),
                             0.50, 0.75) *
                        ramp(_fast_gaussian(np.asarray(base_risk, dtype=np.float32), 3.0),
                             0.62, 0.88))
            luma_gate = np.maximum(luma_gate, syn_gate).astype(np.float32)
    chroma_fine = ramp(c_energy, 0.012, 0.065) * (0.25 + 0.75 * gate)
    chroma_periodic = ramp(c_energy, 0.018, 0.070) * luma
    chroma_out = (np.maximum(chroma_fine, chroma_periodic) * gate).astype(np.float32)
    return chroma_out, (luma * luma_gate).astype(np.float32)


# ---------------------------------------------------------------------------
# Core (operates on already padded RAW)
# ---------------------------------------------------------------------------
def _ccd_core(raw, pattern, cfg, want_diagnostics=False):
    raw, mask = validate(raw, pattern)
    h, w = raw.shape

    # Optional CFA-aware RAW-domain prefilter: each sublattice is filtered
    # separately (no cross-colour mixing).  It is used only for the superpixel
    # chroma path; the luma base and all risk features always stay on the
    # un-prefiltered RAW so aliasing evidence cannot be smoothed away.
    pre_raw = raw_prefilter(raw, pattern, cfg.aa_sigma) if cfg.aa_sigma > 0 else raw

    # High-resolution luma from an independent base reconstruction.
    base_name = cfg.base.lower()
    if base_name == "ahd":
        base = ahd(raw, pattern)
    elif base_name == "mhc":
        base = mhc(raw, pattern)
    else:
        raise ValueError(f"Unknown CCD luma base: {cfg.base}")
    y0 = (0.25 * base[..., 0] + 0.5 * base[..., 1] + 0.25 * base[..., 2]).astype(np.float32)

    # Four 2x2 superpixel phases, aligned to original pixel coordinates.
    # Risk estimation always uses the un-prefiltered phases: smoothing each
    # CFA sub-lattice first would make aliased phases agree and hide risk.
    risk_phases = phase_superpixels(raw, pattern, aa_sigma=0.0, rgb=False)
    risk_chroma = np.stack([np.stack([p["cr"], p["cb"]], axis=-1) for p in risk_phases], axis=0)
    chroma_risk0 = np.median(risk_chroma, axis=0).astype(np.float32)
    if cfg.aa_sigma > 0:
        phases = phase_superpixels(pre_raw, pattern, aa_sigma=0.0, rgb=want_diagnostics)
    elif want_diagnostics:
        phases = phase_superpixels(raw, pattern, aa_sigma=0.0, rgb=True)
    else:
        phases = risk_phases
    phase_rgb = (np.stack([p["rgb"] for p in phases], axis=0).astype(np.float32)
                 if want_diagnostics else None)
    phase_chroma = np.stack([np.stack([p["cr"], p["cb"]], axis=-1) for p in phases], axis=0)
    # Robust base chroma: coordinate-wise median of the four phase estimates.
    chroma0 = np.median(phase_chroma, axis=0).astype(np.float32)

    # Risk and colour confidence are computed from un-prefiltered phases.
    # Phase agreement alone is not enough: horizontal/vertical stripes can
    # make all four phases agree on the same false colour, so the combined
    # risk also lowers colour trust.
    risk, risk_luma, features = _risk_maps(raw, pattern, y0, chroma_risk0, risk_chroma, cfg)
    v_s = gaussian_filter(features["v_c"], 1.2, mode="mirror")
    phase_confidence = np.exp(-cfg.k_chroma * v_s).astype(np.float32)
    risk_confidence = 1.0 - 0.92 * ramp(risk, 0.12, 0.78)
    confidence = np.clip(phase_confidence * risk_confidence, 0.0, 1.0).astype(np.float32)

    # Dynamic multi-scale chroma resolution (1x .. 16x).
    levels = chroma_pyramid(chroma0)
    chroma_ms, scale_map, scale_pos, scale_weights = _select_scale(levels, risk)

    # Chroma collapse: keep low-frequency colour, attenuate detail by phase trust,
    # and attenuate low-frequency colour too when the risk is severe.
    chroma_low = gaussian_filter(chroma_ms, (cfg.low_sigma, cfg.low_sigma, 0), mode="mirror")
    chroma_detail = chroma_ms - chroma_low
    low_keep = (1.0 - cfg.low_collapse * ramp(risk, cfg.low_start, 0.95)).astype(np.float32)
    # Saturated high-frequency chroma usually folds into low-frequency colour
    # blobs; damp the remaining low-frequency chroma as well (visual-first).
    saturation = maximum_filter(features["hole_sat"], size=(HOLE_EXPAND, HOLE_EXPAND), mode="mirror")
    hole_support = saturation * ramp(risk, 0.35, 0.75)
    collapse_support = np.maximum(features["chroma_hf"], hole_support)
    low_keep = (low_keep * (1.0 - cfg.chroma_collapse * collapse_support)).astype(np.float32)
    low_keep = np.clip(low_keep, 0.0, 1.0)
    chroma_out = low_keep[..., None] * chroma_low + confidence[..., None] * chroma_detail
    # Final safety clamp for the cores of folded, over-saturated blobs: once
    # the hole-filled risk is high there, any surviving chroma is untrustworthy.
    out_sat = (features["hole_weight"] * ramp(risk, 0.55, 0.80)).astype(np.float32)
    chroma_out = chroma_out * (1.0 - HOLE_FINAL_ATTEN * out_sat)[..., None]

    # Neighbourhood colour reconstruction: risky texture borrows smooth hue
    # from confident surroundings rather than collapsing to grey holes.
    # Only confidently clean pixels (low risk AND phase agreement) may donate
    # colour; moderately risky texture must not leak false hue into fill cores.
    stable_w = ((1.0 - ramp(risk, 0.05, 0.35)) * phase_confidence).astype(np.float32)
    chroma_fill, fill_reliability = _neighborhood_chroma(chroma0, stable_w, cfg.chroma_fill_sigma)
    fill_mix = (cfg.chroma_fill_gain * ramp(risk, 0.65, 0.98) *
                (1.0 - 0.85 * out_sat) * fill_reliability).astype(np.float32)
    chroma_out = ((1.0 - fill_mix)[..., None] * chroma_out +
                  fill_mix[..., None] * chroma_fill).astype(np.float32)

    # Virtual OLPF on high-resolution luma.
    y_out, olpf_mix, olpf_sigma, luma_risk = _virtual_olpf(y0, risk_luma, cfg)

    # Bounded residual cleanup: re-detect surviving moire on the output and
    # apply stronger local smoothing only where stripes/colour oscillation
    # remain.  Luma cleanup preserves the coarse base layer (contrast/contours).
    residual_chroma_risk = np.zeros((h, w), dtype=np.float32)
    residual_luma_risk = np.zeros((h, w), dtype=np.float32)
    residual_chroma_mix = np.zeros((h, w), dtype=np.float32)
    residual_luma_mix = np.zeros((h, w), dtype=np.float32)
    for _ in range(max(0, int(cfg.residual_passes))):
        r_chroma, r_luma = _residual_risk(y_out, chroma_out, risk, luma_risk,
                                          features["synergy"])
        residual_chroma_risk = np.maximum(residual_chroma_risk, r_chroma)
        residual_luma_risk = np.maximum(residual_luma_risk, r_luma)
        kc = (cfg.residual_chroma_mix * ramp(r_chroma, 0.25, 0.85) *
              fill_reliability).astype(np.float32)
        if np.any(kc > 0):
            chroma_out = ((1.0 - kc)[..., None] * chroma_out +
                          kc[..., None] * chroma_fill).astype(np.float32)
        kl = (cfg.residual_luma_mix * ramp(r_luma, 0.30, 0.85)).astype(np.float32)
        if np.any(kl > 0):
            y_base = _fast_gaussian(y_out, cfg.base_keep_sigma)
            y_detail_soft = y_base + _fast_gaussian(y_out - y_base, cfg.residual_luma_sigma)
            y_out = ((1.0 - kl) * y_out + kl * y_detail_soft).astype(np.float32)
        residual_chroma_mix = np.maximum(residual_chroma_mix, kc)
        residual_luma_mix = np.maximum(residual_luma_mix, kl)

    suppressed = (chroma_ms - chroma_out).astype(np.float32)

    # Invert Y/Cr/Cb (Cr=R-G, Cb=B-G).  Deliberately no CFA re-insertion here.
    cr, cb = chroma_out[..., 0], chroma_out[..., 1]
    g = y_out - 0.25 * (cr + cb)
    rgb = np.stack([g + cr, g, g + cb], axis=-1).astype(np.float32)
    rgb = np.nan_to_num(rgb, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    diagnostics = {
        "chroma_hf": features["chroma_hf"],
        "phase_rgb": phase_rgb,
        "phase_divergence": features["divergence"],
        "phase_spread": features["phase_spread"],
        "hf_energy": features["hf"],
        "risk": risk,
        "risk_luma": risk_luma,
        "confidence": confidence,
        "phase_confidence": phase_confidence,
        "luma_risk": luma_risk,
        "scale": scale_map.astype(np.float32),
        "scale_pos": scale_pos.astype(np.float32),
        "scale_weights": scale_weights.astype(np.float32),
        "chroma_residual": suppressed.astype(np.float32),
        "suppressed_magnitude": np.sqrt((suppressed * suppressed).sum(-1)).astype(np.float32),
        "low_keep": low_keep,
        "olpf_mix": olpf_mix,
        "olpf_sigma": olpf_sigma,
        "features": {k: v.astype(np.float32) for k, v in features.items()},
        "hole_weight": features["hole_weight"],
        "chroma_fill": chroma_fill,
        "fill_reliability": fill_reliability,
        "fill_mix": fill_mix,
        "residual_risk": residual_chroma_risk,
        "residual_luma_risk": residual_luma_risk,
        "residual_chroma_mix": residual_chroma_mix,
        "residual_luma_mix": residual_luma_mix,
        "base_luma": y0,
        "output_luma": y_out,
        "preset": cfg,
        "raw": raw if want_diagnostics else None,
        "mask": mask if want_diagnostics else None,
    }
    return rgb, diagnostics


def _crop_diagnostics(diag, halo, shape):
    h, w = shape

    def crop(x):
        if x.ndim == 2:
            return x[halo:halo + h, halo:halo + w].copy()
        return x[:, halo:halo + h, halo:halo + w].copy() if x.shape[0] in (4,) and x.shape[-1] == 3 else x[halo:halo + h, halo:halo + w].copy()

    out = {}
    for key, value in diag.items():
        if value is None:
            out[key] = None
        elif key == "features":
            out[key] = {k: crop(v) for k, v in value.items()}
        elif key in ("preset",):
            out[key] = value
        elif key == "scale_weights":
            out[key] = value[halo:halo + h, halo:halo + w].copy()
        elif key == "raw":
            out[key] = value[halo:halo + h, halo:halo + w].copy()
        elif key == "mask":
            out[key] = value[halo:halo + h, halo:halo + w].copy()
        elif key == "phase_rgb":
            out[key] = value[:, halo:halo + h, halo:halo + w].copy()
        elif key == "chroma_residual":
            out[key] = value[halo:halo + h, halo:halo + w].copy()
        elif isinstance(value, np.ndarray):
            out[key] = value[halo:halo + h, halo:halo + w].copy()
        else:
            out[key] = value
    return out


def ccd(raw, pattern="RGGB", preset="balanced", *, preserve_cfa=False,
        aa=False, config=None, return_diagnostics=False, halo=None):
    """Chroma Collapse Debayer.

    Parameters
    ----------
    raw : 2-D float array
        Normalized linear Bayer values (after BLC and white balance).
    pattern : RGGB, BGGR, GRBG or GBRG.
    preset : balanced, clean or extreme.
    preserve_cfa : restore measured CFA samples in the final RGB (comparison only).
    aa : optional anti-alias superpixel version.  False (default) uses raw CFA
         samples per window; True low-passes each CFA sub-lattice separately
         with the preset's aa_sigma before building superpixels.
    config : optional explicit CCDConfig (overrides preset).
    return_diagnostics : also return a dict of intermediate maps.
    """
    if pattern not in PATTERNS:
        raise ValueError(f"Unsupported Bayer pattern: {pattern}")
    if isinstance(preset, str) and preset.startswith("ccd_"):
        preset, encoded_preserve = method_preset(preset)
        preserve_cfa = preserve_cfa or encoded_preserve
    if config is None:
        if preset not in PRESETS:
            raise ValueError(f"Unknown CCD preset: {preset}")
        cfg = PRESETS[preset]
    else:
        cfg = config
    if not aa:
        cfg = replace(cfg, aa_sigma=0.0)
    elif cfg.aa_sigma <= 0:
        cfg = replace(cfg, aa_sigma=0.75)
    raw, _ = validate(raw, pattern)
    raw = np.asarray(raw, dtype=np.float32)
    h, w = raw.shape
    pad = int(cfg.halo if halo is None else halo)
    if pad % 2:
        pad += 1
    padded = np.pad(raw, pad, mode="reflect") if pad > 0 else raw
    rgb_p, diag_p = _ccd_core(padded, pattern, cfg, want_diagnostics=return_diagnostics)
    if pad > 0:
        rgb = rgb_p[pad:pad + h, pad:pad + w].copy()
        diag = _crop_diagnostics(diag_p, pad, (h, w))
    else:
        rgb, diag = rgb_p, diag_p
    if preserve_cfa:
        rgb = np.where(masks((h, w), pattern), raw[..., None], rgb).astype(np.float32)
    diag["final"] = rgb.copy()
    diag["preserve_cfa"] = bool(preserve_cfa)
    diag["aa_sigma"] = float(cfg.aa_sigma)
    return (rgb.astype(np.float32), diag) if return_diagnostics else rgb.astype(np.float32)


# ---------------------------------------------------------------------------
# Diagnostics visualisation helpers (shared by app and study script)
# ---------------------------------------------------------------------------
def _colormap(values, name="inferno"):
    """Compact continuous maps from [0, 1] to sRGB display values."""
    t = np.clip(np.asarray(values, dtype=np.float32), 0.0, 1.0)
    if name == "inferno":
        stops = np.array([[0.02, 0.02, 0.06], [0.28, 0.04, 0.30], [0.63, 0.13, 0.36],
                          [0.90, 0.32, 0.14], [0.99, 0.68, 0.08], [0.99, 0.98, 0.65]], np.float32)
    elif name == "viridis":
        stops = np.array([[0.27, 0.00, 0.33], [0.23, 0.32, 0.55], [0.13, 0.57, 0.55],
                          [0.37, 0.78, 0.38], [0.99, 0.99, 0.15]], np.float32)
    elif name == "scale":
        stops = np.array([[0.10, 0.18, 0.36], [0.15, 0.50, 0.66], [0.16, 0.78, 0.58],
                          [0.72, 0.88, 0.25], [0.98, 0.58, 0.12], [0.82, 0.16, 0.16]], np.float32)
    else:
        raise ValueError(name)
    axis = np.linspace(0.0, 1.0, len(stops), dtype=np.float32)
    out = np.empty((*t.shape, 3), np.float32)
    for c in range(3):
        out[..., c] = np.interp(t, axis, stops[:, c])
    return out


def _norm_heat(values, high=None):
    v = np.asarray(values, dtype=np.float32)
    if high is None:
        positive = v[v > 0]
        high = float(np.percentile(positive, 99.5)) if positive.size else 1.0
        high = max(high, 1e-6)
    return np.clip(v / high, 0.0, 1.0)


def diagnostics_gallery(diag, display=None):
    """Return ordered display-ready RGB panels (float 0..1) for the UI/report.

    Keys: four phase reconstructions, phase divergence, HF luma energy, risk,
    confidence, effective chroma scale, suppressed chroma residual, final.
    """
    def gamma(x):
        return np.clip(x, 0.0, 1.0) ** (1.0 / 2.2)

    phases = diag["phase_rgb"]
    panels = {}
    for i, ((py, px), img) in enumerate(zip(((0, 0), (0, 1), (1, 0), (1, 1)), phases)):
        panels[f"Phase {i} ({py},{px})"] = gamma(img)
    panels["相位色度分歧"] = _colormap(diag["phase_divergence"], "inferno")
    panels["高频亮度能量"] = _colormap(diag["hf_energy"], "inferno")
    panels["摩尔纹风险图"] = _colormap(diag["risk"], "inferno")
    panels["色度可信度"] = _colormap(diag["confidence"], "viridis")
    scale_pos = np.log2(np.maximum(diag["scale"], 1.0)) / 4.0
    panels["实际色度尺度 (1×–16×)"] = _colormap(scale_pos, "scale")
    panels["被压制的色度残差"] = _colormap(_norm_heat(diag["suppressed_magnitude"]), "inferno")
    panels["残余摩尔纹风险"] = _colormap(
        np.maximum(diag.get("residual_risk", np.zeros(diag["risk"].shape, np.float32)),
                   diag.get("residual_luma_risk", np.zeros(diag["risk"].shape, np.float32))),
        "inferno")
    panels["最终重建"] = gamma(diag["final"] if display is None else display)
    return panels


def ccd_summary(diag):
    """Small JSON-friendly summary for manifests and reports."""
    risk = np.asarray(diag["risk"], dtype=np.float32)
    scale = np.asarray(diag["scale"], dtype=np.float32)
    conf = np.asarray(diag["confidence"], dtype=np.float32)
    return {
        "mean_risk": float(risk.mean()),
        "high_risk_fraction": float((risk >= 0.6).mean()),
        "mean_effective_scale": float(scale.mean()),
        "scale_16x_fraction": float((scale >= 12.0).mean()),
        "mean_confidence": float(conf.mean()),
        "mean_olpf_sigma": float(np.asarray(diag["olpf_sigma"], dtype=np.float32).mean()),
        "mean_suppressed_chroma": float(np.asarray(diag["suppressed_magnitude"], dtype=np.float32).mean()),
        "mean_chroma_fill_mix": float(np.asarray(diag.get("fill_mix", 0.0), dtype=np.float32).mean()),
        "mean_residual_chroma_mix": float(np.asarray(diag.get("residual_chroma_mix", 0.0), dtype=np.float32).mean()),
        "mean_residual_luma_mix": float(np.asarray(diag.get("residual_luma_mix", 0.0), dtype=np.float32).mean()),
        "residual_passes": int(getattr(diag.get("preset"), "residual_passes", 0)),
        "preset": diag.get("preset").__dict__ if isinstance(diag.get("preset"), CCDConfig) else None,
        "preserve_cfa": bool(diag.get("preserve_cfa", False)),
        "aa_sigma": float(diag.get("aa_sigma", 0.0)),
    }
