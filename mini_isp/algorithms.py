"""NumPy/SciPy algorithms and explicit Colour/OpenCV adapters, CFA-safe borders.

AHD is an educational implementation of directional candidates, CIELab
homogeneity selection and iterative color-difference artifact suppression.
It does not claim bit equivalence with dcraw/LibRaw.
"""
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.ndimage import convolve, median_filter
from .extra_algorithms import menon_refined,menon_unrefined,opencv_ea,opencv_vng

PATTERNS = ("RGGB", "BGGR", "GRBG", "GBRG")


def masks(shape, pattern="RGGB"):
    if pattern not in PATTERNS:
        raise ValueError(f"Unsupported Bayer pattern: {pattern}")
    yy, xx = np.indices(shape)
    tile = np.array(["RGB".index(c) for c in pattern]).reshape(2, 2)
    labels = tile[yy % 2, xx % 2]
    return np.stack([labels == i for i in range(3)], axis=-1)


def mosaic(rgb, pattern="RGGB"):
    return np.sum(np.asarray(rgb, np.float32) * masks(rgb.shape[:2], pattern), axis=-1)


def _conv(x, kernel):
    # 'mirror', rather than 'reflect', preserves even/odd CFA phase at the edge.
    return convolve(x, np.asarray(kernel, np.float32), mode="mirror")


def validate(raw, pattern):
    raw = np.asarray(raw, np.float32)
    if raw.ndim != 2 or min(raw.shape) < 8 or not np.isfinite(raw).all():
        raise ValueError("Bayer input must be a finite 2D array, at least 8×8.")
    return raw, masks(raw.shape, pattern)


def bilinear(raw, pattern="RGGB"):
    raw, mask = validate(raw, pattern)
    kernel = [[1, 2, 1], [2, 4, 2], [1, 2, 1]]
    planes = []
    for c in range(3):
        weights = _conv(mask[..., c].astype(np.float32), kernel)
        planes.append(_conv(raw * mask[..., c], kernel) / np.maximum(weights, 1e-8))
    return np.where(mask, raw[..., None], np.stack(planes, -1)).astype(np.float32)


def mhc(raw, pattern="RGGB"):
    raw, mask = validate(raw, pattern)
    kg = np.array([[0,0,-1,0,0], [0,0,2,0,0], [-1,2,4,2,-1],
                   [0,0,2,0,0], [0,0,-1,0,0]], np.float32) / 8
    kh = np.array([[0,0,.5,0,0], [0,-1,0,-1,0], [-1,4,5,4,-1],
                   [0,-1,0,-1,0], [0,0,.5,0,0]], np.float32) / 8
    kd = np.array([[0,0,-1.5,0,0], [0,2,0,2,0], [-1.5,0,6,0,-1.5],
                   [0,2,0,2,0], [0,0,-1.5,0,0]], np.float32) / 8
    green, horiz, vert, diagonal = (_conv(raw, k) for k in (kg, kh, kh.T, kd))
    out = np.empty((*raw.shape, 3), np.float32)
    out[..., 1] = np.where(mask[..., 1], raw, green)
    yy = np.indices(raw.shape)[0]
    for c in (0, 2):
        color_row = pattern.index("RGB"[c]) // 2
        at_green = np.where(yy % 2 == color_row, horiz, vert)
        out[..., c] = np.where(mask[..., c], raw, np.where(mask[..., 1], at_green, diagonal))
    return out


def _shift(x, dy=0, dx=0):
    p = max(abs(dy), abs(dx))
    if not p:
        return x
    pads = ((p, p), (p, p)) + ((0, 0),) * (x.ndim - 2)
    return np.pad(x, pads, mode="reflect")[p+dy:p+dy+x.shape[0], p+dx:p+dx+x.shape[1]]


def _green_candidates(raw, mask):
    left, right, up, down = (_shift(raw, *d) for d in ((0,-1),(0,1),(-1,0),(1,0)))
    ll, rr, uu, dd = (_shift(raw, *d) for d in ((0,-2),(0,2),(-2,0),(2,0)))
    h = (left + right) * .5 + (2*raw - ll - rr) * .25
    v = (up + down) * .5 + (2*raw - uu - dd) * .25
    dh = np.abs(left-right) + np.abs(2*raw-ll-rr)
    dv = np.abs(up-down) + np.abs(2*raw-uu-dd)
    return np.where(mask[...,1], raw, h), np.where(mask[...,1], raw, v), dh, dv


def _color_difference(raw, green, mask):
    kernel = [[1,2,1],[2,4,2],[1,2,1]]
    out = np.empty((*raw.shape, 3), np.float32)
    out[...,1] = green
    for c in (0, 2):
        m = mask[...,c].astype(np.float32)
        diff = _conv((raw-green)*m, kernel) / np.maximum(_conv(m, kernel), 1e-8)
        out[...,c] = np.where(mask[...,c], raw, green+diff)
    return out


def hamilton_adams(raw, pattern="RGGB"):
    raw, mask = validate(raw, pattern)
    h, v, dh, dv = _green_candidates(raw, mask)
    g = np.where(dh < dv, h, np.where(dv < dh, v, (h+v)*.5))
    return _color_difference(raw, g, mask)


def _lab(rgb):
    # Fixed D65 proxy for directional selection, not a camera color calibration.
    matrix = np.array([[.4124564,.3575761,.1804375],
                       [.2126729,.7151522,.0721750],
                       [.0193339,.1191920,.9503041]], np.float32)
    xyz = np.maximum(rgb, 0) @ matrix.T / np.array([.95047,1,1.08883], np.float32)
    delta = 6/29
    f = np.where(xyz > delta**3, np.cbrt(xyz), xyz/(3*delta**2)+4/29)
    return np.stack([116*f[...,1]-16, 500*(f[...,0]-f[...,1]), 200*(f[...,1]-f[...,2])], -1)


def ahd(raw, pattern="RGGB", *, passes=2, directional=True):
    raw, mask = validate(raw, pattern)
    gh, gv, _, _ = _green_candidates(raw, mask)
    candidates = [_color_difference(raw, g, mask) for g in (gh, gv)]
    labs = [_lab(x) for x in candidates]
    eps_l, eps_c = [], []
    for lab, axis in zip(labs, [(0,1),(1,0)]):
        differences = [lab - _shift(lab, axis[0]*s, axis[1]*s) for s in (-1,1)]
        eps_l.append(np.maximum(*[np.abs(d[...,0]) for d in differences]))
        eps_c.append(np.maximum(*[np.sum(d[...,1:]**2, -1) for d in differences]))
    el, ec = np.minimum(*eps_l) + 1e-6, np.minimum(*eps_c) + 1e-6
    homogeneity = []
    for lab in labs:
        score = np.zeros(raw.shape, np.float32)
        for dy, dx in ((-1,0),(1,0),(0,-1),(0,1)):
            diff = lab - _shift(lab, dy, dx)
            score += (np.abs(diff[...,0]) <= el) & (np.sum(diff[...,1:]**2,-1) <= ec)
        homogeneity.append(_conv(score, np.ones((3,3), np.float32)))
    a, b = homogeneity
    out = np.where((a>b)[...,None], candidates[0],
                   np.where((b>a)[...,None], candidates[1], (candidates[0]+candidates[1])*.5))
    # Two nonlinear color-difference passes. Restore measured samples every pass.
    if not directional:
        out = (candidates[0]+candidates[1])*.5
    for _ in range(passes):
        r, g, b = (out[...,c].copy() for c in range(3))
        out[...,0] = g + median_filter(r-g, size=3, mode="mirror")
        out[...,2] = g + median_filter(b-g, size=3, mode="mirror")
        out[...,1] = .5 * (r + median_filter(g-r, size=3, mode="mirror")
                          + b + median_filter(g-b, size=3, mode="mirror"))
        out = np.where(mask, raw[...,None], out)
    return out.astype(np.float32)


@dataclass(frozen=True)
class Algorithm:
    name: str
    function: Callable
    description: str


ALGORITHMS = {
    "bilinear": Algorithm("Bilinear", bilinear, "独立通道双线性插值 · 速度基线"),
    "mhc": Algorithm("Malvar–He–Cutler", mhc, "5×5 梯度校正线性滤波 · ICASSP 2004"),
    "ha": Algorithm("Hamilton–Adams", hamilton_adams, "二阶梯度方向选择 + 色差插值 · 教学实现"),
    "ahd": Algorithm("AHD", ahd, "H/V 候选 → Lab 同质性 → 色差抑制 · 教学复现"),
    "menon": Algorithm("Menon / DDFAPD", menon_refined, "Colour Demosaicing · 方向滤波与后验决策 + 修正 · float64 → float32"),
    "menon_no_refine": Algorithm("Menon / 无修正", menon_unrefined, "Menon 同一算法关闭 refining step · 消融对照"),
    "opencv_ea": Algorithm("OpenCV Edge-Aware / 16-bit", opencv_ea, "OpenCV EA · ROI 仿射量化至 16 位后重建；恢复实测点"),
    "opencv_vng": Algorithm("OpenCV VNG / 8-bit", opencv_vng, "OpenCV VNG · 仅 8 位估计，含量化及整数饱和误差；恢复实测点"),
}


def demosaic(raw, pattern, method, checkpoint=None):
    if method == "cnn":
        from .neural import infer
        return infer(raw, pattern, checkpoint)
    if isinstance(method, str) and method.startswith("ccd_"):
        # Experimental Chroma Collapse Debayer, kept outside the regular
        # registry because it intentionally may not preserve measured samples.
        from .ccd import ccd_from_method
        return ccd_from_method(raw, pattern, method)
    if method not in ALGORITHMS:
        raise ValueError(f"Unknown algorithm: {method}")
    return ALGORITHMS[method].function(raw, pattern)


def algorithm_info(method):
    """Serializable backend and precision notes for experiment manifests."""
    from importlib.metadata import version
    if isinstance(method, str) and method.startswith("ccd_"):
        from .ccd import ccd_method_info
        return ccd_method_info(method)
    info={"id":method,"name":ALGORITHMS[method].name if method in ALGORITHMS else "Tiny U-Net",
          "description":ALGORITHMS[method].description if method in ALGORITHMS else "Procedural demo CNN"}
    if method.startswith("menon"):
        info.update(backend="colour-demosaicing",version=version("colour-demosaicing"),
                    precision="float64 estimation, float32 output",refining_step=method=="menon")
    elif method.startswith("opencv_"):
        import cv2
        info.update(backend="OpenCV",version=cv2.__version__,
                    estimation_bits=8 if method=="opencv_vng" else 16,
                    range_mapping="ROI min/max affine mapping; exact measured samples restored")
    else:
        info.update(backend="PyTorch" if method=="cnn" else "NumPy/SciPy",precision="float32")
    return info
