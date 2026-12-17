"""RAW-only local mixture. Inputs are normalized linear Bayer values."""
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import convolve1d, uniform_filter
from scipy.special import softmax

from .algorithms import bilinear, demosaic, validate

MODEL = Path(__file__).with_name("raw_gate.json")
NAMES = ("ahd", "menon", "bilinear", "cubic", "neutral", "local_color")


def box(x, width):
    return uniform_filter(x, (width, width) + (1,)*(x.ndim-2), mode="mirror")


def evidence(raw, pattern):
    raw, mask = validate(raw, pattern)
    # Interpolate each sublattice separately, keeping both green phases.
    kernel = np.array([-1, 0, 9, 16, 9, 0, -1], np.float32)/16
    planes = []
    for i in range(4):
        plane = np.zeros_like(raw)
        plane[i//2::2, i%2::2] = raw[i//2::2, i%2::2]
        for axis in (0, 1):
            plane = convolve1d(plane, kernel, axis=axis, mode="mirror")
        planes.append(plane)
    greens = [planes[i] for i, c in enumerate(pattern) if c == "G"]
    cubic = np.stack([planes[pattern.index("R")], sum(greens)/2,
                      planes[pattern.index("B")]], axis=-1)
    cubic = np.where(mask, raw[..., None], cubic)
    linear = bilinear(raw, pattern)
    chroma = linear - linear.mean(axis=-1, keepdims=True)
    slow = box(chroma, 7)
    # Preserve the measured sample while transporting low-frequency color.
    local = raw[..., None] + (slow - (slow*mask).sum(axis=-1, keepdims=True))
    signals = [np.abs(greens[0]-greens[1]),
               np.abs(cubic-linear).mean(axis=-1),
               np.abs(chroma).mean(axis=-1),
               np.abs(linear-box(linear, 3)).mean(axis=-1),
               np.abs(raw-box(raw, 3))]
    feats = []
    for width in (3, 11):
        vals = [box(v, width) for v in signals]
        vals.append(np.abs(box(chroma, width)).mean(axis=-1))
        feats.extend(np.log1p(v*500) for v in vals)
        feats.extend([vals[-1]/(.001+vals[2]), vals[0]/(.001+vals[4])])
    return np.stack(feats, axis=-1), dict(bilinear=linear, cubic=cubic,
        neutral=np.broadcast_to(raw[..., None], linear.shape), local_color=local)


def candidates(raw, pattern):
    features, outputs = evidence(raw, pattern)
    for m in ("ahd", "menon"):
        outputs[m] = demosaic(raw, pattern, m)
    return features, outputs


def blend(raw, pattern, features, outputs, params):
    w, b, v, c = (np.asarray(p, np.float32) for p in params)
    weights = softmax(np.tanh(features @ w.T + b) @ v.T + c, axis=-1)
    # No neutral shortcut on a spatially constant colored field.
    weights[..., 2] += np.where(features[..., 3] < 1e-4, weights[..., 4], 0)
    weights[..., 4] = np.where(features[..., 3] < 1e-4, 0, weights[..., 4])
    rgb = sum(outputs[m]*weights[..., i, None] for i, m in enumerate(NAMES))
    raw, mask = validate(raw, pattern)
    return np.where(mask, raw[..., None], rgb), weights


def raw_gate(raw, pattern="RGGB", *, diagnostics=False):
    """Return RGB and optionally mixing weights, not calibrated probabilities."""
    raw, _ = validate(raw, pattern)
    params = json.loads(MODEL.read_text())["params"]
    result = blend(raw, pattern, *candidates(raw, pattern), params)
    return result if diagnostics else result[0]
