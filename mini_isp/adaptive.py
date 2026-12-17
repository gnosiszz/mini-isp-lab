"""Experimental local residual regression. Kept separate from the benchmark registry."""
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter

from .algorithms import demosaic, masks

MODEL = Path(__file__).with_name("adaptive_weights.json")
EXPERTS = ("ahd", "menon", "mhc", "bilinear")


def features(raw, outputs, version=2):
    base = outputs["ahd"]
    # Persistent signed chroma across the neighborhood vs alternating artifacts.
    diff = base[..., [0, 2]] - base[..., 1:2]
    local = uniform_filter(diff, (9, 9, 1), mode="mirror")
    color = np.linalg.norm(local, axis=-1)
    activity = uniform_filter(np.abs(raw - uniform_filter(raw, 3)), 9)
    neutral = np.exp(-color / (.008 + .15 * activity))
    detail = activity / (.04 + activity)
    residuals = np.stack([outputs["menon"]-base, outputs["mhc"]-base,
                          raw[..., None]-base], axis=-1)
    gates = [neutral, detail, neutral*detail]
    if version == 2:
        # Bayer variation alone can be a perfectly flat color. Suppress
        # the achromatic candidate unless same-channel texture is present.
        delta = np.abs(base - uniform_filter(base, (3, 3, 1)))
        texture = uniform_filter(delta.mean(axis=-1), 5)
        residuals[..., 2] *= (texture / (.002 + texture))[..., None]
        residuals = np.concatenate([residuals, (outputs["bilinear"]-base)[..., None]], axis=-1)
        saturation = color / (.04 + color)
        gates.extend([saturation, saturation*detail])
    return np.concatenate([residuals, *[residuals*g[..., None, None] for g in gates]], axis=-1)


def predict(raw, pattern, outputs, weights, version=2):
    correction = features(raw, outputs, version) @ np.asarray(weights, dtype=np.float32)
    return np.where(masks(raw.shape, pattern), raw[..., None], outputs["ahd"] + correction)


def adaptive(raw, pattern="RGGB"):
    raw = np.asarray(raw, dtype=np.float32)
    outputs = {m: demosaic(raw, pattern, m) for m in EXPERTS}
    return predict(raw, pattern, outputs, json.loads(MODEL.read_text())["weights"])
