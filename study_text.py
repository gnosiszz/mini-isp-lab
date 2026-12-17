"""Reproduce with python study_text.py from the repository root."""
import csv
import json
from pathlib import Path

import numpy as np
from skimage import data
from mini_isp.viewer import viewer_html
from scipy.ndimage import maximum_filter

from mini_isp.adaptive import EXPERTS, MODEL, features, predict
from mini_isp.algorithms import ALGORITHMS, PATTERNS, ahd, demosaic, mosaic
from mini_isp.sources import synthetic_rgb

OUT = Path("docs/text-study")
SIZES = (14, 12, 10, 9, 8, 7)


def sample(rgb, pattern):
    return np.rint(mosaic(rgb, pattern)*15871)/15871


def photo(name):
    image = getattr(data, name)()
    if name == "stereo_motorcycle":
        image = image[0]
    h, w = image.shape[:2]
    n = min(h, w, 256)//2
    a = image[h//2-n:h//2+n, w//2-n:w//2+n].astype(np.float32)/255
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, axis=-1)
    return np.where(a <= .04045, a/12.92, ((a+.055)/1.055)**2.4)


def fit(version):
    dim = 12 if version == 1 else 24
    gram, rhs = np.zeros((dim, dim)), np.zeros(dim)
    scenes = ["fabric", "edges", "color"]
    if version == 2:
        scenes.extend(["coffee", "astronaut", "chelsea"])
    for scene in scenes:
        rgb = synthetic_rgb(scene, 192) if scene in scenes[:3] else photo(scene)
        for pattern in PATTERNS:
            raw = sample(rgb, pattern)
            outputs = {m: demosaic(raw, pattern, m) for m in EXPERTS}
            x = features(raw, outputs, version)[8:-8, 8:-8].reshape(-1, dim).astype(float)
            y = (rgb-outputs["ahd"])[8:-8, 8:-8].ravel()
            gram += x.T @ x
            rhs += x.T @ y
    weights = np.linalg.solve(gram + .1*np.eye(dim), rhs)
    path = MODEL if version == 2 else OUT/"v1.json"
    path.write_text(json.dumps(dict(train=scenes, weights=weights.tolist()), indent=2)+"\n")
    return weights


def evaluate(rgb, weights, text=False):
    for pattern in PATTERNS:
        raw = sample(rgb, pattern)
        outputs = {m: demosaic(raw, pattern, m) for m in [*ALGORITHMS, "cnn"]}
        outputs["adaptive_v1"] = predict(raw, pattern, outputs, weights[0], 1)
        outputs["adaptive"] = predict(raw, pattern, outputs, weights[1])
        if text:
            outputs["no_median"] = ahd(raw, pattern, passes=0)
            outputs["one_pass"] = ahd(raw, pattern, passes=1)
            outputs["mean_hv"] = ahd(raw, pattern, directional=False)
            outputs["mean_hv_raw"] = ahd(raw, pattern, directional=False, passes=0)
        yield pattern, outputs


def measure(error):
    e = error.astype(float)
    mse = np.mean(e**2)
    chroma = np.sqrt(np.mean((e[:, [0, 2]]-e[:, 1:2])**2))
    return [mse, -10*np.log10(mse), chroma, np.sqrt(np.mean(e.mean(axis=1)**2))]


def main():
    OUT.mkdir(exist_ok=True)
    weights = fit(1), fit(2)
    chart = synthetic_rgb("text", 512)
    rows = []
    for flip, rgb in enumerate((chart, 251/255-chart)):
        for pattern, outputs in evaluate(rgb, weights, True):
            print("text", flip, pattern, flush=True)
            if not flip and pattern == "RGGB":
                images = {"Truth": rgb, **outputs}
                (OUT/"inspect.html").write_text(viewer_html({k: np.clip(v,0,1)**(1/2.2)
                    for k,v in images.items()}), encoding="utf8")
            for i, size in enumerate(SIZES):
                top = 4+84*i
                region = np.s_[top+6:top+78, 72:440]
                ref = rgb[region]
                ink = np.abs(ref[..., 0]-ref[0, 0, 0])
                mask = maximum_filter(ink, 5) > .02
                for method, out in outputs.items():
                    stats = measure((out[region]-ref)[mask])
                    rows.append([size, ("black", "white")[(i+flip)%2], pattern, method,
                                 mask.sum(), *stats, np.sqrt(stats[0]/np.mean(ink[mask]**2))])
    metrics = ["mse", "psnr", "chroma", "gray_rmse"]
    with (OUT/"text.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["px", "ink", "phase", "method", "pixels", *metrics, "relative_error"])
        writer.writerows(rows)
    y, x = np.indices((256, 256))
    waves = np.stack([.5+.38*np.sin(a*x+b*y) for a,b in
                      ((.35,.4),(.21,-.32),(.6,.15))], axis=-1).astype(np.float32)
    colored = chart * np.array([.9,.65,.2], np.float32) + (1-chart)*np.array([.08,.25,.6], np.float32)
    with (OUT/"holdout.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["scene", "phase", "method", *metrics])
        for scene, rgb in [("zone", synthetic_rgb("zone", 256)), ("waves", waves), ("tinted", colored),
                           *((name, photo(name)) for name in
                             ("rocket", "stereo_motorcycle", "hubble_deep_field", "page", "immunohistochemistry", "camera"))]:
            for pattern, outputs in evaluate(rgb, weights):
                for method, out in outputs.items():
                    writer.writerow([scene, pattern, method, *measure((out-rgb)[8:-8,8:-8].reshape(-1,3))])


if __name__ == "__main__":
    main()
