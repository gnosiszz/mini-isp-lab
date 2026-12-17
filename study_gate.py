"""Matched raw-only gate evaluation. Run after train_gate.py."""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter

from mini_isp import adaptive, raw_gate
from mini_isp.algorithms import PATTERNS, demosaic
from mini_isp.viewer import viewer_html
from study_text import SIZES, measure, photo, sample, synthetic_rgb

OUT = Path("docs/raw-gate")


def scenes():
    chart = synthetic_rgb("text", 512)
    yield "text", chart
    yield "inverse", 251/255-chart
    yield "tinted", chart*np.array([.9,.65,.2], np.float32)+(1-chart)*np.array([.08,.25,.6], np.float32)
    yield "zone", synthetic_rgb("zone", 256)
    y, x = np.indices((256, 256))
    yield "waves", np.stack([.5+.38*np.sin(a*x+b*y) for a,b in
        ((.35,.4),(.21,-.32),(.6,.15))], axis=-1).astype(np.float32)
    for name in ("rocket", "stereo_motorcycle", "hubble_deep_field", "page",
                 "immunohistochemistry", "camera", "retina", "grass"):
        yield name, photo(name)
    # Unseen thin saturated glyphs on a nearly isoluminant background.
    yield "red_blue", chart*np.array([.82,.1,.05], np.float32)+(1-chart)*np.array([.04,.27,.74], np.float32)


def regions(scene, rgb):
    if scene not in ("text", "inverse"):
        yield 0, np.s_[8:-8,8:-8]
        return
    for i, px in enumerate(SIZES):
        top = 4+84*i
        mask = np.zeros(rgb.shape[:2], bool)
        sl = np.s_[top+6:top+78, 72:440]
        r = rgb[sl][...,0]
        mask[sl] = maximum_filter(abs(r-r[0,0]), 5) > .02
        yield px, mask


def run():
    OUT.mkdir(exist_ok=True)
    params = json.loads(raw_gate.MODEL.read_text())["params"]
    v2 = json.loads(adaptive.MODEL.read_text())["weights"]
    rows = []
    for scene, rgb in scenes():
        print(scene, flush=True)
        for phase in PATTERNS:
            raw = sample(rgb, phase)
            feats, candidates = raw_gate.candidates(raw, phase)
            gate, weights = raw_gate.blend(raw, phase, feats, candidates, params)
            candidates["mhc"] = demosaic(raw, phase, "mhc")
            methods = {m: candidates[m] for m in ("ahd","menon","bilinear","cubic")}
            methods["v2"] = adaptive.predict(raw, phase, candidates, v2)
            methods["gate"] = gate
            for px, region in regions(scene, rgb):
                for method, result in methods.items():
                    stats = measure((result[region]-rgb[region]).reshape(-1,3))
                    rows.append([scene, px, phase, method, *stats])
            if phase == "RGGB" and scene in ("text","red_blue","waves","retina"):
                images = {k: np.clip(v,0,1)**(1/2.2) for k,v in {"truth":rgb, **methods}.items()}
                for i, name in enumerate(raw_gate.NAMES):
                    images["weight "+name] = np.repeat(weights[...,i:i+1],3,-1)
                (OUT/f"{scene}.html").write_text(viewer_html(images), encoding="utf8")
    with (OUT/"scores.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["scene","px","phase","method","mse","psnr","chroma","gray_rmse"])
        writer.writerows(rows)


if __name__ == "__main__":
    run()
