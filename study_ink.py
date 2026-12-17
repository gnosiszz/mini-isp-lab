"""Independent blurred and noisy lettering with unseen palettes; no re-fitting."""
import csv
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter

from mini_isp.algorithms import PATTERNS
from mini_isp.bayer_gate import refine, bilinear
from mini_isp.raw_gate import raw_gate
from study_text import synthetic_rgb, sample, measure


def run():
    rng = np.random.default_rng(654)
    alpha = synthetic_rgb("text",512)[180:244,120:392,0]
    a = gaussian_filter((alpha.max()-alpha)/np.ptp(alpha), .65)
    region = maximum_filter(a,5)>.025
    region[:8] = region[-8:] = False
    region[:,:8] = region[:,-8:] = False
    rows = []
    for name, bg, ink in [
        ("orange", [.08,.35,.77], [.95,.54,.06]),
        ("pastel", [.72,.67,.41], [.52,.74,.64]),
        ("dark", [.88,.82,.79], [.08,.24,.36]),
        ("green", [.54,.12,.31], [.24,.72,.18])]:
        rgb = (bg+a[...,None]*(np.array(ink)-bg)).astype(np.float32)
        for phase in PATTERNS:
            for noise in (0.,.005,.015):
                raw = sample(rgb,phase)+noise*rng.standard_normal(a.shape).astype(np.float32)
                base = raw_gate(raw,phase)
                out = refine(raw,phase,base,bilinear(raw,phase))[0]
                for label, pred in (("v3",base),("v4",out)):
                    rows.append([name,phase,noise,label,*measure((pred-rgb)[region])])
    with Path("docs/bayer-study/blur.csv").open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow(["scene","phase","sigma","method","mse","psnr","chroma","gray_rmse"])
        w.writerows(rows)


if __name__=="__main__":
    run()
