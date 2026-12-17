"""Frozen-model test on matched orientation sweeps, no refitting."""
import csv
from pathlib import Path
import numpy as np
from mini_isp.algorithms import PATTERNS, demosaic
from mini_isp.raw_gate import raw_gate
from mini_isp.adaptive import adaptive
from study_text import sample, measure


def color(x):
    return x[..., [0,2]]-x[...,1:2]


def run():
    y, x = np.indices((160,160))
    rng = np.random.default_rng(9003)
    rows = []
    for freq in (.06,.16,.24,.32,.43):
        for angle in (0, np.pi/6, np.pi/4):
            wave = np.sin(2*np.pi*freq*(x*np.cos(angle)+y*np.sin(angle))+.37)
            for mode, vec in (("gray",[1,1,1]), ("color",[1,-.2,-1])):
                rgb = (.5 + .32*wave[...,None]*np.array(vec)).astype(np.float32)
                ref = rgb[10:-10,10:-10].reshape(-1,3)
                for phase in PATTERNS:
                    for sigma in (0., .01):
                        raw = sample(rgb, phase)+rng.normal(0,sigma,x.shape).astype(np.float32)
                        out, weights = raw_gate(raw, phase, diagnostics=True)
                        methods = dict(gate=out,v2=adaptive(raw,phase),ahd=demosaic(raw,phase,"ahd"))
                        for name, image in methods.items():
                            pred = image[10:-10,10:-10].reshape(-1,3)
                            gain = (color(pred)*color(ref)).sum()/(color(ref)**2).sum() if mode=="color" else ""
                            rows.append([freq, angle, mode, phase, sigma, name, *measure(pred-ref), gain])
    with Path("docs/raw-gate/sweep.csv").open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow(["freq","angle_rad","mode","phase","sigma","method","mse","psnr","chroma","gray_rmse","gain"])
        w.writerows(rows)


if __name__=="__main__":
    run()
