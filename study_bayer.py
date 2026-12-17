"""V3 vs Bayer-aware refinement. Development scenes and frozen stress tests."""
import csv
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter

from mini_isp.algorithms import PATTERNS, bilinear
from mini_isp.bayer_gate import refine
from mini_isp.raw_gate import raw_gate
from mini_isp.viewer import viewer_html
from study_gate import scenes, regions, sample, measure

OUT = Path("docs/bayer-study")


def cases():
    for name, rgb in scenes():
        yield name, rgb, list(regions(name, rgb)), 0.
    y, x = np.indices((128, 128))
    for angle in (0, 30, 45, 17, 68, 11, 57, 23):
        u = x*np.cos(np.deg2rad(angle))+y*np.sin(np.deg2rad(angle))
        freqs = (.16,.24,.43) if angle in (0,30,45) else (.19,.37,.455)
        if angle in (11,57):
            freqs = (.21,.335,.41)
        if angle == 23:
            freqs = (.18,.23,.425)
        for freq in freqs:
            s = np.sin(2*np.pi*freq*u+.37)
            for mode, vec in (("gray",[1,1,1]), ("color",[.83,.4,-.94] if angle in (11,57) else [1,-.2,-1]), ("opponent",[1,-1,1])):
                img = (.5+.32*s[...,None]*vec).astype(np.float32)
                for sigma in (0.,.01):
                    yield mode, img, [(f"{freq}/{angle}",np.s_[10:-10,10:-10])], sigma
        for width in (.75, 1.25, 2.25):
            dist = abs((u+6.2)%13-6.5)
            alpha = np.clip(width/2+.5-dist,0,1)
            bg = np.array([.17,.69,.87])
            fg = np.array([.9,.31,.12])
            rgb = (bg+alpha[...,None]*(fg-bg)).astype(np.float32)
            mask = maximum_filter(alpha,5)>.02
            mask[:10] = mask[-10:] = False
            mask[:,:10] = mask[:,-10:] = False
            yield "lines", rgb, [(f"{width}/{angle}",mask)], 0.


def run():
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(303)
    with (OUT/"scores.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["scene","condition","phase","sigma","method","mse","psnr","chroma","gray_rmse","gain"])
        for name,rgb,areas,sigma in cases():
            for phase in PATTERNS:
                raw = sample(rgb,phase)+rng.normal(0,sigma,rgb.shape[:2]).astype(np.float32)
                base = raw_gate(raw,phase)
                methods = {"v3":base}
                out,a,k,w = refine(raw,phase,base,bilinear(raw,phase),stages=methods)
                methods["v4"] = out
                for label,region in areas:
                    truth = rgb[region].reshape(-1,3)
                    c = truth[:,[0,2]]-truth[:,1:2]
                    for m,im in methods.items():
                        pred = im[region].reshape(-1,3)
                        gain = ""
                        if name in ("color","opponent"):
                            gain = ((pred[:,[0,2]]-pred[:,1:2])*c).sum()/(c*c).sum()
                        writer.writerow([name,label,phase,sigma,m,*measure(pred-truth),gain])
                if phase=="RGGB" and name in ("zone","red_blue","tinted","waves","stereo_motorcycle"):
                    view = {m:np.clip(im,0,1)**(1/2.2) for m,im in {"truth":rgb,**methods}.items()}
                    for m,w in (("gray weight",a),("ink weight",k),("periodic weight",w)):
                        view[m] = np.repeat(w[...,None],3,axis=2)
                    (OUT/f"{name}.html").write_text(viewer_html(view),encoding="utf8")
            f.flush()


if __name__=="__main__":
    run()
