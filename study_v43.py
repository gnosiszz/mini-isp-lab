"""Exploratory V4.3 local chroma-risk gate; never changes V4.2."""
import os
os.environ["OMP_NUM_THREADS"]="4"
import csv
from pathlib import Path
import numpy as np
from scipy.ndimage import uniform_filter
from mini_isp.algorithms import PATTERNS, masks, mosaic
from mini_isp.bayer_gate import bayer_gate
from mini_isp.v41 import noise_floor
from mini_isp.v42 import adjust
from study_v42 import scenes, noise_input, stats

OUT=Path("docs/v43-development")

def chroma_gate(base, sigma, k):
    """Confidence in V4.2 correction from local V4 chroma variance vs noise."""
    # D=[R-G,B-G]; mean local second central moment across two chroma axes.
    c=np.stack((base[...,0]-base[...,1],base[...,2]-base[...,1]),axis=-1)
    m=uniform_filter(c,(9,9,1),mode="mirror")
    m2=uniform_filter(c*c,(9,9,1),mode="mirror")
    variance=np.maximum(0.,np.mean(m2-m*m,axis=-1))
    # The threshold is expressed in input-noise variance units, not tuned per image.
    return (k*sigma*sigma)/(k*sigma*sigma+variance+1e-12)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    fields=("split","scene","seed","pattern","method","k","psnr","chroma")
    with (OUT/"gaussian.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for split,name,rgb in scenes():
            for seed in (143,271,911):
                for pattern in PATTERNS:
                    raw,_=noise_input(rgb,pattern,"gaussian",seed)
                    sigma=noise_floor(raw); base=bayer_gate(raw,pattern)
                    v42=adjust(raw,pattern,base,sigma)
                    outputs={"V4":base,"V4.2":v42}
                    for k in (.25,1.,4.,16.,64.):
                        g=chroma_gate(base,sigma,k)[...,None]
                        out=base+g*(v42-base)
                        mask=masks(raw.shape,pattern)
                        out=np.where(mask,raw[...,None],out).astype(np.float32)
                        outputs[f"risk-k{k:g}"]=out
                    for method,out in outputs.items():
                        met=stats(out,rgb)
                        w.writerow(dict(split=split,scene=name,seed=seed,pattern=pattern,method=method,k="" if method in ("V4","V4.2") else method.split("k")[1],psnr=met["psnr"],chroma=met["chroma"]))
                print(split,name,seed,flush=True)
    print("saved",OUT/"gaussian.csv",flush=True)

if __name__=="__main__": main()
