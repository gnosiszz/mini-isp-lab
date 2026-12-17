"""Reproduce the exact historical seed stream without replacing old results."""
from pathlib import Path
import numpy as np
import pandas as pd
from mini_isp.algorithms import PATTERNS, mosaic
from mini_isp.bayer_gate import bayer_gate
from mini_isp.v41 import adjust as adjust41, noise_floor
from mini_isp.v42 import adjust
from study_v41 import cases
from study_text import measure

def run():
    rng=np.random.default_rng(143); rows=[]
    for name,rgb,noise in list(cases())[:10]:
        for pattern in PATTERNS:
            x=mosaic(rgb,pattern)+rng.normal(0,noise,rgb.shape[:2])
            raw=(np.rint(np.clip(x,0,1)*15871)/15871).astype(np.float32)
            base=bayer_gate(raw,pattern); est=noise_floor(raw)
            for method,out in {"V4":base,"V4.1":adjust41(raw,pattern,base,est),"V4.2":adjust(raw,pattern,base,est)}.items():
                rows.append(dict(scene=name,noise=noise,pattern=pattern,method=method,**dict(zip(("mse","psnr","chroma","gray_rmse"),measure((out-rgb)[12:-12,12:-12].reshape(-1,3))))))
    df=pd.DataFrame(rows); df.to_csv("docs/v42/legacy_matched.csv",index=False)
    old=pd.read_csv("docs/v41/results.csv")
    left=df[df.method.isin(["V4","V4.1"])]; right=old[old.method.isin(["V4","V4.1"])]
    merged=left.merge(right,on=["scene","noise","pattern","method"],suffixes=("_new","_old"))
    assert len(merged)==80
    assert np.max(abs(merged.psnr_new-merged.psnr_old))<1e-5
    assert np.max(abs(merged.chroma_new-merged.chroma_old))<1e-7
    print(df.groupby(["noise","method"])[["psnr","chroma"]].mean().to_string())

if __name__=="__main__": run()
