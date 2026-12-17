"""Metrics computed in linear RGB, before exposure/tone/display transfer."""
from time import perf_counter

import numpy as np
from skimage.metrics import structural_similarity

from .algorithms import demosaic


def quality(output, reference, border=8):
    if border < 0:
        raise ValueError("border must be non-negative")
    if reference is None:
        return {"psnr_db":None,"ssim":None,"chroma_rmse":None}
    if output.shape != reference.shape:
        raise ValueError("Metric inputs must have identical shapes.")
    if min(output.shape[:2])<=2*border+6:
        return {"psnr_db":None,"ssim":None,"chroma_rmse":None}
    region = slice(border, -border or None)
    a,b = output[region,region], reference[region,region]
    mse=float(np.mean((a.astype(np.float64)-b)**2))
    psnr = float("inf") if mse==0 else float(-10*np.log10(mse))
    ssim=float(structural_similarity(a,b,data_range=1.,channel_axis=-1))
    # Color-difference error, not a universal or perceptual false-color score.
    ac=np.stack([a[...,0]-a[...,1],a[...,2]-a[...,1]],-1)
    bc=np.stack([b[...,0]-b[...,1],b[...,2]-b[...,1]],-1)
    return {"psnr_db":psnr,"ssim":ssim,"chroma_rmse":float(np.sqrt(np.mean((ac-bc)**2)))}


def benchmark(raw, pattern, method, repeats=3, checkpoint=None):
    # Exclude import, checkpoint loading, CUDA initialization and one warm-up.
    demosaic(raw,pattern,method,checkpoint)
    times=[]
    for _ in range(repeats):
        start=perf_counter()
        demosaic(raw,pattern,method,checkpoint)
        times.append((perf_counter()-start)*1000)
    return {"median_ms":float(np.median(times)),"min_ms":min(times),
            "max_ms":max(times),"repeats":repeats,"warmup":1}
