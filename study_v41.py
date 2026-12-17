"""Compare matched synthetic mosaics via LibRaw and Mini-ISP. Run from repo root."""
import csv
from io import BytesIO
from pathlib import Path
from runpy import run_path
from time import perf_counter

import numpy as np
import rawpy

from mini_isp.algorithms import PATTERNS, demosaic, mosaic
from mini_isp.bayer_gate import bayer_gate
from mini_isp.pipeline import RawFrame
from mini_isp.v41 import adjust, noise_floor
from study_text import photo, synthetic_rgb, measure

OUT = Path("docs/v41")
fixture = run_path(str(Path(__file__).parent/"tests/test_raw_and_export.py"))["dng_fixture"]
METHODS = ("AHD", "DCB", "PPG", "DHT", "AAHD", "VNG")


def libraw(blob, method):
    with rawpy.imread(BytesIO(blob)) as img:
        return img.postprocess(demosaic_algorithm=getattr(rawpy.DemosaicAlgorithm,method),
            output_color=rawpy.ColorSpace.raw, user_wb=[1]*4, output_bps=16, user_flip=0,
            no_auto_bright=True, gamma=(1,1), no_auto_scale=True,
            highlight_mode=rawpy.HighlightMode.Ignore).astype(np.float32)/15871


def cases():
    for name in ("rocket", "stereo_motorcycle", "immunohistochemistry",
                 "hubble_deep_field", "retina"):
        rgb = photo(name)
        for noise in (0., .01):
            yield name, rgb, noise
    from skimage import data
    for name, image in (("right_bike",data.stereo_motorcycle()[1][:256,:256]),
                        ("outer_sky",data.hubble_deep_field()[:256,:256]),
                        ("coins",data.coins()[:256,:256])):
        a = image.astype(np.float32)/255
        if a.ndim == 2:
            a = np.repeat(a[...,None], 3, axis=-1)
        rgb = np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4)
        for noise in (0.,.005,.015):
            yield name,rgb,noise
    # Separate final check: no threshold selection on these crops.
    for name, image in (("new_brick",data.brick()[:256,:256]),
                        ("new_moon",data.moon()[128:384,128:384]),
                        ("new_bike",data.stereo_motorcycle()[1][-256:,-256:])):
        a = image.astype(np.float32)/255
        if a.ndim == 2:
            a = np.repeat(a[...,None],3,axis=-1)
        rgb = np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4)
        for noise in (0.,.012):
            yield name,rgb,noise
    for name in ("zone", "fabric", "edges", "color", "text"):
        yield name, synthetic_rgb(name,256), 0.


def run():
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(143)
    print(rawpy.__version__, rawpy.libraw_version,flush=True)
    with (OUT/"results.csv").open("w",newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["scene","noise","pattern","method","estimated_sigma","mse","psnr","chroma","gray_rmse","clipped_psnr","ms"])
        for name,rgb,noise in cases():
            print(name,noise,flush=True)
            for pattern in PATTERNS:
                x = mosaic(rgb,pattern)+rng.normal(0,noise,rgb.shape[:2])
                dn = np.rint(np.clip(x,0,1)*15871).astype(np.uint16)
                raw = dn.astype(np.float32)/15871
                blob = fixture(RawFrame(dn+512,pattern,(512,)*4,(16383,)*4))
                est = noise_floor(raw)
                def record(label,out,elapsed):
                    assert np.isfinite(out).all()
                    assert np.max(abs(mosaic(out,pattern)-raw))<1e-6, label
                    stats=measure((out-rgb)[12:-12,12:-12].reshape(-1,3))
                    clipped=measure((np.clip(out,0,1)-rgb)[12:-12,12:-12].reshape(-1,3))[1]
                    wr.writerow([name,noise,pattern,label,est,*stats,clipped,elapsed*1000])
                for m in METHODS:
                    t=perf_counter()
                    out=libraw(blob,m)
                    record("LR-"+m,out,perf_counter()-t)
                for m in ("menon","ahd","mhc"):
                    t=perf_counter()
                    out=demosaic(raw,pattern,m)
                    record(m,out,perf_counter()-t)
                t=perf_counter()
                base=bayer_gate(raw,pattern)
                elapsed=perf_counter()-t
                record("V4",base,elapsed)
                t=perf_counter()
                result=adjust(raw,pattern,base,noise_floor(raw))
                record("V4.1",result,elapsed+perf_counter()-t)
                # Full-strength ablation; kept separate from measured methods.
                full = base+(result-base)/.45
                wr.writerow([name,noise,pattern,"full_gain",est,
                             *measure((full-rgb)[12:-12,12:-12].reshape(-1,3)),
                             measure((np.clip(full,0,1)-rgb)[12:-12,12:-12].reshape(-1,3))[1], ""])
            f.flush()


if __name__=="__main__":
    run()
