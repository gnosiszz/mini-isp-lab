"""Frozen V4.2 evaluation. Run from the project root with the project Python."""
import os
os.environ["OMP_NUM_THREADS"]="4"
import csv
import json
import hashlib
import platform
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from skimage import data
from mini_isp.algorithms import PATTERNS, mosaic
from mini_isp.bayer_gate import bayer_gate
from mini_isp.v41 import adjust as adjust41, noise_floor
from mini_isp.v42 import adjust, v42
from mini_isp.pipeline import RawFrame
from study_text import photo, measure
from study_v41 import fixture, libraw

OUT=Path("docs/v42")
SEEDS=(143,271,911)
FIELDS=("split","scene","noise_model","seed","pattern","method","sigma","estimated_sigma","mse","psnr","chroma","gray_rmse","ms")

def linear(a):
    a=a.astype(np.float32)/255
    if a.ndim==2: a=np.repeat(a[...,None],3,-1)
    return np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4)

def scenes():
    for name in ("rocket","stereo_motorcycle","immunohistochemistry","hubble_deep_field","retina"):
        yield "development",name,photo(name)
    # Selected only after freezing lambda=1, width=5, strength=1. No retuning.
    yield "holdout","ihc_corner",linear(data.immunohistochemistry()[:256,:256])
    yield "holdout","retina_corner",linear(data.retina()[100:356,100:356])
    yield "holdout","bike_right_center",linear(data.stereo_motorcycle()[1][200:456,300:556])
    y,x=np.indices((256,256))
    yield "stress","flat",np.full((256,256,3),[.34,.46,.52],np.float32)
    wave=np.sin(2*np.pi*(.23*x+.13*y))
    yield "stress","colored_fabric",(.45+.22*wave[...,None]*[1,-.6,.8]).astype(np.float32)
    edge=(x+.43*y>180)[...,None]
    yield "stress","dark_bright_edge",np.where(edge,[.65,.85,.4],[.012,.025,.05]).astype(np.float32)
    yield "stress","shadow_texture",(.015+.009*np.sin(.15*x+.23*y)[...,None]*[1,.5,-.7]).astype(np.float32)

def noise_input(rgb,pattern,model,seed):
    signal=mosaic(rgb,pattern)
    rng=np.random.default_rng(seed)
    if model=="clean":
        x=signal; sig=0.
    elif model=="gaussian":
        sig=.01; x=signal+rng.normal(0,sig,signal.shape)
    else:
        # Pre-WB Poisson + read noise, followed by unequal gains at CFA sites.
        gains=np.array([2.,1.,1.,1.5],np.float32).reshape(2,2)
        yy,xx=np.indices(signal.shape); gain=gains[yy%2,xx%2]
        read=.003; shot=.0004
        x=(rng.poisson(np.maximum(signal/gain,0)/shot)*shot+rng.normal(0,read,signal.shape))*gain
        sig=np.sqrt(read**2*gain**2+shot*np.maximum(signal,0)*gain)
    raw=(np.rint(np.clip(x,0,1)*15871)/15871).astype(np.float32)
    # The scalar oracle for heteroscedastic data is only an RMS approximation.
    if np.ndim(sig):
        sig=np.array([np.sqrt(np.mean(sig[i//2::2,i%2::2]**2)) for i in range(4)],np.float32)
    return raw,sig

def stats(out,rgb): return dict(zip(("mse","psnr","chroma","gray_rmse"),measure((out-rgb)[12:-12,12:-12].reshape(-1,3))))

def sheet(name,rgb,outputs,xy=(88,88)):
    labels=["Truth",*outputs]; images=[rgb,*outputs.values()]
    sheet=Image.new("RGB",(len(labels)*328,360),(22,27,34)); draw=ImageDraw.Draw(sheet)
    x,y=xy
    for i,(label,img) in enumerate(zip(labels,images)):
        draw.text((i*328+6,8),label,fill=(230,240,245))
        display=np.clip(img[y:y+80,x:x+80],0,1)**(1/2.2)
        tile=Image.fromarray(np.rint(display*255).astype(np.uint8)).resize((320,320),Image.Resampling.NEAREST)
        sheet.paste(tile,(i*328+4,32))
    sheet.save(OUT/(name+"_400pct.png"))

def run():
    OUT.mkdir(exist_ok=True)
    import rawpy,scipy
    source=Path("mini_isp/v42.py").read_bytes()
    manifest=dict(seeds=SEEDS,threads=4,python=platform.python_version(),platform=platform.platform(),numpy=np.__version__,scipy=scipy.__version__,rawpy=rawpy.__version__,libraw=rawpy.libraw_version,algorithm_sha256=hashlib.sha256(source).hexdigest(),strength=1.,chroma_weight=1.,support=5,border=12,input_quantization=15871,peak=1.,holdout_independence="unseen crops, same public skimage collection; no camera-generalization claim",shot_model="pre-WB Poisson shot coefficient .0004, read sigma .003, row-major gains [2,1,1,1.5]; known-site sigma is spatial RMS")
    (OUT/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")
    rows=[]; phase_rows=[]
    with (OUT/"results.csv").open("w",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS); writer.writeheader()
        for split,name,rgb in scenes():
            for model in ("clean","gaussian","shot_read_wb"):
                for seed in ((143,) if model=="clean" else SEEDS):
                    for pattern in PATTERNS:
                        raw,sig=noise_input(rgb,pattern,model,seed); est=noise_floor(raw)
                        t=perf_counter(); base=bayer_gate(raw,pattern); base_ms=(perf_counter()-t)*1000
                        outputs={"V4":base}
                        times={"V4":base_ms}
                        configs=[("V4.1-auto",lambda:adjust41(raw,pattern,base,est)),("V4.2-auto",lambda:adjust(raw,pattern,base,est)),("V4.2-known",lambda:adjust(raw,pattern,base,sig))]
                        if split=="development":
                            configs.extend((f"V4.2-strength-{a}",lambda a=a:adjust(raw,pattern,base,est,strength=a)) for a in (.25,.5,.75))
                            configs.append(("V4.2-no-chroma",lambda:adjust(raw,pattern,base,est,chroma_weight=0)))
                        for method,fn in configs:
                            t=perf_counter(); outputs[method]=fn(); times[method]=base_ms+(perf_counter()-t)*1000
                        blob=fixture(RawFrame(np.rint(raw*15871).astype(np.uint16)+512,pattern,(512,)*4,(16383,)*4))
                        for method in ("AHD","VNG"):
                            t=perf_counter(); outputs["LR-"+method]=libraw(blob,method); times["LR-"+method]=(perf_counter()-t)*1000
                        for method,out in outputs.items():
                            assert np.isfinite(out).all()
                            np.testing.assert_allclose(mosaic(out,pattern),raw,atol=1e-6)
                            row=dict(split=split,scene=name,noise_model=model,seed=seed,pattern=pattern,method=method,sigma=float(np.mean(sig)),estimated_sigma=est,**stats(out,rgb),ms=times[method]); rows.append(row); writer.writerow(row)
                            for site in range(4):
                                e=(out-rgb)[12+site//2:-12:2,12+site%2:-12:2].reshape(-1,3).astype(float)
                                phase_rows.append(dict(split=split,scene=name,noise_model=model,seed=seed,pattern=pattern,method=method,site=site,channel=pattern[site],er2=np.mean(e[:,0]**2),eg2=np.mean(e[:,1]**2),eb2=np.mean(e[:,2]**2),erg=np.mean(e[:,0]*e[:,1]),ebg=np.mean(e[:,2]*e[:,1]),chroma=measure(e)[2]))
                        if seed==143 and pattern=="RGGB" and model=="gaussian" and name in ("rocket","retina","hubble_deep_field","colored_fabric","ihc_corner"):
                            sheet(name,rgb,{k:outputs[k] for k in ("V4","V4.1-auto","V4.2-auto","LR-VNG")})
                    f.flush()
            print(split,name,"complete",flush=True)
    df=pd.DataFrame(rows); pd.DataFrame(phase_rows).to_csv(OUT/"phase_residuals.csv",index=False)
    summary=df.groupby(["split","noise_model","method"])[["psnr","chroma"]].mean()
    summary.to_csv(OUT/"summary.csv")
    paired=df.pivot(index=["split","scene","noise_model","seed","pattern"],columns="method",values=["psnr","chroma"])
    delta=pd.DataFrame({"psnr_gain":paired["psnr"]["V4.2-auto"]-paired["psnr"]["V4"],"chroma_change":paired["chroma"]["V4.2-auto"]-paired["chroma"]["V4"]})
    delta.to_csv(OUT/"paired.csv")
    print(summary.to_string(),flush=True)
    print("WORST",delta.sort_values("psnr_gain").head(10).to_string(),flush=True)

def performance():
    import tracemalloc
    rgb=photo("retina"); raw,_=noise_input(rgb,"RGGB","gaussian",143)
    rows=[]
    for name,fn in (("V4",lambda:bayer_gate(raw)),("V4.1",lambda:adjust41(raw,"RGGB",bayer_gate(raw),noise_floor(raw))),("V4.2",lambda:v42(raw))):
        fn(); times=[]
        for _ in range(9):
            t=perf_counter(); fn(); times.append((perf_counter()-t)*1000)
        tracemalloc.start(); fn(); _,peak=tracemalloc.get_traced_memory(); tracemalloc.stop()
        rows.append(dict(method=name,median_ms=np.median(times),p95_ms=np.percentile(times,95),peak_tracemalloc_mib=peak/1024**2,repeats=9))
    pd.DataFrame(rows).to_csv(OUT/"performance.csv",index=False)
    print(rows,flush=True)

if __name__=="__main__":
    run(); performance()
