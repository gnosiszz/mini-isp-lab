from pathlib import Path
import numpy as np
from PIL import Image
from mini_isp.samples import sample_frame, sample_sony
from mini_isp.pipeline import PipelineConfig, prepare, render
from mini_isp.raw_gate import raw_gate
from mini_isp.bayer_gate import refine
from mini_isp.algorithms import bilinear,ahd,mosaic
from mini_isp.viewer import viewer_html,png_bytes

out=Path("docs/sony-v4")
out.mkdir(exist_ok=True)
f=sample_frame()
cfg=PipelineConfig(luminance_curve=tuple(f.metadata["sample_luminance_curve"]))
raw,_=prepare(f,cfg)
v3=raw_gate(raw,f.pattern)
v4,a,i,p=refine(raw,f.pattern,v3,bilinear(raw,f.pattern))
np.testing.assert_array_equal(mosaic(v4,f.pattern),raw)
assert np.isfinite(v4).all()
imgs={}
for k,x in (("V4",v4),("V3",v3),("AHD",ahd(raw,f.pattern))):
    rgb=x@f.ccm.T
    imgs[k]=render(rgb,cfg)
    (out/f"{k}.png").write_bytes(png_bytes(imgs[k]))
imgs["Sony"]=sample_sony()
np.savez("outputs/sony_v4_stats.npz",a=a,i=i,p=p)
for w in [a,i,p]:
    print(w.mean(),(w>.1).mean(),w.max(),flush=True)
(out/"compare.html").write_text(viewer_html(imgs,raw),encoding="utf8")
