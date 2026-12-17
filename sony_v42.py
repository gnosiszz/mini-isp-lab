"""Real-camera qualitative comparison, isolated outputs, no OLPF or CCD."""
from pathlib import Path
import json
import numpy as np
from PIL import Image, ImageDraw
from mini_isp.pipeline import PipelineConfig, prepare, render, RawFrame
from mini_isp.samples import sample_frame
from mini_isp.bayer_gate import bayer_gate
from mini_isp.v41 import noise_floor, adjust as adjust41
from mini_isp.v42 import adjust
from mini_isp.algorithms import mosaic
from study_v41 import fixture, libraw

OUT=Path("docs/v42")

def run():
    OUT.mkdir(exist_ok=True)
    frame=sample_frame()
    cfg=PipelineConfig(luminance_curve=tuple(frame.metadata["sample_luminance_curve"]))
    wb,_=prepare(frame,cfg)
    sheet=Image.new("RGB",(4*328,2*356),(22,27,34)); draw=ImageDraw.Draw(sheet)
    rows=[]
    for row,(name,x,y) in enumerate((("rings",896,592),("star",636,480))):
        crop=wb[y-128:y+128,x-128:x+128]
        dn=np.rint(crop*(15871/3)).astype(np.uint16)
        raw=dn.astype(np.float32)/15871*3
        sigma=noise_floor(raw); base=bayer_gate(raw,frame.pattern)
        blob=fixture(RawFrame(dn+512,frame.pattern,(512,)*4,(16383,)*4))
        outputs={"V4":base,"V4.1":adjust41(raw,frame.pattern,base,sigma),"V4.2":adjust(raw,frame.pattern,base,sigma),"LR-VNG":libraw(blob,"VNG")*3}
        for col,(method,out) in enumerate(outputs.items()):
            np.testing.assert_allclose(mosaic(out,frame.pattern),raw,atol=1e-6)
            display=render(out@frame.ccm.T,cfg)
            tile=Image.fromarray(np.rint(display[88:168,88:168]*255).astype(np.uint8)).resize((320,320),Image.Resampling.NEAREST)
            sheet.paste(tile,(col*328+4,row*356+30))
            draw.text((col*328+6,row*356+8),name+" / "+method,fill=(230,240,245))
            rows.append(dict(crop=name,method=method,estimated_sigma=sigma,max_difference_v4=float(np.max(abs(out-base)))))
    sheet.save(OUT/"sony_400pct.png")
    (OUT/"sony.json").write_text(json.dumps(rows,indent=2),encoding="utf8")
    print(rows,flush=True)

if __name__=="__main__": run()
