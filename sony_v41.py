"""Matched headroom and quantization on two real Bayer crops."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from mini_isp.pipeline import PipelineConfig, prepare, render
from mini_isp.samples import sample_frame
from mini_isp.v41 import noise_floor, adjust
from study_v41 import OUT, METHODS, bayer_gate, fixture, libraw, mosaic, RawFrame
from mini_isp.viewer import viewer_html


def run():
    OUT.mkdir(exist_ok=True)
    f=sample_frame()
    cfg=PipelineConfig(luminance_curve=tuple(f.metadata["sample_luminance_curve"]))
    wb,_=prepare(f,cfg)
    sheet=Image.new("RGB",(4*332+12,730),"#182026")
    draw=ImageDraw.Draw(sheet)
    for row,(name,x,y) in enumerate([("rings",896,592),("star",636,480)]):
        crop=wb[y-128:y+128,x-128:x+128]
        assert crop.min()>=0 and crop.max()<3
        dn=np.rint(crop*(15871/3)).astype(np.uint16)
        raw=dn.astype(np.float32)/15871*3
        blob=fixture(RawFrame(dn+512,f.pattern,(512,)*4,(16383,)*4))
        v4=bayer_gate(raw,f.pattern)
        sigma=noise_floor(raw)
        results={"V4":v4,"V4.1":adjust(raw,f.pattern,v4,sigma)}
        for m in METHODS:
            results["LR-"+m]=libraw(blob,m)*3
        images={}
        for m,a in results.items():
            np.testing.assert_allclose(mosaic(a,f.pattern),raw,atol=1e-6)
            images[m]=render(a@f.ccm.T,cfg)
        print(name,sigma,np.max(abs(v4-results["V4.1"])))
        (OUT/(name+".html")).write_text(viewer_html(images),encoding="utf8")
        for col,m in enumerate(("V4","LR-AHD","LR-DCB","LR-VNG")):
            left=12+col*332
            draw.text((left,10),m,fill="#87e0cc",font=ImageFont.load_default(size=21))
            tile=Image.fromarray(np.rint(images[m][88:168,88:168]*255).astype(np.uint8))
            sheet.paste(tile.resize((320,320),Image.Resampling.NEAREST),(left,50+row*344))
    sheet.save(OUT/"sony.png")


if __name__=="__main__":
    run()
