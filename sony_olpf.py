from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from mini_isp.bayer_gate import bayer_gate
from mini_isp.samples import sample_frame
from mini_isp.pipeline import PipelineConfig, prepare, render
from mini_isp.virtual_olpf import virtual_olpf
from mini_isp.viewer import viewer_html, png_bytes


def compare(linear):
    out = Path("docs/sony-olpf")
    out.mkdir(exist_ok=True)
    cfg = PipelineConfig(luminance_curve=tuple(sample_frame().metadata["sample_luminance_curve"]))
    filtered, risk = virtual_olpf(linear)
    images = {"V4": render(linear,cfg), "V4 + Virtual OLPF": render(filtered,cfg)}
    balanced,_ = virtual_olpf(linear, .75)
    images["V4 + Balanced"] = render(balanced,cfg)
    for name, rgb in images.items():
        (out/("V4.png" if name=="V4" else ("Balanced.png" if "Balanced" in name else "OLPF.png"))).write_bytes(png_bytes(rgb))
    views = {name:Image.open(out/name).convert("RGB") for name in ("V4.png","Balanced.png","OLPF.png")}
    sheet = Image.new("RGB",(1230,1340),"#10171f")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf",22)
    small = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf",18)
    for j,title in enumerate(("V4","Balanced   /   0.75","Strong   /   1.00")):
        draw.text((18+j*406,12),title,font=font,fill="#fafafa" if j==0 else "#67e6c6")
    for i,(x,y,title) in enumerate([(895,592,"01    Concentric rings"),(636,481,"02    Siemens star"),(743,611,"03    Line wedge & numerals")]):
        top=51+427*i
        draw.text((18,top),title,font=small,fill="#b6c6d5")
        draw.text((1160,top),"400%",font=small,fill="#b6c6d5")
        for j,im in enumerate(views.values()):
            tile=im.crop((x-48,y-48,x+48,y+48))
            sheet.paste(tile.resize((384,384),Image.Resampling.NEAREST),(18+j*406,top+31))
    sheet.save(out/"details.png")
    from mini_isp.virtual_olpf import LUMA
    from scipy.ndimage import gaussian_filter
    import csv
    with (out/"measurements.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["region","x","y","width","height","V4","Balanced","Strong"])
        bands = []
        for im in (linear, balanced, filtered):
            ylin = im @ LUMA
            bands.append(ylin-gaussian_filter(ylin,1))
        for label,x,y,w,h in (("ring top",878,559,32,13),("star center",621,466,30,30),
                              ("numerals",704,637,78,19),("slanted edge",576,300,82,74)):
            row = [label,x,y,w,h]+[float(np.sqrt(np.mean(b[y:y+h,x:x+w]**2))) for b in bands]
            print(row)
            writer.writerow(row)
    images["Filter weight"] = np.repeat(risk[...,None],3,-1)
    (out/"compare.html").write_text(viewer_html(images),encoding="utf8")
    print("risk >0.5",np.mean(risk>.5))


if __name__ == "__main__":
    f = sample_frame()
    raw,_ = prepare(f,PipelineConfig())
    compare(bayer_gate(raw,f.pattern) @ f.ccm.T)
