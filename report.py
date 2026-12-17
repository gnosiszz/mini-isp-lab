"""Generate measured tables, per-algorithm PNGs and nearest-neighbor contact sheets."""
import argparse
from importlib.metadata import version
import csv
import json
from pathlib import Path
import platform
import sys

import numpy as np
from PIL import Image,ImageDraw,ImageFont

from mini_isp.algorithms import ALGORITHMS, algorithm_info
from mini_isp.metrics import quality,benchmark
from mini_isp.neural import checkpoint_info
from mini_isp.pipeline import PipelineConfig,process,prepare
from mini_isp.sources import SCENES,synthetic_frame
from mini_isp.viewer import png_bytes,viewer_html

ROOT=Path(__file__).resolve().parent


def contact_sheet(images,caption,path):
    # Exact 96×96 source crop shown at 4×; no interpolation or sharpening.
    box=384
    sheet=Image.new("RGB",(3*(box+16)+16,((len(images)+2)//3)*(box+52)+60),"#0d1420")
    draw=ImageDraw.Draw(sheet)
    font_path=Path("C:/Windows/Fonts/consola.ttf")
    font=ImageFont.truetype(str(font_path),15) if font_path.exists() else ImageFont.load_default()
    draw.text((16,15),caption,fill="#65d6b9",font=font)
    for idx,(name,array) in enumerate(images.items()):
        x,y=16+(idx%3)*(box+16),54+(idx//3)*(box+52)
        h,w=array.shape[:2]
        cx,cy=w//2,h//2
        im=Image.fromarray(np.rint(np.clip(array,0,1)*255).astype(np.uint8))
        im=im.crop((cx-48,cy-48,cx+48,cy+48)).resize((box,box),Image.Resampling.NEAREST)
        draw.text((x,y),name,fill="#dae6ee",font=font)
        sheet.paste(im,(x,y+25))
    sheet.save(path)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--size",type=int,default=512)
    p.add_argument("--repeats",type=int,default=5)
    p.add_argument("--require-cnn", action="store_true", help="Fail if the neural model is unavailable")
    args=p.parse_args()
    if args.size<64 or args.repeats<1:
        p.error("size must be >=64 and repeats must be >=1")
    out=ROOT/"docs"/"results"
    out.mkdir(parents=True,exist_ok=True)
    info=checkpoint_info()
    if args.require_cnn and not info["available"]:
        p.error(info["reason"])
    methods=list(ALGORITHMS)+(["cnn"] if info["available"] else [])
    cfg=PipelineConfig()
    rows=[]
    names={m:ALGORITHMS[m].name for m in ALGORITHMS}
    names["cnn"]="Tiny U-Net (procedural)"
    for scene in SCENES:
        f=synthetic_frame(scene,args.size)
        raw,_=prepare(f,cfg)
        images={}
        for m in methods:
            r=process(f,cfg,m)
            metrics=quality(r["linear_rgb"],f.reference)
            timings=benchmark(raw,f.pattern,m,args.repeats)
            row={"scene":scene,"method":m,"width":args.size,"height":args.size,"device":info["device"] if m=="cnn" else "cpu",
                 "ms_per_mp":timings["median_ms"]*1e6/raw.size,**metrics,**timings}
            rows.append(row)
            (out/f"{scene}_{m}.png").write_bytes(png_bytes(r["display"]))
            images[names[m]]=r["display"]
            print(scene,m,f"PSNR={metrics['psnr_db']:.2f}dB median={timings['median_ms']:.2f}ms",flush=True)
        from mini_isp.pipeline import render
        images["Ground truth"]=render(f.reference,cfg)
        contact_sheet(images,f"{scene.upper()} / 400% / 96x96 center crop / {args.size}x{args.size} source",out/f"{scene}_400pct.png")
        if scene=="text":
            (out/"text_reference.png").write_bytes(png_bytes(images["Ground truth"]))
            (out/"text_comparison.html").write_text(viewer_html(images), encoding="utf-8")
        if scene=="fabric":
            (out/"interactive_comparison.html").write_text(viewer_html(images),encoding="utf-8")
    metadata={"environment":{"python":sys.version,"platform":platform.platform(),"cpu":platform.processor(),"numpy":np.__version__},
              "domain":"Linear RGB, data_range=1, border=8, unclipped; synthetic RGGB 14-bit, seed=17, no noise",
              "timing":"Demosaic only; 1 warmup, median repetitions; CPU NumPy/SciPy vs PyTorch CUDA/CPU including transfers; CNN TF32 disabled",
              "algorithms":[algorithm_info(m) for m in methods],
              "cnn":info,"results":rows}
    metadata["environment"]["scipy"]=version("scipy")
    if info["available"]:
        import torch
        metadata["environment"]["torch"]=torch.__version__
        metadata["environment"]["gpu"]=torch.cuda.get_device_name() if torch.cuda.is_available() else None
    (out/"benchmark.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    with (out/"benchmark.csv").open("w",newline="",encoding="utf-8-sig") as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    table=["| Scene | Algorithm | PSNR (dB) | SSIM | Chroma RMSE | Median (ms) | Device | ms/MP |", "|---|---|---:|---:|---:|---:|---|---:|"]
    for r in rows:
        table.append(f"| {r['scene']} | {names[r['method']]} | {r['psnr_db']:.2f} | {r['ssim']:.4f} | {r['chroma_rmse']:.5f} | {r['median_ms']:.2f} | {r['device']} | {r['ms_per_mp']:.2f} |")
    (out/"benchmark.md").write_text("\n".join(table)+"\n",encoding="utf-8")
    readme=ROOT/"README.md"
    if readme.exists():
        text=readme.read_text(encoding="utf-8")
        start,end="<!-- BENCHMARK:START -->","<!-- BENCHMARK:END -->"
        if start in text and end in text:
            summary=["| 场景 | 算法 | PSNR / dB ↑ | SSIM ↑ | 去马赛克 / ms ↓ |","|---|---|---:|---:|---:|"]
            for r in rows:
                if r["scene"] in ("fabric","edges","text"):
                    scene_cn={"fabric":"织物","edges":"斜边","text":"小字"}[r["scene"]]
                    summary.append(f"| {scene_cn} | {names[r['method']]} | {r['psnr_db']:.2f} | {r['ssim']:.4f} | {r['median_ms']:.2f} |")
            before=text.split(start)[0]
            after=text.split(end,1)[1]
            readme.write_text(before+start+"\n"+"\n".join(summary)+"\n"+end+after,encoding="utf-8")
    print(f"Saved report to {out}",flush=True)


if __name__=="__main__":
    main()
