"""DSC05852: compare native RAW demosaicers with an actual Sony Edit export.

Run using the workspace Python 3.13, or an installed project virtualenv.
Only Sony's overview reference is geometrically resampled. Detail sheets retain
native pixels in every panel, with the Sony crop centered at the matched point.
"""
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
if sys.version_info[:2]==(3,13) and sys.prefix==sys.base_prefix:
    sys.path.insert(0,str(ROOT/".deps"))

import argparse
from dataclasses import replace
import hashlib
import json
from time import perf_counter

import numpy as np
from PIL import Image,ImageDraw,ImageFont
import rawpy
from scipy.ndimage import gaussian_filter
from scipy.optimize import least_squares
from skimage.feature import ORB,match_descriptors
from skimage.measure import ransac
from skimage.transform import AffineTransform,warp

from mini_isp.algorithms import ALGORITHMS,demosaic,masks
from mini_isp.neural import checkpoint_info,DEFAULT_CHECKPOINT
from mini_isp.pipeline import PipelineConfig,prepare,render
from mini_isp.sources import raw_frame
from mini_isp.viewer import png_bytes

LUMA=np.array([.2126,.7152,.0722],np.float32)
OBSERVATIONS=[
    "索尼 Edit：这些细节区看起来更平滑，黑白线条上的彩色杂边较少；最密集的线束区域也更容易融合成灰色。完整显影流程和几何差异都会影响观感，不能把这一点全部归因于去马赛克。",
    "Bilinear：同心圆、楔形线束和西门子星中出现明显彩色棋盘纹，斜边也有彩色拉链。",
    "MHC：比双线性更能保持线条边界，但同心圆与水平线束仍有明显蓝黄摩尔纹。",
    "Hamilton–Adams 教学版：线条方向性很强，垂直线束比双线性更可见，但水平线束中有断续彩色块和方向误判。",
    "AHD 教学版：本次几个局部区域中，彩色伪影相对受到更强抑制，斜边也较干净；高频线条的可见性不等于真实解析力，仍需警惕混叠产生的假细节。",
    "Tiny U-Net 演示：保留了接近双线性的彩色网纹，部分斜边/线束仍有周期纹理。这个过程纹理训练模型在本张真实 RAW 上没有表现出稳定优势。",
]
BOX=(2560,1680,4352,2864)  # Sony full-resolution JPEG coordinates.
PATCHES={"center_rings":("中心同心圆 / 摩尔纹",(900,600)),
         "horizontal_wedge":("水平楔形线束 / 伪色",(644,596)),
         "vertical_wedge":("垂直楔形线束 / 细线",(735,390)),
         "siemens_star":("西门子星 / 方向性",(634,482)),
         "slanted_edge":("斜边 / 拉链与过冲",(900,330))}
NAMES={"bilinear":"Bilinear", "mhc":"Malvar-He-Cutler", "ha":"Hamilton-Adams (edu)",
       "ahd":"AHD (educational)", "cnn":"Tiny U-Net (demo)"}


def inverse_srgb(x):
    return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4).astype(np.float32)


def register(reference,moving):
    shape=(896,592)
    def features(rgb):
        gray=Image.fromarray(np.rint(np.clip(rgb,0,1)*255).astype(np.uint8)).convert("L").resize(shape,Image.Resampling.LANCZOS)
        detector=ORB(n_keypoints=2500,fast_threshold=.035)
        detector.detect_and_extract(np.asarray(gray,np.float32)/255)
        return detector.keypoints,detector.descriptors
    kr,dr=features(reference)
    km,dm=features(moving)
    matches=match_descriptors(dm,dr,cross_check=True,max_ratio=.8)
    scale=np.array([reference.shape[1]/shape[0],reference.shape[0]/shape[1]])
    src=km[matches[:,0]][:,::-1]*scale
    dst=kr[matches[:,1]][:,::-1]*scale
    model,inliers=ransac((src,dst),AffineTransform,min_samples=4,residual_threshold=2.,max_trials=2000,rng=17)
    if inliers.sum()<30:
        raise RuntimeError("Insufficient registration matches; do not compare unrelated crops.")
    info={"matches":int(len(matches)),"inliers":int(inliers.sum()),"matrix_raw_to_sony_local":model.params.tolist(),
          "median_inlier_residual_px":float(np.median(model.residuals(src[inliers],dst[inliers]))),
          "note":"Affine approximation; residual lens/ISP geometry may remain. Detail panels never warp RAW output or native Sony pixels."}
    return model,info


def fit_common_luminance(raw_rgb,sony_aligned):
    a=gaussian_filter(np.maximum(raw_rgb@LUMA,1e-6),6)
    b=gaussian_filter(inverse_srgb(sony_aligned)@LUMA,6)
    valid=(a>.008)&(a<.65)&(b>.008)&(b<.85)
    valid[:32]=False;valid[-32:]=False;valid[:,:32]=False;valid[:,-32:]=False
    sample=np.zeros(valid.shape,bool);sample[::8,::8]=True;valid&=sample
    x,y=np.log(a[valid]),np.log(b[valid])
    fit=least_squares(lambda p:p[0]+p[1]*x-y,[1.,1.],bounds=([-5.,.5],[5.,2.5]),loss="soft_l1",f_scale=.12)
    return {"log_gain":float(fit.x[0]),"power":float(fit.x[1]),"samples":int(valid.sum()),
            "note":"One global luma-only power curve fitted from blurred MHC vs Sony, shared by all algorithms. No sharpening, denoising or per-method tuning."}


def matched_display(rgb,tone):
    lum=np.maximum(rgb@LUMA,1e-6)
    target=np.exp(tone["log_gain"])*lum**tone["power"]
    return render(rgb*(target/lum)[...,None],PipelineConfig())


def font(size):
    path=Path("C:/Windows/Fonts/msyh.ttc")
    return ImageFont.truetype(str(path),size) if path.exists() else ImageFont.load_default()


def sheet(sony,outputs,model,center,title,path):
    side=96
    zoom=4
    tile=side*zoom
    pad=16
    top=82
    row_h=tile+48
    im=Image.new("RGB",(3*(tile+pad)+pad,top+2*row_h+10),"#0d1420")
    draw=ImageDraw.Draw(im)
    draw.text((pad,12),title,fill="#72e2c4",font=font(21))
    draw.text((pad,44),"96×96 原始像素 → 最近邻 400% | 索尼原生裁剪；算法共用亮度曲线，无锐化/降噪",fill="#a2b5c8",font=font(14))
    mapped=model(np.array([center],float))[0]
    items=[("Sony Edit / 原生 JPEG",sony,mapped)]+[(NAMES[k],v,center) for k,v in outputs.items()]
    records={}
    for idx,(name,array,ctr) in enumerate(items):
        x,y=pad+(idx%3)*(tile+pad),top+(idx//3)*row_h
        sx,sy=int(round(ctr[0]))-side//2,int(round(ctr[1]))-side//2
        patch=array[sy:sy+side,sx:sx+side]
        if patch.shape[:2]!=(side,side):
            raise RuntimeError("Detail crop extends outside the chart.")
        p=Image.fromarray(np.rint(np.clip(patch,0,1)*255).astype(np.uint8))
        p=p.resize((tile,tile),Image.Resampling.NEAREST)
        draw.text((x,y),name,fill="#e0e8f0",font=font(16))
        im.paste(p,(x,y+29))
        records[name]={"chart_local_box":[sx,sy,sx+side,sy+side],"source":"Sony native JPEG" if idx==0 else "native RAW reconstruction"}
    im.save(path)
    return records


def build_report(out,manifest):
    template=(ROOT/"mini_isp"/"viewer.html").read_text(encoding="utf-8")
    payload=[{"label":"Sony Edit / 已对齐定位预览","url":"sony_aligned_preview.png"}]
    payload.extend({"label":NAMES[m],"url":f"{m}_matched.png"} for m in manifest["methods"])
    (out/"pixel_compare.html").write_text(template.replace("__PAYLOAD__",json.dumps(payload,ensure_ascii=False)),encoding="utf-8")
    rows="".join(f"<tr><td>{NAMES[m]}</td><td>{v['demosaic_ms']:.1f} ms</td></tr>" for m,v in manifest["timing"].items())
    findings="".join(f"<li>{line}</li>" for line in OBSERVATIONS)
    gallery="".join(f'<section><h2>{name}</h2><p>点击图片查看完整 400% 拼图。</p><a href="{key}_400pct.png" target="_blank"><img src="{key}_400pct.png" alt="{name} 六组像素对比"></a></section>' for key,(name,_) in PATCHES.items())
    native="".join(f'<a href="{m}_native.png" target="_blank">{NAMES[m]} / 原始 ISP 输出</a> · ' for m in manifest["methods"])
    text=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>DSC05852 · 索尼与五种 RAW 去马赛克对比</title>
<style>*{{box-sizing:border-box}}body{{margin:0;background:#0d1420;color:#dbe6ee;font:16px/1.8 system-ui,sans-serif}}main{{max-width:1320px;margin:30px auto;padding:0 24px}}h1{{font-size:32px;line-height:1.4}}h2{{font-size:23px;margin:30px 0 6px}}.eyebrow{{color:#72e2c4;font:12px monospace;letter-spacing:2px}}p,li{{color:#afc0cf}}.note{{background:#142234;border:1px solid #30475c;padding:18px;border-radius:10px}}a{{color:#74e0c3}}img{{max-width:100%;height:auto;border-radius:8px}}iframe{{width:100%;height:1040px;border:1px solid #2c4054;border-radius:10px}}table{{border-collapse:collapse}}td,th{{padding:5px 18px 5px 0;text-align:left;border-bottom:1px solid #273b4c}}section{{margin:32px 0}}code{{font-size:13px}}.flex{{display:flex;gap:32px;flex-wrap:wrap}}.flex>div{{flex:1;min-width:280px}}</style>
<main><div class="eyebrow">MINI-ISP LAB / REAL RAW EXPERIMENT</div><h1>DSC05852：索尼 Edit 与五种去马赛克</h1>
<p>SONY ILCE-7CM2 · Viltrox 50mm F2.0 FE · ISO 200 · 1/50s · F2 · 7008×4672 索尼导出</p>
<div class="note"><b>这次直接处理对应 ARW 的 Bayer 数据。</b><br>算法仅替换去马赛克，统一 BLC、白平衡和 CCM。为便于比较细节，五种算法再共用一条亮度/对比度曲线，匹配索尼输出的大致明暗；不额外锐化或降噪。原始 ISP 输出也已保留。<br><b>索尼 JPEG 包含完整显影处理，不是 RGB 真值，因此本报告不计算 PSNR/SSIM。</b></div>
<h2>这张图里的可见差异</h2><ul>{findings}</ul>
<h2>中心 ISO 12233 标靶样例</h2><p>JPEG 坐标 <code>{list(BOX)}</code>，1792×1184 原始像素；仅显示标靶裁剪。RAW 默认有效裁切偏移为 (+12,+8)，算法另保留四周 32px 上下文。</p><img src="sony_chart_original.png" alt="ISO 12233 标靶裁剪样例">
<h2>同步 400% 检查</h2><p>点击总览定位，拖动同步。索尼面板只在此定位预览中经过几何配准重采样；下面的静态细节拼图保留索尼原始 JPEG 像素和各算法原生重建像素。A/B 默认比较索尼与 Bilinear。</p><iframe src="pixel_compare.html" title="同步放大镜"></iframe>
<h2>原生像素细节拼图</h2><p>索尼输出相对简化 RAW 管线存在约 1.2% 的局部几何尺度差异，原因不能仅从文件确定。原生拼图通过匹配中心点取样，未缩放或扭曲索尼原始像素；各面板保留真实采样网格。因此适合检查伪色和纹理，不应把几何差异误认为分辨率高低。</p>
{gallery}<div class="flex"><div><h2>单次去马赛克耗时</h2><table><tr><th>方法</th><th>1792×1184 + 上下文</th></tr>{rows}</table><p>CPU NumPy/SciPy；CNN 优先 CUDA，计入打包、分块及回传。单次测量，非重复基准。</p></div><div><h2>结果文件</h2><p><a href="sony_chart_original.png">索尼原始标靶裁剪</a><br>{native}<br><a href="manifest.json">完整参数与配准记录</a><br><a href="report.md">实验说明</a></p><p>AHD / Hamilton–Adams 为教学实现；Tiny U-Net 仅经过过程纹理训练，不代表成熟自然图像去马赛克模型。</p></div></div></main></html>'''
    (out/"index.html").write_text(text,encoding="utf-8")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--raw",type=Path,default=ROOT/"outputs"/"DSC05852_comparison"/"DSC05852.ARW")
    parser.add_argument("--sony",type=Path,default=ROOT.parent/"DSC05852.JPG")
    parser.add_argument("--output",type=Path,default=ROOT/"outputs"/"DSC05852_comparison")
    args=parser.parse_args()
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    with Image.open(args.sony) as im:
        jpeg_size=im.size
        sony=np.asarray(im.convert("RGB").crop(BOX),np.float32)/255
    with rawpy.imread(str(args.raw)) as raw:
        sizes=raw.sizes
        if (sizes.crop_width,sizes.crop_height)!=jpeg_size or sizes.flip!=0:
            raise ValueError("Sony export size/orientation differs from the default RAW crop.")
        offset=(sizes.crop_left_margin,sizes.crop_top_margin)
        shot={"ISO":float(raw.other.iso_speed),"shutter":float(raw.other.shutter_speed),
              "aperture":float(raw.other.aperture),"focal_length":float(raw.other.focal_length),
              "timestamp":raw.other.timestamp.isoformat(),"lens":raw.lens.model}
    if any(v%2 for v in offset):
        raise ValueError("Odd RAW default crop offset requires a Bayer phase update.")
    f=raw_frame(args.raw.read_bytes())
    x,y=BOX[0]+offset[0],BOX[1]+offset[1]
    w,h=BOX[2]-BOX[0],BOX[3]-BOX[1]
    halo=32
    f=replace(f,data=f.data[y-halo:y+h+halo,x-halo:x+w+halo].copy())
    cfg=PipelineConfig()
    raw_wb,_=prepare(f,cfg)
    neural=checkpoint_info()
    methods=list(ALGORITHMS)+(["cnn"] if neural["available"] else [])
    linear={};timing={}
    known=masks(raw_wb.shape,f.pattern)
    for m in methods:
        start=perf_counter();rgb=demosaic(raw_wb,f.pattern,m);elapsed=(perf_counter()-start)*1000
        if not np.isfinite(rgb).all() or not np.array_equal(rgb[known],np.broadcast_to(raw_wb[...,None],rgb.shape)[known]):
            raise RuntimeError(f"{m}: invalid values or measured samples changed.")
        linear[m]=(rgb@f.ccm.T)[halo:-halo,halo:-halo].copy()
        timing[m]={"demosaic_ms":elapsed}
        (out/f"{m}_native.png").write_bytes(png_bytes(render(linear[m],cfg)))
        print(m,f"{elapsed:.1f} ms",flush=True)
    model,registration=register(sony,render(linear["mhc"],cfg))
    sony_aligned=warp(sony,inverse_map=model,output_shape=(h,w),order=1,mode="edge",preserve_range=True).astype(np.float32)
    (out/"sony_aligned_preview.png").write_bytes(png_bytes(sony_aligned))
    (out/"sony_chart_original.png").write_bytes(png_bytes(sony))
    tone=fit_common_luminance(linear["mhc"],sony_aligned)
    print('Common tone',tone,flush=True)
    matched={}
    for m,rgb in linear.items():
        matched[m]=matched_display(rgb,tone)
        (out/f"{m}_matched.png").write_bytes(png_bytes(matched[m]))
    details={}
    for key,(name,center) in PATCHES.items():
        details[key]=sheet(sony,matched,model,center,name,out/f"{key}_400pct.png")
    manifest={"raw_source_original":args.raw.name,"raw_working_copy":args.raw.name,
              "raw_sha256":hashlib.sha256(args.raw.read_bytes()).hexdigest(),"sony_source":args.sony.name,
              "sony_sha256":hashlib.sha256(args.sony.read_bytes()).hexdigest(),"camera":"SONY ILCE-7CM2", "shot":shot,
              "sony_chart_box":list(BOX),"raw_default_crop_offset":list(offset),"raw_chart_origin":[x,y],
              "processing_halo":halo,"bayer_pattern":f.pattern,"black_spatial":list(map(float,f.black)),
              "white_spatial":list(map(float,f.white)),"wb_spatial":list(map(float,f.wb)),"ccm":f.ccm.tolist(),
              "methods":methods,"timing":timing,"registration":registration,"shared_luminance_curve":tone,
              "details":details,"cnn":neural,"cnn_checkpoint_sha256":hashlib.sha256(DEFAULT_CHECKPOINT.read_bytes()).hexdigest() if neural["available"] else None,
              "observations":OBSERVATIONS,"psnr_ssim":None,"metric_note":"Sony rendered JPEG is not ground truth; comparison is qualitative. Sharpening/denoising/ISP geometry differ."}
    (out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    build_report(out,manifest)
    lines=["# DSC05852 / 真实 RAW 与 Sony Edit 对比","",
           "输入为 DSC05852.ARW 与 Sony 导出的 DSC05852.JPG。拍摄元数据一致。",
           "",f"标靶 JPEG 坐标：{BOX}；RAW 偏移：{offset}。算法共享输入、BLC/WB/CCM，原生像素不缩放。",
           "", "Sony Edit 成片包含完整显影处理，不是传感器 RGB 真值，不计算 PSNR/SSIM。",
           "",f"匹配到 {registration['inliers']} 个仿射内点，残差中位数 {registration['median_inlier_residual_px']:.3f}px。存在约 1.2% 局部尺度差，未假定具体原因。",
           "", "为便于看细节，所有算法使用从 MHC 与索尼低频亮度拟合的共同曲线；没有单独调参、额外锐化或降噪。原始 ISP 图像另存 *_native.png。",
           "",f"共同亮度曲线：Yout=exp({tone['log_gain']:.6f})×Yin^{tone['power']:.6f}；按亮度比缩放 RGB，之后 sRGB 编码。",
           "", "静态 400% 图中索尼为未几何重采样的原生 JPEG 裁剪；以仿射映射选对应中心点，均为 96×96 源像素。在线同步总览中的索尼参照经过双线性几何配准，仅供定位。",
           "", "AHD/Hamilton–Adams 为教学实现，CNN 是过程纹理训练演示模型。实际白电平、WB、CCM、计时和所有裁剪坐标见 manifest.json。"]
    lines.extend(["","## 这张图里的可见差异",""]+["- "+line for line in OBSERVATIONS])
    lines.extend(["","## 复现", "", "```powershell", "python compare_5852.py --raw outputs/DSC05852_comparison/DSC05852.ARW --sony ../DSC05852.JPG", "```"])
    for key,(name,_) in PATCHES.items():
        lines.extend(["",f"## {name}","",f"![{name}]({key}_400pct.png)"])
    (out/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print('Saved',out/'index.html',flush=True)


if __name__=="__main__":
    main()
