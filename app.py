from dataclasses import asdict
import json
import hashlib
import html
from pathlib import Path
from mini_isp.controls import parameter,reset_parameters

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from mini_isp.algorithms import ALGORITHMS,PATTERNS,masks,algorithm_info
from mini_isp.ccd import CCD_METHODS,ccd_method_label,ccd_method_info,ccd_summary,diagnostics_gallery
from mini_isp.iq_ui import laboratory
from mini_isp.metrics import quality,benchmark
from mini_isp.neural import DEFAULT_CHECKPOINT,checkpoint_info
from mini_isp.pipeline import PipelineConfig,prepare,process,expected_reference,render
from mini_isp.sensorsim import KIND as SIM_KIND, PATHS as SIM_PATHS, sensorsim_frame
from mini_isp.sources import SCENES,synthetic_frame,image_frame,raw_frame
from mini_isp.viewer import viewer_html
from mini_isp.export import experiment_zip
from mini_isp.roi import aligned_position,accept_selection,location_preview,roi_selector
from mini_isp.samples import SAMPLE_KIND,CHART_KIND,CHART_DIR,chart_frame,sample_frame,sample_sony,DETAILS,detail_path
from mini_isp.education import STAGE_GUIDE,STAGE_SHORT

st.set_page_config(page_title="Mini-ISP Lab | Imaging Workstation",layout="wide",initial_sidebar_state="expanded")
st.markdown("<style>"+Path("mini_isp/workstation.css").read_text(encoding="utf-8")+"</style>",unsafe_allow_html=True)


@st.cache_data(max_entries=5,show_spinner=False)
def load_source(kind,content,scene,size,pattern,noise,route="large"):
    if kind==SIM_KIND:
        return sensorsim_frame(content,route)
    if kind==SAMPLE_KIND:
        return sample_frame()
    if kind==CHART_KIND:
        return chart_frame(pattern,size)
    if kind=="合成测试图":
        return synthetic_frame(scene,size,pattern,noise)
    if kind=="RGB 图像重新采样":
        return image_frame(content,pattern,max_side=None)
    return raw_frame(content)


@st.cache_data(max_entries=12,show_spinner=False)
def run_comparison(frame,cfg,methods,checkpoint_stamp):
    return {m:process(frame,cfg,m) for m in methods}


@st.cache_data(show_spinner=False)
def neural_status(stamp):
    return checkpoint_info()


@st.cache_data(max_entries=5,show_spinner=False)
def overview_preview(frame):
    return location_preview(frame)


@st.cache_data(max_entries=1,show_spinner=False)
def sony_sample_reference():
    return sample_sony()


def center_roi(width,height):
    edge=st.session_state.get("roi_size",512)
    st.session_state["roi_x"],st.session_state["roi_y"]=aligned_position(
        (width-min(edge,width))/2,(height-min(edge,height))/2,width,height,edge)


def receive_roi(key,source_id,width,height):
    accept_selection(st.session_state,st.session_state.get(key),source_id,width,height,
                     st.session_state.get("roi_size",512))


def label(method):
    if method in ALGORITHMS:
        return ALGORITHMS[method].name
    if method in CCD_METHODS:
        return ccd_method_label(method)
    return "Tiny U-Net · demo"


def switch_chart_source():
    st.session_state["kind_ui"]=SAMPLE_KIND if st.session_state["chart_compare_input"]=="实拍 RAW" else CHART_KIND


def _stage_preview(frame,stage,values,cfg):
    """Make a clearly labeled display-only view without changing stage data."""
    values=np.asarray(values,np.float32)
    if values.ndim==2:
        if stage in ("RAW (DN)","BLC (DN)"):
            black=np.tile((np.asarray(frame.black,np.float32)+cfg.black_offset).reshape(2,2),
                          ((values.shape[0]+1)//2,(values.shape[1]+1)//2))[:values.shape[0],:values.shape[1]]
            white=np.tile(np.asarray(frame.white,np.float32).reshape(2,2),
                          ((values.shape[0]+1)//2,(values.shape[1]+1)//2))[:values.shape[0],:values.shape[1]]
            values=(values-black)/np.maximum(white-black,1e-6) if stage=="RAW (DN)" else values/np.maximum(white-black,1e-6)
        cfa=masks(values.shape,frame.pattern)
        rgb=np.stack([np.where(cfa[...,c],values,0) for c in range(3)],axis=-1)
    elif stage=="Display":
        rgb=values
    else:
        rgb=np.maximum(values,0)
        rgb=np.power(np.clip(rgb,0,1),1/2.2)
    return np.clip(rgb,0,1).astype(np.float32)


def _pixel_description(frame,array,x,y):
    if array.ndim==2:
        offset=(y%2)*2+(x%2)
        color=frame.pattern[offset]
        if color=="G":
            site=f"G{frame.pattern[:offset+1].count('G')}"
        else:
            site=color
        return f"{site} 实测值：{float(array[y,x]):.7g}"
    value=array[y,x]
    if array.shape[-1]==3:
        return f"R {value[0]:.7g}　G {value[1]:.7g}　B {value[2]:.7g}"
    return np.array2string(value,precision=6)


def _zoom_pixel(preview,x,y,radius=3,scale=20):
    h,w=preview.shape[:2]
    ys=np.clip(np.arange(y-radius,y+radius+1),0,h-1)
    xs=np.clip(np.arange(x-radius,x+radius+1),0,w-1)
    patch=preview[np.ix_(ys,xs)]
    zoom=np.repeat(np.repeat(patch,scale,axis=0),scale,axis=1)
    center=radius*scale+scale//2
    mark=np.array([1.,.82,.24],np.float32)
    zoom[center-2:center+2,:]=mark
    zoom[:,center-2:center+2]=mark
    return zoom


def _move_stage(delta,stages):
    current=st.session_state.get("microscope_stage",stages[0])
    index=stages.index(current) if current in stages else 0
    st.session_state.microscope_stage=stages[max(0,min(len(stages)-1,index+delta))]


st.toggle("ISP 控制台", key="compact_controls")
with st.sidebar:
    st.markdown("### ISP 控制台")
    st.caption("输入与处理参数 · ISP Inspector")
    st.divider()
    st.markdown("**01 / 输入**")
    kind=st.selectbox("图像来源",[SAMPLE_KIND,CHART_KIND,SIM_KIND,"合成测试图","真实相机 RAW","RGB 图像重新采样"],key="kind_ui")
    route="large"
    content=None
    scene="fabric"
    size=512
    pattern="RGGB"
    noise=0.
    if kind==SAMPLE_KIND:
        st.caption("DSC05852 · 索尼 A7C II · 原生 Bayer 标靶裁剪 · 无需上传文件")
    elif kind==CHART_KIND:
        st.caption("本机 PDF 标靶 → 逆 sRGB → Bayer 采样；可与原图计算误差。")
        size=6000
        st.caption("6000 × 4000 px · 原比例居中 · 空余区域补白")
    elif kind=="合成测试图":
        scene=st.selectbox("测试场景",list(SCENES),format_func=SCENES.get)
        size=st.select_slider("图像尺寸",[256,512,768,1024],value=512)
        if scene=="text":
            st.caption("莎士比亚《十四行诗》第 18 首前四行 · 512 px 可见完整标靶。建议放大至 400% 对比 7–10 px 小字的伪色与断笔。")
        noise=st.slider("噪声 σ（线性）",0.,.04,0.,.002,format="%.3f")
    elif kind==SIM_KIND:
        route=st.selectbox("读出路径",list(SIM_PATHS),format_func=SIM_PATHS.get)
        upload=st.file_uploader("SensorSim 三路 RAW 实验包",type=["zip"],max_upload_size=2)
        if upload:
            content=upload.getvalue()
    else:
        types=["arw","dng","nef","cr2","cr3","raf","rw2","orf","pef"] if kind=="真实相机 RAW" else ["png","jpg","jpeg","tif","tiff"]
        upload=st.file_uploader("选择文件",type=types,max_upload_size=150)
        if upload:
            content=upload.getvalue()
    if kind in (CHART_KIND,"合成测试图","RGB 图像重新采样"):
        pattern=st.selectbox("Bayer 排列",PATTERNS)
if kind in (SIM_KIND,"真实相机 RAW","RGB 图像重新采样") and content is None:
    st.info("在输入面板上传文件，或选择内置标靶样例。")
    st.stop()
try:
    full=load_source(kind,content,scene,size,pattern,noise,route)
except Exception as exc:
    st.error(f"读取失败：{exc}")
    st.stop()

full_h,full_w=full.data.shape
if kind==SIM_KIND:
    meta=full.metadata["sensorsim"]
    st.sidebar.caption(f"{SIM_PATHS[route]} · {full_w} × {full_h} · RGGB · {full.metadata['bit_depth']} bit · 输出原点 {meta['output']['origin']} · 坐标相对窗口")
    scene=route
source_id=hashlib.blake2b((route.encode()+content if kind==SIM_KIND else content) or f"{kind}:{scene}:{size}:{pattern}:{noise}".encode(),digest_size=12).hexdigest()
with st.sidebar:
    with st.expander("INPUT / 处理区域",expanded=False):
        source_name=full.metadata["name"] if kind in (SAMPLE_KIND,CHART_KIND) else (SCENES[scene] if kind=="合成测试图" else upload.name)
        coordinate_name="标靶内坐标" if kind in (SAMPLE_KIND,CHART_KIND) else "原图坐标"
        st.caption(f"{source_name} · {full_w} × {full_h} · {full.pattern}。在下方预览中点击或拖动选框，选择要比较的位置。")
        if kind==SAMPLE_KIND:
            st.caption("内置样例仅包含中心 ISO 12233 标靶。算法直接处理裁剪后的真实 Bayer 数据，索尼输出作为显示参照。")
        a,b,c,d=st.columns([1.4,1,1,.7],vertical_alignment="bottom")
        roi_size=a.selectbox("处理 ROI 边长（保留原始像素，不缩放）",[256,512,768,1024],index=1,key="roi_size")
        if st.session_state.get("_roi_source_id")!=source_id:
            st.session_state["_roi_source_id"]=source_id
            center_roi(full_w,full_h)
        rx,ry=aligned_position(st.session_state.get("roi_x",0),st.session_state.get("roi_y",0),full_w,full_h,roi_size)
        st.session_state["roi_x"],st.session_state["roi_y"]=rx,ry
        rx=int(b.number_input("ROI 左上角 X（偶数）",0,max(0,(full_w-min(roi_size,full_w))//2*2),step=2,key="roi_x"))
        ry=int(c.number_input("ROI 左上角 Y（偶数）",0,max(0,(full_h-min(roi_size,full_h))//2*2),step=2,key="roi_y"))
        d.button("选框居中",on_click=center_roi,args=(full_w,full_h),width="stretch")
        canvas_key=f"roi_canvas_{source_id}"
        roi_selector(overview_preview(full),source_id,full_w,full_h,roi_size,rx,ry,canvas_key,
                     on_change=lambda:receive_roi(canvas_key,source_id,full_w,full_h))
        st.caption(f"当前处理范围：X {rx}–{min(rx+roi_size,full_w)}，Y {ry}–{min(ry+roi_size,full_h)}（{coordinate_name}）。预览仅作定位，下方所有算法比较同一选区。")
        if roi_size>=full_w and roi_size>=full_h:
            st.caption("选框已覆盖整张图；选择更小的 ROI 边长即可移动选框。")

    with st.expander("01. 黑电平与线性化 / BLC",expanded=True):
        c1,c2=st.columns([3,1])
        bypass_blc=c1.toggle("Bypass BLC",key="bypass_blc")
        c2.button("重置",key="reset_blc",on_click=reset_parameters,args=({"bypass_blc":False,"black_offset_ui":0.,"lut_ui":""},))
        blc=not bypass_blc
        black_offset=parameter("黑电平偏移 / DN",-128.,128.,0.,8.,"black_offset_ui") if kind!="RGB 图像重新采样" else 0
        lut_text=st.text_input("线性化 LUT / JSON",key="lut_ui",placeholder="留空：线性 RAW")
    with st.expander("02. 白平衡增益 / WB",expanded=True):
        c1,c2=st.columns([3,1])
        bypass_wb=c1.toggle("Bypass WB",key="bypass_wb")
        c2.button("重置",key="reset_wb",on_click=reset_parameters,args=({"bypass_wb":False,"gain_r":1.,"gain_g":1.,"gain_b":1.},))
        wb_on=not bypass_wb
        wr=parameter("R gain",.25,4.,1.,.05,"gain_r")
        wg=parameter("G gain",.25,4.,1.,.05,"gain_g")
        wb=parameter("B gain",.25,4.,1.,.05,"gain_b")
    stamp=DEFAULT_CHECKPOINT.stat().st_mtime_ns if DEFAULT_CHECKPOINT.is_file() else 0
    info=neural_status(stamp)
    classic_options=list(ALGORITHMS)+(["cnn"] if info["available"] else [])
    options=classic_options+list(CCD_METHODS)
    default_methods=classic_options  # CCD is experimental and opt-in in the comparison selector.
    with st.expander("03. 去马赛克 / DEMOSAIC",expanded=True):
        c1,c2=st.columns([3,1])
        bypass_demosaic=c1.toggle("Bypass · 查看 CFA",key="bypass_demosaic")
        c2.button("重置",key="reset_demosaic",on_click=reset_parameters,args=({"bypass_demosaic":False,"methods_ui":default_methods},))
        methods=st.multiselect("同步比较",options,default=default_methods,format_func=label,key="methods_ui")
        if "opencv_vng" in methods:
            st.caption("VNG 使用 8 位整数估计；EA 使用 16 位整数估计。ROI 范围仿射映射，重建后还原；已测 CFA 点精确保留。结果含量化误差。")
        if any(m in CCD_METHODS for m in methods):
            st.caption("CCD / Chroma Collapse Debayer：实验性色度坍缩算法。Balanced / Clean / Extreme 与带 / CFA 的版本均在同步比较中可选；非 CFA 版本有意不保留实测采样，带 CFA 版本在最终图像恢复实测点作对照。诊断图位于「像素比较」底部。")
        with st.expander("算法实现与精度",expanded=False):
            for m in methods:
                if m in ALGORITHMS:
                    st.caption(f"{label(m)}：{ALGORITHMS[m].description}")
                elif m in CCD_METHODS:
                    st.caption(f"{label(m)}：{ccd_method_info(m)['description']}")
        st.caption("旁路显示稀疏 CFA；质量评分始终对应所选算法重建。")
        if info["available"]:
            st.caption(f"CNN / {info['parameters']:,} PARAM / {info['device'].upper()}")
    with st.expander("04. 色彩校正矩阵 / CCM",expanded=False):
        c1,c2=st.columns([3,1])
        bypass_ccm=c1.toggle("Bypass CCM",key="bypass_ccm")
        defaults={"bypass_ccm":False,"custom_ccm_ui":False}
        defaults.update({f"ccm_{r}_{c}":float(full.ccm[r,c]) for r in range(3) for c in range(3)})
        c2.button("重置",key="reset_ccm",on_click=reset_parameters,args=(defaults,))
        ccm_on=not bypass_ccm
        custom=st.checkbox("手动覆盖 CCM",key="custom_ccm_ui")
        if st.session_state.get("_ccm_source")!=source_id:
            for r in range(3):
                for c in range(3):st.session_state[f"ccm_{r}_{c}"]=float(full.ccm[r,c])
            st.session_state["_ccm_source"]=source_id
        matrix=[]
        for r in range(3):
            columns=st.columns(3)
            matrix.append([columns[c].number_input(f"M{r+1}{c+1}",step=.001,format="%.4f",key=f"ccm_{r}_{c}",disabled=not custom,label_visibility="collapsed") for c in range(3)])
        ccm_text=json.dumps(matrix)
        st.caption(full.metadata.get("ccm_note","Camera RGB → linear RGB"))
    with st.expander("05. 色调映射与 GAMMA",expanded=False):
        c1,c2=st.columns([3,1])
        bypass_display=c1.toggle("Bypass · 线性显示",key="bypass_display")
        c2.button("重置",key="reset_display",on_click=reset_parameters,args=({"bypass_display":False,"exposure_ui":0.,"tone_ui":"clip","transfer_ui":"sRGB","gamma_ui":2.2,"sample_curve_ui":True},))
        exposure=parameter("显示曝光 / EV",-3.,3.,0.,.25,"exposure_ui")
        tone=st.selectbox("Tone mapping",["clip","reinhard"],key="tone_ui")
        transfer=st.selectbox("显示传递函数",["sRGB","Gamma","Linear"],key="transfer_ui")
        gamma=parameter("Gamma",1.,3.,2.2,.1,"gamma_ui")
        sample_curve=st.checkbox("样例：共同亮度曲线，对照索尼成片",value=True,key="sample_curve_ui") if kind==SAMPLE_KIND else False
        if bypass_display:exposure,tone,transfer,sample_curve=0.,"clip","Linear",False
    with st.expander("SENSOR / 元数据",expanded=False):
        st.json({**full.metadata,"black_2x2":list(map(float,full.black)),"white_2x2":list(map(float,full.white)),"wb_2x2":list(map(float,full.wb))},expanded=False)
    st.caption("双击参数标签恢复默认值。显示变换不参与线性域评分。")
if not methods:
    st.info("请在 DEMOSAIC 面板中选择至少一种算法。")
    st.stop()

try:
    frame=full.crop(rx,ry,roi_size)
    if custom:
        frame.ccm=np.asarray(json.loads(ccm_text),np.float32)
    lut=tuple(json.loads(lut_text)) if lut_text.strip() else None
    curve=tuple(full.metadata["sample_luminance_curve"]) if sample_curve else None
    cfg=PipelineConfig(blc,float(black_offset),wb_on,(wr,wg,wb),exposure,ccm_on,tone,transfer,gamma,lut,luminance_curve=curve)
    with st.spinner("正在重建同一份 Bayer 数据…"):
        results=run_comparison(frame,cfg,tuple(methods),stamp)
    truth=expected_reference(frame,cfg)
    scores={m:quality(r["linear_rgb"],truth) for m,r in results.items()}
except Exception as exc:
    st.error(f"处理失败：{exc}")
    st.stop()

head,export_control=st.columns([6,1],vertical_alignment="center")
shot=full.metadata.get("shot",{})
iso=shot.get("ISO",shot.get("iso","—")) if isinstance(shot,dict) else "—"
head.markdown(f'<div class="statusbar"><strong>MINI-ISP LAB</strong><span class="metadata">{html.escape(source_name)} / {full_w} × {full_h} · {frame.pattern} · ISO {iso}</span></div>',unsafe_allow_html=True)
with export_control:
    if st.button("导出实验",width="stretch",key="top_export"):
        manifest={"pattern":frame.pattern,"metadata":frame.metadata,"config":asdict(cfg),"ccm":frame.ccm.tolist(),"metrics":scores,"timing":{m:r["timing"] for m,r in results.items()},"algorithms":{m:algorithm_info(m) for m in methods}}
        st.session_state["top_export_data"]=experiment_zip(frame,results,manifest)
    if "top_export_data" in st.session_state:
        st.download_button("下载 ZIP",st.session_state["top_export_data"],"mini-isp-experiment.zip","application/zip")
tabs=st.tabs(["像素比较","原生 CFA 通道","成像显微镜","画质评测","质量与速度","导出与资料"])

with tabs[0]:
    if kind in (SAMPLE_KIND,CHART_KIND):
        st.session_state["chart_compare_input"]="实拍 RAW" if kind==SAMPLE_KIND else "PDF 标靶原图"
        st.radio("ISO 12233 对比输入",["实拍 RAW","PDF 标靶原图"],horizontal=True,
                 key="chart_compare_input",on_change=switch_chart_source)
        st.caption("实拍：DSC05852 原生 Bayer 与索尼成片参照。PDF：标靶栅格图重新 Bayer 采样，原图与重建结果共享坐标。")
    mode=st.radio("比较内容",["重建图像","误差 ×6"],horizontal=True,label_visibility="collapsed")
    images={label(m):r["display"] for m,r in results.items()}
    if mode=="误差 ×6":
        if truth is None:
            st.warning("当前输入或管线设置没有匹配的 RGB 真值，无法生成误差图。")
        else:
            images={label(m):np.clip(np.abs(r["linear_rgb"]-truth)*6,0,1) for m,r in results.items()}
    if truth is not None and mode=="重建图像":
        if kind==CHART_KIND:
            images={"PDF 标靶原图 / 匹配管线真值":render(truth,cfg),**images}
        else:
            images["Reference / 真值"]=render(truth,cfg)
    if kind==SAMPLE_KIND and mode=="重建图像":
        sony=sony_sample_reference()[ry:ry+frame.data.shape[0],rx:rx+frame.data.shape[1]]
        images={"Sony Edit / 成片参照（配准预览）":sony,**images}
    if bypass_demosaic:
        wb_view,_=prepare(frame,cfg)
        images={"CFA / 去马赛克旁路":_stage_preview(frame,"White balance",wb_view,cfg)}
    components.html(viewer_html(images,raw=frame.data),height=620,scrolling=False)
    if kind in (SAMPLE_KIND,CHART_KIND):
        with st.expander("ISO 12233 / PDF 标靶全貌与来源",expanded=False):
            st.image(str(CHART_DIR/"chart.png"),caption="PDF 标靶原图 · 6000 × 4000 · 原比例居中，空余区域补白",width="stretch")
            st.caption("来源：ISO_12233-reschart.pdf（本机 Downloads）。图面署名 Stephen H. Westin / Cornell University。PDF 页面完整保留，包括图面署名。")
            st.caption("PDF 标靶与实拍存在透视、镜头、印刷和采样尺度差异；此处全貌仅供观察。实拍不与 PDF 直接计算逐像素 PSNR/SSIM。PDF 模式的评分只针对所选栅格尺寸下的原图与 Bayer 重建。")
            st.download_button("下载原始标靶 PDF",(CHART_DIR/"ISO_12233-reschart.pdf").read_bytes(),"ISO_12233-reschart.pdf","application/pdf")
            st.download_button("下载 6000×4000 标靶 PNG",(CHART_DIR/"chart.png").read_bytes(),"ISO12233_6000x4000.png","image/png")
    ccd_selected=[m for m in methods if m in CCD_METHODS and "ccd" in results.get(m,{})]
    if ccd_selected:
        with st.expander("CCD / 色度坍缩诊断 · 相位、风险、色度尺度与 Digital OLPF",expanded=False):
            ccd_choice=st.selectbox("CCD 诊断算法",ccd_selected,format_func=label,key="ccd_diag_method")
            ccd_diag=results[ccd_choice]["ccd"]
            ccd_stats=ccd_summary(ccd_diag)
            st.caption(
                f"{label(ccd_choice)} · 风险均值 {ccd_stats['mean_risk']:.3f} · 高风险像素 {100*ccd_stats['high_risk_fraction']:.1f}% · "
                f"平均等效色度尺度 {ccd_stats['mean_effective_scale']:.2f}× · 平均色度可信度 {ccd_stats['mean_confidence']:.2f} · "
                f"OLPF 平均 σ {ccd_stats['mean_olpf_sigma']:.2f} px · CFA 实测保留：{'是（对照）' if ccd_stats['preserve_cfa'] else '否'}")
            ccd_panels=diagnostics_gallery(ccd_diag,display=results[ccd_choice]["display"])
            phase_panels=[(k,v) for k,v in ccd_panels.items() if k.startswith("Phase ")]
            st.markdown("**四相位 2×2 超级像素重建**（半分辨率颜色对齐到原始像素坐标；Phase 编号对应窗口起始偏移 (y,x) mod 2）")
            for col,(name,panel) in zip(st.columns(4),phase_panels):
                col.image(panel,caption=name,clamp=True,width="stretch")
            other_panels=[(k,v) for k,v in ccd_panels.items() if not k.startswith("Phase ")]
            for start in range(0,len(other_panels),3):
                for col,(name,panel) in zip(st.columns(3),other_panels[start:start+3]):
                    col.image(panel,caption=name,clamp=True,width="stretch")
            st.caption("热力图：相位色度分歧、高频亮度能量、摩尔纹风险采用暗→红→黄连续色标；可信度与尺度为连续映射；色度残差按 99.5% 分位归一化。最终重建使用当前显示管线。")
    with st.expander("TELEMETRY / RGB 直方图与算法测量",expanded=False):
        active=st.selectbox("遥测算法",methods,format_func=label)
        display_values=results[active]["display"]
        histogram={c:np.histogram(display_values[...,i],bins=64,range=(0,1))[0] for i,c in enumerate("RGB")}
        st.line_chart(pd.DataFrame(histogram),color=["#b96b6b","#73a17b","#718db5"],height=140)
        st.dataframe(pd.DataFrame([{"算法":label(m),"耗时 / ms":r["timing"]["demosaic_ms"],"PSNR / dB":scores[m]["psnr_db"],"SSIM":scores[m]["ssim"]} for m,r in results.items()]),hide_index=True,width="stretch")
    if kind==SAMPLE_KIND:
        st.caption("索尼成片参照经过几何配准，仅供同位置观察，不是评分真值；共同亮度曲线只作用于显示。索尼成片不随管线滑块改变。")
        with st.expander("样例：索尼与五种算法的原生 400% 细节拼图"):
            detail=st.selectbox("选择标靶细节",list(DETAILS),format_func=DETAILS.get)
            st.image(str(detail_path(detail)),caption=DETAILS[detail],width="stretch")
            st.caption("静态拼图保留各自原生像素，以对应中心点裁剪；索尼参照未做几何重采样。所有算法共用亮度曲线，无额外锐化/降噪。")
    st.caption("AHD 为基于论文思路的教学复现；Tiny U-Net 是本地过程纹理训练的演示模型；CCD 是主动牺牲局部色度/亮度分辨率的实验性 Digital OLPF，三者均不代表自然图像上的统一模型排名。")

with tabs[1]:
    st.subheader("一块 Bayer，四个原生采样平面")
    st.caption("每张图为原生 1/2 宽、1/2 高采样网格，未经去马赛克。G1/G2 按 CFA 行优先出现顺序命名。")
    wb_raw,stage_data=prepare(frame,cfg)
    channel_source=st.radio("通道数据",["传感器 DN","归一化线性","白平衡后"],horizontal=True)
    source={"传感器 DN":frame.data,"归一化线性":stage_data["Linear"],"白平衡后":wb_raw}[channel_source]
    cfa_cols=st.columns(4)
    green_idx=0
    for i,color in enumerate(frame.pattern):
        if color=="G":
            green_idx+=1
            name=f"G{green_idx}"
        else:
            name=color
        ch=source[i//2::2,i%2::2]
        vis=ch/float(max(frame.white)) if channel_source=="传感器 DN" else ch
        tint=np.zeros((*ch.shape,3),np.float32)
        tint[...,"RGB".index(color)]=np.clip(vis,0,1)**(1/2.2)
        with cfa_cols[i]:
            st.markdown(f"**{name}** · ({i//2}, {i%2})")
            st.image(tint,width="stretch",clamp=True)
            st.caption(f"{ch.shape[1]}×{ch.shape[0]} · min {ch.min():.4g} · max {ch.max():.4g}")
            st.caption(f"mean {ch.mean():.4g} · σ {ch.std():.4g}")
    st.caption("为便于观察，通道图采用固定 Gamma 2.2；数值统计始终来自所选原始数据。")

with tabs[2]:
    st.subheader("成像显微镜")
    st.caption("沿处理链逐帧观察：左边是本步输入，右边是输出；下方把一个 Bayer 像素放大 20 倍，并显示浮点数值。预览只为看清结构做显示映射，评分和数据表使用原始处理值。")
    inspected=st.selectbox("检查算法",methods,format_func=label)
    stages=results[inspected]["stages"]
    stage_order=list(stages)
    if st.session_state.get("microscope_stage") not in stage_order:
        st.session_state.microscope_stage=stage_order[0]
    stage_idx=stage_order.index(st.session_state.microscope_stage)
    back,stepper,forward=st.columns([.8,3,1])
    back.button("← 前一步",disabled=stage_idx==0,on_click=_move_stage,args=(-1,tuple(stage_order)),width="stretch")
    forward.button("下一步 →",disabled=stage_idx==len(stage_order)-1,on_click=_move_stage,args=(1,tuple(stage_order)),width="stretch")
    stage_name=stepper.select_slider("处理步骤",options=stage_order,
                                     format_func=lambda key:f"{stage_order.index(key)+1:02d} · {STAGE_SHORT[key]}",
                                     key="microscope_stage",label_visibility="collapsed")
    stage_idx=stage_order.index(stage_name)
    arr=stages[stage_name]
    guide=STAGE_GUIDE[stage_name]
    st.markdown(f"### 第 {stage_idx+1} / {len(stage_order)} 步　{guide['title']}")
    st.write(guide["purpose"])
    st.code(guide["formula"],language=None)
    st.caption(guide["note"])
    if stage_name=="BLC (DN)" and not cfg.blc:
        st.info("当前已关闭 BLC：这一步输出未扣黑电平的非负 DN，数值可以直接和 RAW 输入对照。")
    elif stage_name=="Linear" and cfg.linear_lut is None:
        st.info("当前未加载额外线性化 LUT：这一步只做有效白电平归一化。")
    elif stage_name=="White balance" and not cfg.white_balance:
        st.info("当前已关闭白平衡：这一步输出与线性化结果相同。")
    elif stage_name=="CCM" and not cfg.ccm_enabled:
        st.info("当前已关闭 CCM：这一步输出与去马赛克后的相机 RGB 相同。")
    elif stage_name=="Display":
        st.info(f"当前显示设置：曝光 {cfg.exposure:+.2f} EV · {cfg.tone} · {cfg.transfer}" +
                (f" Gamma {cfg.gamma:.1f}" if cfg.transfer=="Gamma" else "") +
                (" · 含样例共同亮度曲线" if cfg.luminance_curve is not None else ""))
    if stage_name=="Demosaic":
        st.info(f"当前去马赛克算法：{label(inspected)}。切换算法后，这一步的像素估计会改变；Bayer 实测点不变。")

    microscope_signature=(kind,source_id,tuple(frame.data.shape),rx,ry)
    if st.session_state.get("_microscope_signature")!=microscope_signature:
        st.session_state["_microscope_signature"]=microscope_signature
        st.session_state["microscope_x"]=frame.data.shape[1]//2
        st.session_state["microscope_y"]=frame.data.shape[0]//2
    pos_x,pos_y=st.columns(2)
    px=int(pos_x.number_input("显微镜像素 X",0,frame.data.shape[1]-1,step=1,key="microscope_x"))
    py=int(pos_y.number_input("显微镜像素 Y",0,frame.data.shape[0]-1,step=1,key="microscope_y"))
    current_site=_pixel_description(frame,arr,px,py)
    raw_reading=float(frame.data[py,px])
    st.markdown(f"**选中坐标**　`(x={px}, y={py})`　·　CFA：`{frame.pattern[(py%2)*2+(px%2)]}`　·　原始 RAW `{raw_reading:.7g} DN`　·　当前值：{current_site}")

    current_preview=_stage_preview(frame,stage_name,arr,cfg)
    if stage_idx==0:
        left,right=st.columns([1,1])
        left.markdown("**显微镜外：光线怎样变成 RAW？**")
        left.write("镜头把场景光聚到传感器；光电二极管积累电荷，读出电路与 ADC 得到 DN。Bayer 滤镜让每个像素只测一种颜色。物理采集发生在本实验开始之前，这里从相机已经解码的 RAW 读数进入。")
        left.markdown("**镜头 → 光子 → 光电荷 → ADC → RAW**")
        right.image(current_preview,caption="RAW 输入 · 按 CFA 着色的显示预览",clamp=True,width="stretch")
    else:
        previous_name=stage_order[stage_idx-1]
        previous=stages[previous_name]
        left,right=st.columns(2)
        left.image(_stage_preview(frame,previous_name,previous,cfg),
                   caption=f"输入：{STAGE_SHORT[previous_name]}",clamp=True,width="stretch")
        right.image(current_preview,caption=f"输出：{STAGE_SHORT[stage_name]}",clamp=True,width="stretch")
        st.markdown(f"**同一像素的前后读数**　`{STAGE_SHORT[previous_name]}`：{_pixel_description(frame,previous,px,py)}　→　`{STAGE_SHORT[stage_name]}`：{current_site}")

    zoom_col,stats_col=st.columns([1,2],vertical_alignment="top")
    zoom_col.image(_zoom_pixel(current_preview,px,py),caption="选中像素 · 7×7 邻域 · 最近邻放大 20×",clamp=True,width="stretch")
    flat=arr.reshape(-1)
    stats_col.dataframe(pd.DataFrame({"当前阶段数值":[str(arr.shape),str(arr.dtype),f"{flat.min():.7g}",f"{flat.max():.7g}",f"{flat.mean():.7g}",f"{100*np.mean(flat<0):.3f}%",f"{100*np.mean(flat>1):.3f}%"]},index=["数组形状","数据类型","最小值","最大值","平均值","小于 0 的比例","大于 1 的比例"]),width="stretch")
    hist,edges=np.histogram(flat,bins=96,range=(float(flat.min()),float(flat.max()) if flat.max()>flat.min() else float(flat.min())+1))
    stats_col.bar_chart(pd.DataFrame({"像素数":hist},index=(edges[:-1]+edges[1:])/2),height=210)
    st.caption("浮点管线保留负值和超白值；预览才会裁剪到屏幕范围。CCM 后不能提前截断，否则会丢失信息并影响算法评分。")

with tabs[3]:
    original = kind == "RGB 图像重新采样"
    iq_options = (["original"] if original else []) + options

    def iq_label(method):
        return "上传原图 · sRGB" if method == "original" else label(method)

    st.subheader("画质评测 · Image Quality Lab")
    selected = st.multiselect("画质评测算法（可单选或多选）", iq_options, label_visibility="collapsed",
                              placeholder="选择要对比的算法",
                              default=(["original"] if original else []) + methods,
                              format_func=iq_label, key=f"iq_methods_{original}")
    if selected:
        iq_results = dict(results)
        if original:
            rgb = frame.reference
            iq_results["original"] = {"linear_rgb":rgb, "display":render(rgb,PipelineConfig())}

        def iq_result(method):
            if method not in iq_results:
                iq_results.update(run_comparison(frame,cfg,(method,),stamp))
            return iq_results[method]

        laboratory({m:iq_result(m) for m in selected},iq_options,iq_result,truth,iq_label,(rx,ry),
                   source_id,asdict(cfg),meta["sensor"]["rows"] if kind==SIM_KIND else full_h if content is not None else None,kind, pattern=frame.pattern, full=full, pipeline_cfg=cfg)
    else:
        st.info("请选择至少一种评测算法。其他页面的算法选择保持不变。")

with tabs[4]:
    st.subheader("质量与代价，同时看")
    st.caption("PSNR / SSIM：线性 RGB，data_range=1，剔除四周 8px，输出不预先截断。Chroma RMSE：R−G/B−G 相对真值的误差。")
    if truth is None:
        st.info("没有匹配真值：真实 RAW、关闭 BLC、自定义线性化或黑电平偏移时，质量指标显示 N/A。")
    if min(frame.data.shape)<23:
        st.info("ROI 太小，剔除 8px 边界后无法计算 7×7 SSIM；质量指标显示 N/A。")
    rows=[]
    for m in methods:
        rows.append({"算法":label(m),"PSNR / dB":scores[m]["psnr_db"],"SSIM":scores[m]["ssim"],
                     "Chroma RMSE ↓":scores[m]["chroma_rmse"],"本次去马赛克 / ms":results[m]["timing"]["demosaic_ms"],
                     "整条管线 / ms":results[m]["timing"]["total_ms"]})
    st.dataframe(pd.DataFrame(rows),hide_index=True,width="stretch")
    if st.button("运行耗时基准 · 预热 1 次 / 重复 3 次",type="primary"):
        with st.spinner("测量中；不包含导入、权重载入和首次 CUDA 初始化…"):
            raw,_=prepare(frame,cfg)
            measurements={m:benchmark(raw,frame.pattern,m) for m in methods}
        st.session_state["benchmark"]={"signature":(kind,scene,size,noise,stamp,frame.data.shape,tuple(methods),rx,ry,repr(cfg),hash(content) if content else None),"values":measurements}
    sig=(kind,scene,size,noise,stamp,frame.data.shape,tuple(methods),rx,ry,repr(cfg),hash(content) if content else None)
    bench=st.session_state.get("benchmark",{})
    if bench.get("signature")==sig:
        st.dataframe(pd.DataFrame([{"算法":label(m),**v} for m,v in bench["values"].items()]),hide_index=True,width="stretch")
        st.bar_chart(pd.DataFrame({"median ms":{label(m):v["median_ms"] for m,v in bench["values"].items()}}))
    st.caption("传统算法：NumPy/SciPy、Colour Demosaicing 或 OpenCV，均为 CPU；CNN：PyTorch，优先 CUDA，包含打包、分块与传输。OpenCV 耗时包含整数编码与恢复。跨设备耗时不代表纯算法复杂度。")

with tabs[5]:
    st.subheader("让实验可以复现")
    export_sig=(kind,scene,size,noise,stamp,frame.data.shape,tuple(methods),rx,ry,repr(cfg),ccm_text if custom else None,hash(content) if content else None)
    if st.button("打包当前实验"):
        manifest={"pattern":frame.pattern,"metadata":frame.metadata,"config":asdict(cfg),
                  "ccm":frame.ccm.tolist(),"black":list(map(float,frame.black)),"white":list(map(float,frame.white)),
                  "wb":list(map(float,frame.wb)),"metrics":scores,"timing":{m:r["timing"] for m,r in results.items()},
                  "metric_domain":"linear RGB, range=1, 8px border excluded; no clipping", "cnn":info,
                  "algorithms":{m:algorithm_info(m) for m in methods}}
        st.session_state["export"]={"signature":export_sig,"data":experiment_zip(frame,results,manifest)}
    if st.session_state.get("export",{}).get("signature")==export_sig:
        st.download_button("下载实验 ZIP",st.session_state["export"]["data"],"mini-isp-experiment.zip","application/zip")
    st.caption("PNG：8-bit 显示图；TIFF：0–1 截断的 16-bit 线性 RGB；NPY：保留负值、超白值的 float32。ZIP 包含 Bayer 输入和配置。")
    st.markdown("""**阅读与实现依据**

- [MHC 原始论文 · Microsoft Research (2004)](https://www.microsoft.com/en-us/research/publication/high-quality-linear-interpolation-for-demosaicing-of-bayer-patterned-color-images/)
- [MHC 分析 · IPOL (2011)](https://www.ipol.im/pub/art/2011/g_mhcd/)
- [AHD · Hirakawa & Parks (2005)](https://doi.org/10.1109/TIP.2004.838691)
- [Deep Joint Demosaicking and Denoising · Gharbi et al. (2016)](https://groups.csail.mit.edu/graphics/demosaicnet/)
- [RawTherapee 算法文档：AMaZE / RCD / DCB / LMMSE / IGV](https://rawpedia.rawtherapee.com/Demosaicing)

本项目 CNN 是独立的小型 U-Net 演示，不是 Gharbi 论文网络的复现。更多算法比较与限制见 `docs/algorithms.md`。
""")
