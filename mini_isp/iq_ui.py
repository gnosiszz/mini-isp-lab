"""Streamlit controls for the shared linear RGB analysis region."""
import json
from html import escape
import altair as alt

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import streamlit as st

from . import iq


def plot_response(curves, freq, unit, options, label):
    palette = ["#51dfc0", "#83abff", "#ffbc70", "#d29cff", "#f7849c",
               "#76d5ff", "#d6e47e", "#f59864", "#c7d5e7", "#ffa9df"]
    colors = {label(m): palette[i % len(palette)] for i, m in enumerate(options)}
    key = st.radio("响应曲线", ["MTF", "ESF", "LSF"], horizontal=True,
                   format_func={"MTF":"MTF · 调制传递", "ESF":"ESF · 边缘扩散",
                                "LSF":"LSF · 线扩散"}.get, label_visibility="collapsed")
    x, title = (freq, f"空间频率 ({unit})") if key == "MTF" else (iq.DIST, "法向距离 (px)")
    data = pd.DataFrame({name: values[key] for name, values in curves.items()}, index=x)
    data = data.rename_axis("position").reset_index().melt(id_vars="position", var_name="method", value_name="response")
    chart = alt.Chart(data).mark_line(strokeWidth=2.3).encode(
        x=alt.X("position:Q", title=title, scale=alt.Scale(nice=False)),
        y=alt.Y("response:Q", title=key),
        color=alt.Color("method:N", legend=None, scale=alt.Scale(
            domain=list(curves), range=[colors[m] for m in curves])),
        tooltip=[alt.Tooltip("method:N", title="算法"), alt.Tooltip("position:Q", title=title, format=".4f"),
                 alt.Tooltip("response:Q", title=key, format=".4f")])
    chart = chart.properties(height=255, background="transparent").configure_view(stroke=None).configure_axis(
        gridColor="#293746", domainColor="#45566a", labelColor="#b9cadc", titleColor="#d5e2ee",
        labelFontSize=11, titleFontSize=12, titlePadding=10)
    st.altair_chart(chart, use_container_width=True, theme=None)
    legend = "".join(f'<span><i style="background:{colors[m]}"></i>{escape(m)}</span>' for m in curves)
    st.markdown(f'<div class="iq-key">{legend}</div>', unsafe_allow_html=True)


@st.cache_data(max_entries=12)
def find_edge(image, size):
    return iq.locate(image, size)


def heat(values):
    t = np.clip(values, 0, 1)
    return np.stack([np.minimum(2*t, 1), np.maximum(2*t-1, 0), 1.6*t*(1-t)], -1)


def laboratory(results, options, get_result, truth, label, origin, source, config, picture_height=None, kind=None):
    mode = st.radio("评测项目", ["斜边 SFR", "色度热力图", "平场噪声谱"], horizontal=True,
                    label_visibility="collapsed")
    first = next(iter(results))
    base = iq.luma(results[first]["linear_rgb"])
    h, w = base.shape
    if min(h, w) < 48:
        st.info("请使用至少 48 × 48 像素的图像。")
        return
    edge = mode == "斜边 SFR"
    noise = mode == "平场噪声谱"
    unit = "cy/px"
    if "original" in results:
        st.caption("上传原图按 8 位 sRGB 解码，不应用 ISP 参数。其他项为重新采样后的重建结果。")
    if edge and picture_height:
        unit = st.radio("空间频率单位", ["LW/PH", "cy/px"], horizontal=True)
        st.caption(f"完整画面高度 {picture_height} px（文件存储方向） · LW/PH = 2 × cy/px × {picture_height}。"
                   "测量框只决定采样位置。请选择清晰、平直的斜边，结果仅代表该位置和方向。")
    left, right = st.columns([1, 2])
    with left:
        method = st.selectbox("预览算法", options, index=options.index(first), format_func=label,
                              key="iq_preview", help="只切换总览和绿框细节，不改变测量位置、表格或曲线。")
        if noise:
            st.info("手动选择均匀灰块。单帧频谱包含纹理与固定图样，无法分离时域噪声。")
        sizes = [n for n in (48, 64, 96, 128, 256) if n <= min(h, w)]
        n = st.selectbox("测量框边长 / px", sizes, index=min(1, len(sizes)-1))
        auto = edge and st.checkbox("自动寻找斜边", True)
        point = find_edge(base, n) if auto else None
        if auto and point is None:
            st.warning("未找到可靠斜边。可缩小测量框、手动调整，或切换到合成测试图的斜边场景。")
        if point:
            x, y = point
        else:
            a, b = st.columns(2)
            x = a.number_input("局部 X", 0, w-n, (w-n)//2)
            y = b.number_input("局部 Y", 0, h-n, (h-n)//2)
        roi = np.s_[y:y+n, x:x+n]
        preview = Image.fromarray((get_result(method)["display"].clip(0, 1)*255).round().astype("uint8"))
        detail = preview.crop((x, y, x+n, y+n))
        ImageDraw.Draw(preview).rectangle((x, y, x+n-1, y+n-1), outline="#00ffad", width=2)
        st.image(preview, caption=f"原图坐标 ({origin[0]+x}, {origin[1]+y}) · {n} × {n} px")
        zoom = max(1, 320//n)
        st.image(detail.resize((n*zoom, n*zoom), Image.Resampling.NEAREST),
                 width="stretch", caption=f"{label(method)} · 绿框细节 · {n} × {n} px")
    with right:
        rows, curves, maps = [], {}, []
        report = dict(source=source, source_kind=kind, picture_height_px=picture_height,
                      config=config, mode=mode, x=origin[0]+x, y=origin[1]+y,
                      size=n, anchor=first, metrics=rows, curves=curves)
        if edge:
            try:
                geometry, angle, transposed, _ = iq.fit_edge(base[roi])
            except ValueError as exc:
                st.info(f"{exc}。请选择两侧平坦、横跨整个测量框的黑白斜边。")
                return
            axis = "水平" if transposed else "竖直"
            freq = iq.FREQ
            if picture_height:
                report["frequency_lw_ph"] = (2*picture_height*iq.FREQ).tolist()
                if unit == "LW/PH":
                    freq = 2*picture_height*iq.FREQ
            st.caption(f"{label(first)} 定位　/　{axis}偏角 {abs(angle):.2f}°　/　4× 超采样　/　Nyquist {freq[-1]:g} {unit}")
            report.update(axis=axis, angle_deg=angle, distance_px=iq.DIST.tolist(),
                          frequency_cy_px=iq.FREQ.tolist())
        elif not noise:
            st.caption("与真值的色差通道误差，可定位伪色。" if truth is not None else
                       "无配对真值，仅显示色度强度。物体本色也会产生响应，不能直接判定伪色。")
            scale = st.slider("热图白点 · 线性幅值", .01, 1., .15)
            st.caption("黑 → 红 → 黄表示从零到白点。各算法共用色标，统计保留原始数值。")
        for method, result in results.items():
            name = label(method)
            rgb = result["linear_rgb"][roi]
            if edge:
                try:
                    stats, lines = iq.measure(iq.luma(rgb), geometry, picture_height)
                except ValueError as exc:
                    st.warning(f"{name} · {exc}")
                    continue
                curves[name] = {key: v.tolist() for key, v in zip(("ESF", "LSF", "MTF"), lines)}
            elif noise:
                sigma, power = iq.power_spectrum(iq.luma(rgb))
                stats = {"去趋势标准差": sigma, "平均功率": power.mean()}
                maps.append(heat((10*np.log10(power+1e-14)+90)/90))
            else:
                reference = None if truth is None else truth[roi]
                values = iq.chroma(rgb, rgb if method == "original" and truth is not None else reference)
                stats = {"RMS": np.sqrt(np.mean(values**2)), "P95": np.percentile(values, 95)}
                maps.append(heat(values/scale))
            rows.append({"算法": name, **stats})
        if not rows:
            return
        table = pd.DataFrame(rows)
        if edge and picture_height:
            table = table[["算法", f"MTF50 ({unit})", f"MTF10 ({unit})", "MTF @ 0.5", "过冲 %", "下冲 %"]]
            if unit == "LW/PH":
                table = table.rename(columns={"MTF @ 0.5":"MTF @ Nyquist"})
        if edge:
            plot_response(curves, freq, unit, options, label)
        st.dataframe(table.round(4 if edge else 6).fillna("未达到"), hide_index=True)
        if edge:
            st.caption("MTF50 / 10 取首次下降至 50% / 10% 的频率。未达到表示截至奈奎斯特频率仍高于阈值。实拍包含镜头、标靶和处理链影响，仅作实验估计。")
        else:
            if noise:
                st.caption("去平面趋势 + Hann 窗 · 中心为零频，横纵轴覆盖 −0.5 至接近 0.5 cy/px，黑到黄为 −90 至 0 dB（单位功率为 0 dB）。")
            for i, value in enumerate(maps):
                if i % 3 == 0:
                    cols = st.columns(3)
                cols[i % 3].image(value, caption=rows[i]["算法"], clamp=True, width="stretch")
        st.download_button("下载本次评测 JSON", json.dumps(report, ensure_ascii=False, default=float,
                           allow_nan=False, indent=2), "image-quality.json", "application/json")
