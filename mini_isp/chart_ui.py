"""Native SFR report views; absent samples remain blank."""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import subprocess
from . import chart, green_sfr


def panel(full, cfg, raw, images, origin, source, pitch):
    h,w = full.data.shape
    scope = st.radio('检测范围', ['全画面 RAW','当前区域 RAW + 重建 G'],horizontal=True)
    whole = scope=='全画面 RAW'
    extra = {} if whole else {'G · '+k:v for k,v in images.items()}
    keys = list(chart.CHANNELS)+list(extra)
    model = st.radio('ESF 重建', chart.MODELS, horizontal=True,
                     help='Linear 为原版线性分配，Kernel 为距离加权，LOESS 为局部线性回归。')
    compare = st.checkbox('同时调用本机 MTF Mapper 对照 RAW G')
    sig = (model, pitch, compare, source, full.pattern, h,w,repr(cfg),scope,tuple(keys),None if whole else (origin,raw.shape))
    st.caption('原生方块独立定位。G 为两组绿色合并，G1/G2 按 2×2 阵列行优先编号。'
               '频率统一按原图像距换算，单色子阵列不会再乘 2。')
    if st.button('检测并测量全部方块'):
        with st.spinner('定位方块、拟合边缘并检查每个通道的相位…'):
            src = chart.linear_frame(full,cfg) if whole else raw
            offset = (0,0) if whole else origin
            data = pd.DataFrame(chart.scan(src,full.pattern,offset,(h,w),extra,model=model,pitch=pitch))
            if compare and not data.empty:
                try:
                    coords, values = green_sfr.batch(src,full.pattern,{},offset)
                    ref = np.column_stack((np.arange(len(coords['x'])),coords['x'],coords['y'],values['RAW G']))
                    match = chart.pair_mapper(data[['x','y']].values,ref)
                    data['Mapper_G_lp_mm'] = match*1000/pitch
                    data['delta_G_lp_mm'] = (data.G-match)*1000/pitch
                except (OSError,ValueError,subprocess.SubprocessError) as exc:
                    st.warning(f'Mapper 对照失败，保留原生结果。{exc}')
            st.session_state['native_sfr'] = sig,data
    cached = st.session_state.get('native_sfr')
    if cached is None or cached[0]!=sig:
        return
    df = cached[1]
    if df.empty:
        st.warning('未找到可拟合的深色方块。请检查标靶、对比度和拍摄倍率。')
        return
    key = st.selectbox('热力图与曲线通道',keys)
    export = df.drop(columns=keys).copy()
    export['esf_model'] = model
    export['pitch_um'] = pitch
    export['pattern'] = full.pattern
    theta = np.deg2rad(df.angle_deg)
    for k in keys:
        export[k+'_cy_px'] = df[k]
        export[k+'_lp_mm'] = df[k]*1000/pitch
        boundary = .5/(np.cos(theta)+np.sin(theta)) if k=='G' else (.25 if k in chart.CHANNELS else .5)/np.cos(theta)
        export[k+'_boundary_lp_mm'] = boundary*1000/pitch
        for field in ('MTF10','MTF50P'):
            col = k+'_'+field+'_cy_px'
            if col in df:
                export[k+'_'+field+'_lp_mm'] = pd.to_numeric(df[col],errors='coerce')*1000/pitch
    if 'delta_G_lp_mm' in df:
        residual_map(df,w,h)
    st.download_button('下载全部通道与质量数据 CSV',export.to_csv(index=False).encode('utf-8-sig'),
                       'native-sfr.csv','text/csv',on_click='ignore')
    with st.expander('多频响应与过冲 · 通道中位数'):
        summary = []
        for k in keys:
            fields = ['lp_mm','MTF50P_lp_mm','MTF10_lp_mm','peak','overshoot_pct','undershoot_pct']
            fields += [f'MTF_at_{lp}' for lp in chart.FREQUENCIES]
            summary.append({'通道':k, **{field:export[k+'_'+field].median() for field in fields if k+'_'+field in export}})
        st.dataframe(pd.DataFrame(summary).rename(columns={'lp_mm':'MTF50_lp_mm'}).round(4),hide_index=True)
        st.caption('MTF50P 取峰值之后下降至峰值一半的频率。MTF_at 为指定 lp/mm 处的响应比，超出 0.5 cy/px 留空。各列分别统计有效值。')
    valid = df[df[key].notna()].copy()
    st.caption(f'拟合 {len(df)} 条 · {key} 有效 {len(valid)} 条。数值为预采样边缘响应；超过方向采样边界不代表可无混叠分辨。')
    st.caption('近 45° 易出现相位重复，结果仅供参考。phase / coverage：相位不足；samples：点数不足；plateau：平台异常；above_range：截至 0.5 cy/px 未下降到 50%。')
    rows = []
    for k in keys:
        row = {'通道':k, '有效':df[k].count()}
        for label,lo,hi in [('全部',0,46),('15°',12,18),('30°',27,33),('近45°',42,46)]:
            vals = export.loc[df.angle_deg.between(lo,hi), k+'_lp_mm']
            row[label+' P50'] = vals.median()
            if label=='全部':
                row['全部 P95'] = vals.quantile(.95)
        rows.append(row)
    st.dataframe(pd.DataFrame(rows).round(2),hide_index=True)
    st.caption('单位 lp/mm · 各通道独立统计有效边，非配对比较。角度区间分别为 12–18°、27–33°、42–45°。')
    if valid.empty:
        st.warning('本通道没有有效 MTF50，请查看 CSV 质量字段。')
        return
    valid['mtf'] = valid[key]*1000/pitch
    valid['boundary'] = export.loc[valid.index,key+'_boundary_lp_mm']
    st.subheader('全幅 MTF50 · 实测点热力图')
    plot = alt.Chart(alt.Data(values=valid[['x','y','mtf','angle_deg','boundary','direction']].round(3).to_dict('records'))).mark_square(size=46).encode(
        x=alt.X('x:Q',title='X / px',scale=alt.Scale(domain=[0,w],nice=False)),
        y=alt.Y('y:Q',title='Y / px',scale=alt.Scale(domain=[h,0],nice=False)),
        color=alt.Color('mtf:Q',title='lp/mm',scale=alt.Scale(scheme='viridis',zero=False)),
        tooltip=['x:Q','y:Q','mtf:Q','boundary:Q','angle_deg:Q','direction:N'])
    st.altair_chart(plot.properties(height=380),use_container_width=True)
    st.caption('空白表示无有效采样，不做外推。按空间频率方向（边法线）与画面半径的夹角分组：≤22.5° 径向，≥67.5° 切向。')
    st.subheader('径向与切向 · 分环中位数')
    rings = valid[valid.direction!='other'].copy()
    if rings.empty:
        st.info('没有可归类的径向或切向边。')
        return
    rings['方向'] = rings.direction.map({'radial':'径向','tangential':'切向'})
    step = np.hypot(w,h)/40
    rings['环'] = (rings.radius_px/step).astype(int)
    stats = rings.groupby(['方向','环'],as_index=False).agg(像高毫米=('radius_px','median'),MTF50=('mtf','median'),样本数=('mtf','size'))
    stats['像高毫米'] *= pitch/1000
    lines = alt.Chart(stats).mark_line(point=True).encode(x=alt.X('像高毫米:Q',title='距画面中心 / mm'),
        y=alt.Y('MTF50:Q',title='MTF50 / lp/mm'),color='方向:N',tooltip=['方向','像高毫米','MTF50','样本数'])
    st.altair_chart(lines,use_container_width=True)


def residual_map(df,w,h):
    paired = df.dropna(subset=['delta_G_lp_mm'])
    if paired.empty:
        st.info('无共同有效 RAW G 边。')
        return
    st.subheader('RAW G 逐边差值 · 原生减 Mapper')
    stats = []
    for name,lo,hi in [('全部',0,45),('15°',12,18),('30°',27,33),('近45°',42,45)]:
        d = paired.loc[paired.angle_deg.between(lo,hi),'delta_G_lp_mm']
        if len(d):
            stats.append({'角度':name,'配对数':len(d),'差值中位数':d.median(),'绝对差中位数':d.abs().median(),'绝对差 P95':d.abs().quantile(.95)})
    st.dataframe(pd.DataFrame(stats).round(2),hide_index=True)
    limit = max(.1,paired.delta_G_lp_mm.abs().max())
    fields = ['x','y','angle_deg','Mapper_G_lp_mm','delta_G_lp_mm']
    plot = alt.Chart(alt.Data(values=paired[fields].round(3).to_dict('records'))).mark_square(size=48).encode(
        x=alt.X('x:Q',scale=alt.Scale(domain=[0,w])),y=alt.Y('y:Q',scale=alt.Scale(domain=[h,0])),
        color=alt.Color('delta_G_lp_mm:Q',title='Δ lp/mm',scale=alt.Scale(domain=[-limit,limit],scheme='redblue',reverse=True)),
        tooltip=[f+':Q' for f in fields])
    st.altair_chart(plot.properties(height=350),use_container_width=True)
    st.caption('单位 lp/mm · 双向最近邻，边中心距离 < 3 px。红色表示原生读数较高。')
