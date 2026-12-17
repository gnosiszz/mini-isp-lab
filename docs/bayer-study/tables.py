from pathlib import Path
import pandas as pd

root = Path(__file__).resolve().parent
d = pd.read_csv(root/"scores.csv")
b = pd.read_csv(root/"blur.csv")
assert len(d)==(24+8*(3*3*2+3))*16 and len(b)==96
for frame in (d,b):
    assert frame.groupby([c for c in ("scene","condition","sigma","method") if c in frame]).phase.nunique().eq(4).all()
    assert frame[["psnr","chroma"]].notna().all().all()

lines = ["# 分项对照", "", "列从左到右依次为 V3、仅加灰度保护、再加双色覆盖率、全部启用。",""]
def table(title, data):
    lines.extend(["## "+title,"","| 条件 | "+" | ".join(data.columns)+" |","|---|"+"---:|"*len(data.columns)])
    for k,r in data.iterrows():
        lines.append(f"| {k} | "+" | ".join(f"{v:.5f}" for v in r)+" |")
    lines.append("")

def group(title, df, keys, metric):
    data=df.groupby([*keys,"method"])[metric].mean().unstack()
    table(title, data[[m for m in ("v3","alias_only","with_ink","v4") if m in data]])

for metric in ("psnr","chroma"):
    group(metric, d[~d.condition.str.contains("/")], ["scene"], metric)
group("模糊文字 PSNR（颜色，噪声）", b, ["scene","sigma"], "psnr")
group("细线色差 RMSE（宽度 px / 角度）",d[d.scene=="lines"],["condition"],"chroma")
for scene in ("gray","color","opponent"):
    f = d[d.scene==scene].copy()
    f["freq"] = f.condition.str.split("/").str[0]
    group(scene+" 色差 RMSE（频率，噪声）",f,["freq","sigma"],"chroma")
    if scene!="gray":
        group(scene+" 无噪色差增益（频率 / 角度）",f[f.sigma==0],["condition"],"gain")
(root/"tables.md").write_text("\n".join(lines),encoding="utf8")
