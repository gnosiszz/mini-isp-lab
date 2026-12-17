"""Create paired summary tables without changing the gate parameters."""
from pathlib import Path
import pandas as pd


def write():
    out = Path(__file__).resolve().parent
    d = pd.read_csv(out/"scores.csv")
    t = pd.read_csv(out/"sweep.csv")
    assert len(d)==576 and len(t)==720
    assert d.groupby(["scene","px","method"]).phase.nunique().eq(4).all()
    assert t.groupby(["freq","angle_rad","mode","sigma","method"]).phase.nunique().eq(4).all()
    lines = ["# 实验数据汇总", ""]
    def table(title, frame):
        lines.extend(["## "+title,"", "| 条件 | "+" | ".join(frame.columns)+" |",
                      "|---|"+"---:|"*len(frame.columns)])
        for k,r in frame.iterrows():
            lines.append(f"| {k} | "+" | ".join(f"{x:.4f}" for x in r)+" |")
        lines.append("")
    for metric in ["psnr","chroma"]:
        table(metric+" · 文字按笔画，其他按全图去边",d.pivot_table(index="scene",columns="method",values=metric))
    text = d[d.px>0]
    table("文字 PSNR · px",text.pivot_table(index="px",columns="method",values="psnr"))
    p = text.groupby(["method","scene","px"]).psnr
    table("相位对照 · dB",pd.DataFrame(dict(平均=text.groupby("method").psnr.mean(),
        最差相位均值=p.min().groupby(level=0).mean(),
        平均极差=(p.max()-p.min()).groupby(level=0).mean())))
    for mode,metric in [("gray","chroma"),("color","gain"),("color","chroma")]:
        for sigma,grp in t[t["mode"]==mode].groupby("sigma"):
            table(f"{mode} · {metric} · σ={sigma} · cy/px",grp.pivot_table(index="freq",columns="method",values=metric))
    (out/"tables.md").write_text("\n".join(lines),encoding="utf8")


if __name__=="__main__":
    write()
