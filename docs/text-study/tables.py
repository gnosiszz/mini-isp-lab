"""Refresh numeric appendix after study_text.py."""
from pathlib import Path
import pandas as pd

root = Path(__file__).resolve().parent
d = pd.read_csv(root/"text.csv")
h = pd.read_csv(root/"holdout.csv")
assert len(d)==720 and len(h)==396 and not d.isna().any().any()
tables = []


def table(title, frame):
    tables.append("## "+title+"\n")
    tables.append("| "+str(frame.index.name)+" | "+" | ".join(map(str, frame.columns))+" |")
    tables.append("|---|"+"---:|"*len(frame.columns))
    for key, row in frame.iterrows():
        tables.append(f"| {key} | "+" | ".join(f"{x:.3f}" for x in row)+" |")
    tables.append("")


size = d.pivot_table(index="method", columns="px", values="psnr")
size["平均"] = size.mean(axis=1)
table("字号与笔画 PSNR（dB）", size.sort_values("平均", ascending=False))
table("相对误差（%，越小越好）", 100*d.pivot_table(index="method", columns="px", values="relative_error"))
phase = d.pivot_table(index="method", columns="phase", values="psnr")
ranges = d.groupby(["method", "px", "ink"]).psnr.agg(lambda x: x.max()-x.min())
phase["平均极差"] = ranges.groupby(level=0).mean()
phase["最大极差"] = ranges.groupby(level=0).max()
table("相位均值与同字号同极性相位极差（dB）", phase)
table("分字号相位极差（dB，黑白两次平均）", ranges.groupby(level=[0,1]).mean().unstack())
table("黑白字 PSNR（dB）", d.pivot_table(index="method",columns="ink",values="psnr"))
table("色差和通道均值误差", d.groupby("method")[["chroma","gray_rmse"]].mean())
table("留出场景全图去边 PSNR（dB）", h.pivot_table(index="scene",columns="method",values="psnr"))
(root/"tables.md").write_text("# 数值附录\n\n"+"\n".join(tables),encoding="utf8")
