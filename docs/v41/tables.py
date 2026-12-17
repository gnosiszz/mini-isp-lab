from pathlib import Path
import pandas as pd

root = Path(__file__).resolve().parent
d = pd.read_csv(root/"results.csv")
assert len(d)==30*4*12 and d.groupby(["scene","noise","method"]).pattern.nunique().eq(4).all()
assert d.drop(columns='ms').notna().all().all()
lines = ["# 四相位平均结果", "", "LR 前缀表示 LibRaw，其余为项目内实现或适配器。每项四相位等权。", ""]
names = ["rocket","retina","stereo_motorcycle","immunohistochemistry","hubble_deep_field"]
for title, sel in [("五张彩色图，未加噪",d.scene.isin(names)&(d.noise==0)),
                   ("同组加噪 σ=0.01",d.scene.isin(names)&(d.noise==.01)),
                   ("额外检查",d.scene.str.startswith("new_")),
                   ("所有场景",d.noise>=0)]:
    for metric in (["psnr","chroma","clipped_psnr","ms"] if title=="所有场景" else ["psnr","chroma"]):
        t = d[sel].pivot_table(index=["scene","noise"],columns="method",values=metric)
        t = t[["V4","V4.1"]+[c for c in t if not c.startswith("V")]]
        if title!="所有场景":
            t.loc[("Mean","-"),:] = t.mean()
            if metric=="psnr":
                print(title,t.round(3).to_string() if title=="额外检查" else t.tail(1).round(3).to_string())
        lines.extend(["## "+title+" · "+metric,"","| 场景 | σ | "+" | ".join(t.columns)+" |","|---|---:|"+"---:|"*len(t.columns)])
        for (name,sigma),row in t.iterrows():
            lines.append(f"| {name} | {sigma} | "+" | ".join(f"{x:.5f}" for x in row)+" |")
        lines.append("")
(root/"tables.md").write_text("\n".join(lines),encoding="utf8")
