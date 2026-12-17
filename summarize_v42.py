"""Regenerate analysis tables from the frozen V4.2 results."""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
OUT=Path("docs/v42")

def run():
    d=pd.read_csv(OUT/"results.csv")
    assert len(d)==2576, len(d)
    keys=["split","scene","noise_model","seed","pattern","method"]
    assert not d.duplicated(keys).any()
    assert np.isfinite(d[["mse","psnr","chroma"]]).all().all()
    p=d.pivot(index=keys[:-1],columns="method",values=["psnr","chroma"])
    delta=pd.DataFrame({"psnr_gain":p.psnr["V4.2-auto"]-p.psnr.V4,"chroma_change":p.chroma["V4.2-auto"]-p.chroma.V4,"psnr_vs_v41":p.psnr["V4.2-auto"]-p.psnr["V4.1-auto"],"chroma_vs_v41":p.chroma["V4.2-auto"]-p.chroma["V4.1-auto"]})
    delta.to_csv(OUT/"paired.csv")
    delta.sort_values("chroma_change",ascending=False).head(20).to_csv(OUT/"worst_chroma.csv")
    delta.sort_values("psnr_gain").head(20).to_csv(OUT/"worst_psnr.csv")
    per_scene=d.groupby(["split","scene","noise_model","method"])[["psnr","chroma"]].mean()
    per_scene.to_csv(OUT/"per_scene.csv")
    per_seed=d.groupby(["split","noise_model","seed","method"])[["psnr","chroma"]].mean()
    per_seed.to_csv(OUT/"per_seed.csv")
    counts=delta.groupby(["split","noise_model"]).agg(n=("psnr_gain","size"),psnr_improved=("psnr_gain",lambda a:int((a>1e-8).sum())),psnr_worse=("psnr_gain",lambda a:int((a< -1e-8).sum())),chroma_improved=("chroma_change",lambda a:int((a< -1e-10).sum())),chroma_worse=("chroma_change",lambda a:int((a>1e-10).sum())),both_improved=("psnr_gain",lambda a:0))
    for key,group in delta.groupby(["split","noise_model"]):
        counts.loc[key,"both_improved"]=int(((group.psnr_gain>1e-8)&(group.chroma_change< -1e-10)).sum())
    counts.to_csv(OUT/"failure_counts.csv")
    estimation=d[d.method=="V4.2-auto"].groupby(["split","noise_model"]).estimated_sigma.agg(total="size",enabled=lambda a:int((a>0).sum()))
    estimation.to_csv(OUT/"estimation.csv")
    old=["mini_isp/bayer_gate.py","mini_isp/v41.py","mini_isp/raw_gate.py","mini_isp/raw_gate.json","study_v41.py"]
    hashes={name:hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in old}
    (OUT/"baseline_hashes.json").write_text(json.dumps(hashes,indent=2),encoding="utf8")
    summaries=d.groupby(["split","noise_model","method"])[["psnr","chroma"]].mean()
    text=["# V4.2 实验数据表","","每幅、每相位、每种子先评分，再等权平均。PSNR 峰值 1，去边 12 px。",""]
    for (split,noise),frame in summaries.groupby(level=[0,1]):
        text.extend(["## "+split+" / "+noise,"","| 方法 | PSNR ↑ | 色差 RMSE ↓ |","|---|---:|---:|"])
        for (_,_,method),row in frame.iterrows(): text.append(f"| {method} | {row.psnr:.5f} | {row.chroma:.7f} |")
        text.append("")
    text.extend(["## 逐场景结果","","| 集合 | 场景 | 噪声 | 方法 | PSNR | 色差 |","|---|---|---|---|---:|---:|"])
    for (split,scene,noise,method),row in per_scene.iterrows():
        if method in ("V4","V4.1-auto","V4.2-auto","V4.2-known"):
            text.append(f"| {split} | {scene} | {noise} | {method} | {row.psnr:.5f} | {row.chroma:.7f} |")
    (OUT/"tables.md").write_text(chr(10).join(text)+chr(10),encoding="utf8")
    print(counts.to_string()); print(estimation.to_string()); print(delta.sort_values("chroma_change",ascending=False).head(8).to_string())

if __name__=="__main__": run()
