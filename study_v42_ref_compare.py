"""Evaluate the two compiled independent references on frozen V4.2 inputs."""
import pandas as pd
import numpy as np
from mini_isp.algorithms import PATTERNS, mosaic
from study_v42 import OUT, SEEDS, scenes, noise_input, stats, sheet
from study_v42_reference import reference
from mini_isp.bayer_gate import bayer_gate
from mini_isp.v42 import adjust
from mini_isp.v41 import noise_floor

def run():
    rows=[]
    for split,name,rgb in scenes():
        if split=="stress": continue
        for model in ("clean","gaussian","shot_read_wb"):
            for seed in ((143,) if model=="clean" else SEEDS):
                for pattern in PATTERNS:
                    raw,_=noise_input(rgb,pattern,model,seed)
                    outputs={}
                    for method in ("RCD","AMaZE"):
                        out=reference(raw,pattern,method); np.testing.assert_array_equal(mosaic(out,pattern),raw)
                        rows.append(dict(split=split,scene=name,noise_model=model,seed=seed,pattern=pattern,method=method,**stats(out,rgb)))
                        outputs[method]=out
                    if name=="hubble_deep_field" and model=="clean" and seed==143 and pattern=="RGGB":
                        base=bayer_gate(raw,pattern)
                        sheet("hubble_references",rgb,{"V4":base,"V4.2":adjust(raw,pattern,base,noise_floor(raw)),**outputs})
        print(name,flush=True)
    df=pd.DataFrame(rows); assert len(df)==448
    df.to_csv(OUT/"references_multiseed.csv",index=False)
    summary=df.groupby(["split","noise_model","method"])[["psnr","chroma"]].mean()
    summary.to_csv(OUT/"references_summary.csv")
    print(summary.to_string())
if __name__=="__main__": run()
