"""Development probe. Outputs are isolated from historical reports."""
import os
os.environ["OMP_NUM_THREADS"] = "4"
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter
from mini_isp.algorithms import mosaic, validate
from mini_isp.bayer_gate import bayer_gate
from mini_isp.v41 import adjust, noise_floor
from study_v41 import cases
from study_text import measure
OUT=Path("docs/v42-development")

def components(raw, pattern, base, sigma):
    raw,mask=validate(raw,pattern)
    def blur(x): return uniform_filter(x,(5,5,1),mode="mirror")
    n=blur(mask.astype(np.float32))
    mu=blur(raw[...,None]*mask)/n
    var=np.maximum(0,blur(raw[...,None]**2*mask)/n-mu**2)
    tex=np.maximum(0,var-sigma**2*(1-1/(25*n)))
    gain=sigma**2/(sigma**2+tex.mean(-1,keepdims=True)+1e-10)
    gain*=np.minimum(1,4*gain)
    # Leave-one prediction uses measured same-color neighbors and excludes self.
    loo=(mu*n*25-raw[...,None]*mask)/np.maximum(n*25-mask,1)
    residual=((raw[...,None]-loo)*mask).sum(-1,keepdims=True)
    return mask,mu,gain,residual

def run():
    OUT.mkdir(exist_ok=True)
    rng=np.random.default_rng(143)
    rows=[]; phases=[]
    for name,rgb,sigma in list(cases())[:10]:
        for pattern in ("RGGB","BGGR","GRBG","GBRG"):
            x=mosaic(rgb,pattern)+rng.normal(0,sigma,rgb.shape[:2])
            raw=(np.rint(np.clip(x,0,1)*15871)/15871).astype(np.float32)
            base=bayer_gate(raw,pattern); est=noise_floor(raw)
            outs={"V4":base,"V4.1":adjust(raw,pattern,base,est)}
            mask,mu,gain,res=components(raw,pattern,base,est)
            for a in (0.45,0.75,1.):
                for k in (0.,0.25,0.5,0.75,1.):
                    outs[f"a{a}_k{k}"]=np.where(mask,raw[...,None],base+a*gain*(mu+k*res-base))
            for a in (0.75,1.):
                for kg in (0.25,0.5,0.75):
                    for kr in (0.,0.25,0.5):
                        k=np.where(mask[...,1:2],kg,kr)
                        outs[f"site_a{a}_g{kg}_r{kr}"]=np.where(mask,raw[...,None],base+a*gain*(mu+k*res-base))
            # Smooth color differences of the existing estimate, then anchor on RAW.
            for width in (3,5,7):
                chroma=base-base.mean(-1,keepdims=True)
                smooth=uniform_filter(chroma,(width,width,1),mode="mirror")
                candidate=raw[...,None]+smooth-(smooth*mask).sum(-1,keepdims=True)
                for a in (0.45,0.75,1.):
                    outs[f"diff_w{width}_a{a}"]=np.where(mask,raw[...,None],base+a*gain*(candidate-base))
            for width in (3,5,7):
                prior=uniform_filter(base,(width,width,1),mode="mirror")
                # Solve a quadratic RGB + color-difference loss with one fixed channel.
                for lam in (0.25,0.5,1.,2.):
                    Q=np.eye(3)+lam*np.array([[1,-1,0],[-1,2,-1],[0,-1,1]])
                    rhs=mu+lam*np.einsum("ij,hwj->hwi",Q-np.eye(3),prior)/lam
                    cand=np.zeros_like(base)
                    for c in range(3):
                        j=[v for v in range(3) if v!=c]
                        sol=np.einsum("ij,hwj->hwi",np.linalg.inv(Q[np.ix_(j,j)]),rhs[...,j]-raw[...,None]*Q[j,c])
                        p=np.zeros_like(base); p[...,c]=raw; p[...,j]=sol
                        cand=np.where(mask[...,c:c+1],p,cand)
                    for a in (0.75,1.):
                        outs[f"quad_w{width}_l{lam}_a{a}"]=np.where(mask,raw[...,None],base+a*gain*(cand-base))
            for method,out in outs.items():
                rows.append(dict(scene=name,noise=sigma,pattern=pattern,method=method,estimated_sigma=est,**dict(zip(("mse","psnr","chroma","gray_rmse"),measure((out-rgb)[12:-12,12:-12].reshape(-1,3))))))
            if sigma:
                for phase in range(4):
                    region=np.zeros(raw.shape,bool); region[12+phase//2:-12:2,12+phase%2:-12:2]=True
                    for m in ("V4","V4.1","a1.0_k0.5","a1.0_k0.75"):
                        e=(outs[m]-rgb)[region].astype(float)
                        phases.append(dict(scene=name,pattern=pattern,site=phase,channel=pattern[phase],method=m,er2=np.mean(e[:,0]**2),eg2=np.mean(e[:,1]**2),eb2=np.mean(e[:,2]**2),erg=np.mean(e[:,0]*e[:,1]),ebg=np.mean(e[:,2]*e[:,1]),chroma=measure(e)[2]))
        print(name,sigma,flush=True)
    df=pd.DataFrame(rows); df.to_csv(OUT/"probe.csv",index=False)
    pd.DataFrame(phases).to_csv(OUT/"phase_residuals.csv",index=False)
    print(df[df.noise>0].groupby("method")[["psnr","chroma"]].mean().to_string(),flush=True)
if __name__=="__main__": run()
