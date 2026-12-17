"""Train V5 on local natural RGB images remosaiced into Bayer data."""
import argparse,json
from pathlib import Path
from time import perf_counter
import numpy as np,torch
from skimage import data
from mini_isp.algorithms import PATTERNS,mosaic
from mini_isp.neural_v5 import make_model,pack,DEFAULT_CHECKPOINT
TRAIN=("astronaut","coffee","chelsea","immunohistochemistry","rocket","stereo_motorcycle")
HOLDOUT=("retina","hubble_deep_field")
def linear8(a):
 x=np.asarray(a[...,:3],np.float32)/255;return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4).astype(np.float32)
def get(n):
 a=getattr(data,n)();return linear8(a[0] if isinstance(a,tuple) else a)
def crop(img,rng,size):
 h,w=img.shape[:2];y=int(rng.integers(h-size+1));x=int(rng.integers(w-size+1));q=img[y:y+size,x:x+size].copy()
 if rng.random()<.5:q=q[:,::-1]
 if rng.random()<.5:q=q[::-1]
 if rng.random()<.5:q=q.transpose(1,0,2)
 return np.ascontiguousarray(q)
def main():
 p=argparse.ArgumentParser();p.add_argument("--steps",type=int,default=600);p.add_argument("--batch",type=int,default=4);p.add_argument("--patch",type=int,default=64);p.add_argument("--seed",type=int,default=58421);p.add_argument("--output",type=Path,default=DEFAULT_CHECKPOINT);a=p.parse_args()
 if a.steps<1 or a.batch<1 or a.patch<32 or a.patch%2:p.error("steps/batch positive; patch even and >=32")
 torch.manual_seed(a.seed);torch.set_num_threads(min(8,torch.get_num_threads()));rng=np.random.default_rng(a.seed);images={n:get(n) for n in TRAIN};model=make_model();opt=torch.optim.Adam(model.parameters(),lr=3e-4);started=perf_counter();history=[]
 print("train",TRAIN,"heldout",HOLDOUT,"steps",a.steps,flush=True)
 for step in range(a.steps):
  xs=[];ys=[]
  for _ in range(a.batch):
   rgb=crop(images[TRAIN[int(rng.integers(len(TRAIN)))]],rng,a.patch);pat=PATTERNS[int(rng.integers(4))];raw=mosaic(rgb,pat);sigma=float(rng.uniform(0,.01))
   if sigma:raw=raw+rng.normal(0,sigma,raw.shape).astype(np.float32)
   xs.append(pack(raw,pat,sigma));ys.append(rgb.transpose(2,0,1))
  x=torch.from_numpy(np.stack(xs));truth=torch.from_numpy(np.stack(ys));pred=model(x);base=x[:,6:9];e=pred-truth
  loss=e.abs().mean()+.2*e.square().mean()+.04*(pred-base).abs().mean()
  opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
  if step%100==0 or step==a.steps-1:history.append({"step":step+1,"loss":float(loss.detach())});print(step+1,a.steps,"loss",history[-1]["loss"],flush=True)
 meta={"training":"V4/V4.2 guided neural demosaicking; natural image remosaic synthetic RAW","train_images":TRAIN,"heldout_images":HOLDOUT,"seed":a.seed,"steps":a.steps,"batch":a.batch,"patch":a.patch,"seconds":perf_counter()-started,"loss_history":history,"noise":"optional Gaussian sigma uniform [0,.01]","hard_cfa_preservation":True,"limitations":"No real camera RAW pairs, optical PSF, sensor-specific noise or lens metadata"}
 a.output.parent.mkdir(parents=True,exist_ok=True);torch.save({"architecture":"v5-natural-v1","model_config":{"width":32,"blocks":6},"state_dict":model.state_dict(),"metadata":meta},a.output);a.output.with_suffix(".json").write_text(json.dumps(meta,indent=2),encoding="utf8");print("saved",a.output,"seconds",meta["seconds"],flush=True)
if __name__=="__main__":main()
