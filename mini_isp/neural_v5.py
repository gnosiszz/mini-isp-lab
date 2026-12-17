"""Natural-image-trained experimental V4/V4.2 guided demosaicer."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from .algorithms import masks
from .bayer_gate import bayer_gate
from .v41 import noise_floor
from .v42 import adjust as adjust42
DEFAULT_CHECKPOINT=Path(__file__).resolve().parents[1]/"models"/"v5_natural.pt"
def make_model(width=32,blocks=6):
 import torch
 from torch import nn
 class Block(nn.Module):
  def __init__(self):
   super().__init__();self.net=nn.Sequential(nn.Conv2d(width,width,3,padding=1),nn.ReLU(inplace=True),nn.Conv2d(width,width,3,padding=1))
  def forward(self,x):return x+.2*self.net(x)
 class Net(nn.Module):
  def __init__(self):
   super().__init__();self.head=nn.Conv2d(9,width,3,padding=1);self.blocks=nn.Sequential(*[Block() for _ in range(blocks)]);self.out=nn.Conv2d(width,3,3,padding=1);nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
  def forward(self,x):
   base=x[:,6:9];mask=x[:,3:6];return base+self.out(self.blocks(self.head(x)))*(1-mask)
 return Net()
def pack(raw,pattern,sigma=None):
 raw=np.asarray(raw,np.float32)
 if raw.ndim!=2 or min(raw.shape)<8 or not np.isfinite(raw).all():raise ValueError("raw must be finite 2D Bayer")
 mask=masks(raw.shape,pattern).astype(np.float32);base=bayer_gate(raw,pattern);v42=adjust42(raw,pattern,base,noise_floor(raw) if sigma is None else sigma)
 # Inputs: CFA-sparse RAW RGB, CFA mask, V4 base. Residual target starts from V4.2.
 return np.concatenate((raw[...,None]*mask,mask,v42),axis=-1).transpose(2,0,1).copy()
@lru_cache(maxsize=2)
def _load(path,mtime):
 import torch
 p=torch.load(path,map_location="cpu",weights_only=True)
 if p.get("architecture")!="v5-natural-v1":raise ValueError("Unexpected V5 checkpoint")
 m=make_model(**p["model_config"]);m.load_state_dict(p["state_dict"],strict=True);m.eval();return m,p.get("metadata",{})
def checkpoint_info(path=None):
 p=Path(path or DEFAULT_CHECKPOINT)
 if not p.is_file():return {"available":False,"reason":"No V5 natural-image checkpoint"}
 try:
  m,meta=_load(str(p.resolve()),p.stat().st_mtime_ns);return {"available":True,"device":"cpu","parameters":sum(q.numel() for q in m.parameters()),**meta}
 except (ImportError,RuntimeError,ValueError,OSError,KeyError) as e:return {"available":False,"reason":str(e)}
def infer(raw,pattern="RGGB",sigma=None,checkpoint=None):
 import torch
 x=pack(raw,pattern,sigma);p=Path(checkpoint or DEFAULT_CHECKPOINT)
 if not p.is_file():raise ValueError("No V5 weights; run train_v5.py")
 model,_=_load(str(p.resolve()),p.stat().st_mtime_ns);h,w=np.asarray(raw).shape;out=np.empty((h,w,3),np.float32);tile,halo=256,24
 with torch.inference_mode():
  for y in range(0,h,tile):
   for z in range(0,w,tile):
    y0,z0=max(0,y-halo),max(0,z-halo);y1,z1=min(h,y+tile+halo),min(w,z+tile+halo);q=torch.from_numpy(x[:,y0:y1,z0:z1].copy()).unsqueeze(0);pred=model(q)[0].permute(1,2,0).numpy();ey,ez=min(h,y+tile),min(w,z+tile);out[y:ey,z:ez]=pred[y-y0:ey-y0,z-z0:ez-z0]
 return np.where(masks((h,w),pattern),np.asarray(raw)[...,None],out).astype(np.float32)
