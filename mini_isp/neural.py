"""Small residual U-Net. Inference is unavailable until real weights exist."""
from functools import lru_cache
from pathlib import Path

import numpy as np

from .algorithms import bilinear, masks

DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[1]/"models"/"procedural_demo.pt"


def make_model():
    import torch
    from torch import nn
    from torch.nn import functional as F

    class TinyUNet(nn.Module):
        def __init__(self):
            super().__init__()
            def block(a,b):
                return nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.ReLU(),
                                     nn.Conv2d(b,b,3,padding=1),nn.ReLU())
            self.enc=block(9,24)
            self.down=block(24,48)
            self.dec=block(72,24)
            self.out=nn.Conv2d(24,3,3,padding=1)
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

        def forward(self,x):
            # Keep the pooling/upsampling lattice at an exact 2× scale. Resizing
            # directly to an odd shape changes coordinates across the whole tile.
            h,w=x.shape[-2:]
            if h%2 or w%2:
                x=F.pad(x,(0,w%2,0,h%2),mode="reflect")
            skip=self.enc(x)
            low=self.down(F.avg_pool2d(skip,2))
            up=F.interpolate(low,size=skip.shape[-2:],mode="bilinear",align_corners=False)
            residual=self.out(self.dec(torch.cat([skip,up],1)))
            # Data consistency: measured sensor samples are never hallucinated.
            return (x[:,6:9] + residual*(1-x[:,3:6]))[:,:,:h,:w]
    return TinyUNet()


def pack(raw,pattern):
    mask=masks(raw.shape,pattern).astype(np.float32)
    base=bilinear(raw,pattern)
    return np.concatenate([raw[...,None]*mask,mask,base],-1).transpose(2,0,1).copy()


@lru_cache(maxsize=2)
def _load(path,mtime):
    import torch
    device="cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(min(8,torch.get_num_threads()))
    payload=torch.load(path,map_location="cpu",weights_only=True)
    if payload.get("architecture")!="tiny-unet-v1":
        raise ValueError("Checkpoint must use architecture tiny-unet-v1.")
    model=make_model().to(device)
    model.load_state_dict(payload["state_dict"],strict=True)
    model.eval()
    return model,device,payload.get("metadata",{})


def checkpoint_info(path=None):
    file=Path(path or DEFAULT_CHECKPOINT)
    if not file.is_file():
        return {"available":False,"reason":"尚无训练权重。运行 python run.py train --steps 700"}
    try:
        model,device,meta=_load(str(file.resolve()),file.stat().st_mtime_ns)
        return {"available":True,"device":device,"parameters":sum(x.numel() for x in model.parameters()),**meta}
    except (ImportError,RuntimeError,ValueError,OSError,KeyError) as e:
        return {"available":False,"reason":str(e)}


def infer(raw,pattern,checkpoint=None):
    import torch
    path=Path(checkpoint or DEFAULT_CHECKPOINT)
    if not path.is_file():
        raise ValueError("CNN has no trained weights. Run: python run.py train")
    model,device,_=_load(str(path.resolve()),path.stat().st_mtime_ns)
    raw=np.asarray(raw,np.float32)
    if raw.ndim!=2 or min(raw.shape)<8 or not np.isfinite(raw).all():
        raise ValueError("Invalid Bayer input.")
    scale=max(1.,float(np.max(raw)))
    packed=pack(raw/scale,pattern)
    h,w=raw.shape
    result=np.empty((h,w,3),np.float32)
    tile,halo=384,32
    # Full IEEE float32 convolution avoids shape-dependent TF32 rounding when
    # comparing adjacent tiles or a tiled result against whole-frame inference.
    with torch.inference_mode(), torch.backends.cudnn.flags(allow_tf32=False):
        for y in range(0,h,tile):
            for x in range(0,w,tile):
                y0,x0=max(0,y-halo),max(0,x-halo)
                y1,x1=min(h,y+tile+halo),min(w,x+tile+halo)
                inp=torch.from_numpy(packed[:,y0:y1,x0:x1].copy())[None].to(device)
                pred=model(inp)[0].permute(1,2,0).cpu().numpy()
                ey,ex=min(h,y+tile),min(w,x+tile)
                result[y:ey,x:ex]=pred[y-y0:ey-y0,x-x0:ex-x0]*scale
        if device=="cuda":
            torch.cuda.synchronize()
    return np.where(masks(raw.shape,pattern),raw[...,None],result)
