"""Reproducible procedural demo training; no external photos or weights."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from mini_isp.algorithms import PATTERNS,mosaic
from mini_isp.neural import DEFAULT_CHECKPOINT,make_model,pack


def training_patch(rng,size=64):
    yy,xx=np.mgrid[:size,:size].astype(np.float32)
    theta=rng.uniform(0,np.pi)
    u=np.cos(theta)*xx+np.sin(theta)*yy
    v=-np.sin(theta)*xx+np.cos(theta)*yy
    a=np.sin(2*np.pi*(rng.uniform(.015,.35)*u+rng.uniform(0,1)))
    b=np.sin(2*np.pi*(rng.uniform(.015,.32)*v+rng.uniform(0,1)))
    edge=np.clip((u-rng.uniform(-20,40))/rng.uniform(.8,5)+.5,0,1)
    low=.12+.7*np.clip((xx/size*.7+yy/size*.3),0,1)
    components=np.stack([.5+.23*a+.2*b,edge,low],-1)
    rgb=components@rng.dirichlet([3,1,1],size=3).astype(np.float32).T
    if rng.random()<.35:
        rgb=np.repeat(rgb.mean(-1,keepdims=True),3,-1)
    return np.clip(rgb*rng.uniform(.4,1.15,size=(1,1,3)),0,1).astype(np.float32)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--steps",type=int,default=700)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--seed",type=int,default=20261115)
    p.add_argument("--output",type=Path,default=DEFAULT_CHECKPOINT)
    args=p.parse_args()
    if args.steps<1 or args.batch<1:
        p.error("steps and batch must be positive")
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(8,torch.get_num_threads()))
    rng=np.random.default_rng(args.seed)
    device="cuda" if torch.cuda.is_available() else "cpu"
    model=make_model().to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    started=perf_counter()
    print(f"Training tiny-unet-v1 on {device}, {args.steps} steps",flush=True)
    history=[]
    for step in range(args.steps):
        inputs,targets=[],[]
        for _ in range(args.batch):
            rgb=training_patch(rng)
            pattern=PATTERNS[rng.integers(4)]
            inputs.append(pack(mosaic(rgb,pattern),pattern))
            targets.append(rgb.transpose(2,0,1))
        x=torch.from_numpy(np.stack(inputs)).to(device)
        truth=torch.from_numpy(np.stack(targets)).to(device)
        pred=model(x)
        loss=(pred-truth).abs().mean()+.2*((pred-truth)**2).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step%100==0 or step==args.steps-1:
            value=float(loss.detach().cpu())
            history.append({"step":step+1,"loss":value})
            print(f"{step+1}/{args.steps} loss={value:.6f}",flush=True)
    if device=="cuda":
        torch.cuda.synchronize()
    meta={"training":"Procedural-only demo; not a natural-image pretrained model",
          "seed":args.seed,"steps":args.steps,"batch":args.batch,
          "seconds":perf_counter()-started,"loss_history":history,
          "training_data":"Random oriented sine waves, slanted edges, gradients; four CFA phases"}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    torch.save({"architecture":"tiny-unet-v1","state_dict":{k:v.cpu() for k,v in model.state_dict().items()},
                "metadata":meta},args.output)
    args.output.with_suffix(".json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    print(f"Saved {args.output} ({meta['seconds']:.1f}s)",flush=True)


if __name__=="__main__":
    main()
