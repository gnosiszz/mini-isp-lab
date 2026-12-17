"""Fit the experimental RAW gate using only training scenes."""
import json

import numpy as np
import torch
from torch import nn

from mini_isp.algorithms import PATTERNS
from mini_isp.raw_gate import MODEL, NAMES, candidates
from study_text import photo, sample, synthetic_rgb


def training():
    for name in ("coffee", "astronaut", "chelsea"):
        rgb = photo(name)
        yield name, rgb
        yield name+"_gray", np.repeat(rgb.mean(-1, keepdims=True), 3, -1)
    for name in ("fabric", "edges", "color"):
        yield name, synthetic_rgb(name, 160)
    rng = np.random.default_rng(227)
    y, x = np.indices((160, 160))
    for i in range(6):
        a, b = rng.uniform(-.78, .78, (2, 3))
        rgb = .5 + .4*np.sin(x[..., None]*a+y[..., None]*b)
        if i % 2:
            rgb = np.round(rgb*3)/3
        yield f"pattern{i}", rgb.astype(np.float32)


def fit():
    torch.manual_seed(227)
    torch.set_num_threads(4)
    xs, errors, names = [], [], []
    for name, rgb in training():
        names.append(name)
        for phase in PATTERNS:
            raw = sample(rgb, phase)
            f, outputs = candidates(raw, phase)
            region = np.s_[10:-10:3, 10:-10:3]
            xs.append(f[region].reshape(-1, 16))
            errors.append(np.stack([(outputs[m]-rgb)[region] for m in NAMES],
                                   axis=-2).reshape(-1, len(NAMES), 3))
        print(name, flush=True)
    x = torch.tensor(np.concatenate(xs), dtype=torch.float32)
    err = torch.tensor(np.concatenate(errors), dtype=torch.float32)
    scale = .0001 + err.square().mean((1, 2))
    net = nn.Sequential(nn.Linear(16, 24), nn.Tanh(), nn.Linear(24, len(NAMES)))
    opt = torch.optim.AdamW(net.parameters(), lr=.008)
    for step in range(1800):
        idx = torch.randint(len(x), (2048,))
        probs = net(x[idx]).softmax(-1)
        delta = (err[idx]*probs[..., None]).sum(1)
        chroma = delta[:, [0, 2]]-delta[:, 1:2]
        loss = ((delta.square().mean(1)+.25*chroma.square().mean(1))/scale[idx]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    MODEL.write_text(json.dumps(dict(train=names, experts=NAMES,
        params=[p.detach().tolist() for p in net.parameters()]), indent=2)+"\n")


if __name__ == "__main__":
    fit()
