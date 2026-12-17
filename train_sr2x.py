"""Train a CPU-scale Bayer 2x model. Reuse big V4 tiles for many random crops."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from skimage import data

from mini_isp.algorithms import PATTERNS, mosaic
from mini_isp.sr2x import (ARCH, CONFIG, DEFAULT_CHECKPOINT, area2, features,
                           make_model, project_train)

TRAIN = ('astronaut', 'coffee', 'chelsea', 'immunohistochemistry', 'rocket', 'stereo_motorcycle')
HOLDOUT = ('retina', 'hubble_deep_field', 'camera', 'brick', 'grass')


def get(name):
    a = getattr(data, name)()
    if isinstance(a, tuple):
        a = a[0]
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, axis=-1)
    x = np.asarray(a[..., :3], np.float32) / 255
    return np.where(x <= .04045, x/12.92, ((x+.055)/1.055)**2.4).astype(np.float32)


def crop(img, rng, size):
    y, x = [int(rng.integers(n-size+1)) for n in img.shape[:2]]
    return img[y:y+size, x:x+size]


def build_bank(rng, size):
    bank = []
    for i, name in enumerate(TRAIN):
        image = get(name)
        for j in range(12):
            truth = crop(image, rng, size)
            gain = rng.uniform(.55, 1.18) * rng.uniform(.88, 1.12, 3)
            if j == 0:
                gain = 1.
            truth = np.clip(truth * gain, 0, 1).astype(np.float32)
            pattern = PATTERNS[(i+j) % 4]
            sigma = 0. if j < 4 else float(rng.uniform(.0015, .012))
            raw = mosaic(area2(truth), pattern)
            raw += rng.normal(0, sigma, raw.shape).astype(np.float32)
            bank.append((features(raw, pattern, sigma), truth))
        print('cached', name, len(bank), flush=True)
    return bank


def sample(bank, rng, size):
    x, y = bank[rng.integers(len(bank))]
    n = size//2
    i, j = rng.integers(0, x.shape[0]-n+1, 2)
    lo, hi = x[i:i+n, j:j+n], y[2*i:2*i+size, 2*j:2*j+size]
    # Transform the indicator maps along with their measured pixels.
    if rng.random() < .5:
        lo, hi = lo[::-1], hi[::-1]
    if rng.random() < .5:
        lo, hi = lo[:, ::-1], hi[:, ::-1]
    if rng.random() < .5:
        lo, hi = lo.swapaxes(0, 1), hi.swapaxes(0, 1)
    return lo, hi


def loss_fn(pred, target):
    err = (pred - target)[:, :, 6:-6, 6:-6]
    gradient = sum(err.diff(dim=d).abs().mean() for d in (2, 3))
    return err.abs().mean() + 2*err.square().mean() + .075*gradient


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--steps', type=int, default=1800)
    p.add_argument('--batch', type=int, default=6)
    p.add_argument('--seed', type=int, default=72821)
    p.add_argument('--output', type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument('--patch', type=int, default=64)
    a = p.parse_args()
    if min(a.steps, a.batch) < 1 or not 48 <= a.patch <= 224 or a.patch % 2:
        p.error('steps/batch positive; patch even and in [48,224]')
    tic = perf_counter()
    torch.manual_seed(a.seed)
    torch.set_num_threads(4)
    rng = np.random.default_rng(a.seed)
    net = make_model(**CONFIG).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=.0015, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, eta_min=5e-5)
    bank = build_bank(rng, 224)
    history, losses = [], []
    for step in range(1, a.steps+1):
        batch = [sample(bank, rng, a.patch) for _ in range(a.batch)]
        x, y = [torch.from_numpy(np.stack(t)).permute(0, 3, 1, 2) for t in zip(*batch)]
        pred = project_train(net(x), x)
        loss = loss_fn(pred, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        losses.append(loss.item())
        if step % 200 == 0 or step == a.steps:
            history.append(dict(step=step, mean_loss=float(np.mean(losses))))
            print(history[-1], round(perf_counter()-tic, 1), 's', flush=True)
            losses.clear()
    meta = dict(train_images=TRAIN, heldout_images=HOLDOUT, seed=a.seed, steps=a.steps,
                batch=a.batch, patch=a.patch, seconds=perf_counter()-tic, history=history,
                scale=2, synthetic_tiles=len(bank), torch_version=str(torch.__version__),
                input='2x2 area mean + CFA + AWGN (zero or sigma 0.0015-0.012)',
                target='inverse sRGB transfer, not native camera RAW', architecture=ARCH)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(architecture=ARCH, model_config=CONFIG, state_dict=net.state_dict(),
                    metadata=meta), a.output)
    a.output.with_suffix('.json').write_text(json.dumps(meta, indent=2), encoding='utf8')
    print('saved', a.output, flush=True)


if __name__ == '__main__':
    main()
