"""Matched, unclipped, linear RGB metrics on held-out center crops, plus a real RAW check."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from torch.nn import functional as F

from mini_isp.algorithms import PATTERNS, mosaic
from mini_isp.pipeline import PipelineConfig, prepare
from mini_isp.samples import sample_frame
from mini_isp.sr2x import (DEFAULT_CHECKPOINT, area2, features, infer, load_model,
                           project_cfa_consistency, reconstruct)
from mini_isp.v41 import noise_floor
from train_sr2x import HOLDOUT, get

OUT = Path(__file__).resolve().parent / 'docs' / 'sr2x'
CASES = [('clean', 0., 0), ('noisy', .005, 11), ('noisy', .005, 29),
         ('blur', 0., 0)]  # OOD: extra Gaussian blur, no matching inverse model.


def bicubic(x):
    t = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))
    return F.interpolate(t[None], scale_factor=2, mode='bicubic',
                         align_corners=False)[0].permute(1, 2, 0).numpy()


def score(pred, truth):
    e = (pred.astype(np.float64) - truth)[8:-8, 8:-8]
    mse = np.mean(e**2)
    grad = .5 * sum(np.abs(np.diff(e, axis=d)).mean() for d in (0, 1))
    return dict(psnr=float(-10*np.log10(max(mse, 1e-15))), gradient_mae=float(grad))


def predictions(net, raw, pattern, sigma):
    x = features(raw, pattern, sigma)
    base = bicubic(x[..., 3:6])
    pred = reconstruct(net, x)
    project = project_cfa_consistency
    yield 'V4-bicubic', bicubic(x[..., :3])
    yield 'V42-bicubic', base
    yield 'projected-bicubic', project(base, raw, pattern, sigma)
    yield 'SR-hard', project(pred, raw, pattern, 0.)
    yield 'SR', project(pred, raw, pattern, sigma)
    if sigma:
        est = noise_floor(raw)
        blind = features(raw, pattern, est)
        yield 'V42-auto', bicubic(blind[..., 3:6])
        yield 'SR-auto', project(reconstruct(net, blind), raw, pattern, est)


def real_check():
    frame = sample_frame().crop(704, 400, 384)
    raw, _ = prepare(frame, PipelineConfig())
    pred = infer(raw, frame.pattern)
    diff = mosaic(area2(pred), frame.pattern)-raw
    assert np.isfinite(pred).all() and pred.shape == (768, 768, 3)
    return dict(camera=frame.metadata['camera'], input=list(raw.shape), output=list(pred.shape),
                sigma=noise_floor(raw), max_cfa_error=float(np.max(abs(diff))),
                reference='none; interface and consistency only')


def main():
    torch.set_num_threads(4)
    net, meta = load_model()
    assert set(meta['train_images']).isdisjoint(HOLDOUT)
    OUT.mkdir(exist_ok=True, parents=True)
    rows = []
    for name in HOLDOUT:
        img = get(name)
        y, x = [(n-384)//2 for n in img.shape[:2]]
        truth = img[y:y+384, x:x+384]
        for case, sigma, seed in CASES:
            source = gaussian_filter(truth, (.9, .9, 0)) if case == 'blur' else truth
            low = area2(source)
            noise = np.random.default_rng(seed).normal(0, sigma, low.shape[:2]).astype(np.float32)
            for pattern in PATTERNS:
                raw = mosaic(low, pattern) + noise
                for method, out in predictions(net, raw, pattern, sigma):
                    rows.append(dict(scene=name, case=case, sigma=sigma, seed=seed, pattern=pattern,
                                     method=method, **score(out, truth)))
        print('finished', name, flush=True)
    with (OUT/'results.csv').open('w', newline='', encoding='utf8') as f:
        wr = csv.DictWriter(f, fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)
    stats = {}
    for case in ('clean', 'noisy', 'blur'):
        group = [r for r in rows if r['case'] == case]
        stats[case] = {}
        for method in sorted({r['method'] for r in group}):
            part = [r for r in group if r['method'] == method]
            stats[case][method] = {k: float(np.mean([r[k] for r in part]))
                                   for k in ('psnr', 'gradient_mae')}
    report = dict(sha256=hashlib.sha256(DEFAULT_CHECKPOINT.read_bytes()).hexdigest(),
                  rows=len(rows), metrics=stats, sony=real_check(),
                  protocol='384x384 centers; shave 8 HR; linear RGB peak 1; mean per-case dB; '
                           'blur: Gaussian sigma 0.9 HR before area sampling; auto: estimated noise')
    text = json.dumps(report, indent=2, allow_nan=False)
    (OUT/'summary.json').write_text(text, encoding='utf8')
    print(text)


if __name__ == '__main__':
    main()
