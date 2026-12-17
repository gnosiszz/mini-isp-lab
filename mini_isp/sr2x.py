"""Single Bayer frame -> 2x linear RGB. Experimental; no display clipping."""
from functools import lru_cache
from pathlib import Path

import numpy as np

from .algorithms import PATTERNS, masks, mosaic, validate
from .bayer_gate import bayer_gate
from .v41 import noise_floor
from .v42 import adjust as adjust42

DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[1] / 'models' / 'sr2x_natural.pt'
ARCH = 'sr2x-cfa-detail-v2'
CONFIG = dict(width=24, blocks=3)


def make_model(width=24, blocks=3):
    """10 channels: V4, V4.2, RGB site indicators and RAW standard deviation."""
    import torch
    from torch import nn
    from torch.nn import functional as F

    def conv(i, o):
        return nn.Conv2d(i, o, 3, padding=1, bias=False, padding_mode='reflect')

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.Sequential(conv(width, width), nn.LeakyReLU(.1), conv(width, width))

        def forward(self, x):
            return x + .5 * self.layers(x)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.head = nn.Sequential(conv(12, width), nn.LeakyReLU(.1))
            self.body = nn.Sequential(*(Block() for _ in range(blocks)))
            self.tail = conv(width, 12)
            nn.init.zeros_(self.tail.weight)
            self.radius = 3 + 2 * blocks

        def forward(self, x):
            v4, prior, sites, sigma = x.split([3, 3, 3, 1], dim=1)
            hp = prior - F.avg_pool2d(F.pad(prior, (1, 1, 1, 1), mode='reflect'), 3, 1)
            # Signal-dependent features only: the network cannot paint a grid on DC.
            weak = torch.clamp(hp, min=-2*sigma, max=2*sigma)
            f = torch.cat([hp, hp * sites, v4 - prior, weak], dim=1)
            residual = self.tail(self.body(self.head(f)))
            base = F.interpolate(prior, scale_factor=2, mode='bicubic', align_corners=False)
            return base + F.pixel_shuffle(residual, 2)

    return Net()


def candidates(raw, pattern, sigma=None):
    r, _ = validate(raw, pattern)
    if sigma is None:
        sigma = noise_floor(r)
    base = bayer_gate(r, pattern)
    return np.concatenate((base, adjust42(r, pattern, base, sigma)), axis=-1)


def features(raw, pattern, sigma=None):
    r, sites = validate(raw, pattern)
    if sigma is None:
        sigma = noise_floor(r)
    if np.ndim(sigma) or not np.isfinite(sigma) or sigma < 0:
        raise ValueError('sigma must be a finite nonnegative scalar')
    return np.concatenate((candidates(r, pattern, sigma), sites,
                           np.full((*r.shape, 1), sigma, np.float32)), axis=-1).astype(np.float32)


def area2(hr):
    a = np.asarray(hr, np.float32)
    if a.ndim != 3 or a.shape[2] != 3 or any(n % 2 for n in a.shape[:2]):
        raise ValueError('expected even H x W x 3 linear RGB')
    h, w = a.shape[:2]
    return a.reshape(h//2, 2, w//2, 2, 3).mean(axis=(1, 3))


def training_input(hr, pattern, scale=2):
    if scale != 2:
        raise ValueError('only 2x area sampling is supported')
    low = area2(hr)
    return features(mosaic(low, pattern), pattern, 0.), low


def project_cfa_consistency(hr, raw, pattern, sigma=0.):
    """Project to a ±2.5σ interval; at zero noise this is an equality."""
    a, r = np.asarray(hr, np.float32), np.asarray(raw, np.float32)
    if r.ndim != 2 or a.shape != (2*r.shape[0], 2*r.shape[1], 3):
        raise ValueError('hr must be exactly 2x the raw dimensions')
    if np.ndim(sigma) or not np.isfinite(sigma) or sigma < 0:
        raise ValueError('sigma must be a finite nonnegative scalar')
    delta = r - mosaic(area2(a), pattern)
    delta -= np.clip(delta, -2.5*sigma, 2.5*sigma)
    correction = delta[..., None] * masks(r.shape, pattern)
    return a + correction.repeat(2, axis=0).repeat(2, axis=1)


def project_train(pred, x):
    """Differentiable counterpart. V4 retains observed values at CFA sites."""
    from torch.nn import functional as F
    bound = 2.5 * x[:, 9:10]
    # Recover the scalar Bayer observation from V4 only at its measured CFA site.
    raw = (x[:, :3] * x[:, 6:9]).sum(dim=1, keepdim=True)
    measured = (F.avg_pool2d(pred, 2) * x[:, 6:9]).sum(dim=1, keepdim=True)
    correction = (raw - measured)
    correction = (correction - correction.clamp(min=-bound, max=bound)) * x[:, 6:9]
    return pred + F.interpolate(correction, scale_factor=2, mode='nearest')


@lru_cache(maxsize=2)
def _load(path, mtime):
    import torch
    record = torch.load(path, map_location='cpu', weights_only=True)
    if record.get('architecture') != ARCH:
        raise ValueError('Unexpected SR checkpoint architecture; retrain with train_sr2x.py')
    net = make_model(**record['model_config'])
    net.load_state_dict(record['state_dict'], strict=True)
    return net.eval(), record['metadata']


def load_model(checkpoint=None):
    path = Path(checkpoint or DEFAULT_CHECKPOINT).resolve()
    if not path.is_file():
        raise ValueError('No trained SR weights; run train_sr2x.py')
    return _load(str(path), path.stat().st_mtime_ns)


def checkpoint_info(path=None):
    import pickle
    try:
        net, meta = load_model(path)
        return {**meta, 'available': True, 'device': 'cpu',
                'parameters': sum(p.numel() for p in net.parameters())}
    except (ImportError, RuntimeError, ValueError, OSError, KeyError, EOFError,
            pickle.UnpicklingError) as exc:
        return {'available': False, 'reason': str(exc)}


def reconstruct(net, x, tile=160):
    """Tiled network prediction before measurement projection."""
    import torch
    h, w = x.shape[:2]
    out = np.empty((2*h, 2*w, 3), np.float32)
    halo = net.radius
    with torch.inference_mode():
        for y in range(0, h, tile):
            for z in range(0, w, tile):
                y0, z0 = max(0, y-halo), max(0, z-halo)
                ey, ez = min(h, y+tile), min(w, z+tile)
                patch = x[y0:ey+halo, z0:ez+halo]
                tensor = torch.from_numpy(np.ascontiguousarray(patch.transpose(2, 0, 1)))
                pred = net(tensor[None])[0].permute(1, 2, 0).numpy()
                out[2*y:2*ey, 2*z:2*ez] = pred[2*(y-y0):2*(ey-y0), 2*(z-z0):2*(ez-z0)]
    return out


def infer(raw, pattern='RGGB', sigma=None, checkpoint=None):
    """Normalized linear H x W Bayer -> (2H, 2W, 3), float32; sigma=None estimates noise."""
    net, _ = load_model(checkpoint)
    x = features(raw, pattern, sigma)
    return project_cfa_consistency(reconstruct(net, x), raw, pattern, float(x[0, 0, 9]))
