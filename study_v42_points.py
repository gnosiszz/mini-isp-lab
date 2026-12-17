"""Point-source diagnostics. Run from the repository root with python -B."""
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import rawpy
from scipy.ndimage import distance_transform_edt, maximum_filter, median_filter

from mini_isp.algorithms import PATTERNS, mosaic
from mini_isp.bayer_gate import refine
from mini_isp.raw_gate import MODEL, NAMES, blend, box, candidates
from mini_isp.v41 import adjust, noise_floor
from mini_isp.v42 import adjust as adjust42
from study_v41 import RawFrame, fixture, libraw, measure, photo, synthetic_rgb

OUT = Path("docs/v42-points")
DN = 15871
COLORS = {"white": (1, 1, 1), "warm": (1, .5, .2), "cool": (.2, .5, 1),
          "green": (.15, 1, .15), "red": (1, 0, 0)}
WIDTHS = (.28, .55, .9, 1.5)
AMPLITUDES = (.03, .55, 1.8)
BACKGROUNDS = (0, 1270)  # exact DN to avoid a constant quantization pedestal
OFFSETS = ((0, 0), (.25, 0), (0, .5), (.5, .5), (.25, .5), (.75, .25))
PARAMS = json.loads(MODEL.read_text(encoding="utf-8"))["params"]


EXTRA = ("V4.2-auto", "V4.2-known", "direction", "direction_color")
SEEDS = (143, 451, 908)


def direction_trials(base, outputs, weights, gates, sigma):
    # Statistics only. No use of point locations, target labels or RGB truth.
    gain = weights[..., NAMES.index("neutral")]
    for gate in gates:
        gain = gain*(1-gate)
    direction = .5*(outputs["ahd"]+outputs["menon"])
    mu = box(outputs["bilinear"], 7)
    color = np.ptp(mu, axis=-1)/(mu.max(-1)+.005+3*sigma)
    delta = gain[..., None]*(direction-base)
    return base+delta, base+color[..., None]*delta


def reconstruct(truth, pattern, noise=0., rng=None):
    samples = mosaic(truth, pattern)
    if noise:
        samples = np.clip(samples+rng.normal(0, noise, samples.shape), 0, 1)
    dn = np.rint(samples*DN).astype(np.uint16)
    raw = dn.astype(np.float32)/DN
    features, outputs = candidates(raw, pattern)
    v3, weights = blend(raw, pattern, features, outputs, PARAMS)
    stages = {}
    v4, alias, ink, periodic = refine(raw, pattern, v3, outputs["bilinear"], stages=stages)
    sigma = noise_floor(raw)
    blob = fixture(RawFrame(dn+512, pattern, (512,)*4, (16383,)*4))
    methods = {"V3": v3, **stages, "V4": v4, "V4.1": adjust(raw, pattern, v4, sigma),
               "LR-VNG": libraw(blob, "VNG")}
    auto = adjust42(raw, pattern, v4, sigma)
    known = adjust42(raw, pattern, v4, noise)
    if not sigma:
        np.testing.assert_array_equal(auto, v4)
    if not noise:
        np.testing.assert_array_equal(known, v4)
    trials = direction_trials(auto, outputs, weights, (alias, ink, periodic), sigma)
    methods.update(zip(EXTRA, (auto, known, *trials)))
    np.testing.assert_array_equal(raw, dn.astype(np.float32)/DN)
    for rgb in methods.values():
        assert np.isfinite(rgb).all()
        np.testing.assert_allclose(mosaic(rgb, pattern), raw, atol=1e-6, rtol=0)
    return dn, methods, sigma, dict(alias=alias, ink=ink, periodic=periodic), outputs, weights


def chart(color, width, amplitude, bg_dn):
    # One isolated source per 80x80 cell, even pitch preserves CFA phase.
    scene = np.full((160, 240, 3), bg_dn/DN, dtype=float)
    spots = []
    yy, xx = np.indices((17, 17))-8
    for i, (dx, dy) in enumerate(OFFSETS):
        y, x = 40+80*(i//3), 40+80*(i%3)
        patch = np.s_[y-8:y+9, x-8:x+9]
        r = np.hypot(xx-dx, yy-dy)
        signal = (amplitude*np.exp(-.5*(r/width)**2))[..., None]*COLORS[color]
        scene[patch] += signal
        spots.append((patch, xx-dx, yy-dy, r, signal))
    return np.minimum(scene, 1.), spots


def centroid(signal, coords):
    mass = np.maximum(signal, 0)
    if not mass.sum():
        return np.full(2, np.nan)
    return np.array([mass @ c for c in coords])/mass.sum()


def score(truth, out, bg, x, y, r, width):
    aperture = r <= max(3., 4*width)
    core = r <= max(1.5, 1.5*width)
    ref = truth[aperture]-bg
    est = out[aperture].astype(float)-bg
    t, e = ref.mean(-1), est.mean(-1)
    coords = (x[aperture], y[aperture])
    ct, ce = centroid(t, coords), centroid(e, coords)
    err = est-ref
    chroma = err[:, [0, 2]]-err[:, 1:2]
    ring = np.sqrt(np.mean(chroma[~core[aperture]]**2))
    peak = (out[core].astype(float)-bg).mean(-1).max()
    return dict(flux_ref=t.sum(), flux_rel=e.sum()/t.sum()-1,
                centroid_px=np.linalg.norm(ce-ct), center_px=np.linalg.norm(ce),
                peak_ref=t.max(), peak=peak, peak_rel=peak/t.max()-1,
                miss=int(peak < .25*t.max()),
                overshoot=max(0., (est.max(0)-ref.max(0)).max())/ref.max(),
                chroma=np.sqrt(np.mean(chroma**2)), ring_chroma=ring, ring_rel=ring/ref.max())


def scan(seed=None):
    records = []
    noise = 0. if seed is None else .01
    rng = np.random.default_rng(seed) if noise else None
    grid = (COLORS, WIDTHS, AMPLITUDES, BACKGROUNDS) if not noise else (
        ("white", "warm", "green", "red"), (.55, .9), (.12, .55), (1270,))
    for color, width, amplitude, bg_dn in product(*grid):
        if (amplitude, bg_dn) == (grid[2][0], grid[3][0]):
            print(seed, color, width, flush=True)
        truth, spots = chart(color, width, amplitude, bg_dn)
        for pattern in PATTERNS:
            dn, methods, sigma, gates, _, weights = reconstruct(truth, pattern, noise, rng)
            for (dx, dy), (p, x, y, r, signal) in zip(OFFSETS, spots):
                aperture = r <= max(3., 4*width)
                bg = bg_dn/DN
                meta = dict(color=color, width=width, amplitude=amplitude, bg_dn=bg_dn,
                            dx=dx, dy=dy, pattern=pattern, sigma=sigma,
                            sat_rgb=int(np.any(signal+bg >= 1)), sat_raw=int(dn[p].max() == DN),
                            empty_raw=int(dn[p].max() == bg_dn),
                            clip_loss=max(0., 1-(truth[p][aperture]-bg).sum()/signal[aperture].sum()))
                if noise:
                    meta.update(seed=seed, noise=noise)
                    del meta["empty_raw"]
                for name, gate in gates.items():
                    meta[name] = gate[p][aperture].max()
                w = weights[p][r <= 1.5].mean(0)
                meta.update({"w_"+name: v for name, v in zip(NAMES, w)})
                for method, rgb in methods.items():
                    if noise and method in ("V3", "alias_only", "with_ink"):
                        continue
                    metrics = score(truth[p], rgb[p], bg, x, y, r, width)
                    records.append(dict(**meta, method=method, **metrics))
    df = pd.DataFrame(records)
    assert len(df) == np.prod(list(map(len, grid)))*len(OFFSETS)*4*(7 if noise else 10)
    return df


def hubble():
    truth = photo("hubble_deep_field")
    light = truth.mean(-1)
    peaks = (light == maximum_filter(light, 9)) & (light-median_filter(light, 11) >= .05)
    distance = distance_transform_edt(~peaks)
    valid = np.zeros_like(peaks)
    valid[12:-12, 12:-12] = True
    regions = dict(all=valid, core=valid & (distance <= 1.5),
                   ring=valid & (distance > 1.5) & (distance <= 4), rest=valid & (distance > 4))
    assert np.array_equal(regions["core"] | regions["ring"] | regions["rest"], valid)
    rows = []
    for pattern in PATTERNS:
        _, methods, sigma, gates, candidates_rgb, weights = reconstruct(truth, pattern)
        high = weights[..., NAMES.index("neutral")] >= .5
        groups = dict(core_high=regions["core"] & high, core_low=regions["core"] & ~high)
        for region, roi in {**regions, **groups}.items():
            info = dict(pattern=pattern, region=region, pixels=roi.sum(), peaks=(peaks & roi).sum(), sigma=sigma)
            for name, gate in gates.items():
                info[name+"_active"] = np.count_nonzero(gate[roi])
            for method, rgb in {**methods, **candidates_rgb}.items():
                pred, ref = rgb[roi], truth[roi]
                mse, psnr, chroma, gray = measure(pred-ref)
                clipped = measure(pred.clip(0, 1)-ref)[0]
                weight = weights[roi, NAMES.index(method)].mean() if method in NAMES else None
                rows.append(dict(**info, method=method, weight=weight, mse=mse, psnr=psnr,
                                 chroma=chroma, gray=gray, clipped_mse=clipped,
                                 bias=(pred-ref).mean(dtype=float)))
    table = pd.DataFrame(rows)
    split = table.region.isin(groups)
    return table[~split].reset_index(drop=True), table[split].reset_index(drop=True)


def transfer():
    rows = []
    for scene in ("rocket", "stereo_motorcycle", "retina", "immunohistochemistry",
                  "hubble_deep_field", "zone", "text", "fabric", "edges", "color"):
        natural = scene in ("rocket", "stereo_motorcycle", "retina", "immunohistochemistry", "hubble_deep_field")
        truth = photo(scene) if natural else synthetic_rgb(scene, 256)
        for seed in (None, *SEEDS) if natural else (None,):
            noise = .01 if seed is not None else 0.
            rng = np.random.default_rng(seed) if noise else None
            for pattern in PATTERNS:
                methods, sigma = reconstruct(truth, pattern, noise, rng)[1:3]
                for method in ("V4", "V4.1", "LR-VNG", *EXTRA):
                    error = (methods[method]-truth)[12:-12, 12:-12].reshape(-1, 3)
                    mse, psnr, chroma, gray = measure(error)
                    rows.append(dict(scene=scene, pattern=pattern, seed=seed, noise=noise,
                                     sigma=sigma, method=method, psnr=psnr, mse=mse, chroma=chroma, gray=gray))
    return pd.DataFrame(rows)


def failure_panel():
    from PIL import Image, ImageDraw

    names = ("Truth", "V3", "V4", "V4.2-auto", "LR-VNG", "direction_color")
    panel = Image.new("RGB", (6*196, 3*224), "#111720")
    draw = ImageDraw.Draw(panel)
    for i, pattern in enumerate(("RGGB", "RGGB", "BGGR")):
        if not i:
            truth = photo("hubble_deep_field")
        else:
            truth, _ = chart("red", .28, .55, 0)
        methods = reconstruct(truth, pattern)[1]
        if not i:
            loss = ((methods["V4"]-truth)**2-(methods["LR-VNG"]-truth)**2).mean(-1)
            inner = loss[24:-24, 24:-24]
            y, x = np.unravel_index(inner.argmax(), inner.shape)
            label = f"Hubble / {pattern} / largest V4 minus LR-VNG pixel MSE gap in inner 208 x 208 / x={x+24} y={y+24}"
        else:
            y, x = 16, 16
            label = f"Red / {pattern} / sigma 0.28 px, amplitude 0.55, offset (0,0), black background"
        draw.text((4, i*224+1), label, fill="#a8d9ff")
        for j, name in enumerate(names):
            src = truth if name == "Truth" else methods[name]
            tile = np.clip(src[y:y+48, x:x+48], 0, 1)**(1/2.2)
            image = Image.fromarray(np.rint(tile*255).astype(np.uint8))
            draw.text((j*196+3, i*224+15), name, fill="white")
            panel.paste(image.resize((192, 192), Image.Resampling.NEAREST), (j*196+2, i*224+30))
    path = OUT/"failures.png"
    if path.exists():
        with Image.open(path) as prior:
            np.testing.assert_array_equal(prior, panel)
    else:
        panel.save(path)


def run():
    print(rawpy.__version__, rawpy.libraw_version, flush=True)
    sky, groups = hubble()
    OUT.mkdir(exist_ok=True)
    save("hubble_extra.csv", pd.concat([sky, groups]).loc[lambda d: d.method.isin(EXTRA)])
    save("hubble.csv", sky[~sky.method.isin(EXTRA)])
    save("hubble_neutral.csv", groups[~groups.method.isin(EXTRA)])
    save("transfer.csv", transfer())
    save("points_noise.csv", pd.concat([scan(seed) for seed in SEEDS]))
    points = scan()
    save("points_extra.csv", points[points.method.isin(EXTRA)])
    points = points[~points.method.isin(EXTRA)]
    summary = (points.assign(flux_abs=points.flux_rel.abs(), peak_abs=points.peak_rel.abs())
               .groupby(["width", "sat_rgb", "method"])
               .agg(n=("miss", "size"), misses=("miss", "sum"), empty=("empty_raw", "sum"),
                    flux_bias=("flux_rel", "mean"), flux_mae=("flux_abs", "mean"),
                    centroid_px=("centroid_px", "mean"), centroid_n=("centroid_px", "count"),
                    peak_bias=("peak_rel", "mean"), peak_mae=("peak_abs", "mean"),
                    overshoot=("overshoot", "mean"), chroma=("chroma", "mean"),
                    ring_rel=("ring_rel", "mean")).reset_index())
    save("points.csv", points)
    save("summary.csv", summary)
    failure_panel()


def save(filename, df):
    path = OUT/filename
    if path.exists():
        pd.testing.assert_frame_equal(pd.read_csv(path), df.reset_index(drop=True),
                                      check_dtype=False, rtol=1e-7, atol=1e-10)
        print("Verified", path, flush=True)
    else:
        df.to_csv(path, index=False, float_format="%.10g", mode="x")
        print("Saved", path, flush=True)


if __name__ == "__main__":
    run()
