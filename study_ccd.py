"""Reproducible CCD (Chroma Collapse Debayer) experiment.

Run from the repository root:
    python study_ccd.py                 # full study (~3-5 min CPU)
    python study_ccd.py --quick         # reduced smoke run
    python study_ccd.py --skip-sweep    # scenes + real RAW only

Outputs go to docs/ccd-study/: scores.csv, sine_sweep.csv, real_raw.csv,
ablation.csv, tables.md, summary.json, contact sheets, diagnostic sheets and
interactive HTML comparisons.  Existing algorithms are only called, not changed.
"""
import argparse
import csv
import json
import math
import platform
import sys
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter
from skimage.metrics import structural_similarity

from mini_isp import iq
from mini_isp.adaptive import adaptive
from mini_isp.algorithms import PATTERNS, ahd, bilinear, demosaic, masks, mhc, mosaic
from mini_isp.bayer_gate import bayer_gate
from mini_isp.ccd import (METHOD_ORDER, PRESETS, ccd, ccd_method_info, ccd_summary,
                          diagnostics_gallery)
from mini_isp.pipeline import PipelineConfig, prepare, process, render
from mini_isp.raw_gate import raw_gate
from mini_isp.samples import sample_frame, sample_sony
from mini_isp.sources import synthetic_rgb
from mini_isp.viewer import png_bytes, viewer_html

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "docs" / "ccd-study"
LUMA = np.array([.2126, .7152, .0722], np.float32)
CFG = PipelineConfig()


# ---------------------------------------------------------------------------
# Synthetic scenes
# ---------------------------------------------------------------------------
def supersample(size, fn, factor=4):
    yy, xx = np.mgrid[:size * factor, :size * factor].astype(np.float32)
    x = (xx + .5) / factor
    y = (yy + .5) / factor
    rgb = np.asarray(fn(x, y), np.float32)
    return rgb.reshape(size, factor, size, factor, 3).mean(axis=(1, 3)).astype(np.float32)


def siemens_star(size):
    yy, xx = np.mgrid[:size, :size].astype(np.float32)
    c = (size - 1) / 2
    theta = np.arctan2(yy - c, xx - c)
    lum = .5 + .42 * np.tanh(2.2 * np.sin(18 * theta))
    return np.repeat(lum[..., None].astype(np.float32), 3, axis=-1)


def bw_fabric(size):
    rgb = synthetic_rgb("fabric", size)
    return np.repeat(rgb.mean(-1, keepdims=True), 3, axis=-1).astype(np.float32)


def colored_fabric_rgb(size):
    base = synthetic_rgb("fabric", size)
    yy, xx = np.mgrid[:size, :size].astype(np.float32) / size
    tint = np.stack([
        .62 + .30 * np.sin(2 * np.pi * (2.2 * xx + .6 * yy) + .2),
        .62 + .30 * np.sin(2 * np.pi * (1.7 * yy - .5 * xx) + 1.4),
        .62 + .30 * np.sin(2 * np.pi * (1.3 * xx + 1.9 * yy) + 2.6),
    ], -1)
    return np.clip(base * (tint / .62) * .95, .01, .98).astype(np.float32)


def red_blue_lines(size):
    def fn(x, y):
        ang = np.deg2rad(20.0)
        u = x * np.cos(ang) + y * np.sin(ang) + .37
        period, width = 5.0, 2.2
        phase = np.mod(u, period)
        dist = np.minimum(phase, period - phase)
        coverage = np.clip(width / 2 - dist + .5, 0, 1)
        line = np.where((np.floor(u / period).astype(int) % 2 == 0)[..., None],
                        np.array([.88, .10, .07], np.float32),
                        np.array([.05, .20, .84], np.float32))
        paper = np.array([.90, .88, .82], np.float32)
        return paper * (1 - coverage[..., None]) + line * coverage[..., None]
    return supersample(size, fn, factor=4)


def color_text(size):
    chart = synthetic_rgb("text", size)
    rgb = chart * np.array([.92, .62, .16], np.float32) + (1 - chart) * np.array([.06, .22, .62], np.float32)
    return np.clip(rgb, 0, 1).astype(np.float32)


def slanted_rgb(size=128):
    yy, xx = np.mgrid[:size, :size].astype(np.float32)
    edge = np.clip((xx - (size / 2) - .12 * (yy - size / 2)) / 1.4 + .5, 0, 1)
    lum = .05 + .90 * edge
    return np.repeat(lum[..., None].astype(np.float32), 3, axis=-1)


def sine_image(size, freq, angle, kind):
    yy, xx = np.mgrid[:size, :size].astype(np.float32)
    u = xx * np.cos(np.deg2rad(angle)) + yy * np.sin(np.deg2rad(angle))
    s = np.sin(2 * np.pi * freq * u + .37)
    if kind == "gray":
        rgb = .5 + .32 * s[..., None] * np.ones(3, np.float32)
    else:
        rgb = .5 + .30 * s[..., None] * np.array([.82, -.22, -.96], np.float32)
    return np.clip(rgb, 0, 1).astype(np.float32)


def build_scenes(size):
    chart = synthetic_rgb("text", size)
    fabric = synthetic_rgb("fabric", size)
    return [
        ("zone_plate", "Zone Plate / 频率波带", synthetic_rgb("zone", size), True),
        ("siemens_star", "Siemens Star / 西门子星", siemens_star(size), True),
        ("bw_fabric", "高频黑白织物", bw_fabric(size), True),
        ("color_fabric", "彩色织物", colored_fabric_rgb(size), False),
        ("red_blue_lines", "红蓝细线", red_blue_lines(size), False),
        ("bw_text", "黑白文字 / Sonnet 18", chart, True),
        ("color_text", "彩色文字 / Sonnet 18", color_text(size), False),
        ("slanted_edge", "斜边 / MTF 标靶", slanted_rgb(128), True),
        ("edges_waves", "斜边 + 可解析波纹", synthetic_rgb("edges", size), True),
        ("color_edges", "彩色锐利边缘", synthetic_rgb("color", size), False),
    ]


# ---------------------------------------------------------------------------
# Method runners
# ---------------------------------------------------------------------------
def ccd_runner(preset, preserve=False, aa=False, config=None):
    def run(raw, pattern):
        return ccd(raw, pattern, preset, preserve_cfa=preserve, aa=aa, config=config)
    return run


def build_methods():
    methods = [
        ("bilinear", "Bilinear", lambda r, p: bilinear(r, p)),
        ("mhc", "MHC", lambda r, p: mhc(r, p)),
        ("ahd", "AHD", lambda r, p: ahd(r, p)),
        ("menon", "Menon", lambda r, p: demosaic(r, p, "menon")),
        ("adaptive", "Adaptive V2", lambda r, p: adaptive(r, p)),
        ("v3", "V3 raw_gate", lambda r, p: raw_gate(r, p)),
        ("v4", "V4 bayer_gate", lambda r, p: bayer_gate(r, p)),
        ("ccd_balanced", "CCD Balanced", ccd_runner("balanced")),
        ("ccd_clean", "CCD Clean", ccd_runner("clean")),
        ("ccd_extreme", "CCD Extreme", ccd_runner("extreme")),
        ("ccd_balanced_cfa", "CCD Balanced / CFA", ccd_runner("balanced", preserve=True)),
        ("ccd_clean_cfa", "CCD Clean / CFA", ccd_runner("clean", preserve=True)),
        ("ccd_extreme_cfa", "CCD Extreme / CFA", ccd_runner("extreme", preserve=True)),
        ("ccd_clean_aa", "CCD Clean / AA", ccd_runner("clean", aa=True)),
        ("ccd_extreme_aa", "CCD Extreme / AA", ccd_runner("extreme", aa=True)),
    ]
    return methods


SINE_METHOD_KEYS = ("ahd", "v3", "v4", "ccd_balanced", "ccd_clean", "ccd_extreme")


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def chroma(rgb):
    return rgb[..., [0, 2]] - rgb[..., 1:2]


def luma(rgb):
    return rgb @ LUMA


def luma_hf(y):
    return y - gaussian_filter(y, 2.0, mode="mirror")


def measure(out, truth, region, gray_truth, geometry=None):
    o = np.asarray(out[region], np.float64)
    t = np.asarray(truth[region], np.float64)
    diff = o - t
    mse = float(np.mean(diff * diff))
    psnr = float("inf") if mse == 0 else float(-10 * np.log10(mse))
    ssim = float(structural_similarity(o, t, data_range=1.0, channel_axis=-1))
    co, ct = chroma(o), chroma(t)
    ce = co - ct
    chroma_rmse = float(np.sqrt(np.mean(ce * ce)))
    err_mag = np.sqrt(np.sum(ce * ce, axis=-1))
    hp_ce = ce - gaussian_filter(ce, (8, 8, 0), mode="mirror")
    chroma_hf_rmse = float(np.sqrt(np.mean(hp_ce * hp_ce)))
    low_ce = gaussian_filter(ce, (8, 8, 0), mode="mirror")
    lowfreq_color_error = float(np.sqrt(np.mean(low_ce * low_ce)))
    co_low = gaussian_filter(co, (8, 8, 0), mode="mirror")
    ct_low = gaussian_filter(ct, (8, 8, 0), mode="mirror")
    low_denom = float(np.sqrt(np.sum(ct_low * ct_low)))
    low_retention = None if low_denom < 1e-6 else float(1 - np.sqrt(np.sum((co_low - ct_low) ** 2)) / low_denom)
    all_denom = float(np.sum(ct * ct))
    chroma_gain = None if all_denom < 1e-6 else float(np.sum(co * ct) / all_denom)
    yo, yt = luma(o), luma(t)
    luma_moire_rmse = float(np.sqrt(np.mean((yo - yt) ** 2)))
    hpo, hpt = luma_hf(yo), luma_hf(yt)
    luma_hf_retention = float(np.sqrt(np.mean(hpo * hpo)) / (np.sqrt(np.mean(hpt * hpt)) + 1e-12))
    yo_low = gaussian_filter(yo, 12.0, mode="mirror")
    yt_low = gaussian_filter(yt, 12.0, mode="mirror")
    low_luma_denom = float(np.sqrt(np.mean(yt_low * yt_low)))
    luma_lowfreq_retention = None if low_luma_denom < 1e-6 else float(
        1.0 - np.sqrt(np.mean((yo_low - yt_low) ** 2)) / low_luma_denom)
    out_chroma_mag = np.sqrt(np.sum(co * co, axis=-1))
    result = {
        "psnr_db": psnr, "ssim": ssim, "chroma_rmse": chroma_rmse,
        "chroma_error_p95": float(np.percentile(err_mag, 95)),
        "chroma_error_p99": float(np.percentile(err_mag, 99)),
        "chroma_hf_rmse": chroma_hf_rmse, "lowfreq_color_error": lowfreq_color_error,
        "lowfreq_color_retention": low_retention, "chroma_gain": chroma_gain,
        "luma_moire_rmse": luma_moire_rmse, "luma_hf_retention": luma_hf_retention,
        "luma_lowfreq_retention": luma_lowfreq_retention,
        "pseudo_rmse": None, "pseudo_p95": None, "pseudo_p99": None,
        "mtf50_cy_px": None,
    }
    if gray_truth:
        result["pseudo_rmse"] = float(np.sqrt(np.mean(out_chroma_mag ** 2)))
        result["pseudo_p95"] = float(np.percentile(out_chroma_mag, 95))
        result["pseudo_p99"] = float(np.percentile(out_chroma_mag, 99))
    if geometry is not None:
        try:
            stats, _ = iq.measure(luma(np.asarray(out[region], np.float32)), geometry)
            result["mtf50_cy_px"] = stats.get("MTF50 (cy/px)")
        except ValueError:
            result["mtf50_cy_px"] = None
    return result


def run_timed(runner, raw, pattern, repeats, warmup=True):
    if warmup:
        runner(raw, pattern)
    times, out = [], None
    for _ in range(max(1, repeats)):
        start = perf_counter()
        out = runner(raw, pattern)
        times.append((perf_counter() - start) * 1000)
    return out, float(np.median(times)), times


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------
def font(size=15, bold=False):
    names = ("C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc",
             "C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/consola.ttf")
    for name in names:
        if Path(name).exists():
            try:
                return ImageFont.truetype(name, size)
            except OSError:
                pass
    return ImageFont.load_default()


def to_u8(rgb):
    return np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8)


def display_rgb(linear):
    return render(np.asarray(linear, np.float32), CFG)


def contact_sheet(items, title, path, crop=96, zoom=4, cols=4):
    box = crop * zoom
    label_h, pad, title_h = 26, 14, 42
    rows = (len(items) + cols - 1) // cols
    width = cols * (box + pad) + pad
    height = title_h + rows * (box + label_h + pad) + pad
    sheet = Image.new("RGB", (width, height), "#0d141f")
    draw = ImageDraw.Draw(sheet)
    draw.text((pad, 11), title, fill="#65d6b9", font=font(17, True))
    for idx, (name, image) in enumerate(items):
        if isinstance(image, np.ndarray):
            im = Image.fromarray(to_u8(image))
        else:
            im = image.convert("RGB")
        w, h = im.size
        x0 = max(0, min(w - crop, w // 2 - crop // 2))
        y0 = max(0, min(h - crop, h // 2 - crop // 2))
        patch = im.crop((x0, y0, x0 + crop, y0 + crop)).resize((box, box), Image.Resampling.NEAREST)
        px = pad + (idx % cols) * (box + pad)
        py = title_h + (idx // cols) * (box + label_h + pad)
        draw.text((px, py), name, fill="#dbe7f0", font=font(14))
        sheet.paste(patch, (px, py + label_h))
    sheet.save(path)


def diagnostic_sheet(panels, title, path, box=288, cols=4):
    items = list(panels.items())
    label_h, pad, title_h = 28, 12, 44
    rows = (len(items) + cols - 1) // cols
    width = cols * (box + pad) + pad
    height = title_h + rows * (box + label_h + pad) + pad
    sheet = Image.new("RGB", (width, height), "#0d141f")
    draw = ImageDraw.Draw(sheet)
    draw.text((pad, 11), title, fill="#65d6b9", font=font(17, True))
    for idx, (name, panel) in enumerate(items):
        im = Image.fromarray(to_u8(panel)).resize((box, box), Image.Resampling.LANCZOS)
        px = pad + (idx % cols) * (box + pad)
        py = title_h + (idx // cols) * (box + label_h + pad)
        draw.text((px, py), name, fill="#dbe7f0", font=font(14))
        sheet.paste(im, (px, py + label_h))
    sheet.save(path)


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------
def fmt(value, digits=3, suffix=""):
    if value is None:
        return "—"
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)):
            return "∞"
        return f"{float(value):.{digits}f}{suffix}"
    return f"{value}{suffix}"


def md_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(
        ["---"] + [":---:" if i else "---" for i in range(len(headers) - 1)]) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main scene evaluation
# ---------------------------------------------------------------------------
def run_scenes(args, methods):
    rows = []
    errors = []
    geometry_truth = iq.luma(slanted_rgb(128))
    geometry = iq.fit_edge(geometry_truth)[0]
    compiled = []
    for scene_idx, (name, label, rgb, gray) in enumerate(build_scenes(args.scene_size)):
        raw = mosaic(rgb, "RGGB")
        mask = masks(raw.shape, "RGGB")
        measured = np.broadcast_to(raw[..., None], (*raw.shape, 3))
        region = np.s_[8:-8, 8:-8]
        slant_region = np.s_[:, :] if name == "slanted_edge" else None
        items = [("Ground truth", display_rgb(rgb))]
        display_map = {"Ground truth": display_rgb(rgb)}
        print(f"scene {name} {rgb.shape[1]}x{rgb.shape[0]}", flush=True)
        for key, label_m, runner in methods:
            out, median_ms, _ = run_timed(runner, raw, "RGGB", repeats=args.repeats)
            out = np.asarray(out, np.float32)
            reg = slant_region if name == "slanted_edge" else region
            geo = geometry if name == "slanted_edge" else None
            stats = measure(out, rgb, reg, gray, geometry=geo)
            cfa_dev = float(np.sqrt(np.mean((out[mask] - measured[mask]) ** 2)))
            disp = display_rgb(out)
            items.append((label_m, disp))
            display_map[label_m] = disp
            rows.append({
                "scene": name, "scene_label": label, "gray_truth": bool(gray),
                "method": key, "method_label": label_m,
                "width": rgb.shape[1], "height": rgb.shape[0],
                **stats, "cfa_measured_rmse": cfa_dev,
                "median_ms": median_ms, "repeats": args.repeats,
                "ms_per_mp": median_ms * 1e6 / (rgb.shape[0] * rgb.shape[1]),
            })
        contact_sheet(items, f"{name} / 400% center {min(96, rgb.shape[0])}x{min(96, rgb.shape[1])} crop / linear RGB -> sRGB display",
                      OUT / f"contact_{name}.png")
        if name in ("zone_plate", "color_fabric", "red_blue_lines", "color_text"):
            (OUT / f"comparison_{name}.html").write_text(viewer_html(display_map), encoding="utf-8")
        if name in ("zone_plate", "bw_fabric", "color_fabric"):
            _, diag = ccd(raw, "RGGB", "clean", return_diagnostics=True)
            diagnostic_sheet(diagnostics_gallery(diag),
                             f"CCD Clean diagnostics / {name} / risk mean {diag['risk'].mean():.3f}, effective chroma scale {diag['scale'].mean():.2f}x",
                             OUT / f"diagnostics_{name}.png", box=288)
        compiled.append((name, rgb, gray, raw))
    return rows, compiled, geometry


def run_ablation(methods):
    rows = []
    labels = {m[0]: m[1] for m in methods}
    scenes = ("zone_plate", "bw_fabric", "bw_text", "edges_waves")
    all_scenes = {n: (rgb, gray) for n, _, rgb, gray in build_scenes(256)}
    variants = []
    for preset in ("clean", "extreme"):
        cfg = PRESETS[preset]
        aa_sigma = 1.0 if preset == "clean" else 1.15
        rawpre = replace(cfg, aa_sigma=aa_sigma)
        variants += [
            (f"ccd_{preset}", preset, "full", cfg, False),
            (f"ccd_{preset}_no_residual", preset, "residual_off", replace(cfg, residual_passes=0), False),
            (f"ccd_{preset}_no_fill", preset, "fill_off", replace(cfg, chroma_fill_gain=0.0), False),
            (f"ccd_{preset}_rawpre", preset, f"raw_prefilter_sigma_{aa_sigma:g}", rawpre, True),
            (f"ccd_{preset}_rawpre_no_residual", preset, "raw_prefilter_residual_off",
             replace(rawpre, residual_passes=0), True),
            (f"ccd_{preset}_rawpre_no_fill", preset, "raw_prefilter_fill_off",
             replace(rawpre, chroma_fill_gain=0.0), True),
        ]
    for scene_name in scenes:
        rgb, gray = all_scenes[scene_name]
        raw = mosaic(rgb, "RGGB")
        for key, preset, desc, cfg, aa in variants:
            out = ccd(raw, "RGGB", preset, aa=aa, config=cfg)
            stats = measure(out, rgb, np.s_[8:-8, 8:-8], gray)
            rows.append({"scene": scene_name, "variant": key, "preset": preset,
                         "description": desc, **stats})
    return rows


# ---------------------------------------------------------------------------
# Sine sweep
# ---------------------------------------------------------------------------
def run_sine(args, methods):
    selected = [(k, l, f) for k, l, f in methods if k in SINE_METHOD_KEYS]
    if args.quick:
        angles, freqs, noises = (0, 45), (.10, .25, .45), (0.0, .01)
    else:
        angles, freqs, noises = (0, 30, 45, 67), (.10, .20, .30, .40, .45), (0.0, .01)
    rows = []
    size = args.sweep_size
    border = 10
    region = np.s_[border:-border, border:-border]
    cond = 0
    for kind in ("gray", "color"):
        for angle in angles:
            for freq in freqs:
                for pattern in PATTERNS:
                    for noise in noises:
                        cond += 1
                        rgb = sine_image(size, freq, angle, kind)
                        raw = mosaic(rgb, pattern)
                        if noise:
                            raw = raw + np.random.default_rng(20261217 + cond).normal(
                                0, noise, raw.shape).astype(np.float32)
                        for key, label, runner in selected:
                            out = np.asarray(runner(raw, pattern), np.float32)
                            stats = measure(out, rgb, region, gray_truth=(kind == "gray"))
                            rows.append({"kind": kind, "angle_deg": angle, "freq_cy_px": freq,
                                         "phase": pattern, "noise_sigma": noise,
                                         "method": key, "method_label": label, **stats})
    return rows, {"angles": list(angles), "freqs": list(freqs), "noises": list(noises),
                  "size": size, "phases": list(PATTERNS)}


# ---------------------------------------------------------------------------
# Built-in real RAW chart (no ground truth)
# ---------------------------------------------------------------------------
def proxy_metrics(rgb, region):
    o = np.asarray(rgb[region], np.float64)
    co = chroma(o)
    hp_c = co - gaussian_filter(co, (3, 3, 0), mode="mirror")
    low_c = gaussian_filter(co, (8, 8, 0), mode="mirror")
    yo = luma(o)
    hp_y = yo - gaussian_filter(yo, 2.0, mode="mirror")
    return {
        "mean_luma": float(yo.mean()),
        "luma_hf_rms": float(np.sqrt(np.mean(hp_y * hp_y))),
        "chroma_hf_rms": float(np.sqrt(np.mean(np.sum(hp_c * hp_c, axis=-1)))),
        "low_chroma_rms": float(np.sqrt(np.mean(np.sum(low_c * low_c, axis=-1)))),
        "chroma_rms": float(np.sqrt(np.mean(np.sum(co * co, axis=-1)))),
    }


def run_real_raw(args, methods):
    frame = sample_frame().crop(640, 336, 512)
    cfg = PipelineConfig()
    wb, _ = prepare(frame, cfg)
    region = np.s_[16:-16, 16:-16]
    rows = []
    items = []
    display_map = {}
    selected = [m for m in methods if m[0] in ("bilinear", "mhc", "ahd", "menon", "v3", "v4",
                                               "ccd_balanced", "ccd_clean", "ccd_extreme",
                                               "ccd_clean_cfa")]
    print("real RAW sample ROI 512x512", flush=True)
    for key, label, runner in selected:
        out, median_ms, _ = run_timed(runner, wb, frame.pattern, repeats=args.repeats)
        out = np.asarray(out, np.float32)
        linear = out @ frame.ccm.T
        disp = render(linear, cfg)
        items.append((label, disp))
        display_map[label] = disp
        row = {"method": key, "method_label": label, **proxy_metrics(out, region),
               "median_ms": median_ms, "repeats": args.repeats,
               "mean_risk": None, "high_risk_fraction": None, "mean_effective_scale": None,
               "mean_olpf_sigma": None, "mean_suppressed_chroma": None,
               "mean_chroma_fill_mix": None, "mean_residual_chroma_mix": None,
               "mean_residual_luma_mix": None}
        if key.startswith("ccd_"):
            _, diag = ccd(wb, frame.pattern, "clean" if key == "ccd_clean" else key.split("_")[1],
                          preserve_cfa=(key == "ccd_clean_cfa"), return_diagnostics=True)
            summ = ccd_summary(diag)
            row.update(mean_risk=summ["mean_risk"], high_risk_fraction=summ["high_risk_fraction"],
                       mean_effective_scale=summ["mean_effective_scale"],
                       mean_olpf_sigma=summ["mean_olpf_sigma"],
                       mean_suppressed_chroma=summ["mean_suppressed_chroma"],
                       mean_chroma_fill_mix=summ["mean_chroma_fill_mix"],
                       mean_residual_chroma_mix=summ["mean_residual_chroma_mix"],
                       mean_residual_luma_mix=summ["mean_residual_luma_mix"])
        rows.append(row)
    sony = sample_sony()[336:848, 640:1152]
    items.append(("Sony Edit / aligned reference (not truth)", sony))
    display_map["Sony Edit (aligned reference, not truth)"] = sony
    contact_sheet(items, "DSC05852 real RAW / 512x512 center ROI / 400% center 96x96 crop / Sony reference is display-only",
                  OUT / "contact_real_raw.png")
    (OUT / "comparison_real_raw.html").write_text(viewer_html(display_map), encoding="utf-8")
    _, diag = ccd(wb, frame.pattern, "clean", return_diagnostics=True)
    summ = ccd_summary(diag)
    diagnostic_sheet(diagnostics_gallery(diag, display=render(ccd(wb, frame.pattern, "clean") @ frame.ccm.T, cfg)),
                     f"CCD Clean diagnostics / real RAW DSC05852 512x512 ROI / risk mean {summ['mean_risk']:.3f}, effective chroma scale {summ['mean_effective_scale']:.2f}x",
                     OUT / "diagnostics_real_raw.png", box=320)
    return rows


# ---------------------------------------------------------------------------
# Markdown tables
# ---------------------------------------------------------------------------
def build_tables(args, scene_rows, ablation_rows, sine_rows, sine_meta, real_rows):
    lines = ["# CCD 实验数值表（自动生成）", "",
             "由 `python study_ccd.py` 生成。完整逐项数据见同目录 CSV / JSON；"
             "定义、结论和限制见 [README.md](README.md)。", "",
             "## 环境", "",
             f"- Python {sys.version.split()[0]} · NumPy {np.__version__} · SciPy {version('scipy')}",
             f"- 平台：{platform.platform()} · CPU：{platform.processor() or 'unknown'}",
             f"- 合成场景：{args.scene_size}×{args.scene_size}（斜边 128×128），RGGB，线性归一化，无噪声；质量指标在线性 RGB 上计算，边界剔除 8 px，不预先截断。",
             f"- 计时：去马赛克单次运行，预热 1 次后取 {args.repeats} 次中位数；CPU。不计图像载入与显示。",
             "- 场景仅在 RGGB 上运行；四相位与多方向检查在正弦扫频与单元测试中覆盖。", "",
             "## 预设参数", "",
             md_table(["预设", "risk_gain", "k_chroma", "low_collapse", "low_start", "chroma_collapse", "risk_close", "luma_close", "olpf_scale", "olpf_mix", "olpf_lo", "olpf_hi", "aa_sigma (可选 AA)"],
                      [[name, *[fmt(getattr(PRESETS[name], k), 2) for k in ("risk_gain", "k_chroma", "low_collapse", "low_start", "chroma_collapse", "risk_close", "luma_close", "olpf_scale", "olpf_mix", "olpf_lo", "olpf_hi", "aa_sigma")]]
                       for name in ("balanced", "clean", "extreme")]), "",
             "### 视觉优先新增参数", "",
             md_table(["预设", "mid_chroma_gain", "luma_moire_gain", "chroma_fill_gain", "residual_passes", "residual_chroma_mix", "residual_luma_mix", "residual_luma_sigma", "base_keep_sigma"],
                      [[name, fmt(PRESETS[name].mid_chroma_gain, 2), fmt(PRESETS[name].luma_moire_gain, 2),
                        fmt(PRESETS[name].chroma_fill_gain, 2), PRESETS[name].residual_passes,
                        fmt(PRESETS[name].residual_chroma_mix, 2), fmt(PRESETS[name].residual_luma_mix, 2),
                        fmt(PRESETS[name].residual_luma_sigma, 2), fmt(PRESETS[name].base_keep_sigma, 1)]
                       for name in ("balanced", "clean", "extreme")]), ""]

    by_scene = {}
    for r in scene_rows:
        by_scene.setdefault(r["scene"], []).append(r)
    lines += ["## 分场景质量对照", "",
              "指标定义：PSNR/SSIM 对真值；**伪色 RMSE** 仅在灰度真值场景有意义，为输出色度 (R−G, B−G) 的联合 RMS；"
              "**伪色 P95/P99** 为像素色度幅值分位数；**色度 HF 残差** 为色度误差去除 σ=8 低通后的高频 RMS；"
              "**色度 RMSE** 为输出色度减真值色度的联合 RMS；**低频色保留率** = 1 − ‖低通(色度误差)‖/‖低通(真值色度)‖；"
              "**色度增益** 为输出色度在真值色度上的投影系数；**低频色误差** 为 σ=8 低通色度误差 RMS；"
              "**亮度 RMSE** 为 Y 误差 RMS（含残余亮度摩尔纹与细节损失）；**亮度 HF 保留** 为 σ=2 高通亮度能量相对真值的比值；"
              "**低频亮度保留率** = 1 − ‖σ12 低通(Y误差)‖/‖σ12 低通(Y真值)‖，衡量大面积明暗与对比度是否保持；"
              "**CFA 偏差** 为最终输出在 CFA 实测点相对 RAW 实测值的 RMS。", ""]
    for name, group in by_scene.items():
        gray = group[0]["gray_truth"]
        lines.append(f"### {name} · {group[0]['scene_label']}（{'灰度真值' if gray else '彩色真值'}）")
        lines.append("")
        if name == "slanted_edge":
            headers = ["算法", "PSNR↑", "SSIM↑", "色度 RMSE↓", "伪色 RMSE↓", "亮度 RMSE↓", "MTF50 cy/px↑", "亮度 HF 保留", "CFA 偏差↓", "ms↓"]
            rows = [[r["method_label"], fmt(r["psnr_db"], 2), fmt(r["ssim"], 4), fmt(r["chroma_rmse"], 4),
                     fmt(r["pseudo_rmse"], 4), fmt(r["luma_moire_rmse"], 4), fmt(r["mtf50_cy_px"], 3),
                     fmt(r["luma_hf_retention"], 3), fmt(r["cfa_measured_rmse"], 4), fmt(r["median_ms"], 1)] for r in group]
        elif gray:
            headers = ["算法", "PSNR↑", "SSIM↑", "伪色 RMSE↓", "伪色 P95↓", "伪色 P99↓", "色度 HF 残差↓", "亮度 RMSE↓", "亮度 HF 保留", "低频亮度保留", "CFA 偏差↓", "ms↓"]
            rows = [[r["method_label"], fmt(r["psnr_db"], 2), fmt(r["ssim"], 4), fmt(r["pseudo_rmse"], 4),
                     fmt(r["pseudo_p95"], 4), fmt(r["pseudo_p99"], 4), fmt(r["chroma_hf_rmse"], 4),
                     fmt(r["luma_moire_rmse"], 4), fmt(r["luma_hf_retention"], 3),
                     fmt(r["luma_lowfreq_retention"], 3),
                     fmt(r["cfa_measured_rmse"], 4), fmt(r["median_ms"], 1)] for r in group]
        else:
            headers = ["算法", "PSNR↑", "SSIM↑", "色度 RMSE↓", "色度 HF 残差↓", "低频色误差↓", "低频色保留率↑", "色度增益", "亮度 RMSE↓", "亮度 HF 保留", "低频亮度保留", "CFA 偏差↓", "ms↓"]
            rows = [[r["method_label"], fmt(r["psnr_db"], 2), fmt(r["ssim"], 4), fmt(r["chroma_rmse"], 4),
                     fmt(r["chroma_hf_rmse"], 4), fmt(r["lowfreq_color_error"], 4),
                     fmt(r["lowfreq_color_retention"], 3), fmt(r["chroma_gain"], 3),
                     fmt(r["luma_moire_rmse"], 4), fmt(r["luma_hf_retention"], 3),
                     fmt(r["luma_lowfreq_retention"], 3),
                     fmt(r["cfa_measured_rmse"], 4), fmt(r["median_ms"], 1)] for r in group]
        lines += [md_table(headers, rows), ""]

    # Ablation
    if ablation_rows:
        lines += ["## 消融：残差清理、颜色填充与 RAW 预滤波（256×256）", "",
                  "clean / extreme 各自比较完整版、关闭残差清理（residual_passes=0）、关闭邻域颜色填充（chroma_fill_gain=0），"
                  "以及开启 CFA 感知 RAW 子格预滤波（aa=True，sigma 1.0 / 1.15）及其与残差/填充的组合。", ""]
        for scene in ("zone_plate", "bw_fabric", "bw_text", "edges_waves"):
            group = [r for r in ablation_rows if r["scene"] == scene]
            if not group:
                continue
            gray = True
            headers = ["变体", "PSNR↑", "伪色 RMSE↓", "色度 RMSE↓", "色度 HF 残差↓", "亮度 RMSE↓", "亮度 HF 保留", "低频亮度保留"]
            rows = [[r["variant"], fmt(r["psnr_db"], 2), fmt(r["pseudo_rmse"], 4), fmt(r["chroma_rmse"], 4),
                     fmt(r["chroma_hf_rmse"], 4), fmt(r["luma_moire_rmse"], 4), fmt(r["luma_hf_retention"], 3),
                     fmt(r["luma_lowfreq_retention"], 3)] for r in group]
            lines += [f"### {scene}", "", md_table(headers, rows), ""]

    # Sine sweep pivots
    if sine_rows:
        lines += ["## 正弦波扫频（不同方向、频率、CFA 相位与噪声）", "",
                  f"尺寸 {sine_meta['size']}×{sine_meta['size']}，边缘剔除 10 px；角度 {sine_meta['angles']}°，频率 {sine_meta['freqs']} cy/px，"
                  f"CFA 相位 {sine_meta['phases']}，噪声 σ {sine_meta['noises']}。每格为所有角度与四相位等权平均。", ""]
        methods = [k for k in SINE_METHOD_KEYS]
        labels = {r["method"]: r["method_label"] for r in sine_rows}
        for kind, metric, title, note in (
            ("gray", "pseudo_rmse", "灰度正弦 · 伪色 RMSE（越低越好）", "真值为中性灰；输出色度 (R−G,B−G) 联合 RMS。"),
            ("gray", "pseudo_p99", "灰度正弦 · 伪色 P99（越低越好）", "每条件先取像素 99 分位，再对角度与相位平均。"),
            ("color", "chroma_gain", "彩色正弦 · 色度增益（1 = 同相幅度保持）", "真值与输出色差投影系数；接近 0 表示真实色度被抹去，未与色度 RMSE 配对时不能单独解读。"),
            ("color", "chroma_rmse", "彩色正弦 · 色度 RMSE（越低越好）", "带符号色度误差联合 RMS。"),
        ):
            for noise in sine_meta["noises"]:
                lines += [f"### {title} · 噪声 σ={noise:g}", "", note, ""]
                header = ["算法"] + [f"{f:.2f} cy/px" for f in sine_meta["freqs"]]
                table = []
                for m in methods:
                    cells = []
                    for f in sine_meta["freqs"]:
                        vals = [r[metric] for r in sine_rows if r["kind"] == kind and r["noise_sigma"] == noise
                                and r["method"] == m and abs(r["freq_cy_px"] - f) < 1e-9 and r[metric] is not None]
                        cells.append(fmt(float(np.mean(vals)), 3) if vals else "—")
                    table.append([labels.get(m, m)] + cells)
                lines += [md_table(header, table), ""]
        # per-angle table at a chosen frequency, gray, noise 0
        f0 = .30 if .30 in sine_meta["freqs"] else sine_meta["freqs"][len(sine_meta["freqs"]) // 2]
        lines += [f"### 灰度正弦 · 各角度伪色 RMSE（f={f0:.2f} cy/px，噪声 σ=0）", ""]
        header = ["算法"] + [f"{a}°" for a in sine_meta["angles"]]
        table = []
        for m in methods:
            cells = []
            for a in sine_meta["angles"]:
                vals = [r["pseudo_rmse"] for r in sine_rows if r["kind"] == "gray" and r["noise_sigma"] == 0
                        and r["method"] == m and abs(r["freq_cy_px"] - f0) < 1e-9 and r["angle_deg"] == a]
                cells.append(fmt(float(np.mean(vals)), 4) if vals else "—")
            table.append([labels.get(m, m)] + cells)
        lines += [md_table(header, table), ""]
        # phase table
        a0 = 30 if 30 in sine_meta["angles"] else sine_meta["angles"][1]
        lines += [f"### 灰度正弦 · 四相位伪色 RMSE（f={f0:.2f} cy/px，{a0}°，噪声 σ=0）", ""]
        header = ["算法"] + list(sine_meta["phases"])
        table = []
        for m in methods:
            cells = []
            for phase in sine_meta["phases"]:
                vals = [r["pseudo_rmse"] for r in sine_rows if r["kind"] == "gray" and r["noise_sigma"] == 0
                        and r["method"] == m and abs(r["freq_cy_px"] - f0) < 1e-9 and r["angle_deg"] == a0 and r["phase"] == phase]
                cells.append(fmt(float(vals[0]), 4) if vals else "—")
            table.append([labels.get(m, m)] + cells)
        lines += [md_table(header, table), ""]

    if real_rows:
        lines += ["## 内置实拍 RAW 标靶（DSC05852，512×512 ROI，无配对真值）", "",
                  "无可比真值：不报告 PSNR/SSIM/颜色保留率。色度高频能量、亮度高频能量越低不一定越好（真实细节也会贡献）；需结合接触表、诊断图和交互页判断。", ""]
        headers = ["算法", "平均亮度", "亮度 HF RMS", "色度 HF RMS", "低频色度 RMS", "色度 RMS", "风险均值", "高风险占比", "平均色度尺度", "OLPF σ", "ms↓"]
        rows = [[r["method_label"], fmt(r["mean_luma"], 4), fmt(r["luma_hf_rms"], 4), fmt(r["chroma_hf_rms"], 4),
                 fmt(r["low_chroma_rms"], 4), fmt(r["chroma_rms"], 4),
                 fmt(r["mean_risk"], 3) if r["mean_risk"] is not None else "—",
                 fmt(100 * r["high_risk_fraction"], 1, "%") if r["high_risk_fraction"] is not None else "—",
                 fmt(r["mean_effective_scale"], 2, "×") if r["mean_effective_scale"] is not None else "—",
                 fmt(r["mean_olpf_sigma"], 2) if r["mean_olpf_sigma"] is not None else "—",
                 fmt(r["median_ms"], 1)] for r in real_rows]
        lines += [md_table(headers, rows), ""]

    lines += ["## 文件索引", "",
              "- `scores.csv`：10 场景 × 15 方法逐项数据。",
              "- `sine_sweep.csv`：正弦扫频逐条件数据。",
              "- `real_raw.csv`：实拍 RAW 代理指标。",
              "- `ablation.csv`：残差清理 / 颜色填充 / RAW 预滤波消融。",
              "- `summary.json`：环境、参数与关键汇总。",
              "- `contact_*.png`、`diagnostics_*.png`、`comparison_*.html`：对照图与交互页。", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
def write_csv(path, rows):
    if not rows:
        return
    keys = []
    for row in rows:
        for k in row:
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scene-size", type=int, default=256)
    p.add_argument("--sweep-size", type=int, default=96)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--quick", action="store_true", help="Reduced scenes/scenes/sweep for a fast smoke run")
    p.add_argument("--skip-sweep", action="store_true")
    p.add_argument("--skip-real", action="store_true")
    p.add_argument("--skip-ablation", action="store_true")
    args = p.parse_args()
    if args.quick:
        args.scene_size = 128
        args.sweep_size = 80
        if args.repeats > 1:
            args.repeats = 1
    if args.scene_size < 64:
        p.error("scene-size must be >= 64")
    OUT.mkdir(parents=True, exist_ok=True)
    methods = build_methods()
    start = perf_counter()
    scene_rows, _, _ = run_scenes(args, methods)
    write_csv(OUT / "scores.csv", scene_rows)
    ablation_rows = [] if args.skip_ablation else run_ablation(methods)
    write_csv(OUT / "ablation.csv", ablation_rows)
    sine_rows, sine_meta = ([], None)
    if not args.skip_sweep:
        sine_rows, sine_meta = run_sine(args, methods)
        write_csv(OUT / "sine_sweep.csv", sine_rows)
    real_rows = [] if args.skip_real else run_real_raw(args, methods)
    write_csv(OUT / "real_raw.csv", real_rows)
    (OUT / "tables.md").write_text(build_tables(args, scene_rows, ablation_rows, sine_rows,
                                                sine_meta or {}, real_rows), encoding="utf-8")
    summary = {
        "environment": {"python": sys.version, "platform": platform.platform(),
                        "cpu": platform.processor(), "numpy": np.__version__,
                        "scipy": version("scipy"), "skimage": version("scikit-image")},
        "args": vars(args),
        "presets": {k: asdict(v) for k, v in PRESETS.items()},
        "scenes": [{"scene": r["scene"], "method": r["method"], "psnr_db": r["psnr_db"],
                    "ssim": r["ssim"], "pseudo_rmse": r["pseudo_rmse"],
                    "chroma_rmse": r["chroma_rmse"], "chroma_gain": r["chroma_gain"],
                    "lowfreq_color_retention": r["lowfreq_color_retention"],
                    "luma_moire_rmse": r["luma_moire_rmse"],
                    "luma_lowfreq_retention": r["luma_lowfreq_retention"],
                    "median_ms": r["median_ms"]} for r in scene_rows],
        "sine_conditions": len(sine_rows),
        "elapsed_sec": perf_counter() - start,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved CCD study to {OUT} in {perf_counter() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
