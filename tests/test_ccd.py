from dataclasses import replace
from io import BytesIO
import json
from zipfile import ZipFile

import numpy as np
import pytest

from mini_isp.algorithms import PATTERNS, algorithm_info, demosaic, masks, mosaic
from scipy.ndimage import gaussian_filter

from mini_isp.ccd import (CCD_METHODS, PRESETS, ccd, ccd_from_method,
                          ccd_method_info, ccd_summary, chroma_level,
                          diagnostics_gallery, phase_superpixels, raw_prefilter)
from mini_isp.export import experiment_zip
from mini_isp.pipeline import PipelineConfig, process
from mini_isp.sources import synthetic_frame, synthetic_rgb


def _chroma(rgb):
    return rgb[..., [0, 2]] - rgb[..., 1:2]


def measure_psnr(out, truth):
    e = out[8:-8, 8:-8].astype(np.float64) - truth[8:-8, 8:-8].astype(np.float64)
    return float(-10 * np.log10(np.mean(e * e) + 1e-12))


def _gray_wave(size=128, freq=.35, angle=30.0, noise=0.0, seed=7):
    y, x = np.indices((size, size), dtype=np.float32)
    u = x * np.cos(np.deg2rad(angle)) + y * np.sin(np.deg2rad(angle))
    s = .5 + .32 * np.sin(2 * np.pi * freq * u + .37)
    rgb = np.repeat(s[..., None], 3, axis=-1).astype(np.float32)
    if noise:
        rgb = rgb + np.random.default_rng(seed).normal(0, noise, rgb.shape).astype(np.float32)
    return rgb


@pytest.mark.parametrize("pattern", PATTERNS)
@pytest.mark.parametrize("method", CCD_METHODS)
def test_ccd_constant_color_odd_shapes_and_cfa_modes(pattern, method):
    yy, xx = np.mgrid[:39, :43].astype(np.float32)
    rgb = np.empty((39, 43, 3), np.float32)
    rgb[:] = [.18, .42, .75]
    raw = mosaic(rgb, pattern)
    out, diag = ccd_from_method(raw, pattern, method, return_diagnostics=True)
    assert out.dtype == np.float32 and out.shape == (*raw.shape, 3)
    assert np.isfinite(out).all()
    # Constant colour is reconstructed everywhere; no false risk is invented.
    np.testing.assert_allclose(out[8:-8, 8:-8], rgb[8:-8, 8:-8], atol=2e-5)
    assert diag["risk"].max() < 1e-5
    assert diag["scale"].min() == 1.0 and diag["scale"].max() == 1.0
    assert diag["confidence"].min() > 0.999
    assert diag["olpf_mix"].max() == 0.0
    mask = masks(raw.shape, pattern)
    measured = np.broadcast_to(raw[..., None], out.shape)
    if method.endswith("_cfa"):
        np.testing.assert_array_equal(out[mask], measured[mask])
        assert diag["preserve_cfa"] is True
    else:
        assert diag["preserve_cfa"] is False


@pytest.mark.parametrize("pattern", PATTERNS)
@pytest.mark.parametrize("preset", ("balanced", "clean", "extreme"))
@pytest.mark.parametrize("aa", (False, True))
def test_ccd_linear_ramps_are_preserved_in_interior(pattern, preset, aa):
    yy, xx = np.mgrid[:64, :68].astype(np.float32)
    rgb = np.stack([.1 + .004 * xx, .2 + .003 * yy, .1 + .002 * xx + .002 * yy], -1).astype(np.float32)
    raw = mosaic(rgb, pattern)
    out, diag = ccd(raw, pattern, preset, aa=aa, return_diagnostics=True)
    np.testing.assert_allclose(out[12:-12, 12:-12], rgb[12:-12, 12:-12], atol=2e-5)
    assert diag["risk"][12:-12, 12:-12].max() < 1e-5
    assert diag["scale"][12:-12, 12:-12].max() <= 1.0 + 1e-5


@pytest.mark.parametrize("pattern", PATTERNS)
@pytest.mark.parametrize("preset", ("balanced", "clean", "extreme"))
def test_ccd_rotation_covariance(pattern, preset):
    # Random Bayer data exercises all features; rotation maps RGGB -> GBRG etc.
    rng = np.random.default_rng(18)
    raw = rng.random((48, 52), dtype=np.float32)
    next_pattern = {"RGGB": "GBRG", "GBRG": "BGGR", "BGGR": "GRBG", "GRBG": "RGGB"}[pattern]
    a = np.rot90(ccd(raw, pattern, preset))
    b = ccd(np.rot90(raw), next_pattern, preset)
    np.testing.assert_allclose(a[12:-12, 12:-12], b[12:-12, 12:-12], atol=2e-4)


@pytest.mark.parametrize("method", CCD_METHODS)
@pytest.mark.parametrize("pattern", PATTERNS)
def test_ccd_methods_reject_nonfinite_and_dispatch_through_registry(method, pattern):
    raw = np.zeros((16, 16), np.float32)
    raw[5, 5] = np.nan
    with pytest.raises(ValueError):
        demosaic(raw, pattern, method)
    good = np.random.default_rng(4).random((21, 25), dtype=np.float32)
    out = demosaic(good, pattern, method)
    assert out.shape == (21, 25, 3) and out.dtype == np.float32 and np.isfinite(out).all()
    info = algorithm_info(method)
    assert info["experimental"] is True and info["backend"] == "NumPy/SciPy"
    assert info["precision"] == "float32"
    assert info["preserve_cfa"] == method.endswith("_cfa")


def test_ccd_invalid_arguments_raise():
    raw = np.zeros((16, 16), np.float32)
    with pytest.raises(ValueError):
        ccd(raw, "RGBG", "balanced")
    with pytest.raises(ValueError):
        ccd(raw, "RGGB", "unknown")
    with pytest.raises(ValueError):
        demosaic(raw, "RGGB", "ccd_unknown")
    with pytest.raises(ValueError):
        ccd(raw, "RGGB", config=replace(PRESETS["balanced"], base="bilinear"))


def test_ccd_diagnostics_contract_and_ranges():
    rgb = synthetic_rgb("fabric", 128)
    raw = mosaic(rgb, "GRBG")
    out, diag = ccd(raw, "GRBG", "clean", aa=True, return_diagnostics=True)
    h, w = raw.shape
    assert diag["phase_rgb"].shape == (4, h, w, 3)
    assert diag["phase_divergence"].shape == (h, w)
    assert diag["hf_energy"].shape == (h, w)
    assert diag["risk"].shape == diag["risk_luma"].shape == (h, w)
    assert diag["confidence"].shape == diag["phase_confidence"].shape == (h, w)
    assert diag["scale"].shape == (h, w)
    assert diag["chroma_residual"].shape == (h, w, 2)
    assert diag["suppressed_magnitude"].shape == (h, w)
    assert diag["hole_weight"].shape == (h, w)
    assert np.all((diag["hole_weight"] >= 0) & (diag["hole_weight"] <= 1))
    for key in ("divergence", "green", "hf", "alternation", "chroma_hf", "chroma_mid",
                "luma_moire", "luma_alias", "chroma_mag",
                "carrier", "periodic", "protection", "structure", "synergy",
                "hole_weight", "phase_spread", "v_c"):
        assert key in diag["features"] and diag["features"][key].shape == (h, w)
        assert np.isfinite(diag["features"][key]).all()
    assert np.all((diag["risk"] >= 0) & (diag["risk"] <= 1))
    assert np.all((diag["risk_luma"] >= 0) & (diag["risk_luma"] <= 1))
    assert np.all((diag["confidence"] >= 0) & (diag["confidence"] <= 1))
    assert np.all((diag["scale"] >= 1) & (diag["scale"] <= 16))
    assert np.all((diag["phase_divergence"] >= 0) & (diag["phase_divergence"] <= 1))
    assert np.all((diag["hf_energy"] >= 0) & (diag["hf_energy"] <= 1))
    assert np.isfinite(diag["chroma_residual"]).all()
    assert np.abs(diag["chroma_residual"]).max() > 1e-4
    assert diag["chroma_fill"].shape == (h, w, 2)
    assert diag["fill_mix"].shape == diag["fill_reliability"].shape == (h, w)
    assert diag["residual_risk"].shape == diag["residual_luma_risk"].shape == (h, w)
    assert diag["residual_chroma_mix"].shape == diag["residual_luma_mix"].shape == (h, w)
    for key in ("fill_mix", "fill_reliability", "residual_risk", "residual_luma_risk",
                "residual_chroma_mix", "residual_luma_mix"):
        assert np.all((diag[key] >= 0) & (diag[key] <= 1))
        assert np.isfinite(diag[key]).all()
    assert np.isfinite(diag["chroma_fill"]).all()
    assert diag["aa_sigma"] == pytest.approx(PRESETS["clean"].aa_sigma)
    panels = diagnostics_gallery(diag)
    assert len(panels) == 12
    assert sum(k.startswith("Phase ") for k in panels) == 4
    for name in ("相位色度分歧", "高频亮度能量", "摩尔纹风险图", "色度可信度",
                 "实际色度尺度 (1×–16×)", "被压制的色度残差", "残余摩尔纹风险", "最终重建"):
        assert name in panels
    for panel in panels.values():
        assert panel.shape == (h, w, 3) and panel.min() >= -1e-6 and panel.max() <= 1 + 1e-6
    summary = ccd_summary(diag)
    assert summary["preserve_cfa"] is False and summary["aa_sigma"] == pytest.approx(PRESETS["clean"].aa_sigma)
    assert 0 <= summary["mean_risk"] <= 1 and 1 <= summary["mean_effective_scale"] <= 16
    json.dumps(summary)


def test_ccd_phase_superpixel_alignment_on_constant_and_ramp():
    # Four phases of a constant field must all equal that colour once aligned.
    rgb = np.full((32, 36, 3), [.3, .5, .2], np.float32)
    raw = mosaic(rgb, "RGGB")
    phases = phase_superpixels(raw, "RGGB", aa_sigma=0.0, rgb=True)
    assert len(phases) == 4
    for p in phases:
        np.testing.assert_allclose(p["rgb"], rgb, atol=2e-7)
        np.testing.assert_allclose(p["cr"], -.2, atol=2e-7)
    # A linear ramp's phase chroma aligned to original coordinates is exact.
    yy, xx = np.mgrid[:32, :36].astype(np.float32)
    ramp = np.stack([.1 + .01 * xx, .2 + .005 * yy, .15 + .003 * xx + .004 * yy], -1).astype(np.float32)
    phases = phase_superpixels(mosaic(ramp, "BGGR"), "BGGR", aa_sigma=0.0, rgb=True)
    true_cr, true_cb = ramp[..., 0] - ramp[..., 1], ramp[..., 2] - ramp[..., 1]
    for p in phases:
        np.testing.assert_allclose(p["cr"][4:-4, 4:-4], true_cr[4:-4, 4:-4], atol=2e-5)
        np.testing.assert_allclose(p["cb"][4:-4, 4:-4], true_cb[4:-4, 4:-4], atol=2e-5)


def test_ccd_pyramid_coarse_levels_are_rotation_covariant():
    # 52 is not divisible by 8 or 16; the centred coarse grids must still map
    # onto themselves under a 90-degree rotation.
    rng = np.random.default_rng(5)
    chroma = rng.normal(0, .05, (48, 52, 2)).astype(np.float32)
    for scale in (2, 4, 8, 16):
        a = np.rot90(chroma_level(chroma, scale))
        b = chroma_level(np.rot90(chroma), scale)
        np.testing.assert_allclose(a, b, atol=2e-6)


def test_ccd_pyramid_scales_and_antialias():
    rng = np.random.default_rng(5)
    chroma = rng.normal(0, .05, (65, 71, 2)).astype(np.float32)
    levels = [chroma_level(chroma, s) for s in (1, 2, 4, 8, 16)]
    assert all(l.shape == chroma.shape and l.dtype == np.float32 for l in levels)
    assert levels[0] is not chroma
    # Coarser levels retain less high-frequency chroma energy.
    def hf_energy(x):
        return float(np.mean((x - x.mean(axis=(0, 1), keepdims=True)) ** 2))
    energies = [hf_energy(l[8:-8, 8:-8]) for l in levels]
    assert energies[0] > energies[1] > energies[2] > energies[3]
    # AA superpixels differ from raw-window superpixels on textured input.
    rgb = synthetic_rgb("fabric", 96)
    raw = mosaic(rgb, "RGGB")
    plain = ccd(raw, "RGGB", "clean", aa=False)
    aa = ccd(raw, "RGGB", "clean", aa=True)
    assert not np.allclose(plain, aa, atol=1e-4)


def test_ccd_visual_first_zone_corners_and_plain_color_guard():
    # Visual-first tuning: folded, over-saturated corner blobs of a zone plate
    # must be neutralised, while plain text and color blocks stay recognizable.
    zone = synthetic_rgb("zone", 128)
    raw = mosaic(zone, "RGGB")
    c = int(128 * .17)
    corners = np.zeros((128, 128), bool)
    corners[:c, :c] = corners[:c, -c:] = corners[-c:, :c] = corners[-c:, -c:] = True
    sl = np.s_[8:-8, 8:-8]
    mags, olpf = {}, {}
    for preset in ("balanced", "clean", "extreme"):
        out, diag = ccd(raw, "RGGB", preset, return_diagnostics=True)
        chroma_mag = np.sqrt(np.sum(_chroma(out) ** 2, axis=-1))
        mags[preset] = float(chroma_mag[corners].mean())
        olpf[preset] = float(diag["olpf_mix"][sl].mean())
        assert diag["hole_weight"][corners].mean() > 0.4
    assert mags["clean"] < .015 and mags["extreme"] < mags["clean"] < mags["balanced"]
    assert olpf["extreme"] > .3 and olpf["clean"] > .1 and olpf["balanced"] < .05

    text = synthetic_rgb("text", 256)
    raw_text = mosaic(text, "RGGB")
    clean_text = ccd(raw_text, "RGGB", "clean", return_diagnostics=True)
    extreme_text = ccd(raw_text, "RGGB", "extreme", return_diagnostics=True)
    assert clean_text[1]["luma_risk"].mean() < extreme_text[1]["luma_risk"].mean()
    # Text stays readable: Clean keeps sharp luma; Extreme is softer but not mush.
    assert measure_psnr(clean_text[0], text) > 27.5
    assert measure_psnr(extreme_text[0], text) > 22.0

    edges = synthetic_rgb("color", 256)
    raw_edges = mosaic(edges, "RGGB")
    for preset, threshold in (("balanced", .78), ("clean", .72)):
        out = ccd(raw_edges, "RGGB", preset)
        co = _chroma(out[sl].astype(np.float64))
        ct = _chroma(edges[sl].astype(np.float64))
        co_low = gaussian_filter(co, (8, 8, 0), mode="mirror")
        ct_low = gaussian_filter(ct, (8, 8, 0), mode="mirror")
        retain = 1 - np.sqrt(np.sum((co_low - ct_low) ** 2)) / np.sqrt(np.sum(ct_low ** 2))
        assert retain > threshold


def test_ccd_presets_order_pseudocolor_and_scale_on_gray_bars():
    # Near-Nyquist horizontal gray bars: AHD happens to reconstruct them, but
    # they are a classic false-colour trap for conservative demosaicers.
    rgb = _gray_wave(freq=.45, angle=0.0)
    raw = mosaic(rgb, "RGGB")
    sl = np.s_[12:-12, 12:-12]
    results = {}
    for preset in ("balanced", "clean", "extreme"):
        out, diag = ccd(raw, "RGGB", preset, return_diagnostics=True)
        c = out[sl]
        pseudo = np.sqrt(np.mean(.5 * ((c[..., 0] - c[..., 1]) ** 2 + (c[..., 2] - c[..., 1]) ** 2)))
        results[preset] = (pseudo, float(diag["risk"][sl].mean()),
                           float(diag["scale"][sl].mean()), diag)
    assert results["balanced"][0] > results["clean"][0] > results["extreme"][0]
    assert results["balanced"][0] > .015
    assert results["extreme"][0] < .006
    assert results["balanced"][1] < results["clean"][1] < results["extreme"][1]
    assert results["balanced"][2] < results["clean"][2] < results["extreme"][2]
    assert results["extreme"][2] > 8.0


def test_ccd_distinguishes_periodic_alias_from_noise_and_smooth_color():
    sl = np.s_[12:-12, 12:-12]
    wave = _gray_wave(size=128, freq=.35, angle=30.0)
    rng = np.random.default_rng(7)
    noise = np.clip(.5 + rng.normal(0, .12, (128, 128, 3)), 0, 1).astype(np.float32)
    smooth = np.empty((128, 128, 3), np.float32)
    smooth[:] = [.62, .38, .22]
    risks = {}
    for name, rgb in (("wave", wave), ("noise", noise), ("smooth", smooth)):
        out, diag = ccd(mosaic(rgb, "RGGB"), "RGGB", "clean", return_diagnostics=True)
        risks[name] = (float(diag["risk"][sl].mean()), float(diag["scale"][sl].mean()),
                       float(diag["features"]["alternation"][sl].mean()),
                       float(diag["features"]["periodic"][sl].mean()))
    assert risks["wave"][0] > .55
    assert risks["noise"][0] < .35
    assert risks["smooth"][0] < 1e-4
    assert risks["wave"][0] > 1.8 * risks["noise"][0]
    assert risks["wave"][1] > 2.5 * risks["noise"][1]
    assert risks["noise"][3] < risks["wave"][3]


def test_ccd_extreme_olpf_and_cfa_control_behaviour():
    rgb = synthetic_rgb("zone", 128)
    raw = mosaic(rgb, "RGGB")
    sl = np.s_[16:-16, 16:-16]
    out_b, diag_b = ccd(raw, "RGGB", "balanced", return_diagnostics=True)
    out_c, diag_c = ccd(raw, "RGGB", "clean", return_diagnostics=True)
    out_e, diag_e = ccd(raw, "RGGB", "extreme", return_diagnostics=True)
    # The extreme preset has the strongest luma OLPF, the balanced one the weakest.
    assert diag_b["olpf_mix"].max() <= diag_c["olpf_mix"].max() <= diag_e["olpf_mix"].max()
    assert diag_e["olpf_mix"].max() > 0.2
    assert diag_e["olpf_sigma"].max() > 1.0
    # OLPF only touches luma in high-risk areas; output differs from colour-only.
    cfg_color = replace(PRESETS["extreme"], olpf_mix=0.0)
    out_color = ccd(raw, "RGGB", config=cfg_color)
    assert not np.allclose(out_e, out_color, atol=1e-4)
    assert np.abs(out_e[sl].mean(axis=-1) - out_color[sl].mean(axis=-1)).max() > 1e-4
    # CFA control restores every measured sample exactly, non-CFA deliberately does not.
    wave_raw = mosaic(_gray_wave(freq=.45, angle=0.0), "RGGB")
    mask = masks(wave_raw.shape, "RGGB")
    kept = ccd(wave_raw, "RGGB", "extreme", preserve_cfa=True)
    dropped = ccd(wave_raw, "RGGB", "extreme", preserve_cfa=False)
    np.testing.assert_array_equal(kept[mask], np.broadcast_to(wave_raw[..., None], kept.shape)[mask])
    assert np.abs(dropped[mask] - np.broadcast_to(wave_raw[..., None], dropped.shape)[mask]).max() > 1e-3
    # Presets remain ordered in suppression on the fabric scene.
    fab = mosaic(synthetic_rgb("fabric", 128), "RGGB")
    fs = np.s_[16:-16, 16:-16]
    ch = {}
    for preset in ("balanced", "clean", "extreme"):
        o = ccd(fab, "RGGB", preset)
        c = o[fs]
        ch[preset] = np.sqrt(np.mean(.5 * ((c[..., 0] - c[..., 1]) ** 2 + (c[..., 2] - c[..., 1]) ** 2)))
    assert ch["balanced"] > ch["extreme"]


def test_ccd_residual_luma_cleanup_reduces_stripes_and_keeps_base():
    from dataclasses import replace as _replace
    fab = synthetic_rgb("fabric", 128)
    gray = np.repeat(fab.mean(-1, keepdims=True), 3, -1).astype(np.float32)
    raw = mosaic(gray, "RGGB")
    sl = np.s_[16:-16, 16:-16]
    luma_w = np.array([.2126, .7152, .0722], np.float32)
    for preset in ("clean", "extreme"):
        off = _replace(PRESETS[preset], residual_passes=0)
        out0, diag0 = ccd(raw, "RGGB", config=off, return_diagnostics=True)
        out1, diag1 = ccd(raw, "RGGB", preset, return_diagnostics=True)
        assert diag0["residual_luma_mix"].max() == 0.0
        assert diag1["residual_luma_mix"][sl].mean() > 0.1
        y0, y1 = out0 @ luma_w, out1 @ luma_w
        hf0 = np.std((y0 - gaussian_filter(y0, 2.0, mode="mirror"))[sl])
        hf1 = np.std((y1 - gaussian_filter(y1, 2.0, mode="mirror"))[sl])
        assert hf1 < 0.9 * hf0
        base0 = gaussian_filter(y0, 12.0, mode="mirror")
        base1 = gaussian_filter(y1, 12.0, mode="mirror")
        base_err = float(np.sqrt(np.mean((base1 - base0)[sl] ** 2)))
        assert base_err < 0.15 * float(np.sqrt(np.mean((base0 - base0.mean())[sl] ** 2)))
    # High-contrast text is not mistaken for moire.
    text = synthetic_rgb("text", 128)
    raw_t = mosaic(text, "RGGB")
    _, diag_t = ccd(raw_t, "RGGB", "clean", return_diagnostics=True)
    assert diag_t["residual_luma_mix"].mean() < 0.05


def test_ccd_mid_chroma_features_and_neighbourhood_colour_fill():
    from dataclasses import replace as _replace
    # Smooth constant colour must not trigger the new mid-chroma or fill paths.
    flat = np.empty((48, 48, 3), np.float32)
    flat[:] = [.42, .36, .28]
    _, diag_flat = ccd(mosaic(flat, "RGGB"), "RGGB", "clean", return_diagnostics=True)
    assert diag_flat["features"]["chroma_mid"].max() < 1e-5
    assert diag_flat["fill_mix"].max() == 0.0
    # Whole-frame gray bars have no reliable colour donors: no global hue injected.
    yy, xx = np.indices((128, 128), dtype=np.float32)
    bars = np.repeat((.5 + .32 * np.sin(2 * np.pi * .45 * xx + .37))[..., None], 3, -1).astype(np.float32)
    _, diag_bars = ccd(mosaic(bars, "RGGB"), "RGGB", "clean", return_diagnostics=True)
    assert diag_bars["fill_reliability"][12:-12, 12:-12].mean() < 0.3
    assert diag_bars["fill_mix"][12:-12, 12:-12].mean() < 0.05
    # A risky neutral-texture patch inside a coloured field borrows surrounding hue.
    size = 128
    bg = np.array([.55, .35, .25], np.float32)
    img = np.broadcast_to(bg, (size, size, 3)).copy().astype(np.float32)
    patch = np.repeat(synthetic_rgb("fabric", 48).mean(-1, keepdims=True), 3, -1).astype(np.float32) * .5
    img[40:88, 40:88] = patch
    raw = mosaic(img, "RGGB")
    out0, d0 = ccd(raw, "RGGB", config=_replace(PRESETS["clean"], chroma_fill_gain=0.0),
                   return_diagnostics=True)
    out1, d1 = ccd(raw, "RGGB", config=_replace(PRESETS["clean"], chroma_fill_gain=0.6),
                   return_diagnostics=True)
    sl = np.s_[48:80, 48:80]
    ch0 = out0[..., [0, 2]] - out0[..., 1:2]
    ch1 = out1[..., [0, 2]] - out1[..., 1:2]
    bg_ch = ch0[4:20, 4:20].mean(axis=(0, 1))
    err0 = float(np.sqrt(np.sum((ch0[sl] - bg_ch) ** 2, axis=-1)).mean())
    err1 = float(np.sqrt(np.sum((ch1[sl] - bg_ch) ** 2, axis=-1)).mean())
    assert d0["fill_mix"].max() == 0.0
    assert d1["fill_mix"][sl].mean() > 0.08
    assert d1["fill_reliability"][sl].mean() > 0.5
    assert err1 < 0.9 * err0


def test_ccd_raw_prefilter_is_cfa_aware_and_changes_aa_path():
    # Each CFA sublattice is filtered independently; constant per-colour planes
    # and linear ramps are preserved (no cross-colour mixing).
    raw = np.zeros((32, 32), np.float32)
    for cy in (0, 1):
        for cx in (0, 1):
            raw[cy::2, cx::2] = .1 + .2 * cy + .3 * cx
    pf = raw_prefilter(raw, "RGGB", 1.2)
    np.testing.assert_allclose(pf, raw, atol=1e-6)
    yy, xx = np.mgrid[:64, :68].astype(np.float32)
    rgb = np.stack([.1 + .004 * xx, .2 + .003 * yy, .1 + .002 * xx + .002 * yy], -1).astype(np.float32)
    raw_r = mosaic(rgb, "RGGB")
    pf_r = raw_prefilter(raw_r, "RGGB", .8)
    np.testing.assert_allclose(pf_r[4:-4, 4:-4], raw_r[4:-4, 4:-4], atol=2e-5)
    # AA is a real RAW-domain prefilter: it changes the result and rotation covariance holds.
    tex = mosaic(synthetic_rgb("fabric", 96), "RGGB")
    plain = ccd(tex, "RGGB", "clean", aa=False)
    aa = ccd(tex, "RGGB", "clean", aa=True)
    assert not np.allclose(plain, aa, atol=1e-4)
    rng = np.random.default_rng(18)
    rnd = rng.random((48, 52), dtype=np.float32)
    a = np.rot90(ccd(rnd, "RGGB", "clean", aa=True))
    b = ccd(np.rot90(rnd), "GBRG", "clean", aa=True)
    np.testing.assert_allclose(a[12:-12, 12:-12], b[12:-12, 12:-12], atol=2e-4)


def test_ccd_pipeline_and_export_manifest():
    frame = synthetic_frame("fabric", 96)
    cfg = PipelineConfig()
    results = {m: process(frame, cfg, m) for m in ("ccd_clean", "ccd_clean_cfa")}
    for m, r in results.items():
        assert "ccd" in r and r["ccd"]["risk"].shape == (96, 96)
        assert r["display"].shape == (96, 96, 3)
        assert r["timing"]["demosaic_ms"] > 0
    manifest = {"algorithms": {m: algorithm_info(m) for m in results}}
    with ZipFile(BytesIO(experiment_zip(frame, results, manifest))) as archive:
        info = json.loads(archive.read("experiment.json"))["algorithms"]
        assert info["ccd_clean"]["preset"] == "clean"
        assert info["ccd_clean"]["preserve_cfa"] is False
        assert info["ccd_clean_cfa"]["preserve_cfa"] is True
        assert "scales" in info["ccd_clean"] and "risk_weights" in info["ccd_clean"]
        for m, r in results.items():
            assert f"{m}/display.png" in archive.namelist()
            np.testing.assert_array_equal(
                np.load(BytesIO(archive.read(f"{m}/linear_rgb.npy"))), r["linear_rgb"])
