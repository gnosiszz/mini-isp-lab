"""Standalone Windows librtprocess references for the normalized V4.1 benchmark."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from mini_isp.algorithms import PATTERNS, mosaic

OUT = Path(__file__).resolve().parent / "docs/v42-reference"
EXE = OUT / "reference.exe"
METHODS = ("RCD", "AMaZE")
REV = "9a858270acb2096e2e403d932760ee688fcac425"
SRC = "vendor/librtprocess/src"
BUILD = ["g++", "-std=c++17", "-O2", "-static", "-ffp-contract=off", f"-I{SRC}/include",
         "bridge.cc", *(f"{SRC}/demosaic/{m}.cc" for m in ("rcd", "amaze", "border")),
         "-o", EXE.name]


def build():
    env = dict(os.environ, TMPDIR=str(OUT), TEMP=str(OUT), TMP=str(OUT))
    subprocess.run(BUILD, cwd=OUT, env=env, check=True)


def _native(raw, pattern, method):
    if method not in METHODS or pattern not in PATTERNS:
        raise ValueError((method, pattern))
    a = np.asarray(raw, dtype=np.float32)
    if a.ndim != 2 or min(a.shape) < 8 or not np.isfinite(a).all() or a.min() < 0 or a.max() > 1:
        raise ValueError("Expected finite 2-D Bayer in [0, 1], at least 8 x 8")
    # Preserve CFA parity. Small frames need enough context for native border reads.
    h, w = a.shape
    dh, dw = max(64, h) - h, max(64, (w + 3) // 4 * 4) - w
    top, left = dh // 4 * 2, dw // 4 * 2
    x = np.pad(a, ((top, dh - top), (left, dw - left)), mode="reflect") if dh or dw else a
    result = subprocess.run([EXE, method, pattern, str(x.shape[1]), str(x.shape[0])],
                            input=x.tobytes(), stdout=subprocess.PIPE, check=True)
    if len(result.stdout) != 12 * x.size:
        raise RuntimeError(f"{method} output size mismatch")
    planes = np.frombuffer(result.stdout, np.float32).reshape(3, *x.shape)
    rgb = planes[:, top:top+h, left:left+w].transpose(1, 2, 0).copy()
    err = float(np.max(np.abs(mosaic(rgb, pattern) - a)))
    if not np.isfinite(rgb).all() or not err < 1e-6:
        raise RuntimeError(f"{method} {pattern} invalid output, measured error {err}")
    # AMaZE can reconstruct measured red/blue by subtraction. Remove roundoff only.
    for i, c in enumerate(pattern):
        y, x0 = divmod(i, 2)
        rgb[y::2, x0::2, "RGB".index(c)] = a[y::2, x0::2]
    return rgb, err


def reference(raw, pattern, method):
    """Return HWC linear float32 camera RGB. Call build() once if EXE is absent."""
    return _native(raw, pattern, method)[0]


def probes(method):
    flat_error = native_error = 0.
    for p in PATTERNS:
        for shape, color in (((8, 8), (.1, .3, .7)), ((65, 67), (.9, .4, .15)),
                             ((256, 256), (.025, .025, .025))):
            rgb = np.broadcast_to(np.array(color, np.float32), (*shape, 3))
            a = mosaic(rgb, p)
            a.flags.writeable = False
            out, err = _native(a, p, method)
            np.testing.assert_array_equal(mosaic(out, p), a)
            np.testing.assert_allclose(out, rgb, rtol=0, atol=1e-5)
            flat_error = max(flat_error, float(np.max(np.abs(out - rgb))))
            native_error = max(native_error, err)
    return dict(flat_cases=12, flat_max_abs=flat_error, flat_native_cfa_max_abs=native_error)


def run():
    import rawpy
    from study_v41 import RawFrame, cases, fixture, libraw, measure

    build()
    info = dict(backend="CarVac/librtprocess", revision=REV,
                source=f"https://github.com/CarVac/librtprocess/tree/{REV}",
                license="GPL-3.0 (overall), GPL-3.0-or-later kernel headers, BSL-1.0 SLEEF",
                compiler=subprocess.check_output(["g++", "--version"], text=True).splitlines()[0],
                target=subprocess.check_output(["g++", "-dumpmachine"], text=True).strip(),
                build=BUILD, executable_sha256=hashlib.sha256(EXE.read_bytes()).hexdigest(),
                python=sys.version.split()[0], numpy=np.__version__, rawpy=rawpy.__version__,
                libraw=rawpy.libraw_version, rawpy_flags=rawpy.flags,
                rawpy_algorithms={a.name: a.isSupported for a in rawpy.DemosaicAlgorithm},
                methods={m: probes(m) for m in METHODS}, fallback=False, threads=1,
                wb=[1]*4, ccm=np.eye(3).tolist(), gamma=1, output="linear camera RGB float32",
                input_range=[0, 1], seed=143, levels=15871, crop=12, patterns=PATTERNS)
    with (OUT.parent / "v41/results.csv").open(encoding="utf-8", newline="") as f:
        old = {(r["scene"], float(r["noise"]), r["pattern"]): float(r["psnr"])
               for r in csv.DictReader(f) if r["method"] == "LR-AHD"}
    rows = []
    ahd_diff = 0.
    rng = np.random.default_rng(143)
    for name, rgb, noise in cases():
        for p in PATTERNS:
            x = mosaic(rgb, p) + rng.normal(0, noise, rgb.shape[:2])
            dn = np.rint(np.clip(x, 0, 1) * 15871).astype(np.uint16)
            raw = dn.astype(np.float32) / 15871
            raw.flags.writeable = False
            digest = hashlib.sha256(raw.tobytes()).hexdigest()
            blob = fixture(RawFrame(dn + 512, p, (512,)*4, (16383,)*4))
            ahd = libraw(blob, "AHD")
            np.testing.assert_array_equal(mosaic(ahd, p), raw)
            score = measure((ahd - rgb)[12:-12, 12:-12].reshape(-1, 3))[1]
            diff = abs(score - old.pop((name, noise, p)))
            if not diff < 1e-6:
                raise RuntimeError(f"LR-AHD replay mismatch {name} {noise} {p}: {diff}")
            ahd_diff = max(ahd_diff, float(diff))
            for method in METHODS:
                out, err = _native(raw, p, method)
                np.testing.assert_array_equal(mosaic(out, p), raw)
                mse, psnr, chroma, gray = measure((out - rgb)[12:-12, 12:-12].reshape(-1, 3))
                clipped = measure((np.clip(out, 0, 1) - rgb)[12:-12, 12:-12].reshape(-1, 3))[1]
                rows.append(dict(scene=name, noise=noise, pattern=p, method=method,
                                 mse=mse, psnr=psnr, chroma=chroma, gray_rmse=gray,
                                 clipped_psnr=clipped, native_cfa_max_abs=err,
                                 out_min=out.min(), out_max=out.max(), raw_sha256=digest))
    if old or len(rows) != 240:
        raise RuntimeError("Incomplete V4.1 replay")
    info.update(ahd_replayed=120, ahd_max_psnr_diff_db=ahd_diff, rows=len(rows))
    for m in METHODS:
        group = [r for r in rows if r["method"] == m]
        info["methods"][m].update(rows=len(group), cfa_exact=True,
                                  native_cfa_max_abs=max(r["native_cfa_max_abs"] for r in group),
                                  output_range=[float(min(r["out_min"] for r in group)),
                                                float(max(r["out_max"] for r in group))])
        for noise in (0., .01):
            photos = [r for r in group[:40] if r["noise"] == noise]
            if len(photos) != 20:
                raise RuntimeError("Unexpected five-photo subset")
            info["methods"][m][f"five_photos_sigma_{noise}"] = {
                key: float(np.mean([r[key] for r in photos])) for key in ("psnr", "chroma")}
    with (OUT / "results.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "backend.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    run()
