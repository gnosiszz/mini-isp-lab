"""Exploratory slanted-edge SFR in linear light, distances in sensor pixels."""
import numpy as np
from scipy.ndimage import gaussian_filter

DIST = (np.arange(96) - 47.5) / 4
FREQ = np.arange(129) / 256


def luma(rgb):
    return rgb @ np.array([.2126, .7152, .0722], dtype=np.float32)


def fit_edge(patch, *, distances=False):
    smooth = gaussian_filter(patch.astype(float), 1)
    gy, gx = np.gradient(smooth)
    transpose = np.abs(gy).sum() > np.abs(gx).sum()
    a = smooth.T if transpose else smooth
    left, right = a[:, :5].mean(1), a[:, -5:].mean(1)
    jump = np.median(right - left)
    if abs(jump) < .025 or np.std(np.r_[left, right-jump]) > .12*abs(jump):
        raise ValueError("边缘对比度不足或两侧不平坦")
    step = np.diff(a, axis=1) * np.sign(jump)
    if np.mean(np.abs(step).sum(1)) > 1.32*abs(jump):
        raise ValueError("存在多条边缘或纹理")
    rows = np.arange(len(a))
    peak = step.argmax(1)
    cols = np.arange(step.shape[1]) + .5
    weights = step.clip(0) * (abs(cols-peak[:, None]) < 6)
    centers = (weights @ cols) / weights.sum(1).clip(1e-9)
    slope, offset = np.polyfit(rows, centers, 1)
    line = slope*rows + offset
    angle = np.degrees(np.arctan(slope))
    residual = np.std(centers-line)
    if not 2 <= abs(angle) <= 22 or residual > .35:
        raise ValueError("请选择偏离水平或竖直 2°–22° 的直边")
    if min(line.min(), a.shape[1]-1-line.max()) < 13:
        raise ValueError("请将斜边移至框中央")
    d = (np.arange(a.shape[1])-line[:, None])*np.sign(jump)/np.hypot(1, slope)
    bins = np.floor((d.T if transpose else d)*4+48).astype(int)
    valid = (bins >= 0) & (bins < 96)
    count = np.bincount(bins[valid], minlength=96)
    if count.min() < 2:
        raise ValueError("采样相位不足，请扩大选区")
    geometry = (bins, valid, count)
    if distances:
        geometry += (d.T if transpose else d,)
    return geometry, angle, transpose, abs(jump)/(1+residual)


def locate(image, size):
    best = None
    for y in range(8, image.shape[0]-size-7, size//4):
        for x in range(8, image.shape[1]-size-7, size//4):
            patch = image[y:y+size, x:x+size]
            if max(abs(np.mean(patch[:, 0]-patch[:, -1])),
                   abs(np.mean(patch[0]-patch[-1]))) < .025:
                continue
            try:
                score = fit_edge(patch)[-1]
            except ValueError:
                continue
            if best is None or score > best[0]:
                best = score, x, y
    return best and best[1:]


def measure(patch, geometry, picture_height=None):
    bins, valid, count = geometry
    esf = np.bincount(bins[valid], weights=patch[valid])/count
    return measure_esf(esf, picture_height)


def measure_esf(esf, picture_height=None):
    esf = np.array(esf, dtype=float, copy=True)
    esf -= esf[:12].mean()
    if esf[-12:].mean() < .01:
        raise ValueError("亮暗平台差不足")
    esf /= esf[-12:].mean()
    lsf = np.gradient(esf, .25)
    spectrum = abs(np.fft.rfft(lsf*np.hamming(len(lsf)), 1024))[:len(FREQ)]
    if spectrum[0] < 1e-6:
        raise ValueError("无法归一化频率响应")
    mtf = spectrum/spectrum[0]/np.sinc(FREQ/2)

    def crossing(level):
        hits = np.flatnonzero(mtf <= level)
        if not hits.size:
            return None
        i = hits[0]
        return np.interp(level, mtf[i-1:i+1][::-1], FREQ[i-1:i+1][::-1])

    stats = {"MTF50 (cy/px)": crossing(.5), "MTF10 (cy/px)": crossing(.1),
             "MTF @ 0.5": mtf[-1], "过冲 %": max(0., esf.max()-1)*100,
             "下冲 %": max(0., -esf.min())*100}
    if picture_height is not None:
        for level in (50, 10):
            f = stats[f"MTF{level} (cy/px)"]
            stats[f"MTF{level} (LW/PH)"] = None if f is None else 2*f*picture_height
    return stats, (esf, lsf, mtf)


def chroma(rgb, truth):
    delta = rgb if truth is None else rgb-truth
    return np.hypot(delta[..., 0]-delta[..., 1], delta[..., 2]-delta[..., 1])/np.sqrt(2)


def power_spectrum(patch):
    y, x = np.indices(patch.shape)
    design = np.stack((x.ravel(), y.ravel(), np.ones(patch.size)), axis=1)
    plane = design @ np.linalg.lstsq(design, patch.ravel(), rcond=None)[0]
    residual = patch-plane.reshape(patch.shape)
    window = np.outer(np.hanning(len(y)), np.hanning(x.shape[1]))
    power = abs(np.fft.fftshift(np.fft.fft2(residual*window)))**2/(window**2).sum()
    return residual.std(), power
