"""Explicit RAW stages. No rawpy.postprocess() is used in this pipeline."""
from dataclasses import dataclass, field, asdict
from time import perf_counter

import numpy as np

from .algorithms import demosaic, masks


@dataclass
class RawFrame:
    data: np.ndarray
    pattern: str = "RGGB"
    black: tuple = (0., 0., 0., 0.)  # Spatial 2×2 order, not rawpy RGBG order.
    white: tuple = (1., 1., 1., 1.)
    wb: tuple = (1., 1., 1., 1.)
    ccm: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float32))
    reference: np.ndarray | None = None
    metadata: dict = field(default_factory=dict)

    def crop(self, x, y, size):
        # Crop origins must be even so CFA phase, black and WB tiles stay aligned.
        x, y = int(x)//2*2, int(y)//2*2
        w, h = self.data.shape[1], self.data.shape[0]
        if min(x,y) < 0 or x >= w-7 or y >= h-7:
            raise ValueError("ROI is outside the image.")
        sl = np.s_[y:min(y+size,h), x:min(x+size,w)]
        meta = {**self.metadata, "roi_origin": [x,y], "full_shape": [h,w]}
        return RawFrame(self.data[sl].copy(), self.pattern, self.black, self.white,
                        self.wb, self.ccm.copy(), None if self.reference is None else self.reference[sl].copy(), meta)


@dataclass(frozen=True)
class PipelineConfig:
    blc: bool = True
    black_offset: float = 0.
    white_balance: bool = True
    wb_rgb: tuple = (1., 1., 1.)
    exposure: float = 0.
    ccm_enabled: bool = True
    tone: str = "clip"
    transfer: str = "sRGB"
    gamma: float = 2.2
    # A user-supplied normalized, post-BLC transfer LUT. Sensor tone_curve is
    # deliberately not treated as a RAW linearization LUT.
    linear_lut: tuple | None = None
    # Optional shared display-only luma curve: Yout = exp(a) * Yin**p.
    # Used by the real RAW chart sample to approximate the Sony export's tone.
    luminance_curve: tuple | None = None


def tile_map(values, shape):
    values = np.asarray(values, np.float32)
    if values.size != 4 or not np.isfinite(values).all():
        raise ValueError("Expected four finite values in spatial 2×2 order.")
    return np.tile(values.reshape(2,2), ((shape[0]+1)//2, (shape[1]+1)//2))[:shape[0], :shape[1]]


def prepare(frame, cfg):
    raw = np.asarray(frame.data, np.float32)
    black = tile_map(np.asarray(frame.black) + cfg.black_offset, raw.shape)
    white = tile_map(frame.white, raw.shape)
    if np.any(white <= black):
        raise ValueError("White levels must be above black levels.")
    blc = np.maximum(raw-black, 0) if cfg.blc else np.maximum(raw, 0)
    linear = blc / ((white-black) if cfg.blc else white)
    if cfg.linear_lut is not None:
        lut = np.asarray(cfg.linear_lut, np.float32)
        if lut.ndim != 1 or len(lut) < 2 or not np.isfinite(lut).all() or np.any(np.diff(lut)<0):
            raise ValueError("Linearization LUT must be a finite monotonic 1D array.")
        linear = np.interp(linear, np.linspace(0,1,len(lut)), lut).astype(np.float32)
    gains = np.ones(raw.shape, np.float32)
    if cfg.white_balance:
        gains = tile_map(frame.wb, raw.shape)
        gains *= np.sum(masks(raw.shape, frame.pattern) * np.asarray(cfg.wb_rgb), axis=-1)
    wb = (linear*gains).astype(np.float32)
    return wb, {"RAW (DN)": raw, "BLC (DN)": blc, "Linear": linear, "White balance": wb}


def render(rgb, cfg):
    if cfg.luminance_curve is not None:
        curve=np.asarray(cfg.luminance_curve,np.float64)
        if curve.shape!=(2,) or not np.isfinite(curve).all() or curve[1]<=0:
            raise ValueError("Display luminance curve requires finite (log_gain, positive power).")
        lum=np.maximum(rgb@np.array([.2126,.7152,.0722],np.float32),1e-6)
        target=np.exp(curve[0])*lum**curve[1]
        rgb=rgb*(target/lum)[...,None]
    x = np.maximum(rgb * 2.**cfg.exposure, 0)
    if cfg.tone == "reinhard":
        x = x/(1+x)
    elif cfg.tone != "clip":
        raise ValueError("Unknown tone operator.")
    x = np.clip(x, 0, 1)
    if cfg.transfer == "sRGB":
        x = np.where(x <= .0031308, 12.92*x, 1.055*x**(1/2.4)-.055)
    elif cfg.transfer == "Gamma":
        if cfg.gamma <= 0:
            raise ValueError("Gamma must be positive.")
        x = x**(1/cfg.gamma)
    elif cfg.transfer != "Linear":
        raise ValueError("Unknown display transfer.")
    return np.clip(x,0,1).astype(np.float32)


def process(frame, cfg, method, checkpoint=None):
    t0 = perf_counter()
    wb, stages = prepare(frame, cfg)
    t1 = perf_counter()
    ccd_diagnostics = None
    if isinstance(method, str) and method.startswith("ccd_"):
        from .ccd import ccd_from_method
        camera_rgb, ccd_diagnostics = ccd_from_method(
            wb, frame.pattern, method, return_diagnostics=True)
    else:
        camera_rgb = demosaic(wb, frame.pattern, method, checkpoint)
    t2 = perf_counter()
    ccm = np.asarray(frame.ccm, np.float32)
    if ccm.shape != (3,3) or not np.isfinite(ccm).all():
        raise ValueError("CCM must be a finite 3×3 matrix.")
    linear_rgb = camera_rgb @ ccm.T if cfg.ccm_enabled else camera_rgb.copy()
    display = render(linear_rgb, cfg)
    t3 = perf_counter()
    stages.update({"Demosaic": camera_rgb, "CCM": linear_rgb, "Display": display})
    result = {"camera_rgb": camera_rgb, "linear_rgb": linear_rgb, "display": display,
              "stages": stages, "timing": {"prepare_ms":(t1-t0)*1000, "demosaic_ms":(t2-t1)*1000,
              "render_ms":(t3-t2)*1000, "total_ms":(t3-t0)*1000}, "config":asdict(cfg)}
    if ccd_diagnostics is not None:
        result["ccd"] = ccd_diagnostics
    return result


def expected_reference(frame, cfg):
    """Process truth with the same WB/CCM, so changing controls stays fair."""
    if frame.reference is None:
        return None
    truth = frame.reference.astype(np.float32).copy()
    if cfg.white_balance:
        spatial = np.array(frame.wb).reshape(2,2)
        gains = []
        for color in "RGB":
            idx = [i for i,c in enumerate(frame.pattern) if c==color]
            vals = spatial.ravel()[idx]
            if not np.allclose(vals, vals[0]):
                # Separate green gains destroy a unique full-resolution RGB truth.
                return None
            gains.append(vals.mean())
        truth *= np.asarray(gains)*np.asarray(cfg.wb_rgb)
    if not cfg.blc or cfg.black_offset != 0 or cfg.linear_lut is not None:
        # Sensor-domain ablations no longer match the supplied RGB truth.
        return None
    if cfg.ccm_enabled:
        truth = truth @ frame.ccm.T
    return truth
