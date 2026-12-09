"""Adapters to Colour Demosaicing and OpenCV; no hidden WB, CCM or tone mapping.

OpenCV quantizes missing-color estimation. An affine map covers the actual ROI
range, including negatives and over-white values; measured samples are restored
exactly. VNG's 8-bit quantization and saturation remain part of its result.
"""
import numpy as np


def menon(raw,pattern,refine=True):
    from colour_demosaicing import demosaicing_CFA_Bayer_Menon2007
    from .algorithms import validate
    raw,mask=validate(raw,pattern)
    halo=8
    padded=np.pad(raw,halo,mode="reflect")
    out=demosaicing_CFA_Bayer_Menon2007(padded,pattern,refining_step=refine)
    out=out[halo:-halo,halo:-halo].astype(np.float32)
    return np.where(mask,raw[...,None],out)


def menon_refined(raw,pattern="RGGB"):
    return menon(raw,pattern,True)


def menon_unrefined(raw,pattern="RGGB"):
    return menon(raw,pattern,False)


def opencv_demosaic(raw,pattern,variant):
    import cv2
    from .algorithms import validate
    raw,mask=validate(raw,pattern)
    if variant not in ("EA","VNG"):
        raise ValueError("Unsupported OpenCV demosaic variant.")
    bits=8 if variant=="VNG" else 16
    maximum=(1<<bits)-1
    low,high=float(raw.min()),float(raw.max())
    if high==low:
        return np.repeat(raw[...,None],3,axis=-1)
    span=high-low
    encoded=np.rint((raw.astype(np.float64)-low)*(maximum/span)).clip(0,maximum)
    encoded=encoded.astype(np.uint8 if bits==8 else np.uint16)
    halo=8  # even offset preserves all four Bayer phases, including odd shapes.
    padded=np.pad(encoded,halo,mode="reflect")
    # Explicit four-letter names prevent OpenCV's legacy two-letter ambiguity.
    code=getattr(cv2,f"COLOR_Bayer{pattern}2RGB_{variant}")
    out=cv2.demosaicing(padded,code)[halo:-halo,halo:-halo]
    decoded=(out.astype(np.float64)*(span/maximum)+low).astype(np.float32)
    return np.where(mask,raw[...,None],decoded)


def opencv_ea(raw,pattern="RGGB"):
    return opencv_demosaic(raw,pattern,"EA")


def opencv_vng(raw,pattern="RGGB"):
    return opencv_demosaic(raw,pattern,"VNG")
