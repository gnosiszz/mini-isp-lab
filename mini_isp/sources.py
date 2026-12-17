"""Synthetic stress scenes, inverse-sRGB remosaicing and real Bayer RAW import."""
from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .algorithms import mosaic
from .pipeline import RawFrame

SCENES = {"fabric":"织物 / Fine weave", "edges":"斜边 / Slanted edges",
          "zone":"频率 / Zone plate", "color":"色彩 / Color edges",
          "text":"小字标靶 / Sonnet 18"}


# William Shakespeare, Sonnet 18, lines 1–4 (public domain).
QUATRAIN = (
    "Shall I compare thee to a summer's day?",
    "Thou art more lovely and more temperate.",
    "Rough winds do shake the darling buds of May,",
    "And summer's lease hath all too short a date.",
)


def text_chart(size):
    """Fixed source-pixel type sizes. Integrate glyph coverage before CFA sampling."""
    scale = 4
    tile = Image.new("L", (512*scale, 512*scale), 245)
    draw = ImageDraw.Draw(tile)
    for i, px in enumerate((14, 12, 10, 9, 8, 7)):
        top = 4 + i*84
        ink, paper = (245, 6) if i % 2 else (6, 245)
        draw.rectangle((0, top*scale, tile.width-1, (top+84)*scale-1), fill=paper)
        font = ImageFont.load_default(size=px*scale)
        label = ImageFont.load_default(size=10*scale)
        draw.text((20*scale, (top+42)*scale), f"{px} px", font=label, fill=ink, anchor="lm")
        for j, line in enumerate(QUATRAIN):
            y = top+42+(j-1.5)*(px+4)
            draw.text((256*scale, int(y*scale)), line, font=font, fill=ink, anchor="mm")
    coverage = np.asarray(tile.resize((512, 512), Image.Resampling.BOX), dtype=np.float32)
    # Keep the same center detail at every ROI size, without rescaling strokes.
    idx = (np.arange(size)-size//2+256) % 512
    return np.repeat((coverage[np.ix_(idx, idx)]/255)[..., None], 3, axis=2)



def synthetic_rgb(scene="fabric", size=512, seed=17):
    if scene == "text":
        return text_chart(size)
    yy, xx = np.mgrid[:size,:size].astype(np.float32)
    x, y = xx/size, yy/size
    if scene == "fabric":
        # Chirped woven threads and diagonal bundles intentionally exceed Nyquist.
        u = x+.24*y
        v = y-.18*x
        a = np.sin(2*np.pi*(12*u+size*.23*u*u))
        b = np.sin(2*np.pi*(9*v+size*.19*v*v))
        lum = np.clip(.43+.19*a+.19*b+.1*a*b, .02,.95)
        tint = np.stack([.90+.08*x, .95-.08*y, .87+.1*y],-1)
        rgb = lum[...,None]*tint
    elif scene == "edges":
        edge = np.clip((x-.31-.37*y)*size/1.2+.5,0,1)
        line = .5+.43*np.tanh(5*np.sin(2*np.pi*(11*x+29*y)))
        lum = np.where(x<.62, .05+.88*edge, line)
        rgb = np.repeat(lum[...,None],3,-1)
    elif scene == "zone":
        r2 = (x-.5)**2+(y-.5)**2
        lum = .48+.43*np.cos(2*np.pi*size*.62*r2)
        rgb = np.repeat(lum[...,None],3,-1)
    elif scene == "color":
        colors = np.array([[.85,.08,.03],[.04,.7,.12],[.05,.16,.85],
                           [.85,.65,.04],[.15,.65,.7],[.7,.09,.5]], np.float32)
        ids = np.floor((x+.3*y)*12).astype(int)%len(colors)
        rgb = colors[ids]*(.75+.2*np.sin(2*np.pi*(y*17+x*9)))[...,None]
    else:
        raise ValueError("Unknown synthetic scene.")
    return np.clip(rgb,0,1).astype(np.float32)


def synthetic_frame(scene="fabric", size=512, pattern="RGGB", noise=0., seed=17):
    rgb = synthetic_rgb(scene,size,seed)
    raw = mosaic(rgb,pattern)
    if noise:
        rng = np.random.default_rng(seed)
        # Approximate heteroscedastic shot + read noise in normalized linear space.
        raw = raw + rng.normal(size=raw.shape)*noise*np.sqrt(np.maximum(raw,0)+.01)
    black, white = 512., 16383.
    data = np.rint(np.clip(raw,0,1)*(white-black)+black).astype(np.uint16)
    return RawFrame(data,pattern,(black,)*4,(white,)*4,reference=rgb,
                    metadata={"source":"synthetic", "scene":scene,"name":SCENES[scene],
                              "noise":noise,"bit_depth":14,"seed":seed,
                              "ccm_note":"Identity: synthetic linear sRGB sensor"})


def image_frame(content, pattern="RGGB", max_side=1536):
    with Image.open(BytesIO(content)) as im:
        im = im.convert("RGB")
        if max_side is not None:
            im.thumbnail((max_side,max_side), Image.Resampling.LANCZOS)
        if min(im.size)<8:
            raise ValueError("Image must be at least 8×8.")
        x = np.arange(256, dtype=np.float32)/255
        lut = np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
        rgb = lut[np.asarray(im)]
    return RawFrame(mosaic(rgb,pattern),pattern,reference=rgb,
                    metadata={"source":"remosaic", "name":"RGB → inverse sRGB → Bayer",
                              "ccm_note":"Identity; assumes an sRGB input image"})


def camera_ccm(cam_xyz):
    """dcraw-style row normalization, then inverse camera-from-linear-sRGB.

    LibRaw cam_xyz is XYZ -> camera despite the rawpy property's historical name.
    This is an approximate daylight calibration, not a dual-illuminant DNG profile.
    """
    srgb_xyz = np.array([[.4124564,.3575761,.1804375], [.2126729,.7151522,.0721750],
                         [.0193339,.1191920,.9503041]], np.float64)
    a = np.asarray(cam_xyz,np.float64)[:3] @ srgb_xyz
    sums = a.sum(axis=1)
    if not np.isfinite(a).all() or np.any(np.abs(sums)<1e-6):
        raise ValueError("No valid camera color matrix.")
    a /= sums[:,None]
    if np.linalg.cond(a)>1e5:
        raise ValueError("Camera matrix is singular.")
    return np.linalg.inv(a).astype(np.float32)


def raw_frame(content):
    import rawpy
    with rawpy.imread(BytesIO(content)) as raw:
        if raw.raw_image_visible.ndim!=2 or raw.raw_pattern is None or raw.raw_pattern.shape!=(2,2):
            raise ValueError("Only 2×2 RGB Bayer RAW is supported; X-Trans/Quad Bayer/Foveon are not supported.")
        desc = raw.color_desc.decode("ascii")
        # Visible top-left may differ from raw_pattern because of sensor margins.
        tile = raw.raw_colors_visible[:2,:2].copy()
        pattern = "".join(desc[i] for i in tile.ravel())
        if pattern not in ("RGGB","BGGR","GRBG","GBRG"):
            raise ValueError(f"Unsupported visible CFA: {pattern}")
        black = np.asarray(raw.black_level_per_channel)[tile.ravel()]
        white = np.asarray(raw.camera_white_level_per_channel or [raw.white_level]*4)[tile.ravel()]
        wb = np.asarray(raw.camera_whitebalance, np.float64)
        if not np.isfinite(wb).all() or np.any(wb[:3]<=0):
            wb = np.asarray(raw.daylight_whitebalance,np.float64)
        if wb[3]<=0:
            wb[3]=wb[1]
        wb = wb[tile.ravel()]
        g = [i for i,c in enumerate(pattern) if c=="G"]
        wb /= np.mean(wb[g])
        if not np.isfinite(wb).all() or np.any(wb<=0):
            wb=np.ones(4)
        try:
            ccm = camera_ccm(raw.rgb_xyz_matrix)
            note = "Metadata-derived daylight CCM (dcraw row normalization); approximate, editable"
        except (ValueError,np.linalg.LinAlgError):
            ccm=np.eye(3,dtype=np.float32)
            note="No valid metadata CCM: identity fallback, please calibrate manually"
        return RawFrame(raw.raw_image_visible.copy(),pattern,tuple(black),tuple(white),tuple(wb),ccm,
                        metadata={"source":"camera RAW", "name":"RAW / sensor orientation",
                                  "ccm_note":note, "rotation_applied":False,
                                  "linearization":"LibRaw decoder unpacked data; no camera tone curve applied"})
