"""Portable, chart-only RAW sample. The original photo/ARW is not required."""
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .pipeline import RawFrame

SAMPLE_KIND="内置 ISO 12233 样例"
CHART_KIND="ISO 12233 PDF 标靶原图"
SAMPLE_DIR=Path(__file__).resolve().parents[1]/"assets"/"samples"/"iso12233_5852"
CHART_DIR=SAMPLE_DIR.parent/"iso12233_pdf"
DETAILS={"center_rings": "中心同心圆 / 摩尔纹", "horizontal_wedge": "水平线束 / 伪色",
         "vertical_wedge": "垂直线束 / 细线", "siemens_star": "西门子星 / 方向性",
         "slanted_edge": "斜边 / 拉链与过冲"}


def sample_frame():
    metadata=json.loads((SAMPLE_DIR/"sample.json").read_text(encoding="utf-8"))
    with np.load(SAMPLE_DIR/"bayer.npz",allow_pickle=False) as archive:
        data=archive["bayer"].copy()
    if data.ndim!=2 or data.dtype!=np.uint16 or list(data.shape)!=metadata["shape"]:
        raise ValueError("ISO 12233 sample Bayer array is invalid.")
    return RawFrame(data,metadata["pattern"],tuple(metadata["black"]),tuple(metadata["white"]),
                    tuple(metadata["wb"]),np.asarray(metadata["ccm"],np.float32),reference=None,
                    metadata={"source":"embedded RAW chart crop", "name":"DSC05852 · ISO 12233 标靶",
                              "sample_id":metadata["id"],"camera":metadata["camera"],"shot":metadata["shot"],
                              "original_jpeg_box":metadata["original_jpeg_box"],
                              "original_raw_origin":metadata["original_raw_origin"],
                              "sample_luminance_curve":metadata["luminance_curve"],
                              "ccm_note":"5852 相机元数据 CCM；样例仅包含标靶 Bayer 裁剪，无完整场景照片。"})


def sample_sony():
    """Geometrically aligned rendered reference for synchronized positioning.

    This is not a metric ground truth. Native-pixel Sony detail sheets are also
    bundled so users can inspect an unresampled reference.
    """
    with Image.open(SAMPLE_DIR/"sony_aligned.png") as image:
        return np.asarray(image.convert("RGB"),np.float32)/255


def detail_path(key):
    if key not in DETAILS:
        raise ValueError("Unknown sample detail.")
    return SAMPLE_DIR/f"{key}_400pct.png"


def chart_frame(pattern="RGGB",max_side=6000):
    """PDF-rendered sRGB chart, inverse transfer then CFA sampling; no camera ISP."""
    from .algorithms import PATTERNS
    if pattern not in PATTERNS:
        raise ValueError("Unsupported Bayer pattern.")
    # A 24 MP chart needs no full-size mask or repeated RGB float temporaries.
    with Image.open(CHART_DIR/"chart.png") as image:
        image=image.convert("RGB")
        image.thumbnail((max_side,max_side),Image.Resampling.LANCZOS)
        encoded=np.asarray(image)
    x=np.arange(256,dtype=np.float32)/255
    inverse=np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4).astype(np.float32)
    rgb=inverse[encoded]
    raw=np.empty(rgb.shape[:2],np.float32)
    for i,color in enumerate(pattern):
        raw[i//2::2,i%2::2]=rgb[i//2::2,i%2::2,"RGB".index(color)]
    frame=RawFrame(raw,pattern,reference=rgb)
    provenance=json.loads((CHART_DIR/"source.json").read_text(encoding="utf-8"))
    frame.metadata.update({"source":"PDF chart remosaic","name":"ISO 12233 · PDF 标靶原图",
                           "source_pdf":provenance["filename"],"source_sha256":provenance["sha256"],
                           "raster_size":list(reversed(frame.data.shape)),
                           "canvas_size":provenance["raster_dimensions"],
                           "chart_content_box":provenance["chart_content_box"],
                           "ccm_note":"PDF 栅格图假定为 sRGB：逆 sRGB → Bayer 采样；单位 WB 与 CCM，无相机噪声/镜头模拟。"})
    return frame
