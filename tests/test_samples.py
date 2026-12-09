import hashlib
import json

import numpy as np

from mini_isp.samples import SAMPLE_DIR,CHART_DIR,chart_frame,sample_frame,sample_sony,DETAILS,detail_path
from mini_isp.algorithms import mosaic,masks
from mini_isp.pipeline import PipelineConfig,process,expected_reference


def test_bundled_sample_is_native_chart_only_and_has_no_full_photo_dependency():
    frame=sample_frame()
    metadata=json.loads((SAMPLE_DIR/"sample.json").read_text(encoding="utf-8"))
    assert frame.data.shape==(1184,1792) and frame.data.dtype==np.uint16
    assert hashlib.sha256(frame.data.tobytes()).hexdigest()==metadata["crop_sha256"]
    assert frame.reference is None
    assert not list(SAMPLE_DIR.glob("*.ARW"))
    sony=sample_sony()
    assert sony.shape==(1184,1792,3)
    assert all(detail_path(key).is_file() for key in DETAILS)


def test_sample_display_curve_cannot_change_linear_reconstruction_or_create_truth():
    frame=sample_frame().crop(640,336,64)
    cfg=PipelineConfig(luminance_curve=tuple(frame.metadata["sample_luminance_curve"]))
    ordinary=process(frame,PipelineConfig(),"mhc")
    matched=process(frame,cfg,"mhc")
    np.testing.assert_array_equal(ordinary["linear_rgb"],matched["linear_rgb"])
    assert not np.allclose(ordinary["display"],matched["display"])
    assert expected_reference(frame,cfg) is None


def test_pdf_chart_reference_is_sampled_at_same_resolution_and_pattern():
    provenance=json.loads((CHART_DIR/"source.json").read_text(encoding="utf-8"))
    assert hashlib.sha256((CHART_DIR/provenance["filename"]).read_bytes()).hexdigest()==provenance["sha256"]
    for pattern in ("RGGB","BGGR"):
        frame=chart_frame(pattern,1280)
        assert frame.data.shape==(853,1280)
        np.testing.assert_array_equal(frame.data,mosaic(frame.reference,pattern))
        roi=frame.crop(400,200,64)
        truth=expected_reference(roi,PipelineConfig())
        np.testing.assert_array_equal(truth,frame.reference[200:264,400:464])
        result=process(roi,PipelineConfig(),"mhc")
        known=masks(roi.data.shape,pattern)
        np.testing.assert_array_equal(result["camera_rgb"][known],truth[known])
        assert np.isfinite(result["linear_rgb"]).all()


def test_pdf_native_canvas_is_6000x4000_with_white_padding():
    from PIL import Image
    info=json.loads((CHART_DIR/"source.json").read_text(encoding="utf-8"))
    with Image.open(CHART_DIR/"chart.png") as image:
        assert image.size==(6000,4000)
        x0,y0,x1,y1=info["chart_content_box"]
        assert x1-x0==6000 and y1-y0<4000
        for strip in (image.crop((0,0,6000,y0)),image.crop((0,y1,6000,4000))):
            assert all(bounds==(255,255) for bounds in strip.getextrema())
    assert abs(info["padding"]["top"]-info["padding"]["bottom"])<=1
