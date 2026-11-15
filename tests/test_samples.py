import hashlib
import json

import numpy as np

from mini_isp.samples import SAMPLE_DIR,sample_frame,sample_sony,DETAILS,detail_path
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
