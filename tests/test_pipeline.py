from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from mini_isp.algorithms import mosaic
from mini_isp.pipeline import RawFrame,PipelineConfig,prepare,process,expected_reference,render
from mini_isp.sources import image_frame,synthetic_frame,camera_ccm
from mini_isp.metrics import quality


def test_per_site_black_white_and_two_green_gains():
    black=(100,200,300,400)
    white=tuple(b+1000 for b in black)
    data=np.tile(np.array(black).reshape(2,2)+250,(8,9))
    frame=RawFrame(data,"GRBG",black,white,(1,2,3,4))
    out,stages=prepare(frame,PipelineConfig())
    np.testing.assert_allclose(stages["Linear"],.25)
    np.testing.assert_allclose(out[:2,:2],[[.25,.5],[.75,1.]])


def test_crop_preserves_cfa_phase_and_reference_alignment():
    f=synthetic_frame(size=64,pattern="GBRG")
    roi=f.crop(7,11,32)
    np.testing.assert_array_equal(roi.data,f.data[10:42,6:38])
    np.testing.assert_array_equal(roi.reference,f.reference[10:42,6:38])
    assert roi.pattern==f.pattern


def test_linear_domain_metrics_are_invariant_to_display_controls():
    f=synthetic_frame(size=64)
    a=process(f,PipelineConfig(),"mhc")
    b=process(f,PipelineConfig(exposure=2,tone="reinhard",transfer="Gamma",gamma=1.8),"mhc")
    np.testing.assert_array_equal(a["linear_rgb"],b["linear_rgb"])
    assert not np.allclose(a["display"],b["display"])
    assert quality(a["linear_rgb"],f.reference)==quality(b["linear_rgb"],f.reference)


def test_ccm_orientation_and_unclipped_float_output():
    f=RawFrame(np.full((32,32),.8,np.float32))
    f.ccm=np.array([[2,0,0],[0,1,0],[-1,0,0]],np.float32)
    r=process(f,PipelineConfig(),"bilinear")
    np.testing.assert_allclose(r["linear_rgb"][10,10],[1.6,.8,-.8],atol=1e-6)
    assert r["display"].min()>=0 and r["display"].max()<=1


def test_matching_reference_or_explicit_absence_for_ablations():
    f=synthetic_frame(size=64)
    cfg=PipelineConfig(wb_rgb=(2,1,.5))
    np.testing.assert_allclose(expected_reference(f,cfg),f.reference*np.array([2,1,.5]),rtol=1e-6)
    assert expected_reference(f,replace(cfg,blc=False)) is None
    assert expected_reference(f,replace(cfg,black_offset=8)) is None
    assert expected_reference(f,replace(cfg,linear_lut=(0,.2,1))) is None


def test_srgb_roundtrip_for_rgb_remosaic():
    im=np.full((32,32,3),[64,128,192],np.uint8)
    buf=BytesIO();Image.fromarray(im).save(buf,format="PNG")
    frame=image_frame(buf.getvalue())
    out=process(frame,PipelineConfig(),"mhc")["display"]
    np.testing.assert_allclose(out,im/255,atol=2e-6)


def test_lut_validation_and_white_black_validation():
    f=synthetic_frame(size=64)
    with pytest.raises(ValueError):
        prepare(f,PipelineConfig(linear_lut=(0,1,.5)))
    with pytest.raises(ValueError):
        prepare(replace(f,white=(10,)*4),PipelineConfig())


def test_synthetic_camera_matrix_reduces_to_identity():
    srgb_xyz=np.array([[.4124564,.3575761,.1804375],[.2126729,.7151522,.0721750],[.0193339,.1191920,.9503041]])
    np.testing.assert_allclose(camera_ccm(np.linalg.inv(srgb_xyz)),np.eye(3),atol=1e-6)


def test_metric_domain_and_known_error():
    truth=np.full((32,32,3),.5,np.float32)
    output=truth+.1
    assert quality(output,truth)["psnr_db"]==pytest.approx(20,abs=1e-5)
    assert quality(output,None)["psnr_db"] is None
    assert np.isinf(quality(truth,truth)["psnr_db"])
