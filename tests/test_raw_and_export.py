from io import BytesIO
import json
import zipfile

import numpy as np
import pytest
import tifffile

from mini_isp.export import experiment_zip
from mini_isp.pipeline import PipelineConfig,process,prepare
from mini_isp.sources import raw_frame,synthetic_frame


def dng_fixture(frame):
    """Minimal linear-sRGB synthetic camera DNG, solely for decoder regression."""
    srgb_xyz=np.array([[.4124564,.3575761,.1804375],[.2126729,.7151522,.0721750],[.0193339,.1191920,.9503041]])
    camera_xyz=np.linalg.inv(srgb_xyz).ravel()
    matrix=tuple(v for x in camera_xyz for v in (int(round(x*1000000)),1000000))
    black=tuple(v for x in frame.black for v in (int(x),1))
    h,w=frame.data.shape
    tags=[(271,"s",0,"MiniISP",False),(272,"s",0,"Regression camera",False),
          (33421,"H",2,(2,2),False),
          (33422,"B",4,tuple("RGB".index(c) for c in frame.pattern),False),
          (50706,"B",4,(1,4,0,0),False),(50707,"B",4,(1,1,0,0),False),
          (50708,"s",0,"MiniISP synthetic Bayer",False),(50710,"B",3,(0,1,2),False),
          (50711,"H",1,1,False),(50713,"H",2,(2,2),False),
          (50714,"2I",4,black,False),(50717,"I",1,int(frame.white[0]),False),
          (50719,"I",2,(0,0),False),(50720,"I",2,(w,h),False),
          (50721,"2i",9,matrix,False),(50728,"2I",3,(1,1,1,1,1,1),False),
          (50778,"H",1,21,False),(50829,"I",4,(0,0,h,w),False)]
    buf=BytesIO()
    tifffile.imwrite(buf,frame.data,photometric=32803,metadata=None,extratags=tags)
    return buf.getvalue()


@pytest.mark.parametrize("pattern",["RGGB","BGGR","GRBG","GBRG"])
def test_libraw_real_decode_path(pattern):
    # Exercise actual rawpy/LibRaw, not a mocked camera object.
    frame=synthetic_frame(size=64,pattern=pattern)
    decoded=raw_frame(dng_fixture(frame))
    assert decoded.pattern==pattern
    np.testing.assert_array_equal(decoded.data,frame.data)
    a,_=prepare(decoded,PipelineConfig())
    b,_=prepare(frame,PipelineConfig())
    np.testing.assert_allclose(a,b,atol=1e-6)
    np.testing.assert_allclose(decoded.ccm,np.eye(3),atol=3e-6)
    assert decoded.reference is None


def test_export_is_reopenable_and_preserves_float_data():
    f=synthetic_frame(size=64)
    results={"mhc":process(f,PipelineConfig(),"mhc")}
    data=experiment_zip(f,results,{"perfect_psnr":float("inf")})
    with zipfile.ZipFile(BytesIO(data)) as archive:
        manifest=json.loads(archive.read("experiment.json"))
        assert manifest["perfect_psnr"]=="Infinity"
        restored=np.load(BytesIO(archive.read("mhc/linear_rgb.npy")),allow_pickle=False)
        np.testing.assert_array_equal(restored,results["mhc"]["linear_rgb"])
        tiff=tifffile.imread(BytesIO(archive.read("mhc/linear_clipped_16bit.tif")))
        assert tiff.dtype==np.uint16 and tiff.shape==(64,64,3)
        np.testing.assert_array_equal(np.load(BytesIO(archive.read("input_bayer.npy")),allow_pickle=False),f.data)
