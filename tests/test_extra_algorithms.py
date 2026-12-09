import numpy as np
import pytest
from mini_isp.algorithms import masks,demosaic


@pytest.mark.parametrize("pattern",["RGGB","BGGR","GRBG","GBRG"])
@pytest.mark.parametrize("method",["menon","menon_no_refine","opencv_ea","opencv_vng"])
def test_external_methods_preserve_hdr_and_measured_samples(pattern,method):
    raw=np.random.default_rng(91).uniform(-.3,3.2,(35,41)).astype(np.float32)
    out=demosaic(raw,pattern,method)
    mask=masks(raw.shape,pattern)
    assert out.shape==(*raw.shape,3) and np.isfinite(out).all()
    np.testing.assert_array_equal(out[mask],np.broadcast_to(raw[...,None],out.shape)[mask])
    assert out.min()<0 and out.max()>1


@pytest.mark.parametrize("method,refine",[("menon",True),("menon_no_refine",False)])
def test_menon_matches_reference_implementation(method,refine):
    from colour_demosaicing import demosaicing_CFA_Bayer_Menon2007
    raw=np.random.default_rng(5).random((45,47),dtype=np.float32)*2
    out=demosaic(raw,"GRBG",method)
    reference=demosaicing_CFA_Bayer_Menon2007(np.pad(raw,8,mode="reflect"),"GRBG",refining_step=refine)[8:-8,8:-8]
    # Sensor samples are deliberately restored; compare only estimated samples.
    estimated=~masks(raw.shape,"GRBG")
    np.testing.assert_allclose(out[estimated],reference[estimated],rtol=1e-6,atol=1e-6)


@pytest.mark.parametrize("method,bits,variant",[("opencv_ea",16,"EA"),("opencv_vng",8,"VNG")])
def test_opencv_adapter_agrees_with_integer_backend_and_rgb_order(method,bits,variant):
    import cv2
    raw=np.random.default_rng(23).uniform(-.4,2.8,(38,42)).astype(np.float32)
    low,high=float(raw.min()),float(raw.max())
    maximum=2**bits-1
    encoded=np.rint((raw.astype(np.float64)-low)*maximum/(high-low)).astype(np.uint8 if bits==8 else np.uint16)
    for pattern in ("RGGB","BGGR","GRBG","GBRG"):
        reference=cv2.demosaicing(np.pad(encoded,8,mode="reflect"),getattr(cv2,f"COLOR_Bayer{pattern}2RGB_{variant}"))[8:-8,8:-8]
        reference=reference.astype(np.float64)*(high-low)/maximum+low
        estimated=~masks(raw.shape,pattern)
        np.testing.assert_allclose(demosaic(raw,pattern,method)[estimated],reference[estimated],rtol=1e-6,atol=1e-6)


def test_new_methods_export_backend_versions_and_reconstruction_files():
    import json
    from io import BytesIO
    from zipfile import ZipFile
    from mini_isp.algorithms import algorithm_info
    from mini_isp.sources import synthetic_frame
    from mini_isp.pipeline import PipelineConfig,process
    from mini_isp.export import experiment_zip
    methods=["menon","menon_no_refine","opencv_ea","opencv_vng"]
    frame=synthetic_frame("edges",32)
    results={m:process(frame,PipelineConfig(),m) for m in methods}
    manifest={"algorithms":{m:algorithm_info(m) for m in methods}}
    with ZipFile(BytesIO(experiment_zip(frame,results,manifest))) as archive:
        info=json.loads(archive.read("experiment.json"))["algorithms"]
        assert info["menon"]["refining_step"] is True
        assert info["menon_no_refine"]["refining_step"] is False
        assert info["opencv_ea"]["estimation_bits"]==16
        assert info["opencv_vng"]["estimation_bits"]==8
        assert all(info[m]["version"] for m in methods)
        for method in methods:
            assert f"{method}/display.png" in archive.namelist()
            np.testing.assert_array_equal(np.load(BytesIO(archive.read(f"{method}/linear_rgb.npy"))),results[method]["linear_rgb"])
