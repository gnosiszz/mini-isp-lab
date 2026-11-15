import numpy as np

from mini_isp.roi import aligned_position,accept_selection,location_preview
from mini_isp.sources import synthetic_frame


def test_roi_alignment_and_edges_on_odd_sized_image():
    assert aligned_position(1299,999,1801,1201,512)==(1288,688)
    assert aligned_position(103.9,205.2,1801,1201,512)==(102,204)
    assert aligned_position(-20,-3,1801,1201,512)==(0,0)
    assert aligned_position(100,100,300,200,512)==(0,0)


def test_component_selection_updates_crop_and_rejects_old_source():
    state={"_roi_source_id":"new", "roi_x":0,"roi_y":0}
    assert not accept_selection(state,{"source_id":"old","x":600,"y":400},"new",1801,1201,512)
    assert (state["roi_x"],state["roi_y"])==(0,0)
    assert accept_selection(state,{"source_id":"new","x":601,"y":405},"new",1801,1201,512)
    assert (state["roi_x"],state["roi_y"])==(600,404)
    assert not accept_selection(state,{"source_id":"new","x":np.nan,"y":0},"new",1801,1201,512)
    assert not accept_selection(state,{"source_id":"new","x":"bad","y":0},"new",1801,1201,512)


def test_selected_pixels_are_from_the_requested_full_image_location():
    full=synthetic_frame(size=768,pattern="GBRG")
    state={"_roi_source_id":"scene"}
    assert accept_selection(state,{"source_id":"scene","x":400,"y":210},"scene",768,768,256)
    roi=full.crop(state["roi_x"],state["roi_y"],256)
    np.testing.assert_array_equal(roi.data,full.data[210:466,400:656])
    assert roi.pattern==full.pattern


def test_location_preview_handles_odd_dimensions_and_all_cfa_phases():
    from io import BytesIO
    import base64
    from PIL import Image
    for pattern in ("RGGB","BGGR","GRBG","GBRG"):
        full=synthetic_frame(size=64,pattern=pattern)
        full.data=full.data[:61,:63]
        url=location_preview(full,max_side=20)
        assert url.startswith("data:image/png;base64,")
        im=Image.open(BytesIO(base64.b64decode(url.split(",",1)[1])))
        assert max(im.size)==20 and im.mode=="RGB"
