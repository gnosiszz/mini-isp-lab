"""Full-image location preview and a bidirectional Streamlit ROI component."""
import base64
from pathlib import Path

import numpy as np
from PIL import Image

from .pipeline import PipelineConfig,render
from .viewer import png_bytes


def aligned_position(x,y,width,height,size):
    """Keep the complete ROI inside the image and preserve the Bayer phase."""
    max_x=max(0,(int(width)-min(int(size),int(width)))//2*2)
    max_y=max(0,(int(height)-min(int(size),int(height)))//2*2)
    return (max(0,min(max_x,int(float(x))//2*2)),
            max(0,min(max_y,int(float(y))//2*2)))


def accept_selection(state,payload,source_id,width,height,size):
    """Ignore messages from a previous image; accept only finite coordinates."""
    if not isinstance(payload,dict) or payload.get("source_id")!=source_id:
        return False
    if state.get("_roi_source_id")!=source_id:
        return False
    try:
        x,y=float(payload["x"]),float(payload["y"])
        if not np.isfinite([x,y]).all():
            return False
        x,y=aligned_position(x,y,width,height,size)
    except (KeyError,TypeError,ValueError,OverflowError):
        return False
    state["roi_x"],state["roi_y"]=x,y
    return True


def location_preview(frame,max_side=1024):
    """Cheap 2×2 cell preview for positioning, independent of the comparison ROI.

    Downsample each Bayer site before color conversion. This avoids allocating
    or demosaicing a full-resolution three-channel camera frame.
    """
    h,w=frame.data.shape
    half_h,half_w=h//2,w//2
    scale=min(1.,max_side/max(half_w,half_h))
    shape=(max(1,round(half_w*scale)),max(1,round(half_h*scale)))
    rgb=np.zeros((shape[1],shape[0],3),np.float32)
    for i,color in enumerate(frame.pattern):
        plane=frame.data[i//2:half_h*2:2,i%2:half_w*2:2].astype(np.float32)
        plane=np.maximum(plane-float(frame.black[i]),0)
        plane/=max(1e-8,float(frame.white[i])-float(frame.black[i]))
        plane*=float(frame.wb[i])
        resized=np.asarray(Image.fromarray(plane).resize(shape,Image.Resampling.BOX))
        rgb[...,"RGB".index(color)]+=resized*(.5 if color=="G" else 1.)
    rgb=rgb@frame.ccm.T
    curve=frame.metadata.get("sample_luminance_curve")
    return "data:image/png;base64,"+base64.b64encode(png_bytes(render(rgb,PipelineConfig(luminance_curve=curve)))).decode("ascii")


def roi_selector(preview,source_id,width,height,size,x,y,key,on_change):
    from streamlit.components.v1 import declare_component
    component=declare_component("mini_isp_roi",path=str(Path(__file__).with_name("roi_component")))
    return component(preview=preview,source_id=source_id,width=int(width),height=int(height),
                     size=int(size),x=int(x),y=int(y),key=key,on_change=on_change,default=None)
