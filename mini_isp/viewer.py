"""Self-contained synchronized canvas viewer. No CDN or image resampling."""
import base64
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image


def png_bytes(array):
    im=Image.fromarray(np.rint(np.clip(array,0,1)*255).astype(np.uint8))
    buf=BytesIO()
    im.save(buf,format="PNG")
    return buf.getvalue()


def viewer_html(images,raw=None):
    payload=[{"label":str(label),"url":"data:image/png;base64,"+base64.b64encode(png_bytes(im)).decode()}
             for label,im in images.items()]
    template=(Path(__file__).with_name("viewer.html")).read_text(encoding="utf-8")
    sensor=None if raw is None else {"width":raw.shape[1],"height":raw.shape[0],"data":base64.b64encode(np.asarray(raw,dtype='<f4').tobytes()).decode()}
    return template.replace("__PAYLOAD__",json.dumps(payload,ensure_ascii=True).replace("<","\\u003c")).replace("__SENSOR__",json.dumps(sensor))
