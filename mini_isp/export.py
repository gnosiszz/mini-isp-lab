from io import BytesIO
import json
import zipfile

import numpy as np
import tifffile

from .viewer import png_bytes


def json_safe(value):
    if isinstance(value,dict):
        return {k:json_safe(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):
        return [json_safe(v) for v in value]
    if isinstance(value,(float,np.floating)) and not np.isfinite(value):
        return "Infinity" if value>0 else ("-Infinity" if value<0 else None)
    if isinstance(value,np.generic):
        return value.item()
    return value


def experiment_zip(frame,results,manifest):
    buf=BytesIO()
    with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED) as z:
        for method,r in results.items():
            z.writestr(f"{method}/display.png",png_bytes(r["display"]))
            nb=BytesIO();np.save(nb,r["linear_rgb"]);z.writestr(f"{method}/linear_rgb.npy",nb.getvalue())
            tb=BytesIO();tifffile.imwrite(tb,np.rint(np.clip(r["linear_rgb"],0,1)*65535).astype(np.uint16),photometric="rgb")
            z.writestr(f"{method}/linear_clipped_16bit.tif",tb.getvalue())
        nb=BytesIO();np.save(nb,frame.data);z.writestr("input_bayer.npy",nb.getvalue())
        if frame.reference is not None:
            nb=BytesIO();np.save(nb,frame.reference);z.writestr("reference_linear.npy",nb.getvalue())
        z.writestr("experiment.json",json.dumps(json_safe(manifest),ensure_ascii=False,indent=2,allow_nan=False))
    return buf.getvalue()
