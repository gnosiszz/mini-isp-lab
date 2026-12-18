import io
import json
import shutil
import subprocess
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from mini_isp.sensorsim import PATHS, sensorsim_frame


def bundle(origin=(0,0), pattern="RGGB", bad_length=False):
    buf = io.BytesIO()
    meta = dict(format="SensorSim", version=1, exposure=dict(bits=12),
                sensor=dict(cols=240, rows=160, k=2),
                output=dict(width=16,height=16,origin=origin,pattern=pattern,
                            dtype="u16le",black=0,white=4095))
    with ZipFile(buf, "w") as z:
        z.writestr("manifest.json", json.dumps(meta))
        for i,key in enumerate(PATHS):
            z.writestr(key+".raw",np.full(256, 256+i, "<u2").tobytes())
        z.writestr("reference.f32",bytes(3071 if bad_length else 3072))
    return buf.getvalue()


def test_sensorsim():
    for i,key in enumerate(PATHS):
        frame = sensorsim_frame(bundle(),key)
        assert frame.white == (4095.,)*4
        assert np.all(frame.data == 256+i)
        assert frame.reference.shape == (16,16,3)
    for bad in (bundle(origin=(1,2)),bundle(pattern="RGBW"),bundle(bad_length=True)):
        with pytest.raises(ValueError):
            sensorsim_frame(bad)


def test_sibling_export(tmp_path):
    sim = Path(__file__).resolve().parents[2]/"SensorSim"
    if not (sim/"exchange.js").exists() or not shutil.which("node"):
        pytest.skip("Optional integration test needs sibling SensorSim and Node")
    js = """
    const C=require('./cmos'),g=C.geometry(8,6,1,3)
    const o={ev:-1,bits:14,read:2,well:12000,qe:60,shot:true,seed:42}
    const r=C.run(null,1,1,g,o,.5,.5,{kind:'color',f:800})
    const fs=require('fs'),dir=process.argv[1]
    r.paths.forEach((p,i)=>fs.writeFileSync(dir+'/'+i, p.raw))
    fs.writeFileSync(dir+'/ref',r.coarse)
    require('./exchange')(r,g,o).arrayBuffer().then(b=>fs.writeFileSync(dir+'/test.zip',Buffer.from(b)))
    """
    subprocess.run(["node","-e",js,str(tmp_path)],cwd=sim,check=True)
    for i,key in enumerate(PATHS):
        frame=sensorsim_frame((tmp_path/"test.zip").read_bytes(),key)
        np.testing.assert_array_equal(frame.data.ravel(),np.fromfile(tmp_path/str(i),'<u2'))
        coarse=np.fromfile(tmp_path/"ref",'<f4').reshape(160,240,4)
        np.testing.assert_allclose(frame.reference,coarse[:,:,:3]*(625/12000),rtol=2e-7)
