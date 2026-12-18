"""Read SensorSim v1 window bundles without extracting files to disk."""
import json
from io import BytesIO
from zipfile import ZipFile, ZIP_STORED

import numpy as np

from .pipeline import RawFrame

KIND = "SensorSim 模拟 RAW"
PATHS = {"large": "原生大像素", "digital": "数字合并", "charge": "理想电荷合并"}


def sensorsim_frame(content, route="large"):
    if route not in PATHS or len(content) > 2_000_000:
        raise ValueError("不支持的路径或文件大小")
    names = {"manifest.json", "reference.f32"} | {key + ".raw" for key in PATHS}
    with ZipFile(BytesIO(content)) as z:
        if (len(z.namelist()) != len(names) or set(z.namelist()) != names
                or any(i.compress_type != ZIP_STORED or i.flag_bits & 1 for i in z.infolist())
                or z.getinfo("manifest.json").file_size > 16384):
            raise ValueError("请选择 SensorSim 原始三路 ZIP 包")
        meta = json.loads(z.read("manifest.json"))
        if meta["format"] != "SensorSim" or meta["version"] != 1:
            raise ValueError("不支持的 SensorSim 格式版本")
        out, sensor = meta["output"], meta["sensor"]
        w, h = out["width"], out["height"]
        x, y = out["origin"]
        bits, k = meta["exposure"]["bits"], sensor["k"]
        if (any(type(v) is not int for v in (w,h,x,y,bits,k,sensor["cols"],sensor["rows"]))
                or not (8 <= w <= 240 and 8 <= h <= 160)
                or x < 0 or y < 0 or x%2 or y%2 or x+w > sensor["cols"] or y+h > sensor["rows"]
                or k not in (2,3,4) or bits not in (8,10,12,14,16)
                or out["pattern"] != "RGGB" or out["dtype"] != "u16le"
                or out["black"] != 0 or out["white"] != (1 << bits)-1):
            raise ValueError("窗口、Bayer 相位或位深不符合 SensorSim v1")
        for key in PATHS:
            if z.getinfo(key+".raw").file_size != w*h*2:
                raise ValueError("RAW 长度与窗口不一致")
        if z.getinfo("reference.f32").file_size != w*h*12:
            raise ValueError("参考图长度与窗口不一致")
        raw = np.frombuffer(z.read(route+".raw"), "<u2").reshape(h,w)
        ref = np.frombuffer(z.read("reference.f32"), "<f4").reshape(h,w,3)
        if raw.max() > out["white"] or not np.all((ref >= 0) & (ref <= 1)):
            raise ValueError("RAW 或参考图数值越界")
    return RawFrame(raw.copy(), "RGGB", (0.,)*4, (float(out["white"]),)*4,
                    reference=ref.copy(), metadata={
                        "source":"sensorsim", "name":PATHS[route], "route":route,
                        "bit_depth":bits, "sensorsim":meta,
                        "ccm_note":"SensorSim · 线性 RGB，单位矩阵"})
