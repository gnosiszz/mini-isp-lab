"""Green-only measurements: local linear ESF and optional MTF Mapper batch."""
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from . import iq


def green_esf(raw, pattern, x, y, geometry):
    # Recover the fitted line from the original fit, not from the binned labels.
    _, valid, _ = geometry[:3]
    distance = geometry[3]
    yy, xx = np.indices(raw.shape)
    mask = np.array(list(pattern)).reshape(2, 2) == 'G'
    use = mask[(yy+y)%2, (xx+x)%2] & valid
    d, v = distance[use], raw[use]
    # Local linear regression with compact tricube kernel on actual CFA positions.
    order = np.argsort(d)
    d, v = d[order], v[order]
    esf = []
    for center in iq.DIST:
        lo, hi = np.searchsorted(d, [center-.36, center+.36])
        t = d[lo:hi]-center
        w = (1-(abs(t)/.36)**3)**3
        if len(t)<3 or w.sum()<1 or np.min(abs(t))>.18:
            raise ValueError('绿色相位覆盖不足，请扩大测量框或更换角度')
        mean = np.average(t, weights=w)
        var = np.dot(w, (t-mean)**2)
        if var < 1e-7:
            raise ValueError('绿色采样相位重复')
        esf.append(np.dot(w/w.sum()-mean*w*(t-mean)/var, v[lo:hi]))
    return np.array(esf)


def detect(folder, image, pattern=None):
    path = folder/'input.png'
    Image.fromarray(np.rint(image.clip(0,1)*65535).astype('uint16')).save(path)
    cmd = ['mtf_mapper', str(path), str(folder), '-q', '-f', '--output-version', '2']
    if pattern:
        cmd += ['--bayer', 'green', '--cfa-pattern', pattern.lower()]
    subprocess.run(cmd, capture_output=True, check=True, timeout=120)
    edges = np.loadtxt(folder/'edge_mtf_values.txt', ndmin=2)
    if not edges.size:
        raise ValueError('当前区域未找到方块标靶')
    angles = np.loadtxt(folder/'edge_sfr_values.txt', usecols=(1,2,3), ndmin=2)
    if len(edges)!=len(angles) or not np.allclose(edges[:,1:3], angles[:,:2]):
        raise ValueError('Mapper 输出坐标不一致')
    ok = (edges[:,6]>=20)&(edges[:,7]>=4)&(edges[:,8]>=25)&(edges[:,8]<=75)&(edges[:,3]>0)
    if not ok.any():
        raise ValueError('没有通过质量筛选的边')
    return np.column_stack((edges[ok], angles[ok,2]))


def batch(raw, pattern, images, origin):
    if not shutil.which('mtf_mapper'):
        raise ValueError('批测需要 PATH 中的 mtf_mapper 命令行程序')
    def run(image, cfa=None):
        with tempfile.TemporaryDirectory() as directory:
            return detect(Path(directory), image, cfa)
    a = run(raw, pattern)
    data = dict(x=a[:,1]+origin[0], y=a[:,2]+origin[1], angle_deg=a[:,9],
                CNR=a[:,6], oversampling=a[:,7], length=a[:,8])
    values = {'RAW G': a[:,3]}
    tree = cKDTree(a[:,1:3])
    for name, image in images.items():
        b = run(image)
        dist, idx = cKDTree(b[:,1:3]).query(a[:,1:3])
        mutual = tree.query(b[idx,1:3])[1] == np.arange(len(a))
        values[name] = np.where((dist<2)&mutual, b[idx,3], np.nan)
    return data, values
