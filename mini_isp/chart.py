"""Native square-target detector. All distances are in original sensor pixels."""
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from . import iq
from .pipeline import prepare

CHANNELS = ('G', 'R', 'G1', 'G2', 'B')


def linear_frame(frame, cfg):
    from dataclasses import replace
    out = np.empty(frame.data.shape, np.float32)
    for y in range(0, len(out), 128):
        part = replace(frame, data=frame.data[y:y+128])
        out[y:y+128] = prepare(part, replace(cfg, white_balance=False))[0]
    return out


def squares(raw, pattern):
    # One mean per Bayer cell for detection only. No interpolated data enter ESF.
    h, w = raw.shape
    a, b = [raw[i//2:h//2*2:2, i%2:w//2*2:2] for i,c in enumerate(pattern) if c=='G']
    img = (a+b)*.5
    white = max(.01, np.percentile(img[::5,::5], 98))
    gray = np.uint8(np.clip(img*(220/white),0,255))
    blur = cv2.GaussianBlur(gray,(3,3),.6)
    binary = cv2.adaptiveThreshold(blur,255,cv2.ADAPTIVE_THRESH_MEAN_C,cv2.THRESH_BINARY_INV,101,8)
    contours,_ = cv2.findContours(binary,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        if cv2.contourArea(c)<180:
            continue
        poly = cv2.approxPolyDP(c,.035*cv2.arcLength(c,True),True)
        if len(poly)!=4 or not cv2.isContourConvex(poly):
            continue
        pts = poly[:,0].astype(float)*2+.5
        sides = np.roll(pts,-1,axis=0)-pts
        lengths = np.linalg.norm(sides,axis=1)
        if lengths.min()<30 or lengths.max()>min(800,1.45*lengths.min()):
            continue
        axes = sides/lengths[:,None]
        if abs((axes*np.roll(axes,1,axis=0)).sum(1)).max()>.25:
            continue
        yield pts


def fit(patch, mid, tangent, half):
    normal = np.array([-tangent[1], tangent[0]])
    s = np.arange(-int(half),int(half)+1)
    d = np.arange(-7,8,dtype=float)
    xy = mid+s[:,None,None]*tangent+d[:,None]*normal
    strip = cv2.remap(patch,xy.astype('f'),None,cv2.INTER_LINEAR)
    jump = np.median(strip[:,-2:]-strip[:,:2])
    if abs(jump)<.015:
        raise ValueError('contrast')
    slope = np.diff(gaussian_filter1d(strip,.75,axis=1),axis=1)*np.sign(jump)
    weights = slope.clip(0)*(abs(d[:-1]+.5)<5.6)
    centers = weights@(d[:-1]+.5)/weights.sum(1).clip(1e-8)
    k,offset = np.polyfit(s,centers,1)
    residual = np.std(centers-k*s-offset)
    if residual>.42 or abs(k)>.18 or abs(offset)>4:
        raise ValueError('fit')
    return mid+normal*offset, np.sign(jump)*(normal-k*tangent)/np.hypot(1,k), residual


MODELS = ('Linear', 'Kernel', 'LOESS')
FREQUENCIES = (20, 40, 60, 80, 100)


def smooth_esf(dist, vals, model):
    # Compact tricube window. Accumulate only the nearest four grid points.
    idx = np.floor(dist*4+47.5).astype(int)[:,None] + np.arange(-1,3)
    t = dist[:,None] - (idx-47.5)/4
    keep = (idx>=0)&(idx<96)&(abs(t)<.36)
    ids, t = idx[keep], t[keep]
    v = np.broadcast_to(vals[:,None],keep.shape)[keep]
    w = (1-(abs(t)/.36)**3)**3

    def total(z):
        return np.bincount(ids,w*z,minlength=96)

    mass = total(1)
    if mass.min()<.45:
        return None
    avg = total(v)/mass
    if model=='Kernel':
        return avg
    mean = total(t)/mass
    var = total(t*t)/mass-mean**2
    if var.min()<1e-6:
        return None
    return avg-mean*(total(t*v)/mass-mean*avg)/var


def metrics(stats, mtf, pitch):
    peak = int(mtf.argmax())
    level = mtf[peak]/2
    hits = np.flatnonzero(mtf[peak:]<=level)
    half = np.nan
    if hits.size:
        j = peak+hits[0]
        half = np.interp(level,mtf[j-1:j+1][::-1],iq.FREQ[j-1:j+1][::-1])
    result = {'MTF50P_cy_px':half,'MTF10_cy_px':stats['MTF10 (cy/px)'],
              'peak':mtf[peak],'overshoot_pct':stats['过冲 %'],'undershoot_pct':stats['下冲 %']}
    for lp in FREQUENCIES:
        result[f'MTF_at_{lp}'] = np.interp(lp*pitch/1000,iq.FREQ,mtf,right=np.nan)
    return result


def response(dist, vals, model='Linear', details=None, pitch=None):
    # Linear deposition onto a 4x grid, normalized by local sample density.
    phase = np.sort(dist[abs(dist)<2]%1)
    if len(phase)<12:
        return np.nan, 1., 'samples'
    gap = np.diff(np.r_[phase,phase[0]+1]).max()
    if gap>.30:
        return np.nan, gap, 'phase'
    u = dist*4+47.5
    i = np.floor(u).astype(int)
    f = u-i
    ids = np.r_[i,i+1]+2
    w = np.r_[1-f,f]
    count = np.bincount(ids,w,minlength=100)[2:98]
    if count.min()<.45:
        return np.nan, gap, 'coverage'
    esf = np.bincount(ids,w*np.tile(vals,2),minlength=100)[2:98]/count
    if model not in MODELS:
        raise ValueError('Unknown ESF model')
    if model!='Linear':
        esf = smooth_esf(dist, vals, model)
        if esf is None:
            return np.nan, gap, 'coverage'
    contrast = esf[-12:].mean()-esf[:12].mean()
    if contrast<.01 or max(esf[:12].std(),esf[-12:].std())>.15*contrast:
        return np.nan, gap, 'plateau'
    stats, (_, _, mtf) = iq.measure_esf(esf)
    if details is not None:
        details.update(metrics(stats,mtf,pitch))
    freq = stats['MTF50 (cy/px)']
    return (freq,gap,'ok') if freq is not None else (np.nan,gap,'above_range')


def scan(raw, pattern, origin=(0,0), shape=None, images=None, *, model='Linear', pitch=None):
    h,w = raw.shape
    H,W = shape or raw.shape
    tile = list(pattern)
    for n,i in enumerate([i for i,c in enumerate(tile) if c=='G'],1):
        tile[i]='G'+str(n)
    tile = np.array(tile).reshape(2,2)
    for block,pts in enumerate(squares(raw,pattern)):
        for side,(p,q) in enumerate(zip(pts,np.roll(pts,-1,axis=0))):
            length = np.linalg.norm(q-p)
            half = min(100.,length*.35)
            center = (p+q)/2
            radius = int(half)+20
            x,y = np.rint(center).astype(int)-radius
            if x<0 or y<0 or x+2*radius>w or y+2*radius>h:
                continue
            roi = np.s_[y:y+2*radius,x:x+2*radius]
            patch = raw[roi].astype('f')
            yy,xx = np.indices(patch.shape)
            cfa = tile[(yy+y)%2,(xx+x)%2]
            green = (cfa=='G1')|(cfa=='G2')
            guide = cv2.GaussianBlur(patch*green,(5,5),.9)/cv2.GaussianBlur(green.astype('f'),(5,5),.9)
            try:
                mid,n,res = fit(guide,center-[x,y],(q-p)/length,half)
            except ValueError:
                continue
            dx,dy = xx-mid[0],yy-mid[1]
            dist = dx*n[0]+dy*n[1]
            use = (abs(dist)<12.25)&(abs(dx*n[1]-dy*n[0])<=half)
            pos = mid+[x,y]+origin
            radial = pos-[(W-1)/2,(H-1)/2]
            r = np.linalg.norm(radial)
            alpha = np.degrees(np.arccos(np.clip(abs(radial@n)/max(r,1e-8),0,1)))
            direction = 'other' if r<1 else 'radial' if alpha<=22.5 else 'tangential' if alpha>=67.5 else 'other'
            angle = np.degrees(np.arctan2(abs(n).min(),abs(n).max()))
            row = dict(block=block,side=side,x=pos[0],y=pos[1],angle_deg=angle,
                       radius_px=r, direction=direction, normal_radial_deg=alpha, residual_px=res)
            channels = {c:(use&(green if c=='G' else cfa==c),patch) for c in CHANNELS}
            channels.update({key:(use,img[roi]) for key,img in (images or {}).items()})
            for key,(mask,img) in channels.items():
                details = {} if pitch is not None else None
                value,gap,status = response(dist[mask],img[mask],model,details,pitch)
                if details:
                    row.update({key+'_'+k:v for k,v in details.items()})
                row[key],row[key+'_gap'],row[key+'_status'] = value,gap,status
            yield row


def pair_mapper(xy, reference):
    from scipy.spatial import cKDTree
    ref = reference[:,1:3]
    dist, ids = cKDTree(ref).query(xy)
    mutual = cKDTree(xy).query(ref[ids])[1] == np.arange(len(xy))
    return np.where((dist<3)&mutual,reference[ids,3],np.nan)
