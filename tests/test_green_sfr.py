import numpy as np
import pytest
from scipy.special import ndtr
from mini_isp import green_sfr as gs, iq


@pytest.mark.parametrize('pattern', ['RGGB','BGGR','GRBG','GBRG'])
@pytest.mark.parametrize('transpose', [True,False])
def test_sparse_green_odd_origin(pattern, transpose):
    y,x = np.indices((64,64))
    patch = ndtr((x-28-.137*y)/np.hypot(1,.137))
    if transpose:
        patch = 1-patch.T
    geo = iq.fit_edge(patch, distances=True)[0]
    mask = np.array(list(pattern)).reshape(2,2)[y%2,(x+1)%2]=='G'
    esf = gs.green_esf(np.where(mask,patch,np.nan),pattern,1,0,geo)
    assert iq.measure_esf(esf)[0]['MTF50 (cy/px)'] == pytest.approx(.18739,abs=.012)


def test_sparse_phase_rejected():
    y,x = np.indices((64,64))
    geom = (None, x>=0, None, x-32.)
    with pytest.raises(ValueError,match='相位'):
        gs.green_esf(x,'RGGB',0,0,geom)


def test_batch_pairs_by_location(monkeypatch):
    monkeypatch.setattr(gs.shutil,'which',lambda name: name)
    edges = np.ones((2,10)); edges[:,1]=[1,11]; edges[:,3]=[.25,.35]
    monkeypatch.setattr(gs,'detect',lambda folder,image,cfa: edges if cfa else edges[::-1])
    data, values = gs.batch(None,'RGGB',{'test':None},(5,9))
    assert data['x'].tolist()==[6,16]
    assert values['test'].tolist()==[.25,.35]
