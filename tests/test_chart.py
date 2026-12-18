import cv2
import numpy as np
import pytest
from mini_isp import chart
from mini_isp.pipeline import RawFrame, PipelineConfig, prepare


def target(angle):
    im = np.full((720,720),.8,np.float32)
    box = cv2.boxPoints(((360,360),(320,320),angle)).astype('int32')
    cv2.fillConvexPoly(im,box,.1)
    return cv2.resize(cv2.GaussianBlur(im,(25,25),4),(180,180))


@pytest.mark.parametrize('angle',[15,30])
@pytest.mark.parametrize('pattern',['RGGB','GRBG','GBRG','BGGR'])
def test_chart(angle,pattern):
    im = target(angle)
    rows = list(chart.scan(im,pattern,(100,200),(580,380),{'demo':im}))
    assert len(rows)==4
    for row in rows:
        assert row['angle_deg']==pytest.approx(angle,abs=.5)
        assert row['direction']=='radial'
        for key in (*chart.CHANNELS,'demo'):
            assert row[key]==pytest.approx(.187,abs=.022)


def test_diagonal_phase():
    rows = list(chart.scan(target(45),'RGGB'))
    assert len(rows)==4
    assert all(np.isnan(r['G']) for r in rows)


def test_strips():
    frame = RawFrame(target(15),black=(.01,.02,.03,.04))
    cfg = PipelineConfig(black_offset=.005)
    np.testing.assert_allclose(chart.linear_frame(frame,cfg),prepare(frame,cfg)[1]['Linear'])


def test_panel():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_string('''
from mini_isp.chart_ui import panel
from mini_isp.pipeline import RawFrame,PipelineConfig
import cv2,numpy as np
im=np.full((220,220),.8,np.float32)
cv2.fillConvexPoly(im,cv2.boxPoints(((110,110),(80,80),30)).astype('int32'),.1)
im=cv2.GaussianBlur(im,(7,7),1)
panel(RawFrame(im),PipelineConfig(),im,{'demo':im},(0,0),'chart',4.35)
''').run(timeout=25)
    app.button[0].click().run()
    assert not app.exception and len(app.dataframe)==2
    app.radio[1].set_value('LOESS').run()
    assert not app.dataframe
    app.button[0].click().run()
    assert not app.exception and 'MTF_at_80' in app.dataframe[0].value
    app.selectbox[0].set_value('R').run()
    assert not app.exception and len(app.dataframe)==2


def test_enclosed_chart():
    image = np.pad(target(30),40,constant_values=.8)
    cv2.rectangle(image,(8,8),(251,251),.1,5)
    rows = list(chart.scan(image,'RGGB'))
    assert sum(r['G_status']=='ok' and abs(r['angle_deg']-30)<1 for r in rows)==4


@pytest.mark.parametrize('model',chart.MODELS)
def test_multifrequency(model):
    rows = list(chart.scan(target(30),'RGGB',model=model,pitch=6))
    assert len(rows)==4
    for row in rows:
        assert row['G_MTF50P_cy_px']==pytest.approx(row['G'],abs=.005)
        assert row['G_MTF10_cy_px']>row['G']
        assert row['G_MTF_at_20']>row['G_MTF_at_40']
        assert np.isnan(row['G_MTF_at_100'])


def test_peak_and_pairing():
    mtf = np.interp(chart.iq.FREQ,[0,.125,.25,.5],[1,1.4,.7,.1])
    stats = {'MTF10 (cy/px)':None,'过冲 %':10,'下冲 %':0}
    result = chart.metrics(stats,mtf,4.35)
    assert result['MTF50P_cy_px']==pytest.approx(.25)
    xy = np.array([[10,10],[11,10],[30,30]])
    pair = chart.pair_mapper(xy,np.array([[0,10,10,.3],[1,30,33,.2]]))
    assert pair[0]==.3 and np.isnan(pair[1:]).all()


def test_residual_panel():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_string('''
import pandas as pd
from mini_isp.chart_ui import residual_map
residual_map(pd.DataFrame(dict(x=[10,20],y=[20,30],angle_deg=[15,43],
    Mapper_G_lp_mm=[80,85],delta_G_lp_mm=[-2,4])),100,100)
''').run(timeout=20)
    assert not app.exception
    assert app.dataframe[0].value.iloc[0]['绝对差中位数']==3
