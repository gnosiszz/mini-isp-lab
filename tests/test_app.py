from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_default_app_and_benchmark_and_export():
    app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"),default_timeout=40).run()
    assert not app.exception
    assert len(app.metric)==4
    assert len(app.tabs)==5
    assert next(s for s in app.selectbox if s.label=="图像来源").value=="内置 ISO 12233 样例"
    assert any("1792 × 1184" in c.value for c in app.caption)
    assert app.metric[2].value=="N/A"
    next(b for b in app.button if "耗时基准" in b.label).click().run()
    assert not app.exception
    next(b for b in app.button if "打包" in b.label).click().run()
    assert not app.exception


def test_app_cfa_and_pipeline_controls():
    app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"),default_timeout=40).run()
    next(s for s in app.selectbox if s.label=="图像来源").select("合成测试图").run()
    next(s for s in app.selectbox if s.label=="Bayer 排列").select("BGGR").run()
    assert not app.exception
    next(c for c in app.checkbox if c.label=="黑电平扣除 BLC").uncheck().run()
    assert not app.exception
    assert app.metric[2].value=="N/A"


def test_roi_selection_and_resize_keep_controls_and_crop_in_sync():
    app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"),default_timeout=40).run()
    next(s for s in app.selectbox if s.label=="图像来源").select("合成测试图").run()
    next(s for s in app.select_slider if s.label=="图像尺寸").set_value(768).run()
    next(s for s in app.selectbox if s.label.startswith("处理 ROI")).select(256).run()
    next(n for n in app.number_input if "左上角 X" in n.label).set_value(400).run()
    next(n for n in app.number_input if "左上角 Y" in n.label).set_value(200).run()
    assert not app.exception
    assert any("X 400–656，Y 200–456" in c.value for c in app.caption)
    next(b for b in app.button if b.label=="选框居中").click().run()
    assert not app.exception
    assert app.session_state["roi_x"]==256 and app.session_state["roi_y"]==256
    next(s for s in app.selectbox if s.label.startswith("处理 ROI")).select(1024).run()
    assert not app.exception
    assert app.session_state["roi_x"]==0 and app.session_state["roi_y"]==0


def test_chart_sample_switching_keeps_reference_and_coordinate_scope():
    app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"),default_timeout=40).run()
    assert not app.exception
    assert any("标靶内坐标" in c.value for c in app.caption)
    next(n for n in app.number_input if "左上角 X" in n.label).set_value(400).run()
    assert not app.exception
    assert any("X 400–912" in c.value for c in app.caption)
    next(s for s in app.selectbox if s.label=="选择标靶细节").select("horizontal_wedge").run()
    assert not app.exception
    next(c for c in app.checkbox if c.label.startswith("样例：共同亮度")).uncheck().run()
    assert not app.exception
    assert app.metric[2].value=="N/A"
