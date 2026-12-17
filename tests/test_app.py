from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_uploaded_native_height_and_algorithm_selection():
    import io
    import numpy as np
    from PIL import Image
    from scipy.special import ndtr
    from mini_isp.algorithms import ALGORITHMS

    y, x = np.ogrid[:1800, :512]
    linear = .1 + .8*ndtr(x-256-.1*(y-900))
    buf = io.BytesIO()
    Image.fromarray(np.uint8(255*(1.055*linear**(1/2.4)-.055))).save(buf, "PNG")
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"), default_timeout=60).run()
    app.selectbox(key="kind_ui").select("RGB 图像重新采样").run()
    app.file_uploader[0].upload("edge.png", buf.getvalue(), "image/png").run()
    assert not app.exception
    a, b = list(ALGORITHMS)[:2]
    app.multiselect(key="methods_ui").set_value([a])
    app.multiselect(key="iq_methods_True").set_value(["original", b]).run()
    assert not app.exception
    table = next(d.value for d in app.dataframe if "MTF50 (LW/PH)" in d.value.columns)
    assert len(table) == 2 and 620 < table.iloc[0, 1] < 740
    assert app.multiselect(key="methods_ui").value == [a]
    app.multiselect(key="iq_methods_True").set_value(["original"]).run()
    assert not app.exception
    assert len(next(d.value for d in app.dataframe if "MTF50 (LW/PH)" in d.value.columns)) == 1
    before = next(d.value for d in app.dataframe if "MTF50 (LW/PH)" in d.value.columns)
    app.selectbox(key="iq_preview").select(b).run()
    assert not app.exception
    assert next(d.value for d in app.dataframe if "MTF50 (LW/PH)" in d.value.columns).equals(before)
    assert app.selectbox(key="iq_preview").value == b


def test_quality_lab_modes():
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"), default_timeout=60).run()
    assert any("MTF50 (cy/px)" in df.value.columns for df in app.dataframe)
    for mode, column in [("色度热力图", "P95"), ("平场噪声谱", "平均功率")]:
        next(r for r in app.radio if r.label == "评测项目").set_value(mode).run()
        assert not app.exception
        assert any(column in df.value.columns for df in app.dataframe)


def test_default_app_and_benchmark_and_export():
    app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"),default_timeout=40).run()
    assert not app.exception
    assert any(t.label == "画质评测" for t in app.tabs)
    assert len(app.tabs)==6
    assert next(s for s in app.selectbox if s.label=="图像来源").value=="内置 ISO 12233 样例"
    assert any("1792 × 1184" in c.value for c in app.caption)
    assert next(d.value for d in app.dataframe if "PSNR / dB" in d.value.columns)["PSNR / dB"].isna().all()
    next(b for b in app.button if "耗时基准" in b.label).click().run()
    assert not app.exception
    next(b for b in app.button if "打包" in b.label).click().run()
    assert not app.exception


def test_app_cfa_and_pipeline_controls():
    app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"),default_timeout=40).run()
    next(s for s in app.selectbox if s.label=="图像来源").select("合成测试图").run()
    next(s for s in app.selectbox if s.label=="Bayer 排列").select("BGGR").run()
    assert not app.exception
    app.toggle(key="bypass_blc").set_value(True).run()
    assert not app.exception
    assert next(d.value for d in app.dataframe if "PSNR / dB" in d.value.columns)["PSNR / dB"].isna().all()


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
    assert next(d.value for d in app.dataframe if "PSNR / dB" in d.value.columns)["PSNR / dB"].isna().all()



def test_ccd_methods_available_and_diagnostics_panel():
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=90).run()
    assert not app.exception
    selector = app.multiselect(key="methods_ui")
    assert any("CCD" in str(option) for option in selector.options)
    app.multiselect(key="methods_ui").set_value(["bilinear", "ccd_clean", "ccd_clean_cfa"]).run()
    assert not app.exception
    assert app.selectbox(key="ccd_diag_method").value == "ccd_clean"
    assert any("CCD · Clean" in c.value for c in app.caption)
    table = next(d.value for d in app.dataframe if "PSNR / dB" in d.value.columns)
    assert "CCD · Clean" in set(table["算法"])
    assert "CCD · Clean / CFA" in set(table["算法"])


def test_ccd_diagnostics_work_for_synthetic_source():
    # Regression: the CCD diagnostics block must be scoped independently of
    # the built-in RAW/PDF chart source branch.
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=90).run()
    next(s for s in app.selectbox if s.label == "图像来源").select("合成测试图").run()
    app.multiselect(key="methods_ui").set_value(["bilinear", "ccd_clean"]).run()
    assert not app.exception
    assert app.selectbox(key="ccd_diag_method").value == "ccd_clean"
