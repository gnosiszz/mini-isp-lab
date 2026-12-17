import csv
import json
import sys

import numpy as np
import pytest
from PIL import Image

import report
from mini_isp.metrics import quality


def test_quality_zero_border():
    image = np.zeros((12, 12, 3), dtype=np.float32)
    output = image.copy()
    output[0] = 1
    assert quality(output, image, border=0)["psnr_db"] == pytest.approx(10*np.log10(12))
    assert quality(output, image, border=1)["psnr_db"] == float("inf")
    with pytest.raises(ValueError, match="border"):
        quality(output, image, border=-1)


def test_report_registry(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "ROOT", tmp_path)
    monkeypatch.setattr(report, "SCENES", ["fabric", "text"])
    monkeypatch.setattr(sys, "argv", ["report", "--size", "96", "--repeats", "1"])
    readme = tmp_path / "README.md"
    readme.write_text("intro<!-- BENCHMARK:START -->old<!-- BENCHMARK:END -->end")
    report.main()
    out = tmp_path / "docs" / "results"
    data = json.loads((out / "benchmark.json").read_text(encoding="utf8"))
    methods = list(report.ALGORITHMS)
    if data["cnn"]["available"]:
        methods.append("cnn")
    assert [r["method"] for r in data["results"]] == methods * 2
    assert [a["id"] for a in data["algorithms"]] == methods
    with (out / "benchmark.csv").open(encoding="utf-8-sig") as f:
        assert [r["method"] for r in csv.DictReader(f)] == methods * 2
    summary = readme.read_text(encoding="utf8")
    assert summary.startswith("intro") and summary.endswith("end")
    for m in methods:
        assert (out / f"fabric_{m}.png").is_file()
        assert report.algorithm_info(m)["name"] in summary
    assert (out / "interactive_comparison.html").is_file()
    assert (out / "text_comparison.html").is_file()
    assert (out / "text_reference.png").is_file()
    assert summary.count("| 小字 |") == len(methods)


@pytest.mark.parametrize("count", [6, 9, 10])
def test_contact_sheet_last_tile(tmp_path, count):
    path = tmp_path / "sheet.png"
    images = {str(i): np.ones((96, 96, 3)) for i in range(count)}
    report.contact_sheet(images, "test", path)
    row, col = divmod(count-1, 3)
    with Image.open(path) as sheet:
        assert sheet.getpixel((16+400*col+383, 79+436*row+383)) == (255, 255, 255)


def test_text_chart_neutral_and_fixed_scale():
    full = report.synthetic_frame("text", 512).reference
    np.testing.assert_array_equal(full[..., 0], full[..., 1])
    np.testing.assert_array_equal(full[..., 0], full[..., 2])
    assert full.dtype == np.float32
    assert np.unique(full).size > 20
    for size in (96, 256, 768, 1024):
        ref = report.synthetic_frame("text", size).reference
        center = size // 2
        np.testing.assert_array_equal(ref[center-48:center+48, center-48:center+48],
                                      full[208:304, 208:304])
