import json

import numpy as np
import pytest
from PIL import Image

from demo import run, synthetic_drawing
from src.preprocessing_reference import preprocess_for_ocr


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L", "P", "1"])
def test_binary_output_preserves_dimensions(mode):
    source = synthetic_drawing().convert(mode)
    original = np.array(source).copy()
    result = preprocess_for_ocr(source)
    assert result.processed.size == source.size
    assert result.processed.mode == "L"
    assert set(np.unique(result.processed)) == {0, 255}
    assert np.array_equal(np.array(source), original)
    assert np.isfinite(result.deskew_angle)


def test_blank_page_is_supported():
    result = preprocess_for_ocr(Image.new("RGB", (300, 200), "white"))
    assert result.lines_detected == 0
    assert result.deskew_angle == 0
    assert np.all(np.array(result.processed) == 255)


def test_demo_creates_inspectable_artifacts(tmp_path):
    report = run(tmp_path / "demo")
    assert report["size"] == [1000, 600]
    assert report["recognition_performed"] is False
    assert report["lines_detected"] > 0
    assert json.loads((tmp_path / "demo/report.json").read_text()) == report
    for filename in ("synthetic-drawing.png", "preprocessed.png", "comparison.png"):
        with Image.open(tmp_path / "demo" / filename) as image:
            image.verify()


def test_same_input_is_repeatable():
    source = synthetic_drawing()
    assert np.array_equal(preprocess_for_ocr(source).processed, preprocess_for_ocr(source).processed)


def test_upright_drawing_is_not_rotated():
    assert abs(preprocess_for_ocr(synthetic_drawing()).deskew_angle) < 0.5


@pytest.mark.parametrize("angle", [-4, 4])
def test_rotated_drawing_reports_correct_deskew(angle):
    rotated = synthetic_drawing().rotate(angle, fillcolor="white")
    result = preprocess_for_ocr(rotated)
    assert result.deskew_angle == pytest.approx(-angle, abs=0.6)
