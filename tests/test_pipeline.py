import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.benchmark import degrade, render_page, run_benchmark
from src.pipeline import enhance, four_point_transform, order_corners, scan_photo


def test_order_corners_any_permutation():
    rect = np.array([[10, 10], [200, 15], [195, 300], [5, 295]], dtype=np.float32)
    expected = order_corners(rect)
    for _ in range(10):
        shuffled = rect[np.random.permutation(4)]
        assert np.allclose(order_corners(shuffled), expected)


def test_transform_recovers_page_shape():
    page = render_page(0)
    h, w = page.shape[:2]
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    out = four_point_transform(page, corners)
    assert out.shape[0] > 0 and out.shape[1] > 0
    assert abs(out.shape[1] - w) < 8 and abs(out.shape[0] - h) < 8


def test_enhance_outputs_binary():
    page = render_page(1)
    clean = enhance(page)
    assert clean.ndim == 2
    assert set(np.unique(clean)).issubset({0, 255})


def test_scan_photo_on_degraded_photo():
    photo = degrade(render_page(2), 2)
    result = scan_photo(photo)
    assert result["scan"].size > 0
    assert result["page_detected"] in (True, False)


def test_benchmark_smoke():
    report = run_benchmark(3)
    assert report["samples"] == 3
    assert 0.0 <= report["page_detection_rate"] <= 1.0


if __name__ == "__main__":
    test_order_corners_any_permutation()
    test_transform_recovers_page_shape()
    test_enhance_outputs_binary()
    test_scan_photo_on_degraded_photo()
    test_benchmark_smoke()
    print("pipeline tests passed")
