"""Tests for the geometric shape descriptors."""

import cv2
import numpy as np
import pytest

from src.descriptors import compute_descriptors


def _measure(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(c)
    hull_area = cv2.contourArea(cv2.convexHull(c))
    return compute_descriptors(c, area, cv2.arcLength(c, True), hull_area, area / hull_area)


def test_circle():
    mask = np.zeros((300, 300), np.uint8)
    cv2.circle(mask, (150, 150), 100, 255, -1)
    r = _measure(mask)
    assert r["circularity"] == pytest.approx(0.9, abs=0.05)
    assert r["aspect_ratio"] == pytest.approx(1.0, abs=0.01)
    assert r["extent"] == pytest.approx(np.pi / 4, abs=0.02)
    assert r["equivalent_diameter"] == pytest.approx(200, abs=3)


def test_rectangle():
    mask = np.zeros((300, 400), np.uint8)
    cv2.rectangle(mask, (50, 50), (249, 149), 255, -1)
    r = _measure(mask)
    assert r["bounding_box"] == (50, 50, 200, 100)
    assert r["aspect_ratio"] == pytest.approx(2.0)
    assert r["extent"] == pytest.approx(1.0, abs=0.02)
    assert r["elongation"] == pytest.approx(2.0, abs=0.05)


def test_zero_guard():
    line = np.array([[[0, 0]], [[1, 0]], [[2, 0]]], np.int32)
    assert compute_descriptors(line, 0.0, 0.0, 0.0, 0.0)["circularity"] == 0.0
