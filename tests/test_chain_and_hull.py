"""Unit and contract tests for Member 3: Freeman Chain Code & Convex Hull."""

from __future__ import annotations

from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.chain_and_hull import compute_chain_and_hull, compute_solidity
from src.contours import analyze_contours
from src.preprocessing import preprocess_and_segment

SWEDISH_DIR = Path(r"E:\Swedish")
REQUIRED_KEYS = {
    "chain_code",
    "chain_code_str",
    "convex_hull",
    "hull_area",
    "solidity",
    "hull_image",
}


def test_synthetic_square_chain_code_wraparound_and_hull() -> None:
    mask = np.zeros((160, 160), dtype=np.uint8)
    cv2.rectangle(mask, (40, 40), (100, 100), 255, -1)
    original = np.full((160, 160, 3), 245, dtype=np.uint8)
    orig_snapshot = original.copy()

    s2 = analyze_contours(mask, original)
    s3 = compute_chain_and_hull(s2["main_contour"], s2["area"], original)

    assert REQUIRED_KEYS.issubset(s3.keys())
    assert isinstance(s3["chain_code"], list)
    assert len(s3["chain_code"]) == len(s2["boundary_points"])
    assert all(isinstance(d, int) and 0 <= d <= 7 for d in s3["chain_code"])
    assert s3["chain_code_str"] == "".join(str(d) for d in s3["chain_code"])

    # Square is convex -> hull_area == area and solidity ~= 1.0
    assert isinstance(s3["hull_area"], float)
    assert isinstance(s3["solidity"], float)
    assert s3["hull_area"] == pytest.approx(s2["area"], rel=1e-3)
    assert s3["solidity"] == pytest.approx(1.0, abs=1e-3)

    # Non-mutation & overlay drawn
    assert np.array_equal(original, orig_snapshot)
    assert s3["hull_image"].shape == original.shape
    assert s3["hull_image"].dtype == np.uint8
    assert not np.array_equal(s3["hull_image"], original)


def test_grayscale_original_fallback_and_solidity_zero_guard() -> None:
    assert compute_solidity(100.0, 0.0) == 0.0
    assert compute_solidity(100.0, -5.0) == 0.0

    mask = np.zeros((140, 140), dtype=np.uint8)
    cv2.circle(mask, (70, 70), 35, 255, -1)
    gray_orig = np.full((140, 140), 240, dtype=np.uint8)
    gray_snapshot = gray_orig.copy()

    s2 = analyze_contours(mask, gray_orig)
    s3 = compute_chain_and_hull(s2["main_contour"], s2["area"], gray_orig)

    assert np.array_equal(gray_orig, gray_snapshot)
    assert s3["hull_image"].shape == (140, 140, 3)
    assert s3["hull_image"].dtype == np.uint8
    # Red convex hull (B=0, G=0, R=255) pixels should be visible
    red_px = np.all(s3["hull_image"] == np.array([0, 0, 255], dtype=np.uint8), axis=2)
    assert int(np.count_nonzero(red_px)) > 20


def test_non_adjacent_contour_raises_value_error() -> None:
    # Sparse 4-point contour (like CHAIN_APPROX_SIMPLE) must raise ValueError
    sparse = np.array([[[10, 10]], [[50, 10]], [[50, 50]], [[10, 50]]], dtype=np.int32)
    original = np.full((80, 80, 3), 255, dtype=np.uint8)
    with pytest.raises(ValueError, match="non-adjacent"):
        compute_chain_and_hull(sparse, 1600.0, original)


@pytest.mark.skipif(not SWEDISH_DIR.exists(), reason="E:\\Swedish dataset not available")
def test_swedish_leaf9_m1_m2_m3_handoff() -> None:
    s1 = preprocess_and_segment(SWEDISH_DIR / "Train" / "Leaf 9" / "1908.jpg")
    s2 = analyze_contours(s1["binary_mask"], s1["original"])
    s3 = compute_chain_and_hull(s2["main_contour"], s2["area"], s1["original"])

    assert REQUIRED_KEYS.issubset(s3.keys())
    assert len(s3["chain_code"]) == len(s2["boundary_points"])
    assert len(s3["chain_code"]) > 1000
    assert s3["hull_area"] > s2["area"]
    # Compound pinnate leaf has low solidity (roughly 0.4 - 0.7)
    assert 0.35 < s3["solidity"] < 0.75
    assert s3["hull_image"].shape == s1["original"].shape
