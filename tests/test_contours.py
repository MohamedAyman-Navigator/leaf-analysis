"""Automated unit and contract tests for Member 2: Contour Detection (src/contours.py)."""

from __future__ import annotations

from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.contours import analyze_contours
from src.preprocessing import preprocess_and_segment

SWEDISH_DIR = Path(r"E:\Swedish")
REQUIRED_KEYS = {
    "main_contour",
    "boundary_points",
    "area",
    "perimeter",
    "contour_image",
}


def _assert_8_connected(boundary_points: np.ndarray) -> None:
    """Verify consecutive boundary points (including wrap-around) are 8-connected."""
    assert boundary_points.ndim == 2 and boundary_points.shape[1] == 2
    assert len(boundary_points) >= 4
    rolled = np.roll(boundary_points, -1, axis=0)
    diffs = np.abs(rolled - boundary_points)
    chebyshev = np.max(diffs, axis=1)
    assert np.all(chebyshev <= 1), (
        f"Non-8-connected jump detected (max step={int(chebyshev.max())}); "
        "ensure cv2.CHAIN_APPROX_NONE is used."
    )


def test_synthetic_rectangle_contract_and_8_connectivity() -> None:
    mask = np.zeros((200, 300), dtype=np.uint8)
    # 101x61 filled rectangle (x: 50..150, y: 40..100) -> contour area ~ 100*60 = 6000
    cv2.rectangle(mask, (50, 40), (150, 100), 255, -1)
    original = np.full((200, 300, 3), 245, dtype=np.uint8)
    orig_snapshot = original.copy()

    res = analyze_contours(mask, original)

    # 1. Required keys & types
    assert REQUIRED_KEYS.issubset(res.keys())
    assert isinstance(res["main_contour"], np.ndarray)
    assert res["main_contour"].ndim == 3 and res["main_contour"].shape[1:] == (1, 2)
    assert isinstance(res["boundary_points"], np.ndarray)
    assert res["boundary_points"].shape == (len(res["main_contour"]), 2)
    assert isinstance(res["area"], float)
    assert isinstance(res["perimeter"], float)
    assert isinstance(res["contour_image"], np.ndarray)
    assert res["contour_image"].shape == original.shape
    assert res["contour_image"].dtype == np.uint8

    # 2. Known geometry accuracy
    assert abs(res["area"] - 6000.0) <= 5.0
    assert abs(res["perimeter"] - 320.0) <= 2.0

    # 3. Strict 8-connectivity (critical for Member 3 Freeman Chain Code)
    _assert_8_connected(res["boundary_points"])

    # 4. Non-mutation of caller's original image + visible contour overlay
    assert np.array_equal(original, orig_snapshot), "analyze_contours mutated original in-place!"
    assert not np.array_equal(res["contour_image"], original), "No contour drawn on contour_image!"


def test_grayscale_original_fallback_draws_green_bgr_contour() -> None:
    mask = np.zeros((160, 200), dtype=np.uint8)
    cv2.rectangle(mask, (40, 30), (140, 120), 255, -1)
    gray_original = np.full((160, 200), 240, dtype=np.uint8)
    gray_snapshot = gray_original.copy()

    res = analyze_contours(mask, gray_original)

    assert np.array_equal(gray_original, gray_snapshot)
    contour_img = res["contour_image"]
    assert contour_img.shape == (160, 200, 3)
    assert contour_img.dtype == np.uint8
    # Verify green (B=0, G=255, R=0) contour pixels were drawn in color
    green_pixels = np.all(contour_img == np.array([0, 255, 0], dtype=np.uint8), axis=2)
    assert int(np.count_nonzero(green_pixels)) > 100


def test_empty_mask_raises_value_error() -> None:
    empty_mask = np.zeros((100, 100), dtype=np.uint8)
    original = np.full((100, 100, 3), 255, dtype=np.uint8)

    with pytest.raises(ValueError, match="No external contours"):
        analyze_contours(empty_mask, original)


def test_shape_mismatch_and_non_2d_mask_raise_value_error() -> None:
    mask_3d = np.zeros((100, 100, 3), dtype=np.uint8)
    original = np.full((100, 100, 3), 255, dtype=np.uint8)
    with pytest.raises(ValueError, match="2D array"):
        analyze_contours(mask_3d, original)

    mask_2d = np.zeros((100, 100), dtype=np.uint8)
    mismatched_orig = np.full((80, 100, 3), 255, dtype=np.uint8)
    with pytest.raises(ValueError, match="do not match"):
        analyze_contours(mask_2d, mismatched_orig)


@pytest.mark.skipif(not SWEDISH_DIR.exists(), reason="E:\\Swedish dataset not available")
@pytest.mark.parametrize(
    "rel_path",
    [
        Path("Train/Leaf 9/1908.jpg"),   # Compound pinnate leaf
        Path("Train/Leaf 13/2347.jpg"),  # Lobed leaf with preserved white-paper pockets
    ],
)
def test_swedish_leaf_m1_to_m2_handoff(rel_path: Path) -> None:
    s1 = preprocess_and_segment(SWEDISH_DIR / rel_path)
    orig_copy = s1["original"].copy()

    s2 = analyze_contours(s1["binary_mask"], s1["original"])

    assert REQUIRED_KEYS.issubset(s2.keys())
    assert s2["area"] > 1000.0
    assert s2["perimeter"] > 200.0
    assert s2["contour_image"].shape == s1["original"].shape
    assert np.array_equal(s1["original"], orig_copy)
    _assert_8_connected(s2["boundary_points"])
