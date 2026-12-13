"""Automated unit and contract tests for Member 1: Image Preprocessing & Segmentation."""

from __future__ import annotations

from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import (
    DEFAULT_CONFIG,
    fill_mask_holes,
    load_image,
    make_debug_strip,
    preprocess_and_segment,
)

SWEDISH_DIR = Path(r"E:\Swedish")

REQUIRED_KEYS = {
    "image_path",
    "original",
    "gray",
    "binary_raw",
    "binary_mask",
    "segmented_leaf",
    "otsu_threshold",
    "scale_factor",
    "pad",
    "coverage_ratio",
}


def _make_synthetic_leaf(
    height: int = 1200,
    width: int = 800,
    add_glare_hole: bool = True,
    add_specks: bool = True,
    touch_edge: bool = False,
) -> np.ndarray:
    """Create a synthetic green leaf on a white scanner background."""
    img = np.full((height, width, 3), 248, dtype=np.uint8)
    cx, cy = width // 2, height // 2
    axes = (width // 3, height // 2 - 5 if touch_edge else height // 3)
    cv2.ellipse(img, (cx, cy), axes, 0, 0, 360, (45, 115, 50), -1)

    # Add a thin pale yellow-green petiole/stem
    stem_bottom = height - 1 if touch_edge else min(height - 30, cy + axes[1] + 80)
    cv2.line(img, (cx, cy + axes[1] - 10), (cx, stem_bottom), (95, 185, 165), 10)

    if add_glare_hole:
        # Realistic internal pale greenish vein/glare hole (brighter than Otsu, tinted green)
        cv2.circle(img, (cx, cy - 30), 16, (165, 205, 165), -1)
        # Plus a small pinhole glare spot
        cv2.circle(img, (cx + 40, cy + 10), 4, (245, 245, 245), -1)

    if add_specks:
        # Detached background dust specks
        cv2.circle(img, (40, 40), 4, (60, 60, 60), -1)
        cv2.circle(img, (width - 45, 50), 3, (50, 50, 50), -1)
        cv2.circle(img, (55, height - 45), 5, (70, 70, 70), -1)

    return img


def _assert_contract(
    result: dict,
    orig_h: int,
    orig_w: int,
    config: dict | None = None,
) -> None:
    assert REQUIRED_KEYS.issubset(result.keys())

    original = result["original"]
    gray = result["gray"]
    binary_raw = result["binary_raw"]
    binary_mask = result["binary_mask"]
    segmented_leaf = result["segmented_leaf"]
    pad = result["pad"]

    # 1. Exact dimensions match
    assert original.ndim == 3 and original.shape[2] == 3
    assert segmented_leaf.shape == original.shape
    assert gray.shape == original.shape[:2]
    assert binary_raw.shape == original.shape[:2]
    assert binary_mask.shape == original.shape[:2]

    # 2. binary_mask is 2D uint8 with values strictly in {0, 255}
    assert binary_mask.ndim == 2
    assert binary_mask.dtype == np.uint8
    unique_vals = set(np.unique(binary_mask).tolist())
    assert unique_vals.issubset({0, 255}), f"Unexpected mask values: {unique_vals}"

    # 3. Aspect ratio matches original within rounding tolerance
    unpadded_h = original.shape[0] - 2 * pad
    unpadded_w = original.shape[1] - 2 * pad
    orig_ar = orig_w / orig_h
    proc_ar = unpadded_w / unpadded_h
    assert abs(orig_ar - proc_ar) <= 0.015, (
        f"Aspect ratio distorted: orig={orig_ar:.4f}, proc={proc_ar:.4f}"
    )

    # 4. Zero foreground pixels touch the outer 1-pixel border
    border_pixels = np.concatenate(
        [
            binary_mask[0, :],
            binary_mask[-1, :],
            binary_mask[:, 0],
            binary_mask[:, -1],
        ]
    )
    assert np.count_nonzero(border_pixels) == 0, "Foreground touches outer border!"

    # 5. Zero non-background internal leaf holes remain in binary_mask
    refilled = fill_mask_holes(binary_mask, bgr_image=original, config=config)
    assert np.array_equal(binary_mask, refilled), (
        "Non-background internal leaf holes remain in binary_mask!"
    )

    # 6. Scalar metadata sanity
    assert isinstance(result["otsu_threshold"], float)
    assert isinstance(result["scale_factor"], float) and result["scale_factor"] > 0
    assert isinstance(pad, int) and pad >= 0
    expected_cov = float(np.count_nonzero(binary_mask)) / float(binary_mask.size)
    assert pytest.approx(expected_cov, rel=1e-6) == result["coverage_ratio"]


def test_synthetic_leaf_contract_and_hole_filling(tmp_path: Path) -> None:
    img = _make_synthetic_leaf(
        1200, 800, add_glare_hole=True, add_specks=True, touch_edge=True
    )
    img_path = tmp_path / "synthetic leaf.jpg"
    cv2.imwrite(str(img_path), img)

    result = preprocess_and_segment(img_path)
    _assert_contract(result, orig_h=1200, orig_w=800)

    # Detached specks removed and single outer contour returned
    contours, _ = cv2.findContours(
        result["binary_mask"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    assert len(contours) == 1, f"Expected 1 external contour, got {len(contours)}"
    assert 0.05 < result["coverage_ratio"] < 0.85


def test_background_paper_pocket_preserved_between_overlapping_lobes(
    tmp_path: Path,
) -> None:
    """Enclosed bright white-paper pockets between overlapping lobes must stay 0."""
    img = np.full((800, 600, 3), 248, dtype=np.uint8)
    # Draw a ring-like pair of overlapping lobes enclosing a clear white-paper pocket
    cv2.ellipse(img, (300, 400), (180, 220), 0, 0, 360, (40, 110, 45), -1)
    cv2.circle(img, (300, 400), 32, (248, 248, 248), -1)

    p = tmp_path / "lobed_pocket.png"
    cv2.imwrite(str(p), img)

    result = preprocess_and_segment(p)
    _assert_contract(result, orig_h=800, orig_w=600)

    # Center of the white-paper pocket must remain background (0)
    h, w = result["binary_mask"].shape
    assert result["binary_mask"][h // 2, w // 2] == 0

    # External contour is still a single clean closed contour for Member 2
    contours, _ = cv2.findContours(
        result["binary_mask"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    assert len(contours) == 1


def test_tiff_loading_and_debug_strip(tmp_path: Path) -> None:
    img = _make_synthetic_leaf(900, 1400, add_glare_hole=False, add_specks=False)
    tif_path = tmp_path / "sample_leaf.tiff"
    assert cv2.imwrite(str(tif_path), img)

    loaded = load_image(tif_path)
    assert loaded.shape == (900, 1400, 3)
    assert loaded.dtype == np.uint8

    result = preprocess_and_segment(tif_path)
    _assert_contract(result, orig_h=900, orig_w=1400)

    strip = make_debug_strip(result, tile_height=240)
    assert strip.ndim == 3 and strip.shape[2] == 3
    assert strip.dtype == np.uint8
    assert strip.shape[0] > 240 and strip.shape[1] > 500


def test_compound_leaf_significant_strategy(tmp_path: Path) -> None:
    img = np.full((800, 600, 3), 250, dtype=np.uint8)
    # Two detached leaflets + 1 tiny noise speck
    cv2.ellipse(img, (220, 400), (80, 160), 0, 0, 360, (40, 110, 45), -1)
    cv2.ellipse(img, (400, 400), (70, 140), 0, 0, 360, (40, 110, 45), -1)
    cv2.circle(img, (40, 40), 3, (30, 30, 30), -1)

    p = tmp_path / "compound.png"
    cv2.imwrite(str(p), img)

    cfg = dict(DEFAULT_CONFIG)
    cfg["component_strategy"] = "significant"
    cfg["min_component_ratio"] = 0.05

    result = preprocess_and_segment(p, config=cfg)
    _assert_contract(result, orig_h=800, orig_w=600, config=cfg)

    num_labels, _, _, _ = cv2.connectedComponentsWithStats(result["binary_mask"])
    assert num_labels == 3, f"Expected 2 leaflets, got {num_labels - 1}"


def test_missing_file_raises() -> None:
    with pytest.raises(FileNotFoundError):
        preprocess_and_segment(Path("non_existent_leaf_image_12345.jpg"))


@pytest.mark.skipif(not SWEDISH_DIR.exists(), reason="E:\\Swedish dataset not available")
def test_swedish_dataset_sample_per_species() -> None:
    train_dir = SWEDISH_DIR / "Train"
    species_dirs = sorted(
        [d for d in train_dir.iterdir() if d.is_dir()],
        key=lambda p: int(p.name.split()[-1]) if p.name.split()[-1].isdigit() else p.name,
    )
    assert len(species_dirs) > 0

    for sp_dir in species_dirs:
        first_img = sorted(sp_dir.glob("*.jpg"))[0]
        raw = load_image(first_img)
        result = preprocess_and_segment(first_img)
        _assert_contract(result, orig_h=raw.shape[0], orig_w=raw.shape[1])
        contours, _ = cv2.findContours(
            result["binary_mask"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )
        assert len(contours) == 1
        assert 0.01 <= result["coverage_ratio"] <= 0.85, (
            f"Unexpected coverage {result['coverage_ratio']:.4f} for {first_img}"
        )


@pytest.mark.skipif(not SWEDISH_DIR.exists(), reason="E:\\Swedish dataset not available")
def test_swedish_key_compound_and_lobed_cases() -> None:
    """Verify Leaf 9/1908 (unbroken stem), Leaf 9/1958, and Leaf 13/2347 pockets."""
    leaf9_1908 = SWEDISH_DIR / "Train" / "Leaf 9" / "1908.jpg"
    res_1908 = preprocess_and_segment(leaf9_1908)
    assert res_1908["coverage_ratio"] >= 0.25, "Leaf 9/1908 rachis should remain intact"
    contours, _ = cv2.findContours(
        res_1908["binary_mask"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    assert len(contours) == 1

    # Leaf 13/2347 must preserve its enclosed white-paper pockets above the lowest leaflets
    leaf13_2347 = SWEDISH_DIR / "Train" / "Leaf 13" / "2347.jpg"
    res_2347 = preprocess_and_segment(leaf13_2347)
    uncond_2347 = fill_mask_holes(res_2347["binary_mask"], bgr_image=None)
    preserved_2347 = int(
        np.count_nonzero(cv2.bitwise_and(uncond_2347, cv2.bitwise_not(res_2347["binary_mask"])))
    )
    assert preserved_2347 >= 1000, (
        f"Expected white-paper pockets preserved in Leaf 13/2347, got {preserved_2347}px"
    )

    # Leaf 13/2366 must preserve its lower-left triangular white-paper pocket
    leaf13_2366 = SWEDISH_DIR / "Train" / "Leaf 13" / "2366.jpg"
    res_2366 = preprocess_and_segment(leaf13_2366)
    uncond_2366 = fill_mask_holes(res_2366["binary_mask"], bgr_image=None)
    preserved_2366 = int(
        np.count_nonzero(cv2.bitwise_and(uncond_2366, cv2.bitwise_not(res_2366["binary_mask"])))
    )
    assert preserved_2366 >= 300, (
        f"Expected white-paper pocket preserved in Leaf 13/2366, got {preserved_2366}px"
    )
