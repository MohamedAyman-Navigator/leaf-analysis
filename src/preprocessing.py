"""Member 1: Classical Image Preprocessing & Segmentation for Leaf Shape Analysis.

This module uses ONLY classical Computer Vision (OpenCV + NumPy) to load leaf
images, normalize their scale without distorting aspect ratio, add a safety
border, and produce a clean binary mask for downstream contour extraction,
convex hull analysis, geometric feature computation, and GUI display.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

DEFAULT_CONFIG: dict[str, Any] = {
    "max_dim": 800,
    "pad": 20,
    "blur_ksize": (5, 5),
    "use_color_assist": True,
    "color_blur_ksize": (3, 3),
    "color_sat_threshold": 28,
    "color_lab_dist_threshold": 12.0,
    "color_bg_lum_margin": 25.0,  # Gate out near-white scanner paper pixels
    "morph_close_ksize": 3,
    "morph_close_iterations": 1,
    "morph_open_ksize": 3,
    "component_strategy": "significant",  # "largest" or "significant"
    "min_component_ratio": 0.02,
    "min_component_area": 100,
    # Background-aware hole filling parameters
    "hole_bg_aware": True,
    "hole_bg_min_area": 60,
    "hole_bg_lum_margin": 48.0,
    "hole_bg_max_chroma": 8.0,
    "hole_bg_pixel_lum_margin": 55.0,
    "hole_bg_pixel_max_chroma": 10.0,
    "hole_bg_min_fraction": 0.35,
}


def _merge_config(config: dict[str, Any] | None) -> dict[str, Any]:
    merged = dict(DEFAULT_CONFIG)
    if config:
        merged.update(config)
    return merged


def _ensure_odd_ksize(k: int) -> int:
    k = max(1, int(k))
    return k if k % 2 == 1 else k + 1


def load_image(image_path: str | Path) -> np.ndarray:
    """Load an image reliably from a Windows/Unicode path as 3-channel BGR uint8.

    Supports .jpg, .jpeg, .png, .bmp, .tif, .tiff cleanly via np.fromfile +
    cv2.imdecode so Unicode or spaces in Windows paths never fail.
    """
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")

    raw_bytes = np.fromfile(str(path), dtype=np.uint8)
    if raw_bytes.size == 0:
        raise ValueError(f"Image file is empty: {path}")

    img = cv2.imdecode(raw_bytes, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"OpenCV failed to decode image: {path}")

    # Normalize bit depth to uint8 if 16-bit TIFF or float
    if img.dtype == np.uint16:
        img = (img / 256.0).clip(0, 255).astype(np.uint8)
    elif img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # Normalize channels to 3-channel BGR
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        # Composite transparent pixels onto white background
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        bgr = img[:, :, :3].astype(np.float32)
        white = np.full_like(bgr, 255.0)
        img = (bgr * alpha + white * (1.0 - alpha)).clip(0, 255).astype(np.uint8)
    elif img.shape[2] != 3:
        raise ValueError(f"Unsupported channel count {img.shape[2]} in {path}")

    return img


def resize_and_pad(
    image: np.ndarray,
    max_dim: int = 800,
    pad: int = 20,
    border_value: tuple[int, int, int] = (255, 255, 255),
) -> tuple[np.ndarray, float]:
    """Resize uniformly by longest edge without stretching, then pad white border.

    Returns:
        (padded_image, scale_factor)
    """
    if max_dim <= 0:
        raise ValueError(f"max_dim must be positive, got {max_dim}")
    if pad < 0:
        raise ValueError(f"pad must be non-negative, got {pad}")

    h, w = image.shape[:2]
    longest = max(h, w)
    scale_factor = float(max_dim) / float(longest)

    new_w = max(1, int(round(w * scale_factor)))
    new_h = max(1, int(round(h * scale_factor)))

    interp = cv2.INTER_AREA if scale_factor < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(image, (new_w, new_h), interpolation=interp)

    if pad > 0:
        padded = cv2.copyMakeBorder(
            resized,
            top=pad,
            bottom=pad,
            left=pad,
            right=pad,
            borderType=cv2.BORDER_CONSTANT,
            value=border_value,
        )
    else:
        padded = resized

    return padded, scale_factor


def estimate_background_stats(
    bgr_image: np.ndarray,
    pad: int = 20,
) -> dict[str, float]:
    """Estimate the scanner paper background luminance and LAB chromaticity.

    Samples the 1-pixel perimeter of the unpadded image region (just inside the
    artificial white safety border) to capture true scanner paper appearance.
    """
    h, w = bgr_image.shape[:2]
    if pad > 0 and h > 2 * pad + 2 and w > 2 * pad + 2:
        region = bgr_image[pad:-pad, pad:-pad]
    else:
        region = bgr_image

    gray_r = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    lab_r = cv2.cvtColor(region, cv2.COLOR_BGR2LAB).astype(np.float32)

    border_gray = np.concatenate(
        [gray_r[0, :], gray_r[-1, :], gray_r[:, 0], gray_r[:, -1]]
    )
    border_lab = np.vstack(
        [lab_r[0, :], lab_r[-1, :], lab_r[:, 0], lab_r[:, -1]]
    )

    return {
        "gray": float(np.median(border_gray)),
        "lab_l": float(np.median(border_lab[:, 0])),
        "lab_a": float(np.median(border_lab[:, 1])),
        "lab_b": float(np.median(border_lab[:, 2])),
    }


def to_grayscale_and_blur(
    bgr_image: np.ndarray,
    blur_ksize: tuple[int, int] = (5, 5),
) -> tuple[np.ndarray, np.ndarray]:
    """Convert BGR image to grayscale and apply light Gaussian smoothing."""
    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
    kx = _ensure_odd_ksize(blur_ksize[0])
    ky = _ensure_odd_ksize(blur_ksize[1])
    blurred = cv2.GaussianBlur(gray, (kx, ky), 0)
    return gray, blurred


def threshold_leaf(
    blurred_gray: np.ndarray,
    bgr_image: np.ndarray | None = None,
    config: dict[str, Any] | None = None,
    bg_stats: dict[str, float] | None = None,
) -> tuple[np.ndarray, float]:
    """Segment leaf (255) from white background (0) via Otsu inverse thresholding.

    Optionally combines Grayscale Otsu with a background-gated classical HSV
    Saturation + LAB Chroma assist when `use_color_assist=True` to recover pale
    green/yellow stems and petioles without bleeding into bright white paper
    gaps between closely spaced leaflets.
    """
    cfg = _merge_config(config)
    otsu_val, binary_raw = cv2.threshold(
        blurred_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    if cfg["use_color_assist"] and bgr_image is not None:
        if bg_stats is None:
            bg_stats = estimate_background_stats(bgr_image, pad=int(cfg["pad"]))

        # Use a light 3x3 blur (not 5x5) so leaflet color does not smear across
        # narrow 2-4 px white paper gaps between adjacent leaflets.
        ck = cfg.get("color_blur_ksize", (3, 3))
        ckx = _ensure_odd_ksize(ck[0])
        cky = _ensure_odd_ksize(ck[1])
        color_bgr = (
            cv2.GaussianBlur(bgr_image, (ckx, cky), 0)
            if (ckx > 1 or cky > 1)
            else bgr_image
        )

        hsv = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2HSV)
        sat = hsv[:, :, 1]
        sat_mask = sat >= int(cfg["color_sat_threshold"])

        # LAB chroma distance relative to the image's estimated white-paper border
        lab = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        chroma_dist = np.hypot(
            lab[:, :, 1] - bg_stats["lab_a"],
            lab[:, :, 2] - bg_stats["lab_b"],
        )
        lab_mask = chroma_dist >= float(cfg["color_lab_dist_threshold"])

        # Gate out near-white scanner paper pixels using unblurred luminance
        raw_gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
        lum_gate = raw_gray <= (bg_stats["gray"] - float(cfg["color_bg_lum_margin"]))

        color_mask = np.where(sat_mask & lab_mask & lum_gate, 255, 0).astype(np.uint8)
        binary_raw = cv2.bitwise_or(binary_raw, color_mask)

    return binary_raw.astype(np.uint8), float(otsu_val)


def fill_mask_holes(
    mask: np.ndarray,
    bgr_image: np.ndarray | None = None,
    bg_stats: dict[str, float] | None = None,
    config: dict[str, Any] | None = None,
) -> np.ndarray:
    """Fill internal leaf holes via border flood-fill, preserving background pockets.

    When `bgr_image` is provided and `hole_bg_aware=True`, each enclosed black
    component is compared against the image's estimated white-paper border.
    Legitimate bright, low-chroma background paper pockets between overlapping
    lobes or compound leaflets remain `0`, while small or non-background
    internal leaf holes (pale veins, specular glare spots) are filled to `255`.
    """
    cfg = _merge_config(config)
    h, w = mask.shape[:2]
    binary = np.where(mask > 0, 255, 0).astype(np.uint8)

    # Pad by 1 pixel of guaranteed background so a single floodFill from (0, 0)
    # reaches the entire exterior even if foreground touched an edge.
    padded = cv2.copyMakeBorder(
        binary, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0
    )
    flood_mask = np.zeros((h + 4, w + 4), dtype=np.uint8)
    cv2.floodFill(padded, flood_mask, (0, 0), 255)

    exterior = padded[1:-1, 1:-1]
    enclosed_holes = cv2.bitwise_and(
        cv2.bitwise_not(exterior), cv2.bitwise_not(binary)
    )

    if not np.any(enclosed_holes):
        return binary

    if bgr_image is None or not cfg.get("hole_bg_aware", True):
        return cv2.bitwise_or(binary, enclosed_holes)

    if bg_stats is None:
        bg_stats = estimate_background_stats(bgr_image, pad=int(cfg["pad"]))

    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2LAB).astype(np.float32)
    chroma_dist = np.hypot(
        lab[:, :, 1] - bg_stats["lab_a"],
        lab[:, :, 2] - bg_stats["lab_b"],
    )

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        enclosed_holes, connectivity=8
    )

    min_area = int(cfg["hole_bg_min_area"])
    bg_lum_thresh = bg_stats["gray"] - float(cfg["hole_bg_lum_margin"])
    max_chroma = float(cfg["hole_bg_max_chroma"])
    px_lum_thresh = bg_stats["gray"] - float(cfg["hole_bg_pixel_lum_margin"])
    px_max_chroma = float(cfg["hole_bg_pixel_max_chroma"])
    min_bg_frac = float(cfg["hole_bg_min_fraction"])

    filled = binary.copy()
    for label_id in range(1, num_labels):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        comp = labels == label_id

        is_bg_pocket = False
        if area >= min_area:
            comp_gray = gray[comp]
            comp_chroma = chroma_dist[comp]
            p90_gray = float(np.percentile(comp_gray, 90))
            med_chroma = float(np.median(comp_chroma))
            bg_frac = float(
                np.mean((comp_gray >= px_lum_thresh) & (comp_chroma <= px_max_chroma))
            )
            if (
                p90_gray >= bg_lum_thresh
                and med_chroma <= max_chroma
                and bg_frac >= min_bg_frac
            ):
                is_bg_pocket = True

        if not is_bg_pocket:
            filled[comp] = 255

    return filled


def fill_holes(
    mask: np.ndarray,
    bgr_image: np.ndarray | None = None,
    bg_stats: dict[str, float] | None = None,
    config: dict[str, Any] | None = None,
) -> np.ndarray:
    """Backward-compatible alias for `fill_mask_holes`."""
    return fill_mask_holes(mask, bgr_image=bgr_image, bg_stats=bg_stats, config=config)


def filter_connected_components(
    mask: np.ndarray,
    strategy: str = "significant",
    min_component_ratio: float = 0.02,
    min_component_area: int = 100,
) -> np.ndarray:
    """Remove detached background noise using connectedComponentsWithStats.

    Strategies:
        - "largest": keeps only the single largest foreground component.
        - "significant": keeps all foreground components whose area is at least
          `max(min_component_area, min_component_ratio * largest_area)`. Useful
          for compound leaves or slightly detached stems while rejecting specks.
    """
    binary = np.where(mask > 0, 255, 0).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )

    if num_labels <= 1:
        return np.zeros_like(binary)

    areas = stats[1:, cv2.CC_STAT_AREA]
    largest_idx = int(np.argmax(areas)) + 1
    largest_area = int(areas[largest_idx - 1])

    cleaned = np.zeros_like(binary)
    if strategy == "largest":
        cleaned[labels == largest_idx] = 255
    elif strategy == "significant":
        area_thresh = max(
            int(min_component_area), int(round(largest_area * min_component_ratio))
        )
        for label_id in range(1, num_labels):
            if stats[label_id, cv2.CC_STAT_AREA] >= area_thresh:
                cleaned[labels == label_id] = 255
    else:
        raise ValueError(
            f"Unknown component_strategy '{strategy}'. Expected 'largest' or 'significant'."
        )

    return cleaned


def clean_mask(
    binary_raw: np.ndarray,
    config: dict[str, Any] | None = None,
    bgr_image: np.ndarray | None = None,
    bg_stats: dict[str, float] | None = None,
) -> np.ndarray:
    """Apply light elliptical morphology, background-aware hole filling, and CC cleanup."""
    cfg = _merge_config(config)
    mask = np.where(binary_raw > 0, 255, 0).astype(np.uint8)

    close_k = int(cfg["morph_close_ksize"])
    close_iters = int(cfg.get("morph_close_iterations", 1))
    if close_k > 1 and close_iters > 0:
        close_k = _ensure_odd_ksize(close_k)
        kernel_close = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (close_k, close_k)
        )
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE, kernel_close, iterations=close_iters
        )

    # Background-aware hole fill before opening so thin interior leaf rings are sealed
    # while true white-paper pockets between leaflets remain background (0).
    mask = fill_mask_holes(mask, bgr_image=bgr_image, bg_stats=bg_stats, config=cfg)

    open_k = int(cfg["morph_open_ksize"])
    if open_k > 1:
        open_k = _ensure_odd_ksize(open_k)
        kernel_open = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (open_k, open_k)
        )
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)

    mask = filter_connected_components(
        mask,
        strategy=str(cfg["component_strategy"]),
        min_component_ratio=float(cfg["min_component_ratio"]),
        min_component_area=int(cfg["min_component_area"]),
    )

    # Final background-aware hole-fill pass guarantees zero non-background leaf holes
    mask = fill_mask_holes(mask, bgr_image=bgr_image, bg_stats=bg_stats, config=cfg)
    mask = np.where(mask > 0, 255, 0).astype(np.uint8)
    return mask


def preprocess_and_segment(
    image_path: str | Path,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the full Member 1 classical preprocessing & segmentation pipeline.

    Args:
        image_path: Path to the input leaf image.
        config: Optional overrides for `DEFAULT_CONFIG`.

    Returns:
        Dictionary following the standardized Member 1 -> Members 2-5 contract:
            - image_path (str)
            - original (np.ndarray, HxWx3 BGR uint8, resized & padded)
            - gray (np.ndarray, HxW uint8)
            - binary_raw (np.ndarray, HxW uint8 in {0, 255})
            - binary_mask (np.ndarray, HxW uint8 in {0, 255})
            - segmented_leaf (np.ndarray, HxWx3 BGR uint8 isolated via bitwise_and)
            - otsu_threshold (float)
            - scale_factor (float)
            - pad (int)
            - coverage_ratio (float)
    """
    cfg = _merge_config(config)
    raw_bgr = load_image(image_path)

    original, scale_factor = resize_and_pad(
        raw_bgr,
        max_dim=int(cfg["max_dim"]),
        pad=int(cfg["pad"]),
    )
    bg_stats = estimate_background_stats(original, pad=int(cfg["pad"]))
    gray, blurred = to_grayscale_and_blur(
        original, blur_ksize=tuple(cfg["blur_ksize"])
    )
    binary_raw, otsu_threshold = threshold_leaf(
        blurred, bgr_image=original, config=cfg, bg_stats=bg_stats
    )
    binary_mask = clean_mask(
        binary_raw, config=cfg, bgr_image=original, bg_stats=bg_stats
    )

    segmented_leaf = cv2.bitwise_and(original, original, mask=binary_mask)
    coverage_ratio = float(np.count_nonzero(binary_mask)) / float(binary_mask.size)

    return {
        "image_path": str(image_path),
        "original": original,
        "gray": gray,
        "binary_raw": binary_raw,
        "binary_mask": binary_mask,
        "segmented_leaf": segmented_leaf,
        "otsu_threshold": otsu_threshold,
        "scale_factor": scale_factor,
        "pad": int(cfg["pad"]),
        "coverage_ratio": coverage_ratio,
    }


def make_debug_strip(
    result: dict[str, Any],
    tile_height: int = 320,
    footer_text: str | None = None,
) -> np.ndarray:
    """Create a labeled side-by-side BGR debug strip for inspection and GUI use.

    Panels: Original | Grayscale | Raw Otsu | Final Mask | Segmented Leaf
    """
    panels = [
        ("Original", result["original"]),
        ("Grayscale", cv2.cvtColor(result["gray"], cv2.COLOR_GRAY2BGR)),
        ("Raw Otsu", cv2.cvtColor(result["binary_raw"], cv2.COLOR_GRAY2BGR)),
        ("Final Mask", cv2.cvtColor(result["binary_mask"], cv2.COLOR_GRAY2BGR)),
        ("Segmented Leaf", result["segmented_leaf"]),
    ]

    h, w = result["original"].shape[:2]
    scale = float(tile_height) / float(h)
    tile_w = max(120, int(round(w * scale)))
    header_h = 34
    sep_w = 3

    rendered_tiles: list[np.ndarray] = []
    for idx, (label, img) in enumerate(panels):
        resized = cv2.resize(img, (tile_w, tile_height), interpolation=cv2.INTER_AREA)
        header = np.full((header_h, tile_w, 3), (32, 32, 32), dtype=np.uint8)
        cv2.putText(
            header,
            label,
            (10, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )
        tile = np.vstack([header, resized])
        rendered_tiles.append(tile)
        if idx < len(panels) - 1:
            sep = np.full((header_h + tile_height, sep_w, 3), (90, 90, 90), dtype=np.uint8)
            rendered_tiles.append(sep)

    strip = np.hstack(rendered_tiles)

    info = footer_text
    if info is None:
        name = Path(result["image_path"]).name
        info = (
            f"{name} | Otsu: {result['otsu_threshold']:.1f} | "
            f"Coverage: {result['coverage_ratio'] * 100:.2f}% | "
            f"Scale: {result['scale_factor']:.3f} | Pad: {result['pad']}px"
        )
    footer_h = 28
    footer = np.full((footer_h, strip.shape[1], 3), (24, 24, 24), dtype=np.uint8)
    cv2.putText(
        footer,
        info,
        (10, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (210, 230, 210),
        1,
        cv2.LINE_AA,
    )
    return np.vstack([strip, footer])
