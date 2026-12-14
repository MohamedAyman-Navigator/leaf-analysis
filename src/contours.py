"""Member 2: Contour Detection & Boundary Extraction.

Classical Computer Vision module (OpenCV + NumPy only) that extracts the
primary outer leaf contour and 8-connected boundary points from Member 1's
clean binary mask.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def analyze_contours(
    binary_mask: np.ndarray,
    original: np.ndarray,
) -> dict[str, Any]:
    """Extract the primary outer leaf contour, area, perimeter, and overlay.

    Args:
        binary_mask: 2D ``np.uint8`` mask from Member 1 with values strictly in
            ``{0, 255}`` (0 = background, 255 = leaf foreground), guaranteed to
            have zero foreground pixels touching the outer 1-pixel border.
        original: 3-channel BGR ``np.uint8`` image from Member 1 (resized and
            padded), pixel-aligned with ``binary_mask``. Drawn onto a copy so
            the caller's array is never mutated.

    Returns:
        Dictionary containing:
            - ``main_contour`` (np.ndarray): Largest external contour ``(N, 1, 2)``.
            - ``boundary_points`` (np.ndarray): 8-connected ``(N, 2)`` coordinates.
            - ``area`` (float): Contour area via ``cv2.contourArea``.
            - ``perimeter`` (float): Closed contour perimeter via ``cv2.arcLength``.
            - ``contour_image`` (np.ndarray): BGR ``np.uint8`` copy of ``original``
              with the detected contour drawn.
    """
    if binary_mask is None or binary_mask.size == 0:
        raise ValueError("binary_mask is empty or None.")
    if original is None or original.size == 0:
        raise ValueError("original image is empty or None.")
    if binary_mask.ndim != 2:
        raise ValueError(
            f"binary_mask must be a 2D array, got shape {binary_mask.shape}."
        )
    if original.shape[:2] != binary_mask.shape:
        raise ValueError(
            f"original spatial dimensions {original.shape[:2]} do not match "
            f"binary_mask shape {binary_mask.shape}."
        )

    mask = np.where(binary_mask > 0, 255, 0).astype(np.uint8)

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE,
    )
    if not contours:
        raise ValueError("No external contours found in binary_mask.")

    main_contour = max(contours, key=cv2.contourArea)
    boundary_points = main_contour.reshape(-1, 2)

    area = float(cv2.contourArea(main_contour))
    perimeter = float(cv2.arcLength(main_contour, closed=True))

    if original.ndim == 2:
        contour_image = cv2.cvtColor(original, cv2.COLOR_GRAY2BGR)
    else:
        contour_image = original.copy()
    cv2.drawContours(
        contour_image,
        [main_contour],
        contourIdx=-1,
        color=(0, 255, 0),
        thickness=2,
    )

    return {
        "main_contour": main_contour,
        "boundary_points": boundary_points,
        "area": area,
        "perimeter": perimeter,
        "contour_image": contour_image,
    }
