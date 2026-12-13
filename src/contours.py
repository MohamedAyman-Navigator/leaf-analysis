"""Member 2: Contour Detection & Boundary Extraction.

Classical Computer Vision module (OpenCV + NumPy only) that extracts the
primary outer leaf contour and 8-connected boundary points from Member 1's
clean binary mask.
"""

from __future__ import annotations

from typing import Any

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
            padded), pixel-aligned with ``binary_mask``. Always draw contour
            overlays on a copy of this image, never on a fresh ``cv2.imread()``.

    Implementation Requirements:
        - Must call ``cv2.findContours(binary_mask, cv2.RETR_EXTERNAL,
          cv2.CHAIN_APPROX_NONE)`` so consecutive boundary points remain
          8-connected for Member 3's Freeman Chain Code.
        - Select the largest external contour by area as ``main_contour``.

    Returns:
        Dictionary containing:
            - ``main_contour`` (np.ndarray): Largest external contour ``(N, 1, 2)``.
            - ``boundary_points`` (np.ndarray): 8-connected ``(N, 2)`` boundary coordinates.
            - ``area`` (float): Contour area via ``cv2.contourArea``.
            - ``perimeter`` (float): Closed contour perimeter via ``cv2.arcLength``.
            - ``contour_image`` (np.ndarray): BGR ``np.uint8`` copy of ``original``
              with the detected contour drawn.
    """
    raise NotImplementedError(
        "Member 2: implement analyze_contours(binary_mask, original) using "
        "cv2.RETR_EXTERNAL and cv2.CHAIN_APPROX_NONE."
    )
