"""Member 3: Freeman 8-Directional Chain Code & Convex Hull Analysis.

Classical Computer Vision module (OpenCV + NumPy only) that computes the
8-directional Freeman Chain Code, Convex Hull, Hull Area, and Solidity from
Member 2's 8-connected outer contour.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def compute_chain_and_hull(
    main_contour: np.ndarray,
    area: float,
    original: np.ndarray,
) -> dict[str, Any]:
    """Compute 8-directional Freeman Chain Code, Convex Hull, and Solidity.

    Args:
        main_contour: Largest external contour ``(N, 1, 2)`` extracted by
            Member 2 using ``cv2.RETR_EXTERNAL`` and ``cv2.CHAIN_APPROX_NONE``.
        area: Contour area (float) computed by Member 2.
        original: 3-channel BGR ``np.uint8`` image from Member 1 (resized and
            padded), pixel-aligned with ``main_contour``. Draw the convex hull
            overlay on a copy of this image.

    Implementation Requirements:
        - Compute an 8-directional Freeman Chain Code (digits ``0``–``7``)
          including the wrap-around step from the last boundary point back to
          the first.
        - Compute ``convex_hull`` via ``cv2.convexHull(main_contour)`` and
          ``hull_area`` via ``cv2.contourArea(convex_hull)``.
        - Compute ``solidity = area / hull_area`` with a ``0.0`` guard when
          ``hull_area == 0``.
        - Render a BGR overlay showing the contour and convex hull on a copy of
          ``original``.

    Returns:
        Dictionary containing:
            - ``chain_code`` (list[int]): Sequence of 8-direction codes in ``0..7``.
            - ``chain_code_str`` (str): Compact string representation of ``chain_code``.
            - ``convex_hull`` (np.ndarray): Convex hull vertices ``(M, 1, 2)``.
            - ``hull_area`` (float): Area enclosed by ``convex_hull``.
            - ``solidity`` (float): ``area / hull_area`` (or ``0.0`` if ``hull_area == 0``).
            - ``hull_image`` (np.ndarray): BGR ``np.uint8`` overlay drawn on ``original``.
    """
    raise NotImplementedError(
        "Member 3: implement compute_chain_and_hull(main_contour, area, original)."
    )
