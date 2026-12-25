"""Member 3: Freeman 8-Directional Chain Code & Convex Hull Analysis.

Classical Computer Vision module (OpenCV + NumPy only) that computes the
8-directional Freeman Chain Code, Convex Hull, Hull Area, and Solidity from
Member 2's 8-connected outer contour.
"""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np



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
"""Freeman 8-Directional Chain Code and Convex Hull Analysis."""




# Freeman 8-direction code.
# Image coordinates: x increases right, y increases down.
DIRECTION_MAP = {
    (1, 0): 0,    # Right
    (1, -1): 1,   # Upper-right
    (0, -1): 2,   # Up
    (-1, -1): 3,  # Upper-left
    (-1, 0): 4,   # Left
    (-1, 1): 5,   # Lower-left
    (0, 1): 6,    # Down
    (1, 1): 7,    # Lower-right
}


def compute_chain_code(main_contour: np.ndarray) -> list[int]:
    """Generate Freeman 8-direction chain code from an 8-connected contour."""

    if main_contour is None or len(main_contour) < 2:
        return []

    points = main_contour.reshape(-1, 2)
    chain_code = []

    for i in range(len(points)):
        current_point = points[i]
        next_point = points[(i + 1) % len(points)]

        dx = int(next_point[0] - current_point[0])
        dy = int(next_point[1] - current_point[1])

        # CHAIN_APPROX_NONE should produce neighboring boundary pixels.
        if max(abs(dx), abs(dy)) > 1:
            raise ValueError(
                "Contour contains non-adjacent points. "
                "Member 2 must use cv2.CHAIN_APPROX_NONE."
            )

        direction = DIRECTION_MAP.get((dx, dy))

        if direction is not None:
            chain_code.append(direction)

    return chain_code


def compute_convex_hull(main_contour: np.ndarray) -> np.ndarray:
    """Compute the convex hull surrounding the leaf contour."""

    if main_contour is None or len(main_contour) < 3:
        raise ValueError("At least 3 contour points are required.")

    return cv2.convexHull(main_contour)


def compute_hull_area(convex_hull: np.ndarray) -> float:
    """Calculate the area enclosed by the convex hull."""

    if convex_hull is None:
        return 0.0

    return float(cv2.contourArea(convex_hull))


def compute_solidity(area: float, hull_area: float) -> float:
    """Calculate leaf solidity = contour area / convex hull area."""

    if hull_area <= 0:
        return 0.0

    return float(area / hull_area)


def draw_hull_overlay(
    original: np.ndarray,
    main_contour: np.ndarray,
    convex_hull: np.ndarray,
) -> np.ndarray:
    """Draw the original contour and convex hull on an image copy."""

    if original is None or original.size == 0:
        raise ValueError("Original image is empty.")

    output = original.copy()

    if output.ndim == 2:
        output = cv2.cvtColor(output, cv2.COLOR_GRAY2BGR)

    # Green: original leaf contour
    cv2.drawContours(
        output,
        [main_contour],
        -1,
        (0, 255, 0),
        2,
    )

    # Red: convex hull
    cv2.drawContours(
        output,
        [convex_hull],
        -1,
        (0, 0, 255),
        2,
    )

    return output


def compute_chain_and_hull(
    main_contour: np.ndarray,
    area: float,
    original: np.ndarray,
) -> dict[str, Any]:
    """
    Main function called by pipeline.py.

    Computes:
    - Freeman Chain Code
    - Convex Hull
    - Hull Area
    - Solidity
    - Hull visualization
    """

    if main_contour is None or len(main_contour) < 3:
        raise ValueError("Invalid contour: at least 3 points are required.")

    # Member 3: Chain Code
    chain_code = compute_chain_code(main_contour)
    chain_code_str = "".join(str(direction) for direction in chain_code)

    # Convex Hull analysis
    convex_hull = compute_convex_hull(main_contour)
    hull_area = compute_hull_area(convex_hull)
    solidity = compute_solidity(float(area), hull_area)

    # Visualization
    hull_image = draw_hull_overlay(
        original,
        main_contour,
        convex_hull,
    )

    return {
        "chain_code": chain_code,
        "chain_code_str": chain_code_str,
        "convex_hull": convex_hull,
        "hull_area": hull_area,
        "solidity": solidity,
        "hull_image": hull_image,
    }
