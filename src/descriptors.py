"""Classical Geometric Shape Descriptors.

Classical Computer Vision module (OpenCV + NumPy only) that computes
scale-invariant and bounding-box shape descriptors from the leaf contour and
convex hull measurements.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def compute_descriptors(
    main_contour: np.ndarray,
    area: float,
    perimeter: float,
    hull_area: float,
    solidity: float,
) -> dict[str, Any]:
    """Compute classical geometric shape descriptors and a GUI-ready summary table.

    Args:
        main_contour: Largest external contour ``(N, 1, 2)`` from Member 2.
        area: Leaf contour area (float) from Member 2.
        perimeter: Leaf contour perimeter (float) from Member 2.
        hull_area: Convex hull area (float) from Member 3.
        solidity: Leaf solidity (``area / hull_area``) from Member 3.

    Implementation Requirements:
        - Compute axis-aligned bounding box ``(x, y, w, h)`` via
          ``cv2.boundingRect(main_contour)``.
        - ``circularity = (4 * pi * area) / (perimeter ** 2)`` (guard ``perimeter == 0``).
        - ``aspect_ratio = w / h`` (guard ``h == 0``).
        - ``extent = area / (w * h)`` (guard ``w * h == 0``).
        - ``equivalent_diameter = sqrt(4 * area / pi)``.
        - Build ``measurements_table`` as a display-ready ``dict[str, str | float]``
          for Member 5's GUI.

    Returns:
        Dictionary containing:
            - ``circularity`` (float)
            - ``aspect_ratio`` (float)
            - ``extent`` (float)
            - ``equivalent_diameter`` (float)
            - ``bounding_box`` (tuple[int, int, int, int]): ``(x, y, w, h)``.
            - ``measurements_table`` (dict[str, Any]): Formatted metrics for GUI display.
    """
    if main_contour is None or len(main_contour) < 3:
        raise ValueError("main_contour must contain at least 3 points.")

    x, y, w, h = cv2.boundingRect(main_contour)

    circularity = 4.0 * np.pi * area / perimeter**2 if perimeter > 0 else 0.0
    aspect_ratio = w / h if h > 0 else 0.0
    extent = area / (w * h) if w * h > 0 else 0.0
    equivalent_diameter = float(np.sqrt(4.0 * max(0.0, float(area)) / np.pi))

    # Rotation-independent length/width from the minimum-area rectangle.
    side_a, side_b = cv2.minAreaRect(main_contour)[1]
    short_side = min(side_a, side_b)
    elongation = max(side_a, side_b) / short_side if short_side > 0 else 0.0

    measurements_table = {
        "Area (px^2)": round(float(area), 2),
        "Perimeter (px)": round(float(perimeter), 2),
        "Convex Hull Area (px^2)": round(float(hull_area), 2),
        "Solidity": round(float(solidity), 4),
        "Circularity": round(float(circularity), 4),
        "Aspect Ratio": round(float(aspect_ratio), 4),
        "Extent": round(float(extent), 4),
        "Elongation": round(float(elongation), 4),
        "Equivalent Diameter (px)": round(equivalent_diameter, 2),
        "Shape Summary": describe_shape(solidity, circularity, elongation),
    }

    return {
        "circularity": float(circularity),
        "aspect_ratio": float(aspect_ratio),
        "extent": float(extent),
        "equivalent_diameter": equivalent_diameter,
        "elongation": float(elongation),
        "bounding_box": (int(x), int(y), int(w), int(h)),
        "measurements_table": measurements_table,
    }


def describe_shape(solidity: float, circularity: float, elongation: float) -> str:
    """Turn the numbers into words. The thresholds are rules of thumb."""
    if elongation >= 2.5:
        form = "narrow and long"
    elif elongation >= 1.4:
        form = "oval"
    else:
        form = "about as wide as it is long"

    if solidity >= 0.9:
        edge = "few deep indentations"
    elif solidity >= 0.7:
        edge = "noticeable indentations or lobes"
    else:
        edge = "deeply divided or compound"

    if circularity >= 0.7:
        outline = "close to a circle"
    elif circularity >= 0.4:
        outline = "moderately far from a circle"
    else:
        outline = "long or complex outline"

    return f"{form}; {edge}; {outline}"
