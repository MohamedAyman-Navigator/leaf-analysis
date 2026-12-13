"""Member 4: Classical Geometric Shape Descriptors.

Classical Computer Vision module (OpenCV + NumPy only) that computes
scale-invariant and bounding-box shape descriptors from the leaf contour and
convex hull measurements.
"""

from __future__ import annotations

from typing import Any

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
    raise NotImplementedError(
        "Member 4: implement compute_descriptors(main_contour, area, perimeter, "
        "hull_area, solidity)."
    )
