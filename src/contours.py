from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def analyze_contours(
    binary_mask: np.ndarray,
    original: np.ndarray,
) -> dict[str, Any]:
    if binary_mask is None or binary_mask.size == 0:
        raise ValueError("binary_mask is empty or None.")
    if original is None or original.size == 0:
        raise ValueError("original image is empty or None.")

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
