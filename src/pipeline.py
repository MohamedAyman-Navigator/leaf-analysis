"""Member 5: End-to-End Classical Leaf Shape Analysis Pipeline Orchestrator.

Connects Member 1 (Preprocessing & Segmentation), Member 2 (Contour Detection),
Member 3 (Freeman Chain Code & Convex Hull), and Member 4 (Shape Descriptors)
into a single call for GUI and batch integration.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.chain_and_hull import compute_chain_and_hull
from src.contours import analyze_contours
from src.descriptors import compute_descriptors
from src.preprocessing import preprocess_and_segment


def run_full_analysis(image_path: str | Path) -> dict[str, Any]:
    """Execute the full 4-stage classical leaf analysis pipeline on one image.

    Stages:
        1. Member 1: ``preprocess_and_segment(image_path)``
        2. Member 2: ``analyze_contours(binary_mask, original)``
        3. Member 3: ``compute_chain_and_hull(main_contour, area, original)``
        4. Member 4: ``compute_descriptors(main_contour, area, perimeter, hull_area, solidity)``

    Args:
        image_path: Path to the input leaf image.

    Returns:
        Dictionary with keys ``"preprocessing"``, ``"contours"``,
        ``"chain_and_hull"``, and ``"descriptors"``.
    """
    stage1 = preprocess_and_segment(image_path)
    stage2 = analyze_contours(stage1["binary_mask"], stage1["original"])
    stage3 = compute_chain_and_hull(
        stage2["main_contour"],
        stage2["area"],
        stage1["original"],
    )
    stage4 = compute_descriptors(
        stage2["main_contour"],
        stage2["area"],
        stage2["perimeter"],
        stage3["hull_area"],
        stage3["solidity"],
    )
    return {
        "preprocessing": stage1,
        "contours": stage2,
        "chain_and_hull": stage3,
        "descriptors": stage4,
    }
