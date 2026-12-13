"""Full-dataset batch validator and visual debugger for Member 1.

Reads all images recursively from `--data-dir` (READ-ONLY) and writes metrics,
anomaly reports, and visual debug strips into `--out-dir`.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics
import sys
import time
from typing import Any

import cv2
import numpy as np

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

IMAGE_EXTENSIONS = {".tif", ".tiff", ".jpg", ".jpeg", ".png", ".bmp"}


def discover_images(data_dir: Path) -> list[Path]:
    """Recursively discover supported image files in sorted order."""
    paths: list[Path] = []
    for p in data_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            paths.append(p)
    paths.sort()
    return paths


def count_fg_components(mask: np.ndarray) -> int:
    num_labels, _, _, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    return max(0, int(num_labels) - 1)


def touches_outer_border(mask: np.ndarray) -> bool:
    return bool(
        np.any(mask[0, :] > 0)
        or np.any(mask[-1, :] > 0)
        or np.any(mask[:, 0] > 0)
        or np.any(mask[:, -1] > 0)
    )


def count_internal_hole_pixels(
    mask: np.ndarray,
    bgr_image: np.ndarray,
    config: dict[str, Any],
) -> int:
    """Count remaining non-background leaf hole pixels (should be 0)."""
    filled = fill_mask_holes(mask, bgr_image=bgr_image, config=config)
    return int(np.count_nonzero(filled > mask))


def count_preserved_bg_pockets(mask: np.ndarray) -> int:
    """Count enclosed bright-paper background pockets preserved inside outer contour."""
    unconditional = fill_mask_holes(mask, bgr_image=None)
    pockets = cv2.bitwise_and(unconditional, cv2.bitwise_not(mask))
    if not np.any(pockets):
        return 0
    num_labels, _, _, _ = cv2.connectedComponentsWithStats(pockets, connectivity=8)
    return max(0, int(num_labels) - 1)


def count_external_contours(mask: np.ndarray) -> int:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return len(contours)


def safe_filename(text: str) -> str:
    return "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in text)


def validate_dataset(
    data_dir: Path,
    out_dir: Path,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg = dict(DEFAULT_CONFIG)
    if config:
        cfg.update(config)

    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = out_dir / "debug_strips" / "samples"
    edge_dir = out_dir / "debug_strips" / "edge_cases"
    samples_dir.mkdir(parents=True, exist_ok=True)
    edge_dir.mkdir(parents=True, exist_ok=True)

    # Clear previous debug strips so re-runs stay clean
    for d in (samples_dir, edge_dir):
        for old_file in d.glob("*.png"):
            old_file.unlink()

    image_paths = discover_images(data_dir)
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for idx, img_path in enumerate(image_paths, start=1):
        rel_path = img_path.relative_to(data_dir)
        parts = rel_path.parts
        folder_key = str(rel_path.parent).replace("\\", "/")
        species = parts[-2] if len(parts) >= 2 else "root"
        split = parts[0] if len(parts) >= 3 else "all"

        try:
            raw_img = load_image(img_path)
            orig_h, orig_w = raw_img.shape[:2]

            res = preprocess_and_segment(img_path, config=cfg)
            mask = res["binary_mask"]
            proc_h, proc_w = mask.shape[:2]

            raw_comp = count_fg_components(res["binary_raw"])
            final_comp = count_fg_components(mask)
            ext_contours = count_external_contours(mask)
            border_touch = touches_outer_border(mask)
            hole_px = count_internal_hole_pixels(mask, res["original"], cfg)
            bg_pockets = count_preserved_bg_pockets(mask)
            cov = res["coverage_ratio"]

            flags: list[str] = []
            if cov < 0.01:
                flags.append("low_coverage")
            if cov > 0.85:
                flags.append("high_coverage")
            if border_touch:
                flags.append("border_touch")
            if hole_px > 0:
                flags.append("internal_holes")
            if final_comp == 0:
                flags.append("empty_mask")
            elif final_comp > 3 or raw_comp > 100:
                flags.append("fragmented")

            rows.append(
                {
                    "image_path": str(img_path),
                    "relative_path": str(rel_path).replace("\\", "/"),
                    "split": split,
                    "species": species,
                    "folder": folder_key,
                    "orig_height": orig_h,
                    "orig_width": orig_w,
                    "proc_height": proc_h,
                    "proc_width": proc_w,
                    "scale_factor": round(res["scale_factor"], 6),
                    "otsu_threshold": round(res["otsu_threshold"], 2),
                    "coverage_ratio": round(cov, 6),
                    "raw_component_count": raw_comp,
                    "final_component_count": final_comp,
                    "external_contour_count": ext_contours,
                    "bg_pocket_count": bg_pockets,
                    "touches_border": border_touch,
                    "internal_hole_pixels": hole_px,
                    "anomaly_flags": ";".join(flags),
                    "error": "",
                }
            )
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            errors.append(
                {"relative_path": str(rel_path).replace("\\", "/"), "error": err_msg}
            )
            rows.append(
                {
                    "image_path": str(img_path),
                    "relative_path": str(rel_path).replace("\\", "/"),
                    "split": split,
                    "species": species,
                    "folder": folder_key,
                    "orig_height": 0,
                    "orig_width": 0,
                    "proc_height": 0,
                    "proc_width": 0,
                    "scale_factor": 0.0,
                    "otsu_threshold": 0.0,
                    "coverage_ratio": 0.0,
                    "raw_component_count": 0,
                    "final_component_count": 0,
                    "external_contour_count": 0,
                    "bg_pocket_count": 0,
                    "touches_border": False,
                    "internal_hole_pixels": 0,
                    "anomaly_flags": "error",
                    "error": err_msg,
                }
            )

        if idx % 250 == 0 or idx == len(image_paths):
            print(f"Processed {idx}/{len(image_paths)} images...")

    # Write CSV report
    csv_path = out_dir / "validation_report.csv"
    fieldnames = list(rows[0].keys()) if rows else []
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    ok_rows = [r for r in rows if not r["error"]]

    # Compute per-folder and per-species stats
    def _group_stats(group_field: str) -> dict[str, Any]:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for r in ok_rows:
            grouped.setdefault(r[group_field], []).append(r)

        stats_out: dict[str, Any] = {}
        for key in sorted(grouped.keys()):
            items = grouped[key]
            covs = [r["coverage_ratio"] for r in items]
            raw_comps = [r["raw_component_count"] for r in items]
            final_comps = [r["final_component_count"] for r in items]
            anomalies = [r for r in items if r["anomaly_flags"]]
            stats_out[key] = {
                "count": len(items),
                "min_coverage_ratio": round(min(covs), 6),
                "median_coverage_ratio": round(statistics.median(covs), 6),
                "max_coverage_ratio": round(max(covs), 6),
                "avg_raw_components": round(sum(raw_comps) / len(raw_comps), 2),
                "avg_final_components": round(sum(final_comps) / len(final_comps), 2),
                "anomaly_count": len(anomalies),
            }
        return stats_out

    per_species = _group_stats("species")
    per_folder = _group_stats("folder")

    # Save 1 representative debug strip per species (median coverage image)
    by_species: dict[str, list[dict[str, Any]]] = {}
    for r in ok_rows:
        by_species.setdefault(r["species"], []).append(r)

    for sp_name, items in sorted(by_species.items()):
        items_sorted = sorted(items, key=lambda x: x["coverage_ratio"])
        rep = items_sorted[len(items_sorted) // 2]
        res = preprocess_and_segment(rep["image_path"], config=cfg)
        strip = make_debug_strip(res)
        out_name = f"{safe_filename(sp_name)}__{Path(rep['image_path']).stem}.png"
        cv2.imwrite(str(samples_dir / out_name), strip)

    # Select top 10 most suspicious / extreme edge cases
    flagged_rows = [r for r in ok_rows if r["anomaly_flags"]]
    selected: list[tuple[str, dict[str, Any]]] = []
    seen_paths: set[str] = set()

    def _add_edge(reason: str, row: dict[str, Any]) -> None:
        if row["relative_path"] not in seen_paths and len(selected) < 10:
            seen_paths.add(row["relative_path"])
            selected.append((reason, row))

    # 1) Prioritize flagged anomalies (sorted by severity: border/holes/empty first, then raw components)
    for r in sorted(
        flagged_rows,
        key=lambda x: (
            "border_touch" not in x["anomaly_flags"],
            "internal_holes" not in x["anomaly_flags"],
            "empty_mask" not in x["anomaly_flags"],
            -x["raw_component_count"],
        ),
    ):
        _add_edge(r["anomaly_flags"].replace(";", "_"), r)

    # 2) Add lowest coverage, highest coverage, and highest raw fragmentation to reach 10
    by_cov_asc = sorted(ok_rows, key=lambda x: x["coverage_ratio"])
    by_cov_desc = sorted(ok_rows, key=lambda x: x["coverage_ratio"], reverse=True)
    by_frag_desc = sorted(ok_rows, key=lambda x: x["raw_component_count"], reverse=True)

    for i in range(4):
        if i < len(by_cov_asc):
            _add_edge("lowest_cov", by_cov_asc[i])
        if i < len(by_cov_desc):
            _add_edge("highest_cov", by_cov_desc[i])
        if i < len(by_frag_desc):
            _add_edge("most_raw_comps", by_frag_desc[i])

    edge_case_records: list[dict[str, Any]] = []
    for rank, (reason, row) in enumerate(selected, start=1):
        res = preprocess_and_segment(row["image_path"], config=cfg)
        footer = (
            f"[{reason}] {row['relative_path']} | Otsu: {res['otsu_threshold']:.1f} | "
            f"Cov: {res['coverage_ratio'] * 100:.2f}% | RawComps: {row['raw_component_count']} | "
            f"FinalComps: {row['final_component_count']}"
        )
        strip = make_debug_strip(res, footer_text=footer)
        out_name = f"{rank:02d}_{safe_filename(reason)}__{safe_filename(row['species'])}__{Path(row['image_path']).stem}.png"
        cv2.imwrite(str(edge_dir / out_name), strip)
        edge_case_records.append(
            {
                "rank": rank,
                "reason": reason,
                "relative_path": row["relative_path"],
                "coverage_ratio": row["coverage_ratio"],
                "raw_component_count": row["raw_component_count"],
                "final_component_count": row["final_component_count"],
                "anomaly_flags": row["anomaly_flags"],
                "debug_strip": f"debug_strips/edge_cases/{out_name}",
            }
        )

    # Anomaly breakdown
    anomaly_counts: dict[str, int] = {}
    for r in rows:
        if r["anomaly_flags"]:
            for flag in r["anomaly_flags"].split(";"):
                anomaly_counts[flag] = anomaly_counts.get(flag, 0) + 1

    elapsed = time.perf_counter() - t0
    all_covs = [r["coverage_ratio"] for r in ok_rows]
    summary = {
        "data_dir": str(data_dir),
        "config": cfg,
        "elapsed_seconds": round(elapsed, 2),
        "total_images": len(image_paths),
        "processed_ok": len(ok_rows),
        "error_count": len(errors),
        "errors": errors,
        "global_stats": {
            "min_coverage_ratio": round(min(all_covs), 6) if all_covs else 0.0,
            "median_coverage_ratio": round(statistics.median(all_covs), 6) if all_covs else 0.0,
            "max_coverage_ratio": round(max(all_covs), 6) if all_covs else 0.0,
            "avg_raw_components": round(
                sum(r["raw_component_count"] for r in ok_rows) / len(ok_rows), 2
            )
            if ok_rows
            else 0.0,
            "avg_final_components": round(
                sum(r["final_component_count"] for r in ok_rows) / len(ok_rows), 2
            )
            if ok_rows
            else 0.0,
            "border_touch_count": sum(1 for r in ok_rows if r["touches_border"]),
            "internal_hole_count": sum(1 for r in ok_rows if r["internal_hole_pixels"] > 0),
            "images_with_bg_pockets": sum(1 for r in ok_rows if r["bg_pocket_count"] > 0),
            "single_external_contour_count": sum(
                1 for r in ok_rows if r["external_contour_count"] == 1
            ),
        },
        "anomaly_counts": anomaly_counts,
        "flagged_anomalies": [
            {
                "relative_path": r["relative_path"],
                "coverage_ratio": r["coverage_ratio"],
                "raw_component_count": r["raw_component_count"],
                "final_component_count": r["final_component_count"],
                "anomaly_flags": r["anomaly_flags"],
            }
            for r in flagged_rows
        ],
        "edge_cases_saved": edge_case_records,
        "per_species": per_species,
        "per_folder": per_folder,
    }

    summary_path = out_dir / "validation_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Done in {elapsed:.2f}s. Summary saved to {summary_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Batch validate Member 1 preprocessing & segmentation on a leaf dataset."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(r"E:\Swedish"),
        help="Read-only dataset root directory (default: E:\\Swedish)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs"),
        help="Output directory for reports and debug strips (default: outputs)",
    )
    parser.add_argument(
        "--no-color-assist",
        action="store_true",
        help="Disable classical HSV+LAB color-space assist (use grayscale Otsu only)",
    )
    parser.add_argument(
        "--component-strategy",
        choices=["largest", "significant"],
        default=DEFAULT_CONFIG["component_strategy"],
        help="Connected-component cleanup strategy",
    )
    args = parser.parse_args()

    cfg = {
        "use_color_assist": not args.no_color_assist,
        "component_strategy": args.component_strategy,
    }
    validate_dataset(args.data_dir, args.out_dir, config=cfg)


if __name__ == "__main__":
    main()
