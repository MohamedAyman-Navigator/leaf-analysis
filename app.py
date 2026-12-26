"""FastAPI Backend for the Leaf Shape Analysis System (Dark Botanical CV Workstation).

Serves the pure HTML/CSS/Vanilla JS frontend in `web/` and connects it to
Member 1 (`src/preprocessing.py`) and Members 2-4 (`src/contours.py`,
`src/chain_and_hull.py`, `src/descriptors.py`) with graceful `NotImplementedError`
handling so Member 1 runs live today and downstream stages auto-activate once merged.
"""

from __future__ import annotations

import base64
from pathlib import Path
import tempfile
import time
from typing import Any

import cv2
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import numpy as np

from src.chain_and_hull import compute_chain_and_hull
from src.contours import analyze_contours
from src.descriptors import compute_descriptors
from src.preprocessing import load_image, preprocess_and_segment

PROJECT_ROOT = Path(__file__).resolve().parent
WEB_DIR = PROJECT_ROOT / "web"
ASSETS_DIR = PROJECT_ROOT / "assets"
SWEDISH_DIR = Path(r"E:\Swedish")

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}

app = FastAPI(
    title="Leaf Shape Analysis System",
    description="Classical Computer Vision Workstation (OpenCV + NumPy)",
    version="1.0.0",
)

if WEB_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


def _encode_png_data_uri(img: np.ndarray) -> str:
    """Encode a 2D grayscale or 3D BGR uint8 NumPy array to a PNG base64 data URI."""
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise ValueError("Failed to encode image as PNG.")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _probe_module_status() -> dict[str, dict[str, str]]:
    """Dynamically detect whether Members 1-4 are implemented or stubbed."""
    dummy_mask = np.zeros((32, 32), dtype=np.uint8)
    cv2.circle(dummy_mask, (16, 16), 8, 255, -1)
    dummy_orig = np.full((32, 32, 3), 255, dtype=np.uint8)
    dummy_contour = np.array(
        [[[10, 10]], [[22, 10]], [[22, 22]], [[10, 22]]], dtype=np.int32
    )

    def _check(fn, *args) -> str:
        try:
            fn(*args)
            return "active"
        except NotImplementedError:
            return "pending"
        except Exception:
            # Function body exists and executed (no NotImplementedError)
            return "active"

    return {
        "m1": {
            "id": "m1",
            "member": 1,
            "name": "Preprocessing & Segmentation",
            "module": "src/preprocessing.py",
            "status": "active",
        },
        "m2": {
            "id": "m2",
            "member": 2,
            "name": "Contour Detection",
            "module": "src/contours.py",
            "status": _check(analyze_contours, dummy_mask, dummy_orig),
        },
        "m3": {
            "id": "m3",
            "member": 3,
            "name": "Chain Code & Convex Hull",
            "module": "src/chain_and_hull.py",
            "status": _check(compute_chain_and_hull, dummy_contour, 144.0, dummy_orig),
        },
        "m4": {
            "id": "m4",
            "member": 4,
            "name": "Geometric Descriptors",
            "module": "src/descriptors.py",
            "status": _check(compute_descriptors, dummy_contour, 144.0, 48.0, 144.0, 1.0),
        },
    }


def _discover_samples() -> list[dict[str, Any]]:
    """Return curated sample leaves from E:\\Swedish (read-only) or assets/ fallback."""
    swedish_candidates = [
        {
            "id": "leaf9_compound",
            "label": "Leaf 9 — Compound Pinnate (1908)",
            "species": "Leaf 9 (Sorbus aucuparia)",
            "path": SWEDISH_DIR / "Train" / "Leaf 9" / "1908.jpg",
            "is_strip": False,
        },
        {
            "id": "leaf13_lobed",
            "label": "Leaf 13 — Lobed w/ Pockets (2347)",
            "species": "Leaf 13",
            "path": SWEDISH_DIR / "Train" / "Leaf 13" / "2347.jpg",
            "is_strip": False,
        },
        {
            "id": "leaf12_serrated",
            "label": "Leaf 12 — Serrated & Petiole (2245)",
            "species": "Leaf 12",
            "path": SWEDISH_DIR / "Train" / "Leaf 12" / "2245.jpg",
            "is_strip": False,
        },
        {
            "id": "leaf0_ovate",
            "label": "Leaf 0 — Simple Ovate (1000)",
            "species": "Leaf 0",
            "path": SWEDISH_DIR / "Train" / "Leaf 0" / "1000.jpg",
            "is_strip": False,
        },
    ]

    available = [s for s in swedish_candidates if s["path"].is_file()]
    if available:
        return available

    # Fallback: use the "Original" panel from tracked assets/ debug strips
    asset_samples: list[dict[str, Any]] = []
    for p in sorted(ASSETS_DIR.glob("*.png")):
        asset_samples.append(
            {
                "id": p.stem.lower(),
                "label": f"Sample — {p.stem.replace('__', ' / ').replace('_', ' ')}",
                "species": p.stem.split("__")[0].replace("_", " "),
                "path": p,
                "is_strip": True,
            }
        )
    return asset_samples


def _run_staged_analysis(image_path: Path, display_name: str) -> dict[str, Any]:
    """Run Member 1 -> 4 sequentially with graceful NotImplementedError handling."""
    t0 = time.perf_counter()

    # Read raw dimensions before resize/pad
    raw_bgr = load_image(image_path)
    orig_h, orig_w = int(raw_bgr.shape[0]), int(raw_bgr.shape[1])

    # --- Stage 1: Member 1 (Always Active) ---
    s1 = preprocess_and_segment(image_path)
    proc_h, proc_w = int(s1["binary_mask"].shape[0]), int(s1["binary_mask"].shape[1])

    images: dict[str, str | None] = {
        "original": _encode_png_data_uri(s1["original"]),
        "gray": _encode_png_data_uri(s1["gray"]),
        "binary_raw": _encode_png_data_uri(s1["binary_raw"]),
        "binary_mask": _encode_png_data_uri(s1["binary_mask"]),
        "segmented_leaf": _encode_png_data_uri(s1["segmented_leaf"]),
        "contour_image": None,
        "hull_image": None,
    }

    stage1_payload = {
        "status": "active",
        "member": 1,
        "module": "src/preprocessing.py",
        "otsu_threshold": round(float(s1["otsu_threshold"]), 2),
        "coverage_ratio": round(float(s1["coverage_ratio"]), 6),
        "coverage_percent": round(float(s1["coverage_ratio"]) * 100.0, 2),
        "scale_factor": round(float(s1["scale_factor"]), 4),
        "pad": int(s1["pad"]),
        "processed_resolution": [proc_w, proc_h],
        "original_resolution": [orig_w, orig_h],
    }

    # --- Stage 2: Member 2 (Contours) ---
    s2_raw: dict[str, Any] | None = None
    try:
        s2_raw = analyze_contours(s1["binary_mask"], s1["original"])
        if "contour_image" in s2_raw and s2_raw["contour_image"] is not None:
            images["contour_image"] = _encode_png_data_uri(s2_raw["contour_image"])
        boundary_pts = s2_raw.get("boundary_points")
        stage2_payload: dict[str, Any] = {
            "status": "active",
            "member": 2,
            "module": "src/contours.py",
            "area": round(float(s2_raw["area"]), 2),
            "perimeter": round(float(s2_raw["perimeter"]), 2),
            "boundary_point_count": int(len(boundary_pts)) if boundary_pts is not None else 0,
        }
    except NotImplementedError:
        stage2_payload = {
            "status": "pending",
            "member": 2,
            "module": "src/contours.py",
            "message": "Awaiting Member 2 implementation (src/contours.py).",
        }

    # --- Stage 3: Member 3 (Freeman Chain Code & Convex Hull) ---
    s3_raw: dict[str, Any] | None = None
    if s2_raw is not None:
        try:
            s3_raw = compute_chain_and_hull(
                s2_raw["main_contour"],
                float(s2_raw["area"]),
                s1["original"],
            )
            if "hull_image" in s3_raw and s3_raw["hull_image"] is not None:
                images["hull_image"] = _encode_png_data_uri(s3_raw["hull_image"])

            chain_list = list(s3_raw.get("chain_code", []))
            chain_str = str(s3_raw.get("chain_code_str", "".join(str(d) for d in chain_list)))
            dir_counts = {str(d): 0 for d in range(8)}
            for d in chain_list:
                key = str(int(d))
                if key in dir_counts:
                    dir_counts[key] += 1

            stage3_payload: dict[str, Any] = {
                "status": "active",
                "member": 3,
                "module": "src/chain_and_hull.py",
                "chain_code_str": chain_str,
                "chain_code_length": len(chain_list),
                "direction_counts": dir_counts,
                "hull_area": round(float(s3_raw["hull_area"]), 2),
                "solidity": round(float(s3_raw["solidity"]), 4),
            }
        except NotImplementedError:
            stage3_payload = {
                "status": "pending",
                "member": 3,
                "module": "src/chain_and_hull.py",
                "message": "Awaiting Member 3 implementation (src/chain_and_hull.py).",
            }
    else:
        stage3_payload = {
            "status": "pending",
            "member": 3,
            "module": "src/chain_and_hull.py",
            "message": "Awaiting Member 2 & Member 3 (src/chain_and_hull.py).",
        }

    # --- Stage 4: Member 4 (Geometric Descriptors) ---
    if s2_raw is not None and s3_raw is not None:
        try:
            s4_raw = compute_descriptors(
                s2_raw["main_contour"],
                float(s2_raw["area"]),
                float(s2_raw["perimeter"]),
                float(s3_raw["hull_area"]),
                float(s3_raw["solidity"]),
            )
            bbox = s4_raw.get("bounding_box", (0, 0, 0, 0))
            stage4_payload: dict[str, Any] = {
                "status": "active",
                "member": 4,
                "module": "src/descriptors.py",
                "circularity": round(float(s4_raw["circularity"]), 4),
                "aspect_ratio": round(float(s4_raw["aspect_ratio"]), 4),
                "extent": round(float(s4_raw["extent"]), 4),
                "equivalent_diameter": round(float(s4_raw["equivalent_diameter"]), 2),
                "bounding_box": [int(v) for v in bbox],
                "measurements_table": s4_raw.get("measurements_table", {}),
            }
        except NotImplementedError:
            stage4_payload = {
                "status": "pending",
                "member": 4,
                "module": "src/descriptors.py",
                "message": "Awaiting Member 4 implementation (src/descriptors.py).",
            }
    else:
        stage4_payload = {
            "status": "pending",
            "member": 4,
            "module": "src/descriptors.py",
            "message": "Awaiting Members 2–4 (src/descriptors.py).",
        }

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    return {
        "filename": display_name,
        "elapsed_ms": elapsed_ms,
        "images": images,
        "stages": {
            "m1": stage1_payload,
            "m2": stage2_payload,
            "m3": stage3_payload,
            "m4": stage4_payload,
        },
    }


@app.get("/")
async def serve_index() -> FileResponse:
    """Serve the Dark Botanical CV Workstation HTML entrypoint."""
    index_path = WEB_DIR / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=404, detail="web/index.html not found.")
    return FileResponse(str(index_path))


@app.get("/favicon.ico", include_in_schema=False)
async def serve_favicon_ico() -> FileResponse:
    """Serve the multi-size browser favicon (.ico)."""
    ico_path = WEB_DIR / "favicon.ico"
    if not ico_path.is_file():
        raise HTTPException(status_code=404, detail="web/favicon.ico not found.")
    return FileResponse(str(ico_path), media_type="image/x-icon")


@app.get("/favicon.png", include_in_schema=False)
async def serve_favicon_png() -> FileResponse:
    """Serve the 192x192 PNG favicon."""
    png_path = WEB_DIR / "favicon.png"
    if not png_path.is_file():
        raise HTTPException(status_code=404, detail="web/favicon.png not found.")
    return FileResponse(str(png_path), media_type="image/png")


@app.get("/api/health")
async def api_health() -> JSONResponse:
    """Report backend status and active/pending state for Members 1-4."""
    return JSONResponse(
        {
            "status": "ok",
            "modules": _probe_module_status(),
        }
    )


@app.get("/api/samples")
async def api_samples() -> JSONResponse:
    """List available one-click sample leaf images."""
    samples = _discover_samples()
    return JSONResponse(
        {
            "samples": [
                {
                    "id": s["id"],
                    "label": s["label"],
                    "species": s["species"],
                    "source": "assets_preview" if s["is_strip"] else "swedish_dataset",
                }
                for s in samples
            ]
        }
    )


@app.post("/api/analyze-sample/{sample_id}")
async def api_analyze_sample(sample_id: str) -> JSONResponse:
    """Run full staged analysis on a curated sample leaf without re-uploading."""
    samples = {s["id"]: s for s in _discover_samples()}
    if sample_id not in samples:
        raise HTTPException(status_code=404, detail=f"Unknown sample_id '{sample_id}'.")

    sample = samples[sample_id]
    tmp_path: Path | None = None
    try:
        if not sample["is_strip"]:
            payload = _run_staged_analysis(sample["path"], sample["path"].name)
        else:
            # Extract the first panel ("Original") from the 5-panel debug strip
            strip = load_image(sample["path"])
            h, w = strip.shape[:2]
            panel_w = max(1, (w - 12) // 5)
            orig_crop = strip[34 : max(35, h - 28), 0:panel_w]
            with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
                tmp_path = Path(tmp.name)
            cv2.imwrite(str(tmp_path), orig_crop)
            payload = _run_staged_analysis(tmp_path, f"{sample['id']}.png")
        return JSONResponse(payload)
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


@app.post("/api/analyze")
async def api_analyze(file: UploadFile = File(...)) -> JSONResponse:
    """Accept an uploaded leaf image and run Member 1 -> 4 with graceful stub handling."""
    filename = file.filename or "upload.png"
    ext = Path(filename).suffix.lower() or ".png"
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{ext}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
        )

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(content)
            tmp_path = Path(tmp.name)

        payload = _run_staged_analysis(tmp_path, filename)
        return JSONResponse(payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
