"""Integration tests for the FastAPI web backend (app.py)."""

from __future__ import annotations

from pathlib import Path
import sys

import cv2
from fastapi.testclient import TestClient
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import app

client = TestClient(app)
SWEDISH_SAMPLE = Path(r"E:\Swedish\Train\Leaf 9\1908.jpg")


def test_serve_index_html() -> None:
    res = client.get("/")
    assert res.status_code == 200
    assert "Leaf Shape Analysis System" in res.text
    assert "/static/app.js" in res.text


def test_serve_favicons() -> None:
    res_png = client.get("/favicon.png")
    assert res_png.status_code == 200
    assert res_png.headers["content-type"].startswith("image/png")

    res_ico = client.get("/favicon.ico")
    assert res_ico.status_code == 200
    assert len(res_ico.content) > 0


def test_health_endpoint_reports_module_statuses() -> None:
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["modules"]["m1"]["status"] == "active"
    for key in ("m2", "m3", "m4"):
        assert body["modules"][key]["status"] in {"active", "pending"}


def test_samples_endpoint_lists_curated_samples() -> None:
    res = client.get("/api/samples")
    assert res.status_code == 200
    samples = res.json()["samples"]
    assert len(samples) >= 1
    assert "id" in samples[0] and "label" in samples[0]


def test_analyze_endpoint_real_or_synthetic_leaf(tmp_path: Path) -> None:
    if SWEDISH_SAMPLE.is_file():
        img_bytes = SWEDISH_SAMPLE.read_bytes()
        filename = SWEDISH_SAMPLE.name
        mime = "image/jpeg"
    else:
        img = np.full((600, 400, 3), 248, dtype=np.uint8)
        cv2.ellipse(img, (200, 300), (120, 200), 0, 0, 360, (40, 115, 45), -1)
        ok, buf = cv2.imencode(".png", img)
        assert ok
        img_bytes = buf.tobytes()
        filename = "synthetic.png"
        mime = "image/png"

    res = client.post(
        "/api/analyze",
        files={"file": (filename, img_bytes, mime)},
    )
    assert res.status_code == 200
    body = res.json()

    assert body["filename"] == filename
    assert body["elapsed_ms"] >= 0

    # Member 1 images must all be valid base64 PNG data URIs
    for key in ("original", "gray", "binary_raw", "binary_mask", "segmented_leaf"):
        uri = body["images"][key]
        assert isinstance(uri, str) and uri.startswith("data:image/png;base64,")

    # Member 1 metrics populated
    m1 = body["stages"]["m1"]
    assert m1["status"] == "active"
    assert 0.0 < m1["coverage_ratio"] < 1.0
    assert m1["otsu_threshold"] > 0

    # Members 2-4 either auto-activated or gracefully pending
    for key in ("m2", "m3", "m4"):
        assert body["stages"][key]["status"] in {"active", "pending"}

    if body["stages"]["m2"]["status"] == "active":
        assert body["stages"]["m2"]["area"] > 0
        assert body["stages"]["m2"]["perimeter"] > 0
        assert body["images"]["contour_image"].startswith("data:image/png;base64,")


def test_analyze_rejects_unsupported_extension() -> None:
    res = client.post(
        "/api/analyze",
        files={"file": ("notes.txt", b"not an image", "text/plain")},
    )
    assert res.status_code == 400
