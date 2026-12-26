<div align="center">
  <img src="web/favicon.png" alt="Leaf Shape Analysis System Logo" width="80" />
  <h1>Leaf Shape Analysis System</h1>
  <p>
    A pure classical Computer Vision pipeline and interactive desktop-style web studio for botanical leaf segmentation, boundary extraction, Freeman 8-direction Chain Code encoding, convex hull geometry, and scale-invariant shape analysis—built exclusively with <strong>Python, OpenCV, and NumPy</strong> (zero Machine Learning or Deep Learning).
  </p>
  <p>
    <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12" />
    <img src="https://img.shields.io/badge/OpenCV-4.10-5C3EE8?logo=opencv&logoColor=white" alt="OpenCV 4.10" />
    <img src="https://img.shields.io/badge/NumPy-1.26-013243?logo=numpy&logoColor=white" alt="NumPy 1.26" />
    <img src="https://img.shields.io/badge/FastAPI-Web%20Studio-009688?logo=fastapi&logoColor=white" alt="FastAPI" />
    <img src="https://img.shields.io/badge/Pytest-26%20Passed-0A9EDC?logo=pytest&logoColor=white" alt="Pytest 26 Passed" />
    <img src="https://img.shields.io/badge/Classical%20CV-No%20ML%2FDL-2E7D32" alt="Classical CV" />
  </p>
  <p>
    Validated end-to-end across all <strong>1,410 images</strong> of the Swedish Leaf dataset with <strong>0 errors and 0 anomalies</strong>.
  </p>
</div>

---

## Web Workstation Showcase

| Convex Hull, Measurements & Chain Code Histogram | Interactive Before / After Split Slider |
| :---: | :---: |
| ![Web Studio Overview](assets/ui_overview.png) | ![Before/After Split Slider](assets/ui_split_slider.png) |
| *Live analysis of `Leaf 9 / 1908.jpg` showing the green outer contour, red convex hull, geometric measurements, and 8-direction Freeman Chain Code frequency chart.* | *Interactive vertical split slider comparing the resized/padded `Original` scan directly against the `Segmented Leaf` output.* |

---

## Key Capabilities

- **Distortion-Free Segmentation:** Aspect-ratio-preserving scaling, 20 px white safety border, grayscale Otsu inverse thresholding combined with a background-gated HSV Saturation + LAB Chroma assist, light elliptical morphology, and background-aware hole filling.
- **8-Connected Outer Contour Extraction:** Extracts the primary closed leaf boundary via `cv2.RETR_EXTERNAL` and `cv2.CHAIN_APPROX_NONE`, guaranteeing consecutive pixels are strictly 8-connected for chain coding.
- **Freeman 8-Direction Chain Code & Convex Hull:** Encodes the full closed boundary (including wrap-around) into `0–7` directional codes alongside convex hull vertices, hull area, solidity, and dual contour/hull overlays.
- **Classical Geometric Shape Descriptors:** Computes area, perimeter, convex hull area, solidity, circularity, aspect ratio, extent, rotation-invariant elongation, equivalent diameter, bounding box, and a human-readable shape summary.
- **Interactive FastAPI Web Studio:** Flat-pane dark workstation UI built in pure HTML5, CSS3, and Vanilla ES6+ JavaScript with drag-and-drop uploads (`.jpg`, `.png`, `.tif`/`.tiff`), one-click sample loader, 7-stage visual inspector, draggable before/after split slider, full-resolution lightbox with PNG download, and one-click **CSV / JSON** export.

---

## Pipeline Architecture & Visual Stages

```text
Raw Leaf Scan (.jpg / .png / .tif)
  └─► 1. Preprocessing & Segmentation  (src/preprocessing.py)
        │  Aspect-ratio resize (max 800 px) + 20 px white safety border
        │  5×5 Gaussian blur → Otsu ∪ background-gated HSV/LAB chroma assist
        │  3×3 elliptical morphology → background-aware hole fill → CC cleanup
        ▼
      2. Contour Detection             (src/contours.py)
        │  cv2.RETR_EXTERNAL + cv2.CHAIN_APPROX_NONE → 8-connected boundary, area, perimeter
        ▼
      3. Chain Code & Convex Hull      (src/chain_and_hull.py)
        │  Freeman 8-direction code (0–7 w/ wrap-around), convex hull, hull area, solidity
        ▼
      4. Geometric Shape Descriptors   (src/descriptors.py)
           Circularity, aspect ratio, extent, elongation, equivalent diameter, summary table
```

### 5-Stage Preprocessing Debug Strips

| Case | 5-Stage Strip (`Original \| Grayscale \| Raw Otsu \| Final Mask \| Segmented Leaf`) |
| :--- | :--- |
| **Compound Leaf — Thin Rachis Preserved**<br>`Leaf 9 / 1908.jpg` (*Sorbus aucuparia*)<br>All 13 leaflets and 1–2 px central rachis stay connected (`29.04%` coverage, `1` component). | ![Leaf 9 1908](assets/Leaf_9__1908.png) |
| **Compound Leaf — Clean Leaflet Separation**<br>`Leaf 9 / 1958.jpg`<br>Gated color assist + light `3×3` closing keeps narrow paper gaps open (`29.74%` coverage). | ![Leaf 9 1958](assets/Leaf_9__1958.png) |
| **Lobed Leaf — Background-Aware Pocket Preservation**<br>`Leaf 13 / 2347.jpg`<br>Enclosed white-paper pockets & slit flanking the stem stay `0` while dust is removed (`34.54%` coverage). | ![Leaf 13 2347](assets/Leaf_13__2347.png) |
| **Noisy Scan — Dust Removal & Pocket Preservation**<br>`Leaf 13 / 2366.jpg`<br>Cleaned from `22` raw scanner-dust components to `1` clean object with intact stem (`32.85%` coverage). | ![Leaf 13 2366](assets/Leaf_13__2366.png) |

---

## Engineering Highlights & Benchmark Results

### Edge Cases Solved
1. **Preserving Thin Stems & Compound-Leaf Rachises (`Leaf 9`, `Leaf 4`, `Leaf 11`, `Leaf 12`):**  
   Pure grayscale Otsu fragmented high-luminance yellow-green petioles (`12–17` raw components) and thinned the central rachis of *Sorbus aucuparia* (`Leaf 9`) to 1–2 px, causing morphological opening to sever half the leaf. Combining grayscale Otsu with a classical **HSV Saturation (`≥ 28`) + LAB Chroma (`≥ 12.0`)** assist computed on a sharp `3×3` blur and **luminance-gated** against the image's estimated white-paper border (`gray ≤ bg_gray − 25`) recovered every stem and restored `Leaf 9 / 1908.jpg` from `11.74%` to `29.04%` coverage without bleeding into bright paper gaps.
2. **Background-Aware Hole Filling (`Leaf 13`, `Leaf 9`):**  
   Unconditional flood-fill hole filling flooded legitimate enclosed white-paper pockets between overlapping lobes/leaflets into solid foreground. Reducing closing to a `3×3` ellipse (`1` iteration) and inspecting each enclosed black component against the image's white-paper border (area, 90th-percentile luminance, median LAB chroma, and background-pixel fraction) preserves real paper pockets as `0` while sealing small internal leaf glare/vein holes.

### Full-Dataset Benchmark (`E:\Swedish`, Read-Only)

Validated across all 30 species folders (`Train/Leaf 0..14` and `Test/Leaf 0..14`):

| Metric | Result |
| :--- | :--- |
| **Total Images Processed** | **1,410 / 1,410** (`0` read/processing errors) |
| **Foreground Coverage Ratio (Min / Median / Max)** | **14.98% / 32.09% / 50.35%** |
| **Avg Raw → Final Connected Components** | **3.94 → 1.00** |
| **Single External Contour (`cv2.RETR_EXTERNAL == 1`)** | **1,410 / 1,410 (100%)** |
| **Masks Touching Outer 1-px Border** | **0** |
| **Non-Background Internal Leaf Holes** | **0** |
| **Images Preserving Legitimate White-Paper Pockets** | **243** |
| **Flagged Anomalies** | **0** |
| **Automated Test Suite (`pytest -v`)** | **25 / 25 Passed** |

---

## Quick Start & API Reference

### 1. Install Dependencies

```powershell
python -m pip install -r requirements.txt
```

### 2. Run the Web Studio

```powershell
uvicorn app:app --reload
```

Open **`http://127.0.0.1:8000`** in your browser.

### 3. Python API

```python
from src.pipeline import run_full_analysis

result = run_full_analysis(r"E:\Swedish\Train\Leaf 9\1908.jpg")
print(result["descriptors"]["measurements_table"])
print("Chain code length:", len(result["chain_and_hull"]["chain_code"]))
```

### 4. REST API Endpoints (`app.py`)

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the Web Studio (`web/index.html`) |
| `GET` | `/api/health` | Reports backend status and pipeline stage readiness |
| `GET` | `/api/samples` | Lists built-in one-click sample specimens |
| `POST` | `/api/analyze` | Accepts `multipart/form-data` image upload and returns all stage base64 PNGs, metrics, and Chain Code |
| `POST` | `/api/analyze-sample/{sample_id}` | Runs full analysis on a curated sample specimen |

### 5. Run Tests & Full-Dataset Validator

```powershell
# Run all 25 unit, contract, and FastAPI integration tests
pytest -v

# Run read-only batch validation & debug strip generation across the dataset
python scripts/validate_dataset.py --data-dir "E:\Swedish" --out-dir "outputs"
```

---

## Project Structure

```text
leaf-analysis/
├── app.py                      # FastAPI backend serving web/ and /api/* endpoints
├── web/
│   ├── index.html              # Semantic HTML5 desktop CV studio layout
│   ├── styles.css              # Flat-pane warm charcoal + muted sage CSS3 theme
│   └── app.js                  # Vanilla ES6+ UI controller, split slider, lightbox, exports
├── src/
│   ├── __init__.py
│   ├── preprocessing.py        # Image loading, aspect-ratio resize/pad, Otsu + gated chroma assist, hole fill
│   ├── contours.py             # 8-connected external contour extraction, area, perimeter, overlay
│   ├── chain_and_hull.py       # Freeman 8-direction Chain Code, convex hull, hull area, solidity
│   ├── descriptors.py          # Circularity, aspect ratio, extent, elongation, equivalent diameter
│   └── pipeline.py             # End-to-end 4-stage pipeline orchestrator
├── scripts/
│   └── validate_dataset.py     # Batch dataset validator, CSV/JSON reports & debug strips
├── tests/
│   ├── test_preprocessing.py   # Segmentation, aspect-ratio, border & hole-fill tests
│   ├── test_contours.py        # Contour geometry, 8-connectivity & input guard tests
│   ├── test_chain_and_hull.py  # Chain code wrap-around, convex hull & solidity tests
│   ├── test_descriptors.py     # Geometric descriptor & zero-division guard tests
│   └── test_web_api.py         # FastAPI endpoint & end-to-end integration tests
├── assets/                     # Curated UI screenshots and 5-stage visual debug strips
├── .gitignore
├── requirements.txt
└── README.md
```
