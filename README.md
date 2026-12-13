# Leaf Shape Analysis System — Member 1: Image Preprocessing & Segmentation

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![OpenCV 4.10](https://img.shields.io/badge/OpenCV-4.10-5C3EE8?logo=opencv&logoColor=white)
![NumPy 1.26](https://img.shields.io/badge/NumPy-1.26-013243?logo=numpy&logoColor=white)
![Pytest](https://img.shields.io/badge/Pytest-7%20Passed-0A9EDC?logo=pytest&logoColor=white)
![Classical CV](https://img.shields.io/badge/Classical%20CV-No%20ML%2FDL-2E7D32)

Pure classical Computer Vision preprocessing and segmentation module (OpenCV + NumPy only — **zero ML/DL**) built for the 5-member **Leaf Shape Analysis System**.  
Transforms raw leaf scans into distortion-free, border-safe, cleanly segmented `{0, 255}` binary masks validated across all **1,410 images** of the Swedish Leaf dataset with **0 errors and 0 anomalies**.

---

## Visual Pipeline Showcase

Every image flows through a 5-stage classical pipeline (`Original | Grayscale | Raw Otsu | Final Mask | Segmented Leaf`):

| Case | 5-Stage Debug Strip |
| :--- | :--- |
| **Compound Leaf — Thin Rachis Preserved**<br>`Leaf 9 / 1908.jpg` (*Sorbus aucuparia*)<br>All 13 leaflets and 1–2 px central rachis stay connected (`29.04%` coverage, `1` component). | ![Leaf 9 1908](assets/Leaf_9__1908.png) |
| **Compound Leaf — Clean Leaflet Separation**<br>`Leaf 9 / 1958.jpg`<br>Gated color assist + light `3×3` closing keeps narrow paper gaps open (`29.74%` coverage). | ![Leaf 9 1958](assets/Leaf_9__1958.png) |
| **Lobed Leaf — Background-Aware Pocket Preservation**<br>`Leaf 13 / 2347.jpg`<br>Enclosed white-paper pockets & slit flanking the stem stay `0` while dust is removed (`34.54%` coverage). | ![Leaf 13 2347](assets/Leaf_13__2347.png) |
| **Noisy Scan — Dust Removal & Pocket Preservation**<br>`Leaf 13 / 2366.jpg`<br>Cleaned from `22` raw scanner-dust components to `1` clean object with intact stem (`32.85%` coverage). | ![Leaf 13 2366](assets/Leaf_13__2366.png) |

---

## Pipeline Architecture

```text
Raw Image (Windows/Unicode-safe decode)
  └─► 1. Aspect-Ratio Resize (longest edge = 800 px) + 20 px White Safety Border
        └─► 2. Grayscale Conversion + 5×5 Gaussian Blur
              └─► 3. Grayscale Otsu (THRESH_BINARY_INV) ∪ Background-Gated HSV/LAB Chroma Assist
                    └─► 4. Light Elliptical Morphology (3×3 Close → 3×3 Open)
                          └─► 5. Background-Aware Hole Filling (preserves white-paper pockets)
                                └─► 6. Connected Components Cleanup (significant components only)
```

---

## Engineering Highlights (Edge Cases Solved)

1. **Preserving Thin Stems & Compound-Leaf Rachises (`Leaf 9`, `Leaf 4`, `Leaf 11`, `Leaf 12`):**
   - Pure Grayscale Otsu fragmented high-luminance yellow-green petioles (`12–17` raw components) and thinned the central rachis of *Sorbus aucuparia* (`Leaf 9`) to 1–2 px, causing `MORPH_OPEN` to sever half the leaf (`1908.jpg` dropped to `11.74%` coverage).
   - **Solution:** Combined Grayscale Otsu with a classical **HSV Saturation (`≥ 28`) + LAB Chroma (`≥ 12.0`)** assist computed on a sharp `3×3` blur and **luminance-gated** against the image's estimated white-paper border (`gray ≤ bg_gray − 25`). This recovered all stems and restored `Leaf 9/1908.jpg` to `29.04%` coverage without bleeding into bright paper gaps.
2. **Background-Aware Hole Filling on Lobed & Compound Leaves (`Leaf 13`, `Leaf 9`):**
   - Unconditional flood-fill hole filling flooded legitimate enclosed white-paper pockets between overlapping lobes/leaflets (`Leaf 13/2347.jpg`, `Leaf 13/2366.jpg`) into solid white foreground.
   - **Solution:** Reduced `MORPH_CLOSE` to a `3×3` ellipse (`1` iteration) and made `fill_mask_holes()` inspect each enclosed hole against the image's white-paper border (area, 90th-percentile luminance, median LAB chroma, and background-pixel fraction). Real enclosed white-paper pockets remain `0`, while small or non-background leaf glare/vein holes are filled to `255`.

---

## Full-Dataset Validation Results (`E:\Swedish`)

Validated read-only across all 30 species folders (`Train/Leaf 0..14` & `Test/Leaf 0..14`):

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
| **Automated Test Suite (`pytest -v`)** | **7 / 7 Passed** |

---

## Team Integration Contract (Members 2–5)

`preprocess_and_segment(image_path, config=None) -> dict` returns:

| Key | Type / Dtype | Shape / Value Guarantee | Downstream Consumer |
| :--- | :--- | :--- | :--- |
| `image_path` | `str` | Original input file path | All |
| `original` | `np.ndarray` (`uint8`) | `(H, W, 3)` BGR, resized & padded | Members 2, 3, 5 (convert `BGR2RGB` for GUI) |
| `gray` | `np.ndarray` (`uint8`) | `(H, W)` grayscale of `original` | Debug / GUI |
| `binary_raw` | `np.ndarray` (`uint8`) | `(H, W)` strictly `{0, 255}` (pre-morphology) | Debug / Presentation |
| `binary_mask` | `np.ndarray` (`uint8`) | `(H, W)` strictly `{0, 255}`, 0 border touches, 0 leaf holes | **Primary input for Members 2, 3, 4** |
| `segmented_leaf` | `np.ndarray` (`uint8`) | `(H, W, 3)` BGR isolated via `bitwise_and` | Member 5 (GUI preview) |
| `otsu_threshold` | `float` | Computed Otsu threshold (`0.0–255.0`) | Debug / Report |
| `scale_factor` | `float` | Uniform resize ratio (`max_dim / max(orig_h, orig_w)`) | Member 4 (scale recovery) |
| `pad` | `int` | Uniform white border width in pixels (`20` default) | Members 2–5 |
| `coverage_ratio` | `float` | Foreground pixel fraction (`0.0–1.0`) | Validation / GUI |

> **IMPORTANT FOR MEMBERS 2, 3 & 5:**  
> Always draw contours, convex hulls, bounding boxes, and GUI overlays directly on **`res["original"]`** — **never** on a fresh `cv2.imread(image_path)`! `res["original"]` is resized and 20 px-padded so its `(H, W)` coordinates align **pixel-for-pixel** with `res["binary_mask"]`.

### 5-Line Quick-Start for Member 2 (Contour Detection & Chain Code)

```python
import cv2
from src.preprocessing import preprocess_and_segment

res = preprocess_and_segment(r"E:\Swedish\Train\Leaf 0\1000.jpg")
contours, _ = cv2.findContours(res["binary_mask"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
main_contour = max(contours, key=cv2.contourArea)
```

---

## Project Structure, Setup & Usage

```text
leaf-analysis/
├── assets/                     # Curated debug strips rendered in this README
├── scripts/
│   └── validate_dataset.py     # Full-dataset batch validator & visual debugger
├── src/
│   ├── __init__.py
│   └── preprocessing.py        # Core Member 1 classical CV pipeline
├── tests/
│   └── test_preprocessing.py   # Automated unit & contract tests
├── .gitignore
├── requirements.txt
└── README.md
```

### Install Dependencies

```powershell
python -m pip install -r requirements.txt
```

### Run Full-Dataset Validation (Read-Only)

```powershell
python scripts/validate_dataset.py --data-dir "E:\Swedish" --out-dir "outputs"
```

### Run Unit & Contract Tests

```powershell
pytest -v
```
