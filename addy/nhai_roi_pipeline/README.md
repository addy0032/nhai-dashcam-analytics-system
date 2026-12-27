# NHAI Dual-Mode Metric Distance ROI & Self-Calibration Pipeline (`nhai_roi_pipeline`)

Module 1 of the NHAI Highway Asset & Defect Detection system. Calibrates metric road distance contours (**4 m – 45 m**), vanishing point/horizon, camera height (`h_cam`), radial barrel distortion (`k1`), and opaque ego-vehicle ignore masks with **zero on-ground camera mounting measurements**, supporting both **raw dashcam videos** (including 5-minute 2K H.265 clips at ~15–16 s/clip warm) and **standalone unlinked images** across 2K (`2560×1440`), 1080p (`1920×1080`), 4K (`3840×2160`), 720p, and arbitrary resolutions.

> **Full Technical Design & Downstream Reuse Contract:** See **[`docs/PIPELINE_ARCHITECTURE.md`](docs/PIPELINE_ARCHITECTURE.md)** for the complete Pathway A & B dataflow diagrams, exact model & semantic-class inventory (ephemeral calibration masks vs. persisted outputs), `'B'` (`8` vs. `3`) & glare telemetry rules, WDDM VRAM bounds, and the Zero-Redundancy Contract for Modules 2–4.

---

## Architecture Overview

| Module | File | Role |
| :--- | :--- | :--- |
| **Config** | `src/config.py`, `configs/roi_config.yaml` | Resolution-independent normalized parameters, CP-F86C FoV prior (`106°` HFoV), RFP cutoffs (`4..45 m`), VRAM cap (`<= 1536 px`), mountain horizon limit (`v_vp_norm <= 0.88`), keyframe pair count (`36`), and GeoCalib sample count (`24`). |
| **Core Geometry** | `src/geometry.py` | Pinhole + COLMAP/OpenCV `simple_radial` (`k1`) projection, roll-tilted horizon, strict `Z(v_vp+) -> +inf` sign convention, crown-focused on-GPU 3D gravity rotation, sliced hybrid BEV IRC lane-width meter, horizon-anchored C1 PCHIP spline, vectorized NumPy COCO RLE & polygons, `assert_strict_iso_monotonicity`, and `build_ignore_mask(roi_dict, z_max_m)`. |
| **Hardware Video I/O** | `src/video_io.py` | Packet-filtered IDR keyframe + planar `YUV420p -> BGR` 1-Hz OSD slicer (~0.95 s per 300 s clip, auto-falling back to even-aligned FFmpeg NVDEC `-vf fps=1,crop=...`), keyframe-snapped 2-frame flow-pair reader (`snap_to_keyframe=True`), and same-GOP forward PyAV burst decoding with exact PTS timestamps (`actual_dt_s`). |
| **Module 1: GPU OSD OCR** | `src/ocr_telemetry.py` | WDDM-safe `onnxruntime-gpu` (`CUDAExecutionProvider`, fixed `16×3×48×384` CRNN batch, `384 MB` cap, `torch`-first Windows DLL guard) + 3-frame probe. Zero-DBNet 3-sub-crop CP-F86C slicer (`Timestamp`, `GPS`, `Speed`), analytical `+1.0 s` clock lock, high-gamma (`gamma=3.0` + `7×7` `tophat+blackhat`) white-bonnet glare glyph isolation, glued/dotless GPS parser + clip-median degree-prefix recovery + `<= 3 s` gap interpolation, field-specific `'B'` (`8` in TS/GPS; temporal `8x` vs. `3x` disambiguation in Speed), spike-only `|dv/dt| < 15 km/h/s` cleaner, and `<clip>_telemetry.csv` export. |
| **Module 2: Video Mode (Pathway A)** | `src/video_calibrator.py`, `src/ego_sam2.py` | Async producer-consumer pipeline: 36 keyframe-snapped DIS optical-flow pairs (`960w`, bottom-28% ROI median slicing) → **Meta `SAM 2.1` (`facebook/sam2.1-hiera-base-plus`, FP16)** flow-shear prompted hood segmentation (plus `Sam2VideoModel` per-session cross-clip visual memory for parked/micro/glare-outlier clips); 1-frame `Mask2Former` (`road_corridor_mask`, `v_road_apex`, `lane_marking_mask`); batched `GeoCalib` (`k1 ∈ [-0.068, -0.015]` on `cp_f86c`) + canonical-1280w RANSAC VP; transverse-Sobel & isotropy-gated (`minEigThreshold=1e-3`, `<= 24 m`) pitch-compensated chained pyramidal LK `h_cam` solver + BEV/`UniDepthV2` multi-cue cross-check + hilly spline mode (`curv_dev >= 0.11` flat / `>= 0.07` low-VP). |
| **Module 3: Single-Image Mode (Pathway B)** | `src/image_calibrator.py` | Batched persistent-GPU pipeline (`--batch-size 32`, 2-worker CPU prefetch): OSD check → `Mask2Former` (`B=6`, `Ego Vehicle` + bottom-12% bonnet slivers + unobstructed `Road`/`Lane Marking`) → `GeoCalib` (`B=16`) + curved-kerb/traffic-safe road-apex RANSAC VP (`12/2`) → heavy-occlusion planar fallback → on-GPU `Pinhole(K_inf)`-conditioned `UniDepthV2` (`B=4`, `res=9`, crown-focused `10–18 m` `h_cam`, single-pass BEV smooth ramp `[4.05, 4.40 m]`, `[9–18 m]` alignment, flat-road planar snap, and hilly tangent-blended spline). |
| **Module 4: Export & QA** | `src/roi_exporter.py` | Standardized JSON schema + `roi_manifest.json`, two-pass collision-free transparent PNG (fast zlib level 1) & vector SVG guide overlays (`9m, 10m, 15m, 20m, 25m, 35m, 45m`), auto-sized HUD composite previews, CVAT for Images 1.1 XML (`export_cvat_guides`), `build_ignore_mask`, and self-contained `qa_report.html`. |
| **CLI** | `src/cli.py` | Unified `video`, `images`, and `refresh-ego-masks` subcommands with `--camera-profile auto|cp_f86c|unknown`, `--overlays qa-only|all|none` (default `qa-only`), `--resume`, `--non-planar`, `--inherit-session-physics`, `--batch-size`, constant-RAM base64 QA gallery (`<= 60` items), nested-directory stem collision protection, and per-clip / per-chunk fault isolation. |

---

## Environment Setup (Native Windows 11 + `uv`)

All dependencies are managed strictly via `uv` inside `addy/nhai_roi_pipeline/` with CUDA-enabled PyTorch (`torch 2.14.1+cu126`) pinned to `pytorch-cu126` (`[tool.uv.sources]`) and `onnxruntime-gpu` pinned to `<1.24.0` (CUDA 12 + cuDNN 9 compatible):

```powershell
cd c:\Data\freelance\nhai-dashcam-analytics-system\addy\nhai_roi_pipeline
uv sync --python 3.12
```

Verify PyTorch CUDA & ONNX Runtime `CUDAExecutionProvider`:

```powershell
uv run python -c "import torch, onnxruntime as ort; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), ort.get_available_providers())"
```

### VRAM & Hardware Utilization (NVIDIA RTX 4060 Laptop — 8 GB VRAM)
- **Persistent Multi-Model `ModelPool` + Strict `< 7.1 GB` WDDM Guard:** Keeps `GeoCalib` (~0.5 GB), `Mask2Former-Swin-Large` (~2.0 GB FP16 @ `<= 1536 px`), and `UniDepthV2-vitl14` (~2.4 GB FP16 @ `resolution_level = 9`) resident in VRAM across full directory runs (~4.9 GB weights). `src/vram_utils.py` bounds PyTorch's allocator pool to `73%` (`~5.98 GB`) with `trim_cuda_cache_if_high(4950 MB)` alongside `onnxruntime-gpu`'s `384 MB` static-shape arena — verified at **`~6.18 GB` (`6,332 MB`) peak total `nvidia-smi` VRAM** during concurrent 5-minute video prefetch + GPU inference.
- **5-Minute (`300 s`, `9,000`-Frame) 2K Video Throughput:** ~`13–22 s/clip` warm (`~9.3×` faster than CPU-OCR baseline, including sunlit white-bonnet glare clips with `100%` timestamp/GPS/speed recovery).

---

## CLI Usage

Always run CLI commands from `addy/nhai_roi_pipeline/` (datasets under `..\..\data\` are treated strictly **READ-ONLY**):

### Pathway A — Raw Video Clips (Full Dataset Sweep)
```powershell
cd c:\Data\freelance\nhai-dashcam-analytics-system\addy\nhai_roi_pipeline
uv run python -m src.cli video `
  --input ..\..\data\raw_videos\2026\week_26_22-06_to_28-06 `
  --output outputs\videos_full `
  --camera-profile cp_f86c `
  --overlays qa-only `
  --resume
```
Optional flags:
- `--camera-profile auto | cp_f86c | unknown`: `auto` enables the `cp_f86c` `106°` HFoV prior when `CP PLUS` is detected on a `~16:9` frame; `cp_f86c` locks the CP-F86C profile immediately; `unknown` solves unconstrained intrinsics.
- `--overlays qa-only | all | none`: `qa-only` *(default)* renders PNG/SVG/JPEG visual files only for the `<= 60` stratified QA report items while still writing 100% of JSONs, CSVs, manifests, `cvat_guides.xml`, and `qa_report.html`; pass `all` to render overlays for every clip/image.
- `--non-planar`: Force `UniDepthV2` non-planar mountain/hilly spline mode.
- `--limit N`: Process at most `N` files.

### Pathway B — Standalone Unlinked Images (`rfp_merged`, External, Online/Synthetic)
```powershell
cd c:\Data\freelance\nhai-dashcam-analytics-system\addy\nhai_roi_pipeline
uv run python -m src.cli images `
  --input ..\..\data\rfp_merged\images `
  --output outputs\images_full `
  --camera-profile auto `
  --batch-size 32 `
  --overlays qa-only `
  --resume
```

### In-Place `SAM 2.1` Ego-Mask & Session-Physics Refresh (No OCR / Re-Calibration)
```powershell
cd c:\Data\freelance\nhai-dashcam-analytics-system\addy\nhai_roi_pipeline
uv run python -m src.cli refresh-ego-masks `
  --input outputs\videos_full `
  --overlays all `
  --inherit-session-physics
```

---

## Training Ignore-Region API (`build_ignore_mask`)

Zero out detector background loss on ego-vehicle regions and distant road bands beyond each class's RFP cutoff distance `z_max_m`:

```python
import json
from src.roi_exporter import build_ignore_mask

with open("outputs/images/g0000_0fcc5d34-frame_4332_roi.json", encoding="utf-8") as f:
    roi = json.load(f)
ignore = build_ignore_mask(roi, z_max_m=20.0)

binary_mask = ignore["mask"]          # np.ndarray (H, W), uint8 in {0, 1}
polygons = ignore["polygons"]         # list of closed polygons [[[x, y], ...], ...]
rle = ignore["rle"]                   # COCO uncompressed RLE
```

---

## Testing & Verification

```powershell
# Fast unit tests (geometry, sign convention, roll tilt, 2K<->1080p invariance, OCR 'B' disambiguation & GPS recovery)
uv run pytest tests/test_geometry.py tests/test_ocr_telemetry.py -q

# Full unit + E2E integration suite (real 2K videos + 1080p fixtures + multi-res rfp_merged + pixel mask assertions)
uv run pytest tests/ -q
```
