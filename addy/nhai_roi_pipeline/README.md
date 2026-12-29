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
| **Per-Class ROI & 3D Physics API** | `src/roi_masks.py` | Pure camera-physics utilities (zero lateral image-edge heuristics — lateral corridor/barrier segmentation belongs exclusively to downstream `Teacher C` / `Model 1`): daytime 31-category `CLASS_ROI_REGISTRY` (`flat_ground`, `3d_footpoint_or_wall`, `elevated_3d`), `build_class_ignore_mask` (full-width `flat_ground` band for surface classes; **ONLY `ego_vehicle_mask`** for all 3D wall/barrier/pole/elevated classes), spline-consistent `pixel_to_metric_xz`, 3D footpoint & elevated mount-plane box gating (`check_instance_in_class_roi`), dynamic `1:1` crop windows, `2.5 m` wall & `3.0 m` ground metric slicers (operating on external Model 1 masks), and in-memory `apply_ego_neutral_fill`. |
| **Module 4: Export & QA** | `src/roi_exporter.py` | Standardized JSON schema + `roi_manifest.json`, two-pass collision-free transparent PNG (fast zlib level 1) & vector SVG full-width 2D ground overlays (`5m, 9m, 10m, 15m, 20m, 25m, 35m, 45m`), auto-sized HUD composite previews, CVAT for Images 1.1 XML (`export_cvat_guides`), and self-contained `qa_report.html`. |
| **CLI** | `src/cli.py` | Unified `video`, `images`, `refresh-ego-masks`, and `refresh-guides` subcommands with `--camera-profile auto|cp_f86c|unknown`, `--overlays qa-only|all|none`, `--resume`, `--non-planar`, `--inherit-session-physics`, `--batch-size`, constant-RAM base64 QA gallery (`<= 60` items), nested-directory stem collision protection, and per-clip / per-chunk fault isolation. |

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

### Fast In-Place JSON Cleanup, Floating Ego-Blob Pruning & `5m..45m` Guide Refresh (Zero Re-Calibration)
```powershell
cd c:\Data\freelance\nhai-dashcam-analytics-system\addy\nhai_roi_pipeline
uv run python -m src.cli refresh-guides --input outputs\videos_full --overlays all
uv run python -m src.cli refresh-guides --input outputs\rfp_merged_full --overlays qa-only
```

---

## Pure Camera-Physics Per-Class ROI & Metric Slicing API (`src/roi_masks.py`)

All 31 daytime NHAI categories (`Domains A–E`) are unified in `CLASS_ROI_REGISTRY` across 3 scope-pure modes (`flat_ground`, `3d_footpoint_or_wall`, `elevated_3d`). Lateral corridor/barrier segmentation belongs exclusively to the downstream 11-class Corridor Segmenter (`Teacher C` / `Model 1`), never heuristic edges in Module 1:

```python
import json
from src.roi_masks import (
    CLASS_ROI_REGISTRY,
    apply_ego_neutral_fill,
    build_class_ignore_mask,
    build_multiclass_ignore_masks,
    check_instance_in_class_roi,
    compute_foreground_tile_windows,
    pixel_to_metric_xz,
    slice_ground_marking_strips,
    slice_vertical_wall_bays,
)

roi = json.load(open("outputs/videos_full/0000003_NO20260623_104926_F_calibration.json", encoding="utf-8"))

# 1) Scope-pure per-class ignore masks:
#    - flat_ground (Model 2 H=0 surfaces) -> full-width build_ignore_mask(roi, spec.z_max_m)
#    - 3d_footpoint_or_wall & elevated_3d -> ONLY ego_vehicle_mask (never chops barriers, fences, poles, or sky!)
ign_pothole = build_class_ignore_mask(roi, "pothole")           # mode="flat_ground", z_max=15.0m
ign_wall = build_class_ignore_mask(roi, "cc_barrier")           # mode="ego_only"
multi_ign = build_multiclass_ignore_masks(roi, ["crack_wide_6mm", "pothole", "cc_barrier", "streetlight_pole_assembly"])

# 2) 3D ground-footpoint, bottom-contour & elevated mount-plane box gating
gate_pole = check_instance_in_class_roi(roi, "streetlight_pole_assembly", bbox_xyxy=[910, 45, 946, 920])
gate_vms = check_instance_in_class_roi(roi, "vms_display_board", bbox_xyxy=[1100, 520, 1450, 640])

# 3) Spline-consistent 2D -> 3D road projection (exact roundtrip on both planar and UniDepthV2 hilly splines)
X_m, Z_m, valid = pixel_to_metric_xz(roi, u=1280.0, v=980.0)

# 4) Dynamic 1:1 crop windows, 2.5 m wall & 3.0 m ground slicers (on external Model 1 masks), and neutral OSD fill
tiles = compute_foreground_tile_windows(roi, preset="model2_2560x832")
# clean_train_img = apply_ego_neutral_fill(frame_bgr, roi)
```

---

## Testing & Verification

```powershell
# Fast unit tests (geometry, 31-category registry, footpoint/elevated gating, slicers, floating ego-blob pruning, OCR)
uv run pytest tests/test_geometry.py tests/test_ocr_telemetry.py tests/test_roi_masks.py -q

# Full unit + E2E integration suite (real 2K videos + 1080p fixtures + multi-res rfp_merged + pixel mask assertions)
uv run pytest tests/ -q
```
