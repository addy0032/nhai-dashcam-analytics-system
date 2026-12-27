# NHAI Dual-Mode Metric Distance ROI & Self-Calibration Pipeline (`nhai_roi_pipeline`)

Module 1 of the NHAI Highway Asset & Defect Detection system. Calibrates metric road distance contours (**4 m – 45 m**), vanishing point/horizon, camera height (`h_cam`), radial distortion (`k1`), and ego-vehicle ignore masks with **zero on-ground camera mounting measurements**, supporting both **raw dashcam videos** and **standalone unlinked images** at 2K (`2560×1440`), 1080p (`1920×1080`), 4K (`3840×2160`), 720p, and arbitrary resolutions.

> **Full Technical Design & Downstream Reuse Contract:** See **[`docs/PIPELINE_ARCHITECTURE.md`](docs/PIPELINE_ARCHITECTURE.md)** for the complete Pathway A & B dataflow diagrams, exact model & semantic-class inventory (ephemeral calibration masks vs. persisted outputs), and the Zero-Redundancy Contract for Modules 2–4.

---

## Architecture Overview

| Module | File | Role |
| :--- | :--- | :--- |
| **Config** | `src/config.py`, `configs/roi_config.yaml` | Resolution-independent normalized parameters, CP-F86C FoV prior (`106°` HFoV), RFP cutoffs (`4..45 m`), VRAM cap (`<= 1536 px`), mountain horizon limit (`v_vp_norm <= 0.88`). |
| **Core Geometry** | `src/geometry.py` | Pinhole + COLMAP/OpenCV `simple_radial` (`k1`) projection, roll-tilted horizon, strict `Z(v_vp+) -> +inf` sign convention, depth-surface iso-contour extraction, pure-NumPy COCO RLE & polygons, and `build_ignore_mask(roi_dict, z_max_m)`. |
| **Hardware Video I/O** | `src/video_io.py` | FFmpeg NVDEC (`hevc_cuvid` / `h264_cuvid`) streaming & frame-burst seeking with automatic `d3d11va` / software FFmpeg / OpenCV fallback. Dynamically reads container FPS (30 fps / 25 fps / VFR). |
| **Module 1: OSD OCR** | `src/ocr_telemetry.py` | ONNX-backed `RapidOCR` (no `paddlepaddle-gpu` Windows DLL clashes). Fast lower-left CP-F86C detector + general top/bottom 15% scanner; white-bonnet dark-outline morphological enhancement + multi-frame background suppression; numeric repair, spike-only `|dv/dt| < 15 km/h/s` acceleration filter (preserves real braking/accel slopes), raw-speed steady windows (`<= 3 km/h` spread + `12–22 km/h` slow-clip fallback), and `<clip>_telemetry.csv` export. |
| **Module 2: Video Mode (Pathway A)** | `src/video_calibrator.py` | Multi-threaded DIS optical flow + temporal variance (with bottom-2.5% glossy hood relaxation) & strict border-anchor filtering for opaque `ego_vehicle_mask`; unconditional 1-frame `Mask2Former` for semantic `road_corridor_mask`, `v_road_apex`, and lane markings; batched `GeoCalib` (`simple_radial`) + semantically gated RANSAC VP refinement; OSD-guarded, barrier-toe-eroded, pitch-compensated chained pyramidal LK `h_cam` physics solver using exact PTS timing + multi-cue sanity cross-check (hybrid BEV IRC `3.50 m` + `UniDepthV2` `10–18 m`) + non-planar hilly stretch mode. |
| **Module 3: Single-Image Mode (Pathway B)** | `src/image_calibrator.py` | Batched persistent-GPU pipeline for standalone frames (`data/rfp_merged`, external/online/synthetic images): OSD check → Mapillary Vistas `Mask2Former` (`Ego Vehicle` + bottom-12% bonnet slivers + unobstructed `Road`/`Lane Marking`) → `GeoCalib` + traffic-safe road-apex-bounded RANSAC VP → heavy-occlusion planar fallback → `Pinhole(K_inf)`-conditioned `UniDepthV2` (`10–18 m` gravity-aligned `h_cam`, single-pass hybrid BEV IRC check, `[9–18 m]` alignment, flat-road planar snap for `curv_dev < 0.07`, and near-field tangent-blended horizon-anchored spline for hilly stretches). |
| **Module 4: Export & QA** | `src/roi_exporter.py` | Standardized JSON schema + `roi_manifest.json`, non-destructive transparent PNG & vector SVG guide overlays (`9m, 10m, 15m, 20m, 25m, 35m, 45m`), composite diagnostic previews, CVAT for Images 1.1 XML (`export_cvat_guides`), `build_ignore_mask`, and self-contained `outputs/qa_report.html` visual QA dashboard. |
| **CLI** | `src/cli.py` | Unified `video` and `images` subcommands with `--camera-profile auto|cp_f86c|unknown`, `--resume`, `--non-planar`, `--batch-size`, constant-RAM pre-encoded QA gallery (`<= 60` items), automatic nested-directory stem collision protection, and per-clip / per-chunk fault isolation logging `failed_items` into `roi_manifest.json`. |

---

## Environment Setup (Native Windows 11 + `uv`)

All dependencies are managed strictly via `uv` inside `addy/nhai_roi_pipeline/` with CUDA-enabled PyTorch pinned to the `pytorch-cu126` index (`[tool.uv.sources]`) so `GeoCalib` / `UniDepthV2` never overwrite CUDA PyTorch:

```powershell
cd addy\nhai_roi_pipeline
uv sync --python 3.12
```

Verify GPU & NVDEC availability:

```powershell
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### VRAM & Hardware Acceleration (NVIDIA RTX 4060 Laptop — 8 GB VRAM)
- **Persistent Multi-Model `ModelPool`:** Keeps `GeoCalib` (~0.5 GB), `Mask2Former-Swin-Large` (~2.0 GB FP16 @ `<= 1536 px`), and `UniDepthV2-vitl14` (~2.4 GB FP16 @ `resolution_level = 9`) resident in VRAM across full directory runs (~4.9 GB base weights), targeting **~6.5–7.0 GB** peak VRAM so Windows 11 DWM never spills into slow PCIe RAM.
- **True Batched GPU Inference + Auto-OOM Backoff:** Stacked `(B, C, H, W)` forward passes (`GeoCalib B=8`, `Mask2Former B=4`, `UniDepthV2 B=2`) with TF32, cuDNN benchmark, native PyTorch SDPA/FlashAttention, pinned host memory, and automatic batch-halving retry on OOM.
- **Zero-Loss NVDEC & CPU Acceleration:** In-FFmpeg NVDEC OSD cropping (`-vf fps=1,crop=...`), two-tier multi-threaded RapidOCR, parallel DIS optical flow (`PRESET_MEDIUM`), chained frame-by-frame pyramidal Lucas-Kanade tracking, and a background producer-consumer prefetch thread overlapping Clip/Chunk `i+1` CPU/NVDEC work with Clip/Chunk `i` GPU inference.
- **Strict Geometry Invariants:** Exact 3D `R_cam_to_road` gravity rotation on GPU, metric Bird's-Eye-View (IPM) IRC 3.50 m lane-width calibration, horizon-anchored C1-smooth `1/Z(dv)` spline, and mandatory `assert_strict_iso_monotonicity` (`v(u, d_near) > v(u, d_far) > v_horizon(u)`).

---

## CLI Usage

Run all commands from `addy/nhai_roi_pipeline/` (source datasets in `..\..\data\` are treated strictly **READ-ONLY**):

### Pathway A — Raw Video Clips
```powershell
uv run python -m src.cli video `
  --input ..\..\data\raw_videos\2026\week_26_22-06_to_28-06 `
  --output outputs\videos `
  --camera-profile auto `
  --resume
```
Optional flags:
- `--non-planar`: Force `UniDepthV2` non-planar mountain/hilly depth surface mode.
- `--limit N`: Process at most `N` video clips.

### Pathway B — Standalone Unlinked Images (`rfp_merged`, External, Online/Synthetic)
```powershell
uv run python -m src.cli images `
  --input ..\..\data\rfp_merged\images `
  --output outputs\images `
  --camera-profile auto `
  --batch-size 16 `
  --resume
```

### Camera Profile Modes (`--camera-profile`)
- `auto` *(default)*: Uses the CP PLUS CP-F86C `106°` HFoV prior (`fx = (W/2)/tan(53°)`) **only** when `CP PLUS` is detected in the OSD strip on a `~16:9` frame; otherwise solves unconstrained intrinsics (`unknown`).
- `cp_f86c`: Always applies the resolution-scaled CP-F86C FoV prior and fast bottom-left OSD scan.
- `unknown`: Unconstrained visual intrinsics estimation + full top/bottom 15% OSD scan.

---

## Training Ignore-Region API (`build_ignore_mask`)

Zero out detector background loss on ego-vehicle regions and distant road bands beyond each class's RFP cutoff distance `z_max_m`:

```python
import json
from src.roi_exporter import build_ignore_mask

roi = json.loads(open("outputs/images/g0000_0fcc5d34-frame_4332_roi.json").read())
ignore = build_ignore_mask(roi, z_max_m=20.0)

binary_mask = ignore["mask"]          # np.ndarray (H, W), uint8 in {0, 1}
polygons = ignore["polygons"]         # list of closed polygons [[[x, y], ...], ...]
rle = ignore["rle"]                   # COCO uncompressed RLE
```

---

## Testing & Verification

```powershell
# Unit tests (geometry, sign convention, roll tilt, 2K<->1080p invariance, RLE & ignore masks)
uv run pytest tests/test_geometry.py -v

# Full E2E integration suite (real 2K videos + auto-generated 1080p fixtures + multi-res rfp_merged + qa_report.html)
uv run pytest tests/test_e2e_samples.py -v -s
```

After running the E2E suite, open `outputs/qa_report.html` in any browser for side-by-side ROI overlays, OSD OCR readouts, `h_cam`, horizon lines, and 2K-vs-1080p consistency metrics.
