# NHAI Metric Distance ROI & Self-Calibration Pipeline — Architecture & Anti-Redundancy Specification

This document specifies the complete end-to-end engineering design of **Module 1 (`nhai_roi_pipeline`)**, the exact inventory of every vision model, hardware execution path, and semantic class it uses, and the **Zero-Redundancy Downstream Contract** for **Modules 2–4** (Frame Extraction, Auto-Annotation, and NHAI Defect/Asset Detector Training).

---

## 1. Purpose & System Boundary

Indian National Highway (NHAI) RFP inspection mandates strict per-asset / per-defect **metric distance cutoffs** (`9 m`, `10 m`, `15 m`, `20 m`, `25 m`, `35 m`, `45 m`, plus intermediate cutoffs across `[4, 5, 6, 8, 9, 10, 14, 15, 16, 18, 20, 22, 25, 28, 30, 35, 40, 45] m`) with **zero manual camera-mounting tape measurements** on Route Patrol Vehicles (RPVs).

**Module 1 solves three foundational problems once per video clip (or once per standalone unlinked image):**
1. **OSD Telemetry Extraction (`1 Hz`):** Extracts burned-in timestamp (`YYYY/MM/DD HH:MM:SS`), GPS `(lat, lon)`, and vehicle speed `(km/h)` from dashcam OSD strips (`CP PLUS CP-F86C` or generic external dashcams) with zero external GPS/GPX sidecar files.
2. **Self-Calibration (Zero On-Ground Measurements):** Solves camera intrinsics `(fx, fy, cx, cy)`, radial barrel distortion (`k1`), camera roll (`φ`), pitch (`θ`), yaw, vanishing point `(u_vp, v_vp)`, roll-tilted horizon polyline, and physical camera mounting height above asphalt (`h_cam_m`).
3. **Metric ROI & Ignore-Region Generation:** Exports full-width 2D iso-distance polylines (`4 m .. 45 m`), opaque `ego_vehicle_mask` (bonnet, striped/painted RPV hoods, dashboard cloth, wipers, A-pillars, and burned-in OSD bar), non-destructive PNG/SVG overlays, CVAT for Images 1.1 XML guide layers, interactive visual QA dashboards (`qa_report.html`), and training-time `build_ignore_mask(roi_dict, z_max_m)`.

> **Strict Architectural Boundary:** Module 1 does **NOT** perform dataset frame deduplication, NHAI IRC highway asset detection, defect classification, or auto-annotation. All street-scene semantic segmentation (`Mask2Former-Swin-Large` Mapillary Vistas) executed inside Module 1 is **ephemeral calibration scaffolding** (used strictly to separate unobstructed road asphalt from moving traffic, overhead structures, and ego-vehicle parts) and is **never persisted as NHAI asset/defect labels**.

---

## 2. Dual-Mode Dataflow & Stage Breakdown

Module 1 exposes two unified calibration pathways sharing the exact same geometric core (`PlanarRoadGeometry` in `src/geometry.py`), persistent GPU `ModelPool` (`src/vision_models.py`), WDDM-safe VRAM allocator guard (`src/vram_utils.py`), and standardized JSON/CVAT/QA export contract (`src/roi_exporter.py`).

### 2.1 Pathway A — Video Mode (`src/video_calibrator.py`)

Highest geometric accuracy when raw highway video clips exist. Splits cleanly into a **CPU/Keyframe/GPU-OCR Producer Stage** (`prepare_video_cpu_stage`) and a **GPU Neural + Physics Consumer Stage** (`finalize_video_gpu_stage`), overlapped asynchronously across clips via a 1-worker background prefetch queue (`ThreadPoolExecutor(max_workers=1)`) so Clip `i + 1` decodes and runs OCR/optical flow concurrently while the RTX 4060 executes neural/physics calibration on Clip `i`.

```mermaid
flowchart TD
    V["Raw Video Clip (2K / 1080p / Arbitrary)"] --> S1
    subgraph PROD["Async Producer Stage — prepare_video_cpu_stage (Clip i+1 Prefetched Concurrently)"]
        S1["Stage 1: 1 Hz OSD Telemetry (~2s per 300s clip)<br/>PyAV 3-frame probe + IDR Keyframe Planar YUV420p OSD Slicer (NVDEC fallback)<br/>+ Fixed-Shape (16x3x48x384) Batched GPU CRNN + Analytical +1s Clock Lock<br/>+ High-Gamma Glare Rescue + GPS Prefix Recovery + 'B' (8 vs 3) Disambiguation"]
        S2["Stage 2: Multi-Frame Opaque Ego Mask<br/>36 Keyframe-Snapped Pairs (~72 frames) + Parallel DIS Flow @ 960w<br/>+ Bottom-28% ROI Median Slicing + Edge-Persistence & |med_vy| Hood Rule<br/>+ CIE Lab Road-Color Transparency Veto + Convex-Arch Hood Envelope"]
        S2B["Straight-Road Frame Selection<br/>Filter by lateral flow asymmetry -> retain <=24 already-decoded 2K frames"]
        S1 --> S2 --> S2B
    end
    subgraph CONS["GPU Consumer Stage — finalize_video_gpu_stage (Persistent ModelPool, <6.4 GB Physical VRAM)"]
        G1["Stage 2C: Unconditional 1-Frame Mask2Former<br/>Semantic road_corridor_mask + v_road_apex + lane_marking_mask + ego union<br/>(Striped-Bonnet Protection preserves hood_opaque_full up to y>=0.75H)"]
        G2["Stage 3: Batched GeoCalib (B=8)<br/>simple_radial (fx, fy, k1 clamped [-0.068,-0.015] on cp_f86c, roll, pitch)<br/>+ Semantically Gated Canonical-1280w RANSAC VP Refinement"]
        G3["Stage 4: Obstacle-Free Chained Pyramidal LK Physics<br/>Temporal-NMS steady straight bursts + exact PTS actual_dt_s + same-GOP decode<br/>+ Transverse Sobel & 9x9 Isotropy Seeding (<=24m) + OSD/Bonnet Patch Guard<br/>+ Dilate ONLY dynamic_traffic_mask + Local Near-Field VP & Pitch Bounce Comp"]
        G4["Multi-Cue Sanity Cross-Check & Fallback<br/>Hybrid Sliced BEV IRC 3.50m + Eroded-Road GPU UniDepthV2 (10-18m)<br/>(Rejects cliff/wet-glass monocular outliers outside [1.15, 2.05] m)"]
        G5["Stage 5: Non-Planar / Hilly Stretch Guard<br/>Reuses cached ud_rep on GPU + [9-18m] align + curv_dev >= 0.11 (flat) / 0.07 (low-VP)<br/>+ Near-Field [8-14m] Planar Tangent Blend into Horizon-Anchored C1 PCHIP Spline"]
        G1 --> G2 --> G3 --> G4 --> G5
    end
    S2B --> G1
    G5 --> EXP["Module 4: JSON + CSV + PNG/SVG (--overlays qa-only|all|none) + CVAT 1.1 XML + qa_report.html"]
```

#### Stage-by-Stage Engineering Specification (Pathway A)

1. **Stage 1 — WDDM-Safe Batched GPU 1 Hz OSD Telemetry (`src/ocr_telemetry.py`, `src/video_io.py`):**
   - *Windows 11 CUDA/cuDNN Guard:* Imports `torch` strictly before `onnxruntime` and registers `Path(torch.__file__).parent / "lib"` via `os.add_dll_directory` so `onnxruntime-gpu` (`1.23.2`, CUDA 12 + cuDNN 9) shares PyTorch's loaded DLLs cleanly. Configures `CUDAExecutionProvider` with `gpu_mem_limit = 384 MB`, `arena_extend_strategy = "kSameAsRequested"`, `cudnn_conv_algo_search = "HEURISTIC"`, and a **single static input tensor shape `(16, 3, 48, 384)`** (zero BFC arena fragmentation; automatic runtime fallback to `CPUExecutionProvider` if CUDA EP is unavailable).
   - *Packet-Filtered IDR Keyframe `YUV420p` Crop Streaming:* Probes keyframe spacing in `< 2 ms`; whenever keyframe interval $\le (1/\text{sample\_hz} + 0.08)\text{ s}$ (all native `0.50 s`-GOP CP-F86C HEVC clips), demuxes packets and decodes **only** the ~300 1-Hz IDR keyframes (`thread_type="SLICE"`) while slicing planar `Y, U, V` directly into `cv2.COLOR_YUV2BGR_I420` (`~0.95 s` for a 5-minute 2K clip vs. `~13.7 s` NVDEC pipe; seamlessly falls back to even-aligned FFmpeg NVDEC `-vf fps=1,crop=...` on long-GOP H.264 clips).
   - *Zero-DBNet 3-Sub-Crop CP-F86C Pipeline:* Once the 3-frame probe (or `--camera-profile cp_f86c`) confirms `cp_f86c`, `use_det=True` (`DBNet`) is **never** invoked on the 1 Hz stream. Each OSD strip is sliced into non-overlapping normalized X-bands: **Timestamp** (`[0.092, 0.258]`), **GPS** (`[0.253, 0.452]`), and **Speed** (`[0.449, 0.544]`, eliminating longitude-into-speed digit bleed).
   - *Analytical `+1.0 s` Clock Lock:* Batch-recognizes $\le 24$ evenly spaced Timestamp slices; once $\ge 5$ agree on base epoch offset `t0 = unix_ts - timestamp_s` within `±1.35 s`, computes `osd_timestamp` analytically across all frames and skips Timestamp OCR on the rest.
   - *White-Bonnet Glare Glyph Isolation & Field-Decoupled Parsing:* Multi-frame temporal median subtraction is explicitly disabled (`enable_bonnet_bg_suppression: false`) because subtracting the median erases static `CP PLUS`, `N 28.`, `E 77.`, and `KM/H` glyphs. Instead, missed GPS/Speed sub-crops run batched Pass 2 (`_enhance_white_glare_glyphs`: `[p15, p99.5]` normalization + `gamma = 3.0` + `7×7` `tophat + blackhat` isolating `L >= 242` white OSD strokes from `~220` sunlit white hood paint) and Pass 3 (`_enhance_dark_outline`).
   - *Glued/Glare GPS Repair & `'B'` (`'8'` vs `'3'`) Disambiguation:*
     - Repairs glued/dotless coordinates (`N 28632566E77.3344040KM7H`, capping fractional digits at 6 and blanking matched Timestamp/GPS spans before matching Speed so trailing longitude digits never enter `speed_kmh`), punctuation/space decimal separators (`28 . 644745`, `77: 066437`, `77/718613`), and glare-corrupted `KM/H` suffixes (`KM7H`, `KM711`, `K71`, `KM/1`, `KM/L`).
     - Recovers glare-washed integer degree prefixes (`N   632502`, `N632511`, `N2A632530`, or orphan `632500 E 77...`) from the clip's dominant valid median coordinate (`|cand - ref| < 0.05°`), rejects single-frame `> 0.008°` GPS glitches, and linearly interpolates short $\le 3.0\text{ s}$ GPS gaps. Valid `speed_kmh` is kept completely decoupled from GPS validity.
     - **Strict Field-Specific `'B'` Rule:** `_DIGIT_REPAIR_TABLE` maps `'B' -> '8'` unconditionally in **Timestamp, Latitude, and Longitude** (`N 2B.63B134 -> 28.638134`, never `23.633134`). In **Speed** tokens containing `'B'` (e.g., `B1KM/H` or `3BKM/H`), single-frame `parse_osd_text` emits the default `'8'` reading (`81.0`) in `speed_kmh` and records the `'3'` alternative (`31.0`) in `speed_alt_b3_kmh`; `disambiguate_b_speed_series` then resolves `'B'` across the 1 Hz series against neighboring non-ambiguous `raw_speed_kmh` frames (`|v - neighbor_med| <= 12.0 km/h`, defaulting to `'8'` when `neighbor_med >= 60 km/h` and `'3'` when `neighbor_med <= 50 km/h`).
   - *Spike-Only Speed Cleaning & Raw Steady Windows:* `smooth_speed_series` rejects only unphysical spikes (`|v[i] - local_med| > 1.5 * max_accel * dt`), interpolates $\le 3.0\text{ s}$ gaps, and applies at most a `[0.2, 0.6, 0.2]` 3-point de-quantization kernel on steady runs (`|v[i+1] - v[i-1]| <= 4.0 km/h`), preserving real braking/acceleration slopes. `steady_windows_s` requires raw 3–4 s plateaus (`max(raw) - min(raw) <= 3.0 km/h` at $\ge 22\text{ km/h}$, with automatic `12–22 km/h` slow-clip fallback).

2. **Stage 2 — Keyframe-Snapped DIS Flow-Shear + `SAM 2.1` & Cross-Clip Visual Memory `ego_vehicle_mask` (`src/ego_sam2.py`, `prepare_video_cpu_stage`, `finalize_video_gpu_stage`):**
   - *12× Faster Keyframe-Snapped Pair Decode:* Samples up to `ego_mask_num_pairs = 36` moving timestamps via `read_flow_pairs_with_full_first(..., snap_to_keyframe=True)`, taking `(keyframe, keyframe + 1)` directly on short-GOP clips (~72 decoded 2K frames per 300 s clip instead of ~950, while walking forward linearly on long-GOP H.264 fixtures so pair diversity never collapses) and caching full-res frame 0s in RAM so `straight_frames` (`<= 24`) require zero second video decode pass.
   - *Flow-Shear Geometric Prompting for `SAM 2.1` (`facebook/sam2.1-hiera-base-plus`, FP16):* Computes stateless multi-threaded `cv2.DISOpticalFlow` (`PRESET_MEDIUM`) at canonical `960w`, slicing temporal medians strictly to the bottom-`28%` band `[0.72*work_h:, :]`. Detects the physical velocity shear where downward moving road flow (`med_vy > 1.3 * w_scale`) drops to static hood (`|med_vy| < 0.45 * w_scale`, `med_mag < 2.25 * w_scale`), reinforced by CIE Lab non-asphalt contrast (`chroma_diff >= 11` or `|dL| >= 22`) so semi-transparent windshield reflections (`0000025`) and gray raindrops (`0000028`) are strictly vetoed.
     - *Hoodless Clips (`< 8%` static non-OSD bottom columns, e.g., Ramban / Badarpur):* Skips full-hood prompting and prompts `SAM 2.1` only on localized high-contrast saturated bottom-border corners (capturing `0000016`'s thin blue hood corner while ignoring gray raindrops).
     - *Hooded Clips:* Prompts `Sam2Model` across 3 frames (`>= 2/3` majority vote) with an unclipped bounding box (allowing tilted `+3.8°` roll left hood noses above `CP PLUS`) plus `6–8` stratified positive hood clicks and `6–8` confirmed moving-road negative clicks (`<= 16` total prompts for crisp `iou_scores ~0.85–0.91`), keeping strictly bottom-anchored components.
   - *Per-Session `Sam2VideoModel` Cross-Clip Visual Memory (`refresh-ego-masks`):* For parked (`0 KM/H`), crawling, micro (`< 5 s`), or glare-outlier clips in a multi-clip survey session (`(stretch, date)` with matching camera mount `|dvp| <= 0.05`), conditions `Sam2VideoModel` on 2 verified moving reference frames/masks from the same vehicle and propagates the exact hood silhouette across parked/occluded clips without re-running OCR or geometric calibration.
   - *Striped-Bonnet Protection in `finalize_video_gpu_stage`:* Because single-frame `Mask2Former` misclassifies ~90% of blue/white striped patrol hoods (`0000048`) as `Lane Marking` + `Road`, `SAM 2.1` / flow-verified hood pixels below `0.74 * H` are explicitly protected from `road_surface_mask` subtraction in moving clips (`valid_flow_pairs >= 6`).

3. **Stage 3 — Batched `GeoCalib` + `cp_f86c` `k1` Prior + Semantically Gated RANSAC VP (`finalize_video_gpu_stage`):**
   - Runs batched `GeoCalib` (`B=8`, `simple_radial`) on `<= 24` straight frames. For `cp_f86c`, locks `fx = fy = (W/2) / tan(53°)` (`964.55 px` at 2K, `723.41 px` at 1080p) whenever unconstrained focal diverges >15% (scaling `k1` by `(f_new / f_old)^2` while preserving visual horizon `v_vp_visual`) and clamps `k1 ∈ [-0.068, -0.015]` to match the physical 3.0 mm lens.
   - Masks canonical-`1280w` undistorted Canny/Hough line detection with `road_corridor_mask = dilate(road_surface_mask, ellipse(0.05W, 0.03H)) & (ego == 0)` (eliminating overhead Metro viaducts, buildings, and mountain cliffs), sorts lines canonically for deterministic RNG trials, and refines `(u_vp, v_vp)` within `v_hi = min(v_max, max(v_vp_init + 0.16*H, v_road_apex + 0.02*H))` (`v_vp_norm_max = 0.88`).

4. **Stage 4 — Transverse/Isotropy-Gated, Pitch-Compensated Chained Pyramidal LK `h_cam` Solver (`_solve_h_cam_lucas_kanade`):**
   - Selects up to `5` steady straight bursts separated by greedy temporal NMS (`min_sep >= max(2.0, duration / 8.0)` s), adapts `dt_s ∈ [0.35, 0.75] s` so `V * dt >= 2.3 m` on slow `12–22 km/h` clips, reads bursts via same-GOP forward PyAV continuity, and measures exact PTS `actual_dt_s = ts[delta_frames] - ts[0]`.
   - Applies CLAHE strictly on the vertical road band `[v_vp - 0.10H : v_bonnet + 0.015H]`. Dilates `ego_mask` (bonnet + OSD) by `lk_win // 2 + 3` px (`ego_guard_mask`), erodes `road_surface_mask` away from barrier toes, dilates **only `dynamic_traffic_mask`** (preserving crisp stationary kerb/edge-line asphalt corners), and enforces `ego_guard_mask == 0` at `k = 0`, every intermediate step `k = 1..delta_frames`, and endpoint `k = delta_frames`.
   - Caps seeding `v_top` to nominal planar distance $\le 24.0\text{ m}$ and gates `goodFeaturesToTrack` across a `4×6` grid with **both** `3×3` Sobel transverse support (`|gy| >= 0.45 * |gx|` & `|gy| >= 6.0`) and `9×9` structure-tensor isotropy (`lambda_min >= 0.045 * lambda_max`) plus `minEigThreshold = 1e-3` in `calcOpticalFlowPyrLK`, eliminating 1D aperture drift along solid longitudinal lane stripes.
   - Compensates flyover-ramp horizon pull and suspension pitch bounce per burst via `_estimate_local_nearfield_vp` and `_estimate_horizon_pitch_shift`, filters lateral drift around the window median (`|lat_ratio - med| <= 0.28`), solves `h_lk` via 1D RANSAC, and runs a **Multi-Cue Sanity Cross-Check** against hybrid sliced BEV lane width and eroded-road GPU `UniDepthV2` (`10–18 m`, rejecting cliff/wet-glass monocular outliers outside `[1.15, 2.05] m`).

5. **Stage 5 — Non-Planar / Hilly Stretch Mode:**
   - Triggered when `v_vp_norm > 0.78`, `vp_v_std_norm > 0.025`, `pitch_std_deg > 2.0°`, or `--non-planar`. Reuses cached `ud_rep` directly on GPU (`keep_on_gpu=True`, zero CPU-to-GPU 100 MB point-cloud roundtrip), aligns `lambda_align = median(Z_planar / Z_ud_ground)` over `[9, 18] m`, and checks mid-field `[12, 28] m` curvature deviation `curv_dev`. Requires **`curv_dev >= 0.11` when `v_vp_norm < 0.65`** (preventing false triggers across 5-minute urban flyover ramps) and **`curv_dev >= 0.07` when `v_vp_norm >= 0.65`** (mountain stretches) or `--non-planar`. When active, blends the `8–14 m` near-field planar tangent into a horizon-anchored C1-smooth PCHIP `1/Z(dv)` spline.

---

### 2.2 Pathway B — Single-Image Mode (`src/image_calibrator.py`)

Designed for unlinked standalone frames (`data/rfp_merged/`, external/online/synthetic images across 720p, 1080p, 2K, 4K, and arbitrary resolutions) with zero temporal flow or speed metadata.

```mermaid
flowchart LR
    I["Standalone Image Batch (--batch-size 32)"] --> P1["Async CPU Prefetch Chunk (2 workers)<br/>Multi-threaded Load + OSD Detection"]
    P1 --> P2["Batched Mask2Former (B=6, <=1536px)<br/>Ego + Road + Lane + Dynamic Traffic + Bottom-12% Bonnet Sliver"]
    P2 --> P3["Batched GeoCalib (B=16)<br/>Intrinsics + k1 + Roll/Pitch + Road-Apex Guarded RANSAC VP (12/3)"]
    P3 --> P4{"Heavy Occlusion?<br/>(road_ratio < 0.08)"}
    P4 -- Yes --> F1["GeoCalib Planar + Nominal h_cam<br/>(flag: heavy_occlusion)"]
    P4 -- No --> P5["Batched Conditioned UniDepthV2 (B=4, res=9, keep_on_gpu=True)<br/>Undistorted Pinhole K_inf + Undistorted Road Mask on ViT Grid"]
    P5 --> P6["Crown-Focused GPU 3D Gravity Rotation (|X|<=2.3m, Z in 10-18m)<br/>+ Single-Pass Sliced BEV Smooth Ramp Weight [4.05, 4.40m]<br/>+ [9-18m] Align & Flat-Road Planar Snap (curv_dev < 0.07)"]
    F1 --> EXP["Module 4: JSON + Manifest + Overlays (--overlays) + CVAT XML + QA HTML"]
    P6 --> EXP
```

#### Key Single-Image Safeguards
- **Bottom-12% Bonnet Sliver Promotion (`vision_models.py`):** Non-ground connected components touching the bottom border (`y + h >= H - 2`) whose entire vertical span stays inside `y >= 0.88 * H` are promoted into `ego_vehicle_mask` (captures `g0010` pickup hood corners while leaving full-height adjacent buses like `g0100` untouched).
- **Curved-Kerb & Traffic-Blocked Horizon Guards (`video_calibrator.py` / `image_calibrator.py`):** Single-image VP RANSAC requires `min_total_in = 12, min_side_in = 2` (rejecting low-inlier curved U-turn median flares like `g0010`), rejects foreground kerb intersections flaring well below both `v_vp_geo` and `v_road_apex`, and **always enforces the road-apex floor guard** even when `apex_blocked_by_traffic == True` (since the true road vanishing point lies above distant vehicle tyres, `apex_blocked_by_traffic` disables *only* the upper sky clamp).
- **On-GPU Conditioned `UniDepthV2` + Crown-Focused `h_cam` + Smooth BEV Ramp:** Passes undistorted `Pinhole(K_inf)` directly into `UniDepthV2.infer()`, evaluates `extract_gravity_aligned_road_stats_gpu` directly on the CUDA `(3, ih, iw)` ViT tensor (`keep_on_gpu=True`) preferentially over the central carriageway crown `(|X| <= 2.3 m, Z ∈ [10.0, 18.0] m)` to avoid outer-shoulder cross-fall camber bias, and blends IRC BEV lane width via a smooth linear ramp over `[4.05, 4.40] m` (no binary cliff on FP16 jitter).
- **Mandatory Invariant Assertions:** Every exported calibration passes `assert_strict_iso_monotonicity` (`v(u, d_near) > v(u, d_far) > v_horizon(u)` across `4m..45m`) and E2E tests enforce `assert_nearfield_planar_consistency` (`<= 8%` relative deviation at `9m`/`10m`) plus pixel-level decoded RLE mask bounds.

---

## 3. Complete Model, Algorithm & Detected-Class Inventory

| Component / Model | Execution Hardware & Precision | Exact Signals / Classes Detected | Role Inside Module 1 | Persisted to Disk? |
|---|---|---|---|---|
| **PP-OCRv4 (`onnxruntime-gpu` + `RapidOCR`)** | **GPU** (`CUDAExecutionProvider`, fixed `16×3×48×384` CRNN batch, `384 MB` cap, `HEURISTIC`) + CPU 3-frame probe / fallback | Burned-in text strings & boxes: `CP PLUS` signature, timestamp (`YYYY/MM/DD HH:MM:SS`), GPS (`N/S`, `E/W`), vehicle speed (`KM/H`) | Auto-detect `cp_f86c` vs `unknown`, mask OSD bar in `ego_vehicle_mask`, supply 1 Hz speed & GPS for LK physics and moving intervals (~1 s OCR per 300 s clip) | **YES** (`<clip>_telemetry.csv`, `osd` block in JSON) |
| **Meta `SAM 2.1` (`facebook/sam2.1-hiera-base-plus`: `Sam2Model` + `Sam2VideoModel`)** | **GPU FP16** (`Sam2EgoPool`, ~141–250 MB VRAM, `src/ego_sam2.py`) | Pixel-accurate opaque RPV bonnet, striped/white/tilted hood, dashboard cloth, and wiper silhouette | Prompted by DIS flow-shear + CIE Lab contrast on moving clips (`>= 2/3` frame vote), and propagated via `Sam2VideoModel` cross-clip visual memory from 2 verified moving reference frames to parked/micro/glare-outlier clips in the same session | **YES** (persisted as `ego_vehicle_mask` RLE/polygons + `ego_sam2_method`/`ego_sam2_iou` diagnostics) |
| **OpenCV DIS Optical Flow (`PRESET_MEDIUM`)** | Multi-threaded stateless CPU @ `960w` (36 keyframe-snapped pairs) | Dense 2D motion `(du, dv)`, bottom-28% velocity shear, CIE Lab moving-asphalt color reference, lateral turn asymmetry | Generate clean geometric positive/negative prompts & hoodless gating for `SAM 2.1`, veto transparent windshield reflections/raindrops, and select straight-road frames | **EPHEMERAL** (feeds `SAM 2.1` & straight-frame selection) |
| **Mask2Former-Swin-Large (`facebook/mask2former-swin-large-mapillary-vistas-semantic`)** | **GPU FP16** (`ModelPool`, `B=6` images / `B=4` video, `<= 1536 px`) | **65 Mapillary Vistas classes**, partitioned into 5 calibration masks:<br>• `ego_vehicle_mask`: `Ego Vehicle`, `Car Mount`, `Hood` + bottom-12% non-ground slivers<br>• `road_surface_mask`: `Road`, `Lane Marking`, `Service Lane`, `Crosswalk`<br>• `lane_marking_mask`: `Lane Marking`, `Crosswalk`<br>• `dynamic_traffic_mask`: `Car`, `Truck`, `Bus`, `Motorcycle`, `Bicycle`, `Vehicle`, `Caravan`, `Trailer`, `Person`, `Rider`, `Bicyclist`, `Motorcyclist`<br>• `obstacle_mask`: `dynamic_traffic_mask` ∪ `Barrier`, `Guard Rail`, `Curb`, `Wall`, `Fence`, `Pole`, `Sign`, `Sky`, `Vegetation` | **Calibration scaffolding ONLY:**<br>1. Exclude moving vehicles from LK (`dynamic_traffic_mask`) without losing stationary curb corners<br>2. Gate VP Hough lines (`road_corridor_mask`)<br>3. Gate `UniDepthV2` road stats (`road_surface_mask`)<br>4. Supply painted lane pixels for BEV IRC check (`lane_marking_mask`)<br>5. Single-image ego bonnet & heavy-occlusion detection | **EPHEMERAL** (discarded after calibration; **only** final `ego_vehicle_mask` RLE/polygons is persisted — **NEVER** saved as NHAI asset/defect annotations!) |
| **GeoCalib (`simple_radial`)** | **GPU FP32** (`ModelPool`, `B=16` images / `B=8` video, `<= 1024 px`) | Focal length `(fx, fy)`, radial distortion `k1`, 3D gravity vector `g_c` → roll `φ` & pitch `θ` | Initialize intrinsics (`106°` HFoV prior & `k1 ∈ [-0.068, -0.015]` for `cp_f86c`), roll, and initial horizon `v_vp_geo` | **YES** (`intrinsics`, `k1`, `roll_deg`, `pitch_deg` in JSON) |
| **Canny + Probabilistic Hough + Weighted RANSAC** | CPU @ canonical `1280w` (undistorted, deterministically sorted) | Converging road-corridor lane & kerb edge segments | Refine vanishing point `(u_vp, v_vp)` with strict `2K ↔ 1080p` invariance and road-apex horizon guards | **YES** (`vanishing_point`, `horizon_polyline` in JSON) |
| **Chained Pyramidal Lucas-Kanade (`cv2.calcOpticalFlowPyrLK`)** | CPU (vertical-ROI CLAHE + `4×6` transverse/isotropy-gated grid, `minEigThreshold=1e-3`) | Frame-by-frame forward-backward-verified (`< 1.0 px`) 2D road trajectories over `0.35–0.75 s` with exact PTS `actual_dt_s` | Primary physics-based metric `h_cam` solver (`ΔZ = V · dt`) in Video Mode | **YES** (`h_cam_m`, `lk_inliers`, `lk_h_cam_raw` in JSON) |
| **UniDepthV2 (`vitl14`, `resolution_level=9`)** | **GPU FP16** (`ModelPool`, `B=4` images / `B=2` video, `<= 1024 px`, `Pinhole(K_inf)`-conditioned, `keep_on_gpu=True`) | Dense metric 3D point cloud `(X, Y, Z)` kept directly on CUDA ViT grid | Crown-focused gravity-aligned `h_cam` (`10–18 m`) in Single-Image Mode & video multi-cue regularization/fallback; hilly spline curvature fitting | **EPHEMERAL** (CUDA point cloud released immediately after road stats; only `h_cam_m` & `4m..45m` polylines persisted) |
| **Hybrid Sliced Metric BEV (IPM) Lane-Width Meter** | CPU (`cv2.remap`, four overlapping `7 m` slices across `[6..22] m`, fused top-hat + semantic lane mask) | Offset-agnostic adjacent lane-marking peak pairs bounding ego vehicle (`2.4–4.8 m`) | IRC `3.50–3.75 m` highway scale cross-check & smooth multi-cue height regularization | **YES** (`lane_width_check_m`, `lane_width_conf` in JSON) |

---

## 4. Zero-Redundancy Audit & Downstream Reuse Contract (Modules 1 → 2 → 3 → 4)

### 4.1 Internal Zero-Redundancy & WDDM Stability Guarantees
1. **Persistent `ModelPool` + Strict `< 7.1 GB` WDDM Guard:** `GeoCalib` (~0.5 GB) + `Mask2Former-Swin-Large` (~2.0 GB FP16) + `UniDepthV2-vitl14` (~2.4 GB FP16) stay warm in VRAM across full directory sweeps (~4.9 GB weights). `configure_cuda_performance()` caps PyTorch's allocator pool at `73%` (`~5.98 GB` on 8 GB RTX 4060) with `trim_cuda_cache_if_high(4950 MB)` and bounds `onnxruntime-gpu` to `384 MB` fixed-shape `(16, 3, 48, 384)` batches — verified at **`~6.18 GB` (`6,332 MB`) peak total `nvidia-smi` physical VRAM** during concurrent 5-minute video prefetch + GPU inference (~15–16 s/clip warm).
2. **Zero CPU/GPU Roundtrips & Zero Duplicate Passes:**
   - `UniDepthV2` `points_3d` stays on CUDA (`(3, ih, iw)`) through 3D gravity rotation and immediately frees GPU memory (`ud.release_gpu()`).
   - One 1-frame `seg_rep` pass feeds ego union, `road_corridor_mask`, `v_road_apex`, BEV `lane_marking_mask`, `_estimate_h_cam_from_unidepth` frame 0, and Stage 5 hilly masking.
   - Cached `ud_rep` is reused without re-running `UniDepthV2` when both fallback/regularization and Stage 5 hilly mode trigger.
   - `image_calibrator.py` runs `measure_bev_lane_width_m` once and rescales linearly with `h_cam_m`.
   - PyAV `read_frame_bursts_with_ts` continues forward within the same GOP without redundant backward keyframe re-seeking.
3. **Dataset-Wide Batch Scalability (`src/cli.py`, `src/roi_exporter.py`):**
   - `--overlays qa-only | all | none` (default `qa-only`): writes 100% of JSONs, telemetry CSVs, manifests, `cvat_guides.xml`, and `qa_report.html` while rendering PNG/SVG/JPEG diagnostic images only for the `<= 60` stratified QA gallery items (use `--overlays all` when full per-item overlays are desired).
   - Constant-RAM base64-JPEG QA thumbnails (`max_width=760`), automatic nested-folder stem disambiguation (`<parent_slug>__<stem>`), vectorized NumPy `decode_coco_rle`, fast lossless PNG compression level `1`, and per-clip / per-chunk exception isolation (`failed_items` logged in `roi_manifest.json`).

### 4.2 Downstream Reuse Contract (How Modules 2, 3, and 4 MUST Consume Module 1)

| Downstream Module | Consumes Directly From Module 1 Outputs | MUST NEVER Re-Run |
|---|---|---|
| **Module 2 — Distance-Triggered Frame Extractor (`8 m` sampling / deduplication)** | Read `<clip>_telemetry.csv` (`timestamp_s`, `speed_kmh`, `lat`, `lon`, `is_moving`) to integrate $\Delta s = \int v(t)\,dt$ and trigger frame extraction every `8 m` inside `moving_intervals_s` (skipping standstill/parked frames). **Inherit the parent clip's Pathway A `<clip>_calibration.json` (`ego_vehicle_mask` and `iso_distance_polylines`) directly for every extracted frame.** | Do **NOT** re-run OCR / OSD detection, 1 Hz video telemetry decoding, single-frame `Mask2Former` bonnet masking on video-extracted frames, or per-frame camera calibration. |
| **Module 3 — CVAT Review & Auto-Annotation Pipeline (`Teacher C` / `Model 1` Corridor Segmenter)** | Import `cvat_guides.xml` onto clean raw frames as toggleable full-width 2D ground `_guide_5m .. _guide_45m` and `_ego_ignore_mask` layers. Lateral corridor/barrier segmentation belongs exclusively to the dedicated 11-class Corridor Segmenter (`Teacher C` / `Model 1`), whose masks are then sliced into `2.5 m` bays via `slice_vertical_wall_bays` or `3.0 m` strips via `slice_ground_marking_strips` and gated across all 31 daytime categories via `check_instance_in_class_roi` + `pixel_to_metric_xz`. | Do **NOT** use image-edge lateral goalpost heuristics inside Module 1; do **NOT** re-run `GeoCalib`, `UniDepthV2`, or Mapillary `Mask2Former` to re-estimate distances or hood masks; do **NOT** export Module 1's ephemeral Mapillary masks as NHAI IRC asset labels. |
| **Module 4 — NHAI Asset & Defect Detector Training / Inference** | Call `build_class_ignore_mask` / `build_multiclass_ignore_masks` (`build_ignore_mask(roi_dict, spec.z_max_m)` full-width flat-ground ignore band strictly for `flat_ground` `H = 0` surface classes in Model 2; **ONLY `ego_vehicle_mask`** at the pixel level + 3D footpoint/mount-plane box gating for all `3d_footpoint_or_wall` and `elevated_3d` classes so barriers, footpaths, fences, poles, and sky are never chopped!), position native `1:1` crops via `compute_foreground_tile_windows`, and neutralize `CP PLUS` OSD / hood pixels in-memory during training via `apply_ego_neutral_fill(frame_bgr, roi_dict)`. | Do **NOT** draw or bake guide lines onto training images (`data/` remains strictly untouched and read-only), and do **NOT** re-calibrate clips frame-by-frame during inference when clip calibration JSON exists. |

---

## 5. Daytime 31-Category Scope-Pure ROI Modes (`src/roi_masks.py`)

| `ClassROISpec.mode` | Pixel Ignore Mask (`build_class_ignore_mask`) | Instance / Box Gate (`check_instance_in_class_roi`) | Representative NHAI Daytime Classes & Cutoffs |
|---|---|---|---|
| `flat_ground` (`H=0 m` Model 2 surfaces) | Full-width `build_ignore_mask(roi_dict, spec.z_max_m)` (`ego_vehicle_mask ∪ distant_ground_band`) | Lower-quartile / surface-median `pixel_to_metric_xz` ∈ `[0, z_max_m]` | `crack_wide_6mm` (`9m`), `road_stud` (`10m`), `alligator_crack` (`14m`), `pothole` / markings (`15m`), `water_stagnation` / `garbage_litter_pile` (`20m`) |
| `3d_footpoint_or_wall` (barriers, footpaths, drains, kerbs, poles, trees, furniture, vehicles) | **`ego_vehicle_mask` ONLY** (never places a horizontal ignore band over side barriers, fences, footpaths, poles, or sky!) | Continuous walls/corridors: bottom road-contact contour `Z` overlaps `[z_min_m, z_max_m]` (`2.5 m` bays via `slice_vertical_wall_bays`). Discrete 3D objects: ground-contact footpoint `((x1+x2)/2, y2)` `Z_foot` ∈ `[z_min_m, z_max_m]` | `edge_drop_step` (`4–16m`), `footpath_surface` (`4–18m`), `lined_drain_corridor` / `kerb_damaged` (`4–20m`), `shoulder_vegetation` / `kerb_corridor` / `avenue_tree*` (`4–22m`), `cc_barrier` / `mbcb_w_beam` / `pgr_railing` / `antiglare_*` / `delineator_post` (`4–25m`), `km_boundary_stone` (`4–28m`), `solar_blinker` / workzone / encroachments (`5–35m`), `bus_shelter` / `streetlight_pole_assembly` (`6–40m`), `vehicle_*` (`5–40m`), `sign_pole_gantry_structure` / `commercial_hoarding_billboard` (`5–45m`) |
| `elevated_3d` (mid-air sub-objects) | **`ego_vehicle_mask` ONLY** | 1) Inherit visible parent pole/gantry/barrier footpoint `Z_parent`; 2) fallback ray intersection with horizontal plane `H = mount_height_m` (`PlanarRoadGeometry.pixel_to_plane`) | `defaced_poster_graffiti_on_furniture` (`0–20m, H=1.4m`), `overhanging_foliage_encroachment` (`4–30m, H=2.2m`), `luminaire_head` (`6–30m, H=9.0m`), `irc_signboard_face` (`5–35m, H=2.3m`), `vms_display_board` (`8–45m, H=5.8m`), `unauthorized_banner_poster_shopboard` (`5–45m, H=2.8m`) |

---

## 6. Persisted Output Schema Reference

All outputs are written strictly under `addy/nhai_roi_pipeline/outputs/` (leaving `data/` read-only):

- `outputs/<run_dir>/<clip_stem>_telemetry.csv`: 1 Hz columns `frame_idx, timestamp_s, osd_timestamp, lat, lon, raw_speed_kmh, speed_kmh, is_moving, ocr_conf, raw_text`.
- `outputs/<run_dir>/<clip_stem>_calibration.json` & `outputs/<run_dir>/<img_stem>_roi.json`: Standardized JSON containing `source_path`, `relative_path`, `stem`, `width`, `height`, `mode`, `camera_profile`, `calibration_method`, `confidence_score`, `flags`, `intrinsics`, `k1`, `roll_deg`, `pitch_deg`, `yaw_deg`, `vanishing_point`, `horizon_polyline`, `h_cam_m`, `v_bonnet`, `v_bonnet_norm`, `ego_vehicle_mask` (`rle`, `polygons`, `area_ratio` — strictly bottom-border-touching / OSD / full-height dark A-pillar components only), `osd`, `iso_distance_polylines` (`4m` through `45m`), and `diagnostics`.
- `outputs/<run_dir>/roi_manifest.json`: Consolidated index across a batch run (including `count`, `failed_count`, `failed_items`, and `items`).
- `outputs/<run_dir>/overlays/<stem>_overlay.{png,svg}` & `outputs/<run_dir>/diagnostics/<stem>_preview.jpg`: Non-destructive transparent full-width 2D ground overlays (`5m, 9m, 10m, 15m, 20m, 25m, 35m, 45m`) and two-pass collision-free HUD composite previews.
- `outputs/<run_dir>/cvat_guides.xml`: CVAT for Images 1.1 XML full-width ground guide import file (`_guide_5m .. _guide_45m` + `_ego_ignore_mask`).
- `outputs/<run_dir>/qa_report.html`: Self-contained interactive HTML visual QA dashboard.
