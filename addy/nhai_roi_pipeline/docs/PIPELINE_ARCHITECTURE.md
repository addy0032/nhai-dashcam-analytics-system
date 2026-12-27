# NHAI Metric Distance ROI & Self-Calibration Pipeline — Architecture & Anti-Redundancy Specification

This document describes the complete end-to-end engineering design of **Module 1 (`nhai_roi_pipeline`)**, the exact inventory of every vision model and semantic class it executes, and the **Zero-Redundancy Downstream Contract** for **Modules 2–4** (Frame Extraction, Auto-Annotation, and NHAI Defect/Asset Detector Training).

---

## 1. Purpose & System Boundary

Indian National Highway (NHAI) RFP inspection mandates strict per-asset / per-defect **distance cutoffs** (e.g., `9 m`, `10 m`, `15 m`, `20 m`, `25 m`, `35 m`, `45 m`, plus intermediate cutoffs from `4 m` to `45 m`) without any manual camera-mounting tape measurements on patrol vehicles.

**Module 1 solves three foundational problems once per clip (or once per standalone image):**
1. **OSD Telemetry Extraction:** Extracts 1 Hz timestamp, GPS `(lat, lon)`, and smoothed vehicle speed `(km/h)` from burned-in dashcam OSD overlays (`CP PLUS CP-F86C` or generic cameras) with zero external GPS sidecar files.
2. **Self-Calibration (Zero On-Ground Measurements):** Solves camera intrinsics `(fx, fy, cx, cy)`, radial barrel distortion (`k1`), camera roll (`φ`), pitch (`θ`), yaw, vanishing point `(u_vp, v_vp)`, horizon polyline, and physical camera height above asphalt (`h_cam_m`).
3. **Metric ROI & Ignore-Region Generation:** Exports full-width 2D iso-distance polylines (`4 m .. 45 m`), opaque `ego_vehicle_mask` (bonnet, dashboard cloth, wipers, A-pillars, burned-in OSD strip), non-destructive pre-CVAT PNG/SVG overlays, CVAT for Images 1.1 XML guide layers, and training-time `build_ignore_mask(roi_dict, z_max_m)`.

> **Strict Architectural Boundary:** Module 1 does **NOT** perform dataset frame deduplication, NHAI IRC highway asset detection, defect classification, or auto-annotation. Any street-scene semantic segmentation (`Mask2Former` Mapillary Vistas) executed inside Module 1 is **ephemeral calibration scaffolding** (used strictly to separate unobstructed road asphalt from moving traffic, overhead structures, and ego-vehicle parts) and is **never persisted as NHAI asset/defect labels**.

---

## 2. Dual-Mode Dataflow & Stage Breakdown

Module 1 exposes two unified pathways that share the exact same geometric core (`PlanarRoadGeometry` in `src/geometry.py`), persistent GPU `ModelPool` (`src/vision_models.py`), and standardized JSON/CVAT/QA export contract (`src/roi_exporter.py`).

### 2.1 Pathway A — Video Mode (`src/video_calibrator.py`)

Best geometric accuracy when raw highway video clips exist. Splits cleanly into a **CPU/NVDEC Producer Stage** (`prepare_video_cpu_stage`) and a **GPU Consumer Stage** (`finalize_video_gpu_stage`), overlapped asynchronously across clips via a background prefetch thread (`ThreadPoolExecutor(max_workers=1)`).

```mermaid
flowchart TD
    V["Raw Video Clip (2K / 1080p / Arbitrary)"] --> S1
    subgraph CPU["CPU / NVDEC Producer Stage (Clip i+1 Prefetched Concurrently)"]
        S1["Stage 1: 1 Hz OSD Telemetry<br/>PyAV 3-frame probe + FFmpeg NVDEC cropped strip<br/>+ Two-tier RapidOCR + |dv/dt|<=15 km/h/s filter"]
        S2["Stage 2: Multi-Frame Opaque Ego Mask<br/>Parallel DIS Optical Flow @ 960w + temporal std<br/>+ bottom-2.5% glossy hood rule + border anchor"]
        S2B["Straight-Road Frame Selection<br/>Filter by lateral flow asymmetry -> decode <=24 frames"]
        S1 --> S2 --> S2B
    end
    subgraph GPU["GPU Consumer Stage (Persistent ModelPool on RTX 4060 8 GB)"]
        G1["Stage 2C: Unconditional 1-Frame Mask2Former<br/>Road corridor mask + v_road_apex + lane markings + ego union"]
        G2["Stage 3: Batched GeoCalib (B=8)<br/>simple_radial (fx, fy, k1, roll, pitch, v_vp_geo)<br/>+ Semantically Gated RANSAC VP Refinement"]
        G3["Stage 4: Obstacle-Free Chained Pyramidal LK Physics<br/>Constant-speed straight 0.40s bursts + batched Mask2Former<br/>dilating ONLY dynamic_traffic_mask -> median-centered RANSAC h_cam"]
        G4["Fallback & Cross-Check<br/>If no OSD or LK out-of-bounds: UniDepthV2 (10-18m) + BEV IRC 3.50m"]
        G5["Stage 5: Non-Planar / Hilly Guard<br/>If pitch/VP drift > tol: reuse ud_rep + [9-18m] align + near-field blend"]
        G1 --> G2 --> G3 --> G4 --> G5
    end
    S2B --> G1
    G5 --> EXP["Module 4: JSON + CSV + PNG/SVG + CVAT 1.1 XML + qa_report.html"]
```

#### Stage-by-Stage Engineering Rationale (Pathway A)
1. **Stage 1 — Fast In-FFmpeg NVDEC Cropped 1 Hz Telemetry (`src/ocr_telemetry.py`):**
   - *Problem solved:* Raw 2K H.265 clips have no external GPS/speed sidecar files, and piping full 2K frames to Python wastes ~11 MB/frame.
   - *How it works:* Probes 3 frames via PyAV to locate the OSD bounding box and auto-detect `cp_f86c` (`CP PLUS` regex on `~16:9` frames) vs `unknown`. Streams **only the even-aligned cropped OSD strip** from FFmpeg NVDEC (`-vf fps=1,crop=...`), cutting pipe I/O by ~16×–20×. Runs two-tier CPU RapidOCR (Tier 1: split recognition-only on the locked text line + dark-outline black-hat rescue for white-on-white bonnets; Tier 2: full `det + rec` fallback only on hard frames). Applies numeric character repair (`O→0`, `I/l→1`, `S→5`), **spike-only** acceleration rejection (`|dv/dt| < 15 km/h/s`) without flattening real braking/acceleration ramps (at most a `[0.2, 0.6, 0.2]` 3-point de-quantization kernel on steady runs), and builds `steady_windows_s` strictly from raw 3–4 s constant-speed plateaus (`max(raw) - min(raw) <= 3.0 km/h`, with automatic `12–22 km/h` slow-stretch fallback).
   - *Persisted artifact:* `<clip_stem>_telemetry.csv` + `moving_intervals_s` + `steady_windows_s`.
2. **Stage 2 — Multi-Frame Opaque `ego_vehicle_mask` (`prepare_video_cpu_stage`):**
   - *Problem solved:* Patrol vehicles have variable bonnets (including blue/white striped pickup hoods up to 25% of frame height), dashboard cloths, wipers, and A-pillars, while semi-transparent mid-frame windshield reflections must **not** be masked.
   - *How it works:* Computes parallel `cv2.DISOpticalFlow` (`PRESET_MEDIUM`) at a canonical `960w` scale across moving frame pairs. Segments persistent near-zero-flow opaque structures anchored to image borders (`temporal_std < 18.0`, bottom-`2.5%` `temporal_std < 42.0` for glossy corner slivers, plus a bottom-`25%` **physics-based edge-persistence + zero-vertical-flow rule**: `zero_vy_freq >= 0.72`, `|mean_vy| < 0.60 * w_scale`, `mean_flow < 2.15 * w_scale`, and `edge_persist = G_mean_img / (mean_G + 4.0) >= 0.50` with horizontal-biased closing & vertical glare-hole filling across adjacent hood stripes).
   - *Striped-bonnet protection:* `Mask2Former` mislabels blue/white striped patrol hoods as `Lane Marking` + `Road` (~90% of hood pixels). Therefore, in moving clips (`valid_flow_pairs >= 6`), semantic road subtraction runs **only** above `y < 0.74*H` or on pixels exhibiting downward road flow (`mean_vy > 0.85 * w_scale`), reserving full-frame semantic road subtraction strictly for stationary clips (`valid_flow_pairs < 6`).
3. **Stage 3 — Batched `GeoCalib` + Semantically Gated RANSAC VP (`finalize_video_gpu_stage`):**
   - *Problem solved:* Open highways have extreme pitch drift (`v_vp ∈ [0.50, 0.88]`), overhead Metro viaducts/buildings (`0000016`), and steep mountain bridge grades (`0000028`).
   - *How it works:* Runs true batched `GeoCalib` (`B=8`, `simple_radial`) across straight frames (locking `fx = (W/2)/tan(53°)` if `cp_f86c` focal diverges >15% while scaling `k1` consistently). Masks Canny/Hough line detection at canonical `1280w` using `road_corridor_mask = dilate(road_surface_mask, ellipse(0.05W, 0.03H)) & (ego == 0)` to eliminate overhead viaducts and cliffs, then runs weighted RANSAC intersection with vertical ceiling `v_hi = min(v_max, max(v_vp_init + 0.16*H, v_road_apex + 0.02*H))`.
4. **Stage 4 — Obstacle-Free, OSD-Guarded, Pitch-Compensated Chained Pyramidal Lucas-Kanade `h_cam` Solver (`_solve_h_cam_lucas_kanade`):**
   - *Problem solved:* Single-jump `t → t+12` LK fails on 60–150 px displacements at `50+ km/h`; moving traffic ahead contaminates 1D RANSAC (`0000016`); dilating static curbs wipes out crisp road-edge corners (`0000025`); static OSD bars above `v_bonnet` or suspension bounce / distant flyover ramps can bias near-field `ΔZ`.
   - *How it works:* Selects up to 5 raw-steady, straight-driving windows using **greedy temporal NMS** (`min_sep >= max(2.0, duration/8)` s), adapts `dt_s ∈ [0.35, 0.75] s` for slow stretches (`12–22 km/h`), and measures **exact PTS inter-frame timing** (`actual_dt_s = pts[-1] - pts[0]`). Dilates `ego_mask` (bonnet + OSD) by `lk_win // 2 + 3` px (`ego_guard_mask`), erodes road pixels away from raised barrier toes, dilates **only `dynamic_traffic_mask`**, and enforces `ego_guard_mask == 0` at `k=0`, every intermediate step `k=1..delta_frames`, and final endpoint. Estimates a **local near-field lane VP** (`v_vp_win`) and **far-field vertical pitch shift** (`dv_pitch`) per burst to cancel ramp & suspension-bounce bias. Always runs a **Multi-Cue Sanity Cross-Check** (hybrid BEV lane width + `UniDepthV2` `10–18 m`) even when LK succeeds, automatically regularizing outliers outside patrol-vehicle / IRC lane bounds.
5. **Stage 5 — Non-Planar / Hilly Stretch Mode:**
   - Triggered only when within-clip pitch/VP variance exceeds flat-road thresholds (`v_vp_norm > 0.78`, `vp_v_std > 0.022`, `pitch_std > 1.8°`, or `--non-planar`). Reuses cached `ud_rep` (zero duplicate `UniDepthV2` run), aligns `Z_ud` to `Z_planar` over `[9, 18] m`, snaps to exact `PlanarRoadGeometry` when mid-field `curv_dev < 0.07`, or fits a horizon-anchored C1-smooth PCHIP `1/Z(dv)` spline with near-field planar tangent blending (`8–14 m`) when genuine vertical hill curvature exists.

---

### 2.2 Pathway B — Single-Image Mode (`src/image_calibrator.py`)

Designed for unlinked standalone frames (`data/rfp_merged/`, external/online/synthetic images across 720p, 1080p, 2K, 4K, and arbitrary resolutions) where no temporal optical flow or video speed exists.

```mermaid
flowchart LR
    I["Standalone Image Batch"] --> P1["CPU Prefetch Chunk<br/>Multi-threaded Load + OSD OCR"]
    P1 --> P2["Batched Mask2Former (B=4, <=1536px)<br/>Ego + Road + Lane + Bottom-12% Bonnet Sliver"]
    P2 --> P3["Batched GeoCalib (B=8)<br/>Intrinsics + k1 + Roll/Pitch + Road-Apex Guarded VP"]
    P3 --> P4{"Heavy Occlusion?<br/>(road_ratio < 0.08)"}
    P4 -- Yes --> F1["GeoCalib Planar + Nominal h_cam<br/>(flag: heavy_occlusion)"]
    P4 -- No --> P5["Batched Conditioned UniDepthV2 (B=2, res=9)<br/>Undistorted Pinhole K_inf + Undistorted Road Mask"]
    P5 --> P6["GPU 3D Gravity Rotation (10-18m h_cam)<br/>+ Single-Pass Sliced BEV IRC Check<br/>+ [9-18m] Align & Flat-Road Planar Snap (curv<0.07)"]
    F1 --> EXP["Module 4: JSON + Manifest + Overlays + CVAT XML + QA HTML"]
    P6 --> EXP
```

#### Key Single-Image Safeguards
- **Bottom-12% Bonnet Sliver Promotion (`vision_models.py`):** Non-ground connected components touching the bottom border (`y + h >= H - 2`) whose entire vertical span lies within the bottom `12%` (`y >= 0.88*H`) are promoted from `obstacle_mask`/`dynamic_traffic_mask` into `ego_vehicle_mask` (catches `g0010` pickup hood corners while leaving large adjacent buses like `g0100` untouched).
- **Traffic-Safe Road-Apex Horizon Bounds (`video_calibrator.py` / `image_calibrator.py`):** Computes `v_road_apex` as the `0.1st` percentile (`p0.1`) of the morphologically opened main bottom-connected road component, and checks whether `dynamic_traffic_mask` sits immediately above it (`apex_blocked_by_traffic`). Single-image RANSAC uses unified semantically-gated bounds (`min_total_in = 8, min_side_in = 2`, `u ∈ [0.32W, 0.68W]`, `v_hi = min(v_max, max(v_vp_init + 0.10H, v_road_apex + 0.02H))`) so standalone mountain frames reach the road deck, while applying a road-apex floor guard (`v_vp <= v_road_apex + 0.004H`) and fallback upper sky guard (`v_road_apex - 0.010H`) whenever the apex is unobstructed by traffic.
- **Conditioned `UniDepthV2` + Mid-Field `h_cam` + Consistency Safeguard:** Passes undistorted `Pinhole(K_inf)` / `BatchCamera` directly to `UniDepthV2.infer()` and undistorts `road_clean` identically. Computes gravity-aligned `h_cam` on `Z ∈ [10.0, 18.0] m` (fallback `[5.0, 18.0] m`), runs a **single** sliced 5-band BEV IPM lane-width measurement (rescaling linearly with `h_cam` instead of repeating `cv2.remap`), aligns `lambda_align` over `[9.0, 18.0] m`, checks `curv_dev` over `[12.0, 28.0] m`, snaps flat roads (`curv_dev < 0.07`) to exact `PlanarRoadGeometry`, and blends the `8–14 m` near-field planar tangent when vertical road curvature triggers spline mode.
- **Mandatory Geometric Invariants (`src/geometry.py` & `src/roi_exporter.py`):** Every saved JSON passes `assert_strict_iso_monotonicity` (`v(u, d_near) > v(u, d_far) > v_horizon(u)` across all 18 RFP cutoffs `4m..45m`) and every E2E test passes `assert_nearfield_planar_consistency` (`<= 8%` relative deviation from exact `PlanarRoadGeometry` at `9m`/`10m`).

---

## 3. Complete Model, Algorithm & Detected-Class Inventory

| Component / Model | Execution Hardware & Precision | Exact Signals / Classes Detected | Role Inside Module 1 | Persisted to Disk? |
|---|---|---|---|---|
| **RapidOCR (PP-OCRv4 ONNX)** | CPU (`onnxruntime`, 6 workers × 2 intra-op threads — zero CUDA DLL clash) | Burned-in text boxes & strings: `CP PLUS` brand signature, timestamp (`YYYY/MM/DD HH:MM:SS`), GPS (`N/S`, `E/W`), vehicle speed (`KM/H`) | Auto-select `cp_f86c` vs `unknown`, mask OSD bar in `ego_vehicle_mask`, supply 1 Hz speed for LK physics & moving intervals | **YES** (`<clip>_telemetry.csv`, `osd` block in JSON) |
| **OpenCV DIS Optical Flow (`PRESET_MEDIUM`)** | Multi-threaded CPU @ `960w` | Dense 2D pixel motion vectors `(du, dv)`, temporal flow persistence, lateral turn asymmetry | Segment opaque border-anchored bonnet/dashboard/wipers/A-pillars (ignoring transparent windshield reflections); pick straight-driving frames | **YES** (merged into `ego_vehicle_mask` RLE/polygons) |
| **Mask2Former-Swin-Large (`facebook/mask2former-swin-large-mapillary-vistas-semantic`)** | GPU FP16 (`ModelPool`, `B=4`, long-side `<= 1536 px`) | **65 generic Mapillary Vistas classes**, partitioned into 5 calibration masks:<br>• `ego_vehicle_mask`: `Ego Vehicle`, `Car Mount`, `Hood` + bottom-12% non-ground slivers<br>• `road_surface_mask`: `Road`, `Lane Marking`, `Service Lane`, `Crosswalk`<br>• `lane_marking_mask`: `Lane Marking`, `Crosswalk`<br>• `dynamic_traffic_mask`: `Car`, `Truck`, `Bus`, `Motorcycle`, `Bicycle`, `Vehicle`, `Caravan`, `Trailer`, `Person`, `Rider`, `Bicyclist`, `Motorcyclist`<br>• `obstacle_mask`: `dynamic_traffic_mask` ∪ `Barrier`, `Guard Rail`, `Curb`, `Wall`, `Fence`, `Pole`, `Sign`, `Sky`, `Vegetation` | **Calibration scaffolding ONLY:**<br>1. Keep moving traffic out of LK tracking (`dynamic_traffic_mask`) without masking static curbs<br>2. Exclude overhead viaducts/cliffs from VP line detection (`road_corridor_mask`)<br>3. Exclude vehicles/obstacles from `UniDepthV2` ground-plane fitting (`road_surface_mask`)<br>4. Supply painted lane pixels for BEV IRC `3.50 m` scale check (`lane_marking_mask`)<br>5. Detect heavy vehicle occlusion & single-image ego bonnet (`ego_vehicle_mask`) | **EPHEMERAL** (discarded after calibration; **only** final `ego_vehicle_mask` RLE/polygons is persisted — **NEVER** saved as NHAI asset/defect annotations!) |
| **GeoCalib (`simple_radial`)** | GPU FP32 (`ModelPool`, `B=8`, `<= 1024 px`) | Camera focal length `(fx, fy)`, radial barrel distortion `k1`, 3D gravity vector `g_c` → camera roll `φ` & pitch `θ` | Initialize intrinsics (anchored to `106°` HFoV prior for `cp_f86c`), `k1`, roll, and initial horizon `v_vp_geo` | **YES** (`intrinsics`, `k1`, `roll_deg`, `pitch_deg` in JSON) |
| **Canny + Probabilistic Hough + Weighted RANSAC** | CPU @ canonical `1280w` (undistorted) | Converging road-corridor lane & kerb edge segments | Refine vanishing point `(u_vp, v_vp)` with strict `2K ↔ 1080p` invariance | **YES** (`vanishing_point`, `horizon_polyline` in JSON) |
| **Chained Pyramidal Lucas-Kanade (`cv2.calcOpticalFlowPyrLK`)** | CPU (CLAHE + `4×6` stratified grid) | Frame-by-frame forward-backward-verified (`< 1.0 px`) road-asphalt feature trajectories over `0.40 s` | Primary physics-based metric `h_cam` solver (`dZ = V·dt`) in Video Mode | **YES** (`h_cam_m`, `lk_inliers`, `lk_h_cam_raw` in JSON) |
| **UniDepthV2 (`vitl14`, `resolution_level=9`)** | GPU FP16 (`ModelPool`, `B=2`, `<= 1024 px`, Pinhole `K_inf`-conditioned) | Dense metric 3D point cloud `(X, Y, Z)` in undistorted camera frame | Gravity-aligned road-surface `h_cam` (`10–18 m`) in Single-Image Mode & video fallback; vertical road curvature detection & hilly spline fitting | **EPHEMERAL** (dense 3D cloud discarded; only `h_cam_m` & `4m..45m` iso-distance polylines persisted) |
| **Hybrid Metric BEV (IPM) Lane-Width Meter** | CPU (`cv2.remap`, four overlapping `7 m` slices `[6..22] m`, fused top-hat + semantic lane mask) | Offset-agnostic adjacent lane-marking peak pairs bounding ego vehicle (`2.4–4.8 m`) | IRC:SP:84 `3.50 m` highway scale confirmation & video LK multi-cue sanity cross-check | **YES** (`lane_width_check_m`, `lane_width_conf` in JSON) |

---

## 4. Zero-Redundancy Audit & Downstream Reuse Contract (Modules 1 → 2 → 3 → 4)

### 4.1 Internal Zero-Redundancy Guarantees Within Module 1
1. **Persistent `ModelPool` Residency:** `GeoCalib` (~0.5 GB) + `Mask2Former-Swin-Large` (~2.0 GB FP16) + `UniDepthV2-vitl14` (~2.4 GB FP16) stay resident in VRAM across full directory runs (~4.9 GB weights, peak ~6.5–6.7 GB / 8 GB on RTX 4060) — zero per-clip or per-batch model reloads.
2. **Single `seg_rep` per Video Clip:** One 1-frame `Mask2Former` pass on `rep_frame_bgr` feeds Stage 2 (ego union + asphalt-bleed guard), Stage 3 (`road_corridor_mask` + `v_road_apex`), Stage 4 (BEV `lane_marking_mask`), and Stage 5 (`road_clean_rep`).
3. **Single `ud_rep` Reuse:** If a video falls back to `UniDepthV2` for `h_cam` *and* enters Stage 5 hilly mode, `rep_frame_bgr`'s `UniDepthOutput` is cached and reused directly with zero second forward pass.
4. **Single BEV IPM Warp per Image:** `image_calibrator.py` computes `measure_bev_lane_width_m` once at `h_eval` and scales linearly (`lw_eval * (h_cam_m / h_eval)`) instead of running a duplicate full-res `cv2.remap`.
5. **In-FFmpeg Cropped OCR:** Only the ~5% OSD strip is piped from NVDEC (`16×–20×` less memory bandwidth than full-frame decode).
6. **Dataset-Wide Batch Scalability (`src/cli.py`, `src/roi_exporter.py`):**
   - *Constant-RAM QA Gallery:* Downscales and base64-JPEG-encodes `orig_b64` / `comp_b64` immediately (`max_width=760`) and caps `qa_items <= 60` stratified samples in **both** `video` and `images` CLI modes (never holding multi-GB full-res BGR arrays across 150+ videos or 50k+ images).
   - *Subdirectory Collision Safety:* Records `relative_path` in every ROI JSON and automatically disambiguates output stems (`<parent_slug>__<stem>`) across nested highway stretch folders whenever duplicate filenames exist, keeping plain `<stem>` when unique.
   - *Fault Isolation:* Wraps every video clip and image chunk in `try ... except Exception`, logging corrupt media into `roi_manifest.json` (`failed_count`, `failed_items`) instead of aborting long batch sweeps.

### 4.2 Downstream Reuse Contract (How Modules 2, 3, and 4 MUST Consume Module 1)

| Downstream Module | Consumes Directly From Module 1 Outputs | MUST NEVER Re-Run |
|---|---|---|
| **Module 2 — Distance-Triggered Frame Extractor (`8 m` sampling / deduplication)** | Read `<clip>_telemetry.csv` (`timestamp_s`, `speed_kmh`, `lat`, `lon`, `is_moving`) to integrate $\Delta s = \int v(t)\,dt$ and trigger frame extraction every `8 m` inside `moving_intervals_s` (automatically skipping parked/toll-plaza standstill frames). **Inherit the parent clip's Pathway A `<clip>_calibration.json` `ego_vehicle_mask` and `iso_distance_polylines` directly for every extracted frame** (critical because single-frame `Mask2Former` confuses blue/white striped patrol hoods with `Lane Marking` + `Road`, whereas Pathway A's multi-frame edge-persistence + `|mean_vy|` mask captures striped hoods cleanly). | Do **NOT** re-run RapidOCR / video OSD scanning, FFmpeg 1 Hz telemetry decoding, single-frame `Mask2Former` bonnet masking on video-extracted frames, or camera calibration. |
| **Module 3 — CVAT Review & Auto-Annotation Pipeline** | Import `cvat_guides.xml` directly onto clean raw frames as locked/toggleable `_guide_9m .. _guide_45m` and `_ego_ignore_mask` layers. Filter auto-annotated NHAI asset/defect proposals (e.g., potholes, cracks, faded markings, signboards, streetlights, crash barriers, studs) by checking whether each detection's bottom-center `(u, v_bot)` lies strictly inside `ego_vehicle_mask == 0` and below `iso_distance_polylines[f"{class_cutoff_m}m"]`. | Do **NOT** re-run `GeoCalib`, `UniDepthV2`, or Mapillary `Mask2Former` to re-estimate distances or bonnet masks; do **NOT** treat Module 1's ephemeral Mapillary masks as NHAI IRC asset labels. |
| **Module 4 — NHAI Asset & Defect Detector Training / Inference** | Call `from src.roi_exporter import build_ignore_mask` with each image's persisted `<stem>_roi.json` (or parent clip's `<clip>_calibration.json`) and per-class `z_max_m` to obtain `ignore["mask"]` / `ignore["polygons"]` (`ego_vehicle_mask ∪ distant_road_band(iso(z_max_m) → horizon - 1.5%H)`), zeroing out background loss beyond RFP cutoffs during training and suppressing false-positive detections on ego bonnets / distant unannotated highway bands at inference. | Do **NOT** bake overlay lines onto training pixels (`data/` stays strictly clean/read-only), and do **NOT** re-calibrate static dashcam clips frame-by-frame during inference when clip calibration JSON already exists. |

---

## 5. Persisted Output Schema Reference

All outputs are written strictly under `addy/nhai_roi_pipeline/outputs/` (leaving `data/` read-only):

- `outputs/videos/<clip_stem>_telemetry.csv`: 1 Hz columns `frame_idx, timestamp_s, osd_timestamp, lat, lon, raw_speed_kmh, speed_kmh, is_moving, ocr_conf, raw_text`.
- `outputs/videos/<clip_stem>_calibration.json` & `outputs/images/<img_stem>_roi.json`: Standardized JSON containing `width`, `height`, `mode`, `camera_profile`, `calibration_method`, `confidence_score`, `flags`, `intrinsics`, `k1`, `roll_deg`, `pitch_deg`, `yaw_deg`, `vanishing_point`, `horizon_polyline`, `h_cam_m`, `v_bonnet`, `v_bonnet_norm`, `ego_vehicle_mask` (`rle`, `polygons`, `area_ratio`), `osd`, `iso_distance_polylines` (`4m` through `45m`), and `diagnostics`.
- `outputs/images/roi_manifest.json`: Consolidated index across a batch run.
- `outputs/overlays/<stem>_overlay.{png,svg}`: Transparent non-destructive guide overlays.
- `outputs/diagnostics/<stem>_preview.jpg` & `outputs/qa_report.html`: Composite side-by-side visual QA dashboard with 2K-vs-1080p consistency checks.
- `outputs/cvat_guides.xml`: CVAT for Images 1.1 XML guide import file.
