"""Module 2 (Pathway A): High-Speed Multi-Frame Video Metric ROI & Self-Calibration Pipeline.

Upgrades:
- Multi-threaded DIS optical flow (`PRESET_MEDIUM`, 5-8x faster than Farneback) + resolution-scaled
  border-anchored opaque `ego_vehicle_mask` & contiguous bottom-anchored `v_bonnet`.
- True batched GPU `GeoCalib` via persistent `ModelPool` + resolution-normalized RANSAC lane/kerb VP.
- Chained frame-by-frame pyramidal Lucas-Kanade physics solver (`t -> t+1 -> ... -> t+k`) with
  CLAHE + stratified 4x6 grid seeding for 80-200+ inliers even at 50+ km/h on smooth asphalt.
- Metric Bird's-Eye-View (IPM) IRC 3.50 m lane-width cross-check.
- GPU-vectorized gravity-aligned `UniDepthV2` fallback & non-planar hilly mode + strict iso monotonicity.
- Clean CPU/GPU stage split (`prepare_video_cpu_stage` / `finalize_video_gpu_stage`) for async prefetching.
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import PipelineConfig
from .ego_sam2 import segment_ego_hood_sam2
from .geometry import (
    CameraIntrinsics,
    PlanarRoadGeometry,
    assert_strict_iso_monotonicity,
    build_road_corridor_mask,
    compute_road_apex_v,
    encode_coco_rle,
    extract_gravity_aligned_road_stats_gpu,
    fit_horizon_anchored_iso_polylines,
    mask_to_polygons,
    measure_bev_lane_width_m,
    undistort_mask,
)
from .ocr_telemetry import VideoTelemetryResult, extract_video_telemetry
from .video_io import (
    VideoMetadata,
    probe_video,
    read_flow_pairs_with_full_first,
    read_frame_burst,
    read_frame_bursts_batch,
    read_frame_bursts_with_ts,
)
from .vision_models import (
    MapillarySegOutput,
    UniDepthOutput,
    run_geocalib_batch,
    run_mapillary_segmentation_batch,
    run_mapillary_segmentation_single,
    run_unidepth_batch,
)
from .vram_utils import trim_cuda_cache_if_high

logger = logging.getLogger(__name__)

_DIS_THREAD_LOCAL = threading.local()


def _get_dis_flow() -> Any:
    dis = getattr(_DIS_THREAD_LOCAL, "dis", None)
    if dis is None:
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        _DIS_THREAD_LOCAL.dis = dis
    return dis


@dataclass
class PreparedVideoCPUStage:
    """Output of CPU/NVDEC stages so clip i+1 can prefetch concurrently while GPU runs clip i."""

    video_path: Path
    meta: VideoMetadata
    telemetry: VideoTelemetryResult
    resolved_profile: str
    ego_flow_full: np.ndarray  # (H, W) uint8 border-anchored flow mask (before semantic guard / OSD union)
    hood_opaque_full: np.ndarray  # (H, W) uint8 high-gradient opaque striped/painted hood mask
    valid_flow_pairs: int
    flow_asym_samples: list[tuple[float, float]]  # (timestamp_s, lateral_flow_asymmetry)
    straight_frames: list[np.ndarray]
    rep_frame_bgr: np.ndarray
    cpu_time_s: float
    t_start: float
    sam2_work_frames: list[np.ndarray] | None = None
    sam2_med_vy: np.ndarray | None = None
    sam2_med_mag: np.ndarray | None = None
    sam2_bgr_med_strip: np.ndarray | None = None
    sam2_temporal_std: np.ndarray | None = None
    sam2_osd_work_mask: np.ndarray | None = None
    sam2_dark_pillars_full: np.ndarray | None = None


# ---------------------------------------------------------------------------
# Stage 2: Multi-Threaded DIS Optical Flow & Resolution-Scaled Ego Mask
# ---------------------------------------------------------------------------


def _sample_timestamps_in_intervals(
    intervals: list[tuple[float, float]],
    num_samples: int,
    duration_s: float,
) -> list[float]:
    clean_iv = [(max(0.2, s), min(duration_s - 0.5, e)) for s, e in intervals if e - s > 0.25]
    if not clean_iv:
        t_start = min(0.5, duration_s * 0.1)
        t_end = max(t_start + 0.1, duration_s - 0.6)
        return np.linspace(t_start, t_end, max(4, num_samples)).tolist()

    total_len = sum(e - s for s, e in clean_iv)
    targets = np.linspace(0.0, total_len, max(4, num_samples), endpoint=False) + (total_len / max(8, 2 * num_samples))
    out: list[float] = []
    for tgt in targets:
        acc = 0.0
        for s, e in clean_iv:
            seg = e - s
            if acc + seg >= tgt:
                out.append(float(s + (tgt - acc)))
                break
            acc += seg
    return out


def _compute_contiguous_v_bonnet(
    ego_no_osd: np.ndarray,
    osd_boxes_xyxy: list[list[int]] | None = None,
) -> int:
    """Find lowest unobstructed road row above a contiguous bottom-anchored bonnet.

    - In video mode (`osd_boxes_xyxy` provided), evaluates central columns `[0.35*W, 0.75*W]`
      outside the bottom-left OSD X-span so OSD text alone on hoodless clips (0000016, 0000028)
      yields `v_bonnet = H - 1`.
    - In single-image mode (`osd_boxes_xyxy is None`, called before OSD union in `image_calibrator.py`),
      scans `[0.35*W, 0.96*W]` so right-corner pickup/car bonnets (`g0010`, `g0012`) preserve
      their true `v_bonnet ~ 0.955`.
    """
    H, W = ego_no_osd.shape[:2]
    c1, c2 = int(round(0.35 * W)), int(round(0.65 * W))
    if osd_boxes_xyxy is None:
        r1, r2 = int(round(0.35 * W)), int(round(0.96 * W))
        sample_cols = list(range(r1, r2, max(1, (r2 - r1) // 60)))
    else:
        osd_x_ranges: list[tuple[int, int]] = []
        for ox1, oy1, ox2, oy2 in osd_boxes_xyxy:
            if oy2 >= int(round(0.85 * H)):
                osd_x_ranges.append(
                    (max(0, int(ox1) - int(round(0.01 * W))), min(W, int(ox2) + int(round(0.01 * W))))
                )
        cand_cols = list(range(int(round(0.35 * W)), int(round(0.75 * W)), max(1, int(round(0.40 * W)) // 40)))
        non_osd_cols = [c for c in cand_cols if not any(x1 <= c <= x2 for x1, x2 in osd_x_ranges)]
        sample_cols = non_osd_cols if len(non_osd_cols) >= 8 else list(range(c1, c2, max(1, (c2 - c1) // 32)))

    min_bonnet_px = max(8, int(round(0.015 * H)))
    max_bonnet_top = int(round(0.70 * H))

    bonnet_tops: list[int] = []
    for col in sample_cols:
        col_vals = ego_no_osd[:, col]
        # Must actually touch bottom border band (bottom 2%)
        if not np.any(col_vals[int(round(0.98 * H)) :] > 0):
            continue
        # Walk upward from bottom while ego mask is contiguous (tolerating tiny <= 4 px gaps)
        top_y = H - 1
        gap = 0
        for y in range(H - 1, max_bonnet_top - 1, -1):
            if col_vals[y] > 0:
                top_y = y
                gap = 0
            else:
                gap += 1
                if gap > max(4, int(round(0.005 * H))):
                    break
        if (H - 1 - top_y) >= min_bonnet_px:
            bonnet_tops.append(top_y)

    if len(bonnet_tops) >= 5:
        return int(round(float(np.median(bonnet_tops))))
    return H - 1


def _compute_dis_flow_pair(
    item: tuple[float, np.ndarray, np.ndarray],
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float] | None:
    t_s, bgr0, g1_in = item
    g0 = cv2.cvtColor(bgr0, cv2.COLOR_BGR2GRAY)
    g1 = cv2.cvtColor(g1_in, cv2.COLOR_BGR2GRAY) if g1_in.ndim == 3 else g1_in
    # Create a fresh stateless DIS instance per pair so multi-threaded execution is 100% deterministic
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setUseSpatialPropagation(True)
    flow = dis.calc(g0, g1, None)
    flow_vy = flow[:, :, 1].astype(np.float32)
    mag = np.hypot(flow[:, :, 0], flow_vy).astype(np.float32)

    work_h, work_w = g0.shape[:2]
    # Slice bottom-28% hood/road-reference strip (with 2-px overlap for exact 3x3 Sobel border)
    y0_hood = int(0.72 * work_h)
    y0_grad = max(0, y0_hood - 2)
    g0_strip_f32 = g0[y0_grad:, :].astype(np.float32)
    gx = cv2.Sobel(g0_strip_f32, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g0_strip_f32, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag_strip = np.hypot(gx, gy).astype(np.float32)
    bgr0_strip = bgr0[y0_hood:, :, :]

    lower_mag = float(np.percentile(mag[int(work_h * 0.55) : int(work_h * 0.88), :], 75))
    band_u = flow[int(work_h * 0.55) : int(work_h * 0.85), :, 0]
    half_w = work_w // 2
    left_u = float(np.median(band_u[:, :half_w]))
    right_u = float(np.median(band_u[:, half_w:]))
    asym = abs(left_u + right_u) / (abs(left_u) + abs(right_u) + 0.5)
    return t_s, bgr0_strip, g0, mag, flow_vy, grad_mag_strip, lower_mag, asym


def prepare_video_cpu_stage(
    video_path: Path | str,
    cfg: PipelineConfig,
    camera_profile: str = "auto",
    output_dir: Path | str | None = None,
    output_stem: str | None = None,
) -> PreparedVideoCPUStage:
    """Run all CPU/NVDEC work for a clip (1 Hz telemetry, DIS optical flow, straight-frame decode)."""
    t0 = time.perf_counter()
    vpath = Path(video_path)
    meta = probe_video(vpath)
    stem = output_stem or vpath.stem
    csv_out = (Path(output_dir) / f"{stem}_telemetry.csv") if output_dir else None

    # Stage 1: Fast in-FFmpeg NVDEC cropped 1 Hz telemetry
    telemetry = extract_video_telemetry(vpath, cfg, camera_profile=camera_profile, output_csv=csv_out, meta=meta)
    resolved_profile = telemetry.detected_camera_profile if camera_profile == "auto" else camera_profile

    # Stage 2: Parallel DIS optical flow at normalized working width (always 960w for resolution invariance!)
    vc = cfg.video_calibrator
    work_w = min(vc.flow_work_width, meta.width)
    work_h = max(64, int(round(meta.height * (work_w / float(meta.width)))))
    work_wh = (work_w, work_h)
    area_scale = (work_w * work_h) / (960.0 * 540.0)
    w_scale = work_w / 960.0

    max_pairs = min(vc.ego_mask_num_pairs, max(12, int(round(meta.duration_s * 1.2))))
    cand_times = _sample_timestamps_in_intervals(telemetry.moving_intervals_s, max_pairs, meta.duration_s)
    # Single-pass PyAV decode yields BOTH 960x540 DIS flow pairs AND full-res frame 0s for straight_frames!
    decoded_pairs = read_flow_pairs_with_full_first(vpath, cand_times, work_wh=work_wh, meta=meta)
    full_by_ts: dict[float, np.ndarray] = {t_s: fb0 for t_s, fb0, _, _ in decoded_pairs}
    flow_inputs: list[tuple[float, np.ndarray, np.ndarray]] = [
        (t_s, wb0, wg1) for t_s, _, wb0, wg1 in decoded_pairs
    ]
    fallback_frame_bgr = decoded_pairs[0][1] if decoded_pairs else None
    del decoded_pairs

    n_workers = min(4, max(1, (os.cpu_count() or 4) // 4), max(1, len(flow_inputs)))
    if n_workers > 1 and len(flow_inputs) >= 6:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            flow_results = list(pool.map(_compute_dis_flow_pair, flow_inputs))
    else:
        flow_results = [_compute_dis_flow_pair(bp) for bp in flow_inputs]
    del flow_inputs

    valid_bgrs: list[np.ndarray] = []
    valid_grays: list[np.ndarray] = []
    valid_mags: list[np.ndarray] = []
    valid_vys: list[np.ndarray] = []
    valid_grads: list[np.ndarray] = []
    straight_candidates: list[tuple[float, float]] = []

    static_thresh_px = vc.ego_static_flow_max_px * w_scale

    for res in flow_results:
        if res is None:
            continue
        t_s, bgr0, g0, mag, flow_vy, grad_mag, lower_mag, asym = res
        if lower_mag < 1.1 * w_scale:
            continue
        valid_bgrs.append(bgr0)
        valid_grays.append(g0)
        valid_mags.append(mag)
        valid_vys.append(flow_vy)
        valid_grads.append(grad_mag)
        straight_candidates.append((asym, t_s))

    valid_pairs = len(valid_grays)
    ego_work = np.zeros((work_h, work_w), dtype=np.uint8)
    hood_opaque_work = np.zeros((work_h, work_w), dtype=np.uint8)
    dark_pillars_work = np.zeros((work_h, work_w), dtype=np.uint8)
    sam2_med_vy: np.ndarray | None = None
    sam2_med_mag: np.ndarray | None = None
    sam2_bgr_med_strip: np.ndarray | None = None
    sam2_temporal_std: np.ndarray | None = None
    sam2_osd_work_mask: np.ndarray | None = None
    if valid_pairs >= 4:
        g_stack = np.stack(valid_grays, axis=0).astype(np.float32)
        m_stack = np.stack(valid_mags, axis=0)
        vy_stack = np.stack(valid_vys, axis=0)
        grad_stack = np.stack(valid_grads, axis=0)

        static_freq = np.mean(m_stack < static_thresh_px, axis=0)
        mean_flow = np.mean(m_stack, axis=0)
        med_mag = np.median(m_stack, axis=0)
        med_vy = np.median(vy_stack, axis=0)
        temporal_std = np.std(g_stack, axis=0)
        gray_mean = np.mean(g_stack, axis=0)

        # Slice ROI band [y0_hood:, :] before np.median sorts (never sort the top 72% sky pixels!)
        y0_hood = int(0.72 * work_h)
        y0_grad = max(0, y0_hood - 2)
        g_med_strip = np.median(g_stack[:, y0_grad:, :], axis=0)
        G_med_strip = np.hypot(
            cv2.Sobel(g_med_strip, cv2.CV_32F, 1, 0, ksize=3),
            cv2.Sobel(g_med_strip, cv2.CV_32F, 0, 1, ksize=3),
        )
        med_G_strip = np.median(grad_stack, axis=0)
        ep_med_strip = G_med_strip / (med_G_strip + 3.0)

        raw_static = (
            (static_freq >= max(0.78, vc.ego_persistence_thresh))
            & (mean_flow < static_thresh_px * 1.15)
            & (temporal_std < 18.0)
        )
        # Bottom-2.5% optical-flow temporal_std relaxation: catch glossy painted bonnet slivers
        # reflecting sky brightness changes (e.g., 0000016 blue hood corner) without color heuristics
        bot_edge_y = int(0.975 * work_h)
        glossy_bot = np.zeros_like(raw_static, dtype=bool)
        glossy_bot[bot_edge_y:, :] = (
            (static_freq[bot_edge_y:, :] >= 0.85)
            & (mean_flow[bot_edge_y:, :] < static_thresh_px)
            & (temporal_std[bot_edge_y:, :] < 42.0)
        )

        # Bottom-25% physics-based stationary edge-persistence + zero-median-vertical-flow rule for
        # striped/glossy RPV hoods (supports Delhi-Meerut striped hoods & 25%-tall Himachal hoods!)
        hood_band_y = int(0.75 * work_h)
        rel_hb = hood_band_y - y0_grad
        stat_edge = np.zeros_like(raw_static, dtype=bool)
        stat_edge[hood_band_y:, :] = (
            (ep_med_strip[rel_hb:, :] >= 0.68)
            & (G_med_strip[rel_hb:, :] >= 16.0)
            & (np.abs(med_vy[hood_band_y:, :]) < 0.55 * w_scale)
            & (med_mag[hood_band_y:, :] < 1.75 * w_scale)
        )
        # Local neighborhood flow check rejects semi-transparent windshield reflections over moving
        # asphalt (e.g. 0000025 above OSD) and isolated road lane markings flanked by moving asphalt;
        # outer sloping bottom-6% hood corners are handled separately by skirt_cand below.
        kw_nb = max(15, int(round(45 * w_scale)) | 1)
        kh_nb = max(5, int(round(9 * w_scale)) | 1)
        local_med_mag = cv2.blur(med_mag, (kw_nb, kh_nb))
        stat_edge &= local_med_mag < (1.85 * w_scale)

        # CIE Lab Road-Color Transparency Veto on bottom-28% strip (subsampled <= 28 moving frames):
        # Distinguish opaque painted/striped/cloth hoods (0000048 blue/white/orange, 0000025 red/orange)
        # from semi-transparent windshield reflections (0000025 center lane) and blurry raindrops over
        # gray road asphalt (0000028 bottom-right), which transmit the neutral road Lab color underneath.
        if len(valid_bgrs) > 28:
            sub_idxs = np.linspace(0, len(valid_bgrs) - 1, 28, dtype=int)
            bgr_sub = [valid_bgrs[int(k)] for k in sub_idxs]
        else:
            bgr_sub = valid_bgrs
        bgr_med_strip = np.median(np.stack(bgr_sub, axis=0), axis=0).astype(np.uint8)
        sam2_med_vy = med_vy
        sam2_med_mag = med_mag
        sam2_bgr_med_strip = bgr_med_strip
        sam2_temporal_std = temporal_std
        lab_strip = cv2.cvtColor(bgr_med_strip, cv2.COLOR_BGR2Lab).astype(np.float32)
        L_s, a_s, b_s = lab_strip[:, :, 0], lab_strip[:, :, 1], lab_strip[:, :, 2]

        ry1_s, ry2_s = 0, int(0.84 * work_h) - y0_hood
        rx1, rx2 = int(0.30 * work_w), int(0.70 * work_w)
        road_ref_mask = med_vy[y0_hood + ry1_s : y0_hood + ry2_s, rx1:rx2] > (1.2 * w_scale)
        if int(np.count_nonzero(road_ref_mask)) < 150:
            # Low-horizon mountain fallback (e.g. 0000028 v_vp ~ 0.75)
            ry1_s, ry2_s = int(0.76 * work_h) - y0_hood, int(0.90 * work_h) - y0_hood
            road_ref_mask = med_vy[y0_hood + ry1_s : y0_hood + ry2_s, rx1:rx2] > (0.35 * w_scale)
        if int(np.count_nonzero(road_ref_mask)) >= 30:
            L_road_med = float(np.median(L_s[ry1_s:ry2_s, rx1:rx2][road_ref_mask]))
            a_road_med = float(np.median(a_s[ry1_s:ry2_s, rx1:rx2][road_ref_mask]))
            b_road_med = float(np.median(b_s[ry1_s:ry2_s, rx1:rx2][road_ref_mask]))
        else:
            L_road_med = float(np.median(L_s[ry1_s:ry2_s, rx1:rx2]))
            a_road_med = float(np.median(a_s[ry1_s:ry2_s, rx1:rx2]))
            b_road_med = float(np.median(b_s[ry1_s:ry2_s, rx1:rx2]))

        chroma_diff_s = np.hypot(a_s - a_road_med, b_s - b_road_med)
        dL_road_s = L_s - L_road_med
        is_non_asphalt_s = (
            (chroma_diff_s >= 10.5)
            | (dL_road_s >= 24.0)
            | (L_s < min(55.0, L_road_med - 28.0))
        )
        is_road_colored_s = (chroma_diff_s < 10.0) & (dL_road_s < 22.0) & (L_s >= min(55.0, L_road_med - 28.0))
        non_asphalt_near_s = (
            cv2.dilate(
                is_non_asphalt_s.astype(np.uint8),
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
            )
            > 0
        )
        road_color_veto = np.zeros((work_h, work_w), dtype=bool)
        road_color_veto[y0_hood:, :] = is_road_colored_s & (~non_asphalt_near_s)

        # Build tight Stage-1 OSD mask: exclude OSD text pixels from seeding hoods or static blobs
        osd_work_mask = np.zeros((work_h, work_w), dtype=bool)
        osd_col_end = 0
        if telemetry.has_osd and telemetry.osd_boxes_xyxy:
            sx_osd = work_w / float(meta.width)
            sy_osd = work_h / float(meta.height)
            px_o = int(round(cfg.osd.mask_pad_x_norm * work_w)) + 2
            py_o = int(round(cfg.osd.mask_pad_y_norm * work_h)) + 2
            for ox1, oy1, ox2, oy2 in telemetry.osd_boxes_xyxy:
                wx1 = max(0, int(round(ox1 * sx_osd)) - px_o)
                wy1 = max(0, int(round(oy1 * sy_osd)) - py_o)
                wx2 = min(work_w, int(round(ox2 * sx_osd)) + px_o)
                wy2 = min(work_h, int(round(oy2 * sy_osd)) + py_o)
                osd_work_mask[wy1:wy2, wx1:wx2] = True
                if wy2 >= int(0.85 * work_h):
                    osd_col_end = max(osd_col_end, wx2)
            if osd_col_end > 0:
                osd_col_end = max(osd_col_end, int(round(0.54 * work_w)))
        sam2_osd_work_mask = osd_work_mask.copy()

        stat_edge_seed = stat_edge & (~osd_work_mask) & (~road_color_veto)
        raw_static[osd_work_mask] = False
        glossy_bot[osd_work_mask] = False
        glossy_bot[road_color_veto] = False
        raw_static_bot = raw_static & (~road_color_veto)

        border_px_y = max(3, int(round(vc.ego_border_band_norm * work_h)))
        max_bot_y = int(round((1.0 - vc.ego_max_bottom_fraction) * work_h))
        max_top_y = int(round(vc.ego_max_top_fraction * work_h))
        max_side_w = int(round(vc.ego_max_side_fraction * work_w))
        min_comp_area = max(35, int(round(80 * area_scale)))

        # First evaluate Pathway 2 bottom-touching dark/non-asphalt static structures so their non-OSD
        # right-side height can also inform the OSD envelope cap (e.g. 0000025 EMERGENCY cloth at y ~ 0.948).
        k_cl = max(5, int(round(9 * w_scale)) | 1)
        k_op = max(3, int(round(5 * w_scale)) | 1)

        bot_static_u8 = (raw_static_bot | glossy_bot).astype(np.uint8)
        bot_static_u8 = cv2.morphologyEx(
            bot_static_u8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_cl, k_cl))
        )
        bot_static_u8 = cv2.morphologyEx(
            bot_static_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_op, k_op))
        )
        num_bl, b_labels, b_stats, _ = cv2.connectedComponentsWithStats(bot_static_u8, connectivity=8)
        for cid in range(1, num_bl):
            area = int(b_stats[cid, cv2.CC_STAT_AREA])
            if area < min_comp_area:
                continue
            y = int(b_stats[cid, cv2.CC_STAT_TOP])
            w = int(b_stats[cid, cv2.CC_STAT_WIDTH])
            h = int(b_stats[cid, cv2.CC_STAT_HEIGHT])
            if (y + h) >= (work_h - border_px_y):
                comp_clipped = (b_labels == cid).copy()
                if y < max_bot_y and w > max_side_w:
                    comp_clipped[:max_bot_y, :] = False
                ego_work[comp_clipped] = 1

        # Pathway 1 (Bottom-anchored opaque/striped hood via locally bridged non-asphalt stat_edge_seed):
        kw_hood = max(21, int(round(55 * w_scale)) | 1)
        kh_hood = max(5, int(round(9 * w_scale)) | 1)
        hood_bridged = (
            cv2.morphologyEx(
                stat_edge_seed.astype(np.uint8),
                cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kw_hood, kh_hood)),
            )
            > 0
        )
        hood_bridged &= (med_mag < 2.25 * w_scale) & (np.abs(med_vy) < 0.65 * w_scale)
        hood_bridged[:max_bot_y, :] = False

        # Bridge across wider shaded white/blue paint stripes under/around OSD when flanked by
        # non-asphalt hood stripes (55x7 close on ~road_color_veto), while pure gray road under OSD stays False
        non_asphalt_osd = (
            cv2.morphologyEx(
                (~road_color_veto).astype(np.uint8),
                cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kw_hood, 7)),
            )
            > 0
        )
        osd_bridge = (
            osd_work_mask
            & non_asphalt_osd
            & (med_mag < 2.20 * w_scale)
            & (np.abs(med_vy) < 0.65 * w_scale)
        )
        osd_bridge[:max_bot_y, :] = False

        # Envelope Height Cap Above OSD: compute 10th-percentile top y of verified bottom-touching
        # non-OSD hood columns (x >= 0.54 * work_w), filling zero-flow paint downward below right-side
        # hood_bridged stripes first so striped hoods (0000048) register their true upper arch (y ~ 0.908)
        # while low cloth hoods (0000025 y ~ 0.948) cap OSD columns at y >= 0.936!
        y_min_over_osd = max_bot_y
        if osd_col_end > 0:
            non_osd_x0 = max(osd_col_end, int(round(0.54 * work_w)))
            right_hood_union = (ego_work > 0) | hood_bridged
            for cx_fill in range(non_osd_x0, work_w):
                ys_hb = np.flatnonzero(hood_bridged[:, cx_fill])
                if ys_hb.size >= 1:
                    yt_hb = max(max_bot_y, int(ys_hb[0]))
                    zf_col = (np.abs(med_vy[yt_hb:work_h, cx_fill]) < 0.70 * w_scale) & (
                        med_mag[yt_hb:work_h, cx_fill] < 2.30 * w_scale
                    )
                    right_hood_union[yt_hb:work_h, cx_fill] |= zf_col
            rh_u8 = right_hood_union.astype(np.uint8)
            n_rh, rh_lbl, rh_st, _ = cv2.connectedComponentsWithStats(rh_u8, connectivity=8)
            rh_bot = np.zeros_like(right_hood_union, dtype=bool)
            for rcid in range(1, n_rh):
                ry = int(rh_st[rcid, cv2.CC_STAT_TOP])
                rh = int(rh_st[rcid, cv2.CC_STAT_HEIGHT])
                if (ry + rh) >= (work_h - border_px_y) and int(rh_st[rcid, cv2.CC_STAT_AREA]) >= min_comp_area:
                    rh_bot |= rh_lbl == rcid
            right_tops: list[int] = []
            for cx_r in range(non_osd_x0, work_w):
                ys_r = np.flatnonzero(rh_bot[:, cx_r])
                if ys_r.size >= 1:
                    right_tops.append(max(max_bot_y, int(ys_r[0])))
            if len(right_tops) >= 5:
                y_top_non_osd = int(round(float(np.percentile(right_tops, 10))))
                y_min_over_osd = max(max_bot_y, y_top_non_osd - int(round(0.012 * work_h)))
            else:
                y_min_over_osd = work_h
            if y_min_over_osd > max_bot_y:
                osd_bridge[: min(work_h, y_min_over_osd), :osd_col_end] = False
                hood_bridged[: min(work_h, y_min_over_osd), :osd_col_end] = False

        hood_conn_u8 = (hood_bridged | osd_bridge).astype(np.uint8)
        hood_conn_u8 = cv2.morphologyEx(
            hood_conn_u8,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (max(9, int(round(21 * w_scale)) | 1), max(5, int(round(11 * w_scale)) | 1))
            ),
        )
        hood_conn_u8 &= (
            ((med_mag < 2.30 * w_scale) & (np.abs(med_vy) < 0.70 * w_scale)) | osd_bridge
        ).astype(np.uint8)
        hood_conn_u8[:max_bot_y, :] = 0

        min_seed_px = max(35, int(round(60 * area_scale)))
        n_hl, h_labels, h_stats, _ = cv2.connectedComponentsWithStats(hood_conn_u8, connectivity=8)
        for cid in range(1, n_hl):
            area = int(h_stats[cid, cv2.CC_STAT_AREA])
            if area < min_comp_area:
                continue
            x = int(h_stats[cid, cv2.CC_STAT_LEFT])
            y = int(h_stats[cid, cv2.CC_STAT_TOP])
            w = int(h_stats[cid, cv2.CC_STAT_WIDTH])
            h = int(h_stats[cid, cv2.CC_STAT_HEIGHT])
            # Strictly require bottom-border contact AND genuine non-OSD, non-asphalt hood edge seeds
            if (y + h) < (work_h - border_px_y):
                continue
            comp = h_labels == cid
            if int(np.count_nonzero(comp & stat_edge_seed)) < min_seed_px:
                continue

            # Extract column-wise upper envelope strictly from verified hood_bridged columns
            x_end = min(work_w, x + w)
            col_tops = np.full(x_end - x, -1, dtype=np.int32)
            for idx_c, col_x in enumerate(range(x, x_end)):
                ys_c = np.flatnonzero(comp[:, col_x] & hood_bridged[:, col_x])
                if ys_c.size >= 1:
                    col_tops[idx_c] = max(max_bot_y, int(ys_c[0]))
            valid_cols = np.flatnonzero(col_tops >= 0)
            if valid_cols.size >= 5:
                c_first, c_last = int(valid_cols[0]), int(valid_cols[-1])
                span_cols = np.arange(c_first, c_last + 1)
                env_interp = np.interp(span_cols, valid_cols, col_tops[valid_cols].astype(np.float32))
                win_med = max(5, int(round(9 * w_scale)) | 1)
                if env_interp.size >= win_med:
                    pad_m = win_med // 2
                    ep = np.pad(env_interp, pad_m, mode="edge")
                    env_interp = np.array(
                        [np.median(ep[k : k + win_med]) for k in range(env_interp.size)], dtype=np.float32
                    )

                # Smooth convex-arch upper envelope (lower convex hull in y-down image coords) across
                # verified hood shoulders, snapped strictly to zero-vertical-flow hood pixels so shaded
                # mid-hood paint bands (e.g. 0000048 x=0.45..0.70) fill cleanly without touching road!
                hull_pts: list[tuple[int, float]] = []
                for sx_i, sy_f in zip(span_cols.tolist(), env_interp.tolist()):
                    while len(hull_pts) >= 2:
                        x1_h, y1_h = hull_pts[-2]
                        x2_h, y2_h = hull_pts[-1]
                        # Cross product <= 0 pops interior U-shaped dips (larger y) to keep the upper visual arch (smaller y)
                        if (x2_h - x1_h) * (sy_f - y1_h) - (y2_h - y1_h) * (sx_i - x1_h) <= 0.0:
                            hull_pts.pop()
                        else:
                            break
                    hull_pts.append((int(sx_i), float(sy_f)))
                hx_arr = np.array([p[0] for p in hull_pts], dtype=np.float32)
                hy_arr = np.array([p[1] for p in hull_pts], dtype=np.float32)
                max_lift_px = float(max(4, int(round(0.035 * work_h))))
                env_hull = np.maximum(np.interp(span_cols, hx_arr, hy_arr), env_interp - max_lift_px)

                for local_i, rel_x in enumerate(span_cols):
                    col_x = x + int(rel_x)
                    y_raw_c = max(max_bot_y, int(round(float(env_interp[local_i]))))
                    y_cand_c = max(max_bot_y, int(round(float(env_hull[local_i]))))
                    if osd_col_end > 0 and col_x < osd_col_end:
                        y_raw_c = max(y_raw_c, y_min_over_osd)
                        y_cand_c = max(y_cand_c, y_min_over_osd)
                    # Walk down from convex-arch candidate to first true zero-flow hood pixel
                    y_top_c = y_raw_c
                    if y_cand_c < y_raw_c and y_cand_c < work_h:
                        zf_arch = (np.abs(med_vy[y_cand_c:y_raw_c, col_x]) < 0.55 * w_scale) & (
                            med_mag[y_cand_c:y_raw_c, col_x] < 1.85 * w_scale
                        )
                        zf_hits = np.flatnonzero(zf_arch)
                        if zf_hits.size >= 1:
                            y_top_c = y_cand_c + int(zf_hits[0])
                    if y_top_c >= work_h:
                        continue
                    fill_ok = (
                        (
                            (np.abs(med_vy[y_top_c:work_h, col_x]) < 0.70 * w_scale)
                            & (med_mag[y_top_c:work_h, col_x] < 2.30 * w_scale)
                        )
                        | osd_bridge[y_top_c:work_h, col_x]
                    )
                    hood_opaque_work[y_top_c:work_h, col_x] |= fill_ok.astype(np.uint8)
                    ego_work[y_top_c:work_h, col_x] |= fill_ok.astype(np.uint8)

                # Extend outer bottom-6% sloping hood corners (e.g. rightmost blue stripe x=0.88..0.93)
                # strictly through contiguous low-flow NON-ASPHALT pixels below y >= 0.94 * work_h
                skirt_y = max(max_bot_y, int(round(0.94 * work_h)))
                skirt_cand = np.zeros((work_h, work_w), dtype=np.uint8)
                skirt_cand[skirt_y:, :] = (
                    (np.abs(med_vy[skirt_y:, :]) < 0.55 * w_scale)
                    & (med_mag[skirt_y:, :] < 2.25 * w_scale)
                    & (~road_color_veto[skirt_y:, :])
                ).astype(np.uint8)
                skirt_seed = hood_opaque_work > 0
                n_sk, sk_lbl, _, _ = cv2.connectedComponentsWithStats(
                    ((skirt_cand > 0) | skirt_seed).astype(np.uint8), connectivity=8
                )
                for sid in range(1, n_sk):
                    scomp = sk_lbl == sid
                    if np.any(scomp & skirt_seed):
                        add_skirt = scomp & (skirt_cand > 0)
                        hood_opaque_work[add_skirt] = 1
                        ego_work[add_skirt] = 1

        # Pathway 2b (Strict full-height dark opaque windshield A-pillars & centered top mirror mounts ONLY):
        side_top_u8 = raw_static.astype(np.uint8)
        side_top_u8 = cv2.morphologyEx(
            side_top_u8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_cl, k_cl))
        )
        side_top_u8 = cv2.morphologyEx(
            side_top_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_op, k_op))
        )
        min_pillar_h = max(48, int(round(0.40 * work_h)))
        num_sl, s_labels, s_stats, _ = cv2.connectedComponentsWithStats(side_top_u8, connectivity=8)
        for cid in range(1, num_sl):
            area = int(s_stats[cid, cv2.CC_STAT_AREA])
            if area < max(120, min_comp_area):
                continue
            x = int(s_stats[cid, cv2.CC_STAT_LEFT])
            y = int(s_stats[cid, cv2.CC_STAT_TOP])
            w = int(s_stats[cid, cv2.CC_STAT_WIDTH])
            h = int(s_stats[cid, cv2.CC_STAT_HEIGHT])

            touches_left = x <= 2
            touches_right = (x + w) >= (work_w - 2)
            touches_top = y <= 2
            comp = s_labels == cid
            if (
                (touches_left or touches_right)
                and y <= int(round(0.25 * work_h))
                and w <= max_side_w
                and h >= min_pillar_h
                and float(np.mean(gray_mean[comp])) < 80.0
            ):
                ego_work[comp] = 1
                dark_pillars_work[comp] = 1
            elif (
                touches_top
                and (y + h) <= max_top_y
                and x >= int(round(0.30 * work_w))
                and (x + w) <= int(round(0.70 * work_w))
                and h >= int(round(0.035 * work_h))
                and float(np.mean(gray_mean[comp])) < 75.0
            ):
                ego_work[comp] = 1
                dark_pillars_work[comp] = 1

    ego_flow_full = (cv2.resize(ego_work, (meta.width, meta.height), interpolation=cv2.INTER_LINEAR) > 0).astype(np.uint8)
    hood_opaque_full = (
        cv2.resize(hood_opaque_work, (meta.width, meta.height), interpolation=cv2.INTER_NEAREST) > 0
    ).astype(np.uint8)
    dark_pillars_full = (
        cv2.resize(dark_pillars_work, (meta.width, meta.height), interpolation=cv2.INTER_NEAREST) > 0
    ).astype(np.uint8)

    straight_only = [t for asym, t in straight_candidates if asym <= vc.straight_flow_asymmetry_max]
    if len(straight_only) < 6:
        straight_candidates.sort(key=lambda item: item[0])
        straight_only = [t for _, t in straight_candidates[: max(8, vc.geocalib_num_frames)]]
    if not straight_only:
        straight_only = cand_times[: max(6, min(len(cand_times), vc.geocalib_num_frames))]

    if len(straight_only) > vc.geocalib_num_frames:
        idxs = np.linspace(0, len(straight_only) - 1, vc.geocalib_num_frames, dtype=int)
        straight_times = [straight_only[i] for i in idxs]
    else:
        straight_times = straight_only

    straight_frames = [full_by_ts[t] for t in straight_times if t in full_by_ts]
    if len(straight_frames) < len(straight_times):
        missing_ts = [t for t in straight_times if t not in full_by_ts]
        extra_bursts = read_frame_bursts_batch(vpath, missing_ts, num_frames=1, resize_wh=None, meta=meta)
        straight_frames.extend([b[0] for _, b in extra_bursts if b])
    full_by_ts.clear()
    if not straight_frames:
        rep_t = min(2.0, meta.duration_s * 0.5)
        rep_b = read_frame_burst(vpath, rep_t, num_frames=1, resize_wh=None, meta=meta)
        if rep_b:
            straight_frames = [rep_b[0]]
        elif fallback_frame_bgr is not None:
            straight_frames = [fallback_frame_bgr]
        else:
            raise RuntimeError(f"Could not decode frames from {vpath}")

    rep_frame_bgr = straight_frames[len(straight_frames) // 2]
    sam2_work_frames: list[np.ndarray] | None = None
    if valid_pairs >= 4:
        sel_idx = [0, len(straight_frames) // 2, len(straight_frames) - 1] if len(straight_frames) >= 3 else list(range(len(straight_frames)))
        sam2_work_frames = [
            cv2.resize(straight_frames[k], (work_w, work_h), interpolation=cv2.INTER_AREA)
            for k in sel_idx
        ]
    return PreparedVideoCPUStage(
        video_path=vpath,
        meta=meta,
        telemetry=telemetry,
        resolved_profile=resolved_profile,
        ego_flow_full=ego_flow_full,
        hood_opaque_full=hood_opaque_full,
        valid_flow_pairs=valid_pairs,
        flow_asym_samples=[(t_s, asym) for asym, t_s in straight_candidates],
        straight_frames=straight_frames,
        rep_frame_bgr=rep_frame_bgr,
        cpu_time_s=round(time.perf_counter() - t0, 2),
        t_start=t0,
        sam2_work_frames=sam2_work_frames,
        sam2_med_vy=sam2_med_vy,
        sam2_med_mag=sam2_med_mag,
        sam2_bgr_med_strip=sam2_bgr_med_strip,
        sam2_temporal_std=sam2_temporal_std,
        sam2_osd_work_mask=sam2_osd_work_mask,
        sam2_dark_pillars_full=dark_pillars_full,
    )


# ---------------------------------------------------------------------------
# Stage 3: Resolution-Invariant RANSAC Lane & Kerb Vanishing Point Refinement
# ---------------------------------------------------------------------------


def _detect_road_lines_undistorted(
    frame_bgr: np.ndarray,
    K: CameraIntrinsics,
    ego_mask: np.ndarray,
    v_vp_init: float,
    v_bonnet: int,
    road_corridor_mask: np.ndarray | None = None,
    v_road_apex: float | None = None,
) -> list[tuple[float, float, float, float, float]]:
    """Detect lane/kerb line segments at a canonical 1280px width for strict 2K <-> 1080p invariance."""
    H, W = frame_bgr.shape[:2]
    # Normalize BOTH 2K (2560) and 1080p (1920) to canonical width 1280 so Canny/Hough behavior is identical!
    target_w = 1280
    scale = target_w / float(W)
    sw = target_w
    sh = max(64, int(round(H * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    small = cv2.resize(frame_bgr, (sw, sh), interpolation=interp) if sw != W else frame_bgr
    ego_s = cv2.resize(ego_mask, (sw, sh), interpolation=cv2.INTER_NEAREST) if sw != W else ego_mask
    corridor_s = (
        (cv2.resize(road_corridor_mask, (sw, sh), interpolation=cv2.INTER_NEAREST) if sw != W else road_corridor_mask)
        if road_corridor_mask is not None
        else None
    )

    K_s = K.scaled_to(sw, sh)
    if abs(K_s.k1) > 1e-5:
        dist = np.array([K_s.k1, 0.0, 0.0, 0.0], dtype=np.float64)
        small = cv2.undistort(small, K_s.as_matrix(), dist)
        ego_s = cv2.undistort(ego_s, K_s.as_matrix(), dist)
        if corridor_s is not None:
            corridor_s = cv2.undistort(corridor_s, K_s.as_matrix(), dist)

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 45, 140)

    # Semantically gated by road_corridor_mask (which excludes overhead viaducts, buildings, and cliffs)
    if corridor_s is not None and v_road_apex is not None:
        y_top_raw = min(v_vp_init + 0.01 * H, v_road_apex - 0.015 * H)
    else:
        y_top_raw = v_vp_init + 0.015 * H
    y_top = int(np.clip(y_top_raw * scale, 0, sh - 1))
    y_bot = int(np.clip(v_bonnet * scale, y_top + 12, sh))
    roi_mask = np.zeros_like(edges)
    roi_mask[y_top:y_bot, :] = 255
    roi_mask[ego_s > 0] = 0
    if corridor_s is not None:
        roi_mask[corridor_s == 0] = 0
    edges = cv2.bitwise_and(edges, roi_mask)

    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=30,
        minLineLength=max(20, int(round(0.025 * sw))),
        maxLineGap=max(10, int(round(0.016 * sw))),
    )
    if lines is None:
        return []

    out: list[tuple[float, float, float, float, float]] = []
    inv_s = 1.0 / scale
    for seg in np.asarray(lines).reshape(-1, 4):
        x1, y1, x2, y2 = float(seg[0]), float(seg[1]), float(seg[2]), float(seg[3])
        dx = x2 - x1
        dy = y2 - y1
        length = math.hypot(dx, dy)
        if length < 18.0:
            continue
        angle_deg = abs(math.degrees(math.atan2(dy, dx)))
        if angle_deg < 11.0 or angle_deg > 76.0:
            continue
        out.append((x1 * inv_s, y1 * inv_s, x2 * inv_s, y2 * inv_s, length * inv_s))
    return out


def refine_vanishing_point_ransac(
    frames_bgr: list[np.ndarray],
    K: CameraIntrinsics,
    ego_mask: np.ndarray,
    u_vp_init: float,
    v_vp_init: float,
    v_bonnet: int,
    cfg: PipelineConfig,
    road_corridor_mask: np.ndarray | None = None,
    mode: str = "video",
    v_road_apex: float | None = None,
    apex_blocked_by_traffic: bool = False,
) -> tuple[float, float, int]:
    """Refine (u_vp, v_vp) via weighted RANSAC intersection of semantically gated lane/kerb lines."""
    H, W = K.height, K.width
    all_lines: list[tuple[float, float, float, float, float]] = []
    step = max(1, len(frames_bgr) // 12)
    for f in frames_bgr[::step]:
        all_lines.extend(
            _detect_road_lines_undistorted(
                f,
                K,
                ego_mask,
                v_vp_init,
                v_bonnet,
                road_corridor_mask=road_corridor_mask,
                v_road_apex=v_road_apex,
            )
        )

    is_single = mode == "single_image"
    min_total_in = 12 if is_single else 10
    min_side_in = 2 if is_single else 3

    def _apply_single_apex_guards(
        u_val: float, v_val: float, used_ransac: bool, n_in_cur: int = 0
    ) -> tuple[float, float]:
        if not (is_single and v_road_apex is not None):
            return u_val, v_val
        # True geometric invariant: if single-frame RANSAC intersects curved foreground kerbs/rumble strips
        # well below BOTH GeoCalib's horizon AND the visible far-road apex (e.g. g0010 U-turn flare: +0.028*H
        # below GeoCalib and +0.052*H below road apex with <20 inliers), reject back to GeoCalib's horizon!
        flare_tol = 0.022 * H if n_in_cur >= 20 else 0.014 * H
        if used_ransac and v_val > max(v_vp_init + flare_tol, v_road_apex + flare_tol):
            u_val, v_val = u_vp_init, v_vp_init
            used_ransac = False
        # Floor guard MUST stay active even when apex_blocked_by_traffic is True (true VP lies above vehicle tyres!)
        floor_tol = 0.018 * H if (used_ransac and n_in_cur >= 20) else 0.008 * H
        floor_v = max(v_vp_init + 0.006 * H, v_road_apex + floor_tol)
        v_val = min(v_val, floor_v)
        # Upper tree/sky guard ONLY when NOT blocked by traffic and RANSAC fell back
        if (not apex_blocked_by_traffic) and (not used_ransac) and v_val < (v_road_apex - 0.018 * H):
            v_val = v_road_apex - 0.010 * H
        return u_val, float(np.clip(v_val, cfg.geometry.v_vp_norm_min * H, cfg.geometry.v_vp_norm_max * H))

    if len(all_lines) < min_total_in:
        u_out, v_out = _apply_single_apex_guards(u_vp_init, v_vp_init, used_ransac=False)
        return u_out, v_out, 0

    # Deterministic canonical line ordering so 1-px mask shifts do not permute fixed-seed RANSAC trials
    all_lines.sort(key=lambda seg: (round(seg[1], 1), round(seg[0], 1), round(seg[3], 1), round(seg[2], 1)))
    arr = np.asarray(all_lines, dtype=np.float64)
    x1, y1, x2, y2, lengths = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4]
    mx = 0.5 * (x1 + x2)
    my = 0.5 * (y1 + y2)
    dx = x2 - x1
    dy = y2 - y1
    norm = np.hypot(dx, dy) + 1e-8
    ux = dx / norm
    uy = dy / norm
    a = -uy
    b = ux
    c = -(a * mx + b * my)

    slopes = dy / np.where(np.abs(dx) < 1e-6, 1e-6, dx)
    left_idx = np.flatnonzero(slopes < -0.18)
    right_idx = np.flatnonzero(slopes > 0.18)
    if left_idx.size < min_side_in or right_idx.size < min_side_in:
        u_out, v_out = _apply_single_apex_guards(u_vp_init, v_vp_init, used_ransac=False)
        return u_out, v_out, 0

    v_min = cfg.geometry.v_vp_norm_min * H
    v_max = cfg.geometry.v_vp_norm_max * H
    if is_single:
        # Unified semantically-gated bounds: allows standalone mountain frames (e.g. Ramban) to reach bridge deck
        u_min = max(cfg.geometry.u_vp_norm_min * W, 0.32 * W)
        u_max = min(cfg.geometry.u_vp_norm_max * W, 0.68 * W)
        v_lo = max(v_min, v_vp_init - 0.06 * H)
        v_hi_base = v_vp_init + 0.10 * H
        if v_road_apex is not None:
            v_hi_base = max(v_hi_base, v_road_apex + 0.02 * H)
        v_hi = min(v_max, v_hi_base)
    else:
        # Video mode with semantic road_corridor_mask: allow steeper mountain bridge horizons up to v_max
        u_min = max(cfg.geometry.u_vp_norm_min * W, 0.34 * W)
        u_max = min(cfg.geometry.u_vp_norm_max * W, 0.66 * W)
        v_lo = max(v_min, v_vp_init - 0.07 * H)
        v_hi_base = v_vp_init + 0.16 * H
        if v_road_apex is not None:
            v_hi_base = max(v_hi_base, v_road_apex + 0.02 * H)
        v_hi = min(v_max, v_hi_base)

    rng = np.random.default_rng(12345)
    n_trials = min(450, left_idx.size * right_idx.size)
    best_score = -1.0
    best_vp = (u_vp_init, v_vp_init)
    best_inliers = np.zeros(len(all_lines), dtype=bool)
    ang_thresh_sin = math.sin(math.radians(2.8))

    for _ in range(n_trials):
        i = int(left_idx[rng.integers(0, left_idx.size)])
        j = int(right_idx[rng.integers(0, right_idx.size)])
        det = a[i] * b[j] - a[j] * b[i]
        if abs(det) < 0.15:
            continue
        vx = (b[i] * c[j] - b[j] * c[i]) / det
        vy = (c[i] * a[j] - c[j] * a[i]) / det
        if not (u_min <= vx <= u_max and v_lo <= vy <= v_hi):
            continue

        rx = vx - mx
        ry = vy - my
        r_norm = np.hypot(rx, ry) + 1e-8
        sin_err = np.abs(ux * ry - uy * rx) / r_norm
        inliers = sin_err < ang_thresh_sin
        n_l = int(np.count_nonzero(inliers[left_idx]))
        n_r = int(np.count_nonzero(inliers[right_idx]))
        if n_l < min_side_in or n_r < min_side_in:
            continue
        score = float(np.sum(lengths[inliers])) * (1.0 + 0.25 * min(n_l, n_r) / max(n_l, n_r))
        if score > best_score:
            best_score = score
            best_vp = (float(vx), float(vy))
            best_inliers = inliers

    n_in = int(np.count_nonzero(best_inliers))
    if n_in < min_total_in:
        u_out, v_out = _apply_single_apex_guards(u_vp_init, v_vp_init, used_ransac=False)
        return u_out, v_out, n_in

    w_in = lengths[best_inliers]
    A = np.column_stack([a[best_inliers], b[best_inliers]])
    rhs = -c[best_inliers]
    W_sqrt = np.sqrt(w_in)[:, None]
    sol, _, _, _ = np.linalg.lstsq(A * W_sqrt, rhs * W_sqrt[:, 0], rcond=None)
    u_ref, v_ref = float(sol[0]), float(sol[1])
    if not (u_min <= u_ref <= u_max and v_lo <= v_ref <= v_hi):
        u_ref, v_ref = best_vp[0], best_vp[1]

    u_ref, v_ref = _apply_single_apex_guards(u_ref, v_ref, used_ransac=True, n_in_cur=n_in)
    return u_ref, v_ref, n_in


# ---------------------------------------------------------------------------
# Stage 4: Chained Frame-by-Frame Pyramidal Lucas-Kanade Physics h_cam Solver
# ---------------------------------------------------------------------------


def _seed_stratified_road_features(
    gray_clahe: np.ndarray,
    trap_mask: np.ndarray,
    v_top: int,
    v_bot: int,
    u_left: int,
    u_right: int,
    grid_rows: int = 4,
    grid_cols: int = 6,
    max_per_cell: int = 16,
) -> np.ndarray:
    """Seed high-recall 2D asphalt & dash-cap features while rejecting 1D continuous longitudinal stripes.

    Requires transverse vertical Sobel support (`|gy| >= 0.45 * |gx|` and `|gy| >= 6.0`) so pure
    1D longitudinal solid white lane lines on fresh black expressway asphalt cannot suffer LK aperture drift.
    """
    H_g, W = gray_clahe.shape[:2]
    min_dist = max(6, int(round(0.0045 * W)))
    v_top_c = max(0, min(int(v_top), H_g - 1))
    v_bot_c = max(v_top_c + 1, min(int(v_bot), H_g))
    u_left_c = max(0, min(int(u_left), W - 1))
    u_right_c = max(u_left_c + 1, min(int(u_right), W))

    roi_g = gray_clahe[v_top_c:v_bot_c, u_left_c:u_right_c]
    abs_gx = np.abs(cv2.Sobel(roi_g, cv2.CV_32F, 1, 0, ksize=3))
    abs_gy = np.abs(cv2.Sobel(roi_g, cv2.CV_32F, 0, 1, ksize=3))
    eig = cv2.cornerEigenValsAndVecs(roi_g, blockSize=9, ksize=3)
    l1, l2 = eig[:, :, 0], eig[:, :, 1]
    l_min = np.minimum(l1, l2)
    l_max = np.maximum(l1, l2)
    isotropy_ok = l_min >= (0.045 * np.maximum(l_max, 1e-7))
    roi_trap = trap_mask[v_top_c:v_bot_c, u_left_c:u_right_c] > 0

    trans_ok = roi_trap & (abs_gy >= 0.45 * abs_gx) & (abs_gy >= 6.0) & isotropy_ok
    if int(np.count_nonzero(trans_ok)) < 160:
        trans_ok = roi_trap & (abs_gy >= 0.35 * abs_gx) & (abs_gy >= 4.0) & (l_min >= 0.025 * np.maximum(l_max, 1e-7))

    gated_mask = np.zeros_like(trap_mask, dtype=np.uint8)
    gated_mask[v_top_c:v_bot_c, u_left_c:u_right_c] = np.where(trans_ok, 255, 0).astype(np.uint8)

    y_edges = np.linspace(v_top_c, v_bot_c, grid_rows + 1, dtype=int)
    x_edges = np.linspace(u_left_c, u_right_c, grid_cols + 1, dtype=int)

    all_pts: list[np.ndarray] = []
    for r in range(grid_rows):
        y1, y2 = int(y_edges[r]), int(y_edges[r + 1])
        if y2 - y1 < 8:
            continue
        for c in range(grid_cols):
            x1, x2 = int(x_edges[c]), int(x_edges[c + 1])
            if x2 - x1 < 8:
                continue
            if np.count_nonzero(trap_mask[y1:y2, x1:x2]) < 60:
                continue
            cell_mask = gated_mask[y1:y2, x1:x2]
            if np.count_nonzero(cell_mask) < 4:
                continue
            pts = cv2.goodFeaturesToTrack(
                gray_clahe[y1:y2, x1:x2],
                maxCorners=max_per_cell,
                qualityLevel=0.005,
                minDistance=min_dist,
                mask=cell_mask,
                blockSize=5,
                useHarrisDetector=False,
            )
            if pts is not None and len(pts) > 0:
                pts[:, 0, 0] += x1
                pts[:, 0, 1] += y1
                all_pts.append(pts.astype(np.float32))

    if not all_pts:
        return np.empty((0, 1, 2), dtype=np.float32)
    return np.concatenate(all_pts, axis=0)


def _estimate_local_nearfield_vp(
    frames_pair: list[np.ndarray],
    K: CameraIntrinsics,
    ego_guard_mask: np.ndarray,
    road_corridor_mask: np.ndarray,
    u_vp_global: float,
    v_vp_global: float,
    v_bonnet: int,
) -> float:
    """Estimate local near-field (v >= v_vp + 0.06*H) lane VP so distant ramps do not bias LK dz_u."""
    H, W = K.height, K.width
    lines: list[tuple[float, float, float, float, float]] = []
    v_near_start = v_vp_global + 0.045 * H
    for f in frames_pair:
        lines.extend(
            _detect_road_lines_undistorted(
                f, K, ego_guard_mask, v_near_start, v_bonnet, road_corridor_mask=road_corridor_mask
            )
        )
    if len(lines) < 8:
        return v_vp_global

    lines.sort(key=lambda seg: (round(seg[1], 1), round(seg[0], 1), round(seg[3], 1), round(seg[2], 1)))
    arr = np.asarray(lines, dtype=np.float64)
    x1, y1, x2, y2, lengths = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4]
    mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    dx, dy = x2 - x1, y2 - y1
    norm = np.hypot(dx, dy) + 1e-8
    ux, uy = dx / norm, dy / norm
    a, b = -uy, ux
    c = -(a * mx + b * my)

    slopes = dy / np.where(np.abs(dx) < 1e-6, 1e-6, dx)
    l_idx = np.flatnonzero(slopes < -0.18)
    r_idx = np.flatnonzero(slopes > 0.18)
    if l_idx.size < 2 or r_idx.size < 2:
        return v_vp_global

    u_lo, u_hi = u_vp_global - 0.06 * W, u_vp_global + 0.06 * W
    v_lo, v_hi = v_vp_global - 0.02 * H, v_vp_global + 0.035 * H
    ang_sin = math.sin(math.radians(2.8))
    rng = np.random.default_rng(777)
    n_trials = min(200, l_idx.size * r_idx.size)
    best_score = -1.0
    best_in = np.zeros(len(lines), dtype=bool)
    best_v = v_vp_global

    for _ in range(n_trials):
        i = int(l_idx[rng.integers(0, l_idx.size)])
        j = int(r_idx[rng.integers(0, r_idx.size)])
        det = a[i] * b[j] - a[j] * b[i]
        if abs(det) < 0.15:
            continue
        vx = (b[i] * c[j] - b[j] * c[i]) / det
        vy = (c[i] * a[j] - c[j] * a[i]) / det
        if not (u_lo <= vx <= u_hi and v_lo <= vy <= v_hi):
            continue
        rx, ry = vx - mx, vy - my
        sin_err = np.abs(ux * ry - uy * rx) / (np.hypot(rx, ry) + 1e-8)
        inl = sin_err < ang_sin
        if int(np.count_nonzero(inl[l_idx])) < 2 or int(np.count_nonzero(inl[r_idx])) < 2:
            continue
        sc = float(np.sum(lengths[inl]))
        if sc > best_score:
            best_score = sc
            best_in = inl
            best_v = float(vy)

    if int(np.count_nonzero(best_in)) < 8:
        return v_vp_global

    w_in = np.sqrt(lengths[best_in])[:, None]
    sol, _, _, _ = np.linalg.lstsq(np.column_stack([a[best_in], b[best_in]]) * w_in, -c[best_in] * w_in[:, 0], rcond=None)
    v_loc = float(sol[1]) if (v_lo <= float(sol[1]) <= v_hi) else best_v
    return float(0.70 * v_loc + 0.30 * v_vp_global)


def _estimate_horizon_pitch_shift(
    grays: list[np.ndarray],
    v_vp_win: float,
    ego_guard_mask: np.ndarray,
    dyn_start_dil: np.ndarray,
    dyn_end_dil: np.ndarray,
    lk_params: dict[str, Any],
    y_offset: int = 0,
    full_H: int = 0,
) -> float:
    """Measure inter-frame vertical camera pitch bounce dv_pitch on static far-field points near horizon."""
    H_sl, W = grays[0].shape[:2]
    H_ref = full_H if full_H > 0 else H_sl
    v_vp_loc = v_vp_win - float(y_offset)
    y1 = max(2, int(round(v_vp_loc - 0.07 * H_ref)))
    y2 = min(H_sl - 2, int(round(v_vp_loc + 0.07 * H_ref)))
    if y2 - y1 < 16:
        return 0.0

    ego_sl = ego_guard_mask[y_offset : y_offset + H_sl, :]
    dyn_s_sl = dyn_start_dil[y_offset : y_offset + H_sl, :]
    dyn_e_sl = dyn_end_dil[y_offset : y_offset + H_sl, :]

    far_mask = np.zeros((H_sl, W), dtype=np.uint8)
    far_mask[y1:y2, int(0.05 * W) : int(0.95 * W)] = 255
    far_mask[ego_sl > 0] = 0
    far_mask[dyn_s_sl > 0] = 0
    if np.count_nonzero(far_mask) < 300:
        return 0.0

    pts0 = cv2.goodFeaturesToTrack(
        grays[0],
        maxCorners=60,
        qualityLevel=0.01,
        minDistance=max(8, int(round(0.008 * W))),
        mask=far_mask,
        blockSize=5,
    )
    if pts0 is None or len(pts0) < 8:
        return 0.0

    pts_curr = pts0.astype(np.float32)
    alive = np.ones(len(pts_curr), dtype=bool)
    n_steps = len(grays) - 1
    for k in range(n_steps):
        ia = np.flatnonzero(alive)
        if ia.size < 8:
            return 0.0
        pn, st_f, _ = cv2.calcOpticalFlowPyrLK(grays[k], grays[k + 1], pts_curr[ia], None, **lk_params)
        if pn is None:
            return 0.0
        pb, st_b, _ = cv2.calcOpticalFlowPyrLK(grays[k + 1], grays[k], pn, None, **lk_params)
        if pb is None:
            return 0.0
        fb = np.linalg.norm(pts_curr[ia] - pb, axis=2).reshape(-1)
        nx, ny = pn[:, 0, 0], pn[:, 0, 1]
        ok = (
            (st_f.reshape(-1) == 1)
            & (st_b.reshape(-1) == 1)
            & (fb < 0.8)
            & (nx >= 2)
            & (nx < W - 2)
            & (ny >= 2)
            & (ny < H_sl - 2)
        )
        pts_curr[ia] = pn
        alive[ia[~ok]] = False

    ia = np.flatnonzero(alive)
    if ia.size < 8:
        return 0.0

    p0 = pts0[ia].reshape(-1, 2)
    p1 = pts_curr[ia].reshape(-1, 2)
    u1_i = np.clip(np.round(p1[:, 0]).astype(int), 0, W - 1)
    v1_i = np.clip(np.round(p1[:, 1]).astype(int), 0, H_sl - 1)
    keep = (dyn_e_sl[v1_i, u1_i] == 0) & (ego_sl[v1_i, u1_i] == 0)
    if int(np.count_nonzero(keep)) < 8:
        return 0.0

    dy = p1[keep, 1] - p0[keep, 1]
    med_dy = float(np.median(dy))
    mad = float(np.median(np.abs(dy - med_dy)))
    # Only trust coherent far-field pitch shift (low MAD)
    if mad > max(3.5, 0.004 * H_ref):
        return 0.0
    return float(np.clip(med_dy, -0.02 * H_ref, 0.02 * H_ref))


def _solve_h_cam_lucas_kanade(
    video_path: Path,
    meta: VideoMetadata,
    telemetry: VideoTelemetryResult,
    K: CameraIntrinsics,
    u_vp: float,
    v_vp: float,
    roll_deg: float,
    ego_mask: np.ndarray,
    v_bonnet: int,
    cfg: PipelineConfig,
    flow_asym_samples: list[tuple[float, float]] | None = None,
) -> tuple[float | None, int]:
    """Solve physical camera height h_cam via obstacle-free, OSD-guarded, pitch-compensated chained LK.

    1. Ranks raw-steady speed windows by lowest 3-second raw speed change & straightness with
       temporal NMS (`min_sep >= max(2.0, duration/8)` s) across the clip.
    2. Adapts `dt_s in [0.35, 0.75] s` for slow clips (12-22 km/h) and uses exact PTS `actual_dt_s`.
    3. Dilates `ego_mask` (bonnet + OSD) by `lk_win // 2 + 3` px (`ego_guard_mask`), erodes road mask
       away from barrier toes, dilates ONLY `dynamic_traffic_mask`, and enforces `ego_guard_mask == 0`
       at k=0, every intermediate step k=1..delta_frames, and final endpoint.
    4. Estimates local near-field lane VP (`v_vp_win`) and far-field vertical pitch bounce (`dv_pitch`)
       per burst to eliminate flyover-ramp and suspension-bounce bias.
    """
    vc = cfg.video_calibrator
    if not telemetry.steady_windows_s:
        return None, 0

    wins = list(telemetry.steady_windows_s)
    recs = telemetry.records
    accel_ts_list: list[float] = []
    accel_dv_list: list[float] = []
    for idx_r, r_cur in enumerate(recs):
        sp = r_cur.raw_speed_kmh if r_cur.raw_speed_kmh is not None else r_cur.speed_kmh
        if sp is None:
            continue
        r_prev = recs[max(0, idx_r - 1)]
        r_next = recs[min(len(recs) - 1, idx_r + 1)]
        sp_p = r_prev.raw_speed_kmh if r_prev.raw_speed_kmh is not None else r_prev.speed_kmh
        sp_n = r_next.raw_speed_kmh if r_next.raw_speed_kmh is not None else r_next.speed_kmh
        dv3 = abs(float(sp_n) - float(sp_p)) if (sp_p is not None and sp_n is not None) else 4.0
        accel_ts_list.append(r_cur.timestamp_s)
        accel_dv_list.append(float(dv3))

    accel_ts = np.asarray(accel_ts_list, dtype=np.float64)
    accel_dv = np.asarray(accel_dv_list, dtype=np.float64)
    asym_ts = np.array([p[0] for p in flow_asym_samples], dtype=np.float64) if flow_asym_samples else np.empty(0)
    asym_vs = np.array([p[1] for p in flow_asym_samples], dtype=np.float64) if flow_asym_samples else np.empty(0)

    def _win_score(w: tuple[float, float, float]) -> tuple[float, float]:
        mid_t = w[0] + 0.45
        dv3_val = float(accel_dv[int(np.argmin(np.abs(accel_ts - w[0])))]) if accel_ts.size else 0.0
        asym_val = float(asym_vs[int(np.argmin(np.abs(asym_ts - mid_t)))]) if asym_ts.size else 0.0
        return (dv3_val, asym_val)

    # Greedy temporal NMS across sorted constant-speed straight windows
    scored_wins = sorted(wins, key=_win_score)
    min_sep_s = max(2.0, meta.duration_s / 8.0)
    selected_wins: list[tuple[float, float, float]] = []
    for sep in (min_sep_s, 1.0, 0.0):
        for w in scored_wins:
            if len(selected_wins) >= vc.lk_num_windows:
                break
            if w in selected_wins:
                continue
            if all(abs(w[0] - sw[0]) >= sep for sw in selected_wins):
                selected_wins.append(w)
        if len(selected_wins) >= min(vc.lk_num_windows, len(scored_wins)):
            break
    selected_wins.sort(key=lambda w: w[0])

    # Adaptive dt_s for slow hill/urban clips (12-22 km/h) so V*dt >= 2.2 m
    med_v_mps = float(np.median([w[2] for w in selected_wins])) / 3.6
    target_dt = float(np.clip(max(vc.lk_dt_target_s, 2.3 / max(med_v_mps, 1.0)), 0.35, 0.75))
    delta_frames = max(4, int(round(target_dt * meta.fps)))
    nom_dt_s = delta_frames / meta.fps

    H, W = meta.height, meta.width
    lk_win = max(15, int(round(21 * (W / 2560.0))) | 1)
    lk_params = dict(
        winSize=(lk_win, lk_win),
        maxLevel=4,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        minEigThreshold=1e-3,
    )
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))

    # OSD & Bonnet Patch Guard: dilate ego_mask (including OSD text boxes!) by lk_win // 2 + 3 px
    r_patch = lk_win // 2 + 3
    ego_guard_mask = cv2.dilate(
        (ego_mask > 0).astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_patch + 1, 2 * r_patch + 1)),
    )

    road_h = max(24.0, float(v_bonnet) - v_vp)
    v_top = int(np.clip(round(v_vp + vc.lk_road_top_frac * road_h), 0, H - 12))
    v_bot = int(np.clip(round(v_vp + vc.lk_road_bottom_frac * road_h), v_top + 10, max(v_top + 12, v_bonnet - r_patch)))
    # Cap v_top so seeded LK points lie at nominal planar ground distance <= 24.0 m
    nom_geom = PlanarRoadGeometry(
        intrinsics=K, u_vp=u_vp, v_vp=v_vp, roll_deg=roll_deg, h_cam_m=cfg.geometry.h_cam_nominal_m
    )
    _, v_24m_val, ok_24m = nom_geom.ground_to_pixel(0.0, 24.0, apply_distortion=True)
    if bool(ok_24m):
        v_24m_px = int(round(float(v_24m_val)))
        if v_24m_px < (v_bot - 16):
            v_top = max(v_top, v_24m_px)
    half_w = vc.lk_road_half_width_norm * W

    u_left = int(max(0, round(u_vp - half_w * 1.25)))
    u_right = int(min(W - 1, round(u_vp + half_w * 1.25)))
    base_trap_mask = np.zeros((H, W), dtype=np.uint8)
    top_hw = max(30.0, half_w * 0.55)
    bot_hw = max(60.0, half_w * 1.25)
    trap_pts = np.array(
        [
            [max(0, u_vp - top_hw), v_top],
            [min(W - 1, u_vp + top_hw), v_top],
            [min(W - 1, u_vp + bot_hw), v_bot],
            [max(0, u_vp - bot_hw), v_bot],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(base_trap_mask, [trap_pts], 255)
    base_trap_mask[ego_guard_mask > 0] = 0

    # Center burst inside each 1-second telemetry interval
    win_specs: list[tuple[float, float]] = []
    for win_start, _, speed_kmh in selected_wins:
        v_mps = speed_kmh / 3.6
        if v_mps * nom_dt_s < 1.5:
            continue
        t_centered = min(max(0.0, win_start + 0.25), max(0.0, meta.duration_s - nom_dt_s - 0.15))
        win_specs.append((t_centered, speed_kmh))

    if not win_specs:
        return None, 0

    lk_times = [t for t, _ in win_specs]
    lk_bursts_ts = {
        t_s: (frames, ts_list)
        for t_s, frames, ts_list in read_frame_bursts_with_ts(
            video_path, lk_times, num_frames=delta_frames + 1, resize_wh=None, meta=meta
        )
    }

    valid_burst_entries: list[tuple[float, float, list[np.ndarray], float]] = []
    seg_input_frames: list[np.ndarray] = []
    for t_c, speed_kmh in win_specs:
        entry = lk_bursts_ts.get(t_c)
        if entry is None:
            continue
        burst, ts_list = entry
        if len(burst) >= delta_frames + 1:
            if len(ts_list) >= delta_frames + 1:
                pts_dt = ts_list[delta_frames] - ts_list[0]
                actual_dt = pts_dt if (0.5 * nom_dt_s <= pts_dt <= 2.0 * nom_dt_s) else nom_dt_s
            else:
                actual_dt = nom_dt_s
            valid_burst_entries.append((t_c, speed_kmh, burst[: delta_frames + 1], actual_dt))
            seg_input_frames.append(burst[0])
            seg_input_frames.append(burst[delta_frames])

    if not valid_burst_entries:
        return None, 0

    seg_outputs = run_mapillary_segmentation_batch(seg_input_frames, cfg, batch_size=4)
    dil_px = max(12, int(round(24.0 * (W / 2560.0))))
    dil_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dil_px + 1, 2 * dil_px + 1))
    erode_r = max(4, int(round(6.0 * (W / 2560.0))))
    erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_r + 1, 2 * erode_r + 1))

    # Vertical ROI slice [y_clahe_top:y_clahe_bot, :] avoids running CLAHE & 5-level LK pyramids
    # across the top ~60% sky of 65 full-2K frames!
    y_clahe_top = max(0, int(v_vp - 0.10 * H))
    y_clahe_bot = min(H, int(v_bonnet + max(12, round(0.015 * H))))
    H_clahe = y_clahe_bot - y_clahe_top

    h_estimates: list[float] = []
    for b_idx, (_, speed_kmh, burst, actual_dt_s) in enumerate(valid_burst_entries):
        v_mps = speed_kmh / 3.6
        expected_dz = v_mps * actual_dt_s

        seg_start = seg_outputs[2 * b_idx]
        seg_end = seg_outputs[2 * b_idx + 1]

        # Dilate ONLY dynamic_traffic_mask; erode road away from raised barrier toes; strictly enforce ego_guard_mask==0
        dyn_start_dil = cv2.dilate((seg_start.dynamic_traffic_mask > 0).astype(np.uint8), dil_kernel)
        dyn_end_dil = cv2.dilate((seg_end.dynamic_traffic_mask > 0).astype(np.uint8), dil_kernel)
        road_start_er = cv2.erode((seg_start.road_surface_mask > 0).astype(np.uint8), erode_kernel)
        road_end_er = cv2.erode((seg_end.road_surface_mask > 0).astype(np.uint8), erode_kernel)
        road_start_ok = (road_start_er > 0) & (dyn_start_dil == 0) & (ego_guard_mask == 0)
        road_end_ok = (road_end_er > 0) & (dyn_end_dil == 0) & (ego_guard_mask == 0)

        trap_mask = np.where(road_start_ok, base_trap_mask, 0).astype(np.uint8)
        if np.count_nonzero(trap_mask) < 400:
            continue

        grays = [clahe.apply(cv2.cvtColor(f[y_clahe_top:y_clahe_bot, :], cv2.COLOR_BGR2GRAY)) for f in burst]
        pts_init = _seed_stratified_road_features(
            grays[0],
            trap_mask[y_clahe_top:y_clahe_bot, :],
            v_top - y_clahe_top,
            v_bot - y_clahe_top,
            u_left,
            u_right,
        )
        if len(pts_init) < 8:
            continue

        pts_curr = pts_init.copy()
        alive = np.ones(len(pts_init), dtype=bool)
        step_fb_thresh = 0.75 * max(0.75, W / 2560.0)

        for k in range(delta_frames):
            idx_alive = np.flatnonzero(alive)
            if idx_alive.size < 6:
                break
            p_prev = pts_curr[idx_alive]
            p_next, st_f, _ = cv2.calcOpticalFlowPyrLK(grays[k], grays[k + 1], p_prev, None, **lk_params)
            if p_next is None:
                alive[:] = False
                break
            p_back, st_b, _ = cv2.calcOpticalFlowPyrLK(grays[k + 1], grays[k], p_next, None, **lk_params)
            if p_back is None:
                alive[:] = False
                break

            fb_step = np.linalg.norm(p_prev - p_back, axis=2).reshape(-1)
            nx = p_next[:, 0, 0]
            ny = p_next[:, 0, 1]
            ny_full = ny + float(y_clahe_top)
            in_bounds_xy = (
                (nx >= 2)
                & (nx < W - 2)
                & (ny >= 2)
                & (ny < H_clahe - 2)
                & (ny_full >= v_vp + 2)
                & (ny_full < v_bonnet)
            )
            nx_i = np.clip(np.round(nx).astype(int), 0, W - 1)
            ny_i = np.clip(np.round(ny_full).astype(int), 0, H - 1)
            clear_of_ego = ego_guard_mask[ny_i, nx_i] == 0
            ok_step = (
                (st_f.reshape(-1) == 1)
                & (st_b.reshape(-1) == 1)
                & (fb_step < step_fb_thresh)
                & in_bounds_xy
                & clear_of_ego
            )

            pts_curr[idx_alive] = p_next
            alive[idx_alive[~ok_step]] = False

        idx_alive = np.flatnonzero(alive)
        if idx_alive.size < 6:
            continue

        pts_bwd = pts_curr[idx_alive].copy()
        bwd_ok = np.ones(idx_alive.size, dtype=bool)
        for k in range(delta_frames - 1, -1, -1):
            sub_idx = np.flatnonzero(bwd_ok)
            if sub_idx.size < 6:
                break
            pb, st_bk, _ = cv2.calcOpticalFlowPyrLK(grays[k + 1], grays[k], pts_bwd[sub_idx], None, **lk_params)
            if pb is None:
                bwd_ok[:] = False
                break
            pts_bwd[sub_idx] = pb
            bwd_ok[sub_idx[st_bk.reshape(-1) != 1]] = False

        p0_all = pts_init[idx_alive].reshape(-1, 2).copy()
        p1_all = pts_curr[idx_alive].reshape(-1, 2).copy()
        pb_all = pts_bwd.reshape(-1, 2)
        cum_fb = np.linalg.norm(p0_all - pb_all, axis=1)
        p0_all[:, 1] += float(y_clahe_top)
        p1_all[:, 1] += float(y_clahe_top)

        u1_i = np.clip(np.round(p1_all[:, 0]).astype(int), 0, W - 1)
        v1_i = np.clip(np.round(p1_all[:, 1]).astype(int), 0, H - 1)
        end_on_road = road_end_ok[v1_i, u1_i]
        valid_fin = bwd_ok & (cum_fb < vc.lk_fb_error_max_px) & end_on_road

        p0 = p0_all[valid_fin]
        p1 = p1_all[valid_fin]
        if len(p0) < 5:
            continue

        approaching = (p1[:, 1] - p0[:, 1]) > 1.5
        p0 = p0[approaching]
        p1 = p1[approaching]
        if len(p0) < 5:
            continue

        # Local near-field lane VP + inter-frame suspension pitch-bounce compensation
        corr_burst = build_road_corridor_mask(seg_start.road_surface_mask, ego_guard_mask)
        v_vp_win = _estimate_local_nearfield_vp(
            [burst[0], burst[delta_frames]], K, ego_guard_mask, corr_burst, u_vp, v_vp, v_bonnet
        )
        dv_pitch = _estimate_horizon_pitch_shift(
            grays,
            v_vp_win,
            ego_guard_mask,
            dyn_start_dil,
            dyn_end_dil,
            lk_params,
            y_offset=y_clahe_top,
            full_H=H,
        )

        unit_geom_0 = PlanarRoadGeometry(intrinsics=K, u_vp=u_vp, v_vp=v_vp_win, roll_deg=roll_deg, h_cam_m=1.0)
        unit_geom_1 = PlanarRoadGeometry(
            intrinsics=K, u_vp=u_vp, v_vp=v_vp_win + dv_pitch, roll_deg=roll_deg, h_cam_m=1.0
        )

        x_u0, z_u0, ok0 = unit_geom_0.pixel_to_ground(p0[:, 0], p0[:, 1], is_undistorted=False)
        x_u1, z_u1, ok1 = unit_geom_1.pixel_to_ground(p1[:, 0], p1[:, 1], is_undistorted=False)
        dz_u = z_u0 - z_u1
        base_ok = ok0 & ok1 & (dz_u > 0.15) & (z_u0 < 40.0) & (z_u1 > 0.8)
        if np.count_nonzero(base_ok) < 4:
            continue

        # Center lateral-drift filtering around the window median to tolerate gentle highway/bridge curves
        lat_ratio = (x_u1[base_ok] - x_u0[base_ok]) / dz_u[base_ok]
        med_lat = float(np.median(lat_ratio))
        if abs(med_lat) > 0.45:
            continue
        lat_ok = np.abs(lat_ratio - med_lat) <= 0.28
        if not np.any(lat_ok):
            continue

        h_cand = expected_dz / dz_u[base_ok][lat_ok]
        plausible = h_cand[(h_cand >= 0.70) & (h_cand <= 3.50)]
        h_estimates.extend(plausible.tolist())

    if len(h_estimates) < 6:
        return None, len(h_estimates)

    vals = np.asarray(h_estimates, dtype=np.float64)
    best_inliers = np.zeros_like(vals, dtype=bool)
    tol_m = 0.15
    centers = vals if vals.size <= 400 else vals[np.linspace(0, vals.size - 1, 400, dtype=int)]
    for v_cand in centers:
        inl = np.abs(vals - v_cand) <= tol_m
        if np.count_nonzero(inl) > np.count_nonzero(best_inliers):
            best_inliers = inl

    n_in = int(np.count_nonzero(best_inliers))
    if n_in < 5:
        return None, n_in

    h_solved = float(np.median(vals[best_inliers]))
    return h_solved, n_in


def _estimate_h_cam_from_unidepth(
    frames_bgr: list[np.ndarray],
    K: CameraIntrinsics,
    u_vp: float,
    v_vp: float,
    roll_deg: float,
    ego_mask: np.ndarray,
    v_bonnet: int,
    cfg: PipelineConfig,
    seg_first: MapillarySegOutput | None = None,
) -> tuple[float | None, UniDepthOutput | None]:
    """Obstacle-free camera height estimator using eroded Mapillary road_surface_mask + UniDepthV2.

    Reuses `seg_first` (`seg_rep`) for `frames_bgr[0]` so only remaining sample frames run Mask2Former.
    Filters out individual sample-frame spikes (> 2.15 m or < 1.15 m) before taking the median.
    """
    if not frames_bgr:
        return None, None
    ud_list = run_unidepth_batch(frames_bgr, cfg, intrinsics_list=[K] * len(frames_bgr), batch_size=2)

    if seg_first is not None and len(frames_bgr) > 1:
        seg_rest = run_mapillary_segmentation_batch(frames_bgr[1:], cfg, batch_size=4)
        seg_list = [seg_first] + seg_rest
    elif seg_first is not None:
        seg_list = [seg_first]
    else:
        seg_list = run_mapillary_segmentation_batch(frames_bgr, cfg, batch_size=4)

    H, W = K.height, K.width
    er_r = max(4, int(round(8.0 * W / 2560.0)))
    er_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * er_r + 1, 2 * er_r + 1))
    u1 = int(np.clip(round(u_vp - 0.24 * W), 0, W - 1))
    u2 = int(np.clip(round(u_vp + 0.24 * W), u1 + 1, W))
    u_band = np.zeros((H, W), dtype=bool)
    u_band[:, u1:u2] = True

    h_vals_clean: list[float] = []
    h_vals_broad: list[float] = []
    for idx_u, (ud, sg) in enumerate(zip(ud_list, seg_list)):
        rd_er = cv2.erode((sg.road_surface_mask > 0).astype(np.uint8), er_kernel)
        sem_mask = ((rd_er > 0) & (ego_mask == 0) & u_band).astype(np.uint8)
        if int(np.count_nonzero(sem_mask)) < 250:
            if idx_u > 0:
                ud.release_gpu()
            continue
        sem_undist = undistort_mask(sem_mask, K)
        geom_ud = PlanarRoadGeometry(
            intrinsics=ud.intrinsics, u_vp=u_vp, v_vp=v_vp, roll_deg=roll_deg, h_cam_m=1.0
        )
        h_est, _, _, _ = extract_gravity_aligned_road_stats_gpu(
            ud.points_3d, sem_undist, geom_ud, near_z_range=(10.0, 18.0), fallback_z_range=(5.0, 18.0)
        )
        if idx_u > 0:
            ud.release_gpu()
        if h_est is not None:
            if 1.15 <= h_est <= 2.15:
                h_vals_clean.append(h_est)
            if 0.70 <= h_est <= 3.50:
                h_vals_broad.append(h_est)

    ud_first = ud_list[0] if ud_list else None
    if h_vals_clean:
        return float(np.median(h_vals_clean)), ud_first
    if h_vals_broad:
        return float(np.median(h_vals_broad)), ud_first
    return None, ud_first


# ---------------------------------------------------------------------------
# GPU Finalization Stage & Main Video Mode Orchestrator
# ---------------------------------------------------------------------------


def finalize_video_gpu_stage(
    prep: PreparedVideoCPUStage,
    cfg: PipelineConfig,
    force_non_planar: bool = False,
) -> tuple[dict[str, Any], np.ndarray]:
    """Run all GPU neural inference + physics calibration on a prefetched video clip."""
    t_gpu_start = time.perf_counter()
    vpath = prep.video_path
    meta = prep.meta
    telemetry = prep.telemetry
    resolved_profile = prep.resolved_profile
    prior_hfov = cfg.cp_f86c.hfov_deg if resolved_profile == "cp_f86c" else None
    rep_frame_bgr = prep.rep_frame_bgr
    ego_full = prep.ego_flow_full.copy()

    # Unconditional 1-frame Mapillary segmentation (~60 ms from resident ModelPool):
    # supplies semantic road_corridor_mask (for VP gating), lane_marking_mask (BEV check), and
    # ego_vehicle_mask union.
    # Striped-Bonnet Protection Safeguard (supports 25%-tall Himachal hoods & Delhi-Meerut striped hoods):
    # Mask2Former mislabels blue/white striped hoods as Lane Marking + Road! In moving clips
    # (valid_flow_pairs >= 6), ONLY allow road_surface_mask subtraction above y < 0.74*H or on pixels
    # with actual downward road motion (mean_vy > 0.85 * w_scale), reserving full-frame subtraction for
    # stationary clips (valid_flow_pairs < 6).
    seg_rep = run_mapillary_segmentation_single(rep_frame_bgr, cfg)
    ego_sam2_method: str | None = None
    ego_sam2_iou: float | None = None

    # Default SAM 2.1 flow-shear ego-hood segmentation on moving clips (replaces heuristic hood contours)
    used_sam2 = False
    if (
        prep.valid_flow_pairs >= 4
        and prep.sam2_work_frames
        and prep.sam2_med_vy is not None
        and prep.sam2_med_mag is not None
        and prep.sam2_bgr_med_strip is not None
        and prep.sam2_osd_work_mask is not None
    ):
        try:
            sam_out = segment_ego_hood_sam2(
                frames_work_bgr=prep.sam2_work_frames,
                med_vy=prep.sam2_med_vy,
                med_mag=prep.sam2_med_mag,
                bgr_med_strip=prep.sam2_bgr_med_strip,
                osd_work_mask=prep.sam2_osd_work_mask,
                orig_wh=(meta.width, meta.height),
                temporal_std=prep.sam2_temporal_std,
                max_bottom_fraction=cfg.video_calibrator.ego_max_bottom_fraction,
                preferred_device=cfg.models.device,
            )
            ego_full = sam_out.hood_mask_full.copy()
            if prep.sam2_dark_pillars_full is not None:
                ego_full = ((ego_full > 0) | (prep.sam2_dark_pillars_full > 0)).astype(np.uint8)
            ego_sam2_method = sam_out.method
            ego_sam2_iou = sam_out.sam_iou
            used_sam2 = True
        except Exception as exc:
            logger.warning("SAM 2.1 ego segmentation failed (%s); falling back to flow ego mask.", exc)

    if not used_sam2:
        center_high_bleed = bool(
            np.any(
                ego_full[
                    int(0.55 * meta.height) : int(0.84 * meta.height),
                    int(0.25 * meta.width) : int(0.75 * meta.width),
                ]
                > 0
            )
        )
        if prep.valid_flow_pairs < 6:
            ego_full = ((ego_full > 0) & (seg_rep.road_surface_mask == 0)).astype(np.uint8)
        elif float(np.mean(ego_full > 0)) > 0.08 or center_high_bleed:
            protected_hood = (prep.hood_opaque_full > 0).copy()
            protected_hood[int(0.975 * meta.height) :, :] = True
            erase_bleed = (seg_rep.road_surface_mask > 0) & (~protected_hood)
            ego_full = ((ego_full > 0) & (~erase_bleed)).astype(np.uint8)
        ego_full = ((ego_full > 0) | (seg_rep.ego_vehicle_mask > 0)).astype(np.uint8)
    elif ego_sam2_method == "sam2_hoodless" and np.any(seg_rep.ego_vehicle_mask > 0):
        # On hoodless clips where SAM found no bottom corner, only union small bottom-border Mask2Former ego slivers
        bot_m2f = seg_rep.ego_vehicle_mask.copy()
        bot_m2f[: int(0.92 * meta.height), :] = 0
        if float(np.mean(bot_m2f > 0)) <= 0.015:
            ego_full = ((ego_full > 0) | (bot_m2f > 0)).astype(np.uint8)

    from .geometry import prune_floating_ego_mask_components

    ego_full = prune_floating_ego_mask_components(
        ego_full, osd_boxes_xyxy=telemetry.osd_boxes_xyxy, frame_bgr=rep_frame_bgr
    )

    # Contiguous bottom-anchored v_bonnet BEFORE adding bottom-left OSD strip
    v_bonnet = _compute_contiguous_v_bonnet(ego_full, osd_boxes_xyxy=telemetry.osd_boxes_xyxy)

    if telemetry.has_osd and telemetry.osd_boxes_xyxy:
        pad_x = int(round(cfg.osd.mask_pad_x_norm * meta.width))
        pad_y = int(round(cfg.osd.mask_pad_y_norm * meta.height))
        for x1, y1, x2, y2 in telemetry.osd_boxes_xyxy:
            y2_pad = meta.height if (y2 + pad_y) >= int(0.98 * meta.height) else min(meta.height, y2 + pad_y)
            ego_full[
                max(0, y1 - pad_y) : y2_pad,
                max(0, x1 - pad_x) : min(meta.width, x2 + pad_x),
            ] = 1

    # Stage 3: True batched GeoCalib (B=8 FP32 via ModelPool keeps peak VRAM ~6.57 GB < WDDM spill cliff!)
    geo_results = run_geocalib_batch(prep.straight_frames, cfg, prior_hfov_deg=prior_hfov, batch_size=8)
    fx_med = float(np.median([g.intrinsics.fx for g in geo_results]))
    fy_med = float(np.median([g.intrinsics.fy for g in geo_results]))
    k1_med = float(np.median([g.intrinsics.k1 for g in geo_results]))
    roll_med = float(np.median([g.roll_deg for g in geo_results]))
    u_vp_geo = float(np.median([g.u_vp for g in geo_results]))
    v_vp_geo = float(np.median([g.v_vp for g in geo_results]))
    pitch_std_deg = float(np.std([g.pitch_deg for g in geo_results])) if len(geo_results) > 1 else 0.0
    vp_v_std_norm = float(np.std([g.v_vp / meta.height for g in geo_results])) if len(geo_results) > 1 else 0.0

    K = CameraIntrinsics(
        width=meta.width,
        height=meta.height,
        fx=fx_med,
        fy=fy_med,
        cx=meta.width / 2.0,
        cy=meta.height / 2.0,
        k1=k1_med,
    )

    v_vp_geo = float(
        np.clip(v_vp_geo, cfg.geometry.v_vp_norm_min * meta.height, cfg.geometry.v_vp_norm_max * meta.height)
    )
    road_clean_rep = ((seg_rep.road_surface_mask > 0) & (ego_full == 0)).astype(np.uint8)
    road_corridor_mask = build_road_corridor_mask(road_clean_rep, ego_full)
    v_road_apex = compute_road_apex_v(road_clean_rep)

    u_vp, v_vp, vp_inliers = refine_vanishing_point_ransac(
        prep.straight_frames,
        K,
        ego_full,
        u_vp_geo,
        v_vp_geo,
        v_bonnet,
        cfg,
        road_corridor_mask=road_corridor_mask,
        mode="video",
        v_road_apex=v_road_apex,
    )
    # Place rep_frame_bgr first so UniDepth fallback output can be reused cleanly in Stage 5!
    other_samples = [f for f in prep.straight_frames[:: max(1, len(prep.straight_frames) // 4)] if f is not rep_frame_bgr][:3]
    unidepth_samples = [rep_frame_bgr] + other_samples

    # Stage 4: Obstacle-Free Chained Frame-by-Frame Lucas-Kanade physics solver + BEV IRC + UniDepthV2 fallback
    flags: list[str] = []
    h_lk, lk_inliers = _solve_h_cam_lucas_kanade(
        vpath,
        meta,
        telemetry,
        K,
        u_vp,
        v_vp,
        roll_med,
        ego_full,
        v_bonnet,
        cfg,
        flow_asym_samples=prep.flow_asym_samples,
    )

    cal_method = "video_lk_physics"
    conf = 0.90 if lk_inliers >= 40 else 0.85
    ud_rep_cached: UniDepthOutput | None = None
    lk_extended_cab = (
        h_lk is not None
        and lk_inliers >= 12
        and (cfg.geometry.h_cam_max_m < h_lk <= 2.65)
    )
    if (h_lk is not None and cfg.geometry.h_cam_min_m <= h_lk <= cfg.geometry.h_cam_max_m) or lk_extended_cab:
        h_cam_m = min(float(h_lk), cfg.geometry.h_cam_max_m - 0.05) if lk_extended_cab else float(h_lk)
    else:
        if h_lk is not None:
            flags.append(f"lk_out_of_bounds_{h_lk:.2f}m")
        flags.append("no_osd_or_lk_fallback")
        h_ud, ud_rep_cached = _estimate_h_cam_from_unidepth(
            unidepth_samples, K, u_vp, v_vp, roll_med, ego_full, v_bonnet, cfg, seg_first=seg_rep
        )
        if h_ud is not None:
            h_cam_m = float(np.clip(h_ud, cfg.geometry.h_cam_min_m, cfg.geometry.h_cam_max_m))
            cal_method = "video_unidepth_fallback"
            conf = 0.72
        else:
            h_cam_m = cfg.geometry.h_cam_nominal_m
            cal_method = "video_nominal_height_fallback"
            conf = 0.55

    geom = PlanarRoadGeometry(intrinsics=K, u_vp=u_vp, v_vp=v_vp, roll_deg=roll_med, h_cam_m=h_cam_m)

    # Multi-Cue Sanity Cross-Check (applies EVEN when video_lk_physics succeeds!)
    # Trust direct LK across [1.32, 1.85] m unless BEV lane width shows an extreme high-confidence
    # mismatch (< 2.90 m or > 4.65 m). Skip UniDepthV2 regularization whenever h_ud_chk > 2.05 m or
    # < 1.15 m (mountain-cliff / wet-glass monocular scale outlier, e.g. 0000028 Ramban-Banihal!).
    lane_w_est, lane_w_conf = measure_bev_lane_width_m(
        rep_frame_bgr, geom, ego_full, lane_marking_mask=seg_rep.lane_marking_mask, road_mask=seg_rep.road_surface_mask
    )
    h_pre_check = h_cam_m
    if cal_method == "video_lk_physics":
        bev_hi_thresh = 4.40 if lane_w_conf >= 0.80 else 4.65
        bev_anomaly = (
            lane_w_est is not None
            and lane_w_conf >= 0.45
            and (lane_w_est > bev_hi_thresh or lane_w_est < 2.90)
        )
        cp_range_anomaly = lk_extended_cab or ((resolved_profile == "cp_f86c") and not (1.32 <= h_cam_m <= 1.85))
        if bev_anomaly or cp_range_anomaly:
            h_ud_chk, ud_rep_cached = _estimate_h_cam_from_unidepth(
                unidepth_samples, K, u_vp, v_vp, roll_med, ego_full, v_bonnet, cfg, seg_first=seg_rep
            )
            h_bev: float | None = None
            if lane_w_est is not None and lane_w_conf >= 0.40:
                cand_bev = h_cam_m * (3.62 / lane_w_est)
                if 1.18 <= cand_bev <= 2.12:
                    h_bev = float(np.clip(cand_bev, 1.32, 2.02))
            # Strictly reject cliff/tunnel/wet-glass monocular scale outliers outside [1.15, 2.05] m
            h_ud_ok = (
                float(h_ud_chk)
                if (h_ud_chk is not None and 1.15 <= h_ud_chk <= 2.05)
                else None
            )
            reg_hi = 1.88 if lk_extended_cab else cfg.geometry.h_cam_max_m
            if h_ud_ok is not None and h_bev is not None and abs(h_bev - h_ud_ok) <= 0.42:
                h_reg = 0.35 * h_bev + 0.35 * h_ud_ok + 0.30 * h_cam_m
                if abs(h_reg - h_cam_m) >= 0.12 or lk_extended_cab:
                    h_cam_m = float(np.clip(h_reg, cfg.geometry.h_cam_min_m, reg_hi))
                    flags.append("lk_multicue_regularized")
            elif h_ud_ok is not None and (abs(h_cam_m - h_ud_ok) >= 0.25 or lk_extended_cab):
                h_reg = 0.65 * h_ud_ok + 0.35 * h_cam_m
                h_cam_m = float(np.clip(h_reg, 1.35, min(1.95, reg_hi)))
                flags.append("lk_unidepth_regularized")
            elif h_bev is not None and (bev_anomaly or lk_extended_cab):
                h_cam_m = float(np.clip(0.65 * h_bev + 0.35 * h_cam_m, cfg.geometry.h_cam_min_m, reg_hi))
                flags.append("lk_bev_regularized")
    elif lane_w_est is not None and lane_w_conf >= 0.35:
        h_lane = h_cam_m * (cfg.geometry.irc_lane_width_m / lane_w_est)
        if cfg.geometry.h_cam_min_m <= h_lane <= cfg.geometry.h_cam_max_m:
            h_cam_m = float(np.clip(0.55 * h_cam_m + 0.45 * h_lane, cfg.geometry.h_cam_min_m, cfg.geometry.h_cam_max_m))
            flags.append("irc_lane_width_fused")

    if abs(h_cam_m - h_pre_check) > 1e-4:
        geom = PlanarRoadGeometry(intrinsics=K, u_vp=u_vp, v_vp=v_vp, roll_deg=roll_med, h_cam_m=h_cam_m)
        if lane_w_est is not None:
            lane_w_est = round(float(lane_w_est * (h_cam_m / max(h_pre_check, 1e-6))), 3)

    # Stage 5: Non-Planar / Hilly Stretch Mode (reuses seg_rep + cached ud_rep; consistency safeguard!)
    is_hilly = (
        force_non_planar
        or (vp_v_std_norm > cfg.video_calibrator.non_planar_vp_std_norm)
        or (pitch_std_deg > cfg.video_calibrator.non_planar_pitch_std_deg)
        or (v_vp / meta.height > 0.78)
    )
    unidepth_scale: float | None = None
    if is_hilly:
        ud = ud_rep_cached if ud_rep_cached is not None else run_unidepth_batch(
            [rep_frame_bgr], cfg, intrinsics_list=[K], batch_size=1
        )[0]
        road_for_ud = undistort_mask(road_clean_rep, K)
        geom_ud = PlanarRoadGeometry(intrinsics=ud.intrinsics, u_vp=u_vp, v_vp=v_vp, roll_deg=roll_med, h_cam_m=1.0)
        h_ud_rep, dv_s, zg_s, zpu_s = extract_gravity_aligned_road_stats_gpu(
            ud.points_3d, road_for_ud, geom_ud, near_z_range=(10.0, 18.0), fallback_z_range=(5.0, 18.0)
        )
        ud.release_gpu()
        if h_ud_rep is not None and dv_s.size >= 150 and zpu_s.size == zg_s.size:
            z_planar = h_cam_m * zpu_s
            align_zone = (z_planar >= 9.0) & (z_planar <= 18.0) & (zg_s > 1.0)
            align_fb = (z_planar >= 6.0) & (z_planar <= 18.0) & (zg_s > 1.0)
            if np.count_nonzero(align_zone) >= 60:
                unidepth_scale = float(np.clip(np.median(z_planar[align_zone] / zg_s[align_zone]), 0.25, 4.0))
            elif np.count_nonzero(align_fb) >= 60:
                unidepth_scale = float(np.clip(np.median(z_planar[align_fb] / zg_s[align_fb]), 0.25, 4.0))
            else:
                unidepth_scale = 1.0
            z_aligned = unidepth_scale * zg_s
            mid_zone = (z_planar >= 12.0) & (z_planar <= 28.0) & (z_aligned > 1.0)
            curv_dev = (
                float(np.median(np.abs(z_aligned[mid_zone] - z_planar[mid_zone]) / z_planar[mid_zone]))
                if np.count_nonzero(mid_zone) >= 80
                else 0.0
            )
            # Require curv_dev >= 0.11 on flat/high-horizon expressway clips (v_vp_norm < 0.65) so routine
            # 5-minute urban flyover ramps (e.g. 0000021) never false-trigger non_planar_hilly; keep 0.07 for mountains.
            curv_thresh = 0.07 if ((v_vp / float(meta.height)) >= 0.65) else 0.11
            if curv_dev >= curv_thresh or force_non_planar:
                flags.append("non_planar_hilly")
                cal_method = f"{cal_method}+unidepth_non_planar"
                # Near-field tangent blend: lock 4m..8m to local planar tangent while 14m..45m follows hill curvature
                w_blend = np.clip((z_planar - 8.0) / 6.0, 0.0, 1.0)
                z_target = (1.0 - w_blend) * z_planar + w_blend * z_aligned
                iso_polylines, _ = fit_horizon_anchored_iso_polylines(
                    dv_s,
                    z_target,
                    geom,
                    cfg.geometry.distance_cutoffs_m,
                    n_bins=cfg.image_calibrator.ground_spline_bins,
                    num_points=cfg.geometry.polyline_num_points,
                    scale_factor=1.0,
                )
            else:
                iso_polylines = geom.all_iso_distance_polylines(
                    cfg.geometry.distance_cutoffs_m, num_points=cfg.geometry.polyline_num_points
                )
        else:
            iso_polylines = geom.all_iso_distance_polylines(
                cfg.geometry.distance_cutoffs_m, num_points=cfg.geometry.polyline_num_points
            )
    else:
        if ud_rep_cached is not None:
            ud_rep_cached.release_gpu()
        iso_polylines = geom.all_iso_distance_polylines(
            cfg.geometry.distance_cutoffs_m, num_points=cfg.geometry.polyline_num_points
        )

    horizon_poly = geom.horizon_polyline(num_points=cfg.geometry.polyline_num_points)
    # Mandatory strict monotonicity invariant check!
    assert_strict_iso_monotonicity(iso_polylines, horizon_poly, meta.width, meta.height)

    if vp_inliers < 10:
        flags.append("vp_from_geocalib")
        conf = min(conf, 0.78)
    if not telemetry.has_osd:
        flags.append("no_osd")

    moving_recs = [r for r in telemetry.records if r.is_moving] or telemetry.records
    mid_rec = moving_recs[len(moving_recs) // 2] if moving_recs else None

    gpu_time_s = round(time.perf_counter() - t_gpu_start, 2)
    trim_cuda_cache_if_high()
    elapsed_s = round(prep.cpu_time_s + gpu_time_s, 2)
    roi_dict: dict[str, Any] = {
        "source_path": str(vpath.resolve()),
        "stem": vpath.stem,
        "width": int(meta.width),
        "height": int(meta.height),
        "fps": round(float(meta.fps), 3),
        "duration_s": round(float(meta.duration_s), 2),
        "mode": "video",
        "camera_profile": resolved_profile,
        "calibration_method": cal_method,
        "confidence_score": round(float(conf), 3),
        "flags": flags,
        "intrinsics": K.to_dict(),
        "k1": round(float(K.k1), 6),
        "roll_deg": round(float(geom.roll_deg), 3),
        "pitch_deg": round(float(geom.pitch_deg), 3),
        "yaw_deg": round(float(geom.yaw_deg), 3),
        "vanishing_point": {
            "u": round(float(u_vp), 2),
            "v": round(float(v_vp), 2),
            "u_norm": round(float(u_vp / meta.width), 5),
            "v_norm": round(float(v_vp / meta.height), 5),
        },
        "horizon_polyline": horizon_poly,
        "h_cam_m": round(float(h_cam_m), 3),
        "v_bonnet": int(v_bonnet),
        "v_bonnet_norm": round(float(v_bonnet / meta.height), 5),
        "ego_vehicle_mask": {
            "rle": encode_coco_rle(ego_full),
            "polygons": mask_to_polygons(ego_full),
            "area_ratio": round(float(np.mean(ego_full > 0)), 5),
        },
        "osd": {
            "has_osd": telemetry.has_osd,
            "boxes_xyxy": telemetry.osd_boxes_xyxy,
            "sample_text": mid_rec.raw_text if mid_rec else "",
            "speed_kmh": mid_rec.speed_kmh if mid_rec else None,
            "lat": mid_rec.lat if mid_rec else None,
            "lon": mid_rec.lon if mid_rec else None,
            "telemetry_csv": str(telemetry.telemetry_csv_path) if telemetry.telemetry_csv_path else None,
            "moving_intervals_s": [[round(a, 2), round(b, 2)] for a, b in telemetry.moving_intervals_s],
        },
        "iso_distance_polylines": iso_polylines,
        "diagnostics": {
            "vp_ransac_inliers": int(vp_inliers),
            "lk_inliers": int(lk_inliers),
            "lk_h_cam_raw": round(float(h_lk), 3) if h_lk is not None else None,
            "lane_width_check_m": lane_w_est,
            "lane_width_conf": lane_w_conf,
            "pitch_std_deg": round(float(pitch_std_deg), 3),
            "vp_v_std_norm": round(float(vp_v_std_norm), 5),
            "unidepth_scale_factor": round(float(unidepth_scale), 4) if unidepth_scale is not None else None,
            "ego_sam2_method": ego_sam2_method,
            "ego_sam2_iou": ego_sam2_iou,
            "cpu_stage_time_s": prep.cpu_time_s,
            "gpu_stage_time_s": gpu_time_s,
            "processing_time_s": round(float(elapsed_s), 2),
        },
    }
    return roi_dict, rep_frame_bgr


def refit_hilly_roi_polylines(
    roi: dict[str, Any],
    ego_full: np.ndarray,
    cfg: PipelineConfig,
    rep_frame_bgr: np.ndarray | None = None,
) -> tuple[dict[str, list[list[float]]], list[list[float]], float | None]:
    """Recompute iso-distance polylines after session `h_cam_m`/`roll_deg` regularization.

    Refits the Stage-5 `UniDepthV2` horizon-anchored non-planar road spline whenever
    `non_planar_hilly` is present in `roi['flags']`; otherwise projects analytically via `PlanarRoadGeometry`.
    """
    W, H = int(roi["width"]), int(roi["height"])
    intr = roi["intrinsics"]
    K = CameraIntrinsics(
        width=W,
        height=H,
        fx=float(intr["fx"]),
        fy=float(intr["fy"]),
        cx=float(intr["cx"]),
        cy=float(intr["cy"]),
        k1=float(roi.get("k1", intr.get("k1", 0.0))),
    )
    u_vp = float(roi["vanishing_point"]["u"])
    v_vp = float(roi["vanishing_point"]["v"])
    roll_deg = float(roi["roll_deg"])
    h_cam_m = float(roi["h_cam_m"])
    geom = PlanarRoadGeometry(intrinsics=K, u_vp=u_vp, v_vp=v_vp, roll_deg=roll_deg, h_cam_m=h_cam_m)
    hor_poly = geom.horizon_polyline(num_points=cfg.geometry.polyline_num_points)

    if "non_planar_hilly" in roi.get("flags", []):
        if rep_frame_bgr is None:
            from .video_io import read_frame_burst

            dur = float(roi.get("duration_s", 0.0))
            t_rep = min(max(0.0, dur * 0.5), max(0.0, dur - 0.2)) if dur >= 1.0 else 0.0
            fb = read_frame_burst(roi["source_path"], t_rep, num_frames=1)
            rep_frame_bgr = fb[0] if fb else None

        if rep_frame_bgr is not None:
            seg_rep = run_mapillary_segmentation_single(rep_frame_bgr, cfg)
            er_r = max(4, int(round(8.0 * W / 2560.0)))
            er_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * er_r + 1, 2 * er_r + 1))
            road_clean = (
                (cv2.erode((seg_rep.road_surface_mask > 0).astype(np.uint8), er_k) > 0) & (ego_full == 0)
            ).astype(np.uint8)
            ud = run_unidepth_batch([rep_frame_bgr], cfg, intrinsics_list=[K], batch_size=1)[0]
            road_for_ud = undistort_mask(road_clean, K)
            geom_ud = PlanarRoadGeometry(
                intrinsics=ud.intrinsics, u_vp=u_vp, v_vp=v_vp, roll_deg=roll_deg, h_cam_m=1.0
            )
            h_ud_rep, dv_s, zg_s, zpu_s = extract_gravity_aligned_road_stats_gpu(
                ud.points_3d, road_for_ud, geom_ud, near_z_range=(10.0, 18.0), fallback_z_range=(5.0, 18.0)
            )
            ud.release_gpu()
            if h_ud_rep is not None and dv_s.size >= 150 and zpu_s.size == zg_s.size:
                z_planar = h_cam_m * zpu_s
                align_zone = (z_planar >= 9.0) & (z_planar <= 18.0) & (zg_s > 1.0)
                align_fb = (z_planar >= 6.0) & (z_planar <= 18.0) & (zg_s > 1.0)
                if np.count_nonzero(align_zone) >= 60:
                    ud_scale = float(np.clip(np.median(z_planar[align_zone] / zg_s[align_zone]), 0.25, 4.0))
                elif np.count_nonzero(align_fb) >= 60:
                    ud_scale = float(np.clip(np.median(z_planar[align_fb] / zg_s[align_fb]), 0.25, 4.0))
                else:
                    ud_scale = 1.0
                z_aligned = ud_scale * zg_s
                w_blend = np.clip((z_planar - 8.0) / 6.0, 0.0, 1.0)
                z_target = (1.0 - w_blend) * z_planar + w_blend * z_aligned
                iso_poly, _ = fit_horizon_anchored_iso_polylines(
                    dv_s,
                    z_target,
                    geom,
                    cfg.geometry.distance_cutoffs_m,
                    n_bins=cfg.image_calibrator.ground_spline_bins,
                    num_points=cfg.geometry.polyline_num_points,
                    scale_factor=1.0,
                )
                assert_strict_iso_monotonicity(iso_poly, hor_poly, W, H)
                return iso_poly, hor_poly, ud_scale

    iso_poly = geom.all_iso_distance_polylines(
        cfg.geometry.distance_cutoffs_m, num_points=cfg.geometry.polyline_num_points
    )
    assert_strict_iso_monotonicity(iso_poly, hor_poly, W, H)
    return iso_poly, hor_poly, None


def calibrate_video(
    video_path: Path | str,
    cfg: PipelineConfig,
    camera_profile: str = "auto",
    output_dir: Path | str | None = None,
    force_non_planar: bool = False,
) -> tuple[dict[str, Any], np.ndarray]:
    """Run full Pathway A calibration on a raw video clip."""
    prep = prepare_video_cpu_stage(video_path, cfg, camera_profile=camera_profile, output_dir=output_dir)
    return finalize_video_gpu_stage(prep, cfg, force_non_planar=force_non_planar)
