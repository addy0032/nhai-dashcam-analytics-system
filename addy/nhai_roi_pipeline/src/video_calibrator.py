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
from .geometry import (
    CameraIntrinsics,
    PlanarRoadGeometry,
    assert_strict_iso_monotonicity,
    encode_coco_rle,
    extract_gravity_aligned_road_stats_gpu,
    fit_horizon_anchored_iso_polylines,
    mask_to_polygons,
    measure_bev_lane_width_m,
)
from .ocr_telemetry import VideoTelemetryResult, extract_video_telemetry
from .video_io import VideoMetadata, probe_video, read_frame_burst, read_frame_bursts_batch
from .vision_models import (
    run_geocalib_batch,
    run_mapillary_segmentation_single,
    run_unidepth_batch,
)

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
    valid_flow_pairs: int
    straight_frames: list[np.ndarray]
    rep_frame_bgr: np.ndarray
    cpu_time_s: float
    t_start: float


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


def _compute_contiguous_v_bonnet(ego_no_osd: np.ndarray) -> int:
    """Find lowest unobstructed road row above a contiguous bottom-anchored bonnet in central 30% width.

    Scanning upward from the bottom border (`H-1`) prevents isolated upper noise pixels from
    producing spurious low `v_bonnet_norm` (e.g., 0.706 on 1080p vs 0.964 on 2K).
    """
    H, W = ego_no_osd.shape[:2]
    c1, c2 = int(round(0.35 * W)), int(round(0.65 * W))
    min_bonnet_px = max(8, int(round(0.015 * H)))
    max_bonnet_top = int(round(0.70 * H))

    bonnet_tops: list[int] = []
    for col in range(c1, c2, max(1, (c2 - c1) // 32)):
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


def _compute_dis_flow_pair(item: tuple[float, list[np.ndarray]]) -> tuple[float, np.ndarray, np.ndarray, float, float] | None:
    t_s, frames = item
    if len(frames) < 2:
        return None
    g0 = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
    g1 = cv2.cvtColor(frames[1], cv2.COLOR_BGR2GRAY)
    dis = _get_dis_flow()
    flow = dis.calc(g0, g1, None)
    mag = np.hypot(flow[:, :, 0], flow[:, :, 1]).astype(np.float32)

    work_h, work_w = g0.shape[:2]
    lower_mag = float(np.percentile(mag[int(work_h * 0.55) : int(work_h * 0.88), :], 75))
    band_u = flow[int(work_h * 0.55) : int(work_h * 0.85), :, 0]
    half_w = work_w // 2
    left_u = float(np.median(band_u[:, :half_w]))
    right_u = float(np.median(band_u[:, half_w:]))
    asym = abs(left_u + right_u) / (abs(left_u) + abs(right_u) + 0.5)
    return t_s, g0, mag, lower_mag, asym


def prepare_video_cpu_stage(
    video_path: Path | str,
    cfg: PipelineConfig,
    camera_profile: str = "auto",
    output_dir: Path | str | None = None,
) -> PreparedVideoCPUStage:
    """Run all CPU/NVDEC work for a clip (1 Hz telemetry, DIS optical flow, straight-frame decode)."""
    t0 = time.perf_counter()
    vpath = Path(video_path)
    meta = probe_video(vpath)
    stem = vpath.stem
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
    burst_pairs = read_frame_bursts_batch(vpath, cand_times, num_frames=2, resize_wh=work_wh, meta=meta)

    fallback_frame_bgr = burst_pairs[0][1][0] if (burst_pairs and burst_pairs[0][1]) else None

    n_workers = min(4, max(1, (os.cpu_count() or 4) // 4), max(1, len(burst_pairs)))
    if n_workers > 1 and len(burst_pairs) >= 6:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            flow_results = list(pool.map(_compute_dis_flow_pair, burst_pairs))
    else:
        flow_results = [_compute_dis_flow_pair(bp) for bp in burst_pairs]

    static_count = np.zeros((work_h, work_w), dtype=np.float32)
    flow_sum = np.zeros((work_h, work_w), dtype=np.float32)
    gray_mean = np.zeros((work_h, work_w), dtype=np.float64)
    gray_m2 = np.zeros((work_h, work_w), dtype=np.float64)
    valid_pairs = 0
    straight_candidates: list[tuple[float, float]] = []

    static_thresh_px = vc.ego_static_flow_max_px * w_scale

    for res in flow_results:
        if res is None:
            continue
        t_s, g0, mag, lower_mag, asym = res
        if lower_mag < 1.1 * w_scale:
            continue
        valid_pairs += 1
        static_count += (mag < static_thresh_px).astype(np.float32)
        flow_sum += mag
        g0_f = g0.astype(np.float64)
        delta = g0_f - gray_mean
        gray_mean += delta / valid_pairs
        gray_m2 += delta * (g0_f - gray_mean)
        straight_candidates.append((asym, t_s))

    ego_work = np.zeros((work_h, work_w), dtype=np.uint8)
    if valid_pairs >= 4:
        static_freq = static_count / float(valid_pairs)
        mean_flow = flow_sum / float(valid_pairs)
        temporal_std = np.sqrt(np.maximum(0.0, gray_m2 / max(1, valid_pairs - 1)))

        raw_static = (
            (static_freq >= max(0.78, vc.ego_persistence_thresh))
            & (mean_flow < static_thresh_px * 1.15)
            & (temporal_std < 18.0)
        ).astype(np.uint8)

        k_cl = max(5, int(round(9 * w_scale)) | 1)
        k_op = max(3, int(round(5 * w_scale)) | 1)
        raw_static = cv2.morphologyEx(raw_static, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_cl, k_cl)))
        raw_static = cv2.morphologyEx(raw_static, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_op, k_op)))

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(raw_static, connectivity=8)
        border_px_y = max(3, int(round(vc.ego_border_band_norm * work_h)))
        border_px_x = max(3, int(round(vc.ego_border_band_norm * work_w)))
        max_bot_y = int(round((1.0 - vc.ego_max_bottom_fraction) * work_h))
        max_top_y = int(round(vc.ego_max_top_fraction * work_h))
        max_side_w = int(round(vc.ego_max_side_fraction * work_w))
        min_comp_area = max(35, int(round(80 * area_scale)))

        for cid in range(1, num_labels):
            area = int(stats[cid, cv2.CC_STAT_AREA])
            if area < min_comp_area:
                continue
            x = int(stats[cid, cv2.CC_STAT_LEFT])
            y = int(stats[cid, cv2.CC_STAT_TOP])
            w = int(stats[cid, cv2.CC_STAT_WIDTH])
            h = int(stats[cid, cv2.CC_STAT_HEIGHT])

            touches_bottom = (y + h) >= (work_h - border_px_y)
            touches_top = y <= border_px_y
            touches_left = x <= border_px_x
            touches_right = (x + w) >= (work_w - border_px_x)
            if not (touches_bottom or touches_top or touches_left or touches_right):
                continue

            comp = labels == cid
            if touches_bottom:
                comp_clipped = comp.copy()
                if y < max_bot_y and w > max_side_w:
                    comp_clipped[:max_bot_y, :] = False
                ego_work[comp_clipped] = 1
            elif (touches_left or touches_right) and w <= max_side_w and (y + h) >= int(work_h * 0.55):
                ego_work[comp] = 1
            elif touches_top and (y + h) <= max_top_y and w <= int(work_w * 0.35):
                if float(np.mean(gray_mean[comp])) < 105.0:
                    ego_work[comp] = 1

    ego_flow_full = (cv2.resize(ego_work, (meta.width, meta.height), interpolation=cv2.INTER_LINEAR) > 0).astype(np.uint8)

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

    straight_bursts = read_frame_bursts_batch(vpath, straight_times, num_frames=1, resize_wh=None, meta=meta)
    straight_frames = [b[0] for _, b in straight_bursts if b]
    if not straight_frames:
        rep_t = min(2.0, meta.duration_s * 0.5)
        rep_b = read_frame_burst(vpath, rep_t, num_frames=1, resize_wh=None, meta=meta)
        if rep_b:
            straight_frames = [rep_b[0]]
        elif fallback_frame_bgr is not None:
            straight_frames = [cv2.resize(fallback_frame_bgr, (meta.width, meta.height))]
        else:
            raise RuntimeError(f"Could not decode frames from {vpath}")

    rep_frame_bgr = straight_frames[len(straight_frames) // 2]
    return PreparedVideoCPUStage(
        video_path=vpath,
        meta=meta,
        telemetry=telemetry,
        resolved_profile=resolved_profile,
        ego_flow_full=ego_flow_full,
        valid_flow_pairs=valid_pairs,
        straight_frames=straight_frames,
        rep_frame_bgr=rep_frame_bgr,
        cpu_time_s=round(time.perf_counter() - t0, 2),
        t_start=t0,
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

    K_s = K.scaled_to(sw, sh)
    if abs(K_s.k1) > 1e-5:
        dist = np.array([K_s.k1, 0.0, 0.0, 0.0], dtype=np.float64)
        small = cv2.undistort(small, K_s.as_matrix(), dist)
        ego_s = cv2.undistort(ego_s, K_s.as_matrix(), dist)

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 45, 140)

    y_top = int(np.clip((v_vp_init - 0.04 * H) * scale, 0, sh - 1))
    y_bot = int(np.clip(v_bonnet * scale, y_top + 12, sh))
    roi_mask = np.zeros_like(edges)
    roi_mask[y_top:y_bot, :] = 255
    roi_mask[ego_s > 0] = 0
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
) -> tuple[float, float, int]:
    """Refine (u_vp, v_vp) via weighted RANSAC intersection of lane/kerb lines across frames."""
    H, W = K.height, K.width
    all_lines: list[tuple[float, float, float, float, float]] = []
    step = max(1, len(frames_bgr) // 12)
    for f in frames_bgr[::step]:
        all_lines.extend(_detect_road_lines_undistorted(f, K, ego_mask, v_vp_init, v_bonnet))

    if len(all_lines) < 10:
        return u_vp_init, v_vp_init, 0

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
    if left_idx.size < 3 or right_idx.size < 3:
        return u_vp_init, v_vp_init, 0

    u_min = cfg.geometry.u_vp_norm_min * W
    u_max = cfg.geometry.u_vp_norm_max * W
    v_min = cfg.geometry.v_vp_norm_min * H
    v_max = cfg.geometry.v_vp_norm_max * H
    v_lo = max(v_min, v_vp_init - 0.14 * H)
    v_hi = min(v_max, v_vp_init + 0.14 * H)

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
        if n_l < 3 or n_r < 3:
            continue
        score = float(np.sum(lengths[inliers])) * (1.0 + 0.25 * min(n_l, n_r) / max(n_l, n_r))
        if score > best_score:
            best_score = score
            best_vp = (float(vx), float(vy))
            best_inliers = inliers

    n_in = int(np.count_nonzero(best_inliers))
    if n_in < 10:
        return u_vp_init, v_vp_init, n_in

    w_in = lengths[best_inliers]
    A = np.column_stack([a[best_inliers], b[best_inliers]])
    rhs = -c[best_inliers]
    W_sqrt = np.sqrt(w_in)[:, None]
    sol, _, _, _ = np.linalg.lstsq(A * W_sqrt, rhs * W_sqrt[:, 0], rcond=None)
    u_ref, v_ref = float(sol[0]), float(sol[1])
    if u_min <= u_ref <= u_max and v_lo <= v_ref <= v_hi:
        return u_ref, v_ref, n_in
    return best_vp[0], best_vp[1], n_in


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
    """Seed high-recall asphalt & lane-edge features across a stratified 4x6 spatial grid."""
    W = gray_clahe.shape[1]
    min_dist = max(6, int(round(0.0045 * W)))
    y_edges = np.linspace(v_top, v_bot, grid_rows + 1, dtype=int)
    x_edges = np.linspace(u_left, u_right, grid_cols + 1, dtype=int)

    all_pts: list[np.ndarray] = []
    for r in range(grid_rows):
        y1, y2 = int(y_edges[r]), int(y_edges[r + 1])
        if y2 - y1 < 8:
            continue
        for c in range(grid_cols):
            x1, x2 = int(x_edges[c]), int(x_edges[c + 1])
            if x2 - x1 < 8:
                continue
            cell_mask = trap_mask[y1:y2, x1:x2]
            if np.count_nonzero(cell_mask) < 60:
                continue
            pts = cv2.goodFeaturesToTrack(
                gray_clahe[y1:y2, x1:x2],
                maxCorners=max_per_cell,
                qualityLevel=0.003,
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
) -> tuple[float | None, int]:
    """Solve physical camera height h_cam via chained frame-by-frame pyramidal LK tracking.

    Chaining `t -> t+1 -> t+2 -> ... -> t+k` handles 60-180 px near-field motion at 50+ km/h
    cleanly while enforcing per-step and cumulative forward-backward error < 1.0 px.
    """
    vc = cfg.video_calibrator
    if not telemetry.steady_windows_s:
        return None, 0

    wins = telemetry.steady_windows_s
    if len(wins) > vc.lk_num_windows:
        idxs = np.linspace(0, len(wins) - 1, vc.lk_num_windows, dtype=int)
        selected_wins = [wins[i] for i in idxs]
    else:
        selected_wins = wins

    delta_frames = max(4, int(round(vc.lk_dt_target_s * meta.fps)))
    dt_s = delta_frames / meta.fps
    unit_geom = PlanarRoadGeometry(intrinsics=K, u_vp=u_vp, v_vp=v_vp, roll_deg=roll_deg, h_cam_m=1.0)

    H, W = meta.height, meta.width
    road_h = max(24.0, float(v_bonnet) - v_vp)
    v_top = int(np.clip(round(v_vp + vc.lk_road_top_frac * road_h), 0, H - 12))
    v_bot = int(np.clip(round(v_vp + vc.lk_road_bottom_frac * road_h), v_top + 10, max(v_top + 12, v_bonnet - 4)))
    half_w = vc.lk_road_half_width_norm * W

    u_left = int(max(0, round(u_vp - half_w * 1.25)))
    u_right = int(min(W - 1, round(u_vp + half_w * 1.25)))
    trap_mask = np.zeros((H, W), dtype=np.uint8)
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
    cv2.fillPoly(trap_mask, [trap_pts], 255)
    trap_mask[ego_mask > 0] = 0

    lk_win = max(15, int(round(21 * (W / 2560.0))) | 1)
    lk_params = dict(
        winSize=(lk_win, lk_win),
        maxLevel=4,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))

    lk_times = [w[0] for w in selected_wins]
    lk_bursts = dict(
        read_frame_bursts_batch(video_path, lk_times, num_frames=delta_frames + 1, resize_wh=None, meta=meta)
    )

    h_estimates: list[float] = []
    for win_start, _, speed_kmh in selected_wins:
        v_mps = speed_kmh / 3.6
        expected_dz = v_mps * dt_s
        if expected_dz < 1.5:
            continue

        burst = lk_bursts.get(win_start, [])
        if len(burst) < delta_frames + 1:
            continue

        # Convert and CLAHE-enhance only the road vertical band for speed + rich asphalt texture
        grays = [clahe.apply(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)) for f in burst[: delta_frames + 1]]

        pts_init = _seed_stratified_road_features(grays[0], trap_mask, v_top, v_bot, u_left, u_right)
        if len(pts_init) < 8:
            continue

        # Forward frame-by-frame chain: 0 -> 1 -> 2 -> ... -> delta_frames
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
            in_frame = (nx >= 2) & (nx < W - 2) & (ny >= v_vp + 2) & (ny < v_bonnet)
            ok_step = (st_f.reshape(-1) == 1) & (st_b.reshape(-1) == 1) & (fb_step < step_fb_thresh) & in_frame

            pts_curr[idx_alive] = p_next
            alive[idx_alive[~ok_step]] = False

        idx_alive = np.flatnonzero(alive)
        if idx_alive.size < 6:
            continue

        # Full cumulative backward chain: delta_frames -> ... -> 1 -> 0 to guarantee < 1.0 px total drift!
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

        p0_all = pts_init[idx_alive].reshape(-1, 2)
        p1_all = pts_curr[idx_alive].reshape(-1, 2)
        pb_all = pts_bwd.reshape(-1, 2)
        cum_fb = np.linalg.norm(p0_all - pb_all, axis=1)
        valid_fin = bwd_ok & (cum_fb < vc.lk_fb_error_max_px)

        p0 = p0_all[valid_fin]
        p1 = p1_all[valid_fin]
        if len(p0) < 5:
            continue

        # Stationary road points approach camera -> v1 > v0 + 1.5 px (downward flow)
        approaching = (p1[:, 1] - p0[:, 1]) > 1.5
        p0 = p0[approaching]
        p1 = p1[approaching]
        if len(p0) < 5:
            continue

        _, z_u0, ok0 = unit_geom.pixel_to_ground(p0[:, 0], p0[:, 1], is_undistorted=False)
        _, z_u1, ok1 = unit_geom.pixel_to_ground(p1[:, 0], p1[:, 1], is_undistorted=False)
        ok = ok0 & ok1 & (z_u0 > z_u1 + 0.15) & (z_u0 < 40.0) & (z_u1 > 0.8)
        if not np.any(ok):
            continue

        dz_unit = z_u0[ok] - z_u1[ok]
        h_cand = expected_dz / dz_unit
        plausible = h_cand[(h_cand >= 0.70) & (h_cand <= 3.50)]
        h_estimates.extend(plausible.tolist())

    if len(h_estimates) < 6:
        return None, len(h_estimates)

    # 1D RANSAC consensus rejecting moving vehicles cleanly
    vals = np.asarray(h_estimates, dtype=np.float64)
    best_inliers = np.zeros_like(vals, dtype=bool)
    tol_m = 0.15
    # Subsample candidate centers if huge (> 400 points) for speed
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
) -> float | None:
    """Fallback camera height estimator using GPU-vectorized 3D gravity-aligned UniDepthV2."""
    ud_list = run_unidepth_batch(frames_bgr, cfg, intrinsics_list=[K] * len(frames_bgr), batch_size=2)
    H, W = K.height, K.width
    road_h = max(20.0, float(v_bonnet) - v_vp)
    v_top = int(np.clip(round(v_vp + 0.25 * road_h), 0, H - 5))
    v_bot = int(np.clip(round(v_vp + 0.92 * road_h), v_top + 5, v_bonnet))
    u1 = int(np.clip(round(u_vp - 0.18 * W), 0, W - 1))
    u2 = int(np.clip(round(u_vp + 0.18 * W), u1 + 1, W))

    corridor = np.zeros((H, W), dtype=np.uint8)
    corridor[v_top:v_bot, u1:u2] = 1
    corridor[ego_mask > 0] = 0

    h_vals: list[float] = []
    for ud in ud_list:
        geom_ud = PlanarRoadGeometry(
            intrinsics=ud.intrinsics, u_vp=u_vp, v_vp=v_vp, roll_deg=roll_deg, h_cam_m=1.0
        )
        h_est, _, _ = extract_gravity_aligned_road_stats_gpu(ud.points_3d, corridor, geom_ud, near_z_range=(5.0, 18.0))
        if h_est is not None and 0.70 <= h_est <= 3.50:
            h_vals.append(h_est)

    if not h_vals:
        return None
    return float(np.median(h_vals))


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

    # Asphalt-bleed & parked-clip guard via 1-frame Mask2Former (already warm in ModelPool!)
    center_high_bleed = bool(
        np.any(
            ego_full[
                int(0.55 * meta.height) : int(0.84 * meta.height),
                int(0.25 * meta.width) : int(0.75 * meta.width),
            ]
            > 0
        )
    )
    seg_rep = None
    if float(np.mean(ego_full > 0)) > 0.08 or center_high_bleed or prep.valid_flow_pairs < 6:
        seg_rep = run_mapillary_segmentation_single(rep_frame_bgr, cfg)
        ego_full = ((ego_full > 0) & (seg_rep.road_surface_mask == 0)).astype(np.uint8)
        ego_full = ((ego_full > 0) | (seg_rep.ego_vehicle_mask > 0)).astype(np.uint8)

    # Contiguous bottom-anchored v_bonnet BEFORE adding bottom-left OSD strip
    v_bonnet = _compute_contiguous_v_bonnet(ego_full)

    if telemetry.has_osd and telemetry.osd_boxes_xyxy:
        pad_x = int(round(cfg.osd.mask_pad_x_norm * meta.width))
        pad_y = int(round(cfg.osd.mask_pad_y_norm * meta.height))
        for x1, y1, x2, y2 in telemetry.osd_boxes_xyxy:
            ego_full[
                max(0, y1 - pad_y) : min(meta.height, y2 + pad_y),
                max(0, x1 - pad_x) : min(meta.width, x2 + pad_x),
            ] = 1

    # Stage 3: True batched GeoCalib (B=8 via persistent ModelPool!) + RANSAC VP refinement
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
    u_vp, v_vp, vp_inliers = refine_vanishing_point_ransac(
        prep.straight_frames, K, ego_full, u_vp_geo, v_vp_geo, v_bonnet, cfg
    )
    unidepth_samples = prep.straight_frames[:: max(1, len(prep.straight_frames) // 4)][:4]

    # Stage 4: Chained Frame-by-Frame Lucas-Kanade physics solver + BEV IRC 3.50m check + UniDepthV2 fallback
    flags: list[str] = []
    h_lk, lk_inliers = _solve_h_cam_lucas_kanade(
        vpath, meta, telemetry, K, u_vp, v_vp, roll_med, ego_full, v_bonnet, cfg
    )

    cal_method = "video_lk_physics"
    conf = 0.90 if lk_inliers >= 40 else 0.85
    if h_lk is not None and cfg.geometry.h_cam_min_m <= h_lk <= cfg.geometry.h_cam_max_m:
        h_cam_m = h_lk
    else:
        if h_lk is not None:
            flags.append(f"lk_out_of_bounds_{h_lk:.2f}m")
        flags.append("no_osd_or_lk_fallback")
        h_ud = _estimate_h_cam_from_unidepth(unidepth_samples, K, u_vp, v_vp, roll_med, ego_full, v_bonnet, cfg)
        if h_ud is not None:
            h_cam_m = float(np.clip(h_ud, cfg.geometry.h_cam_min_m, cfg.geometry.h_cam_max_m))
            cal_method = "video_unidepth_fallback"
            conf = 0.72
        else:
            h_cam_m = cfg.geometry.h_cam_nominal_m
            cal_method = "video_nominal_height_fallback"
            conf = 0.55

    geom = PlanarRoadGeometry(intrinsics=K, u_vp=u_vp, v_vp=v_vp, roll_deg=roll_med, h_cam_m=h_cam_m)

    # Metric Bird's-Eye-View (IPM) IRC 3.50 m lane-width cross-check
    lane_mask_opt = seg_rep.lane_marking_mask if seg_rep is not None else None
    road_mask_opt = seg_rep.road_surface_mask if seg_rep is not None else None
    lane_w_est, lane_w_conf = measure_bev_lane_width_m(
        rep_frame_bgr, geom, ego_full, lane_marking_mask=lane_mask_opt, road_mask=road_mask_opt
    )
    if lane_w_est is not None and lane_w_conf >= 0.35 and cal_method != "video_lk_physics":
        h_lane = h_cam_m * (cfg.geometry.irc_lane_width_m / lane_w_est)
        if cfg.geometry.h_cam_min_m <= h_lane <= cfg.geometry.h_cam_max_m:
            h_cam_m = float(np.clip(0.55 * h_cam_m + 0.45 * h_lane, cfg.geometry.h_cam_min_m, cfg.geometry.h_cam_max_m))
            geom = PlanarRoadGeometry(intrinsics=K, u_vp=u_vp, v_vp=v_vp, roll_deg=roll_med, h_cam_m=h_cam_m)
            flags.append("irc_lane_width_fused")

    # Stage 5: Non-Planar / Hilly Stretch Mode (GPU-vectorized gravity-aligned UniDepthV2)
    is_hilly = (
        force_non_planar
        or (vp_v_std_norm > cfg.video_calibrator.non_planar_vp_std_norm)
        or (pitch_std_deg > cfg.video_calibrator.non_planar_pitch_std_deg)
        or (v_vp / meta.height > 0.78)
    )
    unidepth_scale: float | None = None
    if is_hilly:
        flags.append("non_planar_hilly")
        cal_method = f"{cal_method}+unidepth_non_planar"
        ud = run_unidepth_batch([rep_frame_bgr], cfg, intrinsics_list=[K], batch_size=1)[0]
        if seg_rep is None:
            seg_rep = run_mapillary_segmentation_single(rep_frame_bgr, cfg)
        road_clean = ((seg_rep.road_surface_mask > 0) & (ego_full == 0)).astype(np.uint8)
        geom_ud = PlanarRoadGeometry(intrinsics=ud.intrinsics, u_vp=u_vp, v_vp=v_vp, roll_deg=roll_med, h_cam_m=1.0)
        h_ud_rep, dv_s, zg_s = extract_gravity_aligned_road_stats_gpu(ud.points_3d, road_clean, geom_ud)
        if h_ud_rep is not None and h_ud_rep > 0.25 and dv_s.size >= 150:
            fy_ratio = K.fy / max(ud.intrinsics.fy, 1.0)
            unidepth_scale = float(np.clip((h_cam_m / h_ud_rep) * fy_ratio, 0.25, 2.00))
            iso_polylines, _ = fit_horizon_anchored_iso_polylines(
                dv_s,
                zg_s,
                geom,
                cfg.geometry.distance_cutoffs_m,
                n_bins=cfg.image_calibrator.ground_spline_bins,
                num_points=cfg.geometry.polyline_num_points,
                scale_factor=unidepth_scale,
            )
        else:
            iso_polylines = geom.all_iso_distance_polylines(
                cfg.geometry.distance_cutoffs_m, num_points=cfg.geometry.polyline_num_points
            )
    else:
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
            "cpu_stage_time_s": prep.cpu_time_s,
            "gpu_stage_time_s": gpu_time_s,
            "processing_time_s": round(float(elapsed_s), 2),
        },
    }
    return roi_dict, rep_frame_bgr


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
