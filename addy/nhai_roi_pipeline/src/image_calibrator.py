"""Module 3 (Pathway B): High-Speed Single-Frame Metric ROI & Self-Calibration Pipeline.

Upgrades:
- Persistent GPU `ModelPool` with true stacked batching (`Mask2Former B=4`, `GeoCalib B=8`,
  `UniDepthV2-vitl14 B=2 @ resolution_level=9`) and async CPU prefetch support.
- Exact 3D camera-to-road gravity rotation `R_cam_to_road` on GPU (`h_i = P_cam . n_road_down`,
  `Z_ground_i = P_cam . z_road_forward`) eliminating upward-pitch `h_cam` inflation (`g0001`).
- Metric Bird's-Eye-View (IPM) IRC 3.50 m lane-width calibration using Mapillary `lane_marking_mask`.
- Horizon-anchored C1-smooth monotonic `1/Z_ground(dv)` spline with analytical inversion across all
  18 RFP cutoffs (`4m..45m`), strictly enforcing `v(u, d_near) > v(u, d_far) > v_horizon(u)` (`g0005`).
"""

from __future__ import annotations

import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import PipelineConfig
from .geometry import (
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
from .ocr_telemetry import OSDDetectionResult, detect_osd_in_frame
from .video_calibrator import _compute_contiguous_v_bonnet, refine_vanishing_point_ransac
from .vision_models import (
    GeoCalibOutput,
    MapillarySegOutput,
    UniDepthOutput,
    run_geocalib_batch,
    run_mapillary_segmentation_batch,
    run_unidepth_batch,
)

logger = logging.getLogger(__name__)


@dataclass
class PreparedImageChunk:
    paths: list[Path]
    frames_bgr: list[np.ndarray]
    osd_results: list[OSDDetectionResult]
    resolved_profiles: list[str]
    t_start: float


def prepare_images_cpu_chunk(
    image_paths: list[Path | str],
    cfg: PipelineConfig,
    camera_profile: str = "auto",
) -> PreparedImageChunk:
    """Load images and run multi-threaded CPU OSD detection for a chunk (prefetch-friendly)."""
    t0 = time.perf_counter()
    paths = [Path(p) for p in image_paths]

    def _load_and_ocr(p: Path) -> tuple[Path, np.ndarray, OSDDetectionResult, str] | None:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            logger.warning("Skipping unreadable image: %s", p)
            return None
        osd = detect_osd_in_frame(img, cfg, camera_profile=camera_profile)
        prof = osd.detected_camera_profile if camera_profile == "auto" else camera_profile
        return p, img, osd, prof

    n_workers = min(8, max(1, (os.cpu_count() or 4) // 2), max(1, len(paths)))
    if n_workers > 1 and len(paths) >= 3:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            loaded = [r for r in pool.map(_load_and_ocr, paths) if r is not None]
    else:
        loaded = [r for r in (_load_and_ocr(p) for p in paths) if r is not None]

    return PreparedImageChunk(
        paths=[r[0] for r in loaded],
        frames_bgr=[r[1] for r in loaded],
        osd_results=[r[2] for r in loaded],
        resolved_profiles=[r[3] for r in loaded],
        t_start=t0,
    )


def calibrate_prepared_images_chunk(
    chunk: PreparedImageChunk,
    cfg: PipelineConfig,
) -> list[tuple[dict[str, Any], np.ndarray]]:
    """Run batched GPU calibration (`Mask2Former` -> `GeoCalib` -> `UniDepthV2`) on a prefetched chunk."""
    frames_bgr = chunk.frames_bgr
    if not frames_bgr:
        return []

    valid_paths = chunk.paths
    osd_results = chunk.osd_results
    resolved_profiles = chunk.resolved_profiles

    # Stage 2: Batched Mapillary Vistas Mask2Former-Swin-Large (B=4 @ <=1536 px FP16; stays < 6.6 GB physical VRAM)
    seg_results: list[MapillarySegOutput] = run_mapillary_segmentation_batch(frames_bgr, cfg, batch_size=4)

    ego_masks_full: list[np.ndarray] = []
    road_masks_clean: list[np.ndarray] = []
    lane_masks_clean: list[np.ndarray] = []
    v_bonnets: list[int] = []
    heavy_occ_flags: list[bool] = []

    from .geometry import prune_floating_ego_mask_components

    for img, osd, seg in zip(frames_bgr, osd_results, seg_results):
        H, W = img.shape[:2]
        seg_ego_clean = prune_floating_ego_mask_components(
            seg.ego_vehicle_mask, osd_boxes_xyxy=None, frame_bgr=img
        )
        v_bonnets.append(_compute_contiguous_v_bonnet(seg_ego_clean))
        osd_mask = osd.build_osd_mask(
            W, H, pad_x_norm=cfg.osd.mask_pad_x_norm, pad_y_norm=cfg.osd.mask_pad_y_norm
        )
        ego_full = ((seg_ego_clean > 0) | (osd_mask > 0)).astype(np.uint8)
        road_clean = ((seg.road_surface_mask > 0) & (ego_full == 0)).astype(np.uint8)
        lane_clean = ((seg.lane_marking_mask > 0) & (ego_full == 0)).astype(np.uint8)
        ego_masks_full.append(ego_full)
        road_masks_clean.append(road_clean)
        lane_masks_clean.append(lane_clean)

        n_road_px = int(np.count_nonzero(road_clean))
        # Resolution-scaled minimum road pixels (~2500 at 2K, ~1400 at 1080p, ~625 at 720p)
        min_px_scaled = max(
            400,
            int(round(cfg.image_calibrator.min_road_pixels_for_fit * ((W * H) / (2560.0 * 1440.0)))),
        )
        is_heavy = (
            seg.unobstructed_road_ratio < cfg.image_calibrator.heavy_occlusion_min_road_ratio
            or n_road_px < min_px_scaled
        )
        heavy_occ_flags.append(is_heavy)

    # Stage 3: Batched GeoCalib (B=8 via ModelPool) grouped by camera profile
    geo_results: list[GeoCalibOutput | None] = [None] * len(frames_bgr)
    cp_indices = [i for i, prof in enumerate(resolved_profiles) if prof == "cp_f86c"]
    unk_indices = [i for i, prof in enumerate(resolved_profiles) if prof != "cp_f86c"]

    if cp_indices:
        cp_geos = run_geocalib_batch(
            [frames_bgr[i] for i in cp_indices], cfg, prior_hfov_deg=cfg.cp_f86c.hfov_deg, batch_size=8
        )
        for idx, g in zip(cp_indices, cp_geos):
            geo_results[idx] = g
    if unk_indices:
        unk_geos = run_geocalib_batch([frames_bgr[i] for i in unk_indices], cfg, prior_hfov_deg=None, batch_size=8)
        for idx, g in zip(unk_indices, unk_geos):
            geo_results[idx] = g

    # Stage 4: Batched UniDepthV2-vitl14 (B=2 @ resolution_level=9, zero-copy GPU points_3d; < 6.6 GB physical VRAM)
    ud_indices = [i for i, is_heavy in enumerate(heavy_occ_flags) if not is_heavy]
    ud_results: dict[int, UniDepthOutput] = {}
    if ud_indices:
        ud_frames = [frames_bgr[i] for i in ud_indices]
        ud_Ks = [geo_results[i].intrinsics if geo_results[i] is not None else None for i in ud_indices]
        ud_outs = run_unidepth_batch(ud_frames, cfg, intrinsics_list=ud_Ks, batch_size=2, keep_on_gpu=True)
        for idx, ud in zip(ud_indices, ud_outs):
            ud_results[idx] = ud

    # Assemble final calibrated ROI dicts with GPU-vectorized 3D road rotation + BEV IRC check
    results: list[tuple[dict[str, Any], np.ndarray]] = []
    per_img_time = (time.perf_counter() - chunk.t_start) / max(1, len(frames_bgr))

    for i, (img_path, img_bgr) in enumerate(zip(valid_paths, frames_bgr)):
        H, W = img_bgr.shape[:2]
        osd = osd_results[i]
        seg = seg_results[i]
        geo = geo_results[i]
        assert geo is not None
        ego_full = ego_masks_full[i]
        road_clean = road_masks_clean[i]
        lane_clean = lane_masks_clean[i]
        v_bonnet = v_bonnets[i]
        is_heavy = heavy_occ_flags[i]
        profile = resolved_profiles[i]

        K = geo.intrinsics
        v_vp_geo = float(np.clip(geo.v_vp, cfg.geometry.v_vp_norm_min * H, cfg.geometry.v_vp_norm_max * H))
        u_vp_geo = float(np.clip(geo.u_vp, cfg.geometry.u_vp_norm_min * W, cfg.geometry.u_vp_norm_max * W))

        vp_inliers = 0
        if not is_heavy:
            road_corridor_mask = build_road_corridor_mask(road_clean, ego_full)
            v_road_apex = compute_road_apex_v(road_clean)
            # Check if dynamic traffic sits immediately above the road apex (e.g. truck/bus blocking far road)
            apex_blocked = False
            if v_road_apex is not None:
                ay1 = max(0, int(round(v_road_apex - 0.03 * H)))
                ay2 = min(H, int(round(v_road_apex + 0.015 * H)))
                ax1 = max(0, int(round(u_vp_geo - 0.18 * W)))
                ax2 = min(W, int(round(u_vp_geo + 0.18 * W)))
                if ay2 > ay1 and ax2 > ax1:
                    apex_blocked = float(np.mean(seg.dynamic_traffic_mask[ay1:ay2, ax1:ax2] > 0)) >= 0.12
            u_vp, v_vp, vp_inliers = refine_vanishing_point_ransac(
                [img_bgr],
                K,
                ego_full,
                u_vp_geo,
                v_vp_geo,
                v_bonnet,
                cfg,
                road_corridor_mask=road_corridor_mask,
                mode="single_image",
                v_road_apex=v_road_apex,
                apex_blocked_by_traffic=apex_blocked,
            )
        else:
            u_vp, v_vp = u_vp_geo, v_vp_geo

        flags: list[str] = []
        if not osd.has_osd:
            flags.append("no_osd")

        h_cam_m = cfg.geometry.h_cam_nominal_m
        lane_w_est: float | None = None
        lane_w_conf = 0.0
        h_ud_raw: float | None = None
        h_irc_est: float | None = None
        curv_dev: float | None = None
        lambda_align: float | None = None

        if is_heavy:
            flags.append("heavy_occlusion")
            cal_method = "single_image_geocalib_planar_heavy_occlusion"
            conf = float(np.clip(0.42 * geo.confidence, 0.25, 0.50))
            geom = PlanarRoadGeometry(intrinsics=K, u_vp=u_vp, v_vp=v_vp, roll_deg=geo.roll_deg, h_cam_m=h_cam_m)
            iso_polylines = geom.all_iso_distance_polylines(
                cfg.geometry.distance_cutoffs_m, num_points=cfg.geometry.polyline_num_points
            )
        else:
            ud = ud_results[i]
            # Undistort road_clean with the exact same (K, k1) used by run_unidepth_batch so 3D road
            # points, dv_grid, and geom_ud all live in the exact same undistorted (K, u_vp, v_vp) frame!
            road_for_ud = undistort_mask(road_clean, K)
            geom_ud = PlanarRoadGeometry(
                intrinsics=ud.intrinsics,
                u_vp=u_vp,
                v_vp=v_vp,
                roll_deg=geo.roll_deg,
                h_cam_m=1.0,
            )
            h_ud_raw, dv_samples, zg_samples, z_planar_unit = extract_gravity_aligned_road_stats_gpu(
                ud.points_3d,
                road_for_ud,
                geom_ud,
                near_z_range=(10.0, 18.0),
                fallback_z_range=(5.0, 18.0),
            )
            ud.release_gpu()

            # Plausibility check for monocular height (rejects wild rainy-windshield outliers like 6.5m)
            ud_is_plausible = (h_ud_raw is not None) and (0.65 <= h_ud_raw <= 3.50)
            ud_in_nominal = (h_ud_raw is not None) and (1.25 <= h_ud_raw <= 2.10)
            irc_confirmed = False
            irc_ramp_w = 0.0

            # Single-pass Sliced BEV (IPM) IRC lane-width check (zero duplicate cv2.remap!)
            lw_eval: float | None = None
            lw_eval_conf = 0.0
            h_eval = float(h_ud_raw) if ud_in_nominal else cfg.geometry.h_cam_nominal_m
            if cfg.image_calibrator.use_lane_width_prior:
                geom_eval = PlanarRoadGeometry(
                    intrinsics=K, u_vp=u_vp, v_vp=v_vp, roll_deg=geo.roll_deg, h_cam_m=h_eval
                )
                lw_eval, lw_eval_conf = measure_bev_lane_width_m(
                    img_bgr,
                    geom_eval,
                    ego_full,
                    lane_marking_mask=lane_clean,
                    road_mask=road_clean,
                )
                if lw_eval is not None and lw_eval_conf >= 0.35:
                    if ud_in_nominal and 3.40 <= lw_eval <= 3.90:
                        # In-spec IRC confirmation -> keep h_ud_raw untouched and boost confidence!
                        irc_confirmed = True
                        flags.append("irc_lane_width_confirmed")
                    else:
                        # Smooth linear ramp across lw_at_nom in [4.05, 4.40] m eliminates the 0.21m binary
                        # cliff on borderline wide lanes (e.g. g0001) while still ignoring >= 4.40 m shoulders!
                        lw_at_nom = lw_eval * (cfg.geometry.h_cam_nominal_m / h_eval)
                        if lw_at_nom < 4.40:
                            cand_h_irc = h_eval * (3.62 / lw_eval)
                            if 1.40 <= cand_h_irc <= 1.95:
                                h_irc_est = float(cand_h_irc)
                                irc_ramp_w = float(np.clip((4.40 - lw_at_nom) / (4.40 - 4.05), 0.0, 1.0))

            # Combine gravity-aligned UniDepthV2 height + smooth-ramped validated IRC height
            if irc_confirmed and h_ud_raw is not None:
                h_cam_m = float(h_ud_raw)
            elif h_irc_est is not None and ud_is_plausible and irc_ramp_w > 0.0:
                assert h_ud_raw is not None
                if cfg.geometry.h_cam_min_m <= h_ud_raw <= cfg.geometry.h_cam_max_m:
                    w_irc = 0.55 * irc_ramp_w
                    h_cam_m = float(w_irc * h_irc_est + (1.0 - w_irc) * h_ud_raw)
                else:
                    h_cam_m = h_irc_est
                if irc_ramp_w >= 0.25:
                    flags.append("irc_lane_width_calibrated")
            elif h_irc_est is not None and irc_ramp_w >= 0.50:
                h_cam_m = h_irc_est
                flags.append("irc_lane_width_calibrated")
                if h_ud_raw is not None and not ud_is_plausible:
                    flags.append(f"unidepth_scale_outlier_{h_ud_raw:.2f}m")
            elif ud_is_plausible:
                assert h_ud_raw is not None
                h_cam_m = float(np.clip(h_ud_raw, cfg.geometry.h_cam_min_m, cfg.geometry.h_cam_max_m))
                if abs(h_ud_raw - h_cam_m) > 0.15:
                    flags.append(f"h_cam_clamped_from_{h_ud_raw:.2f}m")
            else:
                h_cam_m = cfg.geometry.h_cam_nominal_m
                if h_ud_raw is not None:
                    flags.append(f"unidepth_scale_outlier_{h_ud_raw:.2f}m")
                flags.append("h_cam_nominal_fallback")

            geom = PlanarRoadGeometry(intrinsics=K, u_vp=u_vp, v_vp=v_vp, roll_deg=geo.roll_deg, h_cam_m=h_cam_m)
            # Reuse BEV width via exact linear scaling with h_cam_m (no redundant 2nd cv2.remap!)
            if lw_eval is not None:
                lane_w_est = round(float(lw_eval * (h_cam_m / max(h_eval, 1e-6))), 3)
                lane_w_conf = lw_eval_conf

            # Consistency Safeguard: align lambda over [9, 18] m, check curv_dev over [12, 28] m,
            # and blend immediate near-field tangent [4..14] m when non-planar spline mode is active!
            if ud_is_plausible and dv_samples.size >= 150 and z_planar_unit.size == zg_samples.size:
                z_planar = h_cam_m * z_planar_unit
                align_zone = (z_planar >= 9.0) & (z_planar <= 18.0) & (zg_samples > 1.0)
                align_fb = (z_planar >= 6.0) & (z_planar <= 18.0) & (zg_samples > 1.0)
                if np.count_nonzero(align_zone) >= 60:
                    lambda_align = float(np.median(z_planar[align_zone] / zg_samples[align_zone]))
                elif np.count_nonzero(align_fb) >= 60:
                    lambda_align = float(np.median(z_planar[align_fb] / zg_samples[align_fb]))
                else:
                    all_ok = (z_planar >= 4.0) & (z_planar <= 25.0) & (zg_samples > 1.0)
                    lambda_align = (
                        float(np.median(z_planar[all_ok] / zg_samples[all_ok]))
                        if np.count_nonzero(all_ok) >= 40
                        else 1.0
                    )
                lambda_align = float(np.clip(lambda_align, 0.25, 4.0))
                z_aligned = lambda_align * zg_samples

                mid_zone = (z_planar >= 12.0) & (z_planar <= 28.0) & (z_aligned > 1.0)
                if np.count_nonzero(mid_zone) >= 80:
                    curv_dev = float(np.median(np.abs(z_aligned[mid_zone] - z_planar[mid_zone]) / z_planar[mid_zone]))
                else:
                    curv_dev = 0.0

                if curv_dev < 0.07:
                    # Flat highway confirmed -> exact 3D PlanarRoadGeometry preserves exact yaw/roll/pitch/k1 out to 45m!
                    cal_method = "single_image_unidepth_planar"
                    iso_polylines = geom.all_iso_distance_polylines(
                        cfg.geometry.distance_cutoffs_m, num_points=cfg.geometry.polyline_num_points
                    )
                    conf = float(
                        np.clip(
                            0.50 + 0.30 * geo.confidence
                            + (0.12 if (irc_confirmed or h_irc_est is not None) else 0.0)
                            + (0.06 if vp_inliers >= 8 else 0.0),
                            0.50,
                            0.95,
                        )
                    )
                else:
                    # Genuine vertical hill/gradient curvature detected -> near-field tangent blend + horizon-anchored spline!
                    cal_method = "single_image_unidepth_road_spline"
                    w_blend = np.clip((z_planar - 8.0) / 6.0, 0.0, 1.0)
                    z_target = (1.0 - w_blend) * z_planar + w_blend * z_aligned
                    iso_polylines, fit_q = fit_horizon_anchored_iso_polylines(
                        dv_samples,
                        z_target,
                        geom,
                        cfg.geometry.distance_cutoffs_m,
                        n_bins=cfg.image_calibrator.ground_spline_bins,
                        num_points=cfg.geometry.polyline_num_points,
                        scale_factor=1.0,
                    )
                    conf = float(
                        np.clip(
                            0.45 * fit_q
                            + 0.30 * geo.confidence
                            + (0.12 if (irc_confirmed or h_irc_est is not None) else 0.0)
                            + (0.08 if vp_inliers >= 8 else 0.0),
                            0.45,
                            0.94,
                        )
                    )
            else:
                cal_method = "single_image_geocalib_planar"
                flags.append("planar_fallback")
                iso_polylines = geom.all_iso_distance_polylines(
                    cfg.geometry.distance_cutoffs_m, num_points=cfg.geometry.polyline_num_points
                )
                conf = float(np.clip(0.65 * geo.confidence, 0.35, 0.72))

        horizon_poly = geom.horizon_polyline(num_points=cfg.geometry.polyline_num_points)
        # Mandatory strict monotonicity invariant check (prevents g0005-style 45m/35m inversions!)
        assert_strict_iso_monotonicity(iso_polylines, horizon_poly, W, H)

        roi_dict: dict[str, Any] = {
            "source_path": str(img_path.resolve()),
            "stem": img_path.stem,
            "width": int(W),
            "height": int(H),
            "mode": "single_image",
            "camera_profile": profile,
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
                "u_norm": round(float(u_vp / W), 5),
                "v_norm": round(float(v_vp / H), 5),
            },
            "horizon_polyline": horizon_poly,
            "h_cam_m": round(float(h_cam_m), 3),
            "v_bonnet": int(v_bonnet),
            "v_bonnet_norm": round(float(v_bonnet / H), 5),
            "ego_vehicle_mask": {
                "rle": encode_coco_rle(ego_full),
                "polygons": mask_to_polygons(ego_full),
                "area_ratio": round(float(np.mean(ego_full > 0)), 5),
            },
            "osd": {
                "has_osd": osd.has_osd,
                "boxes_xyxy": osd.osd_boxes_xyxy,
                "sample_text": osd.parsed.raw_text,
                "speed_kmh": osd.parsed.speed_kmh,
                "lat": osd.parsed.lat,
                "lon": osd.parsed.lon,
            },
            "iso_distance_polylines": iso_polylines,
            "diagnostics": {
                "unobstructed_road_ratio": round(float(seg.unobstructed_road_ratio), 4),
                "road_surface_pixels": int(np.count_nonzero(road_clean)),
                "vp_ransac_inliers": int(vp_inliers),
                "unidepth_h_cam_raw": round(float(h_ud_raw), 3) if h_ud_raw is not None else None,
                "irc_h_cam_est": round(float(h_irc_est), 3) if h_irc_est is not None else None,
                "lane_width_check_m": lane_w_est,
                "lane_width_conf": lane_w_conf,
                "unidepth_lambda_align": round(float(lambda_align), 4) if lambda_align is not None else None,
                "midfield_curv_dev": round(float(curv_dev), 4) if curv_dev is not None else None,
            "processing_time_s": round(float(per_img_time), 2),
            },
        }
        results.append((roi_dict, img_bgr))

    return results


def calibrate_images_batch(
    image_paths: list[Path | str],
    cfg: PipelineConfig,
    camera_profile: str = "auto",
) -> list[tuple[dict[str, Any], np.ndarray]]:
    """Calibrate a batch of standalone images using persistent ModelPool + batched GPU inference."""
    chunk = prepare_images_cpu_chunk(image_paths, cfg, camera_profile=camera_profile)
    return calibrate_prepared_images_chunk(chunk, cfg)


def calibrate_single_image(
    image_path: Path | str,
    cfg: PipelineConfig,
    camera_profile: str = "auto",
) -> tuple[dict[str, Any], np.ndarray]:
    res = calibrate_images_batch([image_path], cfg, camera_profile=camera_profile)
    if not res:
        raise RuntimeError(f"Failed to read or calibrate image: {image_path}")
    return res[0]
