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
    encode_coco_rle,
    extract_gravity_aligned_road_stats_gpu,
    fit_horizon_anchored_iso_polylines,
    mask_to_polygons,
    measure_bev_lane_width_m,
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

    # Stage 2: Batched Mapillary Vistas Mask2Former-Swin-Large (B=4 @ <=1536 px FP16)
    seg_results: list[MapillarySegOutput] = run_mapillary_segmentation_batch(frames_bgr, cfg, batch_size=4)

    ego_masks_full: list[np.ndarray] = []
    road_masks_clean: list[np.ndarray] = []
    lane_masks_clean: list[np.ndarray] = []
    v_bonnets: list[int] = []
    heavy_occ_flags: list[bool] = []

    for img, osd, seg in zip(frames_bgr, osd_results, seg_results):
        H, W = img.shape[:2]
        v_bonnets.append(_compute_contiguous_v_bonnet(seg.ego_vehicle_mask))
        osd_mask = osd.build_osd_mask(
            W, H, pad_x_norm=cfg.osd.mask_pad_x_norm, pad_y_norm=cfg.osd.mask_pad_y_norm
        )
        ego_full = ((seg.ego_vehicle_mask > 0) | (osd_mask > 0)).astype(np.uint8)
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

    # Stage 4: Batched UniDepthV2-vitl14 (B=2 @ resolution_level=9) ONLY for non-heavy-occlusion images
    ud_indices = [i for i, is_heavy in enumerate(heavy_occ_flags) if not is_heavy]
    ud_results: dict[int, UniDepthOutput] = {}
    if ud_indices:
        ud_frames = [frames_bgr[i] for i in ud_indices]
        ud_Ks = [geo_results[i].intrinsics if geo_results[i] is not None else None for i in ud_indices]
        ud_outs = run_unidepth_batch(ud_frames, cfg, intrinsics_list=ud_Ks, batch_size=2)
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
            u_vp, v_vp, vp_inliers = refine_vanishing_point_ransac(
                [img_bgr], K, ego_full, u_vp_geo, v_vp_geo, v_bonnet, cfg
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
            # Construct exact 3D camera-to-road rotation in UniDepthV2's own ray frame (`ud.intrinsics`)
            # so `h_i = P_cam . n_road_down` and `Z_ground_i = P_cam . z_road_forward` are 100% pitch/roll-aligned!
            geom_ud = PlanarRoadGeometry(
                intrinsics=ud.intrinsics,
                u_vp=u_vp,
                v_vp=v_vp,
                roll_deg=geo.roll_deg,
                h_cam_m=1.0,
            )
            h_ud_raw, dv_samples, zg_samples = extract_gravity_aligned_road_stats_gpu(
                ud.points_3d, road_clean, geom_ud, near_z_range=(5.0, 18.0)
            )

            # Independent metric BEV (IPM) IRC 3.50 m lane-width measurement using Mapillary lane_marking_mask
            if cfg.image_calibrator.use_lane_width_prior:
                geom_ref = PlanarRoadGeometry(
                    intrinsics=K,
                    u_vp=u_vp,
                    v_vp=v_vp,
                    roll_deg=geo.roll_deg,
                    h_cam_m=cfg.geometry.h_cam_nominal_m,
                )
                lane_w_at_ref, lane_w_conf = measure_bev_lane_width_m(
                    img_bgr,
                    geom_ref,
                    ego_full,
                    lane_marking_mask=lane_clean,
                    road_mask=road_clean,
                )
                if lane_w_at_ref is not None and lane_w_conf >= 0.35:
                    cand_h_irc = cfg.geometry.h_cam_nominal_m * (cfg.geometry.irc_lane_width_m / lane_w_at_ref)
                    if cfg.geometry.h_cam_min_m <= cand_h_irc <= cfg.geometry.h_cam_max_m:
                        h_irc_est = float(cand_h_irc)

            # Fuse gravity-aligned UniDepthV2 height + physical IRC 3.50m lane-width height.
            # Reject wildly unphysical monocular depth scale outliers (e.g., raindrops on windshield -> 6.5m!).
            ud_is_plausible = (h_ud_raw is not None) and (0.65 <= h_ud_raw <= 3.50)
            if h_irc_est is not None and ud_is_plausible:
                assert h_ud_raw is not None
                if cfg.geometry.h_cam_min_m <= h_ud_raw <= cfg.geometry.h_cam_max_m:
                    h_cam_m = float(0.65 * h_irc_est + 0.35 * h_ud_raw)
                else:
                    h_cam_m = h_irc_est
                flags.append("irc_lane_width_calibrated")
            elif h_irc_est is not None:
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
            # Re-report measured lane width at final calibrated h_cam_m for transparent QA diagnostics
            if cfg.image_calibrator.use_lane_width_prior:
                lane_w_est, lane_w_conf = measure_bev_lane_width_m(
                    img_bgr, geom, ego_full, lane_marking_mask=lane_clean, road_mask=road_clean
                )

            if ud_is_plausible and h_ud_raw is not None and dv_samples.size >= 150:
                # Convert UniDepthV2's road Z_ground (predicted under ud.intrinsics.fy and h_ud_raw)
                # into the calibrated camera's exact metric scale (K.fy and h_cam_m):
                #   Z_true(dv) / Z_ud(dv) = (h_cam_m / h_ud_raw) * (K.fy / ud.intrinsics.fy)
                # Preserves true non-planar road curvature while matching exact pinhole focal & height scale!
                fy_ratio = K.fy / max(ud.intrinsics.fy, 1.0)
                scale_factor = float(np.clip((h_cam_m / h_ud_raw) * fy_ratio, 0.25, 2.00))
                iso_polylines, fit_q = fit_horizon_anchored_iso_polylines(
                    dv_samples,
                    zg_samples,
                    geom,
                    cfg.geometry.distance_cutoffs_m,
                    n_bins=cfg.image_calibrator.ground_spline_bins,
                    num_points=cfg.geometry.polyline_num_points,
                    scale_factor=scale_factor,
                )
                cal_method = "single_image_unidepth_road_spline"
                conf = float(
                    np.clip(
                        0.45 * fit_q
                        + 0.30 * geo.confidence
                        + (0.12 if h_irc_est is not None else 0.0)
                        + (0.08 if vp_inliers >= 10 else 0.0),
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
