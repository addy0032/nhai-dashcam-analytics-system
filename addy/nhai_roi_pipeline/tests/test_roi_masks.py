"""Unit tests for scope-pure `src/roi_masks.py` camera-physics utilities & floating ego-blob pruning."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
import pytest

from src.config import load_config
from src.geometry import (
    PlanarRoadGeometry,
    build_ignore_mask,
    encode_coco_rle,
    fit_horizon_anchored_iso_polylines,
    intrinsics_from_hfov,
    mask_to_polygons,
    prune_floating_ego_mask_components,
)
from src.roi_exporter import render_svg_overlay, render_transparent_overlay_png
from src.roi_masks import (
    CLASS_ROI_REGISTRY,
    apply_ego_neutral_fill,
    build_class_ignore_mask,
    build_multiclass_ignore_masks,
    check_instance_in_class_roi,
    compute_foreground_tile_windows,
    get_class_roi_spec,
    pixel_to_metric_xz,
    slice_ground_marking_strips,
    slice_vertical_wall_bays,
)


def _make_synthetic_roi(
    width: int = 2560,
    height: int = 1440,
    roll_deg: float = 2.8,
    v_vp_norm: float = 0.565,
    h_cam_m: float = 1.88,
    k1: float = -0.055,
    spline_mode: bool = False,
) -> tuple[dict[str, Any], PlanarRoadGeometry]:
    K = intrinsics_from_hfov(width, height, hfov_deg=106.0, k1=k1)
    geom = PlanarRoadGeometry(
        intrinsics=K,
        u_vp=0.50 * width,
        v_vp=v_vp_norm * height,
        roll_deg=roll_deg,
        h_cam_m=h_cam_m,
    )
    cutoffs = [4, 5, 6, 8, 9, 10, 14, 15, 16, 18, 20, 22, 25, 28, 30, 35, 40, 45]
    ego = np.zeros((height, width), dtype=np.uint8)
    ego[int(0.92 * height) :, :] = 1
    hor_poly = geom.horizon_polyline(num_points=48)

    if spline_mode:
        dv_s = np.linspace(18.0, 420.0, 4000)
        z_planar = (geom.h_cam_m * K.fy) / dv_s
        z_curved = z_planar * (1.0 - 0.14 * np.clip((z_planar - 10.0) / 30.0, 0.0, 1.0))
        iso, _ = fit_horizon_anchored_iso_polylines(dv_s, z_curved, geom, cutoffs, num_points=48)
        cal_method = "single_image_unidepth_road_spline"
    else:
        iso = geom.all_iso_distance_polylines(cutoffs, num_points=48)
        cal_method = "video_lk_physics"

    roi_dict: dict[str, Any] = {
        "width": width,
        "height": height,
        "mode": "video",
        "camera_profile": "cp_f86c",
        "calibration_method": cal_method,
        "confidence_score": 0.90,
        "flags": [],
        "intrinsics": K.to_dict(),
        "k1": K.k1,
        "roll_deg": geom.roll_deg,
        "pitch_deg": geom.pitch_deg,
        "yaw_deg": geom.yaw_deg,
        "vanishing_point": {
            "u": geom.u_vp,
            "v": geom.v_vp,
            "u_norm": round(geom.u_vp / width, 5),
            "v_norm": round(geom.v_vp / height, 5),
        },
        "horizon_polyline": hor_poly,
        "h_cam_m": geom.h_cam_m,
        "v_bonnet": int(0.92 * height),
        "v_bonnet_norm": 0.92,
        "ego_vehicle_mask": {
            "rle": encode_coco_rle(ego),
            "polygons": mask_to_polygons(ego),
            "area_ratio": round(float(np.mean(ego > 0)), 5),
        },
        "osd": {
            "has_osd": True,
            "boxes_xyxy": [[16, int(0.94 * height), int(0.54 * width), int(0.99 * height)]],
        },
        "iso_distance_polylines": iso,
    }
    return roi_dict, geom


def test_daytime_class_roi_registry_and_scope_pure_ignore_masks() -> None:
    """Flat surface classes get full-width flat_ground ignore; ALL 3D walls/poles/elevated get ego_only!"""
    assert len(CLASS_ROI_REGISTRY) >= 50
    for rfp_name in (
        "crack_wide_6mm",
        "road_stud",
        "alligator_crack",
        "pothole",
        "lane_line_solid",
        "water_stagnation",
        "edge_drop_step",
        "footpath_surface",
        "lined_drain_corridor",
        "shoulder_vegetation",
        "median_opening_gap",
        "kerb_corridor",
        "cc_barrier",
        "mbcb_w_beam",
        "pgr_railing",
        "antiglare_corridor",
        "avenue_tree_stem",
        "delineator_post",
        "km_boundary_stone",
        "sign_pole_gantry_structure",
        "solar_blinker",
        "bus_shelter",
        "streetlight_pole_assembly",
        "vehicle_truck_bus",
        "commercial_hoarding_billboard",
        "defaced_poster_graffiti_on_furniture",
        "overhanging_foliage_encroachment",
        "luminaire_head",
        "irc_signboard_face",
        "vms_display_board",
        "unauthorized_banner_poster_shopboard",
    ):
        spec = get_class_roi_spec(rfp_name)
        assert spec.mode in ("flat_ground", "3d_footpoint_or_wall", "elevated_3d")
        assert 0.0 <= spec.z_min_m < spec.z_max_m <= 45.0

    roi, geom = _make_synthetic_roi()

    # 1. Flat H=0 surface class (`pothole`, 15m): full-width flat_ground ignore band
    ign_pothole = build_class_ignore_mask(roi, "pothole")
    assert ign_pothole["mode"] == "flat_ground"
    u10, v10, _ = geom.ground_to_pixel(0.0, 10.0)
    u30, v30, _ = geom.ground_to_pixel(0.0, 30.0)
    assert ign_pothole["mask"][int(round(float(v10))), int(round(float(u10)))] == 0
    assert ign_pothole["mask"][int(round(float(v30))), int(round(float(u30)))] == 1

    # 2. 3D walls, raised footpaths, poles, and elevated signboards: ONLY ego_vehicle_mask (zero horizontal band!)
    for cls_3d in ("cc_barrier", "pgr_railing", "footpath_surface", "streetlight_pole_assembly", "vms_display_board"):
        ign_3d = build_class_ignore_mask(roi, cls_3d)
        assert ign_3d["mode"] == "ego_only"
        assert ign_3d["distant_band_polygon"] == []
        # Upper barrier/fence at H=2.0m, Z=18m and sky at y=50 MUST stay 0 (never chopped by horizontal band!)
        uw, vw, okw = geom.world_3d_to_pixel(-6.5, 2.0, 18.0)
        assert bool(okw)
        assert ign_3d["mask"][int(round(float(vw))), int(round(float(uw)))] == 0
        assert ign_3d["mask"][50, 1280] == 0
        # Ego hood at bottom remains masked (1)
        assert ign_3d["mask"][1400, 1280] == 1

    multi = build_multiclass_ignore_masks(
        roi,
        ["crack_wide_6mm", "tar_sealed_crack_joint", "pothole", "cc_barrier", "streetlight_pole_assembly", "vms_display_board"],
    )
    assert np.array_equal(multi["crack_wide_6mm"]["mask"], multi["tar_sealed_crack_joint"]["mask"])
    assert np.array_equal(multi["cc_barrier"]["mask"], multi["streetlight_pole_assembly"]["mask"])
    assert multi["vms_display_board"]["requires_box_footpoint_gate"] is True


def test_3d_footpoint_wall_and_elevated_box_gating() -> None:
    """Verify sky-extending poles, continuous barriers, and mid-air VMS/luminaires gate accurately."""
    roi, geom = _make_synthetic_roi(roll_deg=1.5, v_vp_norm=0.58, h_cam_m=1.85)

    # 1. Sky-extending streetlight pole (`6..40 m`): base at Z=24m, top at y=35 in sky -> IN ROI
    ub_24, vb_24, _ = geom.world_3d_to_pixel(-5.5, 0.0, 24.0)
    ut_24, vt_24, _ = geom.world_3d_to_pixel(-5.5, 9.0, 24.0)
    pole_box_24 = [min(float(ub_24), float(ut_24)) - 12, max(10.0, float(vt_24)), max(float(ub_24), float(ut_24)) + 12, float(vb_24)]
    g24 = check_instance_in_class_roi(roi, "streetlight_pole_assembly", bbox_xyxy=pole_box_24)
    assert g24["in_roi"] is True
    assert math.isclose(g24["z_est_m"], 24.0, rel_tol=0.04)

    # Distant pole at Z=55m (> 40m) -> OUT OF ROI
    ub_55, vb_55, _ = geom.world_3d_to_pixel(-5.5, 0.0, 55.0)
    ut_55, vt_55, _ = geom.world_3d_to_pixel(-5.5, 9.0, 55.0)
    pole_box_55 = [float(ub_55) - 6, float(vt_55), float(ub_55) + 6, float(vb_55)]
    g55 = check_instance_in_class_roi(roi, "streetlight_pole_assembly", bbox_xyxy=pole_box_55)
    assert g55["in_roi"] is False
    assert g55["reason"] == "beyond_z_max"

    # 2. Overhead VMS board (`8..45 m`, H_mount = 5.8 m) floating entirely ABOVE horizon -> IN ROI!
    uv1, vv1, _ = geom.world_3d_to_pixel(-2.0, 6.4, 28.0)
    uv2, vv2, _ = geom.world_3d_to_pixel(2.0, 5.2, 28.0)
    vms_box = [float(uv1), float(vv1), float(uv2), float(vv2)]
    assert vms_box[3] < geom.v_vp
    g_vms_plane = check_instance_in_class_roi(roi, "vms_display_board", bbox_xyxy=vms_box)
    assert g_vms_plane["in_roi"] is True
    assert 22.0 <= g_vms_plane["z_est_m"] <= 35.0

    # Parent gantry / pole support inheritance
    ug_foot, vg_foot, _ = geom.world_3d_to_pixel(-2.0, 0.0, 28.0)
    gantry_det = {
        "class_name": "sign_pole_gantry_structure",
        "bbox_xyxy": [float(ug_foot) - 18, float(vv1), float(ug_foot) + 18, float(vg_foot)],
    }
    g_vms_parent = check_instance_in_class_roi(
        roi, "vms_display_board", bbox_xyxy=vms_box, frame_detections=[gantry_det]
    )
    assert g_vms_parent["in_roi"] is True
    assert g_vms_parent["reason"] == "ok_via_parent_footpoint"
    assert math.isclose(g_vms_parent["z_est_m"], 28.0, rel_tol=0.04)


@pytest.mark.parametrize("spline_mode", [False, True])
def test_pixel_to_metric_xz_planar_and_spline_roundtrip(spline_mode: bool) -> None:
    """`pixel_to_metric_xz` must invert drawn `iso_distance_polylines` within <= 0.15 m on planar & hilly splines."""
    roi, _ = _make_synthetic_roi(roll_deg=-2.4, v_vp_norm=0.68, h_cam_m=1.62, k1=-0.06, spline_mode=spline_mode)
    for z_target in (5.0, 9.0, 15.0, 25.0, 35.0, 45.0):
        pts = np.asarray(roi["iso_distance_polylines"][f"{int(z_target)}m"], dtype=np.float64)
        interior = (pts[:, 1] > 5.0) & (pts[:, 1] < roi["height"] - 8.0)
        sample_pts = pts[interior][::4]
        assert len(sample_pts) >= 4
        _, z_rec, ok = pixel_to_metric_xz(roi, sample_pts[:, 0], sample_pts[:, 1], h_above_road_m=0.0)
        assert np.all(ok)
        max_err = float(np.max(np.abs(z_rec - z_target)))
        assert max_err <= max(0.15, 0.012 * z_target)


def test_dual_metric_slicers_tiles_clean_overlays_and_neutral_fill(tmp_path) -> None:
    """Verify 2.5m wall slicer, 3.0m ground slicer, 1:1 crop windows, neutral fill, and goalpost-free overlays."""
    roi, geom = _make_synthetic_roi(roll_deg=2.5, v_vp_norm=0.58, h_cam_m=1.88)
    W, H = roi["width"], roi["height"]
    cfg = load_config()

    # 1. Dynamic 1:1 foreground crop windows
    t_m2 = compute_foreground_tile_windows(roi, preset="model2_2560x832")
    assert t_m2["tile_wh"] == [2560, 832]
    for x1, y1, x2, y2 in t_m2["windows"]:
        assert (x2 - x1) == 2560 and (y2 - y1) == 832

    t_b2 = compute_foreground_tile_windows(roi, preset="batch2_1024x640", min_x_overlap_px=128)
    assert len(t_b2["windows"]) >= 3

    # 2. 2.5 m vertical wall bay slicer on externally supplied wall mask
    wall_mask = np.zeros((H, W), dtype=np.uint8)
    zs_dense = np.linspace(5.0, 22.5, 80)
    ub, vb, _ = geom.world_3d_to_pixel(np.full_like(zs_dense, -6.5), np.zeros_like(zs_dense), zs_dense)
    ut, vt, _ = geom.world_3d_to_pixel(np.full_like(zs_dense, -6.5), np.full_like(zs_dense, 1.5), zs_dense)
    wall_poly = np.vstack([np.column_stack([ub, vb]), np.column_stack([ut[::-1], vt[::-1]])]).astype(np.int32)
    cv2.fillPoly(wall_mask, [wall_poly], 1)
    bays = slice_vertical_wall_bays(wall_mask, roi, z_min_m=5.0, z_max_m=22.5, step_m=2.5)
    assert len(bays) == 7
    assert all(math.isclose(b["length_m"], 2.5, abs_tol=1e-3) for b in bays)

    # 3. 3.0 m ground marking slicer
    mark_mask = np.zeros((H, W), dtype=np.uint8)
    zm_dense = np.linspace(4.0, 15.0, 70)
    ul1, vl1, _ = geom.world_3d_to_pixel(np.full_like(zm_dense, -1.85), np.zeros_like(zm_dense), zm_dense)
    ul2, vl2, _ = geom.world_3d_to_pixel(np.full_like(zm_dense, -1.65), np.zeros_like(zm_dense), zm_dense)
    mark_poly = np.vstack([np.column_stack([ul1, vl1]), np.column_stack([ul2[::-1], vl2[::-1]])]).astype(np.int32)
    cv2.fillPoly(mark_mask, [mark_poly], 1)
    strips = slice_ground_marking_strips(mark_mask, roi, z_min_m=4.0, z_max_m=15.0, step_m=3.0)
    assert len(strips) == 4

    # 4. In-memory neutral fill
    synth_img = np.full((H, W, 3), 112, dtype=np.uint8)
    synth_img[int(0.95 * H) : int(0.98 * H), 40:600] = 255
    cleaned = apply_ego_neutral_fill(synth_img, roi)
    assert float(np.max(cleaned[int(0.95 * H) : int(0.98 * H), 40:600])) < 130.0
    assert int(synth_img[int(0.96 * H), 100, 0]) == 255

    # 5. Clean full-width 2D overlay rendering (zero wing_left / wing_right / goalpost brackets)
    ov = render_transparent_overlay_png(roi, cfg, highlight_only=True)
    assert ov.shape == (H, W, 4)
    svg_p = render_svg_overlay(roi, cfg, tmp_path / "clean.svg", highlight_only=True)
    svg_txt = svg_p.read_text(encoding="utf-8")
    assert "wing_left" not in svg_txt and "wing_right" not in svg_txt
    assert 'id="guide_5m"' in svg_txt and 'id="guide_35m"' in svg_txt


def test_prune_floating_ego_mask_components_purges_0000023_and_0000035_blobs() -> None:
    """Floating right-asphalt blobs (`0000023`) & detached corner grazes (`0000035`) must be purged!"""
    W, H = 2560, 1440
    osd_boxes = [[10, 1356, 1403, 1435]]

    # Case 1 (`0000023`): main hood + disconnected floating right-edge asphalt blob (`y = 1118..1260 < H - 3`)
    m23 = np.zeros((H, W), dtype=np.uint8)
    m23[1280:H, 0:W] = 1
    m23[1118:1260, 2475:W] = 1
    clean23 = prune_floating_ego_mask_components(m23, osd_boxes_xyxy=osd_boxes)
    assert np.all(clean23[1280:H, 0:W] == 1)
    assert int(np.count_nonzero(clean23[1118:1260, 2475:W])) == 0

    # Case 2 (`0000035`): tapered main hood (`x = 0..2220` at top, `0..2440` at bottom) + top-left pole shadow
    # + detached hollow right-asphalt blob (`x = 2270..2560, y = 1210..1440` grazing H-1 over 96 px)
    m35 = np.zeros((H, W), dtype=np.uint8)
    m35[1275:H, 0:2220] = 1
    m35[1380:H, 2220:2440] = 1
    m35[0:78, 0:72] = 1
    m35[1210:1360, 2270:W] = 1
    m35[1360:H, 2464:W] = 1
    clean35 = prune_floating_ego_mask_components(m35, osd_boxes_xyxy=osd_boxes)
    assert np.all(clean35[1275:H, 0:2220] == 1)
    assert int(np.count_nonzero(clean35[0:78, 0:72])) == 0
    assert int(np.count_nonzero(clean35[1210:H, 2450:W])) == 0

    # Case 3 (Hoodless clip `0000016` / `0000028`): OSD + solid bottom-right corner cowl stays 100% intact!
    m_hoodless = np.zeros((H, W), dtype=np.uint8)
    m_hoodless[1356:1438, 10:1403] = 1
    m_hoodless[1345:H, 1850:W] = 1
    clean_hl = prune_floating_ego_mask_components(m_hoodless, osd_boxes_xyxy=osd_boxes)
    assert np.array_equal(clean_hl, m_hoodless)
