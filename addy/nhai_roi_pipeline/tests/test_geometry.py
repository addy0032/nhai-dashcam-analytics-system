"""Unit tests for camera geometry, sign conventions, 2K<->1080p scaling invariance, and ignore masks."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from src.geometry import (
    CameraIntrinsics,
    PlanarRoadGeometry,
    assert_nearfield_planar_consistency,
    assert_strict_iso_monotonicity,
    build_ignore_mask,
    decode_coco_rle,
    distort_normalized,
    encode_coco_rle,
    fit_horizon_anchored_iso_polylines,
    intrinsics_from_hfov,
    iso_polylines_from_depth_surface,
    mask_to_polygons,
    undistort_normalized,
)


def test_cp_f86c_intrinsics_resolution_scaling() -> None:
    """CP-F86C 106 deg HFoV must scale focal length linearly across 2K, 1080p, and 4K."""
    k_2k = intrinsics_from_hfov(2560, 1440, hfov_deg=106.0)
    k_1080 = intrinsics_from_hfov(1920, 1080, hfov_deg=106.0)
    k_4k = intrinsics_from_hfov(3840, 2160, hfov_deg=106.0)

    assert math.isclose(k_2k.fx, 964.55, abs_tol=0.1)
    assert math.isclose(k_1080.fx, 723.41, abs_tol=0.1)
    assert math.isclose(k_2k.fx / 2560.0, k_1080.fx / 1920.0, rel_tol=1e-6)
    assert math.isclose(k_2k.fx / 2560.0, k_4k.fx / 3840.0, rel_tol=1e-6)
    assert math.isclose(k_2k.hfov_deg(), 106.0, abs_tol=1e-5)
    assert math.isclose(k_1080.hfov_deg(), 106.0, abs_tol=1e-5)


def test_radial_distortion_roundtrip() -> None:
    """Simple-radial distort and undistort must invert accurately across normal FOV."""
    rng = np.random.default_rng(42)
    x_n = rng.uniform(-0.8, 0.8, size=200)
    y_n = rng.uniform(-0.5, 0.5, size=200)
    for k1 in (-0.18, -0.05, 0.0, 0.08):
        x_d, y_d = distort_normalized(x_n, y_n, k1)
        x_rec, y_rec = undistort_normalized(x_d, y_d, k1)
        assert np.allclose(x_rec, x_n, atol=1e-6)
        assert np.allclose(y_rec, y_n, atol=1e-6)


@pytest.mark.parametrize("v_vp_norm", [0.45, 0.58, 0.72, 0.83])
@pytest.mark.parametrize("k1", [0.0, -0.10])
def test_depth_sign_convention_and_monotonicity(v_vp_norm: float, k1: float) -> None:
    """With v increasing downward: Z(v) -> +inf as v -> v_vp+, and Z(v) decreases monotonically down to H."""
    W, H = 2560, 1440
    K = intrinsics_from_hfov(W, H, hfov_deg=106.0, k1=k1)
    u_vp = W * 0.50
    v_vp = H * v_vp_norm
    geom = PlanarRoadGeometry(intrinsics=K, u_vp=u_vp, v_vp=v_vp, roll_deg=0.0, h_cam_m=1.60)

    # Above or at horizon must be invalid / +inf
    _, z_sky, valid_sky = geom.pixel_to_ground(u_vp, v_vp - 10.0, is_undistorted=True)
    _, z_hor, valid_hor = geom.pixel_to_ground(u_vp, v_vp, is_undistorted=True)
    assert not bool(valid_sky) and math.isinf(float(z_sky))
    assert not bool(valid_hor) and math.isinf(float(z_hor))

    # Very close below horizon -> very large positive Z
    _, z_near_hor, valid_nh = geom.pixel_to_ground(u_vp, v_vp + 0.5, is_undistorted=True)
    assert bool(valid_nh) and float(z_near_hor) > 500.0

    # Strictly monotonically decreasing from v_vp + 5 down to H - 1
    vs = np.linspace(v_vp + 5.0, H - 1.0, 200)
    us = np.full_like(vs, u_vp)
    _, zs, valid = geom.pixel_to_ground(us, vs, is_undistorted=True)
    assert np.all(valid)
    assert np.all(np.isfinite(zs))
    assert np.all(np.diff(zs) < 0.0), "Z(v) must strictly decrease as v increases downward!"

    # Also verify exact roundtrip pixel -> ground -> pixel with distortion
    x_g, z_g, v_g = geom.pixel_to_ground(u_vp + 150.0, v_vp + 120.0, is_undistorted=False)
    assert bool(v_g)
    u_back, v_back, ok_back = geom.ground_to_pixel(x_g, z_g, apply_distortion=True)
    assert bool(ok_back)
    assert math.isclose(float(u_back), u_vp + 150.0, abs_tol=1e-4)
    assert math.isclose(float(v_back), v_vp + 120.0, abs_tol=1e-4)


def test_roll_tilt_horizon_and_iso_lines() -> None:
    """Positive roll_deg tilts both horizon and iso-distance lines downward toward the right edge."""
    W, H = 1920, 1080
    K = intrinsics_from_hfov(W, H, hfov_deg=106.0, k1=0.0)
    geom = PlanarRoadGeometry(intrinsics=K, u_vp=W * 0.5, v_vp=H * 0.60, roll_deg=4.5, h_cam_m=1.55)

    v_left = float(geom.horizon_v_undistorted(0.0))
    v_right = float(geom.horizon_v_undistorted(W - 1.0))
    expected_delta = (W - 1.0) * math.tan(math.radians(4.5))
    assert math.isclose(v_right - v_left, expected_delta, rel_tol=1e-4)

    poly_20m = geom.iso_distance_polyline(20.0, num_points=32)
    assert len(poly_20m) == 32
    # Right side of 20m line must also be lower (larger v) than left side under +4.5 deg roll
    assert poly_20m[-1][1] > poly_20m[0][1] + 50.0
    # Every point on 20m polyline must back-project to Z ~= 20.0 m
    arr = np.asarray(poly_20m)
    _, zs, valids = geom.pixel_to_ground(arr[:, 0], arr[:, 1], is_undistorted=False)
    assert np.all(valids)
    assert np.allclose(zs, 20.0, atol=0.15)


def test_normalized_2k_vs_1080p_scaling_invariance() -> None:
    """A 2K calibration and its 1080p scaled equivalent must yield identical normalized geometry & iso-lines."""
    cutoffs = [4, 5, 6, 8, 9, 10, 14, 15, 16, 18, 20, 22, 25, 28, 30, 35, 40, 45]
    k_2k = intrinsics_from_hfov(2560, 1440, hfov_deg=106.0, k1=-0.08)
    geom_2k = PlanarRoadGeometry(
        intrinsics=k_2k,
        u_vp=2560 * 0.495,
        v_vp=1440 * 0.64,
        roll_deg=-1.8,
        h_cam_m=1.62,
    )
    geom_1080 = geom_2k.scaled_to(1920, 1080)

    assert math.isclose(geom_2k.pitch_deg, geom_1080.pitch_deg, abs_tol=1e-5)
    assert math.isclose(geom_2k.yaw_deg, geom_1080.yaw_deg, abs_tol=1e-5)
    assert math.isclose(geom_2k.h_cam_m, geom_1080.h_cam_m, abs_tol=1e-6)

    iso_2k = geom_2k.all_iso_distance_polylines(cutoffs, num_points=48)
    iso_1080 = geom_1080.all_iso_distance_polylines(cutoffs, num_points=48)

    for z in cutoffs:
        key = f"{z}m"
        p2 = np.asarray(iso_2k[key], dtype=np.float64)
        p1 = np.asarray(iso_1080[key], dtype=np.float64)
        assert p2.shape == p1.shape
        if p2.size > 0:
            p2_norm = np.column_stack([p2[:, 0] / 2560.0, p2[:, 1] / 1440.0])
            p1_norm = np.column_stack([p1[:, 0] / 1920.0, p1[:, 1] / 1080.0])
            assert np.allclose(p2_norm, p1_norm, atol=1e-3), f"Mismatch at {key}"


def test_iso_polylines_from_depth_surface() -> None:
    """Depth-surface contour extractor must recover exact planar distances."""
    W, H = 640, 360
    K = intrinsics_from_hfov(W, H, hfov_deg=106.0, k1=0.0)
    geom = PlanarRoadGeometry(intrinsics=K, u_vp=W * 0.5, v_vp=H * 0.55, roll_deg=0.0, h_cam_m=1.6)
    uu, vv = np.meshgrid(np.arange(W), np.arange(H))
    _, z_map, _ = geom.pixel_to_ground(uu, vv, is_undistorted=True)

    polylines = iso_polylines_from_depth_surface(
        z_map, [10.0, 20.0, 35.0], v_horizon_fn=geom.horizon_v_undistorted, num_points=24
    )
    for z in (10.0, 20.0, 35.0):
        pts = np.asarray(polylines[f"{int(z)}m"])
        assert len(pts) >= 16
        _, zs, valid = geom.pixel_to_ground(pts[:, 0], pts[:, 1], is_undistorted=True)
        assert np.all(valid)
        assert np.allclose(zs, z, atol=0.35)


def test_coco_rle_roundtrip_and_build_ignore_mask() -> None:
    """COCO RLE encoding and build_ignore_mask must produce valid binary masks and non-degenerate polygons."""
    W, H = 1920, 1080
    K = intrinsics_from_hfov(W, H, hfov_deg=106.0, k1=-0.04)
    geom = PlanarRoadGeometry(intrinsics=K, u_vp=W * 0.5, v_vp=H * 0.62, roll_deg=1.0, h_cam_m=1.58)

    # Synthetic bonnet mask at bottom 12%
    ego_mask = np.zeros((H, W), dtype=np.uint8)
    ego_mask[int(H * 0.88) :, :] = 1
    rle = encode_coco_rle(ego_mask)
    decoded = decode_coco_rle(rle)
    assert np.array_equal(ego_mask, decoded)

    cutoffs = [4, 5, 6, 8, 9, 10, 14, 15, 16, 18, 20, 22, 25, 28, 30, 35, 40, 45]
    roi_dict = {
        "width": W,
        "height": H,
        "intrinsics": K.to_dict(),
        "k1": K.k1,
        "roll_deg": geom.roll_deg,
        "pitch_deg": geom.pitch_deg,
        "vanishing_point": {"u": geom.u_vp, "v": geom.v_vp, "u_norm": 0.5, "v_norm": 0.62},
        "h_cam_m": geom.h_cam_m,
        "ego_vehicle_mask": {
            "rle": rle,
            "polygons": mask_to_polygons(ego_mask),
        },
        "iso_distance_polylines": geom.all_iso_distance_polylines(cutoffs),
    }

    ign = build_ignore_mask(roi_dict, z_max_m=20.0)
    mask = ign["mask"]
    assert mask.shape == (H, W)
    assert mask.dtype == np.uint8
    # Ego bonnet region must be 100% ignored
    assert np.all(mask[int(H * 0.90) :, W // 4 : 3 * W // 4] == 1)
    # Near-field road (e.g., 10 m, between bonnet and 20 m line) must NOT be ignored
    u_10, v_10, _ = geom.ground_to_pixel(0.0, 10.0)
    assert mask[int(round(float(v_10))), int(round(float(u_10)))] == 0
    # Far-field road (e.g., 35 m, beyond 20 m line) MUST be ignored
    u_35, v_35, _ = geom.ground_to_pixel(0.0, 35.0)
    assert mask[int(round(float(v_35))), int(round(float(u_35)))] == 1
    # Polygons must be non-empty, closed (>= 3 vertices), with positive area and within bounds
    assert len(ign["polygons"]) >= 2
    for poly in ign["polygons"]:
        assert len(poly) >= 3
        pts = np.asarray(poly, dtype=np.float32)
        assert cv2.contourArea(pts) > 100.0
        assert np.all(pts[:, 0] >= 0) and np.all(pts[:, 0] <= W)
        assert np.all(pts[:, 1] >= 0) and np.all(pts[:, 1] <= H)


def test_horizon_anchored_spline_and_strict_monotonicity() -> None:
    """Horizon-anchored spline must satisfy strict v(d_near) > v(d_far) > v_horizon across all 4m..45m."""
    W, H = 1280, 720
    K = intrinsics_from_hfov(W, H, hfov_deg=106.0, k1=-0.05)
    geom = PlanarRoadGeometry(intrinsics=K, u_vp=W * 0.5, v_vp=H * 0.74, roll_deg=0.5, h_cam_m=1.60)
    cutoffs = [4, 5, 6, 8, 9, 10, 14, 15, 16, 18, 20, 22, 25, 28, 30, 35, 40, 45]

    # Simulate road observations ONLY between 6m and 26m (just like g0005!) -> 35m and 45m must extrapolate cleanly!
    dv_samples = np.linspace(25.0, 180.0, 4000)
    zg_samples = (geom.h_cam_m * K.fy) / dv_samples
    hor_poly = geom.horizon_polyline(num_points=48)

    iso_polys, fit_q = fit_horizon_anchored_iso_polylines(dv_samples, zg_samples, geom, cutoffs, num_points=48)
    assert fit_q > 0.85
    for k in ("10m", "15m", "20m", "25m", "35m", "45m"):
        assert len(iso_polys[k]) >= 16, f"Missing extrapolated polyline for {k}"

    # Must pass strict monotonicity invariant!
    assert_strict_iso_monotonicity(iso_polys, hor_poly, W, H)

    # Deliberately invert 45m below 10m -> must raise AssertionError!
    broken = dict(iso_polys)
    broken["45m"] = [[p[0], p[1] + 40.0] for p in iso_polys["10m"]]
    with pytest.raises(AssertionError, match="monotonicity violated"):
        assert_strict_iso_monotonicity(broken, hor_poly, W, H)


def test_nearfield_planar_consistency_and_distorted_ignore_horizon() -> None:
    """Near-field planar consistency must pass on aligned geometry and catch 1.7x upward compression."""
    W, H = 2560, 1440
    K = intrinsics_from_hfov(W, H, hfov_deg=106.0, k1=-0.08)
    geom = PlanarRoadGeometry(intrinsics=K, u_vp=W * 0.5, v_vp=H * 0.69, roll_deg=1.5, h_cam_m=1.55)
    cutoffs = [4, 5, 6, 8, 9, 10, 14, 15, 16, 18, 20, 22, 25, 28, 30, 35, 40, 45]
    hor_poly = geom.horizon_polyline(num_points=48)
    iso = geom.all_iso_distance_polylines(cutoffs, num_points=48)

    roi_ok = {
        "width": W,
        "height": H,
        "intrinsics": K.to_dict(),
        "k1": K.k1,
        "roll_deg": geom.roll_deg,
        "vanishing_point": {"u": geom.u_vp, "v": geom.v_vp},
        "horizon_polyline": hor_poly,
        "h_cam_m": geom.h_cam_m,
        "ego_vehicle_mask": {"rle": encode_coco_rle(np.zeros((H, W), dtype=np.uint8)), "polygons": []},
        "iso_distance_polylines": iso,
    }
    assert_nearfield_planar_consistency(roi_ok, tol_rel=0.08)

    # Verify full-width flat-ground build_ignore_mask uses distorted horizon_polyline at left border (u=0)
    ign_flat = build_ignore_mask(roi_ok, z_max_m=20.0, horizon_margin_norm=0.015)
    top_left_v = ign_flat["distant_band_polygon"][0][1]
    expected_v_top = max(0.0, hor_poly[0][1] - 0.015 * H)
    assert math.isclose(top_left_v, expected_v_top, abs_tol=1.5)
    assert len(ign_flat["distant_band_polygon"]) >= 8

    # Compress 9m/10m upward by 1.7x (old fy_ratio bug) -> MUST fail consistency assertion!
    v_h = geom.v_vp
    iso_compressed = dict(iso)
    for k in ("9m", "10m"):
        iso_compressed[k] = [[p[0], v_h + (p[1] - v_h) / 1.75] for p in iso[k]]
    roi_bad = dict(roi_ok, iso_distance_polylines=iso_compressed)
    with pytest.raises(AssertionError, match="Near-field planar consistency violated"):
        assert_nearfield_planar_consistency(roi_bad, tol_rel=0.08)


def test_bottom_border_secant_chord_negative_roll_and_k1() -> None:
    """Negative roll + negative k1 dipping 4m below H-1 must never bridge a secant chord above 5m."""
    W, H = 2560, 1440
    cutoffs = [4, 5, 6, 8, 9, 10, 14, 15, 16, 18, 20, 22, 25, 28, 30, 35, 40, 45]
    # Reproduces Ramban-Banihal clip #138 geometry (low horizon + negative roll + negative barrel distortion)
    for roll_deg, v_vp_norm, h_cam, k1 in (
        (-3.4, 0.745, 1.55, -0.068),
        (-4.5, 0.735, 1.62, -0.068),
        (-3.3, 0.720, 1.68, -0.085),
    ):
        K = intrinsics_from_hfov(W, H, hfov_deg=106.0, k1=k1)
        geom = PlanarRoadGeometry(
            intrinsics=K,
            u_vp=W * 0.48,
            v_vp=H * v_vp_norm,
            roll_deg=roll_deg,
            h_cam_m=h_cam,
        )
        hor = geom.horizon_polyline(num_points=48)
        iso = geom.all_iso_distance_polylines(cutoffs, num_points=48)
        assert_strict_iso_monotonicity(iso, hor, W, H)

        # Also test horizon-anchored spline path with the same negative roll + negative k1
        dv_samples = np.linspace(25.0, 340.0, 4000)
        zg_samples = (geom.h_cam_m * K.fy) / dv_samples
        iso_sp, _ = fit_horizon_anchored_iso_polylines(dv_samples, zg_samples, geom, cutoffs, num_points=48)
        assert_strict_iso_monotonicity(iso_sp, hor, W, H)
