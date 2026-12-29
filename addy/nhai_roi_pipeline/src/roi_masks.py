"""Pure Camera-Physics ROI Utilities for NHAI Domains A-E (31 Daytime Categories).

Scope-Pure Module 1 Contract (zero image-edge lateral seam heuristics):
1. `CLASS_ROI_REGISTRY` & `get_class_roi_spec` (`flat_ground` vs `3d_footpoint_or_wall` vs `elevated_3d`).
2. `build_class_ignore_mask` & `build_multiclass_ignore_masks`:
   - `flat_ground` (`H = 0` Model 2 surface classes): full-width `build_ignore_mask(roi_dict, spec.z_max_m)`.
   - `3d_footpoint_or_wall` & `elevated_3d` (all 3D barriers, walls, footpaths, kerbs, poles, gantries,
     furniture, vehicles, and elevated boards/luminaires/foliage): **ONLY `ego_vehicle_mask`** at the
     pixel level — never placing a horizontal ignore band over barriers, fences, poles, or sky!
3. `pixel_to_metric_xz`: spline-consistent 2D -> 3D road projection (`< 0.05 m` roundtrip on both
   planar and `UniDepthV2` hilly splines).
4. `check_instance_in_class_roi`: pure 3D footpoint / bottom-contour / parent-pole / `mount_height_m`
   plane metric distance gating.
5. `compute_foreground_tile_windows`: dynamic `1:1` foreground crop positioning (`model2_2560x832`,
   `batch2_1024x640`).
6. `slice_vertical_wall_bays` (`2.5 m`) & `slice_ground_marking_strips` (`3.0 m`): metric slicers
   operating purely on externally supplied segmentation masks from downstream Model 1.
7. `apply_ego_neutral_fill`: in-memory road-median neutral fill for `ego_vehicle_mask` / white OSD text.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator

from .geometry import (
    PlanarRoadGeometry,
    _interpolate_iso_polyline,
    build_ignore_mask,
    decode_coco_rle,
    encode_coco_rle,
    geometry_from_roi_dict,
    mask_to_polygons,
    polygons_to_mask,
    undistort_normalized,
    undistort_pixels,
)

__all__ = [
    "ClassROISpec",
    "CLASS_ROI_REGISTRY",
    "CLASS_ROI_ALIASES",
    "get_class_roi_spec",
    "pixel_to_metric_xz",
    "build_class_ignore_mask",
    "build_multiclass_ignore_masks",
    "check_instance_in_class_roi",
    "compute_foreground_tile_windows",
    "slice_vertical_wall_bays",
    "slice_ground_marking_strips",
    "apply_ego_neutral_fill",
]


# ---------------------------------------------------------------------------
# 1. Canonical Daytime CLASS_ROI_REGISTRY (All 31 Daytime RFP Domains A-E)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ClassROISpec:
    """Metric distance & 3D spatial ROI contract for a daytime NHAI atomic class."""

    z_min_m: float
    z_max_m: float
    mode: str  # "flat_ground" | "3d_footpoint_or_wall" | "elevated_3d"
    height_max_m: float = 0.0
    mount_height_m: float = 0.0
    parent_support_classes: tuple[str, ...] = ()
    is_continuous_corridor: bool = False


def _init_class_roi_registry() -> dict[str, ClassROISpec]:
    reg: dict[str, ClassROISpec] = {}

    def _add(
        names: tuple[str, ...],
        z_min: float,
        z_max: float,
        mode: str,
        height_max_m: float = 0.0,
        mount_height_m: float = 0.0,
        parents: tuple[str, ...] = (),
        is_continuous_corridor: bool = False,
    ) -> None:
        spec = ClassROISpec(
            z_min_m=float(z_min),
            z_max_m=float(z_max),
            mode=mode,
            height_max_m=float(height_max_m),
            mount_height_m=float(mount_height_m),
            parent_support_classes=parents,
            is_continuous_corridor=bool(is_continuous_corridor),
        )
        for nm in names:
            reg[nm] = spec

    # Mode 1: flat_ground (H = 0 m flat road surface classes for Model 2)
    _add(("crack_wide_6mm", "tar_sealed_crack_joint"), 0.0, 9.0, "flat_ground")
    _add(("road_stud",), 0.0, 10.0, "flat_ground")
    _add(("alligator_crack",), 0.0, 14.0, "flat_ground")
    _add(
        (
            "pothole",
            "repaired_asphalt_patch",
            "rutting_trough",
            "lane_line_dashed",
            "lane_line_solid",
            "edge_line",
            "zebra_crossing",
            "road_arrow_symbol",
            "rumble_strip",
            "speed_breaker_marking",
        ),
        0.0,
        15.0,
        "flat_ground",
    )
    _add(
        ("water_stagnation", "wet_asphalt", "garbage_litter_pile", "silt_sand_accumulation"),
        0.0,
        20.0,
        "flat_ground",
    )

    # Mode 2A: 3d_footpoint_or_wall — continuous roadside corridors, footpaths, drains, kerbs, barriers & fences
    _add(
        ("edge_drop_step", "shoulder_uneven_heave"),
        4.0,
        16.0,
        "3d_footpoint_or_wall",
        height_max_m=0.45,
        is_continuous_corridor=True,
    )
    _add(
        ("footpath_surface", "footpath_damaged_patch"),
        4.0,
        18.0,
        "3d_footpoint_or_wall",
        height_max_m=0.45,
        is_continuous_corridor=True,
    )
    _add(
        ("rain_cut_erosion", "lined_drain_corridor", "drain_slab_damaged", "drain_slab_missing_gap"),
        4.0,
        20.0,
        "3d_footpoint_or_wall",
        height_max_m=0.45,
        is_continuous_corridor=True,
    )
    _add(
        ("shoulder_vegetation", "median_plantation_bed"),
        4.0,
        22.0,
        "3d_footpoint_or_wall",
        height_max_m=0.45,
        is_continuous_corridor=True,
    )
    _add(("median_opening_gap",), 5.0, 30.0, "3d_footpoint_or_wall", height_max_m=0.45, is_continuous_corridor=True)
    _add(
        ("temporary_diversion_throat",),
        5.0,
        35.0,
        "3d_footpoint_or_wall",
        height_max_m=0.45,
        is_continuous_corridor=True,
    )
    _add(("kerb_corridor",), 4.0, 22.0, "3d_footpoint_or_wall", height_max_m=0.45, is_continuous_corridor=True)
    _add(
        ("kerb_damaged", "kerb_paint_faded", "kerb_paint_good", "kerb_unpainted_raw"),
        4.0,
        20.0,
        "3d_footpoint_or_wall",
        height_max_m=0.45,
        is_continuous_corridor=True,
    )
    _add(
        ("barrier_paint_good", "barrier_paint_faded", "unpainted_by_design"),
        4.0,
        22.0,
        "3d_footpoint_or_wall",
        height_max_m=2.40,
        is_continuous_corridor=True,
    )
    _add(
        (
            "cc_barrier",
            "mbcb_w_beam",
            "pgr_railing",
            "cc_damaged",
            "mbcb_damaged",
            "pgr_damaged",
            "antiglare_corridor",
            "antiglare_vane_unit",
            "antiglare_damaged_or_gap",
        ),
        4.0,
        25.0,
        "3d_footpoint_or_wall",
        height_max_m=2.40,
        is_continuous_corridor=True,
    )

    # Mode 2B: 3d_footpoint_or_wall — discrete ground-anchored 3D poles, gantries, trees, furniture & vehicles
    _add(("avenue_tree_stem", "median_shrub", "avenue_tree"), 4.0, 22.0, "3d_footpoint_or_wall")
    _add(("avenue_tree_grading", "median_shrub_grading"), 4.0, 20.0, "3d_footpoint_or_wall")
    _add(("delineator_post",), 4.0, 25.0, "3d_footpoint_or_wall")
    _add(("object_hazard_marker", "km_boundary_stone"), 4.0, 28.0, "3d_footpoint_or_wall")
    _add(("sign_pole_gantry_structure",), 5.0, 45.0, "3d_footpoint_or_wall")
    _add(
        (
            "solar_blinker",
            "crash_attenuator",
            "workzone_barricade",
            "traffic_cone_drum",
            "workzone_diversion_sign",
            "construction_machinery_worker",
            "vendor_stall_kiosk_cart",
            "roadside_material_dump",
            "permanent_shanty_structure_in_row",
        ),
        5.0,
        35.0,
        "3d_footpoint_or_wall",
    )
    _add(("bus_shelter", "streetlight_pole_assembly"), 6.0, 40.0, "3d_footpoint_or_wall")
    _add(
        ("vehicle_truck_bus", "vehicle_car_van_auto", "vehicle_tractor_trolley", "vehicle_two_wheeler"),
        5.0,
        40.0,
        "3d_footpoint_or_wall",
    )
    _add(("commercial_hoarding_billboard",), 5.0, 45.0, "3d_footpoint_or_wall")

    # Mode 3: elevated_3d — mid-air signboards, VMS boards, luminaires, banners, defaced posters & foliage
    _add(
        ("defaced_poster_graffiti_on_furniture",),
        0.0,
        20.0,
        "elevated_3d",
        mount_height_m=1.4,
        parents=("cc_barrier", "sign_pole_gantry_structure", "streetlight_pole_assembly", "bus_shelter"),
    )
    _add(
        ("overhanging_foliage_encroachment", "median_sight_blockage"),
        4.0,
        30.0,
        "elevated_3d",
        mount_height_m=2.2,
        parents=("avenue_tree", "avenue_tree_stem", "median_shrub"),
    )
    _add(
        ("luminaire_head",),
        6.0,
        30.0,
        "elevated_3d",
        mount_height_m=9.0,
        parents=("streetlight_pole_assembly", "streetlight_pole"),
    )
    _add(
        ("irc_signboard_face",),
        5.0,
        35.0,
        "elevated_3d",
        mount_height_m=2.3,
        parents=("sign_pole_gantry_structure", "sign_pole_gantry"),
    )
    _add(
        ("vms_display_board",),
        8.0,
        45.0,
        "elevated_3d",
        mount_height_m=5.8,
        parents=("sign_pole_gantry_structure", "sign_pole_gantry"),
    )
    _add(
        ("unauthorized_banner_poster_shopboard",),
        5.0,
        45.0,
        "elevated_3d",
        mount_height_m=2.8,
        parents=(
            "streetlight_pole_assembly",
            "sign_pole_gantry_structure",
            "commercial_hoarding_billboard",
        ),
    )
    return reg


CLASS_ROI_REGISTRY: dict[str, ClassROISpec] = _init_class_roi_registry()

CLASS_ROI_ALIASES: dict[str, str] = {
    "crack": "crack_wide_6mm",
    "linear_crack": "crack_wide_6mm",
    "tar_sealed_crack": "tar_sealed_crack_joint",
    "stud": "road_stud",
    "cat_eye": "road_stud",
    "potholes": "pothole",
    "rutting": "rutting_trough",
    "repaired_patch": "repaired_asphalt_patch",
    "lane_marking": "lane_line_dashed",
    "road_marking": "lane_line_solid",
    "waterlogging": "water_stagnation",
    "garbage": "garbage_litter_pile",
    "silt": "silt_sand_accumulation",
    "edge_drop": "edge_drop_step",
    "footpath": "footpath_surface",
    "rain_cut": "rain_cut_erosion",
    "drain": "lined_drain_corridor",
    "weed_growth": "shoulder_vegetation",
    "plantation": "median_plantation_bed",
    "median_opening": "median_opening_gap",
    "kerb": "kerb_corridor",
    "crash_barrier": "cc_barrier",
    "concrete_barrier": "cc_barrier",
    "w_beam": "mbcb_w_beam",
    "guardrail": "mbcb_w_beam",
    "pedestrian_guardrail": "pgr_railing",
    "pgr": "pgr_railing",
    "antiglare": "antiglare_corridor",
    "delineator": "delineator_post",
    "hazard_marker": "object_hazard_marker",
    "km_stone": "km_boundary_stone",
    "sign_pole_gantry": "sign_pole_gantry_structure",
    "gantry": "sign_pole_gantry_structure",
    "streetlight_pole": "streetlight_pole_assembly",
    "streetlight": "streetlight_pole_assembly",
    "commercial_hoarding": "commercial_hoarding_billboard",
    "hoarding": "commercial_hoarding_billboard",
    "signboard": "irc_signboard_face",
    "vms": "vms_display_board",
    "luminaire": "luminaire_head",
    "overhanging_foliage": "overhanging_foliage_encroachment",
    "sightline_obstruction": "overhanging_foliage_encroachment",
    "encroachment": "vendor_stall_kiosk_cart",
    "parked_vehicle": "vehicle_truck_bus",
    "vehicle": "vehicle_car_van_auto",
    "unauthorized_banner": "unauthorized_banner_poster_shopboard",
    "defaced_furniture": "defaced_poster_graffiti_on_furniture",
}


def get_class_roi_spec(class_name: str) -> ClassROISpec:
    """Lookup `ClassROISpec` by canonical atomic class name or normalized RFP category alias."""
    norm = re.sub(r"[^a-z0-9]+", "_", str(class_name).strip().lower()).strip("_")
    if norm in CLASS_ROI_REGISTRY:
        return CLASS_ROI_REGISTRY[norm]
    if norm in CLASS_ROI_ALIASES:
        return CLASS_ROI_REGISTRY[CLASS_ROI_ALIASES[norm]]
    raise KeyError(
        f"Unknown NHAI daytime class '{class_name}' (normalized='{norm}'). "
        f"Available classes: {sorted(CLASS_ROI_REGISTRY.keys())}"
    )


# ---------------------------------------------------------------------------
# 2. Spline-Consistent Inverse `pixel_to_metric_xz`
# ---------------------------------------------------------------------------


def _decode_ego_mask(roi_dict: dict[str, Any]) -> np.ndarray:
    W = int(roi_dict["width"])
    H = int(roi_dict["height"])
    ego = roi_dict.get("ego_vehicle_mask", {})
    if isinstance(ego, dict) and ego.get("rle", {}).get("counts"):
        m = decode_coco_rle(ego["rle"])
        if m.shape != (H, W):
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
        return m
    if isinstance(ego, dict) and ego.get("polygons"):
        return polygons_to_mask(ego["polygons"], W, H)
    return np.zeros((H, W), dtype=np.uint8)


def _is_spline_roi(roi_dict: dict[str, Any]) -> bool:
    method = str(roi_dict.get("calibration_method", "")).lower()
    flags = [str(f).lower() for f in roi_dict.get("flags", [])]
    return ("spline" in method) or ("non_planar" in method) or any("non_planar" in f for f in flags)


def _build_spline_dv_to_inv_z(
    roi_dict: dict[str, Any],
    geom: PlanarRoadGeometry,
) -> tuple[PchipInterpolator | None, float, float, float]:
    """Recover exact monotone `dv_undist -> 1/Z` PCHIP inverse from `roi_dict['iso_distance_polylines']`."""
    iso_map: dict[str, list[list[float]]] = roi_dict.get("iso_distance_polylines", {})
    K = geom.intrinsics
    pairs: list[tuple[float, float]] = []
    for key, pts in iso_map.items():
        if len(pts) < 2 or not key.endswith("m"):
            continue
        try:
            z_m = float(key[:-1])
        except ValueError:
            continue
        if z_m <= 0.1:
            continue
        arr = np.asarray(pts, dtype=np.float64)
        interior = (arr[:, 1] > 1.5) & (arr[:, 1] < (K.height - 2.5))
        use_arr = arr[interior] if np.count_nonzero(interior) >= 4 else arr
        u_u, v_u = undistort_pixels(use_arr[:, 0], use_arr[:, 1], K)
        dv_u = v_u - geom.horizon_v_undistorted(u_u)
        dv_med = float(np.median(dv_u))
        if dv_med > 0.5 and math.isfinite(dv_med):
            pairs.append((dv_med, 1.0 / z_m))

    if len(pairs) < 3:
        return None, 0.0, 0.0, 0.0

    pairs.sort(key=lambda t: t[0])
    knots_dv: list[float] = [0.0]
    knots_iz: list[float] = [0.0]
    min_slope = 0.15 / max(geom.h_cam_m * K.fy, 100.0)
    for dv_i, iz_i in pairs:
        if dv_i - knots_dv[-1] < 0.35:
            continue
        iz_clean = max(iz_i, knots_iz[-1] + min_slope * (dv_i - knots_dv[-1]))
        knots_dv.append(dv_i)
        knots_iz.append(iz_clean)

    if len(knots_dv) < 3:
        return None, 0.0, 0.0, 0.0

    k_dv = np.asarray(knots_dv, dtype=np.float64)
    k_iz = np.asarray(knots_iz, dtype=np.float64)
    tail_k = min(2, len(k_dv) - 1)
    tail_slope = max(
        min_slope,
        float((k_iz[-1] - k_iz[-1 - tail_k]) / max(k_dv[-1] - k_dv[-1 - tail_k], 1e-3)),
    )
    return PchipInterpolator(k_dv, k_iz, extrapolate=False), float(k_dv[1]), float(k_dv[-1]), tail_slope


def pixel_to_metric_xz(
    roi_dict: dict[str, Any],
    u: np.ndarray | float,
    v: np.ndarray | float,
    h_above_road_m: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Invert image pixel(s) `(u, v)` to metric `(X_w, Z_w, valid)` in the road frame.

    - When `h_above_road_m == 0.0` on a spline/non-planar frame, inverts `Z_w` smoothly from
      `roi_dict['iso_distance_polylines']` (`1/Z(dv)` PCHIP anchored at `dv=0 -> 1/Z=0`, with
      planar fallback outside `[4m, 45m]`) and computes `X_w = Z_w * (d_x / d_z)` along the
      undistorted 3D camera ray so roundtrip `iso_line(Z) -> Z` matches within `< 0.05 m`.
    - On planar frames or when `h_above_road_m != 0.0`, uses exact 3D ray-plane intersection
      with `Y_w = h_cam_m - h_above_road_m` (`PlanarRoadGeometry.pixel_to_plane`).
    """
    geom = geometry_from_roi_dict(roi_dict)
    K = geom.intrinsics
    u_arr, v_arr = np.broadcast_arrays(
        np.asarray(u, dtype=np.float64),
        np.asarray(v, dtype=np.float64),
    )

    if abs(float(h_above_road_m)) > 1e-6 or not _is_spline_roi(roi_dict):
        return geom.pixel_to_plane(u_arr, v_arr, h_above_road_m=float(h_above_road_m), is_undistorted=False)

    spline_fn, dv_min_knot, dv_max_knot, tail_slope = _build_spline_dv_to_inv_z(roi_dict, geom)
    if spline_fn is None:
        return geom.pixel_to_ground(u_arr, v_arr, is_undistorted=False)

    x_d = (u_arr - K.cx) / K.fx
    y_d = (v_arr - K.cy) / K.fy
    x_n, y_n = undistort_normalized(x_d, y_d, K.k1)
    u_und = K.cx + K.fx * x_n
    v_und = K.cy + K.fy * y_n
    dv = v_und - geom.horizon_v_undistorted(u_und)

    d_x = geom.r_c[0] * x_n + geom.r_c[1] * y_n + geom.r_c[2]
    d_y = geom.n_c[0] * x_n + geom.n_c[1] * y_n + geom.n_c[2]
    d_z = geom.f_c[0] * x_n + geom.f_c[1] * y_n + geom.f_c[2]

    valid = (dv > 0.25) & (d_z > 1e-5) & (d_y > 1e-6)
    if not np.any(valid):
        return np.full_like(u_arr, np.nan), np.full_like(v_arr, np.inf), valid

    _, z_planar, _ = geom.pixel_to_ground(u_und, v_und, is_undistorted=True)

    dv_clamped = np.clip(dv, 0.0, dv_max_knot)
    inv_z_sp = np.asarray(spline_fn(dv_clamped), dtype=np.float64)

    iz_at_max = float(spline_fn(dv_max_knot))
    inv_z_near = iz_at_max + (dv - dv_max_knot) * tail_slope
    inv_z = np.where(dv <= dv_max_knot, inv_z_sp, inv_z_near)

    if dv_min_knot > 1.0:
        w_far = np.clip(dv / max(dv_min_knot, 1e-3), 0.0, 1.0)
        inv_z_pl = np.where(np.isfinite(z_planar) & (z_planar > 0.1), 1.0 / np.maximum(z_planar, 0.1), 0.0)
        inv_z = np.where(dv < dv_min_knot, w_far * inv_z + (1.0 - w_far) * inv_z_pl, inv_z)

    valid = valid & np.isfinite(inv_z) & (inv_z > 1e-5)
    safe_iz = np.where(valid, inv_z, 1.0)
    safe_dz = np.where(valid, d_z, 1.0)
    Z_w = np.where(valid, 1.0 / safe_iz, np.inf)
    X_w = np.where(valid, Z_w * (d_x / safe_dz), np.nan)
    return X_w, Z_w, valid


# ---------------------------------------------------------------------------
# 3. Scope-Pure Per-Class Ignore Mask Builder & 3D Footpoint / Elevated Gate
# ---------------------------------------------------------------------------


def _build_ego_only_ignore_mask(roi_dict: dict[str, Any], z_min_m: float, z_max_m: float) -> dict[str, Any]:
    ego_mask = _decode_ego_mask(roi_dict)
    polys = mask_to_polygons(ego_mask, simplify_eps_frac=0.003)
    return {
        "mask": ego_mask,
        "polygons": polys,
        "rle": encode_coco_rle(ego_mask),
        "mode": "ego_only",
        "z_min_m": float(z_min_m),
        "z_max_m": float(z_max_m),
        "distant_band_polygon": [],
    }


def build_class_ignore_mask(
    roi_dict: dict[str, Any],
    class_name: str,
    horizon_margin_norm: float = 0.015,
) -> dict[str, Any]:
    """Build on-the-fly (`< 1 ms`) training ignore mask + gating metadata for an NHAI daytime class.

    - `flat_ground` (`H = 0` Model 2 surface classes): returns full-width `build_ignore_mask(roi_dict, spec.z_max_m)`.
    - `3d_footpoint_or_wall` & `elevated_3d` (all 3D barriers, kerbs, footpaths, poles, furniture,
      vehicles, and elevated signboards/VMS/luminaires/foliage): returns **ONLY `ego_vehicle_mask`**
      at the pixel level — never placing a horizontal ignore band over barriers, fences, poles, or sky!
    """
    spec = get_class_roi_spec(class_name)
    if spec.mode == "flat_ground":
        res = build_ignore_mask(roi_dict, z_max_m=spec.z_max_m, horizon_margin_norm=horizon_margin_norm)
        res["mode"] = "flat_ground"
        res["z_min_m"] = spec.z_min_m
    else:
        res = _build_ego_only_ignore_mask(roi_dict, z_min_m=spec.z_min_m, z_max_m=spec.z_max_m)

    res["class_name"] = class_name
    res["class_mode"] = spec.mode
    res["height_max_m"] = spec.height_max_m
    res["mount_height_m"] = spec.mount_height_m
    res["requires_box_footpoint_gate"] = spec.mode != "flat_ground"
    return res


def build_multiclass_ignore_masks(
    roi_dict: dict[str, Any],
    class_names: list[str],
    horizon_margin_norm: float = 0.015,
) -> dict[str, dict[str, Any]]:
    """Compute per-class ignore masks for a multi-class detector head, deduplicating identical `(mode, z_max)` specs."""
    cache: dict[tuple[str, float], dict[str, Any]] = {}
    out: dict[str, dict[str, Any]] = {}
    for cname in class_names:
        spec = get_class_roi_spec(cname)
        ckey = ("flat_ground", spec.z_max_m) if spec.mode == "flat_ground" else ("ego_only", 0.0)
        if ckey not in cache:
            if spec.mode == "flat_ground":
                m_dict = build_ignore_mask(roi_dict, z_max_m=spec.z_max_m, horizon_margin_norm=horizon_margin_norm)
                m_dict["mode"] = "flat_ground"
            else:
                m_dict = _build_ego_only_ignore_mask(roi_dict, z_min_m=0.0, z_max_m=0.0)
            cache[ckey] = m_dict
        base = dict(cache[ckey])
        base["class_name"] = cname
        base["class_mode"] = spec.mode
        base["z_min_m"] = spec.z_min_m
        base["z_max_m"] = spec.z_max_m
        base["height_max_m"] = spec.height_max_m
        base["mount_height_m"] = spec.mount_height_m
        base["requires_box_footpoint_gate"] = spec.mode != "flat_ground"
        out[cname] = base
    return out


def _extract_mask_or_poly_points(
    mask_or_poly: np.ndarray | list[Any] | None,
    W: int,
    H: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return `(xs, ys)` pixel coordinates from a binary mask or polygon vertex list."""
    if mask_or_poly is None:
        return None
    if isinstance(mask_or_poly, np.ndarray) and mask_or_poly.ndim == 2 and mask_or_poly.shape == (H, W):
        ys, xs = np.nonzero(mask_or_poly > 0)
        return (xs.astype(np.float64), ys.astype(np.float64)) if xs.size > 0 else None

    arr = np.asarray(mask_or_poly, dtype=np.float64)
    if arr.ndim == 3 and arr.shape[-1] == 2:
        arr = arr.reshape(-1, 2)
    if arr.ndim == 2 and arr.shape[1] == 2 and len(arr) >= 3:
        m = polygons_to_mask([arr.tolist()], W, H)
        ys, xs = np.nonzero(m > 0)
        if xs.size > 0:
            return xs.astype(np.float64), ys.astype(np.float64)
        return arr[:, 0], arr[:, 1]
    return None


def _auto_match_parent_support_bbox(
    child_bbox: tuple[float, float, float, float],
    spec: ClassROISpec,
    candidate_detections: list[dict[str, Any]] | None,
) -> tuple[float, float, float, float] | None:
    """Find best-matching visible parent support structure (`pole`, `gantry`, `barrier`, `tree`) for an elevated sub-object."""
    if not candidate_detections or not spec.parent_support_classes:
        return None
    cx = 0.5 * (child_bbox[0] + child_bbox[2])
    cw = max(12.0, child_bbox[2] - child_bbox[0])
    cy2 = child_bbox[3]

    allowed_specs = set()
    for pc in spec.parent_support_classes:
        try:
            allowed_specs.add(get_class_roi_spec(pc))
        except KeyError:
            pass
    allowed_names = set(spec.parent_support_classes)

    best_box: tuple[float, float, float, float] | None = None
    best_dist = 1e9
    for det in candidate_detections:
        d_cls = str(det.get("class_name") or det.get("label") or "")
        d_box = det.get("bbox_xyxy") or det.get("bbox")
        if not d_box or len(d_box) != 4:
            continue
        is_parent = d_cls in allowed_names
        if not is_parent:
            try:
                is_parent = get_class_roi_spec(d_cls) in allowed_specs
            except KeyError:
                is_parent = False
        if not is_parent:
            continue

        px1, py1, px2, py2 = (float(d_box[0]), float(d_box[1]), float(d_box[2]), float(d_box[3]))
        if py2 < cy2 - 8.0:
            continue
        if px1 - 0.35 * cw <= cx <= px2 + 0.35 * cw:
            dx = 0.0
        else:
            dx = min(abs(cx - px1), abs(cx - px2))
        if dx <= max(1.8 * cw, 110.0) and dx < best_dist:
            best_dist = dx
            best_box = (px1, py1, px2, py2)
    return best_box


def check_instance_in_class_roi(
    roi_dict: dict[str, Any],
    class_name: str,
    bbox_xyxy: list[float] | tuple[float, float, float, float] | None = None,
    mask_or_poly: np.ndarray | list[Any] | None = None,
    parent_support_bbox_xyxy: list[float] | tuple[float, float, float, float] | None = None,
    frame_detections: list[dict[str, Any]] | None = None,
    ego_overlap_max: float = 0.20,
) -> dict[str, Any]:
    """Evaluate whether a detected/annotated instance satisfies its 3D metric NHAI class ROI contract.

    Returns:
        `{"in_roi": bool, "z_est_m": float | None, "x_est_m": float | None, "reason": str, "mode": str, "z_range_m": [z_min, z_max]}`
    """
    spec = get_class_roi_spec(class_name)
    W = int(roi_dict["width"])
    H = int(roi_dict["height"])
    ego_mask = _decode_ego_mask(roi_dict)

    pts_xy = _extract_mask_or_poly_points(mask_or_poly, W, H)
    if bbox_xyxy is not None:
        x1, y1, x2, y2 = (float(bbox_xyxy[0]), float(bbox_xyxy[1]), float(bbox_xyxy[2]), float(bbox_xyxy[3]))
    elif pts_xy is not None:
        x1, y1 = float(np.min(pts_xy[0])), float(np.min(pts_xy[1]))
        x2, y2 = float(np.max(pts_xy[0])), float(np.max(pts_xy[1]))
    else:
        raise ValueError("check_instance_in_class_roi requires at least one of bbox_xyxy or mask_or_poly.")

    # ------------------------------------------------------------------
    # Branch A: Discrete 3d_footpoint_or_wall (poles, gantries, trees, furniture, vehicles, shelters)
    # ------------------------------------------------------------------
    if spec.mode == "3d_footpoint_or_wall" and not spec.is_continuous_corridor:
        if pts_xy is not None and pts_xy[1].size >= 5:
            y_p95 = float(np.percentile(pts_xy[1], 95))
            bot_sel = pts_xy[1] >= y_p95 - 2.0
            u_foot = float(np.median(pts_xy[0][bot_sel]))
            v_foot = float(np.max(pts_xy[1]))
        else:
            u_foot = 0.5 * (x1 + x2)
            v_foot = y2

        uf_i = int(np.clip(round(u_foot), 0, W - 1))
        vf_i = int(np.clip(round(v_foot), 0, H - 1))
        if ego_mask[vf_i, uf_i] > 0:
            return {
                "in_roi": False,
                "z_est_m": None,
                "x_est_m": None,
                "reason": "footpoint_inside_ego_mask",
                "mode": spec.mode,
                "z_range_m": [spec.z_min_m, spec.z_max_m],
            }

        x_f, z_f, ok_f = pixel_to_metric_xz(roi_dict, u_foot, v_foot, h_above_road_m=0.0)
        if not bool(ok_f) or not math.isfinite(float(z_f)):
            return {
                "in_roi": False,
                "z_est_m": None,
                "x_est_m": None,
                "reason": "footpoint_above_horizon",
                "mode": spec.mode,
                "z_range_m": [spec.z_min_m, spec.z_max_m],
            }
        zf_val = float(z_f)
        xf_val = float(x_f)
        in_z = spec.z_min_m <= zf_val <= spec.z_max_m
        return {
            "in_roi": bool(in_z),
            "z_est_m": round(zf_val, 3),
            "x_est_m": round(xf_val, 3),
            "reason": "ok" if in_z else ("below_z_min" if zf_val < spec.z_min_m else "beyond_z_max"),
            "mode": spec.mode,
            "z_range_m": [spec.z_min_m, spec.z_max_m],
        }

    # ------------------------------------------------------------------
    # Branch B: elevated_3d (mid-air signboards, VMS boards, luminaires, banners, overhanging foliage)
    # ------------------------------------------------------------------
    if spec.mode == "elevated_3d":
        parent_box = (
            (
                float(parent_support_bbox_xyxy[0]),
                float(parent_support_bbox_xyxy[1]),
                float(parent_support_bbox_xyxy[2]),
                float(parent_support_bbox_xyxy[3]),
            )
            if parent_support_bbox_xyxy is not None
            else _auto_match_parent_support_bbox((x1, y1, x2, y2), spec, frame_detections)
        )
        if parent_box is not None:
            u_p = 0.5 * (parent_box[0] + parent_box[2])
            v_p = parent_box[3]
            up_i = int(np.clip(round(u_p), 0, W - 1))
            vp_i = int(np.clip(round(v_p), 0, H - 1))
            if ego_mask[vp_i, up_i] == 0:
                xp, zp, okp = pixel_to_metric_xz(roi_dict, u_p, v_p, h_above_road_m=0.0)
                if bool(okp) and math.isfinite(float(zp)):
                    zp_v = float(zp)
                    in_z = spec.z_min_m <= zp_v <= spec.z_max_m
                    return {
                        "in_roi": bool(in_z),
                        "z_est_m": round(zp_v, 3),
                        "x_est_m": round(float(xp), 3),
                        "reason": "ok_via_parent_footpoint"
                        if in_z
                        else ("below_z_min" if zp_v < spec.z_min_m else "beyond_z_max"),
                        "mode": spec.mode,
                        "z_range_m": [spec.z_min_m, spec.z_max_m],
                    }

        geom = geometry_from_roi_dict(roi_dict)
        u_c = 0.5 * (x1 + x2)
        v_c = 0.5 * (y1 + y2)
        u_u, v_u = undistort_pixels(np.array([u_c, u_c]), np.array([v_c, y2]), geom.intrinsics)
        v_hor_u = float(geom.horizon_v_undistorted(u_u[0]))

        if float(v_u[0]) <= v_hor_u + 3.0:
            h_eff = max(spec.mount_height_m, geom.h_cam_m + 0.55)
            v_probe = v_c
            if float(v_u[0]) >= v_hor_u - 1.5:
                v_probe = min(v_c, y1 + 0.25 * (y2 - y1))
            xe, ze, oke = geom.pixel_to_plane(u_c, v_probe, h_above_road_m=h_eff)
        else:
            h_eff = spec.mount_height_m if spec.mount_height_m < (geom.h_cam_m - 0.20) else 0.0
            xe, ze, oke = pixel_to_metric_xz(roi_dict, u_c, y2, h_above_road_m=h_eff)

        if not bool(oke) or not math.isfinite(float(ze)):
            return {
                "in_roi": False,
                "z_est_m": None,
                "x_est_m": None,
                "reason": "elevated_ray_parallel_to_plane",
                "mode": spec.mode,
                "z_range_m": [spec.z_min_m, spec.z_max_m],
            }

        ze_v = float(ze)
        in_z = spec.z_min_m <= ze_v <= spec.z_max_m
        return {
            "in_roi": bool(in_z),
            "z_est_m": round(ze_v, 3),
            "x_est_m": round(float(xe), 3),
            "reason": "ok_via_mount_plane" if in_z else ("below_z_min" if ze_v < spec.z_min_m else "beyond_z_max"),
            "mode": spec.mode,
            "z_range_m": [spec.z_min_m, spec.z_max_m],
        }

    # ------------------------------------------------------------------
    # Ego-overlap check for continuous wall/corridor & flat_ground instances
    # ------------------------------------------------------------------
    if pts_xy is not None and pts_xy[0].size > 0:
        xi_c = np.clip(np.round(pts_xy[0]).astype(int), 0, W - 1)
        yi_c = np.clip(np.round(pts_xy[1]).astype(int), 0, H - 1)
        ego_ov = float(np.mean(ego_mask[yi_c, xi_c] > 0))
    else:
        bx1, by1 = int(np.clip(math.floor(x1), 0, W - 1)), int(np.clip(math.floor(y1), 0, H - 1))
        bx2, by2 = int(np.clip(math.ceil(x2), bx1 + 1, W)), int(np.clip(math.ceil(y2), by1 + 1, H))
        ego_ov = float(np.mean(ego_mask[by1:by2, bx1:bx2] > 0))

    if ego_ov > ego_overlap_max:
        return {
            "in_roi": False,
            "z_est_m": None,
            "x_est_m": None,
            "reason": f"ego_overlap_{ego_ov:.2f}_exceeds_{ego_overlap_max:.2f}",
            "mode": spec.mode,
            "z_range_m": [spec.z_min_m, spec.z_max_m],
        }

    # ------------------------------------------------------------------
    # Branch C: Continuous 3d_footpoint_or_wall (barriers, kerbs, PGR fences, footpaths, drains)
    # ------------------------------------------------------------------
    if spec.mode == "3d_footpoint_or_wall" and spec.is_continuous_corridor:
        if pts_xy is not None and pts_xy[0].size >= 6:
            u_bins = np.round(pts_xy[0] / 4.0).astype(int)
            u_bot_list: list[float] = []
            v_bot_list: list[float] = []
            for ub in np.unique(u_bins):
                sel = u_bins == ub
                u_bot_list.append(float(np.median(pts_xy[0][sel])))
                v_bot_list.append(float(np.max(pts_xy[1][sel])))
            u_probe_arr = np.asarray(u_bot_list, dtype=np.float64)
            v_probe_arr = np.asarray(v_bot_list, dtype=np.float64)
        else:
            u_probe_arr = np.linspace(x1, x2, 9)
            v_probe_arr = np.full_like(u_probe_arr, y2)

        xw, zw, okw = pixel_to_metric_xz(roi_dict, u_probe_arr, v_probe_arr, h_above_road_m=0.0)
        if not np.any(okw):
            return {
                "in_roi": False,
                "z_est_m": None,
                "x_est_m": None,
                "reason": "wall_bottom_above_horizon",
                "mode": spec.mode,
                "z_range_m": [spec.z_min_m, spec.z_max_m],
            }
        z_valid = zw[okw]
        x_valid = xw[okw]
        z_med = float(np.median(z_valid))
        z_lo_q = float(np.percentile(z_valid, 20))
        z_hi_q = float(np.percentile(z_valid, 80))
        overlaps_band = (z_lo_q <= spec.z_max_m) and (z_hi_q >= spec.z_min_m)
        z_rep = float(np.clip(z_med, z_lo_q, z_hi_q))
        return {
            "in_roi": bool(overlaps_band),
            "z_est_m": round(z_rep, 3),
            "x_est_m": round(float(np.median(x_valid)), 3),
            "reason": "ok" if overlaps_band else ("below_z_min" if z_hi_q < spec.z_min_m else "beyond_z_max"),
            "mode": spec.mode,
            "z_range_m": [spec.z_min_m, spec.z_max_m],
        }

    # ------------------------------------------------------------------
    # Branch D: flat_ground (lower-quartile / surface-median ground projection)
    # ------------------------------------------------------------------
    if pts_xy is not None and pts_xy[1].size >= 6:
        y_p50 = float(np.percentile(pts_xy[1], 50))
        sel = pts_xy[1] >= y_p50
        xs_s = pts_xy[0][sel]
        ys_s = pts_xy[1][sel]
        if xs_s.size > 200:
            step = max(1, xs_s.size // 200)
            xs_s, ys_s = xs_s[::step], ys_s[::step]
        xg, zg, okg = pixel_to_metric_xz(roi_dict, xs_s, ys_s, h_above_road_m=0.0)
        if not np.any(okg):
            return {
                "in_roi": False,
                "z_est_m": None,
                "x_est_m": None,
                "reason": "surface_above_horizon",
                "mode": spec.mode,
                "z_range_m": [spec.z_min_m, spec.z_max_m],
            }
        z_rep = float(np.median(zg[okg]))
        x_rep = float(np.median(xg[okg]))
    else:
        u_rep = 0.5 * (x1 + x2)
        v_rep = y1 + 0.75 * (y2 - y1)
        xg, zg, okg = pixel_to_metric_xz(roi_dict, u_rep, v_rep, h_above_road_m=0.0)
        if not bool(okg) or not math.isfinite(float(zg)):
            return {
                "in_roi": False,
                "z_est_m": None,
                "x_est_m": None,
                "reason": "surface_above_horizon",
                "mode": spec.mode,
                "z_range_m": [spec.z_min_m, spec.z_max_m],
            }
        z_rep = float(zg)
        x_rep = float(xg)

    in_z = spec.z_min_m <= z_rep <= spec.z_max_m
    return {
        "in_roi": bool(in_z),
        "z_est_m": round(z_rep, 3),
        "x_est_m": round(x_rep, 3),
        "reason": "ok" if in_z else ("below_z_min" if z_rep < spec.z_min_m else "beyond_z_max"),
        "mode": spec.mode,
        "z_range_m": [spec.z_min_m, spec.z_max_m],
    }


# ---------------------------------------------------------------------------
# 4. Dynamic 1:1 Foreground Crop Windows, Dual Metric Slicers & Neutral Ego Fill
# ---------------------------------------------------------------------------


def compute_foreground_tile_windows(
    roi_dict: dict[str, Any],
    preset: str = "model2_2560x832",
    min_x_overlap_px: int = 128,
) -> dict[str, Any]:
    """Dynamically position native `1:1` resolution foreground crop windows `[x1, y1, x2, y2]`."""
    W = int(roi_dict["width"])
    H = int(roi_dict["height"])
    v_vp = float(roi_dict.get("vanishing_point", {}).get("v", H * 0.58))
    v_bonnet = int(np.clip(int(roi_dict.get("v_bonnet", H)), int(0.40 * H), H))

    if preset == "model2_2560x832":
        tile_w = min(W, 2560)
        tile_h = min(H, 832)
    elif preset == "batch2_1024x640":
        tile_w = min(W, 1024)
        tile_h = min(H, 640)
    else:
        m = re.search(r"(\d+)x(\d+)", preset)
        if not m:
            raise ValueError(f"Unsupported tile preset '{preset}'. Expected 'model2_2560x832' or 'batch2_1024x640'.")
        tile_w = min(W, int(m.group(1)))
        tile_h = min(H, int(m.group(2)))

    pts_22 = _interpolate_iso_polyline(roi_dict, 22.0)
    if len(pts_22) >= 2:
        arr22 = np.asarray(pts_22, dtype=np.float64)
        mid_sel = (arr22[:, 0] >= 0.20 * W) & (arr22[:, 0] <= 0.80 * W)
        v_22m = float(np.min(arr22[mid_sel, 1])) if np.any(mid_sel) else float(np.min(arr22[:, 1]))
    else:
        v_22m = min(float(H - 1), v_vp + 0.06 * H)

    top_pad = max(24.0, 0.04 * H)
    bot_pad = max(12.0, 0.015 * H)
    y_want_top = max(0, int(math.floor(min(v_22m, v_vp + 0.03 * H) - top_pad)))
    y_want_bot = min(H, int(math.ceil(v_bonnet + bot_pad)))

    y_starts: list[int] = []
    active_span = y_want_bot - y_want_top
    if active_span <= tile_h:
        extra = tile_h - active_span
        y2 = min(H, y_want_bot + extra // 3)
        y1 = max(0, y2 - tile_h)
        y2 = min(H, y1 + tile_h)
        y1 = max(0, y2 - tile_h)
        y_starts.append(int(y1))
    else:
        y1_far = max(0, min(H - tile_h, y_want_top))
        y1_near = max(0, min(H - tile_h, y_want_bot - tile_h))
        y_starts.append(int(y1_far))
        if abs(y1_near - y1_far) >= 48:
            y_starts.append(int(y1_near))

    if tile_w >= W:
        x_starts = [0]
    else:
        eff_ov = min(tile_w // 2, max(16, int(min_x_overlap_px)))
        stride_x = max(1, tile_w - eff_ov)
        n_x = max(2, int(math.ceil((W - tile_w) / float(stride_x))) + 1)
        x_starts = sorted({int(round(i * (W - tile_w) / float(max(1, n_x - 1)))) for i in range(n_x)})

    windows: list[list[int]] = []
    for ys in y_starts:
        for xs in x_starts:
            windows.append([int(xs), int(ys), int(xs + tile_w), int(ys + tile_h)])

    return {
        "preset": preset,
        "tile_wh": [int(tile_w), int(tile_h)],
        "v_22m": round(float(v_22m), 2),
        "v_bonnet": int(v_bonnet),
        "windows": windows,
    }


def slice_vertical_wall_bays(
    wall_mask: np.ndarray,
    roi_dict: dict[str, Any],
    z_min_m: float = 5.0,
    z_max_m: float = 22.5,
    step_m: float = 2.5,
    min_bay_pixels: int = 25,
) -> list[dict[str, Any]]:
    """Slice an externally segmented side/median wall mask (from Model 1) into `2.5 m` bays.

    Projects each wall pixel downward parallel to the 3D roll-tilted gravity vector onto the wall's
    bottom road-contact contour `(u_base, v_bot(u_base))` so upper wall/fence pixels above the
    horizon inherit the exact ground-contact longitudinal distance `Z_base`.
    """
    W = int(roi_dict["width"])
    H = int(roi_dict["height"])
    m_u8 = (np.asarray(wall_mask) > 0).astype(np.uint8)
    if m_u8.shape != (H, W):
        m_u8 = cv2.resize(m_u8, (W, H), interpolation=cv2.INTER_NEAREST)
    ego = _decode_ego_mask(roi_dict)
    m_u8[ego > 0] = 0
    if not np.any(m_u8):
        return []

    geom = geometry_from_roi_dict(roi_dict)
    u_vp = float(roi_dict.get("vanishing_point", {}).get("u", 0.5 * W))
    phi_rad = math.radians(float(roi_dict.get("roll_deg", 0.0)))
    du_per_dv_down = -math.tan(phi_rad)

    n_cc, cc_lbl, cc_stats, cc_cent = cv2.connectedComponentsWithStats(m_u8, connectivity=8)
    left_mask = np.zeros((H, W), dtype=np.uint8)
    right_mask = np.zeros((H, W), dtype=np.uint8)
    for cid in range(1, n_cc):
        if int(cc_stats[cid, cv2.CC_STAT_AREA]) < min_bay_pixels:
            continue
        if float(cc_cent[cid, 0]) < u_vp:
            left_mask[cc_lbl == cid] = 1
        else:
            right_mask[cc_lbl == cid] = 1

    z_edges = np.arange(float(z_min_m), float(z_max_m) + 1e-6, float(step_m))
    if z_edges.size < 2 or z_edges[-1] < float(z_max_m) - 1e-4:
        z_edges = np.append(z_edges, float(z_max_m))

    bays: list[dict[str, Any]] = []
    bay_idx = 0
    for side_name, s_mask in (("left", left_mask), ("right", right_mask)):
        if not np.any(s_mask):
            continue
        col_has = np.any(s_mask > 0, axis=0)
        u_cols = np.flatnonzero(col_has)
        if u_cols.size < 3:
            continue

        flipped = s_mask[::-1, u_cols]
        v_bot_cols = (H - 1 - np.argmax(flipped > 0, axis=0)).astype(np.float64)
        _, z_cols, ok_cols = pixel_to_metric_xz(roi_dict, u_cols.astype(np.float64), v_bot_cols, h_above_road_m=0.0)
        if np.count_nonzero(ok_cols) < 2:
            continue

        u_ok = u_cols[ok_cols].astype(np.float64)
        v_ok = v_bot_cols[ok_cols]
        z_ok = z_cols[ok_cols]

        py, px = np.nonzero(s_mask > 0)
        v_bot_approx = np.interp(px.astype(np.float64), u_ok, v_ok)
        u_base = px.astype(np.float64) + np.maximum(0.0, v_bot_approx - py.astype(np.float64)) * du_per_dv_down
        inv_z_ok = 1.0 / np.maximum(z_ok, 0.2)
        inv_z_px = np.interp(u_base, u_ok, inv_z_ok)
        z_px = 1.0 / np.maximum(inv_z_px, 1e-4)

        for k in range(len(z_edges) - 1):
            z0, z1 = float(z_edges[k]), float(z_edges[k + 1])
            sel = (z_px >= z0) & (z_px <= z1 if k == len(z_edges) - 2 else z_px < z1)
            n_px = int(np.count_nonzero(sel))
            if n_px < min_bay_pixels:
                continue
            b_mask = np.zeros((H, W), dtype=np.uint8)
            b_mask[py[sel], px[sel]] = 1
            bx1, by1 = int(np.min(px[sel])), int(np.min(py[sel]))
            bx2, by2 = int(np.max(px[sel])) + 1, int(np.max(py[sel])) + 1
            bays.append(
                {
                    "bay_index": bay_idx,
                    "side": side_name,
                    "z_start_m": round(z0, 3),
                    "z_end_m": round(z1, 3),
                    "length_m": round(z1 - z0, 3),
                    "pixel_count": n_px,
                    "bbox_xyxy": [bx1, by1, bx2, by2],
                    "mask": b_mask,
                    "polygons": mask_to_polygons(b_mask, simplify_eps_frac=0.004, min_area_px=12.0),
                    "roll_deg": round(float(geom.roll_deg), 3),
                }
            )
            bay_idx += 1

    return bays


def slice_ground_marking_strips(
    marking_mask: np.ndarray,
    roi_dict: dict[str, Any],
    z_min_m: float = 4.0,
    z_max_m: float = 15.0,
    step_m: float = 3.0,
    min_strip_pixels: int = 12,
) -> list[dict[str, Any]]:
    """Slice externally segmented ground `lane_line_solid` / `edge_line` masks into `3.0 m` metric strips."""
    W = int(roi_dict["width"])
    H = int(roi_dict["height"])
    m_u8 = (np.asarray(marking_mask) > 0).astype(np.uint8)
    if m_u8.shape != (H, W):
        m_u8 = cv2.resize(m_u8, (W, H), interpolation=cv2.INTER_NEAREST)
    ego = _decode_ego_mask(roi_dict)
    m_u8[ego > 0] = 0
    if not np.any(m_u8):
        return []

    py, px = np.nonzero(m_u8 > 0)
    _, z_px, ok_px = pixel_to_metric_xz(roi_dict, px.astype(np.float64), py.astype(np.float64), h_above_road_m=0.0)
    if not np.any(ok_px):
        return []

    z_edges = np.arange(float(z_min_m), float(z_max_m) + 1e-6, float(step_m))
    if z_edges.size < 2 or z_edges[-1] < float(z_max_m) - 1e-4:
        z_edges = np.append(z_edges, float(z_max_m))

    strips: list[dict[str, Any]] = []
    strip_idx = 0
    for k in range(len(z_edges) - 1):
        z0, z1 = float(z_edges[k]), float(z_edges[k + 1])
        sel = ok_px & (z_px >= z0) & (z_px <= z1 if k == len(z_edges) - 2 else z_px < z1)
        n_px = int(np.count_nonzero(sel))
        if n_px < min_strip_pixels:
            continue
        s_mask = np.zeros((H, W), dtype=np.uint8)
        s_mask[py[sel], px[sel]] = 1
        bx1, by1 = int(np.min(px[sel])), int(np.min(py[sel]))
        bx2, by2 = int(np.max(px[sel])) + 1, int(np.max(py[sel])) + 1
        strips.append(
            {
                "strip_index": strip_idx,
                "z_start_m": round(z0, 3),
                "z_end_m": round(z1, 3),
                "length_m": round(z1 - z0, 3),
                "pixel_count": n_px,
                "bbox_xyxy": [bx1, by1, bx2, by2],
                "mask": s_mask,
                "polygons": mask_to_polygons(s_mask, simplify_eps_frac=0.004, min_area_px=8.0),
            }
        )
        strip_idx += 1

    return strips


def apply_ego_neutral_fill(
    frame_bgr: np.ndarray,
    roi_dict: dict[str, Any],
    fill_osd_only: bool = False,
) -> np.ndarray:
    """Return an in-memory copy of `frame_bgr` with `ego_vehicle_mask` (or OSD only) neutralized to road-median BGR."""
    H, W = frame_bgr.shape[:2]
    out = frame_bgr.copy()
    ego = _decode_ego_mask(roi_dict)
    if ego.shape != (H, W):
        ego = cv2.resize(ego, (W, H), interpolation=cv2.INTER_NEAREST)

    if fill_osd_only:
        fill_mask = np.zeros((H, W), dtype=np.uint8)
        osd = roi_dict.get("osd", {})
        boxes = osd.get("boxes_xyxy") or []
        px = int(round(0.008 * W))
        py = int(round(0.012 * H))
        for b in boxes:
            if len(b) == 4:
                x1 = max(0, int(round(float(b[0]))) - px)
                y1 = max(0, int(round(float(b[1]))) - py)
                x2 = min(W, int(round(float(b[2]))) + px)
                y2 = H if (int(round(float(b[3]))) + py) >= int(0.98 * H) else min(H, int(round(float(b[3]))) + py)
                fill_mask[y1:y2, x1:x2] = 1
    else:
        fill_mask = (ego > 0).astype(np.uint8)

    if not np.any(fill_mask):
        return out

    v_vp = float(roi_dict.get("vanishing_point", {}).get("v", 0.58 * H))
    v_bon = int(roi_dict.get("v_bonnet", H))
    ry1 = int(np.clip(round(max(v_vp + 0.08 * H, 0.64 * H)), 0, H - 2))
    ry2 = int(np.clip(round(min(float(v_bon), 0.93 * H)), ry1 + 2, H))
    rx1, rx2 = int(round(0.25 * W)), int(round(0.75 * W))

    road_patch = frame_bgr[ry1:ry2, rx1:rx2]
    road_valid = ego[ry1:ry2, rx1:rx2] == 0
    if int(np.count_nonzero(road_valid)) >= 100:
        valid_px = road_patch[road_valid]
        med_bgr = np.median(valid_px, axis=0).astype(np.uint8)
    else:
        med_bgr = np.array([118, 118, 118], dtype=np.uint8)

    dil = cv2.dilate(fill_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    alpha = cv2.GaussianBlur(dil.astype(np.float32), (7, 7), 1.4)
    alpha = np.where(fill_mask > 0, 1.0, alpha)[..., None]

    active = alpha[:, :, 0] > 0.02
    blended = (
        out[active].astype(np.float32) * (1.0 - alpha[active])
        + med_bgr.astype(np.float32)[None, :] * alpha[active]
    )
    out[active] = np.clip(blended, 0.0, 255.0).astype(np.uint8)
    return out
