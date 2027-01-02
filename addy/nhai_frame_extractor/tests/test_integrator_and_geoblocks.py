"""Unit tests for Module 2 (`nhai_frame_extractor`):
1. 8.0 m trapezoidal speed integration across variable acceleration/braking ramps & standstill suppression (< 5 km/h),
2. Distance-parameterized GPS interpolation & chronological session-neighbor fallback (+ multi-km OCR outlier pruning),
3. 2.0 km spatial geo-block clustering, co-located MCW+SR grouping, rfp_merged <= 500 m test locking & >= 150 m buffer gap,
4. `convert-helium-to-cvat` [y, x] (0..1000) -> native (2560, 1440) [x, y] + SAM 2.1 `ignore_region` replacement.
"""

from __future__ import annotations

import csv
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from src.geoblock_splitter import (
    MANIFEST_COLUMNS,
    assign_spatial_geoblocks_and_splits,
    min_cross_set_gps_distance_m,
)
from src.helium_seed_tools import (
    convert_helium_predictions_to_cvat,
    convert_helium_yx1000_to_pixel_xy,
    has_polygon_self_intersection,
    prepare_helium_seed_pack,
    repair_polygon_topology_2k,
)
from src.telemetry_integrator import (
    assign_session_gps_to_clips,
    integrate_single_clip_telemetry,
    load_and_integrate_module1_videos,
    load_extractor_config,
)


def _encode_simple_coco_rle(binary_mask: np.ndarray) -> dict[str, Any]:
    """Encode a 2D uint8 binary mask into uncompressed column-major COCO RLE for unit testing."""
    h, w = binary_mask.shape[:2]
    flat = (binary_mask > 0).astype(np.uint8).ravel(order="F")
    counts: list[int] = []
    cur_val = 0
    run_len = 0
    for v in flat.tolist():
        if v == cur_val:
            run_len += 1
        else:
            counts.append(run_len)
            cur_val = v
            run_len = 1
    counts.append(run_len)
    return {"size": [h, w], "counts": counts}


def _make_dummy_roi_dict(
    stem: str,
    source_path: str,
    width: int = 2560,
    height: int = 1440,
    fps: float = 30.0,
    duration_s: float = 40.0,
    osd_lat: float | None = None,
    osd_lon: float | None = None,
) -> dict[str, Any]:
    ego_mask = np.zeros((height, width), dtype=np.uint8)
    # Realistic curved SAM 2.1 ego hood occupying bottom ~8% (y >= 1320)
    ego_mask[1320:, 180:2380] = 1
    ego_poly = [[180.0, 1320.0], [2380.0, 1320.0], [2380.0, 1440.0], [180.0, 1440.0]]
    return {
        "stem": stem,
        "source_path": source_path,
        "width": width,
        "height": height,
        "fps": fps,
        "duration_s": duration_s,
        "h_cam_m": 1.72,
        "v_bonnet": 1320,
        "v_bonnet_norm": round(1320.0 / height, 5),
        "vanishing_point": {"u": 1280.0, "v": 820.0, "u_norm": 0.5, "v_norm": round(820.0 / height, 5)},
        "osd": {"has_osd": True, "lat": osd_lat, "lon": osd_lon},
        "ego_vehicle_mask": {
            "rle": _encode_simple_coco_rle(ego_mask),
            "polygons": [ego_poly],
        },
        "iso_distance_polylines": {
            "5m": [[0.0, 1290.0], [2560.0, 1290.0]],
            "9m": [[0.0, 1180.0], [2560.0, 1180.0]],
            "15m": [[0.0, 1040.0], [2560.0, 1040.0]],
            "25m": [[0.0, 940.0], [2560.0, 940.0]],
            "45m": [[0.0, 875.0], [2560.0, 875.0]],
        },
    }


def _write_csv(csv_path: Path, rows: list[dict[str, Any]]) -> Path:
    fields = ["frame_idx", "timestamp_s", "osd_timestamp", "lat", "lon", "raw_speed_kmh", "speed_kmh", "is_moving"]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return csv_path


def test_trapezoidal_8m_integration_ramps_and_standstill_suppression(tmp_path: Path) -> None:
    """Verify exact 8.0 m quadratic ramp trigger timestamps, < 5 km/h standstill suppression, and <= 3s gap bridging."""
    cfg = load_extractor_config()
    fps = 30.0

    # Construct 1 Hz profile:
    # t=0..3s: standstill & creep (< 5.0 km/h: 0, 3.2, 4.9, 0.0 km/h) -> 0.0 m driven
    # t=3..9s (6 s): linear acceleration ramp from 18.0 km/h (5.0 m/s) to 54.0 km/h (15.0 m/s)
    #   a = (15 - 5) / 6 = 5/3 m/s^2; total distance = 0.5 * (5 + 15) * 6 = 60.0 m (triggers at 8,16,24,32,40,48,56 m; 4.0 m remainder)
    #   Also test <= 3.0 s missing-speed gap bridging by leaving t=5,6s speed_kmh blank (linearly bridges 30 & 36 km/h!)
    # t=9..18s: toll-plaza standstill (speed < 5 km/h: 0.0, 2.5, 4.8, 0.0...) -> zero triggers during stop!
    # t=18..21s: constant 36.0 km/h (10.0 m/s) -> resumes cleanly (note t=9->10 transition 15->0 m/s adds 7.5m -> 67.5m)
    speeds_by_t: dict[int, float | str] = {
        0: 0.0,
        1: 3.2,
        2: 4.9,
        3: 18.0,   # 5.0 m/s
        4: 24.0,   # 6.6667 m/s
        5: "",     # missing 2-second window (bridged cleanly to 30.0 & 36.0 km/h!)
        6: "",
        7: 42.0,   # 11.6667 m/s
        8: 48.0,   # 13.3333 m/s
        9: 54.0,   # 15.0 m/s
        10: 0.0,   # sudden stop; t=10..17s stationary/creep
        11: 4.4,
        12: 2.1,
        13: 0.0,
        14: 4.9,
        15: 0.0,
        16: 3.5,
        17: 0.0,
        18: 36.0,  # 10.0 m/s resume
        19: 36.0,
        20: 36.0,
    }

    rows = []
    for t_i in range(21):
        rows.append(
            {
                "frame_idx": int(t_i * fps),
                "timestamp_s": float(t_i),
                "osd_timestamp": f"2026/06/23 10:00:{t_i:02d}",
                "lat": round(28.700000 + t_i * 0.0001, 6),
                "lon": round(77.500000 + t_i * 0.0001, 6),
                "raw_speed_kmh": speeds_by_t[t_i],
                "speed_kmh": speeds_by_t[t_i],
                "is_moving": 1 if isinstance(speeds_by_t[t_i], float) and float(speeds_by_t[t_i]) >= 5.0 else 0,
            }
        )

    csv_p = _write_csv(tmp_path / "ramp_telemetry.csv", rows)
    cal_p = tmp_path / "ramp_calibration.json"
    roi = _make_dummy_roi_dict(
        "0000001_NO20260623_100000_F",
        "data/raw_videos/2026/week_26/2_Package_III_Delhi_Meerut/SR/2026-06-23/0000001_NO20260623_100000_F.MP4",
        duration_s=21.0,
    )
    cal_p.write_text(json.dumps(roi), encoding="utf-8")

    res = integrate_single_clip_telemetry(roi, cal_p, csv_p, cfg=cfg)
    assert not res.is_parked_clip
    assert res.carriageway_type == "SR"
    assert res.stretch_id == "2_pkg_iii_delhi_meerut_sr"

    # Verify exact analytical ramp solution:
    # t in [2, 3] ramps from suppressed standstill (0.0 m/s) to 5.0 m/s -> integrates 0.5 * 5.0 * 1.0 = 2.5 m by t=3.0s;
    # t in [3, 9] ramps at a = 10/6 m/s^2 from v(3)=5.0 m/s: s(t) = 2.5 + 5*(t-3) + 0.5*(5/3)*(t-3)^2
    a_ramp = 10.0 / 6.0
    for k_idx, s_expect in enumerate([8.0, 16.0, 24.0, 32.0, 40.0, 48.0, 56.0]):
        tr = res.triggers[k_idx]
        s_after_t3 = s_expect - 2.5
        u_exact = (-5.0 + math.sqrt(25.0 + 2.0 * a_ramp * s_after_t3)) / a_ramp
        t_exact = 3.0 + u_exact
        assert abs(tr.cum_distance_m - s_expect) < 1e-6
        assert abs(tr.t_trig_s - t_exact) < 1e-3
        assert tr.target_frame_idx == int(round(t_exact * fps))
        assert tr.speed_kmh >= 5.0

    # Verify ZERO triggers fired during pure standstill interval t in (10.0, 17.0]
    standstill_triggers = [tr for tr in res.triggers if 10.0 < tr.t_trig_s <= 17.0]
    assert standstill_triggers == [], f"Unexpected triggers during standstill: {standstill_triggers}"

    # Verify a completely parked clip (< 5 km/h throughout) produces 0 triggers and is_parked_clip=True
    parked_rows = [
        {
            "frame_idx": int(t_i * 30),
            "timestamp_s": float(t_i),
            "osd_timestamp": f"2026/06/23 11:00:{t_i:02d}",
            "lat": 28.70,
            "lon": 77.50,
            "raw_speed_kmh": 0.0 if t_i % 2 == 0 else 4.2,
            "speed_kmh": 0.0 if t_i % 2 == 0 else 4.2,
            "is_moving": 0,
        }
        for t_i in range(15)
    ]
    p_csv = _write_csv(tmp_path / "parked_telemetry.csv", parked_rows)
    p_res = integrate_single_clip_telemetry(roi, cal_p, p_csv, cfg=cfg)
    assert p_res.is_parked_clip is True
    assert p_res.triggers == []
    assert p_res.total_driven_m == 0.0


def test_distance_parameterized_gps_interp_and_session_neighbor_fallback(tmp_path: Path) -> None:
    """Verify distance-parameterized GPS interpolation, 0-GPS session spine fallback, and multi-km OCR outlier pruning."""
    cfg = load_extractor_config()
    base_dir = "data/raw_videos/2026/week_26/2_Package_III_Delhi_Meerut/MCW/2026-06-23"

    # Clip 1 (10:00:00): variable speed with missing GPS at t=2,3,4,5s -> must interpolate by s_cum_m!
    # t=0..2s @ 36 km/h (10 m/s -> 20 m), t=2..6s @ 72 km/h (20 m/s -> 80 m; s=100 m at t=6s)
    # Anchor at s=0 m: lon=77.500000; anchor at s=100 m (t=6s): lon=77.501000 (+0.000010 deg per meter!)
    c1_rows = []
    c1_speeds = [36.0, 36.0, 36.0, 72.0, 72.0, 72.0, 72.0]  # s_at_row = [0, 10, 20, 35, 55, 75, 95]
    c1_s_expected = [0.0, 10.0, 20.0, 35.0, 55.0, 75.0, 95.0]
    for t_i, sp in enumerate(c1_speeds):
        has_gps = t_i in (0, 6)
        c1_rows.append(
            {
                "frame_idx": t_i * 30,
                "timestamp_s": float(t_i),
                "osd_timestamp": f"2026/06/23 10:00:0{t_i}",
                "lat": 28.700000 if has_gps else "",
                "lon": round(77.500000 + c1_s_expected[t_i] * 1e-5, 6) if has_gps else "",
                "raw_speed_kmh": sp,
                "speed_kmh": sp,
                "is_moving": 1,
            }
        )
    roi1 = _make_dummy_roi_dict("0000001_EV20260623_100000_F", f"{base_dir}/0000001_EV20260623_100000_F.MP4", duration_s=7.0)
    cal1 = tmp_path / "c1_cal.json"
    cal1.write_text(json.dumps(roi1), encoding="utf-8")
    res1 = integrate_single_clip_telemetry(roi1, cal1, _write_csv(tmp_path / "c1.csv", c1_rows), cfg=cfg)

    # Clip 2 (10:05:00): 0 valid CSV GPS rows (harsh noon glare) + corrupted 490 km probe osd.lon=72.692!
    c2_rows = [
        {
            "frame_idx": t_i * 30,
            "timestamp_s": float(t_i),
            "osd_timestamp": f"2026/06/23 10:05:0{t_i}",
            "lat": "",
            "lon": "",
            "raw_speed_kmh": 36.0,
            "speed_kmh": 36.0,
            "is_moving": 1,
        }
        for t_i in range(6)  # 50 m driven -> session s in [95..145 m]
    ]
    roi2 = _make_dummy_roi_dict(
        "0000002_EV20260623_100500_F",
        f"{base_dir}/0000002_EV20260623_100500_F.MP4",
        duration_s=6.0,
        osd_lat=28.700000,
        osd_lon=72.692056,  # corrupted single-frame probe glitch that must NOT poison session spine!
    )
    cal2 = tmp_path / "c2_cal.json"
    cal2.write_text(json.dumps(roi2), encoding="utf-8")
    res2 = integrate_single_clip_telemetry(roi2, cal2, _write_csv(tmp_path / "c2.csv", c2_rows), cfg=cfg)

    # Clip 3 (10:10:00): valid downstream anchors continuing along +1e-5 deg/m (session s in [145..205 m])
    c3_rows = [
        {
            "frame_idx": t_i * 30,
            "timestamp_s": float(t_i),
            "osd_timestamp": f"2026/06/23 10:10:0{t_i}",
            "lat": 28.700000,
            "lon": round(77.500000 + (145.0 + t_i * 10.0) * 1e-5, 6),
            "raw_speed_kmh": 36.0,
            "speed_kmh": 36.0,
            "is_moving": 1,
        }
        for t_i in range(7)
    ]
    roi3 = _make_dummy_roi_dict("0000003_EV20260623_101000_F", f"{base_dir}/0000003_EV20260623_101000_F.MP4", duration_s=7.0)
    cal3 = tmp_path / "c3_cal.json"
    cal3.write_text(json.dumps(roi3), encoding="utf-8")
    res3 = integrate_single_clip_telemetry(roi3, cal3, _write_csv(tmp_path / "c3.csv", c3_rows), cfg=cfg)

    # Clip 4 (10:15:00): corrupted 58-km OCR glitch (77.080 instead of 77.502) -> pruned & rescued by session spine
    c4_rows = [
        {
            "frame_idx": t_i * 30,
            "timestamp_s": float(t_i),
            "osd_timestamp": f"2026/06/23 10:15:0{t_i}",
            "lat": 28.700000,
            "lon": 77.080000,  # 42 km OCR glitch
            "raw_speed_kmh": 36.0,
            "speed_kmh": 36.0,
            "is_moving": 1,
        }
        for t_i in range(5)
    ]
    roi4 = _make_dummy_roi_dict("0000004_EV20260623_101500_F", f"{base_dir}/0000004_EV20260623_101500_F.MP4", duration_s=5.0)
    cal4 = tmp_path / "c4_cal.json"
    cal4.write_text(json.dumps(roi4), encoding="utf-8")
    res4 = integrate_single_clip_telemetry(roi4, cal4, _write_csv(tmp_path / "c4.csv", c4_rows), cfg=cfg)

    assign_session_gps_to_clips([res3, res1, res4, res2])  # intentionally unsorted input

    # 1. Verify Clip 1 distance-parameterized GPS interpolation (NOT time-linear!)
    for tr in res1.triggers:
        assert tr.gps_source == "exact_or_interp"
        expected_lon = 77.500000 + tr.cum_distance_m * 1e-5
        assert abs(tr.lon - expected_lon) <= 2e-6

    # 2. Verify Clip 2 (0 CSV GPS rows) got 100% valid session-interpolated GPS ignoring 72.692 glitch
    assert len(res2.triggers) >= 5
    for tr in res2.triggers:
        assert math.isfinite(tr.lat) and math.isfinite(tr.lon)
        assert tr.gps_source == "session_neighbor_fallback"
        assert 77.50095 <= tr.lon <= 77.50145

    # 3. Verify Clip 4's 42-km OCR outlier was pruned and extrapolated smoothly near 77.502+
    for tr in res4.triggers:
        assert tr.gps_source == "session_neighbor_fallback"
        assert 77.5018 <= tr.lon <= 77.5040


def test_2km_geoblock_grouping_150m_buffer_and_rfp_merged_lock() -> None:
    """Verify 2.0 km spatial geo-blocks, parallel MCW+SR co-location, rfp_merged <= 500 m test lock & >= 150 m buffer."""
    cfg = load_extractor_config()
    raw_frames: list[dict[str, Any]] = []

    # Build 3 synthetic highway corridors:
    # Corridor A (lat ~ 28.70): co-located parallel `mcw` and `sr` (20 m lateral offset in latitude = 0.00018 deg)
    # spanning 14.0 km eastward (lon from 77.50 to ~77.643, step 25 m -> 560 triggers each)
    m_per_deg_lon_28 = 111_320.0 * math.cos(math.radians(28.70))
    for i in range(560):
        dist_m = i * 25.0
        lon = 77.500000 + dist_m / m_per_deg_lon_28
        for cw, st_id, lat_off in (
            ("MCW", "2_pkg_iii_delhi_meerut_mcw", 0.0),
            ("SR", "2_pkg_iii_delhi_meerut_sr", 20.0 / 111_132.0),
        ):
            raw_frames.append(
                {
                    "frame_id": f"corrA_{cw}_{i:04d}",
                    "image_rel_path": f"images/{st_id}/corrA_{cw}_{i:04d}.jpg",
                    "parent_clip_stem": f"clipA_{cw}",
                    "calibration_json_rel_path": f"calibrations/clipA_{cw}_calibration.json",
                    "stretch_id": st_id,
                    "carriageway_type": cw,
                    "frame_idx": i * 10,
                    "timestamp_s": float(i),
                    "osd_timestamp": "2026/06/23 12:00:00",
                    "speed_kmh": 60.0,
                    "cum_distance_m": dist_m,
                    "lat": round(28.700000 + lat_off, 6),
                    "lon": round(lon, 6),
                    "gps_source": "exact_or_interp",
                    "sharpness_score": 120.0,
                    "road_edge_entropy": 1.6,
                    "v_vp_norm": 0.57,
                    "h_cam_m": 1.75,
                    "v_bonnet_norm": 0.94,
                }
            )

    # Corridor B (Ramban mountain corridor at lat ~ 33.35, lon ~ 75.20, 12 km northward)
    for i in range(480):
        dist_m = i * 25.0
        lat = 33.300000 + dist_m / 111_132.0
        raw_frames.append(
            {
                "frame_id": f"corrB_{i:04d}",
                "image_rel_path": f"images/98_ramban_banihal_mcw/corrB_{i:04d}.jpg",
                "parent_clip_stem": "clipB",
                "calibration_json_rel_path": "calibrations/clipB_calibration.json",
                "stretch_id": "98_ramban_banihal_mcw",
                "carriageway_type": "MCW",
                "frame_idx": i * 10,
                "timestamp_s": float(i),
                "osd_timestamp": "2026/06/22 14:00:00",
                "speed_kmh": 45.0,
                "cum_distance_m": dist_m,
                "lat": round(lat, 6),
                "lon": 75.200000,
                "gps_source": "exact_or_interp",
                "sharpness_score": 140.0,
                "road_edge_entropy": 1.8,
                "v_vp_norm": 0.72,
                "h_cam_m": 1.52,
                "v_bonnet_norm": 0.99,
            }
        )

    # Place 2 Golden Holdout `rfp_merged` coordinates at 1.0 km along Corridor A and 9.5 km along Corridor B
    rfp_points = [
        (28.700050, 77.500000 + 1000.0 / m_per_deg_lon_28),
        (33.300000 + 9500.0 / 111_132.0, 75.200000),
    ]

    active, buffer_ex, summary = assign_spatial_geoblocks_and_splits(
        raw_frames, rfp_merged_source=rfp_points, cfg=cfg
    )

    assert len(active) + len(buffer_ex) == len(raw_frames)
    assert summary["splits"]["train"] > 0
    assert summary["splits"]["val"] > 0
    assert summary["splits"]["test"] > 0
    assert summary["min_train_to_val_gps_m"] is not None and summary["min_train_to_val_gps_m"] >= 150.0
    assert summary["min_train_to_test_gps_m"] is not None and summary["min_train_to_test_gps_m"] >= 150.0
    assert summary["min_train_to_rfp_merged_gps_m"] is not None and summary["min_train_to_rfp_merged_gps_m"] >= 650.0

    # Verify every active frame within <= 500 m of `rfp_points` was locked strictly into `test`
    rfp_la = np.array([p[0] for p in rfp_points])
    rfp_lo = np.array([p[1] for p in rfp_points])
    for f in active:
        d_rfp = min_cross_set_gps_distance_m(
            np.array([f["lat"]]), np.array([f["lon"]]), rfp_la, rfp_lo
        )
        assert d_rfp is not None
        if d_rfp <= 500.0:
            assert f["split"] == "test", f"Frame at {d_rfp:.1f}m from rfp_merged leaked into {f['split']}"

    # Verify co-located parallel MCW and SR frames at identical chainage share the same split (never Train vs Val/Test)
    active_by_id = {f["frame_id"]: f for f in active}
    for i in range(560):
        f_mcw = active_by_id.get(f"corrA_MCW_{i:04d}")
        f_sr = active_by_id.get(f"corrA_SR_{i:04d}")
        if f_mcw is not None and f_sr is not None:
            assert f_mcw["geoblock_id"] == f_sr["geoblock_id"]
            assert f_mcw["split"] == f_sr["split"]


def test_full_150_real_module1_clips_integration_and_zero_leakage_split() -> None:
    """Fast (<1.5s) verification across all 171 real Module 1 video CSVs (150 seed + 21 Faridabad-KMP) + 493 rfp_merged holdout JSONs."""
    m1_dir = Path(__file__).resolve().parents[2] / "nhai_roi_pipeline" / "outputs" / "videos_full"
    rfp_dir = Path(__file__).resolve().parents[2] / "nhai_roi_pipeline" / "outputs" / "rfp_merged_full"
    if not m1_dir.exists() or not rfp_dir.exists():
        pytest.skip("Module 1 full outputs not present in workspace")

    cfg = load_extractor_config()
    clips = load_and_integrate_module1_videos(m1_dir, cfg=cfg)
    assert len(clips) == 171

    raw_rows = []
    for cl in clips:
        for tr in cl.triggers:
            assert math.isfinite(tr.lat) and math.isfinite(tr.lon), f"Missing GPS on {cl.clip_stem}"
            assert 8.0 <= tr.lat <= 37.5 and 68.0 <= tr.lon <= 98.0, f"Out-of-India GPS on {cl.clip_stem}: {(tr.lat, tr.lon)}"
            assert tr.gps_source in ("exact_or_interp", "session_neighbor_fallback")
            raw_rows.append(
                {
                    "frame_id": f"{cl.clip_stem}__f{tr.target_frame_idx:05d}__s{int(round(tr.cum_distance_m)):05d}m",
                    "image_rel_path": f"images/{cl.stretch_id}/{cl.clip_stem}.jpg",
                    "parent_clip_stem": cl.clip_stem,
                    "calibration_json_rel_path": f"calibrations/{cl.clip_stem}_calibration.json",
                    "stretch_id": cl.stretch_id,
                    "carriageway_type": cl.carriageway_type,
                    "frame_idx": tr.target_frame_idx,
                    "timestamp_s": tr.t_trig_s,
                    "osd_timestamp": tr.osd_timestamp,
                    "speed_kmh": tr.speed_kmh,
                    "cum_distance_m": tr.cum_distance_m,
                    "lat": tr.lat,
                    "lon": tr.lon,
                    "gps_source": tr.gps_source,
                    "sharpness_score": 100.0,
                    "road_edge_entropy": 1.5,
                    "v_vp_norm": 0.58,
                    "h_cam_m": 1.70,
                    "v_bonnet_norm": 0.95,
                }
            )

    active, _buf, summary = assign_spatial_geoblocks_and_splits(raw_rows, rfp_merged_source=rfp_dir, cfg=cfg)
    assert len(active) > 20_000
    assert summary["min_train_to_val_gps_m"] >= 150.0
    assert summary["min_train_to_test_gps_m"] >= 150.0
    assert summary["min_train_to_rfp_merged_gps_m"] >= 650.0
    assert set(MANIFEST_COLUMNS).issubset(set(active[0].keys()))


def test_convert_helium_yx1000_to_cvat_and_sam2_ignore_replacement(tmp_path: Path) -> None:
    """Test [y, x] (0..1000) -> (2560, 1440) [x, y] conversion + SAM 2.1 ignore_region replacement."""
    # 1. Direct coordinate math check: [y=840, x=210] -> [x = 210*2.56 = 537.6, y = 840*1.44 = 1209.6]
    xy = convert_helium_yx1000_to_pixel_xy([[840, 210], [500, 1050], [-10, 500]], width=2560, height=1440)
    assert xy[0] == [537.6, 1209.6]
    assert xy[1] == [2560.0, 720.0]  # clipped cleanly to [0, W] x [0, H]
    assert xy[2] == [1280.0, 0.0]

    # 2. Full `convert_helium_predictions_to_cvat` test on exact prompt sample JSON format
    pool_dir = tmp_path / "pool"
    (pool_dir / "calibrations").mkdir(parents=True)
    clip_stem = "0000048_EV20260623_150547_F"
    fid = f"{clip_stem}__f00120__s00032m"

    roi = _make_dummy_roi_dict(clip_stem, f"data/{clip_stem}.MP4", width=2560, height=1440)
    (pool_dir / "calibrations" / f"{clip_stem}_calibration.json").write_text(
        json.dumps(roi), encoding="utf-8"
    )
    (pool_dir / "frames_manifest.jsonl").write_text(
        json.dumps(
            {
                "frame_id": fid,
                "parent_clip_stem": clip_stem,
                "calibration_json_rel_path": f"calibrations/{clip_stem}_calibration.json",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # Exact Helium JSON schema: [{"label": "ego_carriageway", "polygon": [[840, 210], ...]}, ...]
    # Note coarse Helium `ignore_region` starting way up at y_norm=750 (1080 px) — must be DROPPED
    # and replaced by Module 1's SAM 2.1 ego_vehicle_mask (y in [1320..1440], x in [180..2380])!
    sample_helium_json = [
        {"label": "sky", "polygon": [[0, 0], [0, 1000], [570, 1000], [570, 0]]},
        {"label": "ego_carriageway", "polygon": [[840, 210], [580, 450], [580, 550], [840, 790]]},
        {"label": "pgr", "polygon": [[560, 480], [520, 480], [520, 520], [560, 520]]},
        {"label": "cc_barrier", "polygon": [[820, 800], [600, 560], [600, 620], [820, 920]]},
        {"label": "ignore_region", "polygon": [[750, 0], [1000, 0], [1000, 1000], [750, 1000]]},
    ]
    preds_dir = tmp_path / "helium_preds"
    preds_dir.mkdir()
    (preds_dir / f"{fid}.json").write_text(json.dumps(sample_helium_json), encoding="utf-8")

    out_cvat_dir = tmp_path / "cvat_out"
    res = convert_helium_predictions_to_cvat(
        predictions_path=preds_dir,
        dataset_dir=pool_dir,
        output_dir=out_cvat_dir,
        mask_wh=(1024, 576),
    )

    assert res["frames_converted"] == 1
    assert res["helium_ignore_polygons_replaced_with_sam2"] == 1
    assert res["semantic_polygons_written"] == 4

    # Parse generated CVAT 1.1 XML and verify coordinates, aliases, and SAM 2.1 ignore_region replacement
    tree = ET.parse(res["cvat_xml_path"])
    root = tree.getroot()
    img_el = root.find("image")
    assert img_el is not None
    assert img_el.attrib["name"] == f"{fid}.jpg"
    assert img_el.attrib["width"] == "2560"
    assert img_el.attrib["height"] == "1440"

    polys_by_label: dict[str, ET.Element] = {p.attrib["label"]: p for p in img_el.findall("polygon")}
    assert set(polys_by_label.keys()) == {
        "sky_background",
        "ego_carriageway",
        "pgr_corridor",
        "cc_barrier_corridor",
        "ignore_region",
    }

    # First vertex of ego_carriageway ([840, 210]) -> "537.60,1209.60"
    ego_pts = polys_by_label["ego_carriageway"].attrib["points"].split(";")
    assert ego_pts[0] == "537.60,1209.60"

    # ignore_region must have z_order="10" and exact SAM 2.1 y=1320.00 (NOT Helium's coarse 750*1.44=1080.00!)
    ig_el = polys_by_label["ignore_region"]
    assert ig_el.attrib["z_order"] == "10"
    assert "180.00,1320.00" in ig_el.attrib["points"]
    assert "1080.00" not in ig_el.attrib["points"]

    # Verify 1024x576 indexed PNG mask pixel IDs (0=ego_carriageway, 7=pgr_corridor, 10=sky_background, 255=SAM2 ego)
    mask_png = cv2.imread(str(Path(res["masks_dir"]) / f"{fid}.png"), cv2.IMREAD_UNCHANGED)
    assert mask_png is not None and mask_png.shape == (576, 1024)
    # Center of ego_carriageway (y_norm=750 -> y=432, x_norm=500 -> x=512): NOT erased by Helium's dropped y>=750 ignore!
    assert int(mask_png[432, 512]) == 0
    # Center of pgr_corridor (y_norm=540 -> y=311, x_norm=500 -> x=512): train_id = 7
    assert int(mask_png[311, 512]) == 7
    # Inside SAM 2.1 ego bonnet (y=1380/1440*576=552, x=512): ignore_index = 255
    assert int(mask_png[552, 512]) == 255

    # Also verify `--mask-resolution native` produces exact (1440, 2560) native PNG training masks
    out_native_dir = tmp_path / "cvat_out_native"
    res_nat = convert_helium_predictions_to_cvat(
        predictions_path=preds_dir,
        dataset_dir=pool_dir,
        output_dir=out_native_dir,
        mask_resolution="native",
    )
    assert res_nat["mask_resolution"] == "native"
    mask_nat = cv2.imread(str(Path(res_nat["masks_dir"]) / f"{fid}.png"), cv2.IMREAD_UNCHANGED)
    assert mask_nat is not None and mask_nat.shape == (1440, 2560)
    assert int(mask_nat[1380, 1280]) == 255


def test_helium_native_2k_default_downscaled_1024_and_round2_repulsion(tmp_path: Path) -> None:
    """Verify native-2K zero-copy default, explicit 1024x576 export, and Round-2 `--exclude-seed-dirs` DINOv2 repulsion."""
    cfg = load_extractor_config()
    pool_dir = tmp_path / "pool_seed"
    (pool_dir / "calibrations").mkdir(parents=True)
    (pool_dir / "embeddings").mkdir(parents=True)

    clip_stem = "0000051_NO20260623_151626_F"
    roi = _make_dummy_roi_dict(clip_stem, f"data/{clip_stem}.MP4", width=2560, height=1440)
    (pool_dir / "calibrations" / f"{clip_stem}_calibration.json").write_text(
        json.dumps(roi), encoding="utf-8"
    )

    # Create one reference 2560x1440 JPEG and hardlink synthetic pool frames from it for speed
    master_jpg = tmp_path / "master_2k.jpg"
    dummy_2k = np.full((1440, 2560, 3), 128, dtype=np.uint8)
    cv2.imwrite(str(master_jpg), dummy_2k, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    rng = np.random.default_rng(123)
    # Create 4 distinct orthogonal basis directions in 384-D embedding space
    basis = rng.standard_normal((6, 384)).astype(np.float32)
    basis /= np.linalg.norm(basis, axis=1, keepdims=True)

    stretches = [
        "2_pkg_iii_delhi_meerut_sr",
        "6_badarpur_elevated_mcw",
        "98_ramban_banihal_mcw",
    ]
    manifest_rows = []
    fids_all = []
    embs_all = []

    idx_global = 0
    for st_idx, st_id in enumerate(stretches):
        (pool_dir / "images" / st_id).mkdir(parents=True, exist_ok=True)
        for sp, count in (("train", 12), ("val", 4)):
            for k in range(count):
                fid = f"{clip_stem}__{st_idx}_{sp}_f{idx_global:05d}__s{k * 16:05d}m"
                rel_img = f"images/{st_id}/{fid}.jpg"
                (pool_dir / rel_img).write_bytes(master_jpg.read_bytes())

                # Give k=0 highest entropy along basis[0]; make k=1..5 near-clones of basis[0],
                # and k=6..11 orthogonal distinct scenes along basis[1..5] so Round-2 repulsion is tested!
                if k == 0:
                    vec = basis[0].copy()
                    ent = 3.5
                elif k < 6 and sp == "train":
                    vec = basis[0] + 0.01 * rng.standard_normal(384).astype(np.float32)
                    ent = 3.2 - 0.05 * k  # High entropy, but nearly identical to Round 1's k=0!
                else:
                    b_pick = basis[1 + (k % 5)]
                    vec = b_pick + 0.03 * rng.standard_normal(384).astype(np.float32)
                    ent = 1.8
                vec /= np.linalg.norm(vec)

                manifest_rows.append(
                    {
                        "frame_id": fid,
                        "image_rel_path": rel_img,
                        "parent_clip_stem": clip_stem,
                        "calibration_json_rel_path": f"calibrations/{clip_stem}_calibration.json",
                        "stretch_id": st_id,
                        "carriageway_type": "SR" if "sr" in st_id else "MCW",
                        "frame_idx": idx_global * 15,
                        "timestamp_s": float(idx_global),
                        "osd_timestamp": "2026/06/23 15:16:26",
                        "speed_kmh": 45.0,
                        "cum_distance_m": float(k * 16.0),
                        "lat": 28.70 + 0.001 * idx_global,
                        "lon": 77.60 + 0.001 * idx_global,
                        "gps_source": "exact_or_interp",
                        "geoblock_id": f"gb_{st_idx}_{sp}",
                        "split": sp,
                        "sharpness_score": 150.0,
                        "road_edge_entropy": ent,
                        "v_vp_norm": 0.57,
                        "h_cam_m": 1.72,
                        "v_bonnet_norm": 0.92,
                    }
                )
                fids_all.append(fid)
                embs_all.append(vec.astype(np.float16))
                idx_global += 1

    with (pool_dir / "frames_manifest.jsonl").open("w", encoding="utf-8") as fm:
        for r in manifest_rows:
            fm.write(json.dumps(r) + "\n")
    np.savez(
        pool_dir / "embeddings" / "dinov2_vits14_fp16.npz",
        frame_ids=np.asarray(fids_all, dtype="<U96"),
        embeddings=np.stack(embs_all, axis=0),
    )

    # 1. Round 1 with DEFAULT `--helium-resolution native`: must NOT create `images_1024x576`!
    r1_summary = prepare_helium_seed_pack(
        dataset_dir=pool_dir,
        num_train=3,
        num_val=3,
        cfg=cfg,
    )
    r1_dir = Path(r1_summary["output_dir"])
    assert r1_dir.name == "corridor_seed_6"
    assert r1_summary["helium_resolution"] == "native"
    assert r1_summary["helium_input_dir"] == r1_summary["images_2k_dir"]
    assert not (r1_dir / "images_1024x576").exists()
    r1_jpgs = sorted((r1_dir / "images_2k").glob("*.jpg"))
    assert len(r1_jpgs) == 6
    chk_2k = cv2.imread(str(r1_jpgs[0]), cv2.IMREAD_COLOR)
    assert chk_2k is not None and chk_2k.shape == (1440, 2560, 3)
    r1_ids = {p.stem for p in r1_jpgs}

    # 2. Round 2 with `--exclude-seed-dirs` + `--total-frames 12` (auto-splits 10 train / 2 val):
    # Must have ZERO overlap with Round 1, auto-name `corridor_seed_12_round2`, and repel near-clones k=1..5!
    r2_summary = prepare_helium_seed_pack(
        dataset_dir=pool_dir,
        total_frames=12,
        exclude_seed_dirs=[r1_dir],
        cfg=cfg,
    )
    r2_dir = Path(r2_summary["output_dir"])
    assert r2_dir.name == "corridor_seed_12_round2"
    assert r2_summary["train_selected"] == 10 and r2_summary["val_selected"] == 2
    assert r2_summary["excluded_prior_frames"] == 6
    r2_ids = {p.stem for p in (r2_dir / "images_2k").glob("*.jpg")}
    assert len(r2_ids) == 12
    assert (r1_ids & r2_ids) == set(), f"Round-2 leaked Round-1 frames: {r1_ids & r2_ids}"

    # Because k=0 (basis[0]) was picked in Round 1 for each stretch's train split, Round 2's repulsion
    # must avoid the redundant basis[0] near-clones (s00016m..s00080m) and pick the orthogonal k>=6 frames!
    r2_train_ids = [
        json.loads(ln)["frame_id"]
        for ln in (r2_dir / "seed_manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip() and json.loads(ln)["split"] == "train"
    ]
    near_clone_picks = [fid for fid in r2_train_ids if any(tag in fid for tag in ("s00016m", "s00032m", "s00048m"))]
    assert near_clone_picks == [], f"DINOv2 prior repulsion failed; picked Round-1 near-clones: {near_clone_picks}"

    # 3. Explicit `--helium-resolution 1024x576` still creates downscaled `images_1024x576/` on demand
    r_low = prepare_helium_seed_pack(
        dataset_dir=pool_dir,
        output_dir=pool_dir / "corridor_seed_lowres",
        num_train=4,
        num_val=2,
        helium_resolution="1024x576",
        cfg=cfg,
    )
    assert r_low["helium_resolution"] == "1024x576"
    low_jpgs = sorted((pool_dir / "corridor_seed_lowres" / "images_1024x576").glob("*.jpg"))
    assert len(low_jpgs) == 6
    chk_low = cv2.imread(str(low_jpgs[0]), cv2.IMREAD_COLOR)
    assert chk_low is not None and chk_low.shape == (576, 1024, 3)

    # 4. Stretch-filtered expansion (`stretches=["2_pkg_iii_delhi_meerut_sr"]`) returns ONLY that stretch
    r_sr = prepare_helium_seed_pack(
        dataset_dir=pool_dir,
        output_dir=pool_dir / "corridor_seed_sr_only",
        total_frames=6,
        exclude_seed_dirs=[r1_dir],
        stretches=["2_pkg_iii_delhi_meerut_sr"],
        cfg=cfg,
    )
    assert r_sr["stretches_filter"] == ["2_pkg_iii_delhi_meerut_sr"]
    assert list(r_sr["per_stretch"].keys()) == ["2_pkg_iii_delhi_meerut_sr"]
    assert r_sr["total_selected"] == 6


def test_bowtie_topology_repair_dual_2k_masks_completeness_and_triage(tmp_path: Path) -> None:
    """Verify figure-8 bowtie & 0000011 hairpin repair, 100% seed_manifest completeness on failed Helium frames,
    dual 2560x1440 + 1024x576 masks, and all 5 CVAT triage flags (`cvat_review_triage.csv` & `CVAT_CLEANUP_GUIDE.md`).
    """
    # 1A. Figure-8 self-intersecting bowtie polygon -> repaired into clean simple contours (0 self-intersections)
    bowtie_xy = [[300.0, 1050.0], [950.0, 1380.0], [950.0, 1050.0], [300.0, 1380.0]]
    assert has_polygon_self_intersection(bowtie_xy) is True
    clean_parts, was_rep = repair_polygon_topology_2k(bowtie_xy, width=2560, height=1440, approx_eps_px=2.0)
    assert was_rep is True
    assert len(clean_parts) >= 2
    for part in clean_parts:
        assert 3 <= len(part) <= 20
        assert has_polygon_self_intersection(part) is False

    # 1B. Exact `0000011` hairpin spike `[865,395]->[845,385]->[835,355]->[840,415]` -> needle [835,355] removed!
    yx_0000011 = [
        [1000, 260], [950, 315], [900, 365], [865, 395],
        [845, 385], [835, 355], [840, 415],
        [865, 445], [900, 480], [950, 525], [1000, 575],
    ]
    xy_0000011 = convert_helium_yx1000_to_pixel_xy(yx_0000011, 2560, 1440)
    rep_11, changed_11 = repair_polygon_topology_2k(xy_0000011, width=2560, height=1440)
    assert changed_11 is True
    assert len(rep_11) == 1
    assert [round(355 * 2.56, 2), round(835 * 1.44, 2)] not in rep_11[0]
    assert has_polygon_self_intersection(rep_11[0]) is False

    # 2. Build 4-frame `corridor_seed_4` folder + `polygons_json/` covering all 5 triage rules + failed frame
    pool_dir = tmp_path / "nhai_8m_pool"
    seed_dir = pool_dir / "corridor_seed_4"
    (pool_dir / "calibrations").mkdir(parents=True)
    (seed_dir / "images_2k").mkdir(parents=True)
    preds_dir = tmp_path / "polygons_json"
    preds_dir.mkdir(parents=True)

    clip_stem = "0000059_NO20260623_155518_F"
    roi = _make_dummy_roi_dict(clip_stem, f"data/{clip_stem}.MP4", width=2560, height=1440)
    (pool_dir / "calibrations" / f"{clip_stem}_calibration.json").write_text(json.dumps(roi), encoding="utf-8")

    dummy_img = np.full((1440, 2560, 3), 135, dtype=np.uint8)
    seed_specs = [
        # (frame_id, stretch_id, cw_type, split)
        (f"{clip_stem}__f00100__s00040m", "2_pkg_iii_delhi_meerut_sr", "SR", "train"),
        (f"{clip_stem}__f00200__s00080m", "98_ramban_banihal_mcw", "MCW", "train"),
        (f"{clip_stem}__f00300__s00120m", "98_ramban_banihal_mcw", "MCW", "val"),
        (f"{clip_stem}__f00400__s00160m", "3_pkg_iv_delhi_meerut_mcw", "MCW", "train"),
    ]
    with (seed_dir / "seed_manifest.jsonl").open("w", encoding="utf-8") as fm:
        for fid, st_id, cw_t, sp_l in seed_specs:
            cv2.imwrite(str(seed_dir / "images_2k" / f"{fid}.jpg"), dummy_img)
            fm.write(
                json.dumps(
                    {
                        "frame_id": fid,
                        "parent_clip_stem": clip_stem,
                        "calibration_json_rel_path": f"calibrations/{clip_stem}_calibration.json",
                        "stretch_id": st_id,
                        "carriageway_type": cw_t,
                        "split": sp_l,
                    }
                )
                + "\n"
            )

    # Frame 0 (SR): Tall flyover RE wall (`y_norm: 0..1000` labeled `cc_barrier_corridor`) + foreground vehicle cutout
    fid_sr = seed_specs[0][0]
    (preds_dir / f"{fid_sr}.json").write_text(
        json.dumps(
            {
                "image_name": f"{fid_sr}.jpg",
                "status": "OK",
                "polygons": [
                    {"label": "ego_carriageway", "polygon": [[1000, 0], [600, 350], [600, 550], [1000, 780]]},
                    # Tall RE wall rising to y=0 (well above v_vp=820 - 0.14*1440 = 618.4, span=1440 > 0.32*1440)
                    {"label": "cc_barrier_corridor", "polygon": [[0, 740], [0, 1000], [1000, 1000], [600, 550]]},
                    # Foreground vehicle cutout (`sky_background`) sitting ON TOP of ego_carriageway
                    {"label": "sky_background", "polygon": [[720, 380], [720, 460], [830, 460], [830, 380]]},
                    {"label": "ignore_region", "polygon": [[900, 0], [1000, 0], [1000, 1000], [900, 1000]]},
                ],
            }
        ),
        encoding="utf-8",
    )

    # Frame 1 (Ramban): Failed Helium JSON (`status != "OK"`, `polygons: []`, like `0000031`)
    fid_fail = seed_specs[1][0]
    (preds_dir / f"{fid_fail}.json").write_text(
        json.dumps({"image_name": f"{fid_fail}.jpg", "status": "FAILED: 403 PERMISSION_DENIED", "polygons": []}),
        encoding="utf-8",
    )

    # Frame 2 (Ramban): Undivided mountain road with bowtie loop & missing `opposite_carriageway`
    fid_ramban = seed_specs[2][0]
    (preds_dir / f"{fid_ramban}.json").write_text(
        json.dumps(
            {
                "image_name": f"{fid_ramban}.jpg",
                "status": "OK",
                "polygons": [
                    # Bowtie self-intersecting ego_carriageway
                    {"label": "ego_carriageway", "polygon": [[700, 200], [950, 800], [700, 800], [950, 200]]},
                ],
            }
        ),
        encoding="utf-8",
    )

    # Frame 3 (Pkg-IV Divided MCW): Barrier present, `opposite_carriageway` absent
    fid_mcw = seed_specs[3][0]
    (preds_dir / f"{fid_mcw}.json").write_text(
        json.dumps(
            {
                "image_name": f"{fid_mcw}.jpg",
                "status": "OK",
                "polygons": [
                    {"label": "ego_carriageway", "polygon": [[980, 100], [600, 460], [600, 540], [980, 900]]},
                    {"label": "mbcb_corridor", "polygon": [[980, 900], [600, 540], [590, 550], [960, 950]]},
                ],
            }
        ),
        encoding="utf-8",
    )

    out_dir = seed_dir / "helium_cvat_2k"
    res = convert_helium_predictions_to_cvat(
        predictions_path=preds_dir,
        dataset_dir=seed_dir,
        output_dir=out_dir,
        qa_overlays_mode="flagged",
    )

    # All 4/4 seed_manifest frames must appear in XML (including failed frame 1!)
    assert res["frames_converted"] == 4
    assert res["valid_helium_frames"] == 3
    assert res["failed_helium_frames"] == 1
    assert res["topology_repaired_polygons"] >= 1
    assert res["flag_counts"] == {
        "FAILED_HELIUM": 1,
        "SUSPECT_RE_WALL_AS_CC_BARRIER": 1,
        "UNEXPECTED_UNDIVIDED_OPPOSITE_LANE": 0,
        "SUSPECT_OUTER_OR_SR_MEDIAN_BED": 0,
        "SUSPECT_ISOLATED_SHORT_CC_BARRIER": 0,
        "CHECK_MCW_FOOTPATH": 0,
        "CHECK_SR_DRAIN_OR_FOOTPATH": 1,
        "CHECK_DIVIDED_OPPOSITE_ROAD": 1,
    }

    # Verify XML has all 4 `<image>` tags in exact `images_2k/` alphabetical order, and failed frame has SAM 2.1 ignore_region
    xml_root = ET.parse(res["cvat_xml_path"]).getroot()
    img_els = xml_root.findall("image")
    assert [el.attrib["name"] for el in img_els] == [f"{s[0]}.jpg" for s in seed_specs]
    fail_polys = img_els[1].findall("polygon")
    assert len(fail_polys) == 1 and fail_polys[0].attrib["label"] == "ignore_region"
    assert fail_polys[0].attrib["z_order"] == "10"

    # Verify dual native 2560x1440 AND 1024x576 masks + foreground `sky_background` cutout (`10`) on top of road (`0`)
    m2k = cv2.imread(str(Path(res["masks_2560x1440_dir"]) / f"{fid_sr}.png"), cv2.IMREAD_UNCHANGED)
    m1k = cv2.imread(str(Path(res["masks_1024x576_dir"]) / f"{fid_sr}.png"), cv2.IMREAD_UNCHANGED)
    assert m2k is not None and m2k.shape == (1440, 2560)
    assert m1k is not None and m1k.shape == (576, 1024)
    # Inside foreground vehicle cutout (y_norm=775 -> y_2k=1116, x_norm=420 -> x_2k=1075): must be 10 (sky_background), NOT 0!
    assert int(m2k[1116, 1075]) == 10
    # Adjacent unobstructed road (y_norm=880 -> y_2k=1267, x_norm=420 -> x_2k=1075): must be 0 (ego_carriageway)
    assert int(m2k[1267, 1075]) == 0
    # Failed frame mask must be 255 (`ignore_index`) everywhere until annotated
    m_fail = cv2.imread(str(Path(res["masks_2560x1440_dir"]) / f"{fid_fail}.png"), cv2.IMREAD_UNCHANGED)
    assert m_fail is not None and np.all(m_fail == 255)

    # Verify `cvat_review_triage.csv` puts `FAILED_HELIUM` at Row #1 (`P0_CRITICAL`) and `SUSPECT_RE_WALL` at Row #2 (`P1_HIGH`)
    with Path(res["triage_csv_path"]).open("r", encoding="utf-8") as fc:
        triage_list = list(csv.DictReader(fc))
    assert len(triage_list) == 4
    assert triage_list[0]["frame_id"] == fid_fail and triage_list[0]["priority"] == "P0_CRITICAL"
    assert triage_list[1]["frame_id"] == fid_sr and triage_list[1]["priority"] == "P1_HIGH"
    assert Path(res["cleanup_guide_md_path"]).exists()
    assert (Path(res["qa_overlays_2k_dir"]) / f"{fid_sr}_overlay.jpg").exists()
