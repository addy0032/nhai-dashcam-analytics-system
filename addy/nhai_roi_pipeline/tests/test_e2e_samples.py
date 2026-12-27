"""End-to-end integration tests on real workspace 2K videos, 1080p downscaled fixtures, and rfp_merged images.

Strictly READ-ONLY on `data/`. Writes all outputs to `addy/nhai_roi_pipeline/outputs/`
and temporary downscaled fixtures to `addy/nhai_roi_pipeline/tmp_fixtures/`.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import torch

from src.config import PACKAGE_ROOT, load_config
from src.geometry import (
    assert_nearfield_planar_consistency,
    assert_strict_iso_monotonicity,
    build_ignore_mask,
    decode_coco_rle,
)
from src.image_calibrator import calibrate_images_batch
from src.roi_exporter import (
    compute_2k_1080p_consistency,
    export_cvat_guides,
    generate_qa_report_html,
    render_composite_preview,
    render_svg_overlay,
    render_transparent_overlay_png,
    save_roi_json,
    save_roi_manifest,
)
from src.video_calibrator import calibrate_video, finalize_video_gpu_stage, prepare_video_cpu_stage
from src.video_io import create_downscaled_video_fixture, probe_video
from src.vision_models import ModelPool

REPO_ROOT = PACKAGE_ROOT.parent.parent
DATA_VIDEOS_ROOT = REPO_ROOT / "data" / "raw_videos" / "2026" / "week_26_22-06_to_28-06"
DATA_RFP_IMAGES = REPO_ROOT / "data" / "rfp_merged" / "images"
OUTPUTS_ROOT = PACKAGE_ROOT / "outputs"
TMP_FIXTURES_ROOT = PACKAGE_ROOT / "tmp_fixtures"


def _pick_clip(stretch_prefix: str, min_dur_s: float = 15.0, max_dur_s: float = 180.0) -> Path | None:
    """Pick a medium-duration clip from a highway stretch folder for fast, realistic E2E validation."""
    matches = sorted(DATA_VIDEOS_ROOT.glob(f"{stretch_prefix}*"))
    if not matches:
        return None
    vids = sorted(matches[0].rglob("*.MP4"), key=lambda p: p.stat().st_size)
    best: Path | None = None
    for v in vids:
        meta = probe_video(v)
        if min_dur_s <= meta.duration_s <= max_dur_s:
            return v
        if meta.duration_s >= min_dur_s and best is None:
            best = v
    return best or (vids[-1] if vids else None)


def _assert_valid_roi_dict(roi: dict[str, Any], expected_cutoffs: list[float]) -> None:
    assert roi["width"] > 0 and roi["height"] > 0
    assert roi["mode"] in ("video", "single_image")
    assert roi["camera_profile"] in ("cp_f86c", "unknown")
    assert 0.0 < roi["confidence_score"] <= 1.0
    assert 1.15 <= roi["h_cam_m"] <= 2.30
    vp = roi["vanishing_point"]
    assert 0.15 <= vp["u_norm"] <= 0.85
    assert 0.25 <= vp["v_norm"] <= 0.88
    assert "rle" in roi["ego_vehicle_mask"] and "polygons" in roi["ego_vehicle_mask"]

    iso = roi["iso_distance_polylines"]
    for z in expected_cutoffs:
        key = f"{int(z)}m" if float(z).is_integer() else f"{z:g}m"
        assert key in iso, f"Missing RFP cutoff {key}"
    # Mid-range & far cutoffs (10m..45m) must have non-empty valid polylines & strict ordering
    for key in ("10m", "15m", "20m", "25m", "35m", "45m"):
        assert len(iso[key]) >= 2, f"Empty polyline at {key}"
    assert_strict_iso_monotonicity(iso, roi["horizon_polyline"], roi["width"], roi["height"])
    assert_nearfield_planar_consistency(roi, tol_rel=0.08)

    # Verify build_ignore_mask produces valid mask & polygons
    ign = build_ignore_mask(roi, z_max_m=20.0)
    assert ign["mask"].shape == (roi["height"], roi["width"])
    assert len(ign["polygons"]) >= 1


@pytest.mark.skipif(not DATA_VIDEOS_ROOT.exists() or not DATA_RFP_IMAGES.exists(), reason="Workspace sample data not present")
def test_e2e_dual_mode_pipeline_and_qa_report() -> None:
    """Run full dual-mode pipeline on 2K videos, 1080p downscaled fixtures, and multi-res rfp_merged images."""
    cfg = load_config()
    OUTPUTS_ROOT.mkdir(parents=True, exist_ok=True)
    TMP_FIXTURES_ROOT.mkdir(parents=True, exist_ok=True)
    diag_dir = OUTPUTS_ROOT / "diagnostics"
    overlay_dir = OUTPUTS_ROOT / "overlays"
    vid_out_dir = OUTPUTS_ROOT / "videos"
    img_out_dir = OUTPUTS_ROOT / "images"

    qa_items: list[dict[str, Any]] = []
    consistency_rows: list[dict[str, Any]] = []
    all_entries: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # 1. Pathway A: Video Mode across all 4 stretches (Delhi-Vadodara, Delhi-Meerut, Badarpur, Ramban) + 1080p
    # ------------------------------------------------------------------
    clip_dvg = _pick_clip("41_Delhi_Vadodara", min_dur_s=18.0, max_dur_s=45.0)
    clip_dme = _pick_clip("2_Package_III_Delhi_Meerut", min_dur_s=20.0, max_dur_s=70.0)
    clip_badarpur = _pick_clip("6_O_M_of_6L_of_Badarpur", min_dur_s=20.0, max_dur_s=120.0)
    clip_ramban = _pick_clip("98_Balance_works", min_dur_s=15.0, max_dur_s=45.0)

    selected_videos: list[tuple[str, Path]] = []
    if clip_dvg:
        selected_videos.append(("Delhi-Vadodara (2K, White Bonnet + Reflection)", clip_dvg))
    if clip_dme:
        selected_videos.append(("Delhi-Meerut Pkg-III (2K, Blue/White Bonnet)", clip_dme))
    if clip_badarpur:
        selected_videos.append(("Badarpur Elevated (2K)", clip_badarpur))
    if clip_ramban:
        selected_videos.append(("Ramban-Banihal NH-44 (2K, Mountain Low-VP)", clip_ramban))

    assert len(selected_videos) >= 2, "Expected at least 2 sample videos in data/raw_videos"

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    # Auto-generate temporary 1080p downscaled video fixture BEFORE async loop so all 4 clips run through prefetch pipeline
    ref_2k_video = clip_dvg or selected_videos[0][1]
    fixture_1080_vid = TMP_FIXTURES_ROOT / f"{ref_2k_video.stem}_1080p.mp4"
    create_downscaled_video_fixture(ref_2k_video, fixture_1080_vid, target_w=1920, target_h=1080, max_duration_s=45.0)
    video_jobs = list(selected_videos) + [(f"1080p Fixture", fixture_1080_vid)]

    vid_rois_by_path: dict[Path, dict[str, Any]] = {}
    try:
        with ThreadPoolExecutor(max_workers=1) as prefetch_pool:
            next_fut = prefetch_pool.submit(prepare_video_cpu_stage, video_jobs[0][1], cfg, "auto", vid_out_dir)
            for idx, (label, vpath) in enumerate(video_jobs):
                prep = next_fut.result()
                next_fut = (
                    prefetch_pool.submit(prepare_video_cpu_stage, video_jobs[idx + 1][1], cfg, "auto", vid_out_dir)
                    if (idx + 1) < len(video_jobs)
                    else None
                )
                roi, rep_bgr = finalize_video_gpu_stage(prep, cfg)
                _assert_valid_roi_dict(roi, cfg.geometry.distance_cutoffs_m)
                assert roi["camera_profile"] == "cp_f86c"
                assert roi["osd"]["has_osd"] is True
                assert Path(roi["osd"]["telemetry_csv"]).exists()

                save_roi_json(roi, vid_out_dir / f"{vpath.stem}_calibration.json")
                ov = render_transparent_overlay_png(roi, cfg, output_path=overlay_dir / f"{vpath.stem}_overlay.png")
                render_svg_overlay(roi, cfg, output_path=overlay_dir / f"{vpath.stem}_overlay.svg")
                comp = render_composite_preview(
                    rep_bgr, roi, cfg, output_path=diag_dir / f"{vpath.stem}_preview.jpg", overlay_bgra=ov
                )
                vid_rois_by_path[vpath] = roi
                all_entries.append(roi)
                qa_items.append({"roi": roi, "orig_bgr": rep_bgr, "comp_bgr": comp, "title": f"{label} — {vpath.name}"})

        ref_2k_roi = vid_rois_by_path[ref_2k_video]
        roi_1080_v = vid_rois_by_path[fixture_1080_vid]
        assert (roi_1080_v["width"], roi_1080_v["height"]) == (1920, 1080)

        # Both Badarpur (0000016) AND Ramban-Banihal (0000028) must calibrate cleanly via video_lk_physics
        # with zero lk_out_of_bounds flags and realistic mountain/urban patrol-vehicle heights!
        for clip_name, clip_path, h_lo, h_hi in (
            ("Badarpur", clip_badarpur, 1.40, 1.96),
            ("Ramban-Banihal", clip_ramban, 1.32, 1.78),
        ):
            if clip_path is not None and clip_path in vid_rois_by_path:
                c_roi = vid_rois_by_path[clip_path]
                assert c_roi["calibration_method"].startswith("video_lk_physics"), (
                    f"Expected {clip_name} video_lk_physics, got {c_roi['calibration_method']} (flags={c_roi['flags']})"
                )
                assert not any(f.startswith("lk_out_of_bounds") for f in c_roi["flags"]), (
                    f"{clip_name} had lk_out_of_bounds flags: {c_roi['flags']}"
                )
                assert h_lo <= c_roi["h_cam_m"] <= h_hi, (
                    f"{clip_name} h_cam_m={c_roi['h_cam_m']} out of [{h_lo}, {h_hi}]"
                )

        # Delhi-Meerut Pkg-III (0000048 — blue/white striped pickup RPV): striped bonnet masked & tall cab height bounded
        if clip_dme is not None and clip_dme in vid_rois_by_path:
            dme_roi = vid_rois_by_path[clip_dme]
            assert dme_roi["v_bonnet_norm"] <= 0.94, (
                f"Delhi-Meerut striped bonnet not masked: v_bonnet_norm={dme_roi['v_bonnet_norm']}"
            )
            assert 1.45 <= dme_roi["h_cam_m"] <= 2.05, (
                f"Delhi-Meerut h_cam_m={dme_roi['h_cam_m']} out of [1.45, 2.05]"
            )
            dme_mask = decode_coco_rle(dme_roi["ego_vehicle_mask"]["rle"])
            H_d, W_d = dme_mask.shape
            arch_cov = float(dme_mask[int(0.925 * H_d) : int(0.945 * H_d), int(0.25 * W_d) : int(0.85 * W_d)].mean())
            body_cov = float(dme_mask[int(0.942 * H_d) : int(0.985 * H_d), int(0.20 * W_d) : int(0.88 * W_d)].mean())
            above_cov = float(dme_mask[: int(0.895 * H_d), :].mean())
            assert arch_cov >= 0.60, f"0000048 striped bonnet arch under-masked: arch_cov={arch_cov:.4f} < 0.60"
            assert body_cov >= 0.95, f"0000048 striped bonnet body under-masked: body_cov={body_cov:.4f} < 0.95"
            assert above_cov == 0.0, f"0000048 road bleed above hood: above_cov={above_cov:.6f} != 0.0"

        # Pixel-level road-bleed guards on 0000025 (2K & 1080p) and 0000028 (Ramban-Banihal)
        for tag_25, roi_25 in (("0000025_2K", ref_2k_roi), ("0000025_1080p", roi_1080_v)):
            m25 = decode_coco_rle(roi_25["ego_vehicle_mask"]["rle"])
            H_25, W_25 = m25.shape
            lane_bleed = float(m25[int(0.78 * H_25) : int(0.922 * H_25), int(0.00 * W_25) : int(0.55 * W_25)].mean())
            assert lane_bleed < 0.005, (
                f"{tag_25} windshield reflection / left-margin bleed onto driving lane: {lane_bleed:.5f} >= 0.005"
            )

        if clip_ramban is not None and clip_ramban in vid_rois_by_path:
            m28 = decode_coco_rle(vid_rois_by_path[clip_ramban]["ego_vehicle_mask"]["rle"])
            H_28, W_28 = m28.shape
            rain_bleed = float(m28[int(0.85 * H_28) : int(0.935 * H_28), int(0.80 * W_28) : int(0.98 * W_28)].mean())
            assert rain_bleed < 0.015, (
                f"0000028 bottom-right raindrop bleed onto asphalt: {rain_bleed:.5f} >= 0.015"
            )

        vid_cons = compute_2k_1080p_consistency(ref_2k_roi, roi_1080_v, name=f"Video: {ref_2k_video.stem}")
        consistency_rows.append(vid_cons)
        assert vid_cons["dvp"] <= 0.04, f"Video 2K vs 1080p horizon drift too high: {vid_cons}"
        assert vid_cons["dh"] <= 0.12, f"Video 2K vs 1080p h_cam drift > 0.12 m: {vid_cons}"
        assert 1.40 <= ref_2k_roi["h_cam_m"] <= 1.78, f"0000025 2K h_cam out of [1.40, 1.78]: {ref_2k_roi['h_cam_m']}"
        assert 1.40 <= roi_1080_v["h_cam_m"] <= 1.78, f"0000025 1080p h_cam out of [1.40, 1.78]: {roi_1080_v['h_cam_m']}"

        # ------------------------------------------------------------------
        # 2. Pathway B: Single-Image Mode across 2K, 1080p, 4K, 720p, 1366x768 + 1080p fixture
        # ------------------------------------------------------------------
        candidate_names = [
            "g0000_0fcc5d34-frame_4332.jpg",  # 2560x1440 CP-F86C
            "g0001_1ab017ef-0000016_NO20260423_112359_F_frame_7.jpg",  # 2560x1440 CP-F86C
            "g0010_0000038_EV20260407_151357_F_frame_307.jpg",  # 1920x1080 CP-F86C
            "g0100_d5227002-vlcsnap-2026-08-05-10h53m16s452.jpg",  # 3840x2160 Unknown camera + bus occlusion
            "g0005_vlcsnap-2026-07-02-16h04m36s664.png",  # 1280x720 CP-F86C
            "g0012_412089e8-frame_031.png",  # 1366x768 CP-F86C
        ]
        sample_imgs = [DATA_RFP_IMAGES / n for n in candidate_names if (DATA_RFP_IMAGES / n).exists()]
        assert len(sample_imgs) >= 4

        img_2k_src = sample_imgs[0]
        fixture_1080_img = TMP_FIXTURES_ROOT / f"{img_2k_src.stem}_1080p.jpg"
        src_bgr = cv2.imread(str(img_2k_src))
        cv2.imwrite(str(fixture_1080_img), cv2.resize(src_bgr, (1920, 1080), interpolation=cv2.INTER_AREA))
        sample_imgs.append(fixture_1080_img)

        img_results = calibrate_images_batch(sample_imgs, cfg, camera_profile="auto")
        assert len(img_results) == len(sample_imgs)

        img_roi_by_stem: dict[str, dict[str, Any]] = {}
        for roi, img_bgr in img_results:
            _assert_valid_roi_dict(roi, cfg.geometry.distance_cutoffs_m)
            stem = roi["stem"]
            img_roi_by_stem[stem] = roi
            save_roi_json(roi, img_out_dir / f"{stem}_roi.json")
            ov = render_transparent_overlay_png(roi, cfg, output_path=overlay_dir / f"{stem}_overlay.png")
            render_svg_overlay(roi, cfg, output_path=overlay_dir / f"{stem}_overlay.svg")
            comp = render_composite_preview(
                img_bgr, roi, cfg, output_path=diag_dir / f"{stem}_preview.jpg", overlay_bgra=ov
            )
            all_entries.append(roi)
            qa_items.append(
                {
                    "roi": roi,
                    "orig_bgr": img_bgr,
                    "comp_bgr": comp,
                    "title": f"Image ({roi['width']}x{roi['height']}) — {Path(roi['source_path']).name}",
                }
            )

        g0100_roi = img_roi_by_stem.get("g0100_d5227002-vlcsnap-2026-08-05-10h53m16s452")
        if g0100_roi is not None:
            assert g0100_roi["camera_profile"] == "unknown"
            assert (g0100_roi["width"], g0100_roi["height"]) == (3840, 2160)

        g0005_roi = img_roi_by_stem.get("g0005_vlcsnap-2026-07-02-16h04m36s664")
        if g0005_roi is not None:
            assert g0005_roi["vanishing_point"]["v_norm"] >= 0.740, (
                f"g0005 v_vp_norm regression: {g0005_roi['vanishing_point']['v_norm']}"
            )
            assert g0005_roi["h_cam_m"] <= 2.02, f"g0005 h_cam_m regression: {g0005_roi['h_cam_m']}"

        g0010_roi = img_roi_by_stem.get("g0010_0000038_EV20260407_151357_F_frame_307")
        if g0010_roi is not None:
            assert g0010_roi["vanishing_point"]["v_norm"] <= 0.695, (
                f"g0010 horizon dropped below oncoming traffic: v_vp_norm={g0010_roi['vanishing_point']['v_norm']}"
            )

        img_cons = compute_2k_1080p_consistency(
            img_roi_by_stem[img_2k_src.stem],
            img_roi_by_stem[fixture_1080_img.stem],
            name=f"Image: {img_2k_src.stem}",
        )
        consistency_rows.append(img_cons)
        assert img_cons["dvp"] <= 0.04, f"Image 2K vs 1080p horizon drift too high: {img_cons}"
        assert img_cons["dh"] <= 0.25, f"Image 2K vs 1080p h_cam drift too high: {img_cons}"

        if torch.cuda.is_available():
            peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
            print(f"\n[E2E PEAK GPU VRAM] {peak_mb:.1f} MB / 8188 MB")
    finally:
        ModelPool.release_all()

    # ------------------------------------------------------------------
    # 3. Consolidated Manifest, CVAT 1.1 XML, and HTML QA Dashboard
    # ------------------------------------------------------------------
    manifest_path = save_roi_manifest(all_entries, img_out_dir / "roi_manifest.json")
    assert manifest_path.exists()
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest_data["count"] == len(all_entries)

    cvat_xml_path = export_cvat_guides(all_entries, cfg, OUTPUTS_ROOT / "cvat_guides.xml")
    assert cvat_xml_path.exists()
    root = ET.parse(cvat_xml_path).getroot()
    assert root.findtext("version") == "1.1"
    assert len(root.findall("image")) == len(all_entries)

    qa_html = generate_qa_report_html(qa_items, OUTPUTS_ROOT / "qa_report.html", consistency_rows=consistency_rows)
    assert qa_html.exists() and qa_html.stat().st_size > 10_000
