"""Unified CLI for NHAI Dual-Mode Metric Distance ROI & Self-Calibration Pipeline.

Features persistent GPU `ModelPool` residency across full directory sweeps plus an async
producer-consumer CPU/NVDEC prefetch pipeline so Clip/Batch i+1 decodes concurrently while
the RTX 4060 executes batched neural inference on Clip/Batch i.

Usage:
    uv run python -m src.cli video --input <video_or_dir> --output outputs/videos --camera-profile auto --resume
    uv run python -m src.cli images --input <rfp_merged_dir> --output outputs/images --camera-profile auto --resume
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from tqdm import tqdm

from .config import PipelineConfig, load_config
from .ego_sam2 import (
    Sam2EgoPool,
    compute_fast_flow_stack_for_ego,
    enforce_hoodless_session_mask_guard,
    propagate_ego_hood_sam2_video,
    segment_ego_hood_sam2,
)
from .geometry import (
    CameraIntrinsics,
    PlanarRoadGeometry,
    assert_strict_iso_monotonicity,
    decode_coco_rle,
    encode_coco_rle,
    mask_to_polygons,
    prune_floating_ego_mask_components,
)
from .image_calibrator import PreparedImageChunk, calibrate_prepared_images_chunk, prepare_images_cpu_chunk
from .ocr_telemetry import sanitize_telemetry_csv_directory
from .roi_exporter import (
    encode_qa_jpeg_b64,
    export_cvat_guides,
    generate_qa_report_html,
    render_composite_preview,
    render_svg_overlay,
    render_transparent_overlay_png,
    save_roi_json,
    save_roi_manifest,
)
from .video_calibrator import (
    PreparedVideoCPUStage,
    _compute_contiguous_v_bonnet,
    finalize_video_gpu_stage,
    prepare_video_cpu_stage,
    refit_hilly_roi_polylines,
)
from .vision_models import ModelPool

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".ts"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MAX_QA_GALLERY_ITEMS = 60

logger = logging.getLogger("nhai_roi_pipeline")


def _discover_files(input_path: Path, exts: set[str], limit: int | None = None) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if not input_path.is_dir():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")
    seen: dict[str, Path] = {}
    for p in input_path.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            seen[str(p.resolve()).lower()] = p
    found = sorted(seen.values())
    if limit is not None and limit > 0:
        found = found[:limit]
    return found


def _build_unique_stems(files: list[Path], input_root: Path) -> list[tuple[Path, str, str]]:
    """Map each file to (path, relative_path_posix, unique_output_stem).

    Keeps plain `path.stem` whenever all stems are unique; automatically disambiguates
    duplicate `.stem` names across nested subdirectories using a sanitized relative parent prefix.
    """
    base_dir = input_root if input_root.is_dir() else input_root.parent
    stem_counts = Counter(p.stem for p in files)
    used_stems: set[str] = set()
    out: list[tuple[Path, str, str]] = []

    for p in files:
        try:
            rel = p.relative_to(base_dir)
            rel_posix = rel.as_posix()
        except ValueError:
            rel = Path(p.name)
            rel_posix = p.name

        if stem_counts[p.stem] == 1:
            out_stem = p.stem
        else:
            parent_slug = re.sub(r"[^A-Za-z0-9]+", "_", rel.parent.as_posix()).strip("_")
            if len(parent_slug) > 48:
                parent_slug = parent_slug[-48:].lstrip("_")
            cand = f"{parent_slug}__{p.stem}" if parent_slug else p.stem
            out_stem = cand
            suffix_idx = 2
            while out_stem in used_stems:
                out_stem = f"{cand}_{suffix_idx}"
                suffix_idx += 1

        used_stems.add(out_stem)
        out.append((p, rel_posix, out_stem))
    return out


def _run_video_command(args: argparse.Namespace, cfg: PipelineConfig) -> int:
    input_path = Path(args.input)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    diag_dir = out_dir / "diagnostics"
    overlay_dir = out_dir / "overlays"

    videos = _discover_files(input_path, VIDEO_EXTS, limit=args.limit)
    if not videos:
        logger.error("No video files found at %s", input_path)
        return 1

    mapped = _build_unique_stems(videos, input_path)
    all_entries: list[dict[str, Any]] = []
    failed_items: list[dict[str, str]] = []
    qa_items: list[dict[str, Any]] = []
    pending: list[tuple[Path, str, str]] = []

    for vpath, rel_posix, out_stem in mapped:
        cal_json = out_dir / f"{out_stem}_calibration.json"
        if args.resume and cal_json.exists():
            logger.info("Skipping already calibrated clip (--resume): %s", rel_posix)
            with cal_json.open("r", encoding="utf-8") as f:
                all_entries.append(json.load(f))
        else:
            pending.append((vpath, rel_posix, out_stem))

    qa_stride = max(1, len(pending) // MAX_QA_GALLERY_ITEMS) if pending else 1
    overlay_mode = getattr(args, "overlays", "qa-only")

    # Producer-consumer 1-worker async video prefetch prevents concurrent NVDEC/CPU contention with GPU
    try:
        with ThreadPoolExecutor(max_workers=1) as prefetch_pool:
            fut_queue: dict[int, Future[PreparedVideoCPUStage]] = {}
            for init_idx in range(min(1, len(pending))):
                fut_queue[init_idx] = prefetch_pool.submit(
                    prepare_video_cpu_stage,
                    pending[init_idx][0],
                    cfg,
                    args.camera_profile,
                    out_dir,
                    pending[init_idx][2],
                )

            for i in tqdm(range(len(pending)), desc="Calibrating videos"):
                vpath, rel_posix, out_stem = pending[i]
                cur_fut = fut_queue.pop(i)
                enq_idx = i + 1
                if enq_idx < len(pending):
                    fut_queue[enq_idx] = prefetch_pool.submit(
                        prepare_video_cpu_stage,
                        pending[enq_idx][0],
                        cfg,
                        args.camera_profile,
                        out_dir,
                        pending[enq_idx][2],
                    )

                try:
                    prep = cur_fut.result()
                    roi_dict, rep_frame = finalize_video_gpu_stage(prep, cfg, force_non_planar=args.non_planar)
                    roi_dict["stem"] = out_stem
                    roi_dict["relative_path"] = rel_posix
                    save_roi_json(roi_dict, out_dir / f"{out_stem}_calibration.json")
                    all_entries.append(roi_dict)

                    is_qa_pick = len(qa_items) < MAX_QA_GALLERY_ITEMS and (i % qa_stride == 0)
                    should_render = (overlay_mode == "all") or (overlay_mode == "qa-only" and is_qa_pick)
                    if should_render:
                        ov_png = render_transparent_overlay_png(
                            roi_dict, cfg, output_path=overlay_dir / f"{out_stem}_overlay.png", highlight_only=True
                        )
                        render_svg_overlay(
                            roi_dict, cfg, output_path=overlay_dir / f"{out_stem}_overlay.svg", highlight_only=True
                        )
                        comp_bgr = render_composite_preview(
                            rep_frame,
                            roi_dict,
                            cfg,
                            output_path=diag_dir / f"{out_stem}_preview.jpg",
                            overlay_bgra=ov_png,
                        )
                        if is_qa_pick:
                            qa_items.append(
                                {
                                    "roi": roi_dict,
                                    "orig_b64": encode_qa_jpeg_b64(rep_frame),
                                    "comp_b64": encode_qa_jpeg_b64(comp_bgr),
                                    "title": rel_posix,
                                }
                            )
                except Exception as exc:
                    logger.exception("Failed to calibrate video %s: %s", rel_posix, exc)
                    failed_items.append({"path": str(vpath), "relative_path": rel_posix, "error": str(exc)})

        # Multi-clip session finish pass (automatic inside `src.cli video`!):
        # 1) Sanitize session GPS CSVs in-place (degree-prefix & >55 m/s velocity-jump repair)
        # 2) Regularize per-session h_cam_m / roll_deg outliers & fallback clips (`ModelPool` still warm!)
        # 3) Enforce hoodless-session left-lane guard & propagate Sam2VideoModel cross-clip memory onto parked clips
        if len(all_entries) >= 2:
            csv_stats = sanitize_telemetry_csv_directory(out_dir)
            if csv_stats["prefix_repaired"] or csv_stats["velocity_glitches_fixed"]:
                logger.info(
                    "Sanitized %d telemetry CSVs: prefix_repaired=%d, velocity_glitches_fixed=%d",
                    csv_stats["csv_count"],
                    csv_stats["prefix_repaired"],
                    csv_stats["velocity_glitches_fixed"],
                )
            vid_records = [
                {
                    "json_path": out_dir / f"{r['stem']}_calibration.json",
                    "stem": r["stem"],
                    "roi": r,
                    "session": _parse_session_key(r),
                }
                for r in all_entries
            ]
            vid_sessions: dict[tuple[str, str], list[int]] = defaultdict(list)
            for idx_r, rec_r in enumerate(vid_records):
                vid_sessions[rec_r["session"]].append(idx_r)

            updated_idxs = _regularize_session_heights_in_place(vid_records, vid_sessions, cfg)
            updated_idxs |= _postprocess_batch_video_ego_sessions(vid_records, vid_sessions, cfg)
            if updated_idxs:
                from .video_io import read_frame_burst

                qa_by_stem = {it["roi"]["stem"]: it for it in qa_items}
                for u_i in sorted(updated_idxs):
                    r_u = vid_records[u_i]["roi"]
                    st_u = vid_records[u_i]["stem"]
                    save_roi_json(r_u, vid_records[u_i]["json_path"])
                    is_qa_u = st_u in qa_by_stem
                    if (overlay_mode == "all") or (overlay_mode == "qa-only" and is_qa_u):
                        dur_u = float(r_u.get("duration_s", 0.0))
                        t_rep_u = min(max(0.0, dur_u * 0.5), max(0.0, dur_u - 0.2)) if dur_u >= 1.0 else 0.0
                        fb_u = read_frame_burst(r_u["source_path"], t_rep_u, num_frames=1)
                        if fb_u:
                            ego_u = decode_coco_rle(r_u["ego_vehicle_mask"]["rle"])
                            ov_u = render_transparent_overlay_png(
                                r_u,
                                cfg,
                                output_path=overlay_dir / f"{st_u}_overlay.png",
                                highlight_only=True,
                                ego_mask=ego_u,
                            )
                            render_svg_overlay(
                                r_u, cfg, output_path=overlay_dir / f"{st_u}_overlay.svg", highlight_only=True
                            )
                            comp_u = render_composite_preview(
                                fb_u[0],
                                r_u,
                                cfg,
                                output_path=diag_dir / f"{st_u}_preview.jpg",
                                overlay_bgra=ov_u,
                                ego_mask=ego_u,
                            )
                            if is_qa_u:
                                qa_by_stem[st_u]["roi"] = r_u
                                qa_by_stem[st_u]["comp_b64"] = encode_qa_jpeg_b64(comp_u)
        elif len(all_entries) == 1:
            sanitize_telemetry_csv_directory(out_dir)
    finally:
        ModelPool.release_all()

    save_roi_manifest(all_entries, out_dir / "roi_manifest.json", failed_items=failed_items)
    if all_entries:
        export_cvat_guides(all_entries, cfg, out_dir / "cvat_guides.xml", task_name="nhai_video_roi_guides")
    if qa_items:
        generate_qa_report_html(qa_items, out_dir / "qa_report.html")

    logger.info(
        "Completed %d video clip(s) (%d failed). Outputs written to %s",
        len(all_entries),
        len(failed_items),
        out_dir,
    )
    return 0


def _run_images_command(args: argparse.Namespace, cfg: PipelineConfig) -> int:
    input_path = Path(args.input)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    diag_dir = out_dir / "diagnostics"
    overlay_dir = out_dir / "overlays"

    images = _discover_files(input_path, IMAGE_EXTS, limit=args.limit)
    if not images:
        logger.error("No image files found at %s", input_path)
        return 1

    mapped = _build_unique_stems(images, input_path)
    meta_by_path: dict[str, tuple[str, str]] = {str(p.resolve()): (rel, stem) for p, rel, stem in mapped}

    all_entries: list[dict[str, Any]] = []
    failed_items: list[dict[str, str]] = []
    qa_items: list[dict[str, Any]] = []
    pending: list[Path] = []

    for img_path, rel_posix, out_stem in mapped:
        roi_json = out_dir / f"{out_stem}_roi.json"
        if args.resume and roi_json.exists():
            with roi_json.open("r", encoding="utf-8") as f:
                all_entries.append(json.load(f))
        else:
            pending.append(img_path)

    chunk_size = max(1, int(args.batch_size))
    chunks = [pending[s : s + chunk_size] for s in range(0, len(pending), chunk_size)]
    qa_stride = max(1, len(pending) // MAX_QA_GALLERY_ITEMS) if pending else 1
    seen_idx = 0
    overlay_mode = getattr(args, "overlays", "qa-only")

    # Producer-consumer 2-worker async prefetch with per-chunk fault isolation & constant-RAM QA encoding
    try:
        with ThreadPoolExecutor(max_workers=2) as prefetch_pool:
            fut_queue: dict[int, Future[PreparedImageChunk]] = {}
            for init_k in range(min(2, len(chunks))):
                fut_queue[init_k] = prefetch_pool.submit(
                    prepare_images_cpu_chunk, chunks[init_k], cfg, args.camera_profile
                )

            for k in tqdm(range(len(chunks)), desc="Calibrating image batches"):
                cur_fut = fut_queue.pop(k)
                enq_k = k + 2
                if enq_k < len(chunks):
                    fut_queue[enq_k] = prefetch_pool.submit(
                        prepare_images_cpu_chunk, chunks[enq_k], cfg, args.camera_profile
                    )

                try:
                    prep_chunk = cur_fut.result()
                    batch_out = calibrate_prepared_images_chunk(prep_chunk, cfg)
                    for roi_dict, img_bgr in batch_out:
                        src_resolved = str(Path(roi_dict["source_path"]).resolve())
                        rel_posix, out_stem = meta_by_path.get(src_resolved, (Path(src_resolved).name, roi_dict["stem"]))
                        roi_dict["stem"] = out_stem
                        roi_dict["relative_path"] = rel_posix
                        save_roi_json(roi_dict, out_dir / f"{out_stem}_roi.json")
                        all_entries.append(roi_dict)

                        is_qa_pick = len(qa_items) < MAX_QA_GALLERY_ITEMS and (seen_idx % qa_stride == 0)
                        should_render = (overlay_mode == "all") or (overlay_mode == "qa-only" and is_qa_pick)
                        if should_render:
                            ov_png = render_transparent_overlay_png(
                                roi_dict, cfg, output_path=overlay_dir / f"{out_stem}_overlay.png", highlight_only=True
                            )
                            render_svg_overlay(
                                roi_dict, cfg, output_path=overlay_dir / f"{out_stem}_overlay.svg", highlight_only=True
                            )
                            comp_bgr = render_composite_preview(
                                img_bgr,
                                roi_dict,
                                cfg,
                                output_path=diag_dir / f"{out_stem}_preview.jpg",
                                overlay_bgra=ov_png,
                            )
                            if is_qa_pick:
                                qa_items.append(
                                    {
                                        "roi": roi_dict,
                                        "orig_b64": encode_qa_jpeg_b64(img_bgr),
                                        "comp_b64": encode_qa_jpeg_b64(comp_bgr),
                                        "title": rel_posix,
                                    }
                                )
                        seen_idx += 1
                except Exception as exc:
                    logger.exception("Failed to calibrate image chunk %d: %s", k, exc)
                    for p in chunks[k]:
                        rel_p, _ = meta_by_path.get(str(p.resolve()), (p.name, p.stem))
                        failed_items.append({"path": str(p), "relative_path": rel_p, "error": str(exc)})
    finally:
        ModelPool.release_all()

    save_roi_manifest(all_entries, out_dir / "roi_manifest.json", failed_items=failed_items)
    if all_entries:
        export_cvat_guides(all_entries, cfg, out_dir / "cvat_guides.xml", task_name="nhai_images_roi_guides")
    if qa_items:
        generate_qa_report_html(qa_items, out_dir / "qa_report.html")

    logger.info(
        "Completed %d image(s) (%d failed). Outputs written to %s",
        len(all_entries),
        len(failed_items),
        out_dir,
    )
    return 0


def _parse_session_key(roi: dict[str, Any]) -> tuple[str, str]:
    """Extract `(stretch_carriageway, date_YYYYMMDD)` survey-session key from ROI metadata."""
    src = str(roi.get("source_path") or roi.get("relative_path") or "").replace("\\", "/")
    m = re.search(r"week_\d+_[^/]+/([^/]+)/([^/]+)/(\d{4}-\d{2}-\d{2})/", src)
    if m:
        stretch, cw, dt = m.group(1), m.group(2), m.group(3)
        return (f"{stretch[:28]}/{cw}" if cw in ("MCW", "SR") else stretch[:28], dt)
    parent = Path(src).parent.name if src else "default"
    m_dt = re.search(r"(20\d{6})", Path(src).name)
    return parent, (m_dt.group(1) if m_dt else "unknown")


def _build_osd_work_mask_from_roi(roi: dict[str, Any], work_wh: tuple[int, int], cfg: PipelineConfig) -> np.ndarray:
    work_w, work_h = work_wh
    W, H = int(roi["width"]), int(roi["height"])
    osd_work = np.zeros((work_h, work_w), dtype=bool)
    osd = roi.get("osd", {})
    if osd.get("has_osd") and osd.get("boxes_xyxy"):
        sx, sy = work_w / float(max(W, 1)), work_h / float(max(H, 1))
        px = int(round(cfg.osd.mask_pad_x_norm * work_w)) + 2
        py = int(round(cfg.osd.mask_pad_y_norm * work_h)) + 2
        for ox1, oy1, ox2, oy2 in osd["boxes_xyxy"]:
            osd_work[
                max(0, int(round(oy1 * sy)) - py) : min(work_h, int(round(oy2 * sy)) + py),
                max(0, int(round(ox1 * sx)) - px) : min(work_w, int(round(ox2 * sx)) + px),
            ] = True
    return osd_work


def _union_osd_full_from_roi(hood_full: np.ndarray, roi: dict[str, Any], cfg: PipelineConfig) -> np.ndarray:
    H, W = hood_full.shape[:2]
    ego = (hood_full > 0).astype(np.uint8)
    osd = roi.get("osd", {})
    if osd.get("has_osd") and osd.get("boxes_xyxy"):
        px = int(round(cfg.osd.mask_pad_x_norm * W))
        py = int(round(cfg.osd.mask_pad_y_norm * H))
        for x1, y1, x2, y2 in osd["boxes_xyxy"]:
            y2_p = H if (y2 + py) >= int(0.98 * H) else min(H, y2 + py)
            ego[max(0, y1 - py) : y2_p, max(0, x1 - px) : min(W, x2 + px)] = 1
    return ego


def _regularize_session_heights_in_place(
    records: list[dict[str, Any]],
    sessions: dict[tuple[str, str], list[int]],
    cfg: PipelineConfig,
) -> set[int]:
    """Regularize per-session `h_cam_m` & `roll_deg` outliers (including single-clip LK outliers & fallbacks).

    Idempotent across repeated runs by anchoring on `diagnostics['raw_calibrated_h_cam_m']`.
    """
    modified_indices: set[int] = set()
    for skey, idxs in sorted(sessions.items()):
        # Ensure original pre-regularization values are recorded once for idempotency
        for i in idxs:
            diag = records[i]["roi"].setdefault("diagnostics", {})
            if "raw_calibrated_h_cam_m" not in diag:
                diag["raw_calibrated_h_cam_m"] = float(
                    diag.get("pre_session_inherit_h_cam_m", records[i]["roi"]["h_cam_m"])
                )
            if "raw_calibrated_roll_deg" not in diag:
                diag["raw_calibrated_roll_deg"] = float(
                    diag.get("pre_session_inherit_roll_deg", records[i]["roi"]["roll_deg"])
                )

        lk_refs = [
            records[i]["roi"]
            for i in idxs
            if str(records[i]["roi"].get("calibration_method", "")).startswith("video_lk_physics")
        ]
        if len(lk_refs) < 4:
            continue

        session_med_h = max(
            1.38,
            float(np.median([float(r["diagnostics"]["raw_calibrated_h_cam_m"]) for r in lk_refs])),
        )
        session_med_roll = float(
            np.median([float(r["diagnostics"]["raw_calibrated_roll_deg"]) for r in lk_refs])
        )
        session_med_vp = float(np.median([float(r["vanishing_point"]["v_norm"]) for r in lk_refs]))

        for i in idxs:
            roi = records[i]["roi"]
            diag = roi["diagnostics"]
            method = str(roi.get("calibration_method", ""))
            h_raw = float(diag["raw_calibrated_h_cam_m"])
            r_raw = float(diag["raw_calibrated_roll_deg"])
            vp_cur = float(roi["vanishing_point"]["v_norm"])

            # Confirm camera mount on windshield did not change
            if abs(vp_cur - session_med_vp) > 0.055:
                continue

            is_fallback = method.startswith("video_unidepth_fallback") or method.startswith(
                "video_nominal_height_fallback"
            )
            need_h_reg = is_fallback or (abs(h_raw - session_med_h) > 0.10) or (h_raw < 1.35)
            need_r_reg = is_fallback or (abs(r_raw - session_med_roll) > 1.5)
            if not (need_h_reg or need_r_reg):
                continue

            if is_fallback:
                h_new = session_med_h
                r_new = session_med_roll
            else:
                h_new = (
                    float(
                        np.clip(
                            0.75 * session_med_h + 0.25 * h_raw,
                            session_med_h - 0.10,
                            session_med_h + 0.10,
                        )
                    )
                    if need_h_reg
                    else h_raw
                )
                r_new = float(np.clip(r_raw, session_med_roll - 1.5, session_med_roll + 1.5))

            if abs(h_new - float(roi["h_cam_m"])) <= 1e-3 and abs(r_new - float(roi["roll_deg"])) <= 1e-2:
                # Still ensure session_height_regularized flag is recorded if raw height was regularized
                if need_h_reg and not is_fallback and "session_height_regularized" not in roi.setdefault("flags", []):
                    roi["flags"].append("session_height_regularized")
                    modified_indices.add(i)
                continue

            h_prev = float(roi["h_cam_m"])
            r_prev = float(roi["roll_deg"])
            roi["h_cam_m"] = round(h_new, 3)
            roi["roll_deg"] = round(r_new, 3)

            intr = roi["intrinsics"]
            K = CameraIntrinsics(
                width=int(roi["width"]),
                height=int(roi["height"]),
                fx=float(intr["fx"]),
                fy=float(intr["fy"]),
                cx=float(intr["cx"]),
                cy=float(intr["cy"]),
                k1=float(roi.get("k1", intr.get("k1", 0.0))),
            )
            geom = PlanarRoadGeometry(
                intrinsics=K,
                u_vp=float(roi["vanishing_point"]["u"]),
                v_vp=float(roi["vanishing_point"]["v"]),
                roll_deg=r_new,
                h_cam_m=h_new,
            )
            roi["pitch_deg"] = round(float(geom.pitch_deg), 3)

            ego_cur = decode_coco_rle(roi["ego_vehicle_mask"]["rle"])
            iso_new, hor_new, ud_scale_new = refit_hilly_roi_polylines(roi, ego_cur, cfg)
            roi["horizon_polyline"] = hor_new
            roi["iso_distance_polylines"] = iso_new
            if ud_scale_new is not None:
                diag["unidepth_scale_factor"] = round(float(ud_scale_new), 4)
            portal_reg = compute_corridor_seams_and_3d_portals(roi, wall_height_m=2.2)
            roi["corridor_seams_u"] = portal_reg["corridor_seams_u"]
            roi["guide_3d_polylines"] = portal_reg["guide_3d_polylines"]

            flags = roi.setdefault("flags", [])
            if is_fallback:
                roi["confidence_score"] = max(float(roi.get("confidence_score", 0.72)), 0.82)
                if "session_physics_inherited" not in flags:
                    flags.append("session_physics_inherited")
            if need_h_reg and "session_height_regularized" not in flags:
                flags.append("session_height_regularized")

            modified_indices.add(i)
            logger.info(
                "Session height regularized (%s, %s) -> %s: h %.3f->%.3f (raw=%.3f, med=%.3f), roll %+.2f->%+.2f",
                skey[0],
                skey[1],
                records[i]["stem"],
                h_prev,
                h_new,
                h_raw,
                session_med_h,
                r_prev,
                r_new,
            )
    return modified_indices


def _postprocess_batch_video_ego_sessions(
    records: list[dict[str, Any]],
    sessions: dict[tuple[str, str], list[int]],
    cfg: PipelineConfig,
) -> set[int]:
    """Automatic end-of-batch session ego cleanup & parked-clip Sam2VideoModel propagation for `src.cli video`."""
    modified: set[int] = set()
    for skey, idxs in sorted(sessions.items()):
        # Extract pre-OSD hood area across session clips
        pre_osd_masks: dict[int, np.ndarray] = {}
        pre_osd_areas: list[float] = []
        for i in idxs:
            roi = records[i]["roi"]
            W, H = int(roi["width"]), int(roi["height"])
            ego = decode_coco_rle(roi["ego_vehicle_mask"]["rle"])
            osd_only = _union_osd_full_from_roi(np.zeros((H, W), dtype=np.uint8), roi, cfg)
            hood_only = ((ego > 0) & (osd_only == 0)).astype(np.uint8)
            pre_osd_masks[i] = hood_only
            if roi.get("diagnostics", {}).get("ego_sam2_method") not in (None, "needs_video_memory"):
                pre_osd_areas.append(float(np.mean(hood_only > 0)))

        sess_med_hood = float(np.median(pre_osd_areas)) if pre_osd_areas else 0.0
        if sess_med_hood < 0.025:
            # Hoodless / corner-only session: enforce strict left/center carriageway guard
            for i in idxs:
                roi = records[i]["roi"]
                H = int(roi["height"])
                guarded = enforce_hoodless_session_mask_guard(pre_osd_masks[i])
                if not np.array_equal(guarded, pre_osd_masks[i]):
                    v_bon = _compute_contiguous_v_bonnet(guarded, osd_boxes_xyxy=roi.get("osd", {}).get("boxes_xyxy"))
                    ego_new = _union_osd_full_from_roi(guarded, roi, cfg)
                    roi["v_bonnet"] = int(v_bon)
                    roi["v_bonnet_norm"] = round(float(v_bon / float(H)), 5)
                    roi["ego_vehicle_mask"] = {
                        "rle": encode_coco_rle(ego_new),
                        "polygons": mask_to_polygons(ego_new),
                        "area_ratio": round(float(np.mean(ego_new > 0)), 5),
                    }
                    modified.add(i)
            continue

        # Hooded session: check if any parked/micro clip missed SAM 2.1 flow-shear and propagate via Sam2VideoModel
        need_prop = [
            i
            for i in idxs
            if float(np.mean(pre_osd_masks[i] > 0)) < 0.010
            and abs(
                float(records[i]["roi"]["vanishing_point"]["v_norm"])
                - float(np.median([float(records[j]["roi"]["vanishing_point"]["v_norm"]) for j in idxs]))
            )
            <= 0.05
        ]
        good_refs = [
            i
            for i in idxs
            if records[i]["roi"].get("diagnostics", {}).get("ego_sam2_method") == "sam2_flow_shear"
            and abs(float(np.mean(pre_osd_masks[i] > 0)) - sess_med_hood) <= 0.025
        ]
        if need_prop and len(good_refs) >= 2:
            from .video_io import read_frame_burst

            work_w = cfg.video_calibrator.flow_work_width
            ref_picks = sorted(
                good_refs,
                key=lambda i: -float(records[i]["roi"].get("diagnostics", {}).get("ego_sam2_iou") or 0.0),
            )[:2]
            ref_frames_w: list[np.ndarray] = []
            ref_masks_w: list[np.ndarray] = []
            for r_i in ref_picks:
                r_roi = records[r_i]["roi"]
                work_h = max(64, int(round(int(r_roi["height"]) * (work_w / float(r_roi["width"])))))
                fb = read_frame_burst(r_roi["source_path"], max(0.0, float(r_roi.get("duration_s", 1.0)) * 0.5), num_frames=1)
                if fb:
                    ref_frames_w.append(cv2.resize(fb[0], (work_w, work_h), interpolation=cv2.INTER_AREA))
                    ref_masks_w.append(
                        (cv2.resize(pre_osd_masks[r_i], (work_w, work_h), interpolation=cv2.INTER_NEAREST) > 0).astype(
                            np.uint8
                        )
                    )
            if len(ref_frames_w) == 2:
                ModelPool.release_all()
                for t_i in need_prop:
                    t_roi = records[t_i]["roi"]
                    W, H = int(t_roi["width"]), int(t_roi["height"])
                    work_h = max(64, int(round(H * (work_w / float(W)))))
                    dur = float(t_roi.get("duration_s", 0.0))
                    ts_t = [0.0] if dur < 1.5 else [0.2 * dur, 0.5 * dur, 0.8 * dur]
                    tgt_w = []
                    for tt in ts_t:
                        fb_t = read_frame_burst(t_roi["source_path"], tt, num_frames=1)
                        if fb_t:
                            tgt_w.append(cv2.resize(fb_t[0], (work_w, work_h), interpolation=cv2.INTER_AREA))
                    if tgt_w:
                        v_out = propagate_ego_hood_sam2_video(
                            ref_frames_work_bgr=ref_frames_w,
                            ref_masks_work=ref_masks_w,
                            target_frames_work_bgr=tgt_w,
                            orig_wh=(W, H),
                            max_bottom_fraction=cfg.video_calibrator.ego_max_bottom_fraction,
                            preferred_device=cfg.models.device,
                        )
                        if v_out.area_ratio >= 0.008:
                            v_bon = _compute_contiguous_v_bonnet(
                                v_out.hood_mask_full, osd_boxes_xyxy=t_roi.get("osd", {}).get("boxes_xyxy")
                            )
                            ego_new = _union_osd_full_from_roi(v_out.hood_mask_full, t_roi, cfg)
                            t_roi["v_bonnet"] = int(v_bon)
                            t_roi["v_bonnet_norm"] = round(float(v_bon / float(H)), 5)
                            t_roi["ego_vehicle_mask"] = {
                                "rle": encode_coco_rle(ego_new),
                                "polygons": mask_to_polygons(ego_new),
                                "area_ratio": round(float(np.mean(ego_new > 0)), 5),
                            }
                            t_roi.setdefault("diagnostics", {})["ego_sam2_method"] = "sam2_video_memory"
                            t_roi["diagnostics"]["ego_sam2_iou"] = v_out.sam_iou
                            modified.add(t_i)
                Sam2EgoPool.release_all()
    return modified


def _run_refresh_ego_masks_command(args: argparse.Namespace, cfg: PipelineConfig) -> int:
    """In-place SAM 2.1 ego-bonnet refresh + session height regularizer + CSV GPS sanitizer."""
    # Support BOTH `--input outputs/videos_full` AND `--input ../../data/raw_videos/... --output outputs/videos_full`
    out_dir = Path(args.output) if getattr(args, "output", None) else Path(args.input)
    if not out_dir.is_dir():
        raise FileNotFoundError(f"Calibration directory not found: {out_dir}")
    diag_dir = out_dir / "diagnostics"
    overlay_dir = out_dir / "overlays"
    overlay_mode = getattr(args, "overlays", "all")

    cal_files = sorted(out_dir.glob("*_calibration.json"))
    if args.limit and args.limit > 0:
        cal_files = cal_files[: args.limit]
    if not cal_files:
        logger.error("No *_calibration.json files found in %s", out_dir)
        return 1

    # Step 0A: Sanitize all *_telemetry.csv files in-place (0.68xxxx prefix repair + >55 m/s velocity-jump cleanup)
    csv_stats = sanitize_telemetry_csv_directory(out_dir)
    logger.info(
        "Sanitized %d telemetry CSVs (%d rows): prefix_repaired=%d, velocity_glitches_fixed=%d",
        csv_stats["csv_count"],
        csv_stats["rows"],
        csv_stats["prefix_repaired"],
        csv_stats["velocity_glitches_fixed"],
    )

    # Load all existing calibration JSONs & group by (stretch, date) session
    records: list[dict[str, Any]] = []
    sessions: dict[tuple[str, str], list[int]] = defaultdict(list)
    for idx, cf in enumerate(cal_files):
        roi = json.loads(cf.read_text(encoding="utf-8"))
        skey = _parse_session_key(roi)
        stem = cf.name.replace("_calibration.json", "")
        records.append({"json_path": cf, "stem": stem, "roi": roi, "session": skey})
        sessions[skey].append(idx)

    inherited_count = 0

    # Pass 1: Flow-shear SAM 2.1 on all clips (2-worker CPU flow prefetch overlapped with GPU Sam2Model)
    work_cache: list[dict[str, Any]] = [{} for _ in range(len(records))]
    try:
        with ThreadPoolExecutor(max_workers=2) as flow_pool:
            futs: dict[int, Future[dict[str, Any]]] = {}
            for init_i in range(min(2, len(records))):
                r0 = records[init_i]["roi"]
                futs[init_i] = flow_pool.submit(
                    compute_fast_flow_stack_for_ego,
                    r0["source_path"],
                    r0.get("osd", {}).get("moving_intervals_s", []),
                    20,
                    cfg.video_calibrator.flow_work_width,
                )

            for i in tqdm(range(len(records)), desc="SAM 2.1 ego-mask Pass 1 (flow-shear)"):
                fut_cur = futs.pop(i)
                nxt = i + 2
                if nxt < len(records):
                    rn = records[nxt]["roi"]
                    futs[nxt] = flow_pool.submit(
                        compute_fast_flow_stack_for_ego,
                        rn["source_path"],
                        rn.get("osd", {}).get("moving_intervals_s", []),
                        20,
                        cfg.video_calibrator.flow_work_width,
                    )

                roi = records[i]["roi"]
                fs = fut_cur.result()
                work_w, work_h = fs["work_wh"]
                W, H = int(roi["width"]), int(roi["height"])
                osd_work = _build_osd_work_mask_from_roi(roi, (work_w, work_h), cfg)

                if fs["valid_pairs"] >= 4 and fs["med_vy"] is not None and fs["sample_work_frames"]:
                    sam_out = segment_ego_hood_sam2(
                        frames_work_bgr=fs["sample_work_frames"],
                        med_vy=fs["med_vy"],
                        med_mag=fs["med_mag"],
                        bgr_med_strip=fs["bgr_med_strip"],
                        osd_work_mask=osd_work,
                        orig_wh=(W, H),
                        temporal_std=fs.get("temporal_std"),
                        max_bottom_fraction=cfg.video_calibrator.ego_max_bottom_fraction,
                        preferred_device=cfg.models.device,
                    )
                    hood_work = sam_out.hood_mask_work
                    hood_full = sam_out.hood_mask_full
                    method = sam_out.method
                    sam_iou = sam_out.sam_iou
                    hood_area = sam_out.area_ratio
                else:
                    hood_work = np.zeros((work_h, work_w), dtype=np.uint8)
                    hood_full = np.zeros((H, W), dtype=np.uint8)
                    method = "needs_video_memory"
                    sam_iou = 0.0
                    hood_area = 0.0

                work_cache[i] = {
                    "valid_pairs": fs["valid_pairs"],
                    "sample_work_frames": fs["sample_work_frames"],
                    "dark_pillars_work": fs["dark_pillars_work"],
                    "hood_work": hood_work,
                    "hood_full": hood_full,
                    "method": method,
                    "sam_iou": sam_iou,
                    "hood_area": hood_area,
                }

        # Pass 2: Per-session hoodless-session guard (`med_hood_area < 0.025`) & Sam2VideoModel cross-clip memory
        Sam2EgoPool.release_all()
        propagated_count = 0
        hoodless_sessions: set[tuple[str, str]] = set()
        for skey, idxs in sorted(sessions.items()):
            all_moving_areas = [
                float(work_cache[i]["hood_area"])
                for i in idxs
                if work_cache[i]["valid_pairs"] >= 4
            ]
            session_med_hood_area = float(np.median(all_moving_areas)) if all_moving_areas else 0.0
            if session_med_hood_area < 0.025:
                hoodless_sessions.add(skey)
                continue

            moving_valid = [
                i
                for i in idxs
                if work_cache[i]["valid_pairs"] >= 6
                and work_cache[i]["method"] == "sam2_flow_shear"
                and work_cache[i]["hood_area"] >= 0.025
                and float(records[i]["roi"].get("duration_s", 0.0)) >= 10.0
            ]
            if len(moving_valid) < 2:
                continue

            med_area = float(np.median([work_cache[i]["hood_area"] for i in moving_valid]))
            med_vp = float(np.median([float(records[i]["roi"]["vanishing_point"]["v_norm"]) for i in moving_valid]))
            if med_area < 0.025:
                hoodless_sessions.add(skey)
                continue

            # Pick 2 highest-confidence moving reference clips closest to session median hood & horizon
            ref_ranked = sorted(
                moving_valid,
                key=lambda i: (
                    -work_cache[i]["sam_iou"],
                    abs(work_cache[i]["hood_area"] - med_area) * 10.0
                    + abs(float(records[i]["roi"]["vanishing_point"]["v_norm"]) - med_vp) * 5.0,
                ),
            )
            ref_idxs = ref_ranked[:2]
            ref_frames = [
                work_cache[r]["sample_work_frames"][len(work_cache[r]["sample_work_frames"]) // 2]
                for r in ref_idxs
            ]
            ref_masks = [work_cache[r]["hood_work"] for r in ref_idxs]

            for i in idxs:
                wc = work_cache[i]
                roi = records[i]["roi"]
                dur = float(roi.get("duration_s", 0.0))
                vp_i = float(roi["vanishing_point"]["v_norm"])
                mov_ivs = roi.get("osd", {}).get("moving_intervals_s", [])
                mov_dur = sum(max(0.0, float(b) - float(a)) for a, b in mov_ivs)
                mov_ratio = mov_dur / max(dur, 1e-3)

                is_parked_or_short = (wc["valid_pairs"] < 6) or (dur < 10.0) or (mov_ratio < 0.10)
                is_glare_outlier = (
                    (abs(vp_i - med_vp) <= 0.045)
                    and (abs(wc["hood_area"] - med_area) > 0.032 or wc["sam_iou"] < 0.45)
                )
                if not (is_parked_or_short or is_glare_outlier):
                    continue
                if not wc["sample_work_frames"]:
                    continue

                vid_out = propagate_ego_hood_sam2_video(
                    ref_frames_work_bgr=ref_frames,
                    ref_masks_work=ref_masks,
                    target_frames_work_bgr=wc["sample_work_frames"],
                    orig_wh=(int(roi["width"]), int(roi["height"])),
                    max_bottom_fraction=cfg.video_calibrator.ego_max_bottom_fraction,
                    preferred_device=cfg.models.device,
                )
                if vid_out.area_ratio >= 0.008:
                    wc["hood_work"] = vid_out.hood_mask_work
                    wc["hood_full"] = vid_out.hood_mask_full
                    wc["method"] = "sam2_video_memory"
                    wc["sam_iou"] = vid_out.sam_iou
                    wc["hood_area"] = vid_out.area_ratio
                    propagated_count += 1
                    logger.info(
                        "SAM 2.1 cross-clip memory (%s, %s) -> %s: hood_area=%.4f",
                        skey[0],
                        skey[1],
                        records[i]["stem"],
                        vid_out.area_ratio,
                    )

        # Pass 3A: Finalize clean pre-OSD + OSD ego_vehicle_mask on every record BEFORE hilly spline refit
        Sam2EgoPool.release_all()
        ego_full_by_idx: list[np.ndarray] = []
        for i in range(len(records)):
            rec = records[i]
            roi = rec["roi"]
            wc = work_cache[i]
            W, H = int(roi["width"]), int(roi["height"])
            pillars_full = (
                cv2.resize(wc["dark_pillars_work"], (W, H), interpolation=cv2.INTER_NEAREST) > 0
            ).astype(np.uint8)
            hood_no_osd = ((wc["hood_full"] > 0) | (pillars_full > 0)).astype(np.uint8)
            if rec["session"] in hoodless_sessions:
                hood_no_osd = enforce_hoodless_session_mask_guard(hood_no_osd)
                if wc["method"] == "sam2_flow_shear":
                    wc["method"] = "sam2_corner_only" if np.any(hood_no_osd > 0) else "sam2_hoodless"
            hood_no_osd = prune_floating_ego_mask_components(hood_no_osd, osd_boxes_xyxy=None)
            v_bonnet = _compute_contiguous_v_bonnet(hood_no_osd, osd_boxes_xyxy=roi.get("osd", {}).get("boxes_xyxy"))
            ego_full = _union_osd_full_from_roi(hood_no_osd, roi, cfg)
            ego_full_by_idx.append(ego_full)

            roi["v_bonnet"] = int(v_bonnet)
            roi["v_bonnet_norm"] = round(float(v_bonnet / float(H)), 5)
            roi["ego_vehicle_mask"] = {
                "rle": encode_coco_rle(ego_full),
                "polygons": mask_to_polygons(ego_full),
                "area_ratio": round(float(np.mean(ego_full > 0)), 5),
            }
            roi.setdefault("diagnostics", {})["ego_sam2_method"] = wc["method"]
            roi["diagnostics"]["ego_sam2_iou"] = round(float(wc["sam_iou"]), 4)

        # Pass 3B: Regularize per-session h_cam_m / roll_deg outliers & fallbacks (using cleaned ego_vehicle_mask!)
        if getattr(args, "inherit_session_physics", False):
            try:
                reg_idxs = _regularize_session_heights_in_place(records, sessions, cfg)
                inherited_count = len(reg_idxs)
            finally:
                ModelPool.release_all()

        # Pass 3C: Persist updated JSONs + render previews + stratified QA across ALL stretches
        qa_selected: set[int] = set()
        n_sess = max(1, len(sessions))
        per_sess_quota = max(4, MAX_QA_GALLERY_ITEMS // n_sess)
        for skey, idxs in sorted(sessions.items()):
            picks = np.linspace(0, len(idxs) - 1, min(len(idxs), per_sess_quota), dtype=int).tolist()
            for pk in picks:
                if len(qa_selected) < MAX_QA_GALLERY_ITEMS:
                    qa_selected.add(idxs[pk])

        all_entries: list[dict[str, Any]] = []
        qa_items: list[dict[str, Any]] = []
        for i in tqdm(range(len(records)), desc="Updating JSONs & rendering previews"):
            rec = records[i]
            roi = rec["roi"]
            stem = rec["stem"]
            wc = work_cache[i]
            W, H = int(roi["width"]), int(roi["height"])
            ego_full = ego_full_by_idx[i]
            save_roi_json(roi, rec["json_path"])
            all_entries.append(roi)

            is_qa_pick = i in qa_selected
            should_render = (overlay_mode == "all") or (overlay_mode == "qa-only" and is_qa_pick)
            if should_render:
                # Decode single representative frame cleanly at full native resolution
                from .video_io import read_frame_burst

                dur = float(roi.get("duration_s", 0.0))
                t_rep = min(max(0.0, dur * 0.5), max(0.0, dur - 0.2)) if dur >= 1.0 else 0.0
                fb = read_frame_burst(roi["source_path"], t_rep, num_frames=1)
                rep_bgr = fb[0] if fb else cv2.resize(wc["sample_work_frames"][0], (W, H))

                ov_png = render_transparent_overlay_png(
                    roi,
                    cfg,
                    output_path=overlay_dir / f"{stem}_overlay.png",
                    highlight_only=True,
                    ego_mask=ego_full,
                )
                render_svg_overlay(
                    roi, cfg, output_path=overlay_dir / f"{stem}_overlay.svg", highlight_only=True
                )
                comp_bgr = render_composite_preview(
                    rep_bgr,
                    roi,
                    cfg,
                    output_path=diag_dir / f"{stem}_preview.jpg",
                    overlay_bgra=ov_png,
                    ego_mask=ego_full,
                )
                if is_qa_pick:
                    qa_items.append(
                        {
                            "roi": roi,
                            "orig_b64": encode_qa_jpeg_b64(rep_bgr),
                            "comp_b64": encode_qa_jpeg_b64(comp_bgr),
                            "title": roi.get("relative_path") or stem,
                        }
                    )

        save_roi_manifest(all_entries, out_dir / "roi_manifest.json", failed_items=[])
        export_cvat_guides(all_entries, cfg, out_dir / "cvat_guides.xml", task_name="nhai_video_roi_guides")
        if qa_items:
            generate_qa_report_html(qa_items, out_dir / "qa_report.html")

        logger.info(
            "Refreshed %d ego masks (Sam2VideoModel propagated=%d, session_physics_inherited=%d). Outputs in %s",
            len(all_entries),
            propagated_count,
            inherited_count,
            out_dir,
        )
        return 0
    finally:
        Sam2EgoPool.release_all()


def _run_refresh_guides_command(args: argparse.Namespace, cfg: PipelineConfig) -> int:
    """Fast in-place JSON & full-width 2D iso-distance overlay refresh for calibrated video or image folders.

    Zero OCR, GeoCalib, UniDepthV2, Lucas-Kanade, or SAM 2.1 re-runs:
      1. Strips deprecated heuristic lateral keys (`corridor_seams_u`, `guide_3d_polylines`, `guide_wall_height_m`).
      2. Purges disconnected non-bottom-touching floating `ego_vehicle_mask` blobs via
         `prune_floating_ego_mask_components` (recomputing `rle`, `polygons`, `area_ratio`, `v_bonnet`).
      3. Regenerates clean full-width `5m..45m` PNG/SVG/JPEG overlays, `roi_manifest.json`,
         `cvat_guides.xml`, and `qa_report.html`.
    """
    out_dir = Path(args.output) if getattr(args, "output", None) else Path(args.input)
    if not out_dir.is_dir():
        raise FileNotFoundError(f"Output directory not found: {out_dir}")

    diag_dir = out_dir / "diagnostics"
    overlay_dir = out_dir / "overlays"
    overlay_mode = getattr(args, "overlays", "all")

    json_files = sorted(out_dir.glob("*_calibration.json"))
    is_video_dir = True
    if not json_files:
        json_files = sorted(out_dir.glob("*_roi.json"))
        is_video_dir = False

    if args.limit and args.limit > 0:
        json_files = json_files[: args.limit]
    if not json_files:
        logger.error("No *_calibration.json or *_roi.json files found in %s", out_dir)
        return 1

    records: list[dict[str, Any]] = []
    sessions: dict[tuple[str, str], list[int]] = defaultdict(list)
    for idx, jf in enumerate(json_files):
        roi = json.loads(jf.read_text(encoding="utf-8"))
        suffix = "_calibration.json" if is_video_dir else "_roi.json"
        stem = jf.name[: -len(suffix)] if jf.name.endswith(suffix) else jf.stem
        skey = _parse_session_key(roi) if is_video_dir else ("images", "rfp_merged")
        records.append({"json_path": jf, "stem": stem, "roi": roi, "session": skey})
        sessions[skey].append(idx)

    qa_selected: set[int] = set()
    if is_video_dir:
        n_sess = max(1, len(sessions))
        per_sess_quota = max(4, MAX_QA_GALLERY_ITEMS // n_sess)
        for skey, idxs in sorted(sessions.items()):
            picks = np.linspace(0, len(idxs) - 1, min(len(idxs), per_sess_quota), dtype=int).tolist()
            for pk in picks:
                if len(qa_selected) < MAX_QA_GALLERY_ITEMS:
                    qa_selected.add(idxs[pk])
    else:
        picks = np.linspace(0, len(records) - 1, min(len(records), MAX_QA_GALLERY_ITEMS), dtype=int).tolist()
        qa_selected.update(picks)

    def _process_one(idx: int) -> tuple[int, dict[str, Any], dict[str, Any] | None, bool]:
        rec = records[idx]
        roi = rec["roi"]
        stem = rec["stem"]
        W, H = int(roi["width"]), int(roi["height"])
        src_p = Path(roi["source_path"])

        # 1. Strip deprecated heuristic lateral seam & 3D goalpost keys
        for dep_key in ("corridor_seams_u", "guide_3d_polylines", "guide_wall_height_m"):
            roi.pop(dep_key, None)

        is_qa = idx in qa_selected
        should_render = (overlay_mode == "all") or (overlay_mode == "qa-only" and is_qa)

        frame_bgr: np.ndarray | None = None
        if should_render and src_p.exists():
            if is_video_dir:
                from .video_io import read_frame_burst

                dur = float(roi.get("duration_s", 0.0))
                t_rep = min(max(0.0, dur * 0.5), max(0.0, dur - 0.2)) if dur >= 1.0 else 0.0
                fb = read_frame_burst(src_p, t_rep, num_frames=1)
                frame_bgr = fb[0] if fb else None
            else:
                frame_bgr = cv2.imread(str(src_p), cv2.IMREAD_COLOR)
            if frame_bgr is not None and frame_bgr.shape[:2] != (H, W):
                frame_bgr = cv2.resize(frame_bgr, (W, H), interpolation=cv2.INTER_AREA)

        # 2. Enforce strict bottom-border-touching connected-component rule on ego_vehicle_mask
        ego_block = roi.get("ego_vehicle_mask", {})
        if isinstance(ego_block, dict) and ego_block.get("rle", {}).get("counts"):
            ego_m = decode_coco_rle(ego_block["rle"])
            if ego_m.shape != (H, W):
                ego_m = cv2.resize(ego_m, (W, H), interpolation=cv2.INTER_NEAREST)
        else:
            ego_m = np.zeros((H, W), dtype=np.uint8)

        osd_boxes = roi.get("osd", {}).get("boxes_xyxy")
        ego_clean = prune_floating_ego_mask_components(ego_m, osd_boxes_xyxy=osd_boxes, frame_bgr=frame_bgr)
        ego_pruned = not np.array_equal(ego_clean, ego_m)
        if ego_pruned:
            # Subtract padded OSD boxes before recomputing bottom-contiguous v_bonnet
            hood_only = ego_clean.copy()
            if osd_boxes:
                px = int(round(cfg.osd.mask_pad_x_norm * W)) + 2
                py = int(round(cfg.osd.mask_pad_y_norm * H)) + 2
                for bx1, by1, bx2, by2 in osd_boxes:
                    hood_only[max(0, int(by1) - py) : min(H, int(by2) + py + 4), max(0, int(bx1) - px) : min(W, int(bx2) + px)] = 0
            v_bon = _compute_contiguous_v_bonnet(hood_only, osd_boxes_xyxy=osd_boxes)
            roi["v_bonnet"] = int(v_bon)
            roi["v_bonnet_norm"] = round(float(v_bon / float(H)), 5)
            roi["ego_vehicle_mask"] = {
                "rle": encode_coco_rle(ego_clean),
                "polygons": mask_to_polygons(ego_clean),
                "area_ratio": round(float(np.mean(ego_clean > 0)), 5),
            }

        save_roi_json(roi, rec["json_path"])

        qa_entry: dict[str, Any] | None = None
        if should_render and frame_bgr is not None:
            ov_png = render_transparent_overlay_png(
                roi,
                cfg,
                output_path=overlay_dir / f"{stem}_overlay.png",
                highlight_only=True,
                ego_mask=ego_clean,
            )
            render_svg_overlay(roi, cfg, output_path=overlay_dir / f"{stem}_overlay.svg", highlight_only=True)
            comp_bgr = render_composite_preview(
                frame_bgr,
                roi,
                cfg,
                output_path=diag_dir / f"{stem}_preview.jpg",
                overlay_bgra=ov_png,
                ego_mask=ego_clean,
            )
            if is_qa:
                qa_entry = {
                    "roi": roi,
                    "orig_b64": encode_qa_jpeg_b64(frame_bgr),
                    "comp_b64": encode_qa_jpeg_b64(comp_bgr),
                    "title": roi.get("relative_path") or stem,
                }
        return idx, roi, qa_entry, ego_pruned

    n_workers = 6 if not is_video_dir else 3
    ordered_rois: list[dict[str, Any]] = [{} for _ in range(len(records))]
    qa_items: list[dict[str, Any]] = []
    pruned_count = 0
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        for idx_done, roi_done, qa_done, was_pruned in tqdm(
            pool.map(_process_one, range(len(records))),
            total=len(records),
            desc=f"Refreshing clean 2D guides ({'videos' if is_video_dir else 'images'})",
        ):
            ordered_rois[idx_done] = roi_done
            if was_pruned:
                pruned_count += 1
            if qa_done is not None:
                qa_items.append(qa_done)

    prev_failed: list[dict[str, str]] = []
    man_path = out_dir / "roi_manifest.json"
    if man_path.exists():
        try:
            prev_failed = json.loads(man_path.read_text(encoding="utf-8")).get("failed_items", [])
        except Exception:
            prev_failed = []

    save_roi_manifest(ordered_rois, man_path, failed_items=prev_failed)
    export_cvat_guides(
        ordered_rois,
        cfg,
        out_dir / "cvat_guides.xml",
        task_name="nhai_video_roi_guides" if is_video_dir else "nhai_images_roi_guides",
    )
    if qa_items:
        generate_qa_report_html(qa_items, out_dir / "qa_report.html")

    logger.info(
        "Refreshed clean 5m..45m guides across %d %s item(s) in %s (floating_ego_blobs_pruned=%d)",
        len(ordered_rois),
        "video" if is_video_dir else "image",
        out_dir,
        pruned_count,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nhai_roi_pipeline",
        description="NHAI Dual-Mode Metric Distance ROI & Self-Calibration Pipeline",
    )
    parser.add_argument("--config", type=str, default=None, help="Path to custom roi_config.yaml")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")

    sub = parser.add_subparsers(dest="command", required=True)

    p_vid = sub.add_parser("video", help="Pathway A: Calibrate raw video clip(s)")
    p_vid.add_argument("--input", required=True, help="Input video file or directory")
    p_vid.add_argument("--output", required=True, help="Output directory for JSONs, CSVs, overlays, and QA report")
    p_vid.add_argument("--camera-profile", choices=["auto", "cp_f86c", "unknown"], default="auto")
    p_vid.add_argument(
        "--overlays",
        choices=["qa-only", "all", "none"],
        default="qa-only",
        help="Diagnostic PNG/SVG/JPEG rendering mode for bulk runs (default: qa-only)",
    )
    p_vid.add_argument("--resume", action="store_true", help="Skip clips with existing calibration JSON")
    p_vid.add_argument("--non-planar", action="store_true", help="Force UniDepthV2 non-planar hilly mode")
    p_vid.add_argument("--limit", type=int, default=None, help="Optional maximum number of videos to process")

    p_img = sub.add_parser("images", help="Pathway B: Calibrate standalone image(s)")
    p_img.add_argument("--input", required=True, help="Input image file or directory (e.g., data/rfp_merged)")
    p_img.add_argument("--output", required=True, help="Output directory for JSONs, manifest, overlays, and QA report")
    p_img.add_argument("--camera-profile", choices=["auto", "cp_f86c", "unknown"], default="auto")
    p_img.add_argument(
        "--overlays",
        choices=["qa-only", "all", "none"],
        default="qa-only",
        help="Diagnostic PNG/SVG/JPEG rendering mode for bulk runs (default: qa-only)",
    )
    p_img.add_argument("--resume", action="store_true", help="Skip images with existing ROI JSON")
    p_img.add_argument("--batch-size", type=int, default=32, help="Prefetch chunk size (default: 32)")
    p_img.add_argument("--limit", type=int, default=None, help="Optional maximum number of images to process")

    p_ref = sub.add_parser(
        "refresh-ego-masks",
        help="Refresh ego_vehicle_mask via SAM 2.1 + Sam2VideoModel cross-clip memory without re-running OCR",
    )
    p_ref.add_argument(
        "--input",
        required=True,
        help="Calibration directory (or raw video directory when --output points to the calibration directory)",
    )
    p_ref.add_argument(
        "--output",
        default=None,
        help="Optional calibration output directory (e.g. outputs/videos_full)",
    )
    p_ref.add_argument(
        "--overlays",
        choices=["qa-only", "all", "none"],
        default="all",
        help="Diagnostic preview & overlay rendering mode (default: all)",
    )
    p_ref.add_argument(
        "--inherit-session-physics",
        action="store_true",
        help="Regularize per-session h_cam_m / roll_deg outliers & fallbacks to verified session video_lk_physics median",
    )
    p_ref.add_argument("--limit", type=int, default=None, help="Optional max calibration JSONs to refresh")

    p_gd = sub.add_parser(
        "refresh-guides",
        help="Fast in-place JSON cleanup, floating ego-blob pruning, and clean full-width 5m..45m guide refresh",
    )
    p_gd.add_argument("--input", required=True, help="Calibrated output directory (e.g. outputs/videos_full or outputs/rfp_merged_full)")
    p_gd.add_argument("--output", default=None, help="Optional output directory override")
    p_gd.add_argument(
        "--overlays",
        choices=["qa-only", "all", "none"],
        default="all",
        help="Diagnostic preview & overlay rendering mode (default: all)",
    )
    p_gd.add_argument("--limit", type=int, default=None, help="Optional max JSONs to refresh")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    cfg = load_config(args.config)

    if args.command == "video":
        return _run_video_command(args, cfg)
    if args.command == "images":
        return _run_images_command(args, cfg)
    if args.command == "refresh-ego-masks":
        return _run_refresh_ego_masks_command(args, cfg)
    if args.command == "refresh-guides":
        return _run_refresh_guides_command(args, cfg)
    return 1


if __name__ == "__main__":
    sys.exit(main())
