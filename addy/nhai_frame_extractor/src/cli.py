"""Unified CLI for Module 2 (`nhai_frame_extractor`).

Subcommands:
  - `extract`: 8.0m telemetry integration + parallel inter-GOP +-2 frame sharp decode + FP16 DINOv2 dedup
               (supports `--auto-split` and `--prepare-helium-seed` for one-shot full-dataset execution!)
  - `split`:   2.0 km spatial geo-block clustering + rfp_merged 500m holdout lock + 150m buffer split
  - `prepare-helium-seed`:     Stratified native-2K (or WxH) Gemini 4 Helium seed pack + Round-2+ expansion
  - `convert-helium-to-cvat`:  [y,x] (0..1000) -> CVAT 1.1 XML + 11-class indexed PNG masks
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from tqdm import tqdm

from .dinov2_dedup import DinoV2DedupPool, deduplicate_clip_candidates_in_memory
from .geoblock_splitter import assign_spatial_geoblocks_and_splits, write_dataset_manifests_and_report
from .helium_seed_tools import (
    HUMAN_LOCKED_38_INDICES,
    compile_cvat_xml_to_training_pack,
    convert_helium_predictions_to_cvat,
    export_remaining_neon_images,
    lock_cvat_edits_to_xml,
    prepare_helium_seed_pack,
)
from .sharp_decoder import SharpCandidateFrame, decode_sharpest_trigger_frames
from .telemetry_integrator import (
    ClipIntegrationResult,
    load_and_integrate_module1_videos,
    load_extractor_config,
)

logger = logging.getLogger("nhai_frame_extractor")


def _default_decode_workers(cfg: dict[str, Any]) -> int:
    cfg_w = cfg.get("sharp_decoder", {}).get("num_decode_workers")
    if cfg_w is not None and int(cfg_w) > 0:
        return int(cfg_w)
    return min(3, max(1, (os.cpu_count() or 8) // 4))


def run_extract_pipeline(
    module1_dir: Path | str,
    output_dir: Path | str,
    cfg: dict[str, Any],
    clip_stems_filter: set[str] | None = None,
    limit: int | None = None,
    resume: bool = False,
    num_decode_workers: int | None = None,
) -> dict[str, Any]:
    """Execute full `8.0 m` integration + multi-clip parallel sharpest-window decode + FP16 `DINOv2` dedup."""
    t_start = time.perf_counter()
    out_dir = Path(output_dir)
    img_root = out_dir / "images"
    cal_out_dir = out_dir / "calibrations"
    emb_dir = out_dir / "embeddings"
    img_root.mkdir(parents=True, exist_ok=True)
    cal_out_dir.mkdir(parents=True, exist_ok=True)
    emb_dir.mkdir(parents=True, exist_ok=True)

    # Ensure dataset outputs directory is gitignored locally so thousands of JPEGs never pollute git status
    ds_gitignore = out_dir / ".gitignore"
    if not ds_gitignore.exists():
        ds_gitignore.write_text("*\n", encoding="utf-8")

    clips = load_and_integrate_module1_videos(
        module1_dir, cfg=cfg, clip_stems_filter=clip_stems_filter, limit=limit
    )

    raw_man_path = out_dir / "extracted_raw_manifest.jsonl"
    emb_npz_path = emb_dir / "dinov2_vits14_fp16.npz"

    existing_by_clip: dict[str, list[dict[str, Any]]] = {}
    existing_embs: dict[str, np.ndarray] = {}
    if resume and raw_man_path.exists():
        for line in raw_man_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                existing_by_clip.setdefault(str(r["parent_clip_stem"]), []).append(r)
        if emb_npz_path.exists():
            npz = np.load(emb_npz_path, allow_pickle=False)
            for fid_s, vec in zip(npz["frame_ids"].tolist(), npz["embeddings"]):
                existing_embs[str(fid_s)] = vec.astype(np.float16)

    jpeg_q = int(cfg.get("sharp_decoder", {}).get("jpeg_quality", 92))
    workers = max(1, int(num_decode_workers) if num_decode_workers is not None else _default_decode_workers(cfg))
    per_worker_threads = max(2, (os.cpu_count() or 8) // workers)

    all_raw_rows: list[dict[str, Any]] = []
    all_emb_ids: list[str] = []
    all_emb_vecs: list[np.ndarray] = []

    parked_clips = [c for c in clips if c.is_parked_clip]
    moving_clips = [c for c in clips if not c.is_parked_clip]
    total_driven_m = sum(c.total_driven_m for c in clips)
    total_triggers = sum(len(c.triggers) for c in clips)
    total_dropped_dups = 0

    # Copy calibration JSONs for all clips so `nhai_8m_pool/` is 100% self-contained
    for cl in clips:
        dst_cal = cal_out_dir / f"{cl.clip_stem}_calibration.json"
        if not dst_cal.exists() and Path(cl.calibration_json_path).exists():
            shutil.copy2(cl.calibration_json_path, dst_cal)

    to_decode: list[ClipIntegrationResult] = []
    for cl in moving_clips:
        if resume and cl.clip_stem in existing_by_clip:
            prev_rows = existing_by_clip[cl.clip_stem]
            if all((out_dir / r["image_rel_path"]).exists() for r in prev_rows):
                all_raw_rows.extend(prev_rows)
                for r in prev_rows:
                    fid = str(r["frame_id"])
                    if fid in existing_embs:
                        all_emb_ids.append(fid)
                        all_emb_vecs.append(existing_embs[fid])
                total_dropped_dups += max(0, len(cl.triggers) - len(prev_rows))
                continue
        to_decode.append(cl)

    try:
        if to_decode:
            eff_workers = min(workers, len(to_decode))
            eff_threads = max(2, (os.cpu_count() or 8) // eff_workers)
            pending_writes: deque[Future[Any]] = deque()
            max_inflight_writes = 96

            with ThreadPoolExecutor(max_workers=eff_workers) as decode_pool, ThreadPoolExecutor(max_workers=4) as io_pool:
                # Submit bounded sliding window of parallel clip decode tasks (`eff_workers + 1` max buffered in RAM)
                prefetch_cap = eff_workers + 1
                fut_queue: deque[Future[list[SharpCandidateFrame]]] = deque()
                next_submit_idx = 0
                while next_submit_idx < min(prefetch_cap, len(to_decode)):
                    fut_queue.append(
                        decode_pool.submit(
                            decode_sharpest_trigger_frames,
                            to_decode[next_submit_idx],
                            cfg,
                            eff_threads,
                        )
                    )
                    next_submit_idx += 1

                for cl in tqdm(to_decode, desc=f"Extracting 8.0m sharpest frames ({eff_workers}w) + DINOv2 dedup"):
                    candidates = fut_queue.popleft().result()
                    if next_submit_idx < len(to_decode):
                        fut_queue.append(
                            decode_pool.submit(
                                decode_sharpest_trigger_frames,
                                to_decode[next_submit_idx],
                                cfg,
                                eff_threads,
                            )
                        )
                        next_submit_idx += 1

                    kept_recs, d_stats = deduplicate_clip_candidates_in_memory(candidates, cl.roi_dict, cfg=cfg)
                    total_dropped_dups += int(d_stats["dropped_duplicates"])

                    stretch_img_dir = img_root / cl.stretch_id
                    stretch_img_dir.mkdir(parents=True, exist_ok=True)
                    cal_rel = f"calibrations/{cl.clip_stem}_calibration.json"
                    v_vp_norm = round(float(cl.roi_dict.get("vanishing_point", {}).get("v_norm", 0.58)), 5)
                    h_cam_m = round(float(cl.roi_dict.get("h_cam_m", 1.55)), 3)
                    v_bonnet_norm = round(float(cl.roi_dict.get("v_bonnet_norm", 1.0)), 5)

                    for rec in kept_recs:
                        img_rel = f"images/{cl.stretch_id}/{rec.frame_id}.jpg"
                        dst_jpg = out_dir / img_rel
                        pending_writes.append(
                            io_pool.submit(
                                cv2.imwrite,
                                str(dst_jpg),
                                rec.candidate.frame_bgr,
                                [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_q],
                            )
                        )
                        # Drain completed/oldest writes asynchronously only when bounded queue reaches cap
                        while len(pending_writes) > max_inflight_writes:
                            pending_writes.popleft().result()

                        tr = rec.candidate.trigger
                        all_raw_rows.append(
                            {
                                "frame_id": rec.frame_id,
                                "image_rel_path": img_rel,
                                "parent_clip_stem": cl.clip_stem,
                                "calibration_json_rel_path": cal_rel,
                                "stretch_id": cl.stretch_id,
                                "carriageway_type": cl.carriageway_type,
                                "frame_idx": rec.candidate.chosen_frame_idx,
                                "timestamp_s": rec.candidate.pts_timestamp_s,
                                "osd_timestamp": tr.osd_timestamp,
                                "speed_kmh": tr.speed_kmh,
                                "cum_distance_m": tr.cum_distance_m,
                                "lat": tr.lat,
                                "lon": tr.lon,
                                "gps_source": tr.gps_source,
                                "sharpness_score": rec.candidate.sharpness_score,
                                "road_edge_entropy": rec.road_edge_entropy,
                                "v_vp_norm": v_vp_norm,
                                "h_cam_m": h_cam_m,
                                "v_bonnet_norm": v_bonnet_norm,
                                "keep_reason": rec.keep_reason,
                            }
                        )
                        all_emb_ids.append(rec.frame_id)
                        all_emb_vecs.append(rec.embedding_fp16)

                    del candidates, kept_recs

                while pending_writes:
                    pending_writes.popleft().result()
    finally:
        DinoV2DedupPool.release()

    all_raw_rows.sort(key=lambda r: (str(r["stretch_id"]), str(r["parent_clip_stem"]), int(r["frame_idx"])))
    with raw_man_path.open("w", encoding="utf-8") as fm:
        for r in all_raw_rows:
            fm.write(json.dumps(r, ensure_ascii=False) + "\n")

    if all_emb_vecs:
        np.savez(
            emb_npz_path,
            frame_ids=np.asarray(all_emb_ids, dtype="<U96"),
            embeddings=np.stack(all_emb_vecs, axis=0).astype(np.float16),
        )

    elapsed = round(time.perf_counter() - t_start, 2)
    stats = {
        "total_clips": len(clips),
        "moving_clips_processed": len(moving_clips),
        "parked_clips_skipped": len(parked_clips),
        "decode_workers": workers,
        "codec_threads_per_worker": per_worker_threads,
        "total_driven_km": round(total_driven_m / 1000.0, 2),
        "total_8m_triggers": total_triggers,
        "kept_frames": len(all_raw_rows),
        "dropped_duplicates": total_dropped_dups,
        "dedup_drop_ratio": round(total_dropped_dups / float(max(1, total_triggers)), 4),
        "elapsed_s": elapsed,
    }
    (out_dir / "extraction_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    logger.info(
        "Extraction complete in %.1fs (%dw): %d clips (%d parked skipped), %.2f km, %d triggers -> %d kept JPEGs (%.1f%% dedup)",
        elapsed,
        workers,
        len(clips),
        len(parked_clips),
        stats["total_driven_km"],
        total_triggers,
        len(all_raw_rows),
        100.0 * stats["dedup_drop_ratio"],
    )
    return stats


def run_split_pipeline(
    dataset_dir: Path | str,
    rfp_merged_dir: Path | str | None,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Run `2.0 km` spatial geo-block clustering + `rfp_merged` holdout lock + `150 m` buffer split."""
    ddir = Path(dataset_dir)
    raw_man_p = ddir / "extracted_raw_manifest.jsonl"
    if not raw_man_p.exists():
        raise FileNotFoundError(f"extracted_raw_manifest.jsonl not found in {ddir} — run `extract` first.")

    raw_rows = [
        json.loads(line)
        for line in raw_man_p.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    ext_stats_p = ddir / "extraction_stats.json"
    ext_stats = json.loads(ext_stats_p.read_text(encoding="utf-8")) if ext_stats_p.exists() else None

    active, buffer_ex, summary = assign_spatial_geoblocks_and_splits(
        raw_rows, rfp_merged_source=rfp_merged_dir, cfg=cfg
    )
    write_dataset_manifests_and_report(
        ddir, active, buffer_ex, summary, extraction_stats=ext_stats
    )
    logger.info(
        "2.0km Geo-block split complete: train=%d (%.1f%%), val=%d (%.1f%%), test=%d (%.1f%%), buffer_isolated=%d, "
        "min(Train,Val)=%s m, min(Train,Test)=%s m",
        summary["splits"]["train"],
        summary["splits"]["train_pct"],
        summary["splits"]["val"],
        summary["splits"]["val_pct"],
        summary["splits"]["test"],
        summary["splits"]["test_pct"],
        summary["buffer_excluded_frames"],
        summary["min_train_to_val_gps_m"],
        summary["min_train_to_test_gps_m"],
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nhai_frame_extractor",
        description="Module 2: 8.0m Sharpest-Frame Extractor, DINOv2 Deduplicator, 2km Geo-Block Splitter & Helium Seed Tools",
    )
    parser.add_argument("--config", type=str, default=None, help="Path to custom extractor_config.yaml")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ext = sub.add_parser("extract", help="Extract 8.0m sharpest frames + FP16 DINOv2 rolling-window dedup")
    p_ext.add_argument(
        "--module1-dir",
        default="../nhai_roi_pipeline/outputs/videos_full",
        help="Path to Module 1 calibrated video outputs directory",
    )
    p_ext.add_argument(
        "--output",
        default="../datasets/nhai_8m_pool",
        help="Output dataset pool directory (default: ../datasets/nhai_8m_pool)",
    )
    p_ext.add_argument("--clips", default=None, help="Optional comma-separated clip stems filter")
    p_ext.add_argument("--limit", type=int, default=None, help="Optional max clips to process")
    p_ext.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Parallel CPU clip decode workers (default: 3)",
    )
    p_ext.add_argument("--resume", action="store_true", help="Skip clips already extracted in output dir")
    p_ext.add_argument(
        "--auto-split",
        action="store_true",
        help="Automatically run 2.0km geo-block split immediately after extraction",
    )
    p_ext.add_argument(
        "--rfp-merged-dir",
        default="../nhai_roi_pipeline/outputs/rfp_merged_full",
        help="Path to Module 1 calibrated rfp_merged holdout outputs (used with --auto-split)",
    )
    p_ext.add_argument(
        "--prepare-helium-seed",
        action="store_true",
        help="Also export the stratified Gemini 4 Helium corridor seed pack after --auto-split",
    )
    p_ext.add_argument(
        "--helium-resolution",
        default=None,
        help="Helium seed resolution: 'native' (default 2560x1440 zero-copy) or '<W>x<H>' (e.g. '1024x576')",
    )
    p_ext.add_argument("--helium-num-train", type=int, default=None, help="Helium train seed count (default: 400)")
    p_ext.add_argument("--helium-num-val", type=int, default=None, help="Helium val seed count (default: 80)")
    p_ext.add_argument(
        "--helium-total-frames",
        type=int,
        default=None,
        help="Optional total Helium seed count (auto-splits 83.3%% train / 16.7%% val)",
    )
    p_ext.add_argument(
        "--helium-exclude-seed-dirs",
        nargs="*",
        default=None,
        help="Optional prior corridor_seed_* directories or seed_manifest.jsonl files to exclude",
    )

    p_sp = sub.add_parser("split", help="Run 2.0 km spatial geo-block clustering & zero-leakage Train/Val/Test split")
    p_sp.add_argument("--dataset-dir", default="../datasets/nhai_8m_pool", help="Dataset pool directory")
    p_sp.add_argument(
        "--rfp-merged-dir",
        default="../nhai_roi_pipeline/outputs/rfp_merged_full",
        help="Module 1 rfp_merged holdout directory (or 'none' to disable)",
    )

    p_hs = sub.add_parser("prepare-helium-seed", help="Export stratified native-2K (or WxH) Gemini 4 Helium seed pack")
    p_hs.add_argument("--dataset-dir", default="../datasets/nhai_8m_pool", help="Dataset pool directory")
    p_hs.add_argument("--output-dir", default=None, help="Optional output seed folder override")
    p_hs.add_argument("--num-train", type=int, default=None, help="Train seed frames (default: 400)")
    p_hs.add_argument("--num-val", type=int, default=None, help="Val seed frames (default: 80)")
    p_hs.add_argument(
        "--total-frames",
        type=int,
        default=None,
        help="Total seed frames to pull (auto-splits 83.3%% train / 16.7%% val when --num-train/--num-val omitted)",
    )
    p_hs.add_argument(
        "--helium-resolution",
        default=None,
        help="Helium image resolution: 'native' (default 2560x1440 zero-copy) or '<W>x<H>' (e.g. '1024x576')",
    )
    p_hs.add_argument(
        "--exclude-seed-dirs",
        nargs="*",
        default=None,
        help="One or more previous corridor_seed_* folders or seed_manifest.jsonl paths to exclude with DINOv2 repulsion",
    )
    p_hs.add_argument(
        "--append-round",
        default=None,
        help="Optional expansion round tag (e.g. '2' -> corridor_seed_<N>_round2)",
    )
    p_hs.add_argument(
        "--stretches",
        nargs="*",
        default=None,
        help="Optional stretch_id filter (comma or space separated, e.g. '2_pkg_iii_delhi_meerut_sr')",
    )

    p_cv = sub.add_parser(
        "convert-helium-to-cvat",
        help="Convert Gemini 4 Helium [y,x] (0..1000) polygons to Native-2K CVAT 1.1 XML, Dual Masks & QA Triage Pack",
    )
    p_cv.add_argument("--predictions", required=True, help="JSON, JSONL, or directory of Helium predictions")
    p_cv.add_argument("--dataset-dir", default="../datasets/nhai_8m_pool", help="Dataset pool (or corridor_seed_480) directory")
    p_cv.add_argument("--output-dir", required=True, help="Output directory for helium_prelabels_cvat.xml, dual masks & triage")
    p_cv.add_argument(
        "--mask-resolution",
        default=None,
        help="Mask export mode: omit or 'dual' for BOTH masks_2560x1440 & masks_1024x576 (default), 'native', or '<W>x<H>'",
    )
    p_cv.add_argument("--mask-width", type=int, default=1024, help="Stage-1 indexed PNG mask width (default: 1024)")
    p_cv.add_argument("--mask-height", type=int, default=576, help="Stage-1 indexed PNG mask height (default: 576)")
    p_cv.add_argument(
        "--single-mask",
        action="store_true",
        help="Disable dual-mask export when --mask-resolution is omitted (only write --mask-width x --mask-height)",
    )
    p_cv.add_argument(
        "--qa-overlays",
        choices=("flagged", "all", "priority", "none"),
        default="flagged",
        help="Render native 2560x1440 & side-by-side 2K visual QA overlays (default: 'flagged')",
    )
    p_cv.add_argument(
        "--images-dir",
        default=None,
        help="Optional directory of native 2560x1440 source JPEGs for QA overlays",
    )
    p_cv.add_argument(
        "--locked-cvat-xml",
        default=None,
        help="Optional locked CVAT 1.1 XML (e.g. human_locked_38_cvat.xml) whose frames override VLM predictions verbatim",
    )
    p_cv.add_argument(
        "--only-predicted",
        action="store_true",
        help="Only export frames present in --predictions (and --locked-cvat-xml) instead of all 480 seed_manifest frames",
    )

    p_lk = sub.add_parser(
        "lock-cvat-edits",
        help="Extract manually edited frames with canonical z_order into human_locked_38_cvat.xml (+ optional remaining_442 export)",
    )
    p_lk.add_argument("--source-xml", nargs="+", required=True, help="One or more CVAT 1.1 XML files (later files override earlier)")
    p_lk.add_argument("--output-xml", required=True, help="Destination locked CVAT 1.1 XML path")
    p_lk.add_argument(
        "--frame-indices",
        nargs="*",
        type=int,
        default=None,
        help="Optional list of CVAT frame indices to lock (defaults to the 38 canonical human-edited indices)",
    )
    p_lk.add_argument("--task-name", default="nhai_human_locked_38_corridor", help="Task name stored in XML metadata")
    p_lk.add_argument("--seed-dir", default=None, help="Optional corridor_seed_480 dir to also export remaining non-locked images")
    p_lk.add_argument("--remaining-dir", default=None, help="Optional output folder for remaining non-locked 2K images")

    p_cmp = sub.add_parser(
        "compile-cvat-xml",
        help="Compile finalized CVAT 1.1 XML(s) into Teacher (1280x720) & Student (1024x576) training packs + .tar archive",
    )
    p_cmp.add_argument("--cvat-xml", nargs="+", required=True, help="One or more finalized CVAT 1.1 XML files")
    p_cmp.add_argument("--dataset-dir", default="../datasets/nhai_8m_pool", help="Dataset pool or corridor_seed_480 directory")
    p_cmp.add_argument("--output-dir", required=True, help="Output directory for Teacher/Student images, masks & class stats")
    p_cmp.add_argument("--images-dir", default=None, help="Optional override directory containing native 2K source JPEGs")
    p_cmp.add_argument("--tar-out", default=None, help="Optional output .tar path (defaults to <output-dir>.tar)")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    cfg = load_extractor_config(args.config)

    if args.command == "extract":
        stems = {s.strip() for s in args.clips.split(",") if s.strip()} if args.clips else None
        run_extract_pipeline(
            module1_dir=args.module1_dir,
            output_dir=args.output,
            cfg=cfg,
            clip_stems_filter=stems,
            limit=args.limit,
            resume=args.resume,
            num_decode_workers=args.workers,
        )
        if args.auto_split or args.prepare_helium_seed:
            rfp_src = None if str(args.rfp_merged_dir).lower() == "none" else args.rfp_merged_dir
            run_split_pipeline(args.output, rfp_src, cfg=cfg)
        if args.prepare_helium_seed:
            try:
                summary = prepare_helium_seed_pack(
                    dataset_dir=args.output,
                    num_train=args.helium_num_train,
                    num_val=args.helium_num_val,
                    total_frames=args.helium_total_frames,
                    helium_resolution=args.helium_resolution,
                    exclude_seed_dirs=args.helium_exclude_seed_dirs,
                    cfg=cfg,
                )
                logger.info(
                    "Prepared Helium seed pack (%d train + %d val = %d frames, res=%s, excluded_prior=%d) -> %s",
                    summary["train_selected"],
                    summary["val_selected"],
                    summary["total_selected"],
                    summary["helium_resolution"],
                    summary["excluded_prior_frames"],
                    summary["output_dir"],
                )
            finally:
                DinoV2DedupPool.release()
        return 0

    if args.command == "split":
        rfp_src = None if str(args.rfp_merged_dir).lower() == "none" else args.rfp_merged_dir
        run_split_pipeline(args.dataset_dir, rfp_src, cfg=cfg)
        return 0

    if args.command == "prepare-helium-seed":
        try:
            summary = prepare_helium_seed_pack(
                dataset_dir=args.dataset_dir,
                output_dir=args.output_dir,
                num_train=args.num_train,
                num_val=args.num_val,
                total_frames=args.total_frames,
                helium_resolution=args.helium_resolution,
                exclude_seed_dirs=args.exclude_seed_dirs,
                append_round=args.append_round,
                stretches=args.stretches,
                cfg=cfg,
            )
            logger.info(
                "Prepared Helium seed pack (%d train + %d val = %d frames, res=%s, excluded_prior=%d) -> %s",
                summary["train_selected"],
                summary["val_selected"],
                summary["total_selected"],
                summary["helium_resolution"],
                summary["excluded_prior_frames"],
                summary["output_dir"],
            )
        finally:
            DinoV2DedupPool.release()
        return 0

    if args.command == "convert-helium-to-cvat":
        res = convert_helium_predictions_to_cvat(
            predictions_path=args.predictions,
            dataset_dir=args.dataset_dir,
            output_dir=args.output_dir,
            mask_wh=(args.mask_width, args.mask_height),
            mask_resolution=args.mask_resolution,
            export_dual_masks=(not args.single_mask),
            qa_overlays_mode=args.qa_overlays,
            images_dir=args.images_dir,
            locked_cvat_xml=args.locked_cvat_xml,
            only_predicted=args.only_predicted,
        )
        logger.info(
            "Converted %d frame(s) (valid=%d, failed=%d, locked=%d, mask_res=%s, %d semantic polygons, %d topology-repaired, "
            "%d Helium ignore_region replaced with SAM 2.1, flagged=%d) -> %s",
            res["frames_converted"],
            res["valid_helium_frames"],
            res["failed_helium_frames"],
            res["locked_human_frames_preserved"],
            res["mask_resolution"],
            res["semantic_polygons_written"],
            res["topology_repaired_polygons"],
            res["helium_ignore_polygons_replaced_with_sam2"],
            res["flagged_review_frames"],
            res["cvat_xml_path"],
        )
        return 0

    if args.command == "lock-cvat-edits":
        fids = args.frame_indices if args.frame_indices else list(HUMAN_LOCKED_38_INDICES)
        res = lock_cvat_edits_to_xml(
            source_xml_paths=args.source_xml,
            output_xml_path=args.output_xml,
            frame_indices=fids,
            task_name=args.task_name,
        )
        logger.info(
            "Locked %d/%d CVAT frame(s) (%d canonical-z polygons) -> %s",
            res["frames_locked"],
            res["requested_frames"],
            res["polygons_written"],
            res["locked_xml_path"],
        )
        if args.seed_dir and args.remaining_dir:
            exp = export_remaining_neon_images(
                seed_dir=args.seed_dir,
                output_dir=args.remaining_dir,
                locked_frame_indices=fids,
            )
            logger.info(
                "Exported %d remaining 2K image(s) (skipped %d locked of %d total) -> %s",
                exp["remaining_exported"],
                exp["locked_skipped"],
                exp["total_seed_images"],
                exp["output_dir"],
            )
        return 0

    if args.command == "compile-cvat-xml":
        res = compile_cvat_xml_to_training_pack(
            cvat_xml_paths=args.cvat_xml,
            dataset_dir=args.dataset_dir,
            output_dir=args.output_dir,
            images_dir=args.images_dir,
            tar_out=args.tar_out,
        )
        logger.info(
            "Compiled %d frame(s) (%d train + %d val) -> %s (tar: %s)",
            res["frames_compiled"],
            res["train_frames"],
            res["val_frames"],
            res["output_dir"],
            res["tar_path"],
        )
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
