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
import sys
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

from tqdm import tqdm

from .config import PipelineConfig, load_config
from .image_calibrator import PreparedImageChunk, calibrate_prepared_images_chunk, prepare_images_cpu_chunk
from .roi_exporter import (
    export_cvat_guides,
    generate_qa_report_html,
    render_composite_preview,
    render_svg_overlay,
    render_transparent_overlay_png,
    save_roi_json,
    save_roi_manifest,
)
from .video_calibrator import PreparedVideoCPUStage, finalize_video_gpu_stage, prepare_video_cpu_stage
from .vision_models import ModelPool

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".ts"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

logger = logging.getLogger("nhai_roi_pipeline")


def _discover_files(input_path: Path, exts: set[str], limit: int | None = None) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if not input_path.is_dir():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")
    found = sorted(p for p in input_path.rglob("*") if p.is_file() and p.suffix.lower() in exts)
    if limit is not None and limit > 0:
        found = found[:limit]
    return found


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

    all_entries: list[dict[str, Any]] = []
    qa_items: list[dict[str, Any]] = []
    pending: list[Path] = []

    for vpath in videos:
        cal_json = out_dir / f"{vpath.stem}_calibration.json"
        if args.resume and cal_json.exists():
            logger.info("Skipping already calibrated clip (--resume): %s", vpath.name)
            with cal_json.open("r", encoding="utf-8") as f:
                all_entries.append(json.load(f))
        else:
            pending.append(vpath)

    # Producer-consumer async prefetch: CPU/NVDEC Stage (i+1) overlaps with GPU Stage (i)!
    try:
        with ThreadPoolExecutor(max_workers=1) as prefetch_pool:
            next_fut: Future[PreparedVideoCPUStage] | None = (
                prefetch_pool.submit(prepare_video_cpu_stage, pending[0], cfg, args.camera_profile, out_dir)
                if pending
                else None
            )

            for i in tqdm(range(len(pending)), desc="Calibrating videos"):
                assert next_fut is not None
                prep = next_fut.result()
                # Immediately kick off CPU/NVDEC decoding & DIS flow for clip i+1 while GPU processes clip i
                next_fut = (
                    prefetch_pool.submit(prepare_video_cpu_stage, pending[i + 1], cfg, args.camera_profile, out_dir)
                    if (i + 1) < len(pending)
                    else None
                )

                roi_dict, rep_frame = finalize_video_gpu_stage(prep, cfg, force_non_planar=args.non_planar)
                stem = prep.video_path.stem
                save_roi_json(roi_dict, out_dir / f"{stem}_calibration.json")
                all_entries.append(roi_dict)

                ov_png = render_transparent_overlay_png(
                    roi_dict, cfg, output_path=overlay_dir / f"{stem}_overlay.png", highlight_only=True
                )
                render_svg_overlay(roi_dict, cfg, output_path=overlay_dir / f"{stem}_overlay.svg", highlight_only=True)
                comp_bgr = render_composite_preview(
                    rep_frame, roi_dict, cfg, output_path=diag_dir / f"{stem}_preview.jpg", overlay_bgra=ov_png
                )
                qa_items.append({"roi": roi_dict, "orig_bgr": rep_frame, "comp_bgr": comp_bgr, "title": prep.video_path.name})
    finally:
        ModelPool.release_all()

    save_roi_manifest(all_entries, out_dir / "roi_manifest.json")
    if all_entries:
        export_cvat_guides(all_entries, cfg, out_dir / "cvat_guides.xml", task_name="nhai_video_roi_guides")
    if qa_items:
        generate_qa_report_html(qa_items, out_dir / "qa_report.html")

    logger.info("Completed %d video clip(s). Outputs written to %s", len(all_entries), out_dir)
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

    all_entries: list[dict[str, Any]] = []
    qa_items: list[dict[str, Any]] = []
    pending: list[Path] = []

    for img_path in images:
        roi_json = out_dir / f"{img_path.stem}_roi.json"
        if args.resume and roi_json.exists():
            with roi_json.open("r", encoding="utf-8") as f:
                all_entries.append(json.load(f))
        else:
            pending.append(img_path)

    chunk_size = max(1, int(args.batch_size))
    chunks = [pending[s : s + chunk_size] for s in range(0, len(pending), chunk_size)]

    # Producer-consumer async prefetch: read + OSD chunk k+1 in background while GPU batches chunk k!
    try:
        with ThreadPoolExecutor(max_workers=1) as prefetch_pool:
            next_fut: Future[PreparedImageChunk] | None = (
                prefetch_pool.submit(prepare_images_cpu_chunk, chunks[0], cfg, args.camera_profile)
                if chunks
                else None
            )

            for k in tqdm(range(len(chunks)), desc="Calibrating image batches"):
                assert next_fut is not None
                prep_chunk = next_fut.result()
                next_fut = (
                    prefetch_pool.submit(prepare_images_cpu_chunk, chunks[k + 1], cfg, args.camera_profile)
                    if (k + 1) < len(chunks)
                    else None
                )

                batch_out = calibrate_prepared_images_chunk(prep_chunk, cfg)
                for roi_dict, img_bgr in batch_out:
                    stem = roi_dict["stem"]
                    save_roi_json(roi_dict, out_dir / f"{stem}_roi.json")
                    all_entries.append(roi_dict)

                    ov_png = render_transparent_overlay_png(
                        roi_dict, cfg, output_path=overlay_dir / f"{stem}_overlay.png", highlight_only=True
                    )
                    render_svg_overlay(roi_dict, cfg, output_path=overlay_dir / f"{stem}_overlay.svg", highlight_only=True)
                    comp_bgr = render_composite_preview(
                        img_bgr, roi_dict, cfg, output_path=diag_dir / f"{stem}_preview.jpg", overlay_bgra=ov_png
                    )
                    if len(qa_items) < 60:
                        qa_items.append(
                            {
                                "roi": roi_dict,
                                "orig_bgr": img_bgr,
                                "comp_bgr": comp_bgr,
                                "title": Path(roi_dict["source_path"]).name,
                            }
                        )
    finally:
        ModelPool.release_all()

    save_roi_manifest(all_entries, out_dir / "roi_manifest.json")
    if all_entries:
        export_cvat_guides(all_entries, cfg, out_dir / "cvat_guides.xml", task_name="nhai_images_roi_guides")
    if qa_items:
        generate_qa_report_html(qa_items, out_dir / "qa_report.html")

    logger.info("Completed %d image(s). Outputs written to %s", len(all_entries), out_dir)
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
    p_vid.add_argument("--resume", action="store_true", help="Skip clips with existing calibration JSON")
    p_vid.add_argument("--non-planar", action="store_true", help="Force UniDepthV2 non-planar hilly mode")
    p_vid.add_argument("--limit", type=int, default=None, help="Optional maximum number of videos to process")

    p_img = sub.add_parser("images", help="Pathway B: Calibrate standalone image(s)")
    p_img.add_argument("--input", required=True, help="Input image file or directory (e.g., data/rfp_merged)")
    p_img.add_argument("--output", required=True, help="Output directory for JSONs, manifest, overlays, and QA report")
    p_img.add_argument("--camera-profile", choices=["auto", "cp_f86c", "unknown"], default="auto")
    p_img.add_argument("--resume", action="store_true", help="Skip images with existing ROI JSON")
    p_img.add_argument("--batch-size", type=int, default=24, help="Prefetch chunk size (default: 24)")
    p_img.add_argument("--limit", type=int, default=None, help="Optional maximum number of images to process")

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
    return 1


if __name__ == "__main__":
    sys.exit(main())
