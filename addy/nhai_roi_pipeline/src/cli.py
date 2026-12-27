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
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

from tqdm import tqdm

from .config import PipelineConfig, load_config
from .image_calibrator import PreparedImageChunk, calibrate_prepared_images_chunk, prepare_images_cpu_chunk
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
from .video_calibrator import PreparedVideoCPUStage, finalize_video_gpu_stage, prepare_video_cpu_stage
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
