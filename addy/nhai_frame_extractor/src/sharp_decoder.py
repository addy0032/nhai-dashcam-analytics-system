"""Single-Pass / Inter-GOP Window Decoder & ROI-Masked Sharpness Picker (`[idx - 2 .. idx + 2]`).

Opens each raw 2K MP4 once via PyAV, skips intermediate non-window HEVC GOPs cleanly (`>= 0.85 s`
or `>= 22` frames ahead), scores 1-channel luma variance-of-Laplacian strictly on frames inside
active `[w_lo, w_hi]` windows within the unobstructed road/corridor ROI `y in [v_vp - 0.05*H : v_bonnet]`
(`ego_vehicle_mask == 0`), and converts ONLY the winning sharpest frame per window to full-res BGR.
"""

from __future__ import annotations

import logging
import os
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np

from .telemetry_integrator import ClipIntegrationResult, DistanceTrigger

logger = logging.getLogger(__name__)


@dataclass
class SharpCandidateFrame:
    """Winning sharpest frame selected from `[target_frame_idx - 2 .. target_frame_idx + 2]`."""

    trigger: DistanceTrigger
    chosen_frame_idx: int
    pts_timestamp_s: float
    sharpness_score: float
    frame_bgr: np.ndarray  # Native (H, W, 3) uint8 BGR, untouched clean pixels


def decode_coco_rle_mask(rle: dict[str, Any], target_wh: tuple[int, int] | None = None) -> np.ndarray:
    """Fast vectorized NumPy decoder for Module 1's uncompressed COCO RLE `ego_vehicle_mask`."""
    h, w = int(rle["size"][0]), int(rle["size"][1])
    counts = rle.get("counts", [])
    if not counts:
        mask = np.zeros((h, w), dtype=np.uint8)
    else:
        runs = np.asarray(counts, dtype=np.int64)
        vals = np.zeros(runs.size, dtype=np.uint8)
        vals[1::2] = 1
        flat = np.repeat(vals, runs)
        total = h * w
        if flat.size != total:
            buf = np.zeros(total, dtype=np.uint8)
            n_copy = min(flat.size, total)
            buf[:n_copy] = flat[:n_copy]
            flat = buf
        mask = flat.reshape((h, w), order="F")

    if target_wh is not None and (mask.shape[1], mask.shape[0]) != (int(target_wh[0]), int(target_wh[1])):
        mask = cv2.resize(mask, (int(target_wh[0]), int(target_wh[1])), interpolation=cv2.INTER_NEAREST)
    return mask


def build_road_corridor_sharpness_mask(
    roi_dict: dict[str, Any],
    eval_width: int = 960,
    vp_top_margin_norm: float = 0.05,
) -> tuple[np.ndarray, tuple[int, int], tuple[int, int]]:
    """Build `(roi_valid_mask_crop, (eval_w, eval_h), (y_top_eval, y_bot_eval))` for Laplacian scoring.

    Restricts sharpness strictly to `y in [max(0, int(v_vp - 0.05*H)) : v_bonnet]` where
    `ego_vehicle_mask == 0` so sky clouds, tree tops, vehicle bonnets, and sharp static `CP PLUS`
    OSD characters never bias sharpness selection!
    """
    W = int(roi_dict["width"])
    H = int(roi_dict["height"])
    eval_w = min(int(eval_width), W)
    eval_h = max(64, int(round(H * (eval_w / float(W)))))
    sy = eval_h / float(H)

    v_vp = float(roi_dict.get("vanishing_point", {}).get("v", 0.58 * H))
    v_bonnet = int(roi_dict.get("v_bonnet", H - 1))

    y_top = max(0, int(round((v_vp - vp_top_margin_norm * H) * sy)))
    y_bot = min(eval_h, max(y_top + 16, int(round(v_bonnet * sy))))

    ego_rle = roi_dict.get("ego_vehicle_mask", {}).get("rle", {})
    if ego_rle.get("counts"):
        ego_eval = decode_coco_rle_mask(ego_rle, target_wh=(eval_w, eval_h))
    else:
        ego_eval = np.zeros((eval_h, eval_w), dtype=np.uint8)

    crop_valid = ego_eval[y_top:y_bot, :] == 0
    if int(np.count_nonzero(crop_valid)) < 64:
        crop_valid = np.ones((y_bot - y_top, eval_w), dtype=bool)
    return crop_valid, (eval_w, eval_h), (y_top, y_bot)


def _extract_luma_plane(av_frame: av.VideoFrame) -> np.ndarray:
    """Extract 1-channel `uint8` luma (`Y`) plane directly from a decoded `YUV*` VideoFrame without full BGR conversion."""
    fmt_name = (av_frame.format.name or "").lower()
    if fmt_name.startswith("yuv"):
        plane = av_frame.planes[0]
        stride = plane.line_size
        h = av_frame.height
        w = av_frame.width
        buf = np.frombuffer(plane, dtype=np.uint8)
        if buf.size >= stride * h:
            return buf[: stride * h].reshape((h, stride))[:, :w]
    return av_frame.to_ndarray(format="gray")


def compute_roi_laplacian_sharpness(
    gray_full: np.ndarray,
    crop_valid_mask: np.ndarray,
    eval_wh: tuple[int, int],
    y_bounds_eval: tuple[int, int],
) -> float:
    """Compute variance of `cv2.Laplacian` strictly inside the unobstructed road/corridor ROI band."""
    H_full = gray_full.shape[0]
    eval_w, eval_h = eval_wh
    y_top, y_bot = y_bounds_eval

    # Slice only the needed vertical band at native resolution before resizing to 960w (~3x faster!)
    inv_sy = H_full / float(eval_h)
    src_y0 = max(0, int(round(y_top * inv_sy)))
    src_y1 = min(H_full, max(src_y0 + 8, int(round(y_bot * inv_sy))))
    dst_h = max(8, y_bot - y_top)

    band_eval = cv2.resize(gray_full[src_y0:src_y1, :], (eval_w, dst_h), interpolation=cv2.INTER_AREA)
    lap = cv2.Laplacian(band_eval, cv2.CV_32F, ksize=3)
    vals = lap[crop_valid_mask]
    if vals.size < 16:
        return float(np.var(lap))
    return float(np.var(vals))


def decode_sharpest_trigger_frames(
    clip: ClipIntegrationResult,
    cfg: dict[str, Any] | None = None,
    codec_threads: int | None = None,
) -> list[SharpCandidateFrame]:
    """PyAV decoder selecting the sharpest frame in `[idx - 2 .. idx + 2]` per `8.0 m` trigger.

    Uses smart inter-GOP keyframe skipping (`seek_gap_threshold_s = 0.85`, i.e. skipping intermediate
    non-window `0.50 s` HEVC GOPs) and an O(1) window-membership bitmap so luma resize + Laplacian
    runs strictly on frames inside `w_lo <= fidx <= w_hi` (zero wasted off-window Laplacian work).
    """
    if not clip.triggers:
        return []

    scfg = (cfg or {}).get("sharp_decoder", {})
    half_win = int(scfg.get("half_window_frames", 2))
    seek_gap_s = float(scfg.get("seek_gap_threshold_s", 0.85))
    eval_w = int(scfg.get("eval_width", 960))
    vp_margin = float(scfg.get("vp_top_margin_norm", 0.05))

    video_path = Path(clip.source_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Source video not found: {video_path}")

    crop_valid, eval_wh, y_bounds = build_road_corridor_sharpness_mask(
        clip.roi_dict, eval_width=eval_w, vp_top_margin_norm=vp_margin
    )

    fps = max(1.0, float(clip.fps))
    triggers = sorted(clip.triggers, key=lambda t: t.target_frame_idx)

    # Pre-compute inclusive frame-index windows [w_lo, w_hi] and O(1) needed-frame bitmap
    windows: list[tuple[int, int]] = [
        (max(0, tr.target_frame_idx - half_win), tr.target_frame_idx + half_win)
        for tr in triggers
    ]
    max_w_hi = windows[-1][1] + 2
    needed_bitmap = bytearray(max_w_hi + 1)
    for w_lo, w_hi in windows:
        for f_i in range(w_lo, min(max_w_hi, w_hi) + 1):
            needed_bitmap[f_i] = 1

    # Minimum frame gap guaranteeing at least one full untouched 0.50s (15-frame) HEVC GOP ahead
    min_skip_frames = max(22, int(round(seek_gap_s * fps)))

    results: list[SharpCandidateFrame] = []
    recent_ring: deque[tuple[int, float, float, av.VideoFrame]] = deque(maxlen=max(16, 4 * half_win + 6))

    threads = (
        max(2, int(codec_threads))
        if codec_threads is not None
        else min(8, os.cpu_count() or 4)
    )

    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        stream.codec_context.thread_count = threads
        time_base = float(stream.time_base) if stream.time_base is not None else (1.0 / (fps * 1000.0))
        start_pts_offset = float(stream.start_time * time_base) if stream.start_time is not None else 0.0

        decode_iter = container.decode(stream)
        cur_pts_s: float = -1.0
        cur_fidx: int = -1
        eof_reached = False

        def _advance_one() -> tuple[int, float, av.VideoFrame] | None:
            nonlocal cur_pts_s, cur_fidx, eof_reached
            if eof_reached:
                return None
            try:
                frame = next(decode_iter)
            except StopIteration:
                eof_reached = True
                return None
            if frame.pts is not None:
                pts_s = max(0.0, float(frame.pts) * time_base - start_pts_offset)
                fidx = int(round(pts_s * fps))
                if fidx <= cur_fidx and cur_fidx >= 0:
                    fidx = cur_fidx + 1
            else:
                fidx = cur_fidx + 1
                pts_s = fidx / fps
            cur_fidx = fidx
            cur_pts_s = pts_s
            return fidx, pts_s, frame

        def _seek_to_frame(target_fidx: int) -> None:
            nonlocal decode_iter, cur_pts_s, cur_fidx, eof_reached
            # Seek directly to `w_lo / fps + 0.20 / fps` so exact keyframe boundaries (e.g. fidx=30, 60)
            # snap to that keyframe instead of rounding backward into the prior 0.50s GOP!
            target_s = max(0.0, (target_fidx + 0.20) / fps)
            seek_pts = int(round((target_s + start_pts_offset) / max(time_base, 1e-9)))
            container.seek(max(0, seek_pts), stream=stream, backward=True, any_frame=False)
            decode_iter = container.decode(stream)
            cur_fidx = -1
            cur_pts_s = -1.0
            eof_reached = False
            recent_ring.clear()

        for tr, (w_lo, w_hi) in zip(triggers, windows):
            w_lo_s = w_lo / fps
            # Skip intermediate non-window HEVC GOPs whenever >= seek_gap_s (>= 22 frames) ahead
            should_seek = (
                (cur_pts_s < 0.0 and w_lo >= min_skip_frames)
                or (
                    cur_pts_s >= 0.0
                    and (w_lo - cur_fidx) >= min_skip_frames
                    and (w_lo_s - cur_pts_s) >= seek_gap_s
                )
            )
            if should_seek:
                _seek_to_frame(w_lo)

            last_decoded: tuple[int, float, av.VideoFrame] | None = None
            while not eof_reached and cur_fidx < w_hi:
                step_item = _advance_one()
                if step_item is None:
                    break
                fidx, pts_s, av_f = step_item
                last_decoded = step_item
                # Strictly evaluate luma + Laplacian ONLY when `fidx` lies inside an active [w_lo, w_hi] window!
                if 0 <= fidx <= max_w_hi and needed_bitmap[fidx]:
                    luma = _extract_luma_plane(av_f)
                    score = compute_roi_laplacian_sharpness(luma, crop_valid, eval_wh, y_bounds)
                    recent_ring.append((fidx, pts_s, score, av_f))

            in_win = [it for it in recent_ring if w_lo <= it[0] <= w_hi]
            if not in_win and last_decoded is not None:
                # Near video EOF where clip ended 1-2 frames before w_lo
                lf_idx, lf_pts, lf_av = last_decoded
                luma = _extract_luma_plane(lf_av)
                lf_score = compute_roi_laplacian_sharpness(luma, crop_valid, eval_wh, y_bounds)
                in_win = [(lf_idx, lf_pts, lf_score, lf_av)]
            elif not in_win and recent_ring:
                in_win = [min(recent_ring, key=lambda it: abs(it[0] - tr.target_frame_idx))]

            if not in_win:
                logger.warning(
                    "No decoded frame available for %s trigger #%d (fidx=%d, t=%.2fs)",
                    clip.clip_stem,
                    tr.trigger_index,
                    tr.target_frame_idx,
                    tr.t_trig_s,
                )
                continue

            best_fidx, best_pts_s, best_score, best_av = max(
                in_win,
                key=lambda it: (it[2], -abs(it[0] - tr.target_frame_idx)),
            )
            bgr_full = best_av.to_ndarray(format="bgr24")
            results.append(
                SharpCandidateFrame(
                    trigger=tr,
                    chosen_frame_idx=int(best_fidx),
                    pts_timestamp_s=round(float(best_pts_s), 4),
                    sharpness_score=round(float(best_score), 3),
                    frame_bgr=bgr_full,
                )
            )

    return results
