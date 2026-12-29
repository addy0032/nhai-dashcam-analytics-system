"""SAM 2.1 Ego-Vehicle Bonnet Segmenter & Cross-Clip Visual Memory (Module 1 / Pathway A).

Replaces brittle Sobel/CIE-Lab hood contour heuristics with Meta SAM 2.1
(`facebook/sam2.1-hiera-base-plus` in FP16 via HuggingFace `transformers`):
1. Flow-Shear Geometric Prompting (`segment_ego_hood_sam2`):
   - Uses the 960x540 DIS median optical-flow stack (`med_vy`, `med_mag`) strictly to locate the
     velocity shear where downward road flow drops to static bonnet pixels.
   - Hoodless clips (<8% non-OSD bottom static columns) skip full-hood prompting and only prompt
     SAM 2.1 on localized high-contrast non-asphalt bottom corners (preserving 0000016's blue
     corner hump while ignoring 0000028's gray raindrops and 0000025's moving-flow reflection).
   - Hooded clips prompt SAM 2.1 across 3 frames (>=2/3 majority vote) with an unclipped bounding
     box, 10-14 stratified positive points across dark & bright stripes, and 12-16 negative
     moving-asphalt points above the shear line.
2. Per-Session Cross-Clip Visual Memory (`propagate_ego_hood_sam2_video`):
   - Conditions `Sam2VideoModel` on 2 verified moving reference frames + their SAM 2.1 hood masks
     from the same `(stretch, date)` session to segment stationary/crawling clips (`0 KM/H`,
     `1 KM/H`, micro-clips) and harsh-glare outliers cleanly even across mid-shift pitch shifts.
"""

from __future__ import annotations

import gc
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from .video_io import VideoMetadata, probe_video, read_flow_pairs_with_full_first, read_frame_bursts_batch
from .vram_utils import configure_cuda_performance, get_device, trim_cuda_cache_if_high

logger = logging.getLogger(__name__)

DEFAULT_SAM2_MODEL_ID = "facebook/sam2.1-hiera-base-plus"


@dataclass
class Sam2EgoOutput:
    """Ego hood mask (WITHOUT OSD union) at native full resolution plus quality diagnostics."""

    hood_mask_full: np.ndarray  # (H, W) uint8 in {0, 1}, border-anchored opaque hood (excludes OSD)
    hood_mask_work: np.ndarray  # (work_h, work_w) uint8 in {0, 1}
    sam_iou: float
    method: str  # "sam2_flow_shear" | "sam2_corner_only" | "sam2_hoodless" | "sam2_video_memory"
    hood_col_frac: float
    area_ratio: float  # Hood-only area ratio (without OSD)


class Sam2EgoPool:
    """Lazy FP16 GPU residency pool for `Sam2Model` (~141 MB) and `Sam2VideoModel` (~250 MB)."""

    _lock = threading.Lock()
    _img_model_id: str | None = None
    _img_processor: Any = None
    _img_model: Any = None

    _vid_model_id: str | None = None
    _vid_processor: Any = None
    _vid_model: Any = None

    @classmethod
    def get_image_model(
        cls,
        model_id: str = DEFAULT_SAM2_MODEL_ID,
        preferred_device: str = "cuda",
    ) -> tuple[Any, Any, torch.device]:
        with cls._lock:
            device = get_device(preferred_device)
            if cls._img_model is not None and cls._img_model_id == model_id:
                return cls._img_processor, cls._img_model, device

            from transformers import Sam2Model, Sam2Processor

            configure_cuda_performance()
            dtype = torch.float16 if device.type == "cuda" else torch.float32
            logger.info("Loading SAM 2.1 Sam2Model (%s, %s)...", model_id, dtype)
            proc = Sam2Processor.from_pretrained(model_id)
            model = Sam2Model.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()
            cls._img_processor = proc
            cls._img_model = model
            cls._img_model_id = model_id
            return proc, model, device

    @classmethod
    def get_video_model(
        cls,
        model_id: str = DEFAULT_SAM2_MODEL_ID,
        preferred_device: str = "cuda",
    ) -> tuple[Any, Any, torch.device]:
        with cls._lock:
            device = get_device(preferred_device)
            if cls._vid_model is not None and cls._vid_model_id == model_id:
                return cls._vid_processor, cls._vid_model, device

            from transformers import Sam2VideoModel, Sam2VideoProcessor

            configure_cuda_performance()
            dtype = torch.float16 if device.type == "cuda" else torch.float32
            logger.info("Loading SAM 2.1 Sam2VideoModel (%s, %s)...", model_id, dtype)
            vproc = Sam2VideoProcessor.from_pretrained(model_id)
            vmodel = Sam2VideoModel.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()
            cls._vid_processor = vproc
            cls._vid_model = vmodel
            cls._vid_model_id = model_id
            return vproc, vmodel, device

    @classmethod
    def release_all(cls) -> None:
        with cls._lock:
            for m in (cls._img_model, cls._vid_model):
                if m is not None:
                    try:
                        m.to("cpu")
                    except Exception:
                        pass
            cls._img_model = None
            cls._img_processor = None
            cls._img_model_id = None
            cls._vid_model = None
            cls._vid_processor = None
            cls._vid_model_id = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Internal Helpers: Road Color Reference, Mask Cleanup & SAM 2.1 Decoding
# ---------------------------------------------------------------------------


def _compute_road_lab_non_asphalt(
    bgr_med_strip: np.ndarray,
    med_vy: np.ndarray,
    y0_hood: int,
    w_scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(is_non_asphalt_full, L_full, chroma_diff_full)` at `(work_h, work_w)` using CIE Lab moving-asphalt ref."""
    work_h, work_w = med_vy.shape[:2]
    lab_s = cv2.cvtColor(bgr_med_strip, cv2.COLOR_BGR2Lab).astype(np.float32)
    L_s, a_s, b_s = lab_s[:, :, 0], lab_s[:, :, 1], lab_s[:, :, 2]

    ry1_s = 0
    ry2_s = max(8, int(0.84 * work_h) - y0_hood)
    rx1, rx2 = int(0.28 * work_w), int(0.72 * work_w)
    road_ref = med_vy[y0_hood + ry1_s : y0_hood + ry2_s, rx1:rx2] > (1.15 * w_scale)
    if int(np.count_nonzero(road_ref)) < 150:
        ry1_s = max(0, int(0.76 * work_h) - y0_hood)
        ry2_s = max(ry1_s + 8, int(0.91 * work_h) - y0_hood)
        road_ref = med_vy[y0_hood + ry1_s : y0_hood + ry2_s, rx1:rx2] > (0.35 * w_scale)

    if int(np.count_nonzero(road_ref)) >= 30:
        L_rd = float(np.median(L_s[ry1_s:ry2_s, rx1:rx2][road_ref]))
        a_rd = float(np.median(a_s[ry1_s:ry2_s, rx1:rx2][road_ref]))
        b_rd = float(np.median(b_s[ry1_s:ry2_s, rx1:rx2][road_ref]))
    else:
        L_rd = float(np.median(L_s[ry1_s:ry2_s, rx1:rx2]))
        a_rd = float(np.median(a_s[ry1_s:ry2_s, rx1:rx2]))
        b_rd = float(np.median(b_s[ry1_s:ry2_s, rx1:rx2]))

    chroma_diff = np.hypot(a_s - a_rd, b_s - b_rd)
    dL = L_s - L_rd
    non_asphalt_s = (chroma_diff >= 10.5) | (dL >= 24.0) | (L_s < min(55.0, L_rd - 28.0))

    non_asphalt_full = np.zeros((work_h, work_w), dtype=bool)
    non_asphalt_full[y0_hood:, :] = non_asphalt_s
    L_full = np.zeros((work_h, work_w), dtype=np.float32)
    L_full[y0_hood:, :] = L_s
    chroma_full = np.zeros((work_h, work_w), dtype=np.float32)
    chroma_full[y0_hood:, :] = chroma_diff
    return non_asphalt_full, L_full, chroma_full


def _shave_hood_peninsula_spikes(
    mask_u8: np.ndarray,
    border_band_px: int,
    min_area_px: int,
) -> np.ndarray:
    """Amputate narrow upward lane-line / kerb peninsula fingers while preserving curved hood domes.

    Pads below the bottom image border via `BORDER_REPLICATE` before opening with a wide horizontal
    ellipse (`~31x17` at `960w`, `~83x45` at `2K`) so outer left/right curved fender corners tapering
    into `y = H - 1` stay 100% intact while upward diagonal road fingers (`~12-22 px` wide) vanish.
    """
    H, W = mask_u8.shape[:2]
    m = (mask_u8 > 0).astype(np.uint8)
    if not np.any(m):
        return m

    w_scale = W / 960.0
    kw = max(9, int(round(31 * w_scale)) | 1)
    kh = max(5, int(round(17 * w_scale)) | 1)
    padded = cv2.copyMakeBorder(m, 0, kh, 0, 0, cv2.BORDER_REPLICATE)
    k_wide = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kw, kh))
    opened = cv2.morphologyEx(padded, cv2.MORPH_OPEN, k_wide)[:H, :]

    # Keep strictly bottom-border-connected components after wide opening
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    out = np.zeros((H, W), dtype=np.uint8)
    for cid in range(1, n_lbl):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        y = int(stats[cid, cv2.CC_STAT_TOP])
        h = int(stats[cid, cv2.CC_STAT_HEIGHT])
        if area >= min_area_px and (y + h) >= (H - border_band_px):
            out[labels == cid] = 1

    if not np.any(out):
        return out

    # Shave any remaining steep narrow upward spike (`|dy_top/dx| > 1.1` over `< 0.045 * W` width)
    col_has = np.any(out > 0, axis=0)
    xs_valid = np.flatnonzero(col_has)
    if xs_valid.size >= 24:
        y_top = np.where(col_has, np.argmax(out > 0, axis=0), H).astype(np.float32)
        yv = y_top[xs_valid]
        win_d = max(15, int(round(0.09 * W)) | 1)
        if yv.size >= win_d:
            pad_d = win_d // 2
            yp = np.pad(yv, pad_d, mode="edge")
            yd_sub = np.array([np.median(yp[i : i + win_d]) for i in range(yv.size)], dtype=np.float32)
            y_dome = np.interp(np.arange(W), xs_valid, yd_sub)

            min_spike_h = max(3.0, 0.006 * H)
            max_spike_w = max(6, int(round(0.045 * W)))
            protrude = col_has & ((y_dome - y_top) >= min_spike_h)
            x = 0
            shaved_any = False
            while x < W:
                if not protrude[x]:
                    x += 1
                    continue
                xa = x
                while x < W and protrude[x]:
                    x += 1
                xb = x - 1
                run_w = xb - xa + 1
                if run_w <= max_spike_w:
                    yl_flank = float(y_top[max(0, xa - 2)]) if col_has[max(0, xa - 2)] else float(y_dome[xa])
                    yr_flank = float(y_top[min(W - 1, xb + 2)]) if col_has[min(W - 1, xb + 2)] else float(y_dome[xb])
                    peak_y = float(np.min(y_top[xa : xb + 1]))
                    slope = max(yl_flank - peak_y, yr_flank - peak_y) / max(1.0, 0.5 * run_w)
                    if slope > 1.05 or run_w <= max(4, int(round(0.028 * W))):
                        for xi in range(xa, xb + 1):
                            yc = int(np.clip(round(float(y_dome[xi])), 0, H))
                            out[:yc, xi] = 0
                        shaved_any = True
            if shaved_any:
                out = cv2.morphologyEx(
                    out, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                )
    return out


def enforce_hoodless_session_mask_guard(hood_no_osd: np.ndarray) -> np.ndarray:
    """Block left/center carriageway bleed on hoodless/corner-only sessions (`med_hood_area < 0.025`).

    Forbids any non-OSD `ego_vehicle_mask` pixels above `y = 0.945 * H` in `x < 0.72 * W`,
    restricting corner cowls strictly to `x >= 0.72 * W, y >= 0.92 * H` anchored to the bottom border.
    """
    H, W = hood_no_osd.shape[:2]
    out = (hood_no_osd > 0).astype(np.uint8)
    if not np.any(out):
        return out
    x_cut = int(round(0.72 * W))
    y_corner_top = int(round(0.92 * H))
    out[:, :x_cut] = 0
    out[:y_corner_top, :] = 0
    if not np.any(out):
        return out

    border_px = max(3, int(round(0.03 * H)))
    min_area = max(16, int(round(20 * ((W / 960.0) ** 2))))
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(out, connectivity=8)
    clean = np.zeros((H, W), dtype=np.uint8)
    for cid in range(1, n_lbl):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        y = int(stats[cid, cv2.CC_STAT_TOP])
        h = int(stats[cid, cv2.CC_STAT_HEIGHT])
        if area >= min_area and (y + h) >= (H - border_px):
            clean[labels == cid] = 1
    return clean


def _clean_bottom_anchored_hood_mask(
    raw_mask: np.ndarray,
    max_top_y: int,
    border_band_px: int,
    min_area_px: int,
    fill_holes: bool = True,
    shave_spikes: bool = True,
) -> np.ndarray:
    """Keep strictly bottom-border-touching hood components, clamp top bound, fill holes, and shave fingers."""
    H, W = raw_mask.shape[:2]
    m = (raw_mask > 0).astype(np.uint8)
    m[: max(0, max_top_y), :] = 0
    if not np.any(m):
        return np.zeros((H, W), dtype=np.uint8)

    # Keep only components anchored to the bottom border band
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = np.zeros((H, W), dtype=np.uint8)
    for cid in range(1, n_lbl):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < min_area_px:
            continue
        y = int(stats[cid, cv2.CC_STAT_TOP])
        h = int(stats[cid, cv2.CC_STAT_HEIGHT])
        if (y + h) >= (H - border_band_px):
            out[labels == cid] = 1

    if not np.any(out):
        return out

    if fill_holes:
        # Fill internal holes (e.g., NHAI logo text or OSD glyph cutouts inside an opaque hood)
        inv = (out == 0).astype(np.uint8)
        n_inv, inv_lbl, _, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
        # Background is any component touching top row (y=0) or left/right upper borders
        bg_ids = set(np.unique(inv_lbl[0, :]).tolist())
        bg_ids.update(np.unique(inv_lbl[: max(1, H - border_band_px), 0]).tolist())
        bg_ids.update(np.unique(inv_lbl[: max(1, H - border_band_px), W - 1]).tolist())
        bg_ids.discard(0)
        for cid in range(1, n_inv):
            if cid not in bg_ids:
                out[inv_lbl == cid] = 1

    if shave_spikes:
        out = _shave_hood_peninsula_spikes(out, border_band_px=border_band_px, min_area_px=min_area_px)
    else:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        out = cv2.morphologyEx(out, cv2.MORPH_OPEN, k)
    out[: max(0, max_top_y), :] = 0
    return out


def _run_sam2_on_work_frames(
    frames_work_bgr: list[np.ndarray],
    box_xyxy: list[float],
    pos_pts: list[list[float]],
    neg_pts: list[list[float]],
    max_top_y: int,
    moving_road_veto: np.ndarray | None = None,
    model_id: str = DEFAULT_SAM2_MODEL_ID,
    preferred_device: str = "cuda",
) -> tuple[np.ndarray, float]:
    """Run SAM 2.1 on up to 3 work-scale frames and return `(majority_mask_u8, mean_iou)`."""
    proc, model, device = Sam2EgoPool.get_image_model(model_id=model_id, preferred_device=preferred_device)
    work_h, work_w = frames_work_bgr[0].shape[:2]
    all_pts = pos_pts + neg_pts
    all_lbls = [1] * len(pos_pts) + [0] * len(neg_pts)

    selected_masks: list[np.ndarray] = []
    selected_ious: list[float] = []

    use_amp = device.type == "cuda"
    with torch.inference_mode():
        for frame_bgr in frames_work_bgr:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            inputs = proc(
                images=rgb,
                input_boxes=[[box_xyxy]],
                input_points=[[all_pts]],
                input_labels=[[all_lbls]],
                return_tensors="pt",
            ).to(device)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = model(**inputs, multimask_output=True)
            else:
                out = model(**inputs, multimask_output=True)

            # masks_t shape: (1, 3, work_h, work_w)
            masks_t = proc.post_process_masks(out.pred_masks.cpu(), inputs["original_sizes"], binarize=True)[0]
            masks_np = masks_t[0].numpy().astype(np.uint8)  # (3, H, W)
            ious_np = out.iou_scores[0, 0].detach().float().cpu().numpy()  # (3,)

            # Score all 3 SAM granularity candidates: prefer high IoU, full coverage of positive points,
            # zero sky/road leakage above max_top_y, and low overlap with confirmed moving road pixels.
            best_idx = 0
            best_score = -1e9
            for k in range(masks_np.shape[0]):
                mk = masks_np[k] > 0
                area = int(np.count_nonzero(mk))
                if area < 20:
                    continue
                above_leak = int(np.count_nonzero(mk[: max(0, max_top_y), :])) / float(max(area, 1))
                neg_hits = sum(1 for nx, ny in neg_pts if mk[int(np.clip(round(ny), 0, work_h - 1)), int(np.clip(round(nx), 0, work_w - 1))])
                pos_hits = sum(1 for px, py in pos_pts if mk[int(np.clip(round(py), 0, work_h - 1)), int(np.clip(round(px), 0, work_w - 1))])
                pos_cov = pos_hits / float(max(1, len(pos_pts)))
                neg_frac = neg_hits / float(max(1, len(neg_pts)))
                road_bleed = (
                    float(np.count_nonzero(mk & moving_road_veto)) / float(max(area, 1))
                    if moving_road_veto is not None
                    else 0.0
                )
                score = (
                    float(ious_np[k])
                    + 0.45 * pos_cov
                    - 1.80 * above_leak
                    - 1.50 * neg_frac
                    - 1.20 * road_bleed
                )
                if score > best_score:
                    best_score = score
                    best_idx = k

            selected_masks.append(masks_np[best_idx])
            selected_ious.append(float(ious_np[best_idx]))

    trim_cuda_cache_if_high()
    if not selected_masks:
        return np.zeros((work_h, work_w), dtype=np.uint8), 0.0

    vote_thresh = max(1, (len(selected_masks) + 1) // 2)  # 2/3 majority for 3 frames, 1/1 for 1 frame
    votes = np.sum(np.stack(selected_masks, axis=0), axis=0)
    maj = (votes >= vote_thresh).astype(np.uint8)
    return maj, float(np.mean(selected_ious))


# ---------------------------------------------------------------------------
# Public API 1: Flow-Shear Geometric Prompting with SAM 2.1
# ---------------------------------------------------------------------------


def segment_ego_hood_sam2(
    frames_work_bgr: list[np.ndarray],
    med_vy: np.ndarray,
    med_mag: np.ndarray,
    bgr_med_strip: np.ndarray,
    osd_work_mask: np.ndarray,
    orig_wh: tuple[int, int],
    temporal_std: np.ndarray | None = None,
    y0_hood: int | None = None,
    max_bottom_fraction: float = 0.30,
    model_id: str = DEFAULT_SAM2_MODEL_ID,
    preferred_device: str = "cuda",
) -> Sam2EgoOutput:
    """Segment the opaque RPV bonnet at native `(orig_w, orig_h)` using DIS flow-shear + SAM 2.1.

    Returns a hood-only binary mask (WITHOUT OSD boxes unioned; caller unions OSD + dark A-pillars).
    """
    orig_w, orig_h = int(orig_wh[0]), int(orig_wh[1])
    work_h, work_w = med_vy.shape[:2]
    w_scale = work_w / 960.0
    if y0_hood is None:
        y0_hood = int(0.72 * work_h)
    max_bot_y = int(round((1.0 - max_bottom_fraction) * work_h))
    border_px_y = max(3, int(round(0.03 * work_h)))

    non_asphalt, L_map, chroma_map = _compute_road_lab_non_asphalt(bgr_med_strip, med_vy, y0_hood, w_scale)

    # Adaptive moving-road vertical velocity threshold (supports 20 km/h slow clips AND 80 km/h expressways)
    road_band_vy = med_vy[int(0.72 * work_h) : int(0.86 * work_h), int(0.25 * work_w) : int(0.75 * work_w)]
    p75_vy = float(np.percentile(road_band_vy, 75)) if road_band_vy.size else 2.0 * w_scale
    mov_vy_thresh = float(np.clip(min(1.25 * w_scale, max(0.55 * w_scale, 0.45 * p75_vy)), 0.45 * w_scale, 1.35 * w_scale))

    is_static_flow = (np.abs(med_vy) < 0.55 * w_scale) & (med_mag < 2.20 * w_scale) & (~osd_work_mask)
    # Require static hood pixels to be genuinely non-asphalt (colored paint, bright white hood, or dark cowl)
    # so blurry raindrops over smooth gray overcast asphalt (0000028) never masquerade as a vehicle bonnet!
    is_opaque_appearance = non_asphalt
    is_static = is_static_flow & is_opaque_appearance
    is_moving_road = (med_vy > mov_vy_thresh) & (~osd_work_mask) & (~is_static)

    # Locate bottom-left OSD span (if present) so non-OSD columns determine hood presence cleanly
    osd_ys, osd_xs = np.nonzero(osd_work_mask & (np.arange(work_h)[:, None] >= int(0.85 * work_h)))
    has_bot_osd = osd_xs.size > 0
    osd_col_end = int(np.max(osd_xs)) + 1 if has_bot_osd else 0
    osd_top_y = int(np.min(osd_ys)) if has_bot_osd else work_h

    # Step 1: Bottom-up flow-shear walk on non-OSD columns to detect hood height profile
    non_osd_cols = [x for x in range(work_w) if not (has_bot_osd and x < osd_col_end)]
    if len(non_osd_cols) < 20:
        non_osd_cols = list(range(work_w))

    col_shear_y = np.full(work_w, work_h - 1, dtype=np.int32)
    col_has_hood = np.zeros(work_w, dtype=bool)
    min_hood_h = max(8, int(round(0.018 * work_h)))

    for x in non_osd_cols:
        if not np.any(is_static[work_h - max(4, int(round(0.012 * work_h))) :, x]):
            continue
        top_y = work_h - 1
        gap = 0
        for y in range(work_h - 1, max_bot_y - 1, -1):
            if is_static_flow[y, x] and (is_opaque_appearance[y, x] or not is_moving_road[y, x]):
                if is_opaque_appearance[y, x]:
                    top_y = y
                    gap = 0
                else:
                    gap += 1
                    if gap > max(5, int(round(0.010 * work_h))):
                        break
            else:
                if is_moving_road[y, x]:
                    break
                gap += 1
                if gap > max(4, int(round(0.008 * work_h))):
                    break
        col_h = (work_h - 1) - top_y
        if col_h >= min_hood_h:
            # Verify >= 30% of the static column is genuinely non-asphalt / matte opaque
            if float(np.mean(is_opaque_appearance[top_y:work_h, x])) >= 0.30:
                col_shear_y[x] = top_y
                col_has_hood[x] = True

    hood_col_frac = float(np.count_nonzero(col_has_hood[non_osd_cols])) / float(max(1, len(non_osd_cols)))
    center_cols = [x for x in non_osd_cols if int(0.45 * work_w) <= x < int(0.72 * work_w)]
    center_hood_frac = (
        float(np.count_nonzero(col_has_hood[center_cols])) / float(len(center_cols))
        if len(center_cols) >= 12
        else hood_col_frac
    )

    # ------------------------------------------------------------------
    # Branch A: Hoodless / Corner-Only Clip (e.g. 0000016 Badarpur, 0000026/0000028 Ramban-Banihal)
    # ------------------------------------------------------------------
    if hood_col_frac < 0.08 or (hood_col_frac < 0.22 and center_hood_frac < 0.12):
        bot8_y = int(round(0.92 * work_h))
        bot4_y = int(round(0.96 * work_h))
        x_corner_min = int(round(0.72 * work_w))
        corner_seed = np.zeros((work_h, work_w), dtype=np.uint8)
        corner_seed[bot8_y:, x_corner_min:] = (
            (np.abs(med_vy[bot8_y:, x_corner_min:]) < 0.85 * w_scale)
            & (med_mag[bot8_y:, x_corner_min:] < 2.50 * w_scale)
            & non_asphalt[bot8_y:, x_corner_min:]
            & (~osd_work_mask[bot8_y:, x_corner_min:])
        ).astype(np.uint8)
        # Also catch thin (<10px) bottom-4% saturated painted hood slivers (e.g. 0000016 blue corner hump)
        # where DIS block flow smears road motion into the bottom 6 pixels, while gray raindrops have chroma < 10
        sat_corner = (chroma_map[bot4_y:, x_corner_min:] >= 16.0) & (~osd_work_mask[bot4_y:, x_corner_min:])
        if temporal_std is not None:
            sat_corner &= temporal_std[bot4_y:, x_corner_min:] < 38.0
        corner_seed[bot4_y:, x_corner_min:] |= sat_corner.astype(np.uint8)
        corner_seed = cv2.morphologyEx(
            corner_seed, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 5))
        )
        n_cl, c_lbl, c_st, _ = cv2.connectedComponentsWithStats(corner_seed, connectivity=8)
        valid_corners: list[tuple[int, int, int, int, int]] = []
        min_corner_area = max(18, int(round(20 * (w_scale ** 2))))
        for cid in range(1, n_cl):
            area = int(c_st[cid, cv2.CC_STAT_AREA])
            x, y, w, h = (
                int(c_st[cid, cv2.CC_STAT_LEFT]),
                int(c_st[cid, cv2.CC_STAT_TOP]),
                int(c_st[cid, cv2.CC_STAT_WIDTH]),
                int(c_st[cid, cv2.CC_STAT_HEIGHT]),
            )
            if area >= min_corner_area and (y + h) >= (work_h - border_px_y):
                valid_corners.append((area, x, y, x + w, y + h))

        if not valid_corners:
            empty_w = np.zeros((work_h, work_w), dtype=np.uint8)
            empty_f = np.zeros((orig_h, orig_w), dtype=np.uint8)
            return Sam2EgoOutput(
                hood_mask_full=empty_f,
                hood_mask_work=empty_w,
                sam_iou=1.0,
                method="sam2_hoodless",
                hood_col_frac=round(hood_col_frac, 4),
                area_ratio=0.0,
            )

        # Prompt SAM 2.1 tightly on the localized high-contrast non-asphalt bottom corner(s)
        valid_corners.sort(key=lambda t: -t[0])
        _, cx1, cy1, cx2, cy2 = valid_corners[0]
        bx1 = float(max(0, cx1 - 14))
        by1 = float(max(int(0.88 * work_h), cy1 - 12))
        bx2 = float(min(work_w - 1, cx2 + 14))
        by2 = float(work_h - 1)

        ys_p, xs_p = np.nonzero(corner_seed[cy1:cy2, cx1:cx2] > 0)
        pos_pts: list[list[float]] = []
        if xs_p.size >= 3:
            idxs = np.linspace(0, xs_p.size - 1, min(4, xs_p.size), dtype=int)
            for idx in idxs:
                pos_pts.append([float(cx1 + xs_p[idx]), float(cy1 + ys_p[idx])])
        else:
            pos_pts.append([0.5 * (cx1 + cx2), 0.5 * (cy1 + cy2)])

        neg_pts: list[list[float]] = []
        for nx_f in np.linspace(max(4.0, bx1 - 30.0), min(work_w - 5.0, bx2 + 30.0), 6):
            ny_c = max(int(0.75 * work_h), int(by1) - 18)
            neg_pts.append([float(nx_f), float(ny_c)])
        if bx1 > 40:
            neg_pts.append([float(bx1 - 24.0), float(work_h - 12)])

        sam_frames = _select_3_frames(frames_work_bgr)
        maj_mask, mean_iou = _run_sam2_on_work_frames(
            sam_frames,
            box_xyxy=[bx1, by1, bx2, by2],
            pos_pts=pos_pts,
            neg_pts=neg_pts,
            max_top_y=int(0.88 * work_h),
            moving_road_veto=is_moving_road,
            model_id=model_id,
            preferred_device=preferred_device,
        )
        # Restrict corner mask strictly to x >= 0.72 * W, y >= 0.92 * H
        clean_w = _clean_bottom_anchored_hood_mask(
            maj_mask,
            max_top_y=int(0.92 * work_h),
            border_band_px=border_px_y,
            min_area_px=min_corner_area,
            shave_spikes=False,
        )
        clean_w = enforce_hoodless_session_mask_guard(clean_w)
        # Reject runaway masks that flood across > 2.5x the corner width
        if int(np.count_nonzero(clean_w)) > max(1200, int(4.5 * valid_corners[0][0])):
            clean_w = _clean_bottom_anchored_hood_mask(
                corner_seed,
                max_top_y=int(0.92 * work_h),
                border_band_px=border_px_y,
                min_area_px=min_corner_area,
                shave_spikes=False,
            )
            clean_w = enforce_hoodless_session_mask_guard(clean_w)
        clean_f = (cv2.resize(clean_w, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR) > 0).astype(np.uint8)
        return Sam2EgoOutput(
            hood_mask_full=clean_f,
            hood_mask_work=clean_w,
            sam_iou=round(mean_iou, 4),
            method="sam2_corner_only",
            hood_col_frac=round(hood_col_frac, 4),
            area_ratio=round(float(np.mean(clean_w > 0)), 5),
        )

    # ------------------------------------------------------------------
    # Branch B: Hooded Clip — Unclipped Box + Stratified Dark/Bright Positives + Moving-Road Negatives
    # ------------------------------------------------------------------
    # Also scan immediately ABOVE bottom-left OSD bar for tilted +3.8 deg roll left hood noses (0000006/0000008/0000048)
    non_osd_valid_ys = col_shear_y[non_osd_cols][col_has_hood[non_osd_cols]]
    y_non_osd_p10 = int(round(float(np.percentile(non_osd_valid_ys, 10)))) if non_osd_valid_ys.size else int(0.90 * work_h)
    y_above_osd_ceil = max(max_bot_y, y_non_osd_p10 - int(round(0.085 * work_h)))

    if has_bot_osd and osd_top_y > y_above_osd_ceil + 2:
        for x in range(0, min(work_w, osd_col_end)):
            # Trace upward above OSD whenever static non-asphalt hood pixels sit directly atop OSD
            above_band = (
                (np.abs(med_vy[max(0, osd_top_y - 6) : osd_top_y, x]) < 0.65 * w_scale)
                & (med_mag[max(0, osd_top_y - 6) : osd_top_y, x] < 2.35 * w_scale)
                & non_asphalt[max(0, osd_top_y - 6) : osd_top_y, x]
            )
            if not np.any(above_band):
                continue
            top_y = osd_top_y
            gap = 0
            for y in range(osd_top_y - 1, y_above_osd_ceil - 1, -1):
                if (np.abs(med_vy[y, x]) < 0.65 * w_scale) and (med_mag[y, x] < 2.35 * w_scale) and non_asphalt[y, x]:
                    top_y = y
                    gap = 0
                else:
                    if is_moving_road[y, x]:
                        break
                    gap += 1
                    if gap > 3:
                        break
            if (osd_top_y - top_y) >= 3:
                col_shear_y[x] = top_y
                col_has_hood[x] = True

    hood_xs = np.flatnonzero(col_has_hood)
    if hood_xs.size < 10:
        empty_w = np.zeros((work_h, work_w), dtype=np.uint8)
        empty_f = np.zeros((orig_h, orig_w), dtype=np.uint8)
        return Sam2EgoOutput(empty_f, empty_w, 0.0, "sam2_hoodless", round(hood_col_frac, 4), 0.0)

    # Smooth median shear envelope across detected hood columns
    hood_y_vals = col_shear_y[hood_xs].astype(np.float32)
    win_m = max(7, int(round(15 * w_scale)) | 1)
    if hood_y_vals.size >= win_m:
        pad = win_m // 2
        yp = np.pad(hood_y_vals, pad, mode="edge")
        hood_y_smooth = np.array([np.median(yp[i : i + win_m]) for i in range(hood_y_vals.size)], dtype=np.float32)
    else:
        hood_y_smooth = hood_y_vals

    x_min_h = int(hood_xs[0])
    x_max_h = int(hood_xs[-1])
    # If hood spans right side across to OSD edge, allow unclipped left box extension so SAM captures
    # the entire hood under/above OSD (e.g. 0000006/0000048/0000025)!
    if has_bot_osd and x_min_h <= osd_col_end + int(0.06 * work_w):
        bx1 = 0.0
    else:
        bx1 = float(max(0, x_min_h - int(round(0.05 * work_w))))
    bx2 = float(min(work_w - 1, x_max_h + int(round(0.05 * work_w))))
    if x_max_h >= int(0.88 * work_w):
        bx2 = float(work_w - 1)
    y_top_p05 = int(round(float(np.percentile(hood_y_smooth, 5))))
    # Unclipped top box margin allows tilted roll hood corners without cutting them off
    by1 = float(max(max_bot_y, y_top_p05 - int(round(0.045 * work_h))))
    by2 = float(work_h - 1)

    # Stratified positive points (6-8 pts total -> optimal SAM 2.1 IoU distribution, covering dark & bright stripes)
    pos_pts_out: list[list[float]] = []
    n_pos_bins = 6
    bin_edges = np.linspace(0, hood_xs.size - 1, n_pos_bins + 1, dtype=int)
    for b in range(n_pos_bins):
        sub_idx = hood_xs[bin_edges[b] : bin_edges[b + 1] + 1]
        if sub_idx.size == 0:
            continue
        mid_x = int(sub_idx[sub_idx.size // 2])
        y_sh = int(round(float(hood_y_smooth[bin_edges[b] + (bin_edges[b + 1] - bin_edges[b]) // 2])))
        y_lo = min(work_h - 2, y_sh + max(3, int(round(0.006 * work_h))))
        y_hi = (osd_top_y - 2) if (has_bot_osd and mid_x < osd_col_end and y_sh < osd_top_y - 3) else (work_h - 3)
        if y_hi <= y_lo:
            continue
        col_ok = np.flatnonzero(is_static_flow[y_lo : y_hi + 1, mid_x] & non_asphalt[y_lo : y_hi + 1, mid_x])
        if col_ok.size > 0:
            py = int(y_lo + col_ok[int(0.45 * (col_ok.size - 1))])
            pos_pts_out.append([float(mid_x), float(py)])

    # Add up to 2 extra contrast-balanced positive points (1 dark stripe + 1 bright stripe) from static hood interior
    static_hood_interior = np.zeros((work_h, work_w), dtype=bool)
    for xi, ys_f in zip(hood_xs.tolist(), hood_y_smooth.tolist()):
        yl = min(work_h - 2, int(round(ys_f)) + 4)
        yh = (osd_top_y - 2) if (has_bot_osd and xi < osd_col_end) else (work_h - 3)
        if yh > yl:
            static_hood_interior[yl:yh, xi] = is_static_flow[yl:yh, xi] & non_asphalt[yl:yh, xi]
    iy, ix = np.nonzero(static_hood_interior)
    if ix.size >= 40:
        Ls = L_map[iy, ix]
        p20, p80 = float(np.percentile(Ls, 20)), float(np.percentile(Ls, 80))
        if (p80 - p20) >= 20.0:
            for mask_band in (Ls <= p20 + 4.0, Ls >= p80 - 4.0):
                b_idx = np.flatnonzero(mask_band)
                if b_idx.size >= 1:
                    order_x = b_idx[np.argsort(ix[b_idx])]
                    pick = order_x[order_x.size // 2]
                    pt = [float(ix[pick]), float(iy[pick])]
                    if all(abs(pt[0] - q[0]) + abs(pt[1] - q[1]) > 24.0 for q in pos_pts_out):
                        pos_pts_out.append(pt)

    if len(pos_pts_out) < 2:
        pos_pts_out.append([0.5 * (bx1 + bx2), min(float(work_h - 6), 0.5 * (by1 + by2))])

    # Stratified negative points (6-8 pts) STRICTLY on confirmed moving road asphalt ABOVE the shear line
    neg_pts_out: list[list[float]] = []
    shear_interp = np.interp(np.arange(work_w), hood_xs, hood_y_smooth)
    neg_xs = np.linspace(int(0.08 * work_w), int(0.92 * work_w), 7, dtype=int)
    for nx in neg_xs.tolist():
        y_ref = int(round(float(shear_interp[nx])))
        if has_bot_osd and nx < osd_col_end and not col_has_hood[nx]:
            y_ref = min(y_ref, osd_top_y)
        y_hi_n = max(int(0.55 * work_h), y_ref - max(18, int(round(0.035 * work_h))))
        y_lo_n = max(int(0.46 * work_h), y_hi_n - int(round(0.14 * work_h)))
        mov_ys = np.flatnonzero(is_moving_road[y_lo_n:y_hi_n, nx] & (~non_asphalt[y_lo_n:y_hi_n, nx]))
        if mov_ys.size == 0:
            mov_ys = np.flatnonzero(is_moving_road[y_lo_n:y_hi_n, nx])
        if mov_ys.size > 0:
            ny = int(y_lo_n + mov_ys[max(0, mov_ys.size - 8)])
            neg_pts_out.append([float(nx), float(ny)])

    sam_frames = _select_3_frames(frames_work_bgr)
    max_allowed_top = max(max_bot_y, int(by1) - int(round(0.025 * work_h)))
    maj_mask, mean_iou = _run_sam2_on_work_frames(
        sam_frames,
        box_xyxy=[bx1, by1, bx2, by2],
        pos_pts=pos_pts_out[:8],
        neg_pts=neg_pts_out[:8],
        max_top_y=max_allowed_top,
        moving_road_veto=is_moving_road,
        model_id=model_id,
        preferred_device=preferred_device,
    )

    min_hood_area = max(120, int(round(200 * (w_scale ** 2))))
    clean_w = _clean_bottom_anchored_hood_mask(
        maj_mask,
        max_top_y=max_allowed_top,
        border_band_px=border_px_y,
        min_area_px=min_hood_area,
        fill_holes=True,
    )
    clean_f = (cv2.resize(clean_w, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR) > 0).astype(np.uint8)
    return Sam2EgoOutput(
        hood_mask_full=clean_f,
        hood_mask_work=clean_w,
        sam_iou=round(mean_iou, 4),
        method="sam2_flow_shear",
        hood_col_frac=round(hood_col_frac, 4),
        area_ratio=round(float(np.mean(clean_w > 0)), 5),
    )


def _select_3_frames(frames: list[np.ndarray]) -> list[np.ndarray]:
    n = len(frames)
    if n <= 3:
        return list(frames)
    idxs = [0, n // 2, n - 1]
    return [frames[i] for i in idxs]


# ---------------------------------------------------------------------------
# Public API 2: Per-Session `Sam2VideoModel` Cross-Clip Visual Memory
# ---------------------------------------------------------------------------


def propagate_ego_hood_sam2_video(
    ref_frames_work_bgr: list[np.ndarray],
    ref_masks_work: list[np.ndarray],
    target_frames_work_bgr: list[np.ndarray],
    orig_wh: tuple[int, int],
    max_bottom_fraction: float = 0.30,
    model_id: str = DEFAULT_SAM2_MODEL_ID,
    preferred_device: str = "cuda",
) -> Sam2EgoOutput:
    """Propagate 2 verified session reference hood masks onto parked/crawling/glare target clip frames."""
    orig_w, orig_h = int(orig_wh[0]), int(orig_wh[1])
    work_h, work_w = target_frames_work_bgr[0].shape[:2]
    max_bot_y = int(round((1.0 - max_bottom_fraction) * work_h))
    border_px_y = max(3, int(round(0.03 * work_h)))

    vproc, vmodel, device = Sam2EgoPool.get_video_model(model_id=model_id, preferred_device=preferred_device)
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    n_ref = len(ref_frames_work_bgr)
    tgt_sel = _select_3_frames(target_frames_work_bgr)
    video_rgb = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in (list(ref_frames_work_bgr) + tgt_sel)]

    sess = vproc.init_video_session(
        video=video_rgb,
        inference_device=device,
        dtype=dtype,
    )
    use_amp = device.type == "cuda"
    with torch.inference_mode():
        for r_idx in range(n_ref):
            rm = (ref_masks_work[r_idx] > 0).astype(np.uint8)
            if rm.shape[:2] != (work_h, work_w):
                rm = (cv2.resize(rm, (work_w, work_h), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)
            vproc.add_inputs_to_inference_session(
                inference_session=sess,
                frame_idx=r_idx,
                obj_ids=1,
                input_masks=rm,
                original_size=(work_h, work_w),
            )
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    vmodel(inference_session=sess, frame_idx=r_idx)
            else:
                vmodel(inference_session=sess, frame_idx=r_idx)

        target_masks: list[np.ndarray] = []
        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                for f_out in vmodel.propagate_in_video_iterator(sess, start_frame_idx=0):
                    if f_out.frame_idx >= n_ref:
                        pm = vproc.post_process_masks(
                            [f_out.pred_masks], original_sizes=[(work_h, work_w)], binarize=True
                        )[0]
                        target_masks.append(pm[0, 0].detach().cpu().numpy().astype(np.uint8))
        else:
            for f_out in vmodel.propagate_in_video_iterator(sess, start_frame_idx=0):
                if f_out.frame_idx >= n_ref:
                    pm = vproc.post_process_masks(
                        [f_out.pred_masks], original_sizes=[(work_h, work_w)], binarize=True
                    )[0]
                    target_masks.append(pm[0, 0].detach().cpu().numpy().astype(np.uint8))

    del sess
    trim_cuda_cache_if_high()

    if not target_masks:
        empty_w = np.zeros((work_h, work_w), dtype=np.uint8)
        empty_f = np.zeros((orig_h, orig_w), dtype=np.uint8)
        return Sam2EgoOutput(empty_f, empty_w, 0.0, "sam2_video_memory", 0.0, 0.0)

    vote_thresh = max(1, (len(target_masks) + 1) // 2)
    maj = (np.sum(np.stack(target_masks, axis=0), axis=0) >= vote_thresh).astype(np.uint8)
    w_scale = work_w / 960.0
    clean_w = _clean_bottom_anchored_hood_mask(
        maj,
        max_top_y=max_bot_y,
        border_band_px=border_px_y,
        min_area_px=max(80, int(round(120 * (w_scale ** 2)))),
        fill_holes=True,
    )
    clean_f = (cv2.resize(clean_w, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR) > 0).astype(np.uint8)
    return Sam2EgoOutput(
        hood_mask_full=clean_f,
        hood_mask_work=clean_w,
        sam_iou=0.90 if np.any(clean_w) else 0.0,
        method="sam2_video_memory",
        hood_col_frac=round(float(np.mean(np.any(clean_w > 0, axis=0))), 4),
        area_ratio=round(float(np.mean(clean_w > 0)), 5),
    )


# ---------------------------------------------------------------------------
# Fast Flow-Stack Helper for Standalone `refresh-ego-masks` (Zero OCR Re-Run!)
# ---------------------------------------------------------------------------


def _dis_pair_work(item: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    wb0, wg1 = item
    g0 = cv2.cvtColor(wb0, cv2.COLOR_BGR2GRAY)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setUseSpatialPropagation(True)
    flow = dis.calc(g0, wg1, None)
    vy = flow[:, :, 1].astype(np.float32)
    mag = np.hypot(flow[:, :, 0], vy).astype(np.float32)
    wh = g0.shape[0]
    lower_mag = float(np.percentile(mag[int(0.55 * wh) : int(0.88 * wh), :], 75))
    return wb0, mag, vy, lower_mag


def compute_fast_flow_stack_for_ego(
    video_path: Path | str,
    moving_intervals_s: list[tuple[float, float]],
    num_pairs: int = 20,
    work_width: int = 960,
    meta: VideoMetadata | None = None,
) -> dict[str, Any]:
    """Decode `num_pairs` keyframe-snapped pairs + 3 sample frames at `960w` for fast SAM 2.1 ego refresh."""
    vpath = Path(video_path)
    meta = meta or probe_video(vpath)
    work_w = min(work_width, meta.width)
    work_h = max(64, int(round(meta.height * (work_w / float(meta.width)))))
    w_scale = work_w / 960.0

    # Sample timestamps inside moving_intervals_s (or uniformly across clip if parked/short)
    clean_iv = [(max(0.2, float(a)), min(meta.duration_s - 0.4, float(b))) for a, b in moving_intervals_s if b - a > 0.25]
    if meta.duration_s < 1.5:
        bursts = read_frame_bursts_batch(vpath, [0.0], num_frames=1, resize_wh=(work_w, work_h), meta=meta)
        sample_work = [b[0] for _, b in bursts if b]
        rep_full = read_frame_bursts_batch(vpath, [0.0], num_frames=1, resize_wh=None, meta=meta)
        rep_bgr = rep_full[0][1][0] if (rep_full and rep_full[0][1]) else (
            cv2.resize(sample_work[0], (meta.width, meta.height)) if sample_work else np.zeros((meta.height, meta.width, 3), dtype=np.uint8)
        )
        return {
            "meta": meta,
            "work_wh": (work_w, work_h),
            "valid_pairs": 0,
            "sample_work_frames": sample_work,
            "rep_frame_bgr": rep_bgr,
            "med_vy": None,
            "med_mag": None,
            "bgr_med_strip": None,
            "dark_pillars_work": np.zeros((work_h, work_w), dtype=np.uint8),
        }

    if clean_iv:
        tot = sum(e - s for s, e in clean_iv)
        tgts = np.linspace(0.0, tot, max(4, num_pairs), endpoint=False) + tot / max(8, 2 * num_pairs)
        cand_ts: list[float] = []
        for tg in tgts:
            acc = 0.0
            for s, e in clean_iv:
                if acc + (e - s) >= tg:
                    cand_ts.append(float(s + (tg - acc)))
                    break
                acc += e - s
    else:
        t0 = min(0.3, meta.duration_s * 0.1)
        t1 = max(t0 + 0.1, meta.duration_s - 0.5)
        cand_ts = np.linspace(t0, t1, max(4, min(num_pairs, int(meta.duration_s * 1.5) + 2))).tolist()

    pairs = read_flow_pairs_with_full_first(vpath, cand_ts, work_wh=(work_w, work_h), meta=meta, snap_to_keyframe=True)
    if not pairs:
        bursts = read_frame_bursts_batch(vpath, cand_ts[:3], num_frames=1, resize_wh=None, meta=meta)
        full_fs = [b[0] for _, b in bursts if b]
        work_fs = [cv2.resize(f, (work_w, work_h), interpolation=cv2.INTER_AREA) for f in full_fs]
        return {
            "meta": meta,
            "work_wh": (work_w, work_h),
            "valid_pairs": 0,
            "sample_work_frames": work_fs,
            "rep_frame_bgr": full_fs[len(full_fs) // 2] if full_fs else np.zeros((meta.height, meta.width, 3), dtype=np.uint8),
            "med_vy": None,
            "med_mag": None,
            "bgr_med_strip": None,
            "dark_pillars_work": np.zeros((work_h, work_w), dtype=np.uint8),
        }

    rep_frame_bgr = pairs[len(pairs) // 2][1]
    all_work_frames = [p[2] for p in pairs]
    dis_inputs = [(p[2], p[3]) for p in pairs]
    n_workers = min(4, max(1, (os.cpu_count() or 4) // 4), len(dis_inputs))
    if n_workers > 1 and len(dis_inputs) >= 6:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            dis_outs = list(pool.map(_dis_pair_work, dis_inputs))
    else:
        dis_outs = [_dis_pair_work(it) for it in dis_inputs]

    valid_bgrs: list[np.ndarray] = []
    valid_mags: list[np.ndarray] = []
    valid_vys: list[np.ndarray] = []
    valid_grays: list[np.ndarray] = []
    for wb0, mag, vy, lower_mag in dis_outs:
        if lower_mag < 1.05 * w_scale:
            continue
        valid_bgrs.append(wb0)
        valid_mags.append(mag)
        valid_vys.append(vy)
        valid_grays.append(cv2.cvtColor(wb0, cv2.COLOR_BGR2GRAY))

    valid_pairs = len(valid_bgrs)
    dark_pillars = np.zeros((work_h, work_w), dtype=np.uint8)
    if valid_pairs >= 4:
        y0_hood = int(0.72 * work_h)
        m_stack = np.stack(valid_mags, axis=0)
        vy_stack = np.stack(valid_vys, axis=0)
        g_stack = np.stack(valid_grays, axis=0).astype(np.float32)
        med_mag = np.median(m_stack, axis=0)
        med_vy = np.median(vy_stack, axis=0)
        bgr_med_strip = np.median(np.stack([b[y0_hood:, :, :] for b in valid_bgrs], axis=0), axis=0).astype(np.uint8)

        # Preserve ONLY genuine full-height dark opaque windshield A-pillars (starting in upper
        # windshield y <= 0.25*work_h and spanning >= 0.40*work_h) or dark centered top mirror mounts —
        # NEVER lower-half dark untextured road asphalt (0000023 / 0000035) or top-corner pole shadows!
        static_thresh = 0.90 * w_scale
        raw_st = (np.mean(m_stack < static_thresh, axis=0) >= 0.78) & (np.mean(m_stack, axis=0) < 1.15 * static_thresh) & (np.std(g_stack, axis=0) < 18.0)
        g_mean = np.mean(g_stack, axis=0)
        st_u8 = cv2.morphologyEx(raw_st.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        n_l, lbl, st, _ = cv2.connectedComponentsWithStats(st_u8, connectivity=8)
        max_side_w = int(round(0.14 * work_w))
        max_top_y = int(round(0.12 * work_h))
        min_ph = max(48, int(round(0.40 * work_h)))
        for cid in range(1, n_l):
            if int(st[cid, cv2.CC_STAT_AREA]) < 120:
                continue
            x, y, w, h = int(st[cid, cv2.CC_STAT_LEFT]), int(st[cid, cv2.CC_STAT_TOP]), int(st[cid, cv2.CC_STAT_WIDTH]), int(st[cid, cv2.CC_STAT_HEIGHT])
            comp = lbl == cid
            if (
                (x <= 2 or x + w >= work_w - 2)
                and y <= int(round(0.25 * work_h))
                and w <= max_side_w
                and h >= min_ph
                and float(np.mean(g_mean[comp])) < 80.0
            ):
                dark_pillars[comp] = 1
            elif (
                y <= 2
                and (y + h) <= max_top_y
                and x >= int(round(0.30 * work_w))
                and (x + w) <= int(round(0.70 * work_w))
                and h >= int(round(0.035 * work_h))
                and float(np.mean(g_mean[comp])) < 75.0
            ):
                dark_pillars[comp] = 1

        return {
            "meta": meta,
            "work_wh": (work_w, work_h),
            "valid_pairs": valid_pairs,
            "sample_work_frames": _select_3_frames(valid_bgrs),
            "rep_frame_bgr": rep_frame_bgr,
            "med_vy": med_vy,
            "med_mag": med_mag,
            "bgr_med_strip": bgr_med_strip,
            "temporal_std": np.std(g_stack, axis=0),
            "dark_pillars_work": dark_pillars,
        }

    return {
        "meta": meta,
        "work_wh": (work_w, work_h),
        "valid_pairs": valid_pairs,
        "sample_work_frames": _select_3_frames(all_work_frames),
        "rep_frame_bgr": rep_frame_bgr,
        "med_vy": None,
        "med_mag": None,
        "bgr_med_strip": None,
        "temporal_std": None,
        "dark_pillars_work": dark_pillars,
    }
