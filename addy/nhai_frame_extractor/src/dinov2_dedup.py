"""In-Memory Batched FP16 `DINOv2-ViT-S/14` Rolling-Window Deduplicator + Road Edge-Entropy Guard.

1. Persistent FP16 GPU singleton (`facebook/dinov2-small`, < 0.4 GB VRAM, batched B=32).
2. Before embedding, downscales a scratch copy to `518x294` (exact 14-px ViT patch multiples),
   neutral-fills `ego_vehicle_mask` with the frame's unobstructed lower-road median BGR color, and
   crops `y >= max(0, v_vp - 0.12*H)` so static vehicle bonnets and uniform sky never inflate
   cosine similarity between distinct highway locations.
3. Computes `road_edge_entropy` (high-frequency Canny/Sobel gradient density + local contrast
   entropy strictly inside `[v_15m : v_bonnet]` outside `ego_vehicle_mask`).
4. Drops a candidate (`cos_sim > 0.945` against the last `K = 5` kept frames within `<= 40 m`)
   ONLY when `road_edge_entropy < p85_of_clip` AND driven gap since last kept frame stays `<= 24.0 m`.
"""

from __future__ import annotations

import gc
import logging
import threading
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import torch

from .sharp_decoder import SharpCandidateFrame, decode_coco_rle_mask

logger = logging.getLogger(__name__)

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class DeduplicatedFrameRecord:
    """Kept native-resolution frame + DINOv2 embedding + sharpness & entropy telemetry."""

    frame_id: str
    candidate: SharpCandidateFrame
    road_edge_entropy: float
    max_prev_cos_sim: float
    keep_reason: str  # "first_frame" | "distinct_scene" | "high_entropy_anomaly" | "max_gap_24m_guard"
    embedding_fp16: np.ndarray  # (384,) L2-normalized float16


class DinoV2DedupPool:
    """Thread-safe persistent FP16 GPU singleton for `facebook/dinov2-small` (~90 MB FP16 weights)."""

    _lock = threading.Lock()
    _model_id: str | None = None
    _model: Any = None
    _device: torch.device | None = None
    _mean_t: torch.Tensor | None = None
    _std_t: torch.Tensor | None = None

    @classmethod
    def get_model(
        cls,
        model_id: str = "facebook/dinov2-small",
        preferred_device: str = "cuda",
        use_fp16: bool = True,
    ) -> tuple[Any, torch.device, torch.Tensor, torch.Tensor]:
        with cls._lock:
            want_cuda = preferred_device.startswith("cuda") and torch.cuda.is_available()
            device = torch.device("cuda" if want_cuda else "cpu")
            if cls._model is not None and cls._model_id == model_id and cls._device == device:
                assert cls._mean_t is not None and cls._std_t is not None
                return cls._model, device, cls._mean_t, cls._std_t

            from transformers import AutoModel

            dtype = torch.float16 if (use_fp16 and device.type == "cuda") else torch.float32
            logger.info("Loading DINOv2 deduplicator (%s, dtype=%s, device=%s)...", model_id, dtype, device)
            model = AutoModel.from_pretrained(model_id, dtype=dtype).to(device).eval()

            mean_t = torch.tensor(_IMAGENET_MEAN, device=device, dtype=dtype).view(1, 3, 1, 1)
            std_t = torch.tensor(_IMAGENET_STD, device=device, dtype=dtype).view(1, 3, 1, 1)

            cls._model = model
            cls._model_id = model_id
            cls._device = device
            cls._mean_t = mean_t
            cls._std_t = std_t
            return model, device, mean_t, std_t

    @classmethod
    def release(cls) -> None:
        with cls._lock:
            if cls._model is not None:
                try:
                    cls._model.to("cpu")
                except Exception:
                    pass
            cls._model = None
            cls._model_id = None
            cls._mean_t = None
            cls._std_t = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def format_frame_id(clip_stem: str, frame_idx: int, cum_distance_m: float) -> str:
    """Canonical deterministic frame ID: `<clip_stem>__f<frame_idx:05d>__s<dist_m:05d>m`."""
    dist_int = max(0, int(round(float(cum_distance_m))))
    return f"{clip_stem}__f{int(frame_idx):05d}__s{dist_int:05d}m"


def _resolve_v15m_norm(roi_dict: dict[str, Any]) -> float:
    H = float(roi_dict["height"])
    v_vp_norm = float(roi_dict.get("vanishing_point", {}).get("v_norm", 0.58))
    pts_15 = roi_dict.get("iso_distance_polylines", {}).get("15m", [])
    if len(pts_15) >= 2:
        v_med = float(np.median([p[1] for p in pts_15])) / max(H, 1.0)
        return float(np.clip(v_med, v_vp_norm + 0.02, 0.92))
    return float(np.clip(v_vp_norm + 0.10, 0.45, 0.88))


def prepare_neutral_cropped_rgb_and_entropy(
    frame_bgr: np.ndarray,
    ego_small: np.ndarray,
    v_vp_norm: float,
    v_15m_norm: float,
    v_bonnet_norm: float,
    embed_wh: tuple[int, int] = (518, 294),
    vp_crop_top_margin_norm: float = 0.12,
) -> tuple[np.ndarray, float]:
    """Prepare `(cropped_rgb_u8, road_edge_entropy)` on a downscaled `518x294` copy (never modifies `frame_bgr`!)."""
    ew, eh = int(embed_wh[0]), int(embed_wh[1])
    small_bgr = cv2.resize(frame_bgr, (ew, eh), interpolation=cv2.INTER_AREA)
    ego_bool = ego_small > 0

    # 1. Foreground Road Edge/Texture Anomaly Score in [v_15m : v_bonnet] outside ego_vehicle_mask
    y_e0 = int(np.clip(round(v_15m_norm * eh), 0, eh - 12))
    y_e1 = int(np.clip(round(v_bonnet_norm * eh), y_e0 + 10, eh))
    gray_s = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)
    fg_gray = gray_s[y_e0:y_e1, :]
    fg_valid = ~ego_bool[y_e0:y_e1, :]
    if int(np.count_nonzero(fg_valid)) < 32:
        fg_valid = np.ones_like(fg_gray, dtype=bool)

    gx = cv2.Sobel(fg_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(fg_gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag = cv2.magnitude(gx, gy)[fg_valid]
    canny = cv2.Canny(fg_gray, 45, 135)[fg_valid]
    edge_density = float(np.count_nonzero(canny)) / float(max(1, canny.size))

    # Fast vectorized 16-bin bincount over [0, 160] (bit-exact match to 16-bin histogram on [0, 160])
    bin_idx = np.minimum((gmag * 0.1).astype(np.int32), 15)
    hist = np.bincount(bin_idx, minlength=16)
    probs = hist.astype(np.float64) / max(1.0, float(gmag.size))
    nz = probs[probs > 1e-9]
    shannon_h = float(-np.sum(nz * np.log2(nz)))  # in [0, 4.0] bits
    p90_grad = float(np.percentile(gmag, 90)) / 40.0
    entropy_score = round(0.50 * shannon_h + 2.50 * edge_density + 0.35 * p90_grad, 5)

    # 2. Neutral-fill `ego_vehicle_mask` (including CP PLUS OSD) with unobstructed road-median BGR
    if np.any(ego_bool):
        ry0 = int(np.clip(round(max(v_vp_norm + 0.06, 0.62) * eh), 0, eh - 4))
        ry1 = int(np.clip(round(min(v_bonnet_norm, 0.94) * eh), ry0 + 3, eh))
        rx0, rx1 = int(0.22 * ew), int(0.78 * ew)
        rd_patch = small_bgr[ry0:ry1, rx0:rx1]
        rd_ok = ~ego_bool[ry0:ry1, rx0:rx1]
        if int(np.count_nonzero(rd_ok)) >= 25:
            med_bgr = np.median(rd_patch[rd_ok], axis=0).astype(np.uint8)
        else:
            med_bgr = np.array([118, 118, 118], dtype=np.uint8)
        small_bgr[ego_bool] = med_bgr

    # 3. Crop sky above `v_vp - 0.12*H`, snapped to a multiple of 14 rows for exact ViT-S/14 patch grid!
    raw_y_top = max(0, int(round((v_vp_norm - vp_crop_top_margin_norm) * eh)))
    crop_h = max(98, ((eh - raw_y_top) // 14) * 14)
    y_crop0 = max(0, eh - crop_h)
    cropped_rgb = cv2.cvtColor(small_bgr[y_crop0 : y_crop0 + crop_h, :], cv2.COLOR_BGR2RGB)
    return cropped_rgb, entropy_score


def compute_dinov2_embeddings_batch(
    cropped_rgbs: list[np.ndarray],
    model_id: str = "facebook/dinov2-small",
    preferred_device: str = "cuda",
    use_fp16: bool = True,
    batch_size: int = 32,
) -> np.ndarray:
    """Compute L2-normalized `(N, 384)` float32 DINOv2 embeddings in FP16 GPU batches."""
    if not cropped_rgbs:
        return np.zeros((0, 384), dtype=np.float32)

    model, device, mean_t, std_t = DinoV2DedupPool.get_model(
        model_id=model_id, preferred_device=preferred_device, use_fp16=use_fp16
    )
    dtype = mean_t.dtype
    n = len(cropped_rgbs)
    embs: list[np.ndarray] = []

    with torch.inference_mode():
        for start in range(0, n, max(1, int(batch_size))):
            chunk = cropped_rgbs[start : start + max(1, int(batch_size))]
            arr = np.stack(chunk, axis=0)  # (B, Hc, Wc, 3) uint8
            t = torch.from_numpy(arr).to(device=device, non_blocking=True)
            t = t.permute(0, 3, 1, 2).to(dtype=dtype).mul_(1.0 / 255.0)
            t = (t - mean_t) / std_t

            out = model(pixel_values=t)
            # Combine CLS token + mean patch token (standard high-discriminability DINOv2 representation)
            cls_tok = out.last_hidden_state[:, 0, :].float()
            patch_mean = out.last_hidden_state[:, 1:, :].float().mean(dim=1)
            vec = torch.nn.functional.normalize(0.5 * cls_tok + 0.5 * patch_mean, p=2, dim=-1)
            embs.append(vec.cpu().numpy())

    return np.concatenate(embs, axis=0).astype(np.float32)


def deduplicate_clip_candidates_in_memory(
    candidates: list[SharpCandidateFrame],
    roi_dict: dict[str, Any],
    cfg: dict[str, Any] | None = None,
) -> tuple[list[DeduplicatedFrameRecord], dict[str, Any]]:
    """Run batched FP16 DINOv2 embedding + rolling `K=5` (`<= 40m`) pruning with `p85` entropy & `<= 24m` gap guards."""
    if not candidates:
        return [], {"total_candidates": 0, "kept_frames": 0, "dropped_duplicates": 0, "dedup_drop_ratio": 0.0}

    dcfg = (cfg or {}).get("dinov2_dedup", {})
    ew, eh = int(dcfg.get("embed_input_wh", [518, 294])[0]), int(dcfg.get("embed_input_wh", [518, 294])[1])
    ew = max(140, (ew // 14) * 14)
    eh = max(140, (eh // 14) * 14)

    v_vp_norm = float(roi_dict.get("vanishing_point", {}).get("v_norm", 0.58))
    v_bonnet_norm = float(roi_dict.get("v_bonnet_norm", 1.0))
    v_15m_norm = _resolve_v15m_norm(roi_dict)

    ego_rle = roi_dict.get("ego_vehicle_mask", {}).get("rle", {})
    if ego_rle.get("counts"):
        ego_small = decode_coco_rle_mask(ego_rle, target_wh=(ew, eh))
    else:
        ego_small = np.zeros((eh, ew), dtype=np.uint8)

    vp_crop_margin = float(dcfg.get("vp_crop_top_margin_norm", 0.12))
    cropped_rgbs: list[np.ndarray] = []
    entropies: list[float] = []
    for cand in candidates:
        rgb_c, ent = prepare_neutral_cropped_rgb_and_entropy(
            cand.frame_bgr,
            ego_small=ego_small,
            v_vp_norm=v_vp_norm,
            v_15m_norm=v_15m_norm,
            v_bonnet_norm=v_bonnet_norm,
            embed_wh=(ew, eh),
            vp_crop_top_margin_norm=vp_crop_margin,
        )
        cropped_rgbs.append(rgb_c)
        entropies.append(ent)

    embs = compute_dinov2_embeddings_batch(
        cropped_rgbs,
        model_id=str(dcfg.get("model_id", "facebook/dinov2-small")),
        preferred_device=str(dcfg.get("device", "cuda")),
        use_fp16=bool(dcfg.get("use_fp16", True)),
        batch_size=int(dcfg.get("batch_size", 32)),
    )
    del cropped_rgbs

    ent_arr = np.asarray(entropies, dtype=np.float64)
    p85_thresh = float(np.percentile(ent_arr, float(dcfg.get("entropy_keep_percentile", 85.0))))

    win_k = int(dcfg.get("rolling_window_k", 5))
    max_win_dist = float(dcfg.get("max_window_distance_m", 40.0))
    cos_thresh = float(dcfg.get("cosine_sim_threshold", 0.945))
    max_gap_m = float(dcfg.get("max_kept_gap_m", 24.0))

    kept_records: list[DeduplicatedFrameRecord] = []
    # Rolling window entries: (cum_distance_m, embedding_f32)
    rolling_kept: list[tuple[float, np.ndarray]] = []
    dropped = 0

    for idx, cand in enumerate(candidates):
        s_cur = float(cand.trigger.cum_distance_m)
        ent_cur = float(entropies[idx])
        emb_cur = embs[idx]
        fid = format_frame_id(cand.trigger.clip_stem, cand.chosen_frame_idx, s_cur)

        if not rolling_kept:
            keep_reason = "first_frame"
            max_sim = 0.0
            should_keep = True
        else:
            gap_since_last = s_cur - rolling_kept[-1][0]
            recent_in_range = [
                prev_emb
                for prev_s, prev_emb in rolling_kept[-win_k:]
                if 0.0 <= (s_cur - prev_s) <= max_win_dist + 1e-6
            ]
            if recent_in_range:
                mat = np.stack(recent_in_range, axis=0)
                max_sim = float(np.max(mat @ emb_cur))
            else:
                max_sim = 0.0

            if gap_since_last >= (max_gap_m - 0.25):
                should_keep = True
                keep_reason = "max_gap_24m_guard"
            elif ent_cur >= p85_thresh and ent_arr.size >= 5:
                should_keep = True
                keep_reason = "high_entropy_anomaly"
            elif max_sim > cos_thresh:
                should_keep = False
                keep_reason = "dropped_near_duplicate"
            else:
                should_keep = True
                keep_reason = "distinct_scene"

        if should_keep:
            rolling_kept.append((s_cur, emb_cur))
            kept_records.append(
                DeduplicatedFrameRecord(
                    frame_id=fid,
                    candidate=cand,
                    road_edge_entropy=round(ent_cur, 5),
                    max_prev_cos_sim=round(max_sim, 4),
                    keep_reason=keep_reason,
                    embedding_fp16=emb_cur.astype(np.float16),
                )
            )
        else:
            dropped += 1

    total = len(candidates)
    stats = {
        "total_candidates": total,
        "kept_frames": len(kept_records),
        "dropped_duplicates": dropped,
        "dedup_drop_ratio": round(dropped / float(max(1, total)), 4),
        "entropy_p85_threshold": round(p85_thresh, 5),
    }
    return kept_records, stats
