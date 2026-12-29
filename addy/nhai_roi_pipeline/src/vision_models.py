"""Persistent GPU ModelPool and true batched FP16 wrappers for GeoCalib, UniDepthV2, and Mask2Former.

Zero-Quality-Compromise Hardware Utilization:
- Keeps GeoCalib (~0.5 GB), Mask2Former-Swin-Large (~2.0 GB FP16 @ <=1536 px), and
  UniDepthV2-vitl14 (~2.4 GB FP16 @ resolution_level=9) resident in VRAM across entire
  directory runs (~4.9 GB base weights), eliminating repeated disk reloads while keeping
  peak VRAM safely below ~6.8-7.2 GB / 8.0 GB to prevent Windows 11 WDDM PCIe spillover.
- Executes true stacked (B, C, H, W) GPU batches with pinned host transfers and automatic
  OOM batch-size halving backoff.
"""

from __future__ import annotations

import logging
import math
import warnings
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

from .config import PipelineConfig
from .geometry import CameraIntrinsics, intrinsics_from_hfov
from .vram_utils import (
    cap_image_long_side,
    configure_cuda_performance,
    get_device,
    log_vram,
    trim_cuda_cache_if_high,
    unload_model,
)

# Silence non-inference training-loss import warnings from UniDepth/timm
warnings.filterwarnings("ignore", message=".*To run evaluation you need KNN.*")
warnings.filterwarnings("ignore", message=".*Importing from timm.models.layers is deprecated.*")
warnings.filterwarnings("ignore", message=".*torch.jit.script is deprecated.*")

logger = logging.getLogger(__name__)


@dataclass
class GeoCalibOutput:
    intrinsics: CameraIntrinsics
    roll_deg: float
    pitch_deg: float
    u_vp: float
    v_vp: float
    gravity_vec_cam: tuple[float, float, float]
    confidence: float


@dataclass
class UniDepthOutput:
    depth_m: np.ndarray | None  # (H, W) float32 metric Z depth (None when keep_on_gpu=True)
    points_3d: np.ndarray | torch.Tensor  # (3, H_pts, W_pts) float32/float16 (CUDA tensor when keep_on_gpu=True)
    intrinsics: CameraIntrinsics  # Exact full-resolution (ow, oh) intrinsics matching ray geometry
    backbone_used: str

    def release_gpu(self) -> None:
        """Explicitly release retained CUDA point-cloud tensor after road-frame stats extraction."""
        if isinstance(self.points_3d, torch.Tensor):
            self.points_3d = np.empty((3, 0, 0), dtype=np.float32)


@dataclass
class MapillarySegOutput:
    ego_vehicle_mask: np.ndarray  # (H, W) uint8 binary
    road_surface_mask: np.ndarray  # (H, W) uint8 binary (unobstructed asphalt + lane markings)
    lane_marking_mask: np.ndarray  # (H, W) uint8 binary (painted lane markings + crosswalks)
    obstacle_mask: np.ndarray  # (H, W) uint8 binary (vehicles, persons, barriers, curbs, sky, etc.)
    dynamic_traffic_mask: np.ndarray  # (H, W) uint8 binary (ONLY moving-capable vehicles/persons/riders)
    unobstructed_road_ratio: float


# ---------------------------------------------------------------------------
# Persistent Multi-Model GPU Pool (Zero Per-Clip Reloads)
# ---------------------------------------------------------------------------


class ModelPool:
    """Singleton GPU residency pool keeping GeoCalib, Mask2Former, and UniDepthV2 warm in VRAM."""

    _geocalib: Any = None
    _geocalib_cam_model: str = "simple_radial"

    _m2f_processor: Any = None
    _m2f_model: Any = None
    _m2f_class_sets: tuple[set[int], set[int], set[int], set[int], set[int], set[int]] | None = None

    _unidepth: Any = None
    _unidepth_backbone: str = "vitl14"

    @classmethod
    def get_geocalib(cls, cfg: PipelineConfig) -> tuple[Any, str]:
        if cls._geocalib is not None:
            return cls._geocalib, cls._geocalib_cam_model

        from geocalib import GeoCalib

        configure_cuda_performance()
        device = get_device(cfg.models.device)
        weights = cfg.models.geocalib_weights
        cam_model = cfg.models.geocalib_camera_model
        try:
            model = GeoCalib(weights=weights).to(device).eval()
        except Exception as exc:
            logger.warning("GeoCalib(weights=%s) failed (%s); falling back to 'pinhole'.", weights, exc)
            model = GeoCalib(weights="pinhole").to(device).eval()
            cam_model = "pinhole"

        cls._geocalib = model
        cls._geocalib_cam_model = cam_model
        log_vram("pool_geocalib_ready")
        return model, cam_model

    @classmethod
    def get_mask2former(
        cls, cfg: PipelineConfig
    ) -> tuple[Any, Any, tuple[set[int], set[int], set[int], set[int], set[int], set[int]]]:
        if cls._m2f_model is not None and cls._m2f_processor is not None and cls._m2f_class_sets is not None:
            return cls._m2f_processor, cls._m2f_model, cls._m2f_class_sets

        from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

        configure_cuda_performance()
        device = get_device(cfg.models.device)
        model_id = cfg.image_calibrator.seg_model_id
        dtype = torch.float16 if (cfg.models.use_fp16 and device.type == "cuda") else torch.float32

        logger.info("Loading Mapillary Vistas Mask2Former into GPU ModelPool: %s", model_id)
        processor = AutoImageProcessor.from_pretrained(model_id)
        fork_devs = [device] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=fork_devs):
            torch.manual_seed(42)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(42)
            model = Mask2FormerForUniversalSegmentation.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()

        id2label: dict[int, str] = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
        ego_ids = {
            cid
            for cid, name in id2label.items()
            if any(tok in name for tok in ("ego vehicle", "car mount", "hood"))
        }
        lane_ids = {
            cid
            for cid, name in id2label.items()
            if "lane marking" in name or "crosswalk" in name
        }
        road_ids = {
            cid
            for cid, name in id2label.items()
            if (
                "road" in name
                or "lane marking" in name
                or "service lane" in name
                or "crosswalk" in name
            )
            and "rail" not in name
            and "sidewalk" not in name
            and "curb" not in name
        }
        dynamic_traffic_ids = {
            cid
            for cid, name in id2label.items()
            if cid not in ego_ids
            and cid not in road_ids
            and any(
                tok in name
                for tok in (
                    "car",
                    "truck",
                    "bus",
                    "motorcycle",
                    "bicycle",
                    "vehicle",
                    "caravan",
                    "trailer",
                    "person",
                    "rider",
                    "bicyclist",
                    "motorcyclist",
                )
            )
        }

        obstacle_ids = {
            cid
            for cid, name in id2label.items()
            if cid not in ego_ids
            and cid not in road_ids
            and (
                cid in dynamic_traffic_ids
                or any(
                    tok in name
                    for tok in (
                        "barrier",
                        "guard rail",
                        "curb",
                        "wall",
                        "fence",
                        "pole",
                        "sign",
                        "sky",
                        "vegetation",
                    )
                )
            )
        }

        preserve_ground_ids = {
            cid
            for cid, name in id2label.items()
            if cid in road_ids
            or cid in lane_ids
            or any(
                tok in name
                for tok in (
                    "curb",
                    "sidewalk",
                    "terrain",
                    "vegetation",
                    "sand",
                    "snow",
                    "water",
                    "ground",
                    "pothole",
                    "manhole",
                    "catch basin",
                    "pedestrian area",
                    "bike lane",
                    "parking",
                )
            )
        }

        cls._m2f_processor = processor
        cls._m2f_model = model
        cls._m2f_class_sets = (
            ego_ids,
            road_ids,
            lane_ids,
            obstacle_ids,
            dynamic_traffic_ids,
            preserve_ground_ids,
        )
        log_vram("pool_mask2former_ready")
        return processor, model, cls._m2f_class_sets

    @classmethod
    def get_unidepth(cls, cfg: PipelineConfig) -> tuple[Any, str]:
        if cls._unidepth is not None:
            return cls._unidepth, cls._unidepth_backbone

        from unidepth.models import UniDepthV2

        configure_cuda_performance()
        device = get_device(cfg.models.device)
        backbone = cfg.models.unidepth_backbone
        hf_repo = f"lpiccinelli/unidepth-{cfg.models.unidepth_version}-{backbone}"
        logger.info("Loading UniDepthV2 (%s, resolution_level=9) into GPU ModelPool...", backbone)
        model = UniDepthV2.from_pretrained(hf_repo)
        model.resolution_level = 9
        model = model.to(device).eval()

        cls._unidepth = model
        cls._unidepth_backbone = backbone
        log_vram("pool_unidepth_ready")
        return model, backbone

    @classmethod
    def release_all(cls) -> None:
        """Explicitly release all pooled GPU models (including SAM 2.1) back to CPU and clear CUDA cache."""
        unload_model(cls._geocalib, cls._m2f_model, cls._m2f_processor, cls._unidepth)
        cls._geocalib = None
        cls._m2f_model = None
        cls._m2f_processor = None
        cls._m2f_class_sets = None
        cls._unidepth = None
        try:
            from .ego_sam2 import Sam2EgoPool

            Sam2EgoPool.release_all()
        except Exception:
            pass
        log_vram("pool_released_all")


# ---------------------------------------------------------------------------
# 1. True Batched GeoCalib Wrapper
# ---------------------------------------------------------------------------


def _extract_geocalib_item(
    f_pair: np.ndarray,
    c_pair: np.ndarray,
    k1_val: float,
    g_vec: np.ndarray,
    pitch_rad: float,
    conf_val: float,
    inf_w: int,
    inf_h: int,
    orig_w: int,
    orig_h: int,
    prior_hfov_deg: float | None,
) -> GeoCalibOutput:
    sx = orig_w / float(inf_w)
    sy = orig_h / float(inf_h)
    fx_orig = float(f_pair[0]) * sx
    fy_orig = float(f_pair[1] if len(f_pair) > 1 else f_pair[0]) * sy
    cx_orig = float(c_pair[0]) * sx
    cy_orig = float(c_pair[1] if len(c_pair) > 1 else inf_h / 2.0) * sy

    g_norm = g_vec / (np.linalg.norm(g_vec) + 1e-8)
    # Verified directly against GeoCalib grav.vec3d: n_c = -g_vec => horizon slope = g_x / (-g_y)
    roll_rad = math.atan2(float(g_norm[0]), max(1e-6, -float(g_norm[1])))
    roll_deg = float(np.clip(math.degrees(roll_rad), -25.0, 25.0))
    pitch_deg = float(np.clip(math.degrees(pitch_rad), -35.0, 35.0))

    u_vp = cx_orig
    v_vp_visual = cy_orig + fy_orig * math.tan(pitch_rad)

    k1 = float(k1_val)
    if prior_hfov_deg is not None:
        # True 106 deg HFoV CP-F86C pinhole prior: fx = (W/2) / tan(53 deg) (~964.55 at 2K, ~723.41 at 1080p)
        expected_K = intrinsics_from_hfov(orig_w, orig_h, hfov_deg=prior_hfov_deg)
        ratio = fx_orig / expected_K.fx
        if ratio < 0.85 or ratio > 1.15:
            # GeoCalib unconstrained focal diverged on open highway -> lock to true CP-F86C lens prior
            # while scaling k1 by (f_new / f_old)^2 and preserving visual horizon v_vp_visual!
            new_fx = expected_K.fx
            f_scale = new_fx / max(fx_orig, 1e-3)
            k1 = k1 * (f_scale ** 2)
            fx_orig = new_fx
            fy_orig = new_fx
            pitch_deg = float(np.clip(math.degrees(math.atan2(v_vp_visual - cy_orig, fy_orig)), -35.0, 35.0))
        # Physical CP-F86C 3.0mm lens barrel distortion prior (true k1 ~ -0.04; prevents curved white
        # bonnets from curling outer 9m/10m contours via k1 = -0.10..-0.11)
        k1 = float(np.clip(k1, -0.068, -0.015))

    K = CameraIntrinsics(
        width=orig_w,
        height=orig_h,
        fx=fx_orig,
        fy=fy_orig,
        cx=cx_orig,
        cy=cy_orig,
        k1=k1,
    )
    return GeoCalibOutput(
        intrinsics=K,
        roll_deg=roll_deg,
        pitch_deg=pitch_deg,
        u_vp=float(u_vp),
        v_vp=float(v_vp_visual),
        gravity_vec_cam=(float(g_norm[0]), float(g_norm[1]), float(g_norm[2])),
        confidence=float(np.clip(conf_val, 0.1, 1.0)),
    )


def run_geocalib_batch(
    frames_bgr: list[np.ndarray],
    cfg: PipelineConfig,
    prior_hfov_deg: float | None = None,
    batch_size: int = 8,
) -> list[GeoCalibOutput]:
    """Run true batched (B, 3, H, W) GeoCalib inference on GPU with automatic OOM backoff."""
    if not frames_bgr:
        return []

    device = get_device(cfg.models.device)
    model, cam_model = ModelPool.get_geocalib(cfg)
    max_side = min(1024, cfg.models.max_inference_long_side)

    # Pre-resize and group by exact (inf_h, inf_w) so stacked batches are homogeneous
    prepared: list[tuple[int, np.ndarray, int, int, int, int]] = []
    groups: dict[tuple[int, int], list[int]] = defaultdict(list)
    for idx, frame in enumerate(frames_bgr):
        oh, ow = frame.shape[:2]
        inf_bgr, _ = cap_image_long_side(frame, max_long_side=max_side)
        ih, iw = inf_bgr.shape[:2]
        prepared.append((idx, inf_bgr, iw, ih, ow, oh))
        groups[(ih, iw)].append(idx)

    results: list[GeoCalibOutput | None] = [None] * len(frames_bgr)

    with torch.inference_mode():
        for (ih, iw), group_indices in groups.items():
            cur_bs = max(1, min(batch_size, len(group_indices)))
            pos = 0
            while pos < len(group_indices):
                chunk_ids = group_indices[pos : pos + cur_bs]
                arrs = [
                    cv2.cvtColor(prepared[i][1], cv2.COLOR_BGR2RGB).transpose(2, 0, 1)
                    for i in chunk_ids
                ]
                cpu_t = torch.from_numpy(np.stack(arrs, axis=0)).float().div_(255.0)
                if device.type == "cuda":
                    cpu_t = cpu_t.pin_memory()

                try:
                    batch_t = cpu_t.to(device, non_blocking=True)
                    fork_devs = [device] if device.type == "cuda" else []
                    with torch.random.fork_rng(devices=fork_devs):
                        torch.manual_seed(42)
                        if device.type == "cuda":
                            torch.cuda.manual_seed_all(42)
                        res = model.calibrate(batch_t, camera_model=cam_model)
                except torch.cuda.OutOfMemoryError:
                    trim_cuda_cache_if_high(0.0)
                    if cur_bs == 1:
                        raise
                    cur_bs = max(1, cur_bs // 2)
                    logger.warning("GeoCalib OOM -> backing off batch_size to %d", cur_bs)
                    continue

                cam = res["camera"]
                grav = res["gravity"]
                f_all = cam.f.detach().float().cpu().numpy().reshape(len(chunk_ids), -1)
                c_all = cam.c.detach().float().cpu().numpy().reshape(len(chunk_ids), -1)
                if hasattr(cam, "k1") and cam.k1 is not None:
                    k1_all = cam.k1.detach().float().cpu().numpy().reshape(len(chunk_ids), -1)[:, 0]
                elif hasattr(cam, "dist") and cam.dist is not None:
                    k1_all = cam.dist.detach().float().cpu().numpy().reshape(len(chunk_ids), -1)[:, 0]
                else:
                    k1_all = np.zeros(len(chunk_ids), dtype=np.float32)

                g_all = grav.vec3d.detach().float().cpu().numpy().reshape(len(chunk_ids), 3)
                rp_all = grav.rp.detach().float().cpu().numpy().reshape(len(chunk_ids), 2)

                conf_all = np.full(len(chunk_ids), 0.85, dtype=np.float32)
                for key in ("up_confidence", "gravity_confidence", "confidence"):
                    if key in res and res[key] is not None:
                        try:
                            ct = torch.as_tensor(res[key]).float()
                            if ct.shape[0] == len(chunk_ids):
                                conf_all = ct.reshape(len(chunk_ids), -1).mean(dim=1).cpu().numpy()
                            else:
                                conf_all = np.full(len(chunk_ids), float(ct.mean().item()), dtype=np.float32)
                            break
                        except Exception:
                            pass

                for j, orig_idx in enumerate(chunk_ids):
                    _, _, _, _, ow, oh = prepared[orig_idx]
                    results[orig_idx] = _extract_geocalib_item(
                        f_pair=f_all[j],
                        c_pair=c_all[j],
                        k1_val=float(k1_all[j]),
                        g_vec=g_all[j],
                        pitch_rad=float(rp_all[j, 1]),
                        conf_val=float(conf_all[j]),
                        inf_w=iw,
                        inf_h=ih,
                        orig_w=ow,
                        orig_h=oh,
                        prior_hfov_deg=prior_hfov_deg,
                    )

                del batch_t, res
                pos += len(chunk_ids)

    trim_cuda_cache_if_high()
    return [r for r in results if r is not None]


def run_geocalib_single(
    frame_bgr: np.ndarray,
    cfg: PipelineConfig,
    prior_hfov_deg: float | None = None,
) -> GeoCalibOutput:
    return run_geocalib_batch([frame_bgr], cfg, prior_hfov_deg=prior_hfov_deg, batch_size=1)[0]


# ---------------------------------------------------------------------------
# 2. True Batched UniDepthV2-vitl14 Wrapper (resolution_level = 9, Zero Downgrade)
# ---------------------------------------------------------------------------


def run_unidepth_batch(
    frames_bgr: list[np.ndarray],
    cfg: PipelineConfig,
    intrinsics_list: list[CameraIntrinsics | None] | None = None,
    batch_size: int = 2,
    keep_on_gpu: bool = True,
) -> list[UniDepthOutput]:
    """Run true batched UniDepthV2-vitl14 (FP16, resolution_level=9) conditioned on Pinhole K_inf.

    When `K_in` is provided:
    1. Undistorts radial barrel distortion k1 when |K_in.k1| > 0.015.
    2. Scales `K_in` to inference resolution (iw, ih) and passes a batched `BatchCamera` of
       `Pinhole(K=K_inf)` directly into `model.infer(batch_t, camera=bcam)` so `pred["points"]`
       lives in the exact calibrated focal-length ray frame (e.g., 106 deg CP-F86C HFoV).
    3. Returns `UniDepthOutput.intrinsics` matching `K_in` (with k1=0.0) when conditioned,
       or `pred["intrinsics"]` when unconditioned.
    """
    if not frames_bgr:
        return []

    from unidepth.utils.camera import BatchCamera, Pinhole

    device = get_device(cfg.models.device)
    model, backbone_used = ModelPool.get_unidepth(cfg)
    use_amp = cfg.models.use_fp16 and device.type == "cuda"
    max_side = min(1024, cfg.models.max_inference_long_side)

    # Pre-undistort (when |k1| > 0.015) and group by exact (inf_h, inf_w, has_K)
    prepared: list[tuple[int, np.ndarray, int, int, int, int, CameraIntrinsics | None]] = []
    groups: dict[tuple[int, int, bool], list[int]] = defaultdict(list)

    for idx, frame_bgr in enumerate(frames_bgr):
        oh, ow = frame_bgr.shape[:2]
        K_in = intrinsics_list[idx] if (intrinsics_list and idx < len(intrinsics_list)) else None

        work_bgr = frame_bgr
        if K_in is not None and abs(K_in.k1) > 0.015:
            dist = np.array([K_in.k1, 0.0, 0.0, 0.0], dtype=np.float64)
            work_bgr = cv2.undistort(frame_bgr, K_in.as_matrix(), dist)

        inf_bgr, _ = cap_image_long_side(work_bgr, max_long_side=max_side, divisible_by=14)
        ih, iw = inf_bgr.shape[:2]
        prepared.append((idx, inf_bgr, iw, ih, ow, oh, K_in))
        groups[(ih, iw, K_in is not None)].append(idx)

    outputs: list[UniDepthOutput | None] = [None] * len(frames_bgr)

    with torch.inference_mode():
        for (ih, iw, has_k), group_indices in groups.items():
            cur_bs = max(1, min(batch_size, len(group_indices)))
            pos = 0
            while pos < len(group_indices):
                chunk_ids = group_indices[pos : pos + cur_bs]
                arrs = [
                    cv2.cvtColor(prepared[i][1], cv2.COLOR_BGR2RGB).transpose(2, 0, 1)
                    for i in chunk_ids
                ]
                cpu_t = torch.from_numpy(np.stack(arrs, axis=0)).float().div_(255.0)
                if device.type == "cuda":
                    cpu_t = cpu_t.pin_memory()

                cam_arg = None
                if has_k:
                    pinholes = []
                    k_mats = []
                    for i in chunk_ids:
                        K_in = prepared[i][6]
                        assert K_in is not None
                        K_inf = K_in.scaled_to(iw, ih)
                        k_t = torch.from_numpy(K_inf.as_matrix()).to(device=device, dtype=torch.float32).unsqueeze(0)
                        k_mats.append(k_t)
                        pinholes.append(Pinhole(K=k_t))
                    if len(pinholes) == 1:
                        cam_arg = pinholes[0]
                    else:
                        cam_arg = BatchCamera(
                            torch.cat([p.params for p in pinholes], dim=0),
                            torch.cat(k_mats, dim=0),
                            ["Pinhole"] * len(pinholes),
                            pinholes,
                        )

                try:
                    batch_t = cpu_t.to(device, non_blocking=True)
                    with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                        if cam_arg is not None:
                            pred = model.infer(batch_t, camera=cam_arg)
                        else:
                            pred = model.infer(batch_t)
                except torch.cuda.OutOfMemoryError:
                    trim_cuda_cache_if_high(0.0)
                    if cur_bs == 1:
                        raise
                    cur_bs = max(1, cur_bs // 2)
                    logger.warning("UniDepthV2 OOM -> backing off batch_size to %d", cur_bs)
                    continue

                pts_batch = pred["points"].detach()  # (B, 3, ih, iw) on CUDA
                K_preds = pred.get("intrinsics")
                K_preds_np = K_preds.detach().float().cpu().numpy() if K_preds is not None else None
                depths_np = (
                    pred["depth"].detach().float().cpu().numpy() if not keep_on_gpu else None
                )
                points_np = (
                    pts_batch.float().cpu().numpy() if not keep_on_gpu else None
                )

                for j, orig_idx in enumerate(chunk_ids):
                    _, _, _, _, ow, oh, K_in = prepared[orig_idx]

                    # Verified live: when conditioned on `camera=Pinhole/BatchCamera`, `pred["points"]`
                    # is unprojected strictly under `K_inf` (even though `pred["intrinsics"]` reports the
                    # unconditioned head's estimate). Therefore `K_out` MUST match `K_in` (k1=0.0)!
                    if has_k and K_in is not None:
                        K_out = CameraIntrinsics(
                            width=ow,
                            height=oh,
                            fx=K_in.fx,
                            fy=K_in.fy,
                            cx=K_in.cx,
                            cy=K_in.cy,
                            k1=0.0,
                        )
                    elif K_preds_np is not None:
                        Kp = K_preds_np[j]
                        K_out = CameraIntrinsics(
                            width=iw,
                            height=ih,
                            fx=float(Kp[0, 0]),
                            fy=float(Kp[1, 1]),
                            cx=float(Kp[0, 2]),
                            cy=float(Kp[1, 2]),
                            k1=0.0,
                        ).scaled_to(ow, oh)
                    else:
                        K_out = intrinsics_from_hfov(ow, oh, hfov_deg=90.0)

                    if keep_on_gpu:
                        # Zero-copy GPU residency at UniDepthV2's exact (3, ih, iw) ViT grid!
                        # Eliminates 44-100 MB/img GPU -> CPU -> 3-ch cv2.resize -> GPU roundtrip.
                        outputs[orig_idx] = UniDepthOutput(
                            depth_m=None,
                            points_3d=pts_batch[j].clone(),
                            intrinsics=K_out,
                            backbone_used=backbone_used,
                        )
                    else:
                        assert depths_np is not None and points_np is not None
                        d_inf = depths_np[j, 0]
                        pts_inf = points_np[j]
                        if (ih, iw) != (oh, ow):
                            d_full = cv2.resize(d_inf, (ow, oh), interpolation=cv2.INTER_LINEAR)
                            pts_hwc = np.transpose(pts_inf, (1, 2, 0))
                            pts_full = np.transpose(
                                cv2.resize(pts_hwc, (ow, oh), interpolation=cv2.INTER_LINEAR),
                                (2, 0, 1),
                            )
                        else:
                            d_full = d_inf
                            pts_full = pts_inf

                        outputs[orig_idx] = UniDepthOutput(
                            depth_m=d_full.astype(np.float32),
                            points_3d=pts_full.astype(np.float32),
                            intrinsics=K_out,
                            backbone_used=backbone_used,
                        )

                del batch_t, pred, pts_batch
                pos += len(chunk_ids)
                trim_cuda_cache_if_high()

    return [o for o in outputs if o is not None]


def run_unidepth_single(
    frame_bgr: np.ndarray,
    cfg: PipelineConfig,
    intrinsics: CameraIntrinsics | None = None,
    keep_on_gpu: bool = False,
) -> UniDepthOutput:
    return run_unidepth_batch(
        [frame_bgr], cfg, intrinsics_list=[intrinsics], batch_size=1, keep_on_gpu=keep_on_gpu
    )[0]


# ---------------------------------------------------------------------------
# 3. True Batched Mapillary Vistas Mask2Former-Swin-Large Wrapper (@ <=1536 px)
# ---------------------------------------------------------------------------


def _filter_border_anchored_ego(
    raw_ego: np.ndarray,
    max_bottom_frac: float = 0.30,
    max_side_frac: float = 0.14,
) -> np.ndarray:
    """Keep only border-anchored ego-vehicle components with resolution-scaled kernels & areas."""
    H, W = raw_ego.shape[:2]
    mask_u8 = (raw_ego > 0).astype(np.uint8)
    if not np.any(mask_u8):
        return mask_u8

    k = max(3, int(round(W * 0.006)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    closed = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    kept = np.zeros((H, W), dtype=np.uint8)
    bottom_band = H - 3
    min_allowed_y = int(round(H * (1.0 - max_bottom_frac)))
    left_band = 3
    right_band = W - 3
    min_area = max(40, int(round(0.0004 * H * W)))

    for cid in range(1, num_labels):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x = int(stats[cid, cv2.CC_STAT_LEFT])
        y = int(stats[cid, cv2.CC_STAT_TOP])
        w = int(stats[cid, cv2.CC_STAT_WIDTH])
        h = int(stats[cid, cv2.CC_STAT_HEIGHT])
        touches_bottom = (y + h) >= bottom_band
        is_full_height_pillar = (
            ((x <= left_band) or (x + w >= right_band))
            and y <= int(round(0.25 * H))
            and h >= int(round(0.40 * H))
            and w <= int(W * max_side_frac)
        )
        if touches_bottom:
            comp = labels == cid
            if y < min_allowed_y and w > int(W * max_side_frac):
                comp[:min_allowed_y, :] = False
            kept[comp] = 1
        elif is_full_height_pillar:
            kept[labels == cid] = 1

    return kept


def run_mapillary_segmentation_batch(
    frames_bgr: list[np.ndarray],
    cfg: PipelineConfig,
    batch_size: int = 4,
) -> list[MapillarySegOutput]:
    """Run true batched FP16 Mapillary Vistas Mask2Former-Swin-Large (capped <= 1536 px) with OOM backoff."""
    if not frames_bgr:
        return []

    device = get_device(cfg.models.device)
    processor, model, (ego_ids, road_ids, lane_ids, obstacle_ids, dynamic_traffic_ids, preserve_ground_ids) = (
        ModelPool.get_mask2former(cfg)
    )
    dtype = torch.float16 if (cfg.models.use_fp16 and device.type == "cuda") else torch.float32

    prepared: list[tuple[int, Image.Image, int, int, int, int]] = []
    groups: dict[tuple[int, int], list[int]] = defaultdict(list)
    for idx, frame in enumerate(frames_bgr):
        oh, ow = frame.shape[:2]
        inf_bgr, _ = cap_image_long_side(frame, max_long_side=cfg.models.max_inference_long_side)
        ih, iw = inf_bgr.shape[:2]
        pil = Image.fromarray(cv2.cvtColor(inf_bgr, cv2.COLOR_BGR2RGB))
        prepared.append((idx, pil, iw, ih, ow, oh))
        groups[(ih, iw)].append(idx)

    outputs: list[MapillarySegOutput | None] = [None] * len(frames_bgr)

    ego_ids_list = list(ego_ids)
    road_ids_list = list(road_ids)
    lane_ids_list = list(lane_ids)
    obstacle_ids_list = list(obstacle_ids)
    dynamic_ids_list = list(dynamic_traffic_ids)
    preserve_ground_list = list(preserve_ground_ids)

    with torch.inference_mode():
        for (ih, iw), group_indices in groups.items():
            cur_bs = max(1, min(batch_size, len(group_indices)))
            pos = 0
            while pos < len(group_indices):
                chunk_ids = group_indices[pos : pos + cur_bs]
                pils = [prepared[i][1] for i in chunk_ids]
                inputs = processor(images=pils, return_tensors="pt")
                inputs = {
                    k: (v.pin_memory().to(device=device, dtype=dtype if v.is_floating_point() else v.dtype, non_blocking=True)
                        if device.type == "cuda"
                        else v.to(device=device))
                    for k, v in inputs.items()
                }
                try:
                    pred = model(**inputs)
                except torch.cuda.OutOfMemoryError:
                    trim_cuda_cache_if_high(0.0)
                    if cur_bs == 1:
                        raise
                    cur_bs = max(1, cur_bs // 2)
                    logger.warning("Mask2Former OOM -> backing off batch_size to %d", cur_bs)
                    continue

                seg_list = processor.post_process_semantic_segmentation(
                    pred, target_sizes=[(ih, iw)] * len(chunk_ids)
                )

                for j, orig_idx in enumerate(chunk_ids):
                    _, _, _, _, ow, oh = prepared[orig_idx]
                    seg_inf = seg_list[j].detach().cpu().numpy().astype(np.int32)
                    if (ih, iw) != (oh, ow):
                        seg_full = cv2.resize(seg_inf, (ow, oh), interpolation=cv2.INTER_NEAREST)
                    else:
                        seg_full = seg_inf

                    raw_ego = np.isin(seg_full, ego_ids_list).astype(np.uint8)
                    ego_mask = _filter_border_anchored_ego(
                        raw_ego,
                        max_bottom_frac=cfg.video_calibrator.ego_max_bottom_fraction,
                        max_side_frac=cfg.video_calibrator.ego_max_side_fraction,
                    )
                    obstacle_mask = np.isin(seg_full, obstacle_ids_list).astype(np.uint8)
                    dynamic_traffic_mask = np.isin(seg_full, dynamic_ids_list).astype(np.uint8)

                    # Promote bottom-12% border-anchored non-ground slivers (e.g., g0010 bottom-right
                    # pickup bonnet corner) out of obstacle_mask/dynamic_traffic_mask and into ego_mask.
                    # Large adjacent vehicles (like the bus in g0100) extend well above 0.88*oh and remain untouched!
                    non_ground = (~np.isin(seg_full, preserve_ground_list)).astype(np.uint8)
                    num_ng, lbl_ng, stats_ng, _ = cv2.connectedComponentsWithStats(non_ground, connectivity=8)
                    sliver_top_min = int(0.88 * oh)
                    min_sliver_area = max(32, int(round(0.00015 * oh * ow)))
                    for cid in range(1, num_ng):
                        area_c = int(stats_ng[cid, cv2.CC_STAT_AREA])
                        if area_c < min_sliver_area:
                            continue
                        cy = int(stats_ng[cid, cv2.CC_STAT_TOP])
                        ch_c = int(stats_ng[cid, cv2.CC_STAT_HEIGHT])
                        if (cy + ch_c) >= (oh - 2) and cy >= sliver_top_min:
                            comp_sliver = lbl_ng == cid
                            ego_mask[comp_sliver] = 1
                            obstacle_mask[comp_sliver] = 0
                            dynamic_traffic_mask[comp_sliver] = 0

                    road_mask = (np.isin(seg_full, road_ids_list) & (ego_mask == 0) & (obstacle_mask == 0)).astype(np.uint8)
                    lane_mask = (np.isin(seg_full, lane_ids_list) & (ego_mask == 0) & (obstacle_mask == 0)).astype(np.uint8)

                    lower_start = oh // 2
                    lower_valid = ego_mask[lower_start:, :] == 0
                    denom = max(1, int(np.count_nonzero(lower_valid)))
                    road_ratio = float(np.count_nonzero((road_mask[lower_start:, :] > 0) & lower_valid)) / denom

                    outputs[orig_idx] = MapillarySegOutput(
                        ego_vehicle_mask=ego_mask,
                        road_surface_mask=road_mask,
                        lane_marking_mask=lane_mask,
                        obstacle_mask=obstacle_mask,
                        dynamic_traffic_mask=dynamic_traffic_mask,
                        unobstructed_road_ratio=road_ratio,
                    )

                del inputs, pred, seg_list
                pos += len(chunk_ids)
                trim_cuda_cache_if_high()

    return [o for o in outputs if o is not None]


def run_mapillary_segmentation_single(
    frame_bgr: np.ndarray,
    cfg: PipelineConfig,
) -> MapillarySegOutput:
    return run_mapillary_segmentation_batch([frame_bgr], cfg, batch_size=1)[0]
