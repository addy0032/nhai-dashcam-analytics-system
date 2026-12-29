"""Configuration loader and typed dataclasses for nhai_roi_pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PACKAGE_ROOT / "configs" / "roi_config.yaml"


@dataclass
class CameraProfileConfig:
    hfov_deg: float = 106.0
    vfov_deg: float = 77.0
    dfov_deg: float = 139.0
    aspect_ratio: float = 16.0 / 9.0
    aspect_ratio_tol: float = 0.08
    osd_signature_regex: str = r"(?i)CP\s*PLUS"
    default_hfov_deg: float = 90.0
    hfov_min_deg: float = 45.0
    hfov_max_deg: float = 145.0


@dataclass
class OSDConfig:
    cp_f86c_roi_norm: tuple[float, float, float, float] = (0.00, 0.90, 0.62, 1.00)
    top_margin_norm: float = 0.15
    bottom_margin_norm: float = 0.15
    mask_pad_x_norm: float = 0.008
    mask_pad_y_norm: float = 0.012
    sample_hz: float = 1.0
    min_moving_speed_kmh: float = 20.0
    max_valid_speed_kmh: float = 160.0
    max_accel_kmh_per_s: float = 15.0
    median_filter_window: int = 5
    steady_window_duration_s: float = 1.0
    steady_speed_std_max_kmh: float = 3.5
    steady_min_speed_kmh: float = 22.0
    enable_bonnet_bg_suppression: bool = True


@dataclass
class GeometryConfig:
    v_vp_norm_min: float = 0.25
    v_vp_norm_max: float = 0.88
    u_vp_norm_min: float = 0.20
    u_vp_norm_max: float = 0.80
    h_cam_min_m: float = 1.15
    h_cam_max_m: float = 2.30
    h_cam_nominal_m: float = 1.55
    irc_lane_width_m: float = 3.50
    irc_kerb_block_m: float = 0.50
    ignore_horizon_margin_norm: float = 0.015
    distance_cutoffs_m: list[float] = field(
        default_factory=lambda: [
            4, 5, 6, 8, 9, 10, 14, 15, 16, 18, 20, 22, 25, 28, 30, 35, 40, 45
        ]
    )
    qa_highlight_cutoffs_m: list[float] = field(
        default_factory=lambda: [5, 9, 10, 15, 20, 25, 35, 45]
    )
    polyline_num_points: int = 48


@dataclass
class VideoCalibratorConfig:
    flow_work_width: int = 960
    ego_mask_num_pairs: int = 80
    ego_static_flow_max_px: float = 0.90
    ego_persistence_thresh: float = 0.72
    ego_border_band_norm: float = 0.03
    ego_max_bottom_fraction: float = 0.30
    ego_max_side_fraction: float = 0.14
    ego_max_top_fraction: float = 0.12
    geocalib_num_frames: int = 30
    straight_flow_asymmetry_max: float = 0.32
    lk_num_windows: int = 5
    lk_dt_target_s: float = 0.40
    lk_num_points: int = 40
    lk_fb_error_max_px: float = 1.0
    lk_road_top_frac: float = 0.22
    lk_road_bottom_frac: float = 0.88
    lk_road_half_width_norm: float = 0.18
    non_planar_vp_std_norm: float = 0.025
    non_planar_pitch_std_deg: float = 2.0


@dataclass
class ImageCalibratorConfig:
    seg_model_id: str = "facebook/mask2former-swin-large-mapillary-vistas-semantic"
    heavy_occlusion_min_road_ratio: float = 0.08
    min_road_pixels_for_fit: int = 2500
    ground_spline_bins: int = 16
    use_lane_width_prior: bool = True


@dataclass
class ModelsConfig:
    max_inference_long_side: int = 1536
    use_fp16: bool = True
    device: str = "cuda"
    geocalib_weights: str = "distorted"
    geocalib_camera_model: str = "simple_radial"
    unidepth_repo: str = "lpiccinelli-eth/UniDepth"
    unidepth_version: str = "v2"
    unidepth_backbone: str = "vitl14"


@dataclass
class ExportConfig:
    overlay_alpha: float = 0.38
    ego_mask_color_bgr: tuple[int, int, int] = (40, 40, 235)
    horizon_color_bgr: tuple[int, int, int] = (0, 255, 255)
    vp_color_bgr: tuple[int, int, int] = (255, 0, 255)
    cutoff_colors_bgr: dict[int, tuple[int, int, int]] = field(
        default_factory=lambda: {
            5: (220, 255, 0),
            9: (0, 255, 128),
            10: (0, 230, 255),
            15: (0, 180, 255),
            20: (0, 120, 255),
            25: (80, 80, 255),
            35: (220, 80, 255),
            45: (255, 140, 60),
        }
    )


@dataclass
class PipelineConfig:
    cp_f86c: CameraProfileConfig = field(default_factory=CameraProfileConfig)
    unknown_camera: CameraProfileConfig = field(
        default_factory=lambda: CameraProfileConfig(hfov_deg=90.0)
    )
    osd: OSDConfig = field(default_factory=OSDConfig)
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    video_calibrator: VideoCalibratorConfig = field(default_factory=VideoCalibratorConfig)
    image_calibrator: ImageCalibratorConfig = field(default_factory=ImageCalibratorConfig)
    models: ModelsConfig = field(default_factory=ModelsConfig)
    export: ExportConfig = field(default_factory=ExportConfig)


def _merge_dataclass(dc_cls: type, data: dict[str, Any] | None) -> Any:
    if not data:
        return dc_cls()
    valid_fields = {f.name for f in dc_cls.__dataclass_fields__.values()}
    filtered = {k: v for k, v in data.items() if k in valid_fields}
    return dc_cls(**filtered)


def load_config(config_path: Path | str | None = None) -> PipelineConfig:
    """Load pipeline configuration from YAML, falling back to defaults for missing keys."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.exists():
        return PipelineConfig()

    with path.open("r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}

    cam_profiles = raw.get("camera_profiles", {})
    cp_f86c = _merge_dataclass(CameraProfileConfig, cam_profiles.get("cp_f86c"))
    unknown_cam = _merge_dataclass(CameraProfileConfig, cam_profiles.get("unknown"))

    osd_raw = dict(raw.get("osd", {}) or {})
    if "cp_f86c_roi_norm" in osd_raw:
        osd_raw["cp_f86c_roi_norm"] = tuple(osd_raw["cp_f86c_roi_norm"])
    osd_cfg = _merge_dataclass(OSDConfig, osd_raw)

    geo_raw = dict(raw.get("geometry", {}) or {})
    if "distance_cutoffs_m" in geo_raw:
        geo_raw["distance_cutoffs_m"] = [float(x) for x in geo_raw["distance_cutoffs_m"]]
    if "qa_highlight_cutoffs_m" in geo_raw:
        geo_raw["qa_highlight_cutoffs_m"] = [float(x) for x in geo_raw["qa_highlight_cutoffs_m"]]
    geo_cfg = _merge_dataclass(GeometryConfig, geo_raw)

    vid_cfg = _merge_dataclass(VideoCalibratorConfig, raw.get("video_calibrator"))
    img_cfg = _merge_dataclass(ImageCalibratorConfig, raw.get("image_calibrator"))
    mod_cfg = _merge_dataclass(ModelsConfig, raw.get("models"))

    exp_raw = dict(raw.get("export", {}) or {})
    for k in ("ego_mask_color_bgr", "horizon_color_bgr", "vp_color_bgr"):
        if k in exp_raw:
            exp_raw[k] = tuple(int(c) for c in exp_raw[k])
    if "cutoff_colors_bgr" in exp_raw:
        exp_raw["cutoff_colors_bgr"] = {
            int(k): tuple(int(c) for c in v)
            for k, v in exp_raw["cutoff_colors_bgr"].items()
        }
    exp_cfg = _merge_dataclass(ExportConfig, exp_raw)

    return PipelineConfig(
        cp_f86c=cp_f86c,
        unknown_camera=unknown_cam,
        osd=osd_cfg,
        geometry=geo_cfg,
        video_calibrator=vid_cfg,
        image_calibrator=img_cfg,
        models=mod_cfg,
        export=exp_cfg,
    )
