"""1 Hz Speed Integration (8.0 m Triggers), Standstill Suppression & Session-Aware GPS Interpolation.

Consumes Module 1 (`nhai_roi_pipeline`) outputs directly (`roi_manifest.json`, `<stem>_calibration.json`,
`<stem>_telemetry.csv`) with zero redundant OCR, camera calibration, or bonnet segmentation.
"""

from __future__ import annotations

import csv
import json
import logging
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

logger = logging.getLogger(__name__)

DEFAULT_CONFIG: dict[str, Any] = {
    "integration": {
        "step_distance_m": 8.0,
        "min_extract_speed_kmh": 5.0,
        "max_speed_gap_interp_s": 3.0,
        "max_frame_dt_s": 4.0,
    },
    "sharp_decoder": {
        "half_window_frames": 2,
        "seek_gap_threshold_s": 0.85,
        "eval_width": 960,
        "vp_top_margin_norm": 0.05,
        "jpeg_quality": 92,
        "num_decode_workers": 3,
    },
    "dinov2_dedup": {
        "model_id": "facebook/dinov2-small",
        "device": "cuda",
        "use_fp16": True,
        "batch_size": 32,
        "embed_input_wh": [518, 294],
        "vp_crop_top_margin_norm": 0.12,
        "rolling_window_k": 5,
        "max_window_distance_m": 40.0,
        "cosine_sim_threshold": 0.945,
        "entropy_keep_percentile": 85.0,
        "max_kept_gap_m": 24.0,
    },
    "geoblock_splitter": {
        "block_length_m": 2000.0,
        "buffer_gap_m": 150.0,
        "rfp_overlap_radius_m": 500.0,
        "train_ratio": 0.80,
        "val_ratio": 0.10,
        "test_ratio": 0.10,
        "random_seed": 42,
    },
    "helium_seed": {
        "num_train": 400,
        "num_val": 80,
        "helium_resolution": "native",
        "helium_wh": None,
        "helium_jpeg_quality": 92,
        "stretch_min_quotas": {
            "2_pkg_iii_delhi_meerut_sr": 116,
            "6_badarpur_elevated_mcw": 38,
            "98_ramban_banihal_mcw": 70,
        },
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_extractor_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load `extractor_config.yaml` merged cleanly over defaults."""
    if config_path is None:
        default_yaml = Path(__file__).resolve().parent.parent / "configs" / "extractor_config.yaml"
        if default_yaml.exists():
            config_path = default_yaml
    if config_path is not None and Path(config_path).exists():
        raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
        return _deep_merge(DEFAULT_CONFIG, raw)
    return _deep_merge(DEFAULT_CONFIG, {})


@dataclass
class DistanceTrigger:
    """Single 8.0 m driven-distance trigger emitted by 1 Hz speed integration."""

    clip_stem: str
    stretch_id: str
    carriageway_type: str  # "MCW" | "SR"
    session_date: str
    trigger_index: int
    t_trig_s: float
    target_frame_idx: int
    cum_distance_m: float
    session_cum_distance_m: float
    speed_kmh: float
    osd_timestamp: str
    lat: float = float("nan")
    lon: float = float("nan")
    gps_source: str = "exact_or_interp"  # "exact_or_interp" | "session_neighbor_fallback"


@dataclass
class ClipIntegrationResult:
    """Integrated 8.0 m triggers + GPS anchors for a single calibrated video clip."""

    clip_stem: str
    source_path: str
    calibration_json_path: str
    telemetry_csv_path: str
    stretch_id: str
    carriageway_type: str
    session_date: str
    clip_sort_key: str
    fps: float
    duration_s: float
    width: int
    height: int
    total_driven_m: float
    is_parked_clip: bool
    valid_gps_rows: int
    total_csv_rows: int
    roi_dict: dict[str, Any] = field(repr=False)
    triggers: list[DistanceTrigger] = field(default_factory=list)
    # Internal unique (s_cum_m, lat, lon, timestamp_s) anchors for session spine interpolation
    gps_anchors: list[tuple[float, float, float, float]] = field(default_factory=list, repr=False)


def parse_stretch_and_session(source_path: str | Path, stem: str) -> tuple[str, str, str, str]:
    """Extract canonical `(stretch_id, carriageway_type, session_date, clip_sort_key)` from clip path & stem."""
    p = Path(source_path)
    parts_lower = [pt.lower() for pt in p.parts]
    full_lower = "/".join(parts_lower)

    carriageway_type = "SR" if "sr" in parts_lower else "MCW"
    cw_suffix = carriageway_type.lower()

    if "1_package_ii" in full_lower:
        stretch_id = f"1_pkg_ii_delhi_meerut_{cw_suffix}"
    elif "2_package_iii" in full_lower:
        stretch_id = f"2_pkg_iii_delhi_meerut_{cw_suffix}"
    elif "3_package_iv" in full_lower:
        stretch_id = f"3_pkg_iv_delhi_meerut_{cw_suffix}"
    elif "41_delhi_vadodara" in full_lower:
        stretch_id = f"41_delhi_vadodara_{cw_suffix}"
    elif "6_o_m" in full_lower or "badarpur" in full_lower:
        stretch_id = f"6_badarpur_elevated_{cw_suffix}"
    elif "98_balance" in full_lower or "ramban" in full_lower:
        stretch_id = f"98_ramban_banihal_{cw_suffix}"
    elif "10_6_access_controlled" in full_lower or "faridabad_ballabhgarh" in full_lower:
        stretch_id = f"10_faridabad_kmp_{cw_suffix}"
    else:
        # Generic clean slug from stretch directory name
        stretch_folder = p.parent.name
        for idx_p, pt in enumerate(p.parts):
            if pt.lower().startswith("week_") and idx_p + 1 < len(p.parts) - 1:
                stretch_folder = p.parts[idx_p + 1]
                break
        slug = re.sub(r"[^a-z0-9]+", "_", stretch_folder.lower()).strip("_")
        slug = "_".join(slug.split("_")[:5]) or "highway_stretch"
        stretch_id = f"{slug}_{cw_suffix}" if not slug.endswith(f"_{cw_suffix}") else slug

    # Parse YYYYMMDD & HHMMSS from stem (e.g. 0000003_NO20260623_104926_F) or parent date folder
    m_ts = re.search(r"(?:EV|NO|_)?(20\d{6})[_-](\d{6})", stem)
    if m_ts:
        session_date = m_ts.group(1)
        hhmmss = m_ts.group(2)
    else:
        m_dir = re.search(r"(20\d{2})[-_](\d{2})[-_](\d{2})", full_lower)
        session_date = f"{m_dir.group(1)}{m_dir.group(2)}{m_dir.group(3)}" if m_dir else "unknown_date"
        hhmmss = "000000"

    m_seq = re.match(r"^(\d+)", stem)
    seq_prefix = m_seq.group(1).zfill(7) if m_seq else "0000000"
    # Sort chronologically by timestamp first, breaking ties with dashcam sequence index
    clip_sort_key = f"{session_date}_{hhmmss}_{seq_prefix}_{stem}"
    return stretch_id, carriageway_type, session_date, clip_sort_key


def _parse_optional_float(val: Any) -> float | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s:
        return None
    try:
        f = float(s)
        return f if math.isfinite(f) else None
    except ValueError:
        return None


def _is_valid_gps(lat: float | None, lon: float | None) -> bool:
    if lat is None or lon is None:
        return False
    if not (math.isfinite(lat) and math.isfinite(lon)):
        return False
    return 5.0 <= abs(lat) <= 85.0 and 5.0 <= abs(lon) <= 180.0


def _bridge_short_speed_gaps(
    times_s: np.ndarray,
    raw_speeds: list[float | None],
    max_gap_s: float = 3.0,
) -> np.ndarray:
    """Linearly interpolate missing speed_kmh values across gaps <= max_gap_s; longer gaps become 0.0."""
    n = len(raw_speeds)
    out = np.zeros(n, dtype=np.float64)
    valid_idx = [i for i, v in enumerate(raw_speeds) if v is not None and v >= 0.0]
    if not valid_idx:
        return out

    for i in valid_idx:
        out[i] = float(raw_speeds[i])  # type: ignore[arg-type]

    for k in range(len(valid_idx) - 1):
        i0, i1 = valid_idx[k], valid_idx[k + 1]
        if i1 - i0 <= 1:
            continue
        dt = float(times_s[i1] - times_s[i0])
        if 0.0 < dt <= max_gap_s + 1e-6:
            v0, v1 = out[i0], out[i1]
            for j in range(i0 + 1, i1):
                alpha = float(times_s[j] - times_s[i0]) / dt
                out[j] = (1.0 - alpha) * v0 + alpha * v1
    return out


def _solve_ramp_dt(v0_mps: float, v1_mps: float, dt_s: float, target_ds_m: float) -> float:
    """Solve exact offset `u in [0, dt_s]` along linear velocity ramp where `v0*u + 0.5*a*u^2 == target_ds_m`."""
    if dt_s <= 0.0 or target_ds_m <= 0.0:
        return 0.0
    total_ds = 0.5 * (v0_mps + v1_mps) * dt_s
    if target_ds_m >= total_ds:
        return dt_s
    dv = v1_mps - v0_mps
    if abs(dv) <= 1e-6:
        return float(np.clip(target_ds_m / max(v0_mps, 1e-6), 0.0, dt_s))
    a = dv / dt_s
    disc = max(0.0, v0_mps * v0_mps + 2.0 * a * target_ds_m)
    u = (-v0_mps + math.sqrt(disc)) / a
    return float(np.clip(u, 0.0, dt_s))


def _clamp_heading_per_meter(dlat_ds: float, dlon_ds: float, ref_lat_deg: float) -> tuple[float, float]:
    """Clamp local `(dlat/ds, dlon/ds)` vector magnitude so 1 m driven extrapolates <= 1.05 m on Earth."""
    m_per_deg_lat = 111_132.0
    m_per_deg_lon = max(1e-3, 111_320.0 * math.cos(math.radians(ref_lat_deg)))
    vn = dlat_ds * m_per_deg_lat
    ve = dlon_ds * m_per_deg_lon
    norm = math.hypot(vn, ve)
    if norm <= 1e-8:
        return 0.0, 0.0
    scale = min(1.05, 1.0 / norm) if norm > 1.05 else (1.0 / norm)
    return (vn * scale) / m_per_deg_lat, (ve * scale) / m_per_deg_lon


def _estimate_boundary_heading(
    anchors: list[tuple[float, float, float, float]],
    at_end: bool,
    min_span_m: float = 20.0,
) -> tuple[float, float]:
    """Estimate unit `(dlat_per_m, dlon_per_m)` at the start (`at_end=False`) or end (`at_end=True`) of anchors."""
    if len(anchors) < 2:
        return 0.0, 0.0
    if not at_end:
        s0, la0, lo0, _ = anchors[0]
        pick = anchors[-1]
        for anc in anchors[1:]:
            if anc[0] - s0 >= min_span_m:
                pick = anc
                break
        ds = pick[0] - s0
        if ds <= 1.0:
            return 0.0, 0.0
        return _clamp_heading_per_meter((pick[1] - la0) / ds, (pick[2] - lo0) / ds, la0)
    else:
        s1, la1, lo1, _ = anchors[-1]
        pick = anchors[0]
        for anc in reversed(anchors[:-1]):
            if s1 - anc[0] >= min_span_m:
                pick = anc
                break
        ds = s1 - pick[0]
        if ds <= 1.0:
            return 0.0, 0.0
        return _clamp_heading_per_meter((la1 - pick[1]) / ds, (lo1 - pick[2]) / ds, la1)


def integrate_single_clip_telemetry(
    roi_dict: dict[str, Any],
    calibration_json_path: Path | str,
    telemetry_csv_path: Path | str,
    cfg: dict[str, Any] | None = None,
) -> ClipIntegrationResult:
    """Integrate 1 Hz speed series for one clip to emit exact `8.0 m` triggers (prior to session GPS fallback)."""
    cfg = cfg or DEFAULT_CONFIG
    icfg = cfg["integration"]
    step_m = float(icfg["step_distance_m"])
    min_speed_kmh = float(icfg["min_extract_speed_kmh"])
    max_gap_s = float(icfg["max_speed_gap_interp_s"])
    max_dt_s = float(icfg.get("max_frame_dt_s", 4.0))

    stem = str(roi_dict["stem"])
    source_path = str(roi_dict["source_path"])
    fps = float(roi_dict.get("fps", 30.0))
    duration_s = float(roi_dict.get("duration_s", 0.0))
    width = int(roi_dict["width"])
    height = int(roi_dict["height"])
    max_frame_idx = max(0, int(round(duration_s * fps)) - 1) if duration_s > 0 else 10_000_000

    stretch_id, cw_type, session_date, sort_key = parse_stretch_and_session(source_path, stem)

    csv_p = Path(telemetry_csv_path)
    if not csv_p.exists():
        raise FileNotFoundError(f"Telemetry CSV missing for clip {stem}: {csv_p}")

    raw_rows: list[dict[str, Any]] = []
    with csv_p.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            t_val = _parse_optional_float(r.get("timestamp_s"))
            if t_val is None:
                continue
            raw_rows.append(
                {
                    "timestamp_s": t_val,
                    "osd_timestamp": str(r.get("osd_timestamp") or "").strip(),
                    "lat": _parse_optional_float(r.get("lat")),
                    "lon": _parse_optional_float(r.get("lon")),
                    "speed_kmh": _parse_optional_float(r.get("speed_kmh")),
                }
            )

    raw_rows.sort(key=lambda x: x["timestamp_s"])
    n_rows = len(raw_rows)
    if n_rows == 0:
        return ClipIntegrationResult(
            clip_stem=stem,
            source_path=source_path,
            calibration_json_path=str(Path(calibration_json_path).resolve()),
            telemetry_csv_path=str(csv_p.resolve()),
            stretch_id=stretch_id,
            carriageway_type=cw_type,
            session_date=session_date,
            clip_sort_key=sort_key,
            fps=fps,
            duration_s=duration_s,
            width=width,
            height=height,
            total_driven_m=0.0,
            is_parked_clip=True,
            valid_gps_rows=0,
            total_csv_rows=0,
            roi_dict=roi_dict,
        )

    times_s = np.array([r["timestamp_s"] for r in raw_rows], dtype=np.float64)
    bridged_kmh = _bridge_short_speed_gaps(times_s, [r["speed_kmh"] for r in raw_rows], max_gap_s=max_gap_s)
    # Standstill suppression: speeds < min_extract_speed_kmh contribute zero effective motion
    eff_kmh = np.where(bridged_kmh >= min_speed_kmh, bridged_kmh, 0.0)

    s_at_row = np.zeros(n_rows, dtype=np.float64)
    triggers: list[DistanceTrigger] = []
    next_trig_m = step_m
    trig_idx = 0
    min_mps = min_speed_kmh / 3.6

    for i in range(1, n_rows):
        t0, t1 = float(times_s[i - 1]), float(times_s[i])
        dt = t1 - t0
        s0 = float(s_at_row[i - 1])
        if dt <= 0.0 or dt > max_dt_s:
            s_at_row[i] = s0
            continue

        v0_kmh, v1_kmh = float(eff_kmh[i - 1]), float(eff_kmh[i])
        if v0_kmh < min_speed_kmh and v1_kmh < min_speed_kmh:
            # Pure standstill interval: zero distance integration, zero triggers
            s_at_row[i] = s0
            continue

        v0_mps = v0_kmh / 3.6
        v1_mps = v1_kmh / 3.6
        ds = 0.5 * (v0_mps + v1_mps) * dt
        s1 = s0 + ds
        s_at_row[i] = s1

        while next_trig_m <= s1 + 1e-9:
            target_ds = max(0.0, next_trig_m - s0)
            u_off = _solve_ramp_dt(v0_mps, v1_mps, dt, target_ds)
            alpha = u_off / dt if dt > 0 else 0.0
            v_inst_mps = (1.0 - alpha) * v0_mps + alpha * v1_mps

            # Ensure trigger never lands on the stationary side of a start/stop transition ramp
            if v_inst_mps < min_mps:
                if v1_mps >= min_mps > v0_mps and v1_mps > v0_mps:
                    u_min = dt * ((min_mps - v0_mps) / (v1_mps - v0_mps))
                    u_off = max(u_off, min(dt, u_min))
                elif v0_mps >= min_mps > v1_mps and v0_mps > v1_mps:
                    u_max = dt * ((v0_mps - min_mps) / (v0_mps - v1_mps))
                    u_off = min(u_off, max(0.0, u_max))
                alpha = u_off / dt if dt > 0 else 0.0
                v_inst_mps = max(min_mps, (1.0 - alpha) * v0_mps + alpha * v1_mps)

            t_trig = float(np.clip(t0 + u_off, 0.0, max(duration_s, t1)))
            f_idx = int(np.clip(round(t_trig * fps), 0, max_frame_idx))
            osd_ts = raw_rows[i]["osd_timestamp"] if alpha >= 0.5 else raw_rows[i - 1]["osd_timestamp"]
            if not osd_ts:
                osd_ts = raw_rows[i]["osd_timestamp"] or raw_rows[i - 1]["osd_timestamp"]

            trig_idx += 1
            triggers.append(
                DistanceTrigger(
                    clip_stem=stem,
                    stretch_id=stretch_id,
                    carriageway_type=cw_type,
                    session_date=session_date,
                    trigger_index=trig_idx,
                    t_trig_s=round(t_trig, 4),
                    target_frame_idx=f_idx,
                    cum_distance_m=round(next_trig_m, 3),
                    session_cum_distance_m=round(next_trig_m, 3),
                    speed_kmh=round(v_inst_mps * 3.6, 2),
                    osd_timestamp=osd_ts,
                )
            )
            next_trig_m += step_m

    # Collect valid GPS rows & collapse duplicate s_cum_m knots (e.g. stationary start/end rows)
    valid_gps_count = 0
    by_s_bucket: dict[float, list[tuple[float, float, float]]] = defaultdict(list)
    for i, r in enumerate(raw_rows):
        la, lo = r["lat"], r["lon"]
        if _is_valid_gps(la, lo):
            valid_gps_count += 1
            s_key = round(float(s_at_row[i]), 3)
            by_s_bucket[s_key].append((float(la), float(lo), float(times_s[i])))

    gps_anchors: list[tuple[float, float, float, float]] = []
    for s_key in sorted(by_s_bucket.keys()):
        pts = by_s_bucket[s_key]
        med_la = float(np.median([p[0] for p in pts]))
        med_lo = float(np.median([p[1] for p in pts]))
        med_t = float(np.median([p[2] for p in pts]))
        gps_anchors.append((s_key, med_la, med_lo, med_t))

    total_driven_m = float(s_at_row[-1])
    return ClipIntegrationResult(
        clip_stem=stem,
        source_path=source_path,
        calibration_json_path=str(Path(calibration_json_path).resolve()),
        telemetry_csv_path=str(csv_p.resolve()),
        stretch_id=stretch_id,
        carriageway_type=cw_type,
        session_date=session_date,
        clip_sort_key=sort_key,
        fps=fps,
        duration_s=duration_s,
        width=width,
        height=height,
        total_driven_m=round(total_driven_m, 3),
        is_parked_clip=(len(triggers) == 0),
        valid_gps_rows=valid_gps_count,
        total_csv_rows=n_rows,
        roi_dict=roi_dict,
        triggers=triggers,
        gps_anchors=gps_anchors,
    )


def _prune_session_kinematic_outliers(
    sess_clips: list[ClipIntegrationResult],
    clip_offsets: list[float],
) -> None:
    """Filter isolated multi-kilometer OCR GPS outliers across clips in the same patrol session.

    Example caught on `2_Package_III/MCW` (`20260623`): noon white-hood glare caused `'6'` -> `'0'`
    in `77.680 -> 77.080` (`~58 km` jump in `< 500 m` of driving) on `0000022` & `0000024`.
    Any anchor incompatible (`earth_dist > 1.35 * |ds_session| + 2500 m`) with >50% of anchors
    from *other* clips in the same session is physically impossible and removed so the clip
    interpolates cleanly along the verified session distance spine.
    """
    clips_with_anc = [idx for idx, cl in enumerate(sess_clips) if cl.gps_anchors]
    if len(clips_with_anc) < 2:
        return

    all_pts: list[tuple[int, int, float, float, float]] = []  # (clip_idx, anc_idx, s_sess, lat, lon)
    for c_idx in clips_with_anc:
        off = clip_offsets[c_idx]
        for a_idx, (s_loc, la, lo, _t) in enumerate(sess_clips[c_idx].gps_anchors):
            all_pts.append((c_idx, a_idx, off + s_loc, la, lo))

    if len(all_pts) < 4:
        return

    lats = np.array([p[3] for p in all_pts], dtype=np.float64)
    lons = np.array([p[4] for p in all_pts], dtype=np.float64)
    s_arr = np.array([p[2] for p in all_pts], dtype=np.float64)
    c_arr = np.array([p[0] for p in all_pts], dtype=np.int32)

    med_lat = float(np.median(lats))
    med_lon = float(np.median(lons))
    m_lat = 111_132.0
    m_lon = max(1e-3, 111_320.0 * math.cos(math.radians(med_lat)))
    north_m = (lats - med_lat) * m_lat
    east_m = (lons - med_lon) * m_lon

    # Subsample reference points across clips (up to 400 evenly spaced) for O(N) vectorized check
    step_ref = max(1, len(all_pts) // 400)
    ref_n = north_m[::step_ref]
    ref_e = east_m[::step_ref]
    ref_s = s_arr[::step_ref]
    ref_c = c_arr[::step_ref]

    keep_by_clip: dict[int, set[int]] = defaultdict(set)
    for idx_p, (c_idx, a_idx, s_i, _la, _lo) in enumerate(all_pts):
        other_mask = ref_c != c_idx
        if not np.any(other_mask):
            keep_by_clip[c_idx].add(a_idx)
            continue
        dn = north_m[idx_p] - ref_n[other_mask]
        de = east_m[idx_p] - ref_e[other_mask]
        dist_earth = np.hypot(de, dn)
        ds_sess = np.abs(s_i - ref_s[other_mask])
        # Allow generous highway detour/U-turn slack + 2.5 km baseline, rejecting 20..500 km OCR digit jumps
        compat = dist_earth <= (1.35 * ds_sess + 2500.0)
        if float(np.mean(compat)) >= 0.50:
            keep_by_clip[c_idx].add(a_idx)

    # Only apply pruning if at least one clip retains valid consensus anchors
    if not any(len(v) > 0 for v in keep_by_clip.values()):
        return

    for c_idx in clips_with_anc:
        kept_set = keep_by_clip.get(c_idx, set())
        old_anc = sess_clips[c_idx].gps_anchors
        if len(kept_set) < len(old_anc):
            sess_clips[c_idx].gps_anchors = [a for idx_a, a in enumerate(old_anc) if idx_a in kept_set]


def assign_session_gps_to_clips(clips: list[ClipIntegrationResult]) -> None:
    """Assign 100% complete `(lat, lon, gps_source)` across all clip triggers using in-clip distance
    interpolation plus chronological `(stretch_id, session_date)` session-spine fallback.
    """
    by_session: dict[tuple[str, str], list[ClipIntegrationResult]] = defaultdict(list)
    for cl in clips:
        by_session[(cl.stretch_id, cl.session_date)].append(cl)

    for (_stretch_id, _sdate), sess_clips in sorted(by_session.items()):
        sess_clips.sort(key=lambda c: c.clip_sort_key)

        # Build cumulative session distance offset for every clip in chronological order
        sess_offset = 0.0
        clip_offsets: list[float] = []
        for cl in sess_clips:
            clip_offsets.append(sess_offset)
            for tr in cl.triggers:
                tr.session_cum_distance_m = round(sess_offset + tr.cum_distance_m, 3)
            sess_offset += max(cl.total_driven_m, 0.01)

        # Prune physically impossible multi-km OCR GPS digit jumps across the session before building spine
        _prune_session_kinematic_outliers(sess_clips, clip_offsets)
        has_any_csv_anchors = any(len(cl.gps_anchors) > 0 for cl in sess_clips)

        session_anchors: list[tuple[float, float, float, int]] = []  # (s_sess, lat, lon, clip_idx)
        for c_idx, cl in enumerate(sess_clips):
            c_off = clip_offsets[c_idx]
            if cl.gps_anchors:
                for s_loc, la, lo, _t in cl.gps_anchors:
                    session_anchors.append((c_off + s_loc, la, lo, c_idx))
            elif not has_any_csv_anchors:
                # Only fall back to single-frame probe `roi["osd"]` if the entire session lacks CSV GPS rows
                osd = cl.roi_dict.get("osd", {})
                la_o = _parse_optional_float(osd.get("lat"))
                lo_o = _parse_optional_float(osd.get("lon"))
                if _is_valid_gps(la_o, lo_o):
                    mid_s = c_off + 0.5 * cl.total_driven_m
                    session_anchors.append((mid_s, float(la_o), float(lo_o), c_idx))  # type: ignore[arg-type]

        # Deduplicate session_anchors onto strictly increasing s_sess knots
        sess_by_s: dict[float, list[tuple[float, float, int]]] = defaultdict(list)
        for s_v, la, lo, c_i in session_anchors:
            sess_by_s[round(s_v, 3)].append((la, lo, c_i))
        sess_knots_s = np.array(sorted(sess_by_s.keys()), dtype=np.float64)
        sess_knots_lat = np.array([float(np.median([p[0] for p in sess_by_s[k]])) for k in sess_knots_s], dtype=np.float64)
        sess_knots_lon = np.array([float(np.median([p[1] for p in sess_by_s[k]])) for k in sess_knots_s], dtype=np.float64)
        sess_tuple_anchors = [
            (float(s_k), float(la_k), float(lo_k), 0.0)
            for s_k, la_k, lo_k in zip(sess_knots_s, sess_knots_lat, sess_knots_lon)
        ]

        for c_idx, cl in enumerate(sess_clips):
            if not cl.triggers:
                continue
            c_off = clip_offsets[c_idx]
            anc = cl.gps_anchors

            # Case 1: Clip has >= 2 distinct distance GPS anchors -> in-clip distance interpolation
            if len(anc) >= 2 and (anc[-1][0] - anc[0][0]) >= 4.0:
                s_k = np.array([a[0] for a in anc], dtype=np.float64)
                la_k = np.array([a[1] for a in anc], dtype=np.float64)
                lo_k = np.array([a[2] for a in anc], dtype=np.float64)
                hd_start = _estimate_boundary_heading(anc, at_end=False)
                hd_end = _estimate_boundary_heading(anc, at_end=True)

                for tr in cl.triggers:
                    s_q = tr.cum_distance_m
                    if s_k[0] <= s_q <= s_k[-1]:
                        tr.lat = round(float(np.interp(s_q, s_k, la_k)), 6)
                        tr.lon = round(float(np.interp(s_q, s_k, lo_k)), 6)
                        tr.gps_source = "exact_or_interp"
                    elif s_q < s_k[0]:
                        gap_m = float(s_k[0] - s_q)
                        s_sess_q = c_off + s_q
                        # If large leading glare gap and earlier session clip has GPS, interpolate along session spine
                        if gap_m > 80.0 and sess_knots_s.size >= 2 and sess_knots_s[0] <= s_sess_q <= sess_knots_s[-1]:
                            tr.lat = round(float(np.interp(s_sess_q, sess_knots_s, sess_knots_lat)), 6)
                            tr.lon = round(float(np.interp(s_sess_q, sess_knots_s, sess_knots_lon)), 6)
                            tr.gps_source = "session_neighbor_fallback"
                        else:
                            tr.lat = round(float(la_k[0] - hd_start[0] * gap_m), 6)
                            tr.lon = round(float(lo_k[0] - hd_start[1] * gap_m), 6)
                            tr.gps_source = "exact_or_interp"
                    else:
                        gap_m = float(s_q - s_k[-1])
                        s_sess_q = c_off + s_q
                        if gap_m > 80.0 and sess_knots_s.size >= 2 and sess_knots_s[0] <= s_sess_q <= sess_knots_s[-1]:
                            tr.lat = round(float(np.interp(s_sess_q, sess_knots_s, sess_knots_lat)), 6)
                            tr.lon = round(float(np.interp(s_sess_q, sess_knots_s, sess_knots_lon)), 6)
                            tr.gps_source = "session_neighbor_fallback"
                        else:
                            tr.lat = round(float(la_k[-1] + hd_end[0] * gap_m), 6)
                            tr.lon = round(float(lo_k[-1] + hd_end[1] * gap_m), 6)
                            tr.gps_source = "exact_or_interp"
                continue

            # Case 2: Clip has 0 or 1 distance anchor -> Session-Spine Interpolation / Heading Extrapolation
            if sess_knots_s.size >= 2:
                hd_s0 = _estimate_boundary_heading(sess_tuple_anchors, at_end=False)
                hd_s1 = _estimate_boundary_heading(sess_tuple_anchors, at_end=True)
                for tr in cl.triggers:
                    s_sq = c_off + tr.cum_distance_m
                    if sess_knots_s[0] <= s_sq <= sess_knots_s[-1]:
                        tr.lat = round(float(np.interp(s_sq, sess_knots_s, sess_knots_lat)), 6)
                        tr.lon = round(float(np.interp(s_sq, sess_knots_s, sess_knots_lon)), 6)
                    elif s_sq < sess_knots_s[0]:
                        ds_b = float(sess_knots_s[0] - s_sq)
                        tr.lat = round(float(sess_knots_lat[0] - hd_s0[0] * ds_b), 6)
                        tr.lon = round(float(sess_knots_lon[0] - hd_s0[1] * ds_b), 6)
                    else:
                        ds_f = float(s_sq - sess_knots_s[-1])
                        tr.lat = round(float(sess_knots_lat[-1] + hd_s1[0] * ds_f), 6)
                        tr.lon = round(float(sess_knots_lon[-1] + hd_s1[1] * ds_f), 6)
                    tr.gps_source = "exact_or_interp" if len(anc) == 1 else "session_neighbor_fallback"
            elif sess_knots_s.size == 1:
                src_lbl = "exact_or_interp" if len(anc) == 1 else "session_neighbor_fallback"
                for tr in cl.triggers:
                    tr.lat = round(float(sess_knots_lat[0]), 6)
                    tr.lon = round(float(sess_knots_lon[0]), 6)
                    tr.gps_source = src_lbl
            else:
                raise RuntimeError(
                    f"Session ({_stretch_id}, {_sdate}) has zero valid GPS coordinates across all clips; "
                    f"cannot geo-locate clip {cl.clip_stem}."
                )


def load_and_integrate_module1_videos(
    module1_videos_dir: Path | str,
    cfg: dict[str, Any] | None = None,
    clip_stems_filter: set[str] | None = None,
    limit: int | None = None,
) -> list[ClipIntegrationResult]:
    """Load all calibrated video clips from Module 1's output folder and integrate 8.0 m triggers + session GPS.

    Note: Loads ALL session clips first so session-neighbor GPS interpolation remains 100% accurate
    even when `clip_stems_filter` or `limit` selects a subset of clips for decoding!
    """
    cfg = cfg or load_extractor_config()
    vdir = Path(module1_videos_dir)
    manifest_p = vdir / "roi_manifest.json"

    cal_entries: list[tuple[dict[str, Any], Path]] = []
    if manifest_p.exists():
        man = json.loads(manifest_p.read_text(encoding="utf-8"))
        for item in man.get("items", []):
            stem = str(item["stem"])
            cal_p = vdir / f"{stem}_calibration.json"
            if not cal_p.exists():
                matches = list(vdir.rglob(f"{stem}_calibration.json"))
                cal_p = matches[0] if matches else cal_p
            cal_entries.append((item, cal_p))
    else:
        for cal_p in sorted(vdir.rglob("*_calibration.json")):
            cal_entries.append((json.loads(cal_p.read_text(encoding="utf-8")), cal_p))

    all_clips: list[ClipIntegrationResult] = []
    for roi_dict, cal_p in cal_entries:
        stem = str(roi_dict["stem"])
        osd_csv = roi_dict.get("osd", {}).get("telemetry_csv")
        csv_p = vdir / f"{stem}_telemetry.csv"
        if not csv_p.exists() and osd_csv and Path(osd_csv).exists():
            csv_p = Path(osd_csv)
        if not csv_p.exists():
            matches = list(vdir.rglob(f"{stem}_telemetry.csv"))
            if matches:
                csv_p = matches[0]
        res = integrate_single_clip_telemetry(roi_dict, cal_p, csv_p, cfg=cfg)
        all_clips.append(res)

    assign_session_gps_to_clips(all_clips)

    if clip_stems_filter is not None:
        all_clips = [c for c in all_clips if c.clip_stem in clip_stems_filter]
    if limit is not None and limit > 0:
        all_clips = all_clips[:limit]
    return all_clips
