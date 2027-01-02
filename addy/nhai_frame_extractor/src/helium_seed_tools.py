"""`Gemini 4 Helium` Stratified Corridor Seed Exporter, Topological Polygon Cleaner & CVAT Converter.

1. `prepare_helium_seed_pack`:
   - Defaults to **native 2K (`2560x1440`)** zero-copy NTFS hardlinks (`--helium-resolution native`),
     while supporting optional explicit downscaled `--helium-resolution WxH` on demand.
   - Supports arbitrary frame budgets (`--num-train`, `--num-val`, or `--total-frames`) and
     incremental **non-overlapping Round-2+ expansion** (`--exclude-seed-dirs`) with `DINOv2` repulsion.
2. `convert_helium_predictions_to_cvat`:
   - Projects `gemini-4-helium` `0..1000` normalized `[y, x]` vector vertices directly onto each
     frame's native calibration `(W, H)` (`2560x1440`) — NEVER upscaling low-res raster PNGs!
   - Repairs self-intersecting bowtie loops & degenerate `< 18 deg` hairpin vertex spikes via
     topological pruning + rasterize-and-recontour (`cv2.findContours` + `cv2.approxPolyDP` `eps=2.0 px`).
   - Guarantees **100% seed completeness** (`480 / 480` `<image>` entries ordered identically to
     `images_2k/`, pre-populating any failed/missing Helium frame with its exact `SAM 2.1`
     `ignore_region` polygon at `z_order=10`).
   - Exports dual indexed PNG masks (`masks_2560x1440/` & `masks_1024x576/`, `ignore_index=255`),
     native `2560x1440` + side-by-side 2K visual QA overlays, `cvat_review_triage.csv`, and
     `CVAT_CLEANUP_GUIDE.md`.
"""

from __future__ import annotations

import csv
import json
import logging
import math
import os
import re
import shutil
import tarfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any
from xml.dom import minidom

import cv2
import numpy as np

from .dinov2_dedup import compute_dinov2_embeddings_batch, prepare_neutral_cropped_rgb_and_entropy
from .sharp_decoder import decode_coco_rle_mask

logger = logging.getLogger(__name__)

# Canonical 11-class Corridor Segmenter taxonomy (0..10) + ignore_region (255)
CORRIDOR_LABELS_SPEC: tuple[tuple[int, str, str, int], ...] = (
    # (train_id, canonical_name, hex_color, cvat_z_order)
    (0, "ego_carriageway", "#2563eb", 2),
    (1, "opposite_carriageway", "#7c3aed", 2),
    (2, "shoulder_zone", "#ca8a04", 3),
    (3, "median_bed", "#16a34a", 3),
    (4, "kerb_corridor", "#facc15", 5),
    (5, "cc_barrier_corridor", "#f97316", 6),
    (6, "mbcb_corridor", "#06b6d4", 6),
    (7, "pgr_corridor", "#ec4899", 6),
    (8, "footpath_zone", "#a855f7", 4),
    (9, "drain_corridor", "#0ea5e9", 4),
    (10, "sky_background", "#64748b", 0),
    (255, "ignore_region", "#ef4444", 10),
)

CORRIDOR_NAME_TO_SPEC: dict[str, tuple[int, str, str, int]] = {
    spec[1]: spec for spec in CORRIDOR_LABELS_SPEC
}


def _hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


CORRIDOR_ID_TO_BGR: dict[int, tuple[int, int, int]] = {
    tid: _hex_to_bgr(hcol) for tid, _name, hcol, _z in CORRIDOR_LABELS_SPEC
}

CORRIDOR_LABEL_ALIASES: dict[str, str] = {
    "ego_road": "ego_carriageway",
    "main_carriageway": "ego_carriageway",
    "driving_carriageway": "ego_carriageway",
    "carriageway": "ego_carriageway",
    "opposite_road": "opposite_carriageway",
    "oncoming_carriageway": "opposite_carriageway",
    "rhs_carriageway": "opposite_carriageway",
    "shoulder": "shoulder_zone",
    "paved_shoulder": "shoulder_zone",
    "earthen_shoulder": "shoulder_zone",
    "unpaved_shoulder": "shoulder_zone",
    "median": "median_bed",
    "median_plantation": "median_bed",
    "central_verge": "median_bed",
    "kerb": "kerb_corridor",
    "curb": "kerb_corridor",
    "kerb_stone": "kerb_corridor",
    "cc_barrier": "cc_barrier_corridor",
    "concrete_barrier": "cc_barrier_corridor",
    "jersey_barrier": "cc_barrier_corridor",
    "crash_barrier": "cc_barrier_corridor",
    "mbcb": "mbcb_corridor",
    "mbcb_w_beam": "mbcb_corridor",
    "w_beam": "mbcb_corridor",
    "metal_beam_crash_barrier": "mbcb_corridor",
    "guardrail": "mbcb_corridor",
    "pgr": "pgr_corridor",
    "pgr_railing": "pgr_corridor",
    "pedestrian_guardrail": "pgr_corridor",
    "median_fence": "pgr_corridor",
    "railing": "pgr_corridor",
    "footpath": "footpath_zone",
    "sidewalk": "footpath_zone",
    "walkway": "footpath_zone",
    "drain": "drain_corridor",
    "lined_drain": "drain_corridor",
    "open_drain": "drain_corridor",
    "gutter": "drain_corridor",
    "sky": "sky_background",
    "background": "sky_background",
    "sky_and_background": "sky_background",
    "ignore": "ignore_region",
    "ego_vehicle": "ignore_region",
    "ego_mask": "ignore_region",
    "bonnet": "ignore_region",
    "osd": "ignore_region",
}

GUIDE_HIGHLIGHT_COLORS_HEX: dict[int, str] = {
    5: "#00ffdc",
    9: "#00ff3c",
    10: "#00f0ff",
    15: "#00a5ff",
    20: "#006eff",
    25: "#503cff",
    35: "#dc3cff",
    45: "#ff6450",
}

TRIAGE_FLAG_ORDER: tuple[str, ...] = (
    "FAILED_HELIUM",
    "SUSPECT_RE_WALL_AS_CC_BARRIER",
    "UNEXPECTED_UNDIVIDED_OPPOSITE_LANE",
    "SUSPECT_OUTER_OR_SR_MEDIAN_BED",
    "SUSPECT_ISOLATED_SHORT_CC_BARRIER",
    "CHECK_MCW_FOOTPATH",
    "CHECK_SR_DRAIN_OR_FOOTPATH",
    "CHECK_DIVIDED_OPPOSITE_ROAD",
)

RURAL_EXPRESSWAY_MCW_PREFIXES: tuple[str, ...] = (
    "41_delhi_vadodara_mcw",
    "1_pkg_ii",
    "3_pkg_iv",
    "98_ramban",
)

HUMAN_LOCKED_38_INDICES: tuple[int, ...] = (
    0, 20, 29, 30, 32, 33, 34, 35, 79, 141, 150, 166, 205, 206, 244, 284, 287,
    316, 326, 328, 329, 330, 363, 368, 406, 426, 430, 432, 433, 437, 442, 446,
    456, 457, 459, 460, 466, 467,
)


def parse_resolution_spec(spec: str | tuple[int, int] | list[int] | None) -> tuple[int, int] | None:
    """Parse `'native'` / `None` -> `None` (native 2K), or `'WxH'` / `(W, H)` -> `(W, H)`."""
    if spec is None:
        return None
    if isinstance(spec, (tuple, list)):
        if len(spec) == 0:
            return None
        if len(spec) != 2:
            raise ValueError(f"Expected 2-element (W, H) resolution sequence, got: {spec!r}")
        w, h = int(spec[0]), int(spec[1])
        if w <= 0 or h <= 0:
            raise ValueError(f"Invalid non-positive resolution: {(w, h)}")
        return w, h

    s = str(spec).strip().lower()
    if s in ("", "none", "null", "native", "2k", "full", "original"):
        return None
    m = re.fullmatch(r"(\d+)\s*[x×,]\s*(\d+)", s)
    if not m:
        raise ValueError(
            f"Invalid resolution specification {spec!r}; expected 'native' or '<W>x<H>' (e.g. '1024x576')."
        )
    w, h = int(m.group(1)), int(m.group(2))
    if w < 64 or h < 64:
        raise ValueError(f"Resolution {w}x{h} is too small (minimum 64x64).")
    return w, h


def resolve_seed_split_counts(
    num_train: int | None = None,
    num_val: int | None = None,
    total_frames: int | None = None,
    cfg: dict[str, Any] | None = None,
) -> tuple[int, int]:
    """Resolve `(num_train, num_val)` from explicit CLI arguments, `--total-frames` (83.3%/16.7%), or config."""
    hcfg = (cfg or {}).get("helium_seed", {})
    cfg_tr = int(hcfg.get("num_train", 400))
    cfg_va = int(hcfg.get("num_val", 80))
    cfg_tot = max(1, cfg_tr + cfg_va)
    tr_ratio = cfg_tr / float(cfg_tot)  # 400 / 480 = 83.333%

    if total_frames is not None:
        tot = max(0, int(total_frames))
        if num_train is None and num_val is None:
            tr = int(round(tot * tr_ratio))
            va = max(0, tot - tr)
            return tr, va
        if num_train is not None and num_val is None:
            tr = max(0, int(num_train))
            return tr, max(0, tot - tr)
        if num_val is not None and num_train is None:
            va = max(0, int(num_val))
            return max(0, tot - va), va
        return max(0, int(num_train)), max(0, int(num_val))  # type: ignore[arg-type]

    tr_out = cfg_tr if num_train is None else max(0, int(num_train))
    va_out = cfg_va if num_val is None else max(0, int(num_val))
    return tr_out, va_out


def normalize_corridor_label(raw_label: str) -> str | None:
    """Normalize a Helium prediction class name or alias to one of the 12 canonical corridor labels."""
    norm = re.sub(r"[^a-z0-9]+", "_", str(raw_label).strip().lower()).strip("_")
    if norm in CORRIDOR_NAME_TO_SPEC:
        return norm
    if norm in CORRIDOR_LABEL_ALIASES:
        return CORRIDOR_LABEL_ALIASES[norm]
    return None


def build_cvat_corridor_labels_schema() -> list[dict[str, Any]]:
    """Return ready-to-paste CVAT 12-label project JSON schema."""
    return [
        {
            "name": name,
            "color": hex_col,
            "type": "polygon",
            "attributes": [],
        }
        for _tid, name, hex_col, _z in CORRIDOR_LABELS_SPEC
    ]


def _link_or_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _normalize_exclude_paths(exclude_seed_dirs: list[Path | str] | str | None) -> list[Path]:
    if exclude_seed_dirs is None:
        return []
    if isinstance(exclude_seed_dirs, (str, Path)):
        raw_parts = [s.strip() for s in str(exclude_seed_dirs).split(",") if s.strip()]
        return [Path(p) for p in raw_parts]
    out: list[Path] = []
    for item in exclude_seed_dirs:
        for s in str(item).split(","):
            if s.strip():
                out.append(Path(s.strip()))
    return out


def _load_excluded_seed_records(
    exclude_seed_dirs: list[Path | str] | str | None,
) -> tuple[set[str], dict[str, dict[str, Any]], int]:
    """Load all prior `frame_id`s and row metadata from one or more prior `corridor_seed_*` folders or `.jsonl` files."""
    paths = _normalize_exclude_paths(exclude_seed_dirs)
    excluded_ids: set[str] = set()
    prior_meta: dict[str, dict[str, Any]] = {}

    for p in paths:
        if not p.exists():
            raise FileNotFoundError(f"Excluded prior seed path not found: {p}")
        if p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    fid = str(rec["frame_id"])
                    excluded_ids.add(fid)
                    prior_meta[fid] = rec
            continue

        man_p = p / "seed_manifest.jsonl"
        if man_p.exists():
            for line in man_p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    fid = str(rec["frame_id"])
                    excluded_ids.add(fid)
                    prior_meta[fid] = rec
        for sub_name in ("images_2k", "images_helium"):
            sub_d = p / sub_name
            if sub_d.is_dir():
                for jpg in sub_d.glob("*.jpg"):
                    excluded_ids.add(jpg.stem)

    return excluded_ids, prior_meta, len(paths)


def _compute_stratified_split_quotas(
    avail_counts: dict[str, int],
    target_total: int,
    stretch_min_targets: dict[str, int],
) -> dict[str, int]:
    """Allocate `target_total` samples across stretches respecting `avail_counts` & oversampling floors."""
    if target_total <= 0:
        return {st: 0 for st in avail_counts}
    total_avail = sum(avail_counts.values())
    if total_avail <= target_total:
        return dict(avail_counts)

    quotas: dict[str, int] = {st: 0 for st in avail_counts}
    for st, cnt in sorted(avail_counts.items()):
        if cnt > 0 and sum(quotas.values()) < target_total:
            quotas[st] = 1

    for st, floor_q in sorted(stretch_min_targets.items()):
        if st not in avail_counts or floor_q <= quotas[st]:
            continue
        rem_budget = target_total - sum(quotas.values())
        if rem_budget <= 0:
            break
        add = min(rem_budget, avail_counts[st] - quotas[st], floor_q - quotas[st])
        quotas[st] += max(0, add)

    while sum(quotas.values()) < target_total:
        rem = target_total - sum(quotas.values())
        spare = {st: avail_counts[st] - quotas[st] for st in avail_counts if avail_counts[st] > quotas[st]}
        if not spare:
            break
        spare_sum = float(sum(spare.values()))
        progressed = False
        fracs: list[tuple[float, str]] = []
        for st, sp_cnt in sorted(spare.items()):
            exact = rem * (sp_cnt / spare_sum)
            whole = min(sp_cnt, int(exact))
            if whole > 0:
                quotas[st] += whole
                progressed = True
            fracs.append((exact - whole, st))
        rem_after = target_total - sum(quotas.values())
        if rem_after > 0:
            fracs.sort(key=lambda t: (-t[0], t[1]))
            for _fr, st in fracs:
                if rem_after <= 0:
                    break
                if quotas[st] < avail_counts[st]:
                    quotas[st] += 1
                    rem_after -= 1
                    progressed = True
        if not progressed:
            break

    return quotas


def _farthest_point_diversity_indices(
    embs_norm: np.ndarray,
    entropies: np.ndarray,
    cum_dists_m: np.ndarray,
    k: int,
    prior_embs_norm: np.ndarray | None = None,
    prior_cum_dists_m: np.ndarray | None = None,
) -> list[int]:
    """Select `k` maximally diverse frames via greedy DINOv2 cosine farthest-point + spatial distance."""
    n = len(embs_norm)
    if k >= n:
        return list(range(n))
    if k <= 0:
        return []

    has_prior_emb = prior_embs_norm is not None and len(prior_embs_norm) > 0
    has_prior_dist = prior_cum_dists_m is not None and len(prior_cum_dists_m) > 0

    all_d = np.concatenate([cum_dists_m, prior_cum_dists_m]) if has_prior_dist else cum_dists_m  # type: ignore[list-item]
    span_s = max(1.0, float(np.max(all_d) - np.min(all_d)))

    selected: list[int] = []
    chosen_mask = np.zeros(n, dtype=bool)

    if has_prior_emb:
        assert prior_embs_norm is not None
        min_cos_dist = np.min(1.0 - (embs_norm @ prior_embs_norm.T), axis=1).astype(np.float64)
        if has_prior_dist:
            assert prior_cum_dists_m is not None
            min_spatial = (
                np.min(np.abs(cum_dists_m[:, None] - prior_cum_dists_m[None, :]), axis=1) / span_s
            ).astype(np.float64)
        else:
            min_spatial = np.ones(n, dtype=np.float64)

        ent_span = max(1e-6, float(np.max(entropies) - np.min(entropies)))
        norm_ent = (entropies - float(np.min(entropies))) / ent_span
        steps_remaining = k
    else:
        first = int(np.argmax(entropies))
        selected.append(first)
        chosen_mask[first] = True
        min_cos_dist = (1.0 - (embs_norm @ embs_norm[first])).astype(np.float64)
        min_spatial = (np.abs(cum_dists_m - cum_dists_m[first]) / span_s).astype(np.float64)
        norm_ent = np.zeros(n, dtype=np.float64)
        steps_remaining = k - 1

    for _ in range(steps_remaining):
        score = 0.85 * min_cos_dist + 0.15 * np.minimum(min_spatial * 4.0, 1.0) + 0.015 * norm_ent
        score[chosen_mask] = -1e9
        nxt = int(np.argmax(score))
        chosen_mask[nxt] = True
        selected.append(nxt)

        d_cos = 1.0 - (embs_norm @ embs_norm[nxt])
        min_cos_dist = np.minimum(min_cos_dist, d_cos)
        d_sp = np.abs(cum_dists_m - cum_dists_m[nxt]) / span_s
        min_spatial = np.minimum(min_spatial, d_sp)

    return sorted(selected)


def _export_seed_cvat_guides_xml(
    selected_rows: list[dict[str, Any]],
    cal_by_rel_path: dict[str, dict[str, Any]],
    output_xml_path: Path,
    task_name: str = "nhai_corridor_seed_guides",
) -> Path:
    """Write CVAT for Images 1.1 guide XML (`_guide_5m .. _guide_45m` + `_ego_ignore_mask`) for the seed pack."""
    annotations = ET.Element("annotations")
    ET.SubElement(annotations, "version").text = "1.1"
    meta = ET.SubElement(annotations, "meta")
    task = ET.SubElement(meta, "task")
    ET.SubElement(task, "name").text = task_name
    ET.SubElement(task, "size").text = str(len(selected_rows))
    ET.SubElement(task, "mode").text = "annotation"
    ET.SubElement(task, "created").text = datetime.now().isoformat(timespec="seconds")

    labels_el = ET.SubElement(task, "labels")
    lbl_ego = ET.SubElement(labels_el, "label")
    ET.SubElement(lbl_ego, "name").text = "_ego_ignore_mask"
    ET.SubElement(lbl_ego, "color").text = "#ef4444"
    ET.SubElement(lbl_ego, "type").text = "polygon"
    ET.SubElement(lbl_ego, "attributes")

    for d_m, hex_c in sorted(GUIDE_HIGHLIGHT_COLORS_HEX.items()):
        lbl = ET.SubElement(labels_el, "label")
        ET.SubElement(lbl, "name").text = f"_guide_{d_m}m"
        ET.SubElement(lbl, "color").text = hex_c
        ET.SubElement(lbl, "type").text = "polyline"
        ET.SubElement(lbl, "attributes")

    highlight_keys = {f"{d}m" for d in GUIDE_HIGHLIGHT_COLORS_HEX}

    for img_id, row in enumerate(selected_rows):
        cal = cal_by_rel_path[row["calibration_json_rel_path"]]
        W = int(cal["width"])
        H = int(cal["height"])
        fname = f"{row['frame_id']}.jpg"
        img_el = ET.SubElement(
            annotations,
            "image",
            {"id": str(img_id), "name": fname, "width": str(W), "height": str(H)},
        )
        for poly in cal.get("ego_vehicle_mask", {}).get("polygons", []):
            if len(poly) < 3:
                continue
            pts_str = ";".join(f"{float(p[0]):.2f},{float(p[1]):.2f}" for p in poly)
            ET.SubElement(
                img_el,
                "polygon",
                {
                    "label": "_ego_ignore_mask",
                    "source": "auto",
                    "occluded": "0",
                    "points": pts_str,
                    "z_order": "0",
                },
            )
        for key, pts in cal.get("iso_distance_polylines", {}).items():
            if key not in highlight_keys or len(pts) < 2:
                continue
            pts_str = ";".join(f"{float(p[0]):.2f},{float(p[1]):.2f}" for p in pts)
            ET.SubElement(
                img_el,
                "polyline",
                {
                    "label": f"_guide_{key}",
                    "source": "auto",
                    "occluded": "0",
                    "points": pts_str,
                    "z_order": "1",
                },
            )

    raw_xml = ET.tostring(annotations, encoding="utf-8")
    pretty_xml = minidom.parseString(raw_xml).toprettyxml(indent="  ", encoding="utf-8")
    output_xml_path.parent.mkdir(parents=True, exist_ok=True)
    output_xml_path.write_bytes(pretty_xml)
    return output_xml_path


def prepare_helium_seed_pack(
    dataset_dir: Path | str,
    output_dir: Path | str | None = None,
    num_train: int | None = None,
    num_val: int | None = None,
    total_frames: int | None = None,
    helium_resolution: str | tuple[int, int] | None = None,
    exclude_seed_dirs: list[Path | str] | str | None = None,
    append_round: int | str | None = None,
    stretches: list[str] | str | None = None,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Select `num_train + num_val` maximally diverse `train`/`val` frames and export the Helium seed pack."""
    ddir = Path(dataset_dir)
    manifest_p = ddir / "frames_manifest.jsonl"
    if not manifest_p.exists():
        raise FileNotFoundError(f"frames_manifest.jsonl not found in {ddir} — run `split` first.")

    n_tr, n_va = resolve_seed_split_counts(num_train, num_val, total_frames, cfg=cfg)
    excluded_ids, prior_meta_from_seed, n_excl_dirs = _load_excluded_seed_records(exclude_seed_dirs)

    if output_dir is not None:
        out_dir = Path(output_dir)
    elif append_round is not None:
        r_lbl = str(append_round).strip().lstrip("rR") or str(n_excl_dirs + 1)
        out_dir = ddir / f"corridor_seed_{n_tr + n_va}_round{r_lbl}"
    elif n_excl_dirs > 0:
        out_dir = ddir / f"corridor_seed_{n_tr + n_va}_round{n_excl_dirs + 1}"
    else:
        out_dir = ddir / f"corridor_seed_{n_tr + n_va}"

    all_rows = [
        json.loads(line)
        for line in manifest_p.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rows_by_fid = {str(r["frame_id"]): r for r in all_rows}

    prior_rows_by_stretch: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for fid_ex in excluded_ids:
        rec_ex = rows_by_fid.get(fid_ex) or prior_meta_from_seed.get(fid_ex)
        if rec_ex is not None and rec_ex.get("stretch_id"):
            prior_rows_by_stretch[str(rec_ex["stretch_id"])].append(rec_ex)

    eligible_rows = [r for r in all_rows if str(r["frame_id"]) not in excluded_ids]
    stretch_filter: set[str] | None = None
    if stretches is not None:
        raw_st = [stretches] if isinstance(stretches, str) else list(stretches)
        parsed_st = {p.strip() for item in raw_st for p in str(item).split(",") if p.strip()}
        if parsed_st:
            stretch_filter = parsed_st
            avail_st = sorted({str(r.get("stretch_id", "")) for r in all_rows})
            eligible_rows = [r for r in eligible_rows if str(r.get("stretch_id", "")) in stretch_filter]
            if not eligible_rows:
                raise ValueError(
                    f"No eligible frames matched --stretches {sorted(stretch_filter)}. Available stretches: {avail_st}"
                )
    train_rows = [r for r in eligible_rows if r.get("split") == "train"]
    val_rows = [r for r in eligible_rows if r.get("split") == "val"]

    hcfg = (cfg or {}).get("helium_seed", {})
    dcfg = (cfg or {}).get("dinov2_dedup", {})
    res_spec = (
        helium_resolution
        if helium_resolution is not None
        else (hcfg.get("helium_resolution") if hcfg.get("helium_resolution") is not None else hcfg.get("helium_wh"))
    )
    target_wh = parse_resolution_spec(res_spec)
    jpeg_q = int(hcfg.get("helium_jpeg_quality", 92))
    raw_min_quotas: dict[str, int] = {
        str(k): int(v) for k, v in (hcfg.get("stretch_min_quotas") or {}).items()
    }

    req_tot = max(1, n_tr + n_va)
    scale_tot = req_tot / 480.0
    va_share = n_va / float(req_tot)

    tr_by_st: dict[str, list[dict[str, Any]]] = defaultdict(list)
    va_by_st: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in train_rows:
        tr_by_st[str(r["stretch_id"])].append(r)
    for r in val_rows:
        va_by_st[str(r["stretch_id"])].append(r)

    tr_min_q: dict[str, int] = {}
    va_min_q: dict[str, int] = {}
    for st, q_full in raw_min_quotas.items():
        q_scaled = int(round(q_full * scale_tot))
        q_va = min(len(va_by_st.get(st, [])), int(round(q_scaled * va_share)))
        q_tr = min(len(tr_by_st.get(st, [])), max(0, q_scaled - q_va))
        if q_tr + q_va < q_scaled and len(va_by_st.get(st, [])) > q_va:
            q_va = min(len(va_by_st[st]), q_scaled - q_tr)
        tr_min_q[st] = q_tr
        va_min_q[st] = q_va

    tr_quotas = _compute_stratified_split_quotas(
        {st: len(lst) for st, lst in tr_by_st.items()}, n_tr, tr_min_q
    )
    va_quotas = _compute_stratified_split_quotas(
        {st: len(lst) for st, lst in va_by_st.items()}, n_va, va_min_q
    )

    emb_map: dict[str, np.ndarray] = {}
    emb_npz = ddir / "embeddings" / "dinov2_vits14_fp16.npz"
    if emb_npz.exists():
        npz = np.load(emb_npz, allow_pickle=False)
        fids_arr = npz["frame_ids"]
        vecs_arr = npz["embeddings"].astype(np.float32)
        for fid_item, vec in zip(fids_arr.tolist(), vecs_arr):
            emb_map[str(fid_item)] = vec

    cal_cache: dict[str, dict[str, Any]] = {}

    def _get_cal(rel_cal: str) -> dict[str, Any]:
        if rel_cal not in cal_cache:
            cal_cache[rel_cal] = json.loads((ddir / rel_cal).read_text(encoding="utf-8"))
        return cal_cache[rel_cal]

    def _ensure_embeddings_for_bucket(bucket_rows: list[dict[str, Any]]) -> np.ndarray:
        if not bucket_rows:
            return np.zeros((0, 384), dtype=np.float32)
        missing_idxs = [i for i, r in enumerate(bucket_rows) if r["frame_id"] not in emb_map]
        if missing_idxs:
            ew, eh = int(dcfg.get("embed_input_wh", [518, 294])[0]), int(dcfg.get("embed_input_wh", [518, 294])[1])
            ew, eh = max(140, (ew // 14) * 14), max(140, (eh // 14) * 14)
            crops: list[np.ndarray] = []
            valid_miss: list[int] = []
            for idx_m in missing_idxs:
                r = bucket_rows[idx_m]
                img_rel = r.get("image_rel_path")
                img_bgr = cv2.imread(str(ddir / img_rel), cv2.IMREAD_COLOR) if img_rel else None
                if img_bgr is None:
                    emb_map[r["frame_id"]] = np.zeros(384, dtype=np.float32)
                    continue
                cal = _get_cal(r["calibration_json_rel_path"])
                rle = cal.get("ego_vehicle_mask", {}).get("rle", {})
                ego_s = decode_coco_rle_mask(rle, target_wh=(ew, eh)) if rle.get("counts") else np.zeros((eh, ew), dtype=np.uint8)
                v_vp_n = float(r.get("v_vp_norm", 0.58))
                v_bon_n = float(r.get("v_bonnet_norm", 1.0))
                rgb_c, _ = prepare_neutral_cropped_rgb_and_entropy(
                    img_bgr, ego_s, v_vp_n, min(0.88, v_vp_n + 0.10), v_bon_n, embed_wh=(ew, eh)
                )
                crops.append(rgb_c)
                valid_miss.append(idx_m)
            if crops:
                computed = compute_dinov2_embeddings_batch(
                    crops,
                    model_id=str(dcfg.get("model_id", "facebook/dinov2-small")),
                    preferred_device=str(dcfg.get("device", "cuda")),
                    use_fp16=bool(dcfg.get("use_fp16", True)),
                    batch_size=int(dcfg.get("batch_size", 32)),
                )
                for idx_m, vec in zip(valid_miss, computed):
                    emb_map[bucket_rows[idx_m]["frame_id"]] = vec
        mat = np.stack([emb_map[r["frame_id"]] for r in bucket_rows], axis=0).astype(np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        return mat / np.maximum(norms, 1e-8)

    selected_rows: list[dict[str, Any]] = []
    for _split_name, by_st, q_map in (("train", tr_by_st, tr_quotas), ("val", va_by_st, va_quotas)):
        for st in sorted(q_map.keys()):
            k_pick = q_map[st]
            if k_pick <= 0:
                continue
            b_rows = sorted(by_st[st], key=lambda r: (r["parent_clip_stem"], int(r["frame_idx"])))
            embs_b = _ensure_embeddings_for_bucket(b_rows)
            ents_b = np.array([float(r.get("road_edge_entropy", 0.0)) for r in b_rows], dtype=np.float64)
            dists_b = np.array([float(r.get("cum_distance_m", 0.0)) for r in b_rows], dtype=np.float64)

            prior_st_rows = prior_rows_by_stretch.get(st, [])
            if prior_st_rows:
                prior_embs = _ensure_embeddings_for_bucket(prior_st_rows)
                prior_dists = np.array([float(r.get("cum_distance_m", 0.0)) for r in prior_st_rows], dtype=np.float64)
            else:
                prior_embs = None
                prior_dists = None

            picked_idxs = _farthest_point_diversity_indices(
                embs_b,
                ents_b,
                dists_b,
                k=k_pick,
                prior_embs_norm=prior_embs,
                prior_cum_dists_m=prior_dists,
            )
            for pi in picked_idxs:
                selected_rows.append(b_rows[pi])

    # Sort selected_rows alphabetically by filename so `seed_manifest.jsonl`, `cvat_guides.xml`, and `images_2k/` match 1:1
    selected_rows.sort(key=lambda r: f"{r['frame_id']}.jpg")

    img_2k_dir = out_dir / "images_2k"
    img_2k_dir.mkdir(parents=True, exist_ok=True)

    if target_wh is None:
        helium_res_label = "native"
        helium_input_dir = img_2k_dir
        img_resized_dir: Path | None = None
    else:
        hw, hh = target_wh
        helium_res_label = f"{hw}x{hh}"
        img_resized_dir = out_dir / f"images_{hw}x{hh}"
        img_resized_dir.mkdir(parents=True, exist_ok=True)
        helium_input_dir = img_resized_dir

    for row in selected_rows:
        _get_cal(row["calibration_json_rel_path"])
        src_img = ddir / row["image_rel_path"]
        if not src_img.exists():
            raise FileNotFoundError(f"Missing extracted source image: {src_img}")
        fid = str(row["frame_id"])
        assert fid not in excluded_ids, f"Excluded prior seed frame leaked into selection: {fid}"

        _link_or_copy_file(src_img, img_2k_dir / f"{fid}.jpg")

        if img_resized_dir is not None and target_wh is not None:
            bgr = cv2.imread(str(src_img), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(f"Unreadable source image: {src_img}")
            resized = cv2.resize(bgr, (target_wh[0], target_wh[1]), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(img_resized_dir / f"{fid}.jpg"), resized, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_q])

    guides_xml = _export_seed_cvat_guides_xml(
        selected_rows,
        cal_cache,
        out_dir / "cvat_guides.xml",
        task_name=f"nhai_{out_dir.name}_guides",
    )
    labels_json = out_dir / "cvat_corridor_labels.json"
    labels_json.write_text(json.dumps(build_cvat_corridor_labels_schema(), indent=2), encoding="utf-8")

    seed_man_p = out_dir / "seed_manifest.jsonl"
    with seed_man_p.open("w", encoding="utf-8") as fs:
        for r in selected_rows:
            fs.write(json.dumps(r, ensure_ascii=False) + "\n")

    stretch_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"train": 0, "val": 0, "total": 0})
    for r in selected_rows:
        st = str(r["stretch_id"])
        sp = str(r["split"])
        stretch_counts[st][sp] += 1
        stretch_counts[st]["total"] += 1

    summary: dict[str, Any] = {
        "output_dir": str(out_dir),
        "helium_resolution": helium_res_label,
        "helium_input_dir": str(helium_input_dir),
        "images_2k_dir": str(img_2k_dir),
        "requested_train": n_tr,
        "requested_val": n_va,
        "total_selected": len(selected_rows),
        "train_selected": sum(1 for r in selected_rows if r["split"] == "train"),
        "val_selected": sum(1 for r in selected_rows if r["split"] == "val"),
        "excluded_prior_frames": len(excluded_ids),
        "excluded_seed_sources": [str(p) for p in _normalize_exclude_paths(exclude_seed_dirs)],
        "stretches_filter": sorted(stretch_filter) if stretch_filter else None,
        "cvat_guides_xml": str(guides_xml),
        "cvat_corridor_labels_json": str(labels_json),
        "per_stretch": dict(sorted(stretch_counts.items())),
    }
    if img_resized_dir is not None and target_wh is not None:
        summary[f"images_{target_wh[0]}x{target_wh[1]}_dir"] = str(img_resized_dir)

    (out_dir / "seed_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# 2. Topological Self-Intersection / Bowtie & Hairpin Repair (`2560x1440`)
# ---------------------------------------------------------------------------


def _segments_intersect(p1: list[float], p2: list[float], p3: list[float], p4: list[float]) -> bool:
    """Exact 2D closed-segment intersection check (for non-adjacent polygon edges)."""

    def _ccw(a: list[float], b: list[float], c: list[float]) -> float:
        return (c[1] - a[1]) * (b[0] - a[0]) - (b[1] - a[1]) * (c[0] - a[0])

    def _on_seg(a: list[float], b: list[float], p: list[float]) -> bool:
        return (
            min(a[0], b[0]) - 1e-5 <= p[0] <= max(a[0], b[0]) + 1e-5
            and min(a[1], b[1]) - 1e-5 <= p[1] <= max(a[1], b[1]) + 1e-5
        )

    # Bounding-box quick reject
    if max(p1[0], p2[0]) < min(p3[0], p4[0]) - 1e-5 or max(p3[0], p4[0]) < min(p1[0], p2[0]) - 1e-5:
        return False
    if max(p1[1], p2[1]) < min(p3[1], p4[1]) - 1e-5 or max(p3[1], p4[1]) < min(p1[1], p2[1]) - 1e-5:
        return False

    d1 = _ccw(p3, p4, p1)
    d2 = _ccw(p3, p4, p2)
    d3 = _ccw(p1, p2, p3)
    d4 = _ccw(p1, p2, p4)
    if ((d1 > 1e-5 and d2 < -1e-5) or (d1 < -1e-5 and d2 > 1e-5)) and (
        (d3 > 1e-5 and d4 < -1e-5) or (d3 < -1e-5 and d4 > 1e-5)
    ):
        return True
    if abs(d1) <= 1e-5 and _on_seg(p3, p4, p1):
        return True
    if abs(d2) <= 1e-5 and _on_seg(p3, p4, p2):
        return True
    if abs(d3) <= 1e-5 and _on_seg(p1, p2, p3):
        return True
    if abs(d4) <= 1e-5 and _on_seg(p1, p2, p4):
        return True
    return False


def has_polygon_self_intersection(pts_xy: list[list[float]]) -> bool:
    """Return True if any non-adjacent edges of `pts_xy` cross or touch (bowtie / figure-8 loop)."""
    n = len(pts_xy)
    if n < 4:
        return False
    for i in range(n):
        a1 = pts_xy[i]
        a2 = pts_xy[(i + 1) % n]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            if _segments_intersect(a1, a2, pts_xy[j], pts_xy[(j + 1) % n]):
                return True
    return False


def _prune_hairpin_spikes(
    pts_xy: list[list[float]],
    min_interior_angle_deg: float = 18.0,
    max_spike_area_frac: float = 0.06,
) -> tuple[list[list[float]], bool]:
    """Remove duplicate consecutive vertices and `< 18 deg` single-vertex folded needle spikes."""
    pts = [[float(p[0]), float(p[1])] for p in pts_xy]
    cos_thresh = math.cos(math.radians(min_interior_angle_deg))
    changed = False

    for _ in range(24):
        n = len(pts)
        if n < 4:
            break
        tot_area = max(1.0, abs(float(cv2.contourArea(np.asarray(pts, dtype=np.float32)))))
        dropped = False
        for i in range(n):
            p_prev = pts[(i - 1) % n]
            p_cur = pts[i]
            p_next = pts[(i + 1) % n]
            ux, uy = p_prev[0] - p_cur[0], p_prev[1] - p_cur[1]
            vx, vy = p_next[0] - p_cur[0], p_next[1] - p_cur[1]
            nu = math.hypot(ux, uy)
            nv = math.hypot(vx, vy)
            if nu <= 1.5 or nv <= 1.5:
                pts.pop(i)
                dropped = True
                changed = True
                break
            cos_ang = (ux * vx + uy * vy) / (nu * nv)
            tri_area = 0.5 * abs(ux * vy - uy * vx)
            if cos_ang >= cos_thresh and tri_area <= max_spike_area_frac * tot_area:
                pts.pop(i)
                dropped = True
                changed = True
                break
        if not dropped:
            break
    return pts, changed


def repair_polygon_topology_2k(
    pts_xy: list[list[float]],
    width: int = 2560,
    height: int = 1440,
    approx_eps_px: float = 2.0,
) -> tuple[list[list[list[float]]], bool]:
    """Repair self-intersecting bowtie loops and `< 18 deg` hairpin vertex spikes at native `(W, H)`.

    Returns:
        `(clean_polygons_xy_list, was_repaired)` where every returned polygon has `>= 3` vertices,
        `area >= 20 px^2`, and `has_polygon_self_intersection(poly) == False`.
    """
    if len(pts_xy) < 3:
        return [], False

    # Check self-intersection BEFORE hairpin pruning (since figure-8 shoelace signed areas cancel out!)
    raw_self_int = has_polygon_self_intersection(pts_xy)
    if not raw_self_int:
        pts_clean, hp_repaired = _prune_hairpin_spikes(pts_xy, min_interior_angle_deg=18.0)
        if len(pts_clean) < 3:
            return [], hp_repaired
        if not has_polygon_self_intersection(pts_clean):
            if abs(float(cv2.contourArea(np.asarray(pts_clean, dtype=np.float32)))) < 20.0:
                return [], hp_repaired
            return [[[round(p[0], 2), round(p[1], 2)] for p in pts_clean]], hp_repaired

    # Self-intersection detected: rasterize onto (H, W) and sever bowtie pinch points via morphological open!
    W, H = int(width), int(height)
    base_canvas = np.zeros((H, W), dtype=np.uint8)
    arr_i32 = np.round(np.asarray(pts_xy, dtype=np.float64)).astype(np.int32)
    arr_i32[:, 0] = np.clip(arr_i32[:, 0], 0, W - 1)
    arr_i32[:, 1] = np.clip(arr_i32[:, 1], 0, H - 1)
    cv2.fillPoly(base_canvas, [arr_i32], 255)
    if int(np.count_nonzero(base_canvas)) < 20:
        return [], True

    for k_sz in (5, 7, 9, 13):
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
        work = cv2.morphologyEx(base_canvas, cv2.MORPH_OPEN, kern)
        if int(np.count_nonzero(work)) < 20:
            work = base_canvas
        contours, _ = cv2.findContours(work, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        repaired_polys: list[list[list[float]]] = []
        all_clean = True
        for cnt in contours:
            if float(cv2.contourArea(cnt)) < 20.0:
                continue
            accepted_cnt = False
            for eps_try in (approx_eps_px, 1.0, 0.35):
                approx = cv2.approxPolyDP(cnt, float(eps_try), True).reshape(-1, 2).astype(float).tolist()
                approx, _ = _prune_hairpin_spikes(approx, min_interior_angle_deg=14.0)
                if len(approx) < 3:
                    continue
                for p in approx:
                    if p[0] <= 2.0:
                        p[0] = 0.0
                    elif p[0] >= W - 2.0:
                        p[0] = float(W)
                    if p[1] <= 2.0:
                        p[1] = 0.0
                    elif p[1] >= H - 2.0:
                        p[1] = float(H)
                # Deduplicate any adjacent vertices that snapped onto the same border coordinate
                deduped: list[list[float]] = []
                for p in approx:
                    rp = [round(p[0], 2), round(p[1], 2)]
                    if not deduped or math.hypot(rp[0] - deduped[-1][0], rp[1] - deduped[-1][1]) > 0.5:
                        deduped.append(rp)
                if len(deduped) > 2 and math.hypot(deduped[0][0] - deduped[-1][0], deduped[0][1] - deduped[-1][1]) <= 0.5:
                    deduped.pop()
                if len(deduped) >= 3 and not has_polygon_self_intersection(deduped):
                    repaired_polys.append(deduped)
                    accepted_cnt = True
                    break
            if not accepted_cnt:
                all_clean = False
                break

        if all_clean and repaired_polys:
            return repaired_polys, True

    # Ultimate fallback: convex hull of each contour component guarantees 0 self-intersections
    contours, _ = cv2.findContours(base_canvas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    fallback_polys: list[list[list[float]]] = []
    for cnt in contours:
        if float(cv2.contourArea(cnt)) >= 20.0:
            hull = cv2.convexHull(cnt).reshape(-1, 2).astype(float).tolist()
            if len(hull) >= 3:
                fallback_polys.append([[round(p[0], 2), round(p[1], 2)] for p in hull])
    return fallback_polys, True


# ---------------------------------------------------------------------------
# 3. `convert-helium-to-cvat` ([y_0_1000, x_0_1000] -> Native 2K CVAT XML + Dual Masks + QA Triage)
# ---------------------------------------------------------------------------


def _load_helium_predictions_input(
    predictions_path: Path | str,
) -> dict[str, tuple[list[dict[str, Any]], str]]:
    """Load Helium predictions as `{frame_id: (polygons_list, status_str)}` from dir, `.jsonl`, or `.json`."""
    p = Path(predictions_path)
    by_frame: dict[str, tuple[list[dict[str, Any]], str]] = {}

    def _extract_poly_list_and_status(obj: Any) -> tuple[list[dict[str, Any]], str]:
        if isinstance(obj, list):
            return [x for x in obj if isinstance(x, dict)], "OK"
        if isinstance(obj, dict):
            status = str(obj.get("status", "OK")).strip() or "OK"
            for key in ("polygons", "predictions", "annotations", "segments", "items"):
                if isinstance(obj.get(key), list):
                    return [x for x in obj[key] if isinstance(x, dict)], status
            if "error" in obj and status == "OK":
                status = f"FAILED: {obj['error']}"
            try:
                txt = obj["response"]["candidates"][0]["content"]["parts"][0]["text"]
                cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt.strip(), flags=re.MULTILINE)
                polys, _ = _extract_poly_list_and_status(json.loads(cleaned))
                return polys, status
            except Exception:
                pass
            return [], status
        return [], "FAILED"

    def _clean_frame_key(k: str) -> str:
        name = Path(str(k)).name
        for ext in (".jpg", ".jpeg", ".png", ".json"):
            if name.lower().endswith(ext):
                name = name[: -len(ext)]
        return name

    if p.is_dir():
        for jf in sorted(p.glob("*.json")):
            fid = _clean_frame_key(jf.stem)
            by_frame[fid] = _extract_poly_list_and_status(json.loads(jf.read_text(encoding="utf-8")))
        return by_frame

    if p.suffix.lower() == ".jsonl":
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            fid_raw = rec.get("frame_id") or rec.get("image_name") or rec.get("key") or rec.get("image") or rec.get("id")
            if fid_raw:
                by_frame[_clean_frame_key(str(fid_raw))] = _extract_poly_list_and_status(rec)
        return by_frame

    raw = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        if any(isinstance(v, (list, dict)) for v in raw.values()) and not any(
            k in raw for k in ("frame_id", "image_name", "polygons", "predictions")
        ):
            for k, v in raw.items():
                by_frame[_clean_frame_key(k)] = _extract_poly_list_and_status(v)
            return by_frame
        fid_raw = raw.get("frame_id") or raw.get("image_name") or raw.get("image") or p.stem
        by_frame[_clean_frame_key(str(fid_raw))] = _extract_poly_list_and_status(raw)
        return by_frame

    if isinstance(raw, list):
        if raw and isinstance(raw[0], dict) and ("polygon" in raw[0] or "points" in raw[0]):
            by_frame[_clean_frame_key(p.stem)] = _extract_poly_list_and_status(raw)
        else:
            for rec in raw:
                if isinstance(rec, dict):
                    fid_raw = rec.get("frame_id") or rec.get("image_name") or rec.get("image") or rec.get("key")
                    if fid_raw:
                        by_frame[_clean_frame_key(str(fid_raw))] = _extract_poly_list_and_status(rec)
    return by_frame


def convert_helium_yx1000_to_pixel_xy(
    polygon_yx_1000: list[list[float]],
    width: int,
    height: int,
) -> list[list[float]]:
    """Map Gemini `[y_0_1000, x_0_1000]` vertices directly onto native CVAT `[x_px, y_px]`."""
    W = float(width)
    H = float(height)
    pts_xy: list[list[float]] = []
    for pt in polygon_yx_1000:
        if not isinstance(pt, (list, tuple)) or len(pt) < 2:
            continue
        y_norm = float(pt[0])
        x_norm = float(pt[1])
        x_px = float(np.clip(x_norm * W / 1000.0, 0.0, W))
        y_px = float(np.clip(y_norm * H / 1000.0, 0.0, H))
        pts_xy.append([round(x_px, 2), round(y_px, 2)])
    return pts_xy


def filter_ego_block_for_stretch(
    ego_block: dict[str, Any],
    stretch_id: str,
    width: int,
    height: int,
) -> dict[str, Any]:
    """Clean calibrated `ego_vehicle_mask`: drop Ramban corner squiggles & seal hollow bottom-right slits."""
    W, H = int(width), int(height)
    frame_area = float(max(1, W * H))
    raw_polys = ego_block.get("polygons", [])
    if not raw_polys:
        return ego_block

    kept_polys: list[list[list[float]]] = []
    modified = False

    for poly in raw_polys:
        if len(poly) < 3:
            continue
        arr = np.asarray(poly, dtype=np.float64)
        x_min = float(arr[:, 0].min())
        y_min = float(arr[:, 1].min())
        y_max = float(arr[:, 1].max())
        area = abs(float(cv2.contourArea(arr.astype(np.float32))))

        # 1. On hoodless Ramban mountain clips, drop disconnected bottom-right non-OSD corner squiggles
        if stretch_id == "98_ramban_banihal_mcw" and x_min >= 0.58 * W and y_min >= 0.88 * H and (area / frame_area) < 0.025:
            modified = True
            continue

        # 2. On any kept bottom-right corner cowl component (e.g. Badarpur 0000018), close hollow slits
        #    via 9x9 MORPH_CLOSE + bottom-connected external contour fill!
        if x_min >= 0.65 * W and y_max >= 0.85 * H:
            canvas = np.zeros((H, W), dtype=np.uint8)
            pts_i32 = np.round(arr).astype(np.int32)
            pts_i32[:, 0] = np.clip(pts_i32[:, 0], 0, W - 1)
            pts_i32[:, 1] = np.clip(pts_i32[:, 1], 0, H - 1)
            cv2.fillPoly(canvas, [pts_i32], 255)

            kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            closed = cv2.morphologyEx(canvas, cv2.MORPH_CLOSE, kern)

            # Bottom-connected fill: for every column touched by the corner cowl, fill down to H-1 so
            # horizontal/concave slits opening toward the bottom edge are 100% sealed!
            ys_c, xs_c = np.nonzero(closed)
            if len(xs_c) > 0:
                for xc in np.unique(xs_c):
                    yt = int(ys_c[xs_c == xc].min())
                    closed[yt:H, int(xc)] = 255

            contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            filled_polys: list[list[list[float]]] = []
            for cnt in contours:
                if float(cv2.contourArea(cnt)) < 40.0:
                    continue
                approx = cv2.approxPolyDP(cnt, 2.5, True).reshape(-1, 2).astype(float).tolist()
                if len(approx) >= 3:
                    filled_polys.append([[round(float(p[0]), 2), round(float(p[1]), 2)] for p in approx])
            if filled_polys:
                kept_polys.extend(filled_polys)
                modified = True
                continue

        kept_polys.append(poly)

    if not modified:
        return ego_block

    # Clear RLE so rasterization and overlays use the cleaned, slit-free polygons!
    cleaned = dict(ego_block)
    cleaned["polygons"] = kept_polys
    cleaned["rle"] = {}
    return cleaned


def evaluate_frame_cvat_triage(
    status_str: str,
    layered_polys: list[tuple[int, int, str, list[list[float]]]],
    stretch_id: str,
    carriageway_type: str,
    v_vp_px: float,
    height_px: int,
    width_px: int = 2560,
) -> list[str]:
    """Evaluate all automated CVAT human-review triage rules for a converted frame."""
    if status_str.upper() != "OK" or len(layered_polys) == 0:
        return ["FAILED_HELIUM"]

    W = float(max(1, width_px))
    H = float(max(1, height_px))
    present_labels = {canon for _z, _tid, canon, _pts in layered_polys}
    is_sr = carriageway_type.upper() == "SR" or "_sr" in stretch_id.lower()
    flags: list[str] = []

    # 1. Tall vertical flyover retaining (RE) wall mislabeled as ~1 m `cc_barrier_corridor`
    for _z, _tid, canon, pts_xy in layered_polys:
        if canon == "cc_barrier_corridor" and pts_xy:
            ys = [p[1] for p in pts_xy]
            y_min, y_max = min(ys), max(ys)
            if y_min < (v_vp_px - 0.14 * H) and (y_max - y_min) > (0.32 * H):
                flags.append("SUSPECT_RE_WALL_AS_CC_BARRIER")
                break

    # 2. Undivided Ramban mountain stretch unexpectedly emitting `opposite_carriageway`
    if stretch_id == "98_ramban_banihal_mcw" and "opposite_carriageway" in present_labels:
        flags.append("UNEXPECTED_UNDIVIDED_OPPOSITE_LANE")

    # 3. `median_bed` emitted on a Service Road OR on an outer left verge (unenclosed verge)
    if "median_bed" in present_labels:
        suspect_median = is_sr
        if not suspect_median:
            for _z, _tid, canon, pts_xy in layered_polys:
                if canon == "median_bed" and pts_xy:
                    xs = [p[0] for p in pts_xy]
                    if min(xs) <= 0.02 * W and max(xs) <= 0.55 * W:
                        suspect_median = True
                        break
        if suspect_median:
            flags.append("SUSPECT_OUTER_OR_SR_MEDIAN_BED")

    # 4. Compact isolated short `cc_barrier_corridor` box (< 0.14*W wide & non-elongated, e.g. sign or corner buttress)
    for _z, _tid, canon, pts_xy in layered_polys:
        if canon == "cc_barrier_corridor" and pts_xy:
            xs = [p[0] for p in pts_xy]
            ys = [p[1] for p in pts_xy]
            bw = max(xs) - min(xs)
            bh = max(1.0, max(ys) - min(ys))
            if bw < 0.14 * W and (bw / bh) < 2.2:
                flags.append("SUSPECT_ISOLATED_SHORT_CC_BARRIER")
                break

    # 5. `footpath_zone` emitted on rural/expressway MCW stretches (quick 2 s check for unpaved dirt ledges)
    if "footpath_zone" in present_labels and any(
        stretch_id.lower().startswith(pref) for pref in RURAL_EXPRESSWAY_MCW_PREFIXES
    ):
        flags.append("CHECK_MCW_FOOTPATH")

    # 6. Urban service road missing both `drain_corridor` and `footpath_zone`
    if (
        stretch_id == "2_pkg_iii_delhi_meerut_sr"
        and "drain_corridor" not in present_labels
        and "footpath_zone" not in present_labels
    ):
        flags.append("CHECK_SR_DRAIN_OR_FOOTPATH")

    # 7. Divided MCW with median barrier/bed where `opposite_carriageway` is absent
    if (
        carriageway_type.upper() == "MCW"
        and stretch_id != "98_ramban_banihal_mcw"
        and bool(present_labels & {"cc_barrier_corridor", "mbcb_corridor", "median_bed"})
        and "opposite_carriageway" not in present_labels
    ):
        flags.append("CHECK_DIVIDED_OPPOSITE_ROAD")

    return flags


def _triage_priority_and_hint(flags: list[str]) -> tuple[int, str, str]:
    if not flags:
        return 9, "CLEAN", "Auto-verified; no high-risk structural anomalies flagged."
    if "FAILED_HELIUM" in flags:
        return 0, "P0_CRITICAL", "VLM returned 0 semantic polygons. SAM 2.1 ignore_region is preloaded; draw corridor polygons from scratch."
    if "SUSPECT_RE_WALL_AS_CC_BARRIER" in flags:
        return 1, "P1_HIGH", "Tall flyover RE wall (>0.32*H rising above v_vp-0.14*H) labeled cc_barrier_corridor: select wall polygon & press Del (reverts to sky_background) or trim down to ~1m barrier."
    if "UNEXPECTED_UNDIVIDED_OPPOSITE_LANE" in flags:
        return 1, "P1_HIGH", "Undivided 98_ramban_banihal_mcw frame emitted opposite_carriageway: merge into ego_carriageway unless physically separated by a real barrier/median."
    if "SUSPECT_OUTER_OR_SR_MEDIAN_BED" in flags:
        return 1, "P1_HIGH", "median_bed on a service road or outer left verge: delete unenclosed tree/weed buffer to sky_background or relabel earthen verge as shoulder_zone."
    if "SUSPECT_ISOLATED_SHORT_CC_BARRIER" in flags:
        return 2, "P2_MEDIUM", "Compact short cc_barrier_corridor box (<0.14*W wide): check if roadside sign/corner buttress should be deleted or kept."
    if "CHECK_MCW_FOOTPATH" in flags:
        return 2, "P2_MEDIUM", "footpath_zone emitted on rural/expressway MCW: verify raised paved walkway vs unpaved dirt ledge (delete dirt ledge to sky_background)."
    if "CHECK_SR_DRAIN_OR_FOOTPATH" in flags:
        return 2, "P2_MEDIUM", "Delhi-Meerut Service Road has 0 drain_corridor & 0 footpath_zone: inspect left/right roadside edge for RCC covered/open drain or raised footpath."
    return 3, "P3_LOW", "Divided MCW has barrier/median but 0 opposite_carriageway: add opposite_carriageway only if oncoming asphalt is clearly visible over median barrier."


def _rasterize_indexed_mask(
    layered_polys: list[tuple[int, int, str, list[list[float]]]],
    ego_block: dict[str, Any],
    native_wh: tuple[int, int],
    target_wh: tuple[int, int],
    is_failed_frame: bool,
) -> np.ndarray:
    """Rasterize vector polygons directly at `target_wh` (NEVER upscaling from a lower-res raster!)."""
    W, H = int(native_wh[0]), int(native_wh[1])
    mw, mh = int(target_wh[0]), int(target_wh[1])
    sx = mw / float(W)
    sy = mh / float(H)

    # Segmented frames default unannotated upper canvas to `10` (`sky_background`);
    # unannotated `FAILED_HELIUM` frames fill with `255` (`ignore_index`) until human-annotated in CVAT.
    bg_val = 255 if (is_failed_frame or len(layered_polys) == 0) else 10
    idx_mask = np.full((mh, mw), bg_val, dtype=np.uint8)

    for _z_ord, train_id, _canon, pts_xy in layered_polys:
        arr = np.asarray(pts_xy, dtype=np.float64)
        scaled = np.round(np.column_stack([arr[:, 0] * sx, arr[:, 1] * sy])).astype(np.int32)
        cv2.fillPoly(idx_mask, [scaled], int(train_id))

    rle = ego_block.get("rle", {})
    if rle.get("counts"):
        ego_m = decode_coco_rle_mask(rle, target_wh=(mw, mh))
        idx_mask[ego_m > 0] = 255
    else:
        for e_poly in ego_block.get("polygons", []):
            if len(e_poly) >= 3:
                earr = np.asarray(e_poly, dtype=np.float64)
                ep_np = np.round(np.column_stack([earr[:, 0] * sx, earr[:, 1] * sy])).astype(np.int32)
                cv2.fillPoly(idx_mask, [ep_np], 255)
    return idx_mask


def _render_2k_qa_overlay_and_sbs(
    src_img_path: Path,
    mask_2k: np.ndarray,
    layered_polys: list[tuple[int, int, str, list[list[float]]]],
    ego_polys: list[list[list[float]]],
    v_vp_px: float,
    hud_lines: list[str],
    out_overlay_2k_path: Path,
    out_sbs_path: Path | None = None,
) -> None:
    """Render crisp native `2560x1440` QA overlay + optional `2560x720` side-by-side raw-vs-overlay card."""
    raw_bgr = cv2.imread(str(src_img_path), cv2.IMREAD_COLOR)
    if raw_bgr is None:
        return
    H, W = raw_bgr.shape[:2]
    if mask_2k.shape[:2] != (H, W):
        mask_2k = cv2.resize(mask_2k, (W, H), interpolation=cv2.INTER_NEAREST)

    # Alpha-blend semantic corridor classes (leave sky_background=10 natural photo except foreground cutouts)
    color_layer = raw_bgr.copy()
    paint_mask = np.zeros((H, W), dtype=bool)
    for tid, bgr_c in CORRIDOR_ID_TO_BGR.items():
        if tid in (10, 255):
            continue
        sel = mask_2k == tid
        if np.any(sel):
            color_layer[sel] = bgr_c
            paint_mask |= sel

    # Tint SAM 2.1 ego_vehicle_mask (`ignore_index=255`) in unmistakable translucent crimson
    ego_sel = mask_2k == 255
    if np.any(ego_sel):
        color_layer[ego_sel] = (36, 36, 225)
        paint_mask |= ego_sel

    overlay = raw_bgr.copy()
    blended = cv2.addWeighted(raw_bgr, 0.54, color_layer, 0.46, 0.0)
    overlay[paint_mask] = blended[paint_mask]

    # Draw lower-z corridor outlines first, then keep foreground `sky_background` (z=8) vehicle cutouts
    # visually clean on top (so occluded kerb/barrier wireframes never paint yellow/orange bars across cars!)
    fg_cutout_polys = [(z, tid, c, pts) for z, tid, c, pts in layered_polys if c == "sky_background" and z >= 8]
    corridor_polys = [(z, tid, c, pts) for z, tid, c, pts in layered_polys if not (c == "sky_background" and z >= 8)]

    for _z_ord, train_id, _canon, pts_xy in corridor_polys:
        bgr_c = CORRIDOR_ID_TO_BGR.get(train_id, (200, 200, 200))
        cnt = np.round(np.asarray(pts_xy, dtype=np.float64)).astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(overlay, [cnt], isClosed=True, color=bgr_c, thickness=3, lineType=cv2.LINE_AA)
        for pt_v in cnt.reshape(-1, 2):
            cv2.circle(overlay, (int(pt_v[0]), int(pt_v[1])), 4, (255, 255, 255), -1, lineType=cv2.LINE_AA)
            cv2.circle(overlay, (int(pt_v[0]), int(pt_v[1])), 3, bgr_c, -1, lineType=cv2.LINE_AA)

    if fg_cutout_polys:
        cut_mask = np.zeros((H, W), dtype=np.uint8)
        for _z_ord, _tid, _canon, pts_xy in fg_cutout_polys:
            cnt = np.round(np.asarray(pts_xy, dtype=np.float64)).astype(np.int32).reshape((-1, 1, 2))
            cv2.fillPoly(cut_mask, [cnt], 255)
        # Restore crisp un-tinted vehicle pixels inside foreground cutouts (outside ego_mask)
        restore = (cut_mask > 0) & (~ego_sel)
        overlay[restore] = raw_bgr[restore]
        for _z_ord, train_id, _canon, pts_xy in fg_cutout_polys:
            bgr_c = CORRIDOR_ID_TO_BGR.get(train_id, (139, 116, 100))
            cnt = np.round(np.asarray(pts_xy, dtype=np.float64)).astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(overlay, [cnt], isClosed=True, color=bgr_c, thickness=2, lineType=cv2.LINE_AA)
            for pt_v in cnt.reshape(-1, 2):
                cv2.circle(overlay, (int(pt_v[0]), int(pt_v[1])), 3, (255, 255, 255), -1, lineType=cv2.LINE_AA)
                cv2.circle(overlay, (int(pt_v[0]), int(pt_v[1])), 2, bgr_c, -1, lineType=cv2.LINE_AA)

    for e_poly in ego_polys:
        if len(e_poly) >= 3:
            ecnt = np.round(np.asarray(e_poly, dtype=np.float64)).astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(overlay, [ecnt], isClosed=True, color=(40, 40, 255), thickness=3, lineType=cv2.LINE_AA)

    # Dashed horizontal reference at `v_vp` (calibrated horizon pitch reference)
    y_vp = int(np.clip(round(v_vp_px), 0, H - 1))
    for x0 in range(0, W, 36):
        cv2.line(overlay, (x0, y_vp), (min(W - 1, x0 + 20), y_vp), (0, 255, 255), 2, lineType=cv2.LINE_AA)

    # Top-left compact dark HUD banner
    pad = 16
    line_h = 34
    box_h = pad * 2 + line_h * len(hud_lines)
    box_w = min(W - 24, max(980, max(len(s) for s in hud_lines) * 15 + 40))
    sub_hud = overlay[12 : 12 + box_h, 12 : 12 + box_w]
    dark = np.full_like(sub_hud, 18)
    overlay[12 : 12 + box_h, 12 : 12 + box_w] = cv2.addWeighted(sub_hud, 0.25, dark, 0.75, 0.0)
    for idx_l, txt in enumerate(hud_lines):
        col_txt = (120, 235, 255) if idx_l == len(hud_lines) - 1 and "FLAGS:" in txt and "CLEAN" not in txt else (240, 245, 250)
        cv2.putText(
            overlay,
            txt,
            (26, 12 + pad + 24 + idx_l * line_h),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            col_txt,
            2,
            lineType=cv2.LINE_AA,
        )

    out_overlay_2k_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_overlay_2k_path), overlay, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    if out_sbs_path is not None:
        half_w, half_h = 1280, 720
        left_s = cv2.resize(raw_bgr, (half_w, half_h), interpolation=cv2.INTER_AREA)
        right_s = cv2.resize(overlay, (half_w, half_h), interpolation=cv2.INTER_AREA)
        sbs = np.hstack([left_s, right_s])
        cv2.line(sbs, (half_w, 0), (half_w, half_h - 1), (255, 255, 255), 2)
        out_sbs_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_sbs_path), sbs, [int(cv2.IMWRITE_JPEG_QUALITY), 90])


def _write_cvat_cleanup_guide_md(
    guide_md_path: Path,
    triage_rows: list[dict[str, Any]],
    flag_counts: Counter[str],
    total_frames: int,
    repaired_polygons_count: int,
    repaired_frames_count: int,
    seed_dir: Path,
    out_dir: Path,
) -> None:
    """Write `CVAT_CLEANUP_GUIDE.md` with 3-step CVAT import workflow & prioritized annotator checklist."""
    flagged_total = sum(1 for r in triage_rows if r["priority_code"] < 9)
    clean_total = total_frames - flagged_total

    p0_rows = [r for r in triage_rows if "FAILED_HELIUM" in r["flags_list"]]
    p1_rows = [r for r in triage_rows if "SUSPECT_RE_WALL_AS_CC_BARRIER" in r["flags_list"]]

    lines = [
        "# NHAI 11-Class Corridor Seed (`480` Native-2K Frames) — CVAT Import & Fast Human-Review Guide",
        "",
        "## 1. 3-Step CVAT Task Setup & Native-2K Prelabel Import",
        "",
        "1. **Create CVAT Task with the 12-Label Schema:**",
        f"   - In CVAT, click **Create a new task**, switch the Labels editor to **Raw**, and paste the contents of `{seed_dir / 'cvat_corridor_labels.json'}`.",
        f"   - Upload all `{total_frames}` native `2560×1440` images from `{seed_dir / 'images_2k'}` (keep CVAT's default alphabetical sort so `Frame #0 .. #{max(0, total_frames - 1)}` matches `cvat_frame_idx` in `cvat_review_triage.csv` 1-to-1).",
        "2. **Upload Native-2K Helium + `SAM 2.1` Prelabels (`helium_prelabels_cvat.xml`):**",
        f"   - Open the created Task → **Actions → Upload annotations → CVAT 1.1** → select `{out_dir / 'helium_prelabels_cvat.xml'}`.",
        "   - Every frame already has its coarse Helium `ignore_region` replaced with Module 1's exact **`SAM 2.1` `ego_vehicle_mask`** (`ignore_region`, `z_order=10`) and all self-intersecting / hairpin bowtie loops topologically repaired (`eps = 2.0 px` at `2560×1440`). **Do NOT redraw or delete `ignore_region`!**",
        "3. **Work Top-Down Through `cvat_review_triage.csv` (~2 Hours for 2 Annotators):**",
        "   - **Important Canvas Rule:** Unannotated upper pixels (sky, trees, buildings, flyover retaining walls) automatically compile to `sky_background` (`train_id = 10`). Foreground `sky_background` polygons (`z_order = 8`) are dynamic vehicle/obstacle cutouts sitting on top of the road.",
        "   - Export finished annotations from CVAT as **CVAT for images 1.1** XML.",
        "",
        "---",
        "",
        "## 2. Automated QA Triage Summary (`480 / 480` Seed Frames)",
        "",
        f"- **Total Seed Frames in `helium_prelabels_cvat.xml`:** `{total_frames}` (`{clean_total}` clean auto-verified, `{flagged_total}` flagged for targeted review)",
        f"- **Topological Self-Intersection / Hairpin Auto-Repairs Applied:** `{repaired_polygons_count}` polygons across `{repaired_frames_count}` frames (`0` remaining self-intersections)",
        "",
        "| Priority | Triage Flag | Frame Count | Fast CVAT Fix Action |",
        "| :--- | :--- | ---: | :--- |",
        f"| `P0_CRITICAL` | `FAILED_HELIUM` | `{flag_counts.get('FAILED_HELIUM', 0)}` | VLM returned 0 polygons (`SAM 2.1` `ignore_region` is preloaded). Draw corridor polygons from scratch (~90 s). |",
        f"| `P1_HIGH` | `SUSPECT_RE_WALL_AS_CC_BARRIER` | `{flag_counts.get('SUSPECT_RE_WALL_AS_CC_BARRIER', 0)}` | Tall vertical flyover RE wall (`> 0.32*H` rising above `v_vp - 0.14*H`) mislabeled as `cc_barrier_corridor`. Click wall polygon & press **`Del`** (reverts to `sky_background`) or trim top down to ~1 m crash barrier (~10 s). |",
        f"| `P1_HIGH` | `UNEXPECTED_UNDIVIDED_OPPOSITE_LANE` | `{flag_counts.get('UNEXPECTED_UNDIVIDED_OPPOSITE_LANE', 0)}` | Undivided `98_ramban_banihal_mcw` hill road emitted `opposite_carriageway`. Merge into `ego_carriageway` unless physically divided. |",
        f"| `P1_HIGH` | `SUSPECT_OUTER_OR_SR_MEDIAN_BED` | `{flag_counts.get('SUSPECT_OUTER_OR_SR_MEDIAN_BED', 0)}` | `median_bed` on a service road or outer left verge. Delete unenclosed tree/weed buffer to `sky_background` or relabel earthen verge as `shoulder_zone`. |",
        f"| `P2_MEDIUM` | `SUSPECT_ISOLATED_SHORT_CC_BARRIER` | `{flag_counts.get('SUSPECT_ISOLATED_SHORT_CC_BARRIER', 0)}` | Compact isolated `cc_barrier_corridor` box (`< 0.14*W` wide). Verify whether roadside sign/buttress belongs to `cc_barrier_corridor`. |",
        f"| `P2_MEDIUM` | `CHECK_MCW_FOOTPATH` | `{flag_counts.get('CHECK_MCW_FOOTPATH', 0)}` | `footpath_zone` emitted on rural/expressway MCW stretch. Quick 2 s check for raised paved walkway vs unpaved dirt ledge. |",
        f"| `P2_MEDIUM` | `CHECK_SR_DRAIN_OR_FOOTPATH` | `{flag_counts.get('CHECK_SR_DRAIN_OR_FOOTPATH', 0)}` | `2_pkg_iii_delhi_meerut_sr` service road has `0` `drain_corridor` & `0` `footpath_zone`. Add roadside RCC drain or raised footpath if present. |",
        f"| `P3_LOW` | `CHECK_DIVIDED_OPPOSITE_ROAD` | `{flag_counts.get('CHECK_DIVIDED_OPPOSITE_ROAD', 0)}` | Divided `MCW` has median/barrier without `opposite_carriageway`. Add `opposite_carriageway` only if oncoming asphalt is visible over the barrier (~2 s glance). |",
        "",
        "---",
        "",
        "## 3. Immediate `P0_CRITICAL` & `P1_HIGH` Jump List",
        "",
        "### `P0_CRITICAL` — `FAILED_HELIUM`",
    ]
    if p0_rows:
        for r in p0_rows:
            lines.append(f"- **CVAT Frame `#{r['cvat_frame_idx']}`** — `{r['frame_id']}.jpg` (`{r['stretch_id']}`, `{r['split']}`)")
    else:
        lines.append("- None (`0` failed frames).")

    lines.extend(["", "### `P1_HIGH` — `SUSPECT_RE_WALL_AS_CC_BARRIER` (Delete Tall Flyover RE Walls to `sky_background`)"])
    if p1_rows:
        for r in p1_rows:
            lines.append(f"- **CVAT Frame `#{r['cvat_frame_idx']}`** — `{r['frame_id']}.jpg` (`{r['stretch_id']}`, `{r['split']}`)")
    else:
        lines.append("- None.")

    lines.append("")
    guide_md_path.write_text("\n".join(lines), encoding="utf-8")


def convert_helium_predictions_to_cvat(
    predictions_path: Path | str,
    dataset_dir: Path | str,
    output_dir: Path | str,
    mask_wh: tuple[int, int] | None = (1024, 576),
    mask_resolution: str | tuple[int, int] | None = None,
    export_dual_masks: bool = True,
    qa_overlays_mode: str = "flagged",
    images_dir: Path | str | None = None,
    locked_cvat_xml: Path | str | None = None,
    only_predicted: bool = False,
) -> dict[str, Any]:
    """Convert VLM `[y, x]` (`0..1000`) polygons into Native-2K CVAT 1.1 XML, Dual Masks & QA Triage Pack."""
    ddir = Path(dataset_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    explicit_img_dir = Path(images_dir) if images_dir is not None else None
    locked_by_fid = load_locked_cvat_xml(locked_cvat_xml) if locked_cvat_xml is not None else {}

    preds_by_frame = _load_helium_predictions_input(predictions_path)

    # Load frame metadata from seed_manifest.jsonl (preferred for 480/480 completeness) or frames_manifest.jsonl
    seed_man_p = ddir / "seed_manifest.jsonl"
    frame_meta: dict[str, dict[str, Any]] = {}
    has_seed_manifest = seed_man_p.exists()
    if has_seed_manifest:
        for line in seed_man_p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                frame_meta[str(r["frame_id"])] = r
    else:
        for man_name in ("frames_manifest.jsonl", "extracted_raw_manifest.jsonl"):
            mp = ddir / man_name
            if mp.exists():
                for line in mp.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        r = json.loads(line)
                        frame_meta[str(r["frame_id"])] = r
                break

    # Determine canonical `<image>` order:
    # When converting a seed folder (`seed_manifest.jsonl` present), include ALL 480 seed frames
    # ordered identically to `sorted(images_2k/*.jpg)` so `<image id="0..479">` matches CVAT UI!
    if only_predicted:
        ordered_fids = sorted(set(preds_by_frame.keys()) | set(locked_by_fid.keys()), key=lambda fid: f"{fid}.jpg")
    elif has_seed_manifest:
        img2k_dir = ddir / "images_2k"
        if img2k_dir.is_dir():
            img2k_stems = [p.stem for p in sorted(img2k_dir.glob("*.jpg"), key=lambda p: p.name)]
            seen = set(img2k_stems)
            extra_stems = sorted(fid for fid in frame_meta if fid not in seen)
            ordered_fids = img2k_stems + extra_stems
        else:
            ordered_fids = sorted(frame_meta.keys(), key=lambda fid: f"{fid}.jpg")
    else:
        ordered_fids = sorted(preds_by_frame.keys(), key=lambda fid: f"{fid}.jpg")

    pool_root = ddir if (ddir / "calibrations").exists() else ddir.parent
    cal_by_stem: dict[str, dict[str, Any]] = {}
    if (pool_root / "calibrations").exists():
        for cf in sorted((pool_root / "calibrations").glob("*_calibration.json")):
            stem = cf.name[: -len("_calibration.json")]
            cal_by_stem[stem] = json.loads(cf.read_text(encoding="utf-8"))

    def _resolve_cal_for_frame(fid: str) -> dict[str, Any]:
        if fid in frame_meta:
            rel_c = frame_meta[fid].get("calibration_json_rel_path")
            if rel_c and (pool_root / rel_c).exists():
                stem = Path(rel_c).name[: -len("_calibration.json")]
                if stem not in cal_by_stem:
                    cal_by_stem[stem] = json.loads((pool_root / rel_c).read_text(encoding="utf-8"))
                return cal_by_stem[stem]
        clip_stem = fid.split("__f")[0]
        if clip_stem in cal_by_stem:
            return cal_by_stem[clip_stem]
        raise KeyError(f"Could not locate parent clip calibration JSON for frame '{fid}' in {pool_root}")

    def _resolve_src_2k_image(fid: str) -> Path | None:
        if explicit_img_dir is not None:
            cand_ex = explicit_img_dir / f"{fid}.jpg"
            if cand_ex.exists():
                return cand_ex
        p_seed_2k = ddir / "images_2k" / f"{fid}.jpg"
        if p_seed_2k.exists():
            return p_seed_2k
        p_seed480 = pool_root / "corridor_seed_480" / "images_2k" / f"{fid}.jpg"
        if p_seed480.exists():
            return p_seed480
        rel_img = frame_meta.get(fid, {}).get("image_rel_path")
        if rel_img:
            for base in (ddir, pool_root):
                cand = base / rel_img
                if cand.exists():
                    return cand
        return None

    # Resolve single vs dual mask output directories
    explicit_single = mask_resolution is not None and str(mask_resolution).strip().lower() != "dual"
    if explicit_single:
        resolved_mask_wh = parse_resolution_spec(mask_resolution)
        dual_active = False
        if resolved_mask_wh is None:
            primary_masks_dir = out_dir / "masks_native"
            mask_res_label = "native"
        else:
            primary_masks_dir = out_dir / f"masks_{resolved_mask_wh[0]}x{resolved_mask_wh[1]}"
            mask_res_label = f"{resolved_mask_wh[0]}x{resolved_mask_wh[1]}"
        primary_masks_dir.mkdir(parents=True, exist_ok=True)
        masks_2k_dir: Path | None = None
        masks_low_dir: Path | None = primary_masks_dir
    else:
        low_wh = mask_wh if mask_wh is not None else (1024, 576)
        dual_active = bool(export_dual_masks)
        masks_low_dir = out_dir / f"masks_{low_wh[0]}x{low_wh[1]}"
        masks_low_dir.mkdir(parents=True, exist_ok=True)
        primary_masks_dir = masks_low_dir
        if dual_active:
            masks_2k_dir = out_dir / "masks_2560x1440"
            masks_2k_dir.mkdir(parents=True, exist_ok=True)
            mask_res_label = f"dual(2560x1440,{low_wh[0]}x{low_wh[1]})"
        else:
            masks_2k_dir = None
            mask_res_label = f"{low_wh[0]}x{low_wh[1]}"
        resolved_mask_wh = low_wh

    annotations = ET.Element("annotations")
    ET.SubElement(annotations, "version").text = "1.1"
    meta = ET.SubElement(annotations, "meta")
    task = ET.SubElement(meta, "task")
    ET.SubElement(task, "name").text = "nhai_helium_corridor_prelabels_2k"
    ET.SubElement(task, "size").text = str(len(ordered_fids))
    ET.SubElement(task, "mode").text = "annotation"
    ET.SubElement(task, "created").text = datetime.now().isoformat(timespec="seconds")

    labels_el = ET.SubElement(task, "labels")
    for _tid, lname, hex_c, _z in CORRIDOR_LABELS_SPEC:
        lbl = ET.SubElement(labels_el, "label")
        ET.SubElement(lbl, "name").text = lname
        ET.SubElement(lbl, "color").text = hex_c
        ET.SubElement(lbl, "type").text = "polygon"
        ET.SubElement(lbl, "attributes")

    dropped_helium_ignore = 0
    converted_polygons = 0
    repaired_polygons_count = 0
    repaired_frames_count = 0
    failed_frames_count = 0
    locked_frames_preserved = 0
    flag_counts: Counter[str] = Counter()
    triage_rows: list[dict[str, Any]] = []

    qa_mode = str(qa_overlays_mode or "flagged").strip().lower()
    qa_2k_dir = out_dir / "qa_overlays_2k"
    qa_sbs_dir = out_dir / "qa_side_by_side_2k"
    overlay_jobs: list[tuple[Any, ...]] = []

    for img_id, fid in enumerate(ordered_fids):
        cal = _resolve_cal_for_frame(fid)
        W = int(cal["width"])
        H = int(cal["height"])
        v_vp_px = float(cal.get("vanishing_point", {}).get("v", 0.58 * H))

        fmeta = frame_meta.get(fid, {})
        stretch_id = str(fmeta.get("stretch_id", ""))
        cw_type = str(fmeta.get("carriageway_type", "SR" if "_sr" in stretch_id else "MCW"))
        split_lbl = str(fmeta.get("split", ""))

        if fid in preds_by_frame:
            raw_polys, status_str = preds_by_frame[fid]
        else:
            raw_polys, status_str = [], "MISSING_HELIUM_JSON"

        img_el = ET.SubElement(
            annotations,
            "image",
            {"id": str(img_id), "name": f"{fid}.jpg", "width": str(W), "height": str(H)},
        )

        # `(z_order, orig_idx, train_id, canon_label, pts_xy)`
        staged_polys: list[tuple[int, int, int, str, list[list[float]]]] = []
        frame_repaired_polys = 0
        is_locked_frame = fid in locked_by_fid

        if is_locked_frame:
            locked_frames_preserved += 1
            status_str = "OK"
            layered_polys = list(locked_by_fid[fid])
        else:
            if status_str.upper() == "OK":
                for orig_idx, item in enumerate(raw_polys):
                    raw_lbl = str(item.get("label") or item.get("class") or "")
                    canon = normalize_corridor_label(raw_lbl)
                    if canon is None:
                        logger.warning("Skipping unknown Helium label '%s' on %s", raw_lbl, fid)
                        continue
                    if canon == "ignore_region":
                        dropped_helium_ignore += 1
                        continue

                    raw_pts = item.get("polygon") or item.get("points") or []
                    pts_xy_raw = convert_helium_yx1000_to_pixel_xy(raw_pts, W, H)
                    if len(pts_xy_raw) < 3:
                        continue

                    clean_parts, was_repaired = repair_polygon_topology_2k(pts_xy_raw, width=W, height=H, approx_eps_px=2.0)
                    if was_repaired:
                        repaired_polygons_count += 1
                        frame_repaired_polys += 1

                    train_id, _, _, base_z = CORRIDOR_NAME_TO_SPEC[canon]
                    for pts_xy in clean_parts:
                        if canon == "sky_background":
                            xs = [p[0] for p in pts_xy]
                            ys = [p[1] for p in pts_xy]
                            is_full_sky_backdrop = (
                                min(ys) <= 0.02 * H
                                and (max(xs) - min(xs)) >= 0.80 * W
                                and (max(ys) - min(ys)) >= 0.25 * H
                            )
                            # Foreground dynamic vehicle/obstacle cutouts sit ABOVE road & barriers (`z_order = 8`)!
                            z_ord = 0 if is_full_sky_backdrop else 8
                        else:
                            z_ord = base_z
                        staged_polys.append((z_ord, orig_idx, train_id, canon, pts_xy))

            if frame_repaired_polys > 0:
                repaired_frames_count += 1

            staged_polys.sort(key=lambda t: (t[0], t[1]))
            layered_polys = [
                (z_ord, train_id, canon, pts_xy) for z_ord, _oi, train_id, canon, pts_xy in staged_polys
            ]

        ego_block = filter_ego_block_for_stretch(
            cal.get("ego_vehicle_mask", {}), stretch_id=stretch_id, width=W, height=H
        )

        for z_ord, train_id, canon, pts_xy in layered_polys:
            pts_str = ";".join(f"{p[0]:.2f},{p[1]:.2f}" for p in pts_xy)
            ET.SubElement(
                img_el,
                "polygon",
                {
                    "label": canon,
                    "source": "auto",
                    "occluded": "0",
                    "points": pts_str,
                    "z_order": str(z_ord),
                },
            )
            converted_polygons += 1

        # Always stamp Module 1's exact SAM 2.1 `ego_vehicle_mask` (`z_order="10"`) on ALL frames!
        ego_polys_clipped: list[list[list[float]]] = []
        for e_poly in ego_block.get("polygons", []):
            if len(e_poly) < 3:
                continue
            clipped_ep = [
                [round(float(np.clip(p[0], 0.0, W)), 2), round(float(np.clip(p[1], 0.0, H)), 2)]
                for p in e_poly
            ]
            ego_polys_clipped.append(clipped_ep)
            pts_str = ";".join(f"{p[0]:.2f},{p[1]:.2f}" for p in clipped_ep)
            ET.SubElement(
                img_el,
                "polygon",
                {
                    "label": "ignore_region",
                    "source": "auto",
                    "occluded": "0",
                    "points": pts_str,
                    "z_order": "10",
                },
            )

        flags = evaluate_frame_cvat_triage(
            status_str=status_str,
            layered_polys=layered_polys,
            stretch_id=stretch_id,
            carriageway_type=cw_type,
            v_vp_px=v_vp_px,
            height_px=H,
            width_px=W,
        )
        is_failed = "FAILED_HELIUM" in flags
        if is_failed:
            failed_frames_count += 1
        for fl in flags:
            flag_counts[fl] += 1

        # Direct vector-to-raster rendering at BOTH native 2K (2560x1440) and Stage-1 (1024x576)!
        mask_native_2k: np.ndarray | None = None
        if dual_active and masks_2k_dir is not None and masks_low_dir is not None and resolved_mask_wh is not None:
            mask_native_2k = _rasterize_indexed_mask(
                layered_polys, ego_block, native_wh=(W, H), target_wh=(W, H), is_failed_frame=is_failed
            )
            mask_low = _rasterize_indexed_mask(
                layered_polys, ego_block, native_wh=(W, H), target_wh=resolved_mask_wh, is_failed_frame=is_failed
            )
            cv2.imwrite(str(masks_2k_dir / f"{fid}.png"), mask_native_2k, [int(cv2.IMWRITE_PNG_COMPRESSION), 1])
            cv2.imwrite(str(masks_low_dir / f"{fid}.png"), mask_low, [int(cv2.IMWRITE_PNG_COMPRESSION), 1])
        else:
            tgt_wh = (W, H) if resolved_mask_wh is None else resolved_mask_wh
            single_mask = _rasterize_indexed_mask(
                layered_polys, ego_block, native_wh=(W, H), target_wh=tgt_wh, is_failed_frame=is_failed
            )
            cv2.imwrite(str(primary_masks_dir / f"{fid}.png"), single_mask, [int(cv2.IMWRITE_PNG_COMPRESSION), 1])
            if tgt_wh == (W, H):
                mask_native_2k = single_mask

        prio_code, prio_label, action_hint = _triage_priority_and_hint(flags)
        present_cls_sorted = sorted({canon for _z, _tid, canon, _pts in layered_polys})
        triage_rows.append(
            {
                "priority_code": prio_code,
                "priority": prio_label,
                "needs_review": 1 if flags else 0,
                "cvat_frame_idx": img_id,
                "frame_id": fid,
                "image_name": f"{fid}.jpg",
                "stretch_id": stretch_id,
                "carriageway_type": cw_type,
                "split": split_lbl,
                "helium_status": "OK" if not is_failed else status_str[:80],
                "flags": "|".join(flags) if flags else "CLEAN",
                "flags_list": flags,
                "topology_repaired_polygons": frame_repaired_polys,
                "semantic_polygons": len(layered_polys),
                "present_classes": ",".join(present_cls_sorted),
                "action_hint": action_hint,
            }
        )

        # Schedule native 2K QA overlay rendering if requested and source 2K JPEG exists
        want_qa = (
            qa_mode == "all"
            or (qa_mode == "flagged" and (bool(flags) or frame_repaired_polys > 0))
            or (qa_mode == "priority" and prio_code <= 1)
        )
        if want_qa and qa_mode != "none":
            src_2k_p = _resolve_src_2k_image(fid)
            if src_2k_p is not None:
                if mask_native_2k is None:
                    mask_native_2k = _rasterize_indexed_mask(
                        layered_polys, ego_block, native_wh=(W, H), target_wh=(W, H), is_failed_frame=is_failed
                    )
                hud = [
                    f"CVAT #{img_id:03d} | {fid} | {stretch_id} ({cw_type}) | split={split_lbl}",
                    f"Polys={len(layered_polys)} (repaired={frame_repaired_polys}) | classes={','.join(present_cls_sorted) or 'NONE'}",
                    f"FLAGS: {' | '.join(flags) if flags else 'CLEAN (AUTO-OK)'}",
                ]
                sbs_out = (qa_sbs_dir / f"{fid}_sbs.jpg") if bool(flags) else None
                overlay_jobs.append(
                    (
                        src_2k_p,
                        mask_native_2k,
                        layered_polys,
                        ego_polys_clipped,
                        v_vp_px,
                        hud,
                        qa_2k_dir / f"{fid}_overlay.jpg",
                        sbs_out,
                    )
                )

    if overlay_jobs:
        with ThreadPoolExecutor(max_workers=min(6, os.cpu_count() or 4)) as ex:
            list(ex.map(lambda args_t: _render_2k_qa_overlay_and_sbs(*args_t), overlay_jobs))

    xml_out = out_dir / "helium_prelabels_cvat.xml"
    raw_xml = ET.tostring(annotations, encoding="utf-8")
    pretty_xml = minidom.parseString(raw_xml).toprettyxml(indent="  ", encoding="utf-8")
    xml_out.write_bytes(pretty_xml)

    # Sort triage CSV rows so P0_CRITICAL (`FAILED_HELIUM`) and P1_HIGH (`SUSPECT_RE_WALL_AS_CC_BARRIER`) sit at the very top!
    triage_rows.sort(key=lambda r: (int(r["priority_code"]), int(r["cvat_frame_idx"])))
    triage_csv_path = out_dir / "cvat_review_triage.csv"
    csv_cols = [
        "priority",
        "needs_review",
        "cvat_frame_idx",
        "frame_id",
        "image_name",
        "stretch_id",
        "carriageway_type",
        "split",
        "flags",
        "topology_repaired_polygons",
        "semantic_polygons",
        "present_classes",
        "helium_status",
        "action_hint",
    ]
    with triage_csv_path.open("w", encoding="utf-8", newline="") as fc:
        writer = csv.DictWriter(fc, fieldnames=csv_cols)
        writer.writeheader()
        for r in triage_rows:
            writer.writerow({k: r[k] for k in csv_cols})

    guide_md_path = out_dir / "CVAT_CLEANUP_GUIDE.md"
    _write_cvat_cleanup_guide_md(
        guide_md_path=guide_md_path,
        triage_rows=triage_rows,
        flag_counts=flag_counts,
        total_frames=len(ordered_fids),
        repaired_polygons_count=repaired_polygons_count,
        repaired_frames_count=repaired_frames_count,
        seed_dir=ddir,
        out_dir=out_dir,
    )

    triage_summary = {
        "total_seed_frames_in_xml": len(ordered_fids),
        "valid_helium_frames": len(ordered_fids) - failed_frames_count,
        "failed_helium_frames": failed_frames_count,
        "locked_human_frames_preserved": locked_frames_preserved,
        "flagged_review_frames": sum(1 for r in triage_rows if int(r["needs_review"]) == 1),
        "clean_unflagged_frames": sum(1 for r in triage_rows if int(r["needs_review"]) == 0),
        "topology_repaired_polygons": repaired_polygons_count,
        "topology_repaired_frames": repaired_frames_count,
        "flag_counts": {k: int(flag_counts.get(k, 0)) for k in TRIAGE_FLAG_ORDER},
        "qa_overlays_rendered": len(overlay_jobs),
    }
    (out_dir / "conversion_triage_summary.json").write_text(
        json.dumps(triage_summary, indent=2), encoding="utf-8"
    )

    result: dict[str, Any] = {
        "frames_converted": len(ordered_fids),
        "valid_helium_frames": len(ordered_fids) - failed_frames_count,
        "failed_helium_frames": failed_frames_count,
        "locked_human_frames_preserved": locked_frames_preserved,
        "mask_resolution": mask_res_label,
        "semantic_polygons_written": converted_polygons,
        "topology_repaired_polygons": repaired_polygons_count,
        "topology_repaired_frames": repaired_frames_count,
        "helium_ignore_polygons_replaced_with_sam2": dropped_helium_ignore,
        "flag_counts": triage_summary["flag_counts"],
        "flagged_review_frames": triage_summary["flagged_review_frames"],
        "cvat_xml_path": str(xml_out),
        "masks_dir": str(primary_masks_dir),
        "triage_csv_path": str(triage_csv_path),
        "cleanup_guide_md_path": str(guide_md_path),
        "qa_overlays_2k_dir": str(qa_2k_dir) if overlay_jobs else None,
        "qa_side_by_side_dir": str(qa_sbs_dir) if overlay_jobs else None,
    }
    if masks_2k_dir is not None:
        result["masks_2560x1440_dir"] = str(masks_2k_dir)
    if masks_low_dir is not None:
        result["masks_1024x576_dir"] = str(masks_low_dir)
    return result


# ---------------------------------------------------------------------------
# 4. Human-Locked CVAT XML Extraction, Remaining-442 Export & `compile-cvat-xml`
# ---------------------------------------------------------------------------


def _canonical_z_for_polygon(canon: str, pts_xy: list[list[float]], width: int, height: int) -> int:
    """Return canonical CVAT `z_order` (`sky_background` cutouts=8 > barriers=6 > kerb=5 > ... > ignore=10)."""
    if canon == "ignore_region":
        return 10
    if canon == "sky_background":
        xs = [p[0] for p in pts_xy]
        ys = [p[1] for p in pts_xy]
        is_backdrop = min(ys) <= 0.02 * height and (max(xs) - min(xs)) >= 0.80 * width and (max(ys) - min(ys)) >= 0.25 * height
        return 0 if is_backdrop else 8
    return int(CORRIDOR_NAME_TO_SPEC[canon][3])


def _parse_cvat_polygon_points(pts_str: str) -> list[list[float]]:
    pts: list[list[float]] = []
    for pair in pts_str.strip().split(";"):
        pair = pair.strip()
        if not pair:
            continue
        x_s, y_s = pair.split(",")
        pts.append([round(float(x_s), 2), round(float(y_s), 2)])
    return pts


def load_locked_cvat_xml(
    xml_path: Path | str,
) -> dict[str, list[tuple[int, int, str, list[list[float]]]]]:
    """Load a locked CVAT 1.1 XML into `{frame_id: layered_semantic_polys}` with canonical `z_order`."""
    p = Path(xml_path)
    root = ET.parse(p).getroot()
    by_fid: dict[str, list[tuple[int, int, str, list[list[float]]]]] = {}

    for img_el in root.findall("image"):
        fid = Path(img_el.attrib["name"]).stem
        W = int(float(img_el.attrib.get("width", "2560")))
        H = int(float(img_el.attrib.get("height", "1440")))
        staged: list[tuple[int, int, int, str, list[list[float]]]] = []
        for idx, poly_el in enumerate(img_el.findall("polygon")):
            canon = normalize_corridor_label(poly_el.attrib.get("label", ""))
            if canon is None or canon == "ignore_region":
                continue
            pts_xy = _parse_cvat_polygon_points(poly_el.attrib.get("points", ""))
            if len(pts_xy) < 3:
                continue
            z_ord = _canonical_z_for_polygon(canon, pts_xy, W, H)
            tid = int(CORRIDOR_NAME_TO_SPEC[canon][0])
            staged.append((z_ord, idx, tid, canon, pts_xy))
        staged.sort(key=lambda t: (t[0], t[1]))
        by_fid[fid] = [(z, tid, canon, pts) for z, _i, tid, canon, pts in staged]
    return by_fid


def lock_cvat_edits_to_xml(
    source_xml_paths: list[Path | str],
    output_xml_path: Path | str,
    frame_indices: list[int] | tuple[int, ...] = HUMAN_LOCKED_38_INDICES,
    task_name: str = "nhai_human_locked_38_corridor",
) -> dict[str, Any]:
    """Extract edited CVAT frames with canonical `z_order` normalization into a locked CVAT 1.1 XML.

    When multiple `source_xml_paths` are provided, later paths override earlier paths for any overlapping
    frame ID. Every polygon's `z_order` is normalized (`sky_background` cutouts=8 > barriers=6 > kerb=5 > ...).
    """
    want_ids = {int(i) for i in frame_indices}
    selected_by_id: dict[int, ET.Element] = {}
    for sp in source_xml_paths:
        root = ET.parse(Path(sp)).getroot()
        for img_el in root.findall("image"):
            iid = int(img_el.attrib["id"])
            if iid in want_ids:
                selected_by_id[iid] = img_el

    annotations = ET.Element("annotations")
    ET.SubElement(annotations, "version").text = "1.1"
    meta = ET.SubElement(annotations, "meta")
    task = ET.SubElement(meta, "task")
    ET.SubElement(task, "name").text = task_name
    ET.SubElement(task, "size").text = str(len(selected_by_id))
    ET.SubElement(task, "mode").text = "annotation"
    ET.SubElement(task, "created").text = datetime.now().isoformat(timespec="seconds")

    labels_el = ET.SubElement(task, "labels")
    for _tid, lname, hex_c, _z in CORRIDOR_LABELS_SPEC:
        lbl = ET.SubElement(labels_el, "label")
        ET.SubElement(lbl, "name").text = lname
        ET.SubElement(lbl, "color").text = hex_c
        ET.SubElement(lbl, "type").text = "polygon"
        ET.SubElement(lbl, "attributes")

    total_polys = 0
    for iid in sorted(selected_by_id.keys()):
        src_img = selected_by_id[iid]
        W = int(float(src_img.attrib.get("width", "2560")))
        H = int(float(src_img.attrib.get("height", "1440")))
        dst_img = ET.SubElement(
            annotations,
            "image",
            {"id": str(iid), "name": src_img.attrib["name"], "width": str(W), "height": str(H)},
        )
        normalized: list[tuple[int, int, str, list[list[float]]]] = []
        for orig_idx, poly_el in enumerate(src_img.findall("polygon")):
            canon = normalize_corridor_label(poly_el.attrib.get("label", ""))
            if canon is None:
                continue
            pts_xy = _parse_cvat_polygon_points(poly_el.attrib.get("points", ""))
            if len(pts_xy) < 3:
                continue
            clean_parts, _ = repair_polygon_topology_2k(pts_xy, width=W, height=H, approx_eps_px=2.0)
            for part in clean_parts:
                z_ord = _canonical_z_for_polygon(canon, part, W, H)
                normalized.append((z_ord, orig_idx, canon, part))

        normalized.sort(key=lambda t: (t[0], t[1]))
        for z_ord, _oi, canon, part in normalized:
            pts_str = ";".join(f"{p[0]:.2f},{p[1]:.2f}" for p in part)
            ET.SubElement(
                dst_img,
                "polygon",
                {
                    "label": canon,
                    "source": "manual",
                    "occluded": "0",
                    "points": pts_str,
                    "z_order": str(z_ord),
                },
            )
            total_polys += 1

    out_p = Path(output_xml_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    pretty = minidom.parseString(ET.tostring(annotations, encoding="utf-8")).toprettyxml(indent="  ", encoding="utf-8")
    out_p.write_bytes(pretty)
    return {
        "locked_xml_path": str(out_p),
        "frames_locked": len(selected_by_id),
        "requested_frames": len(want_ids),
        "polygons_written": total_polys,
    }


def export_remaining_neon_images(
    seed_dir: Path | str,
    output_dir: Path | str,
    locked_frame_indices: list[int] | tuple[int, ...] = HUMAN_LOCKED_38_INDICES,
) -> dict[str, Any]:
    """Export all non-locked native-2K seed images into `remaining_442_images_2k/` via zero-copy hardlinks."""
    sdir = Path(seed_dir)
    img_dir = sdir / "images_2k"
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_imgs = sorted(img_dir.glob("*.jpg"), key=lambda p: p.name)
    locked_set = {int(i) for i in locked_frame_indices}

    exported = 0
    for idx, src_p in enumerate(all_imgs):
        if idx in locked_set:
            continue
        dst_p = out_dir / src_p.name
        if dst_p.exists():
            dst_p.unlink()
        try:
            os.link(src_p, dst_p)
        except OSError:
            shutil.copy2(src_p, dst_p)
        exported += 1

    return {
        "total_seed_images": len(all_imgs),
        "locked_skipped": len(all_imgs) - exported,
        "remaining_exported": exported,
        "output_dir": str(out_dir),
    }


def compile_cvat_xml_to_training_pack(
    cvat_xml_paths: list[Path | str],
    dataset_dir: Path | str,
    output_dir: Path | str,
    images_dir: Path | str | None = None,
    tar_out: Path | str | None = None,
    teacher_wh: tuple[int, int] = (1280, 720),
    student_wh: tuple[int, int] = (1024, 576),
    val_fallback_frac: float = 0.167,
) -> dict[str, Any]:
    """Compile finalized CVAT 1.1 XML(s) into Teacher (`1280x720`) + Student (`1024x576`) packs + `.tar`."""
    ddir = Path(dataset_dir)
    pool_root = ddir if (ddir / "calibrations").exists() else ddir.parent
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    explicit_img_dir = Path(images_dir) if images_dir is not None else None

    # Load train/val split metadata from seed_manifest.jsonl or frames_manifest.jsonl
    split_by_fid: dict[str, str] = {}
    rel_img_by_fid: dict[str, str] = {}
    for man_path in (
        ddir / "seed_manifest.jsonl",
        pool_root / "corridor_seed_480" / "seed_manifest.jsonl",
        ddir / "frames_manifest.jsonl",
        pool_root / "frames_manifest.jsonl",
    ):
        if man_path.exists():
            for line in man_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                fid = str(r["frame_id"])
                if fid not in split_by_fid and r.get("split"):
                    split_by_fid[fid] = str(r["split"]).strip().lower()
                if fid not in rel_img_by_fid and r.get("image_rel_path"):
                    rel_img_by_fid[fid] = str(r["image_rel_path"])

    # Merge CVAT XMLs (later XML overrides earlier XML for the same frame name)
    merged_imgs: dict[str, ET.Element] = {}
    for xp in cvat_xml_paths:
        root = ET.parse(Path(xp)).getroot()
        for img_el in root.findall("image"):
            fid = Path(img_el.attrib["name"]).stem
            merged_imgs[fid] = img_el

    def _find_img(fid: str) -> Path | None:
        if explicit_img_dir is not None and (explicit_img_dir / f"{fid}.jpg").exists():
            return explicit_img_dir / f"{fid}.jpg"
        for cand in (
            ddir / "images_2k" / f"{fid}.jpg",
            pool_root / "corridor_seed_480" / "images_2k" / f"{fid}.jpg",
        ):
            if cand.exists():
                return cand
        rel = rel_img_by_fid.get(fid)
        if rel:
            for base in (ddir, pool_root):
                if (base / rel).exists():
                    return base / rel
        return None

    tw, th = int(teacher_wh[0]), int(teacher_wh[1])
    sw, sh = int(student_wh[0]), int(student_wh[1])
    for sub in (
        f"images_{tw}x{th}/train",
        f"images_{tw}x{th}/val",
        f"masks_{tw}x{th}/train",
        f"masks_{tw}x{th}/val",
        f"images_{sw}x{sh}/train",
        f"images_{sw}x{sh}/val",
        f"masks_{sw}x{sh}/train",
        f"masks_{sw}x{sh}/val",
    ):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    sorted_fids = sorted(merged_imgs.keys())
    pixel_counts: dict[str, Counter[int]] = {"train": Counter(), "val": Counter(), "total": Counter()}
    frame_presence: dict[str, Counter[int]] = {"train": Counter(), "val": Counter(), "total": Counter()}
    split_counts: Counter[str] = Counter()
    skipped_missing_img: list[str] = []

    for idx_f, fid in enumerate(sorted_fids):
        img_el = merged_imgs[fid]
        src_img_p = _find_img(fid)
        if src_img_p is None:
            skipped_missing_img.append(fid)
            continue
        raw_bgr = cv2.imread(str(src_img_p), cv2.IMREAD_COLOR)
        if raw_bgr is None:
            skipped_missing_img.append(fid)
            continue

        W = int(float(img_el.attrib.get("width", str(raw_bgr.shape[1]))))
        H = int(float(img_el.attrib.get("height", str(raw_bgr.shape[0]))))

        split = split_by_fid.get(fid, "")
        if split not in ("train", "val"):
            # Deterministic fallback split when compiling ad-hoc XMLs without manifest
            stride_val = max(2, int(round(1.0 / max(val_fallback_frac, 0.05))))
            split = "val" if (idx_f % stride_val == 0) else "train"

        staged_sem: list[tuple[int, int, int, str, list[list[float]]]] = []
        ego_polys: list[list[list[float]]] = []
        for orig_idx, poly_el in enumerate(img_el.findall("polygon")):
            canon = normalize_corridor_label(poly_el.attrib.get("label", ""))
            if canon is None:
                continue
            pts_xy = _parse_cvat_polygon_points(poly_el.attrib.get("points", ""))
            if len(pts_xy) < 3:
                continue
            if canon == "ignore_region":
                ego_polys.append(pts_xy)
                continue
            z_ord = _canonical_z_for_polygon(canon, pts_xy, W, H)
            tid = int(CORRIDOR_NAME_TO_SPEC[canon][0])
            staged_sem.append((z_ord, orig_idx, tid, canon, pts_xy))

        staged_sem.sort(key=lambda t: (t[0], t[1]))
        layered_sem = [(z, tid, canon, pts) for z, _oi, tid, canon, pts in staged_sem]
        ego_block = {"polygons": ego_polys, "rle": {}}
        is_failed = len(layered_sem) == 0

        mask_teacher = _rasterize_indexed_mask(layered_sem, ego_block, native_wh=(W, H), target_wh=(tw, th), is_failed_frame=is_failed)
        mask_student = _rasterize_indexed_mask(layered_sem, ego_block, native_wh=(W, H), target_wh=(sw, sh), is_failed_frame=is_failed)

        img_teacher = cv2.resize(raw_bgr, (tw, th), interpolation=cv2.INTER_AREA)
        img_student = cv2.resize(raw_bgr, (sw, sh), interpolation=cv2.INTER_AREA)

        cv2.imwrite(str(out_dir / f"images_{tw}x{th}" / split / f"{fid}.jpg"), img_teacher, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        cv2.imwrite(str(out_dir / f"masks_{tw}x{th}" / split / f"{fid}.png"), mask_teacher, [int(cv2.IMWRITE_PNG_COMPRESSION), 1])
        cv2.imwrite(str(out_dir / f"images_{sw}x{sh}" / split / f"{fid}.jpg"), img_student, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        cv2.imwrite(str(out_dir / f"masks_{sw}x{sh}" / split / f"{fid}.png"), mask_student, [int(cv2.IMWRITE_PNG_COMPRESSION), 1])

        split_counts[split] += 1
        vals, cnts = np.unique(mask_teacher, return_counts=True)
        for v, c in zip(vals.tolist(), cnts.tolist()):
            pixel_counts[split][int(v)] += int(c)
            pixel_counts["total"][int(v)] += int(c)
            frame_presence[split][int(v)] += 1
            frame_presence["total"][int(v)] += 1

    # Compute per-class pixel fractions and inverse-log class weights (excluding ignore_index=255)
    valid_total_px = sum(c for k, c in pixel_counts["total"].items() if k != 255)
    class_stats: dict[str, Any] = {}
    for tid, lname, _hex_c, _z in CORRIDOR_LABELS_SPEC:
        tot_px = int(pixel_counts["total"].get(tid, 0))
        frac = (tot_px / float(max(1, valid_total_px))) if tid != 255 else (
            tot_px / float(max(1, valid_total_px + tot_px))
        )
        inv_log_w = (1.0 / math.log(1.02 + frac)) if (tid != 255 and tot_px > 0) else 0.0
        class_stats[lname] = {
            "train_id": tid,
            "pixels_total": tot_px,
            "pixels_train": int(pixel_counts["train"].get(tid, 0)),
            "pixels_val": int(pixel_counts["val"].get(tid, 0)),
            "pixel_fraction": round(frac, 6),
            "frames_total": int(frame_presence["total"].get(tid, 0)),
            "frames_train": int(frame_presence["train"].get(tid, 0)),
            "frames_val": int(frame_presence["val"].get(tid, 0)),
            "suggested_inv_log_weight": round(inv_log_w, 4),
        }

    stats_payload = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "source_xmls": [str(p) for p in cvat_xml_paths],
        "teacher_resolution": f"{tw}x{th}",
        "student_resolution": f"{sw}x{sh}",
        "frames_compiled": int(split_counts["train"] + split_counts["val"]),
        "train_frames": int(split_counts["train"]),
        "val_frames": int(split_counts["val"]),
        "skipped_missing_images": skipped_missing_img,
        "classes": class_stats,
    }
    stats_path = out_dir / "dataset_class_stats.json"
    stats_path.write_text(json.dumps(stats_payload, indent=2), encoding="utf-8")

    # Write uncompressed `.tar` archive for fast Colab A100 upload/extraction
    tar_path = Path(tar_out) if tar_out is not None else out_dir.with_suffix(".tar")
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "w") as tf:
        tf.add(out_dir, arcname=out_dir.name)

    return {
        "output_dir": str(out_dir),
        "tar_path": str(tar_path),
        "stats_path": str(stats_path),
        "frames_compiled": stats_payload["frames_compiled"],
        "train_frames": stats_payload["train_frames"],
        "val_frames": stats_payload["val_frames"],
        "skipped_missing_images": len(skipped_missing_img),
    }
