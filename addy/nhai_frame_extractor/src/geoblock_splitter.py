"""Leak-Free `2.0 km` Spatial Geo-Block Splitter & Zero-Leakage Dataset Manifest Builder.

Prevents spatial data leakage across all 150 highway videos + 493 `rfp_merged` Golden Holdout images:
1. Locks `data/rfp_merged` (`493` frames) strictly into `test` (Golden Holdout) and assigns any
   extracted video sub-block within `500 m` of an `rfp_merged` GPS coordinate strictly to `test`
   (isolating the `[500 m, 650 m)` transition ring as the `150 m` spatial buffer).
2. Projects `(lat, lon)` into metric local tangent-plane `(east_m, north_m)` & 3D WGS84 ECEF meters,
   merges co-located/parallel `MCW` + `SR` and opposite-direction passes into unified highway
   corridors, and slices along 1D corridor chainage into connected `2.0 km` spatial geo-blocks.
3. Allocates clean `2.0 km` geo-blocks via stratified group splitting across all 7 stretches toward
   `80% train / 10% val / 10% test`, drops/isolates a strict `150 m` buffer gap at all `train <-> val`
   and `train <-> test` block transitions, and asserts `min_dist(train, val | test | rfp_merged) >= 150 m`.
"""

from __future__ import annotations

import csv
import json
import logging
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

logger = logging.getLogger(__name__)

EARTH_RADIUS_M = 6_371_008.8

MANIFEST_COLUMNS: tuple[str, ...] = (
    "frame_id",
    "image_rel_path",
    "parent_clip_stem",
    "calibration_json_rel_path",
    "stretch_id",
    "carriageway_type",
    "frame_idx",
    "timestamp_s",
    "osd_timestamp",
    "speed_kmh",
    "cum_distance_m",
    "lat",
    "lon",
    "gps_source",
    "geoblock_id",
    "split",
    "sharpness_score",
    "road_edge_entropy",
    "v_vp_norm",
    "h_cam_m",
    "v_bonnet_norm",
)


def latlon_to_local_enu_m(
    lats_deg: np.ndarray,
    lons_deg: np.ndarray,
    lat0_deg: float | None = None,
    lon0_deg: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Project `(lat, lon)` degrees into local metric tangent-plane `(east_m, north_m)`."""
    lats = np.asarray(lats_deg, dtype=np.float64)
    lons = np.asarray(lons_deg, dtype=np.float64)
    if lats.size == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    la0 = float(np.median(lats)) if lat0_deg is None else float(lat0_deg)
    lo0 = float(np.median(lons)) if lon0_deg is None else float(lon0_deg)
    dlat_rad = np.radians(lats - la0)
    dlon_rad = np.radians(lons - lo0)
    north_m = EARTH_RADIUS_M * dlat_rad
    east_m = EARTH_RADIUS_M * math.cos(math.radians(la0)) * dlon_rad
    return east_m, north_m


def latlon_to_ecef_sphere_m(lats_deg: np.ndarray, lons_deg: np.ndarray) -> np.ndarray:
    """Map `(lat, lon)` onto 3D spherical Cartesian `(X, Y, Z)` in meters for exact `<15 ms` `cKDTree` queries."""
    lats_r = np.radians(np.asarray(lats_deg, dtype=np.float64))
    lons_r = np.radians(np.asarray(lons_deg, dtype=np.float64))
    cos_lat = np.cos(lats_r)
    x = EARTH_RADIUS_M * cos_lat * np.cos(lons_r)
    y = EARTH_RADIUS_M * cos_lat * np.sin(lons_r)
    z = EARTH_RADIUS_M * np.sin(lats_r)
    return np.column_stack([x, y, z])


def chord_to_arc_m(chord_m: np.ndarray | float) -> np.ndarray | float:
    """Convert 3D chord distance on `EARTH_RADIUS_M` sphere to exact great-circle surface arc distance (m)."""
    c = np.asarray(chord_m, dtype=np.float64)
    ratio = np.clip(c / (2.0 * EARTH_RADIUS_M), 0.0, 1.0)
    arc = 2.0 * EARTH_RADIUS_M * np.arcsin(ratio)
    return float(arc) if np.ndim(chord_m) == 0 else arc


def min_cross_set_gps_distance_m(
    lats_a: np.ndarray,
    lons_a: np.ndarray,
    lats_b: np.ndarray,
    lons_b: np.ndarray,
) -> float | None:
    """Exact minimum pairwise great-circle GPS distance (m) between point set A and point set B."""
    if len(lats_a) == 0 or len(lats_b) == 0:
        return None
    xyz_a = latlon_to_ecef_sphere_m(lats_a, lons_a)
    xyz_b = latlon_to_ecef_sphere_m(lats_b, lons_b)
    tree_b = cKDTree(xyz_b)
    d_chord, _ = tree_b.query(xyz_a, k=1)
    return float(chord_to_arc_m(float(np.min(d_chord))))


def load_rfp_merged_gps_points(
    rfp_merged_source: Path | str | list[tuple[float, float]] | list[dict[str, Any]] | None,
) -> tuple[int, np.ndarray, np.ndarray]:
    """Load `(total_rfp_holdout_count, valid_lats, valid_lons)` from Module 1's `rfp_merged_full` output."""
    if rfp_merged_source is None:
        return 0, np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    if isinstance(rfp_merged_source, list):
        lats_l: list[float] = []
        lons_l: list[float] = []
        for item in rfp_merged_source:
            if isinstance(item, (tuple, list)) and len(item) >= 2:
                la, lo = float(item[0]), float(item[1])
                if math.isfinite(la) and math.isfinite(lo) and abs(la) >= 5.0:
                    lats_l.append(la)
                    lons_l.append(lo)
            elif isinstance(item, dict):
                osd = item.get("osd", item)
                la = osd.get("lat")
                lo = osd.get("lon")
                if la is not None and lo is not None and math.isfinite(float(la)) and math.isfinite(float(lo)):
                    lats_l.append(float(la))
                    lons_l.append(float(lo))
        return len(rfp_merged_source), np.asarray(lats_l, dtype=np.float64), np.asarray(lons_l, dtype=np.float64)

    p = Path(rfp_merged_source)
    if p.is_dir():
        man_p = p / "roi_manifest.json"
        if man_p.exists():
            items = json.loads(man_p.read_text(encoding="utf-8")).get("items", [])
        else:
            items = [json.loads(jf.read_text(encoding="utf-8")) for jf in sorted(p.glob("*_roi.json"))]
    elif p.is_file():
        data = json.loads(p.read_text(encoding="utf-8"))
        items = data.get("items", data) if isinstance(data, dict) else data
    else:
        return 0, np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    return load_rfp_merged_gps_points(items)


def _compute_1d_corridor_chainage_m(east_m: np.ndarray, north_m: np.ndarray) -> np.ndarray:
    """Project a connected 2D highway corridor `(east_m, north_m)` onto 1D metric chainage `[0 .. L_m]`.

    Uses piecewise polyline arc-length along 1st-PCA-ordered `250 m` spatial anchor bins so both straight
    expressways and winding mountain switchbacks (`98_Ramban_Banihal`) measure true road distance.
    """
    n = east_m.size
    if n <= 1:
        return np.zeros(n, dtype=np.float64)

    pts = np.column_stack([east_m - np.mean(east_m), north_m - np.mean(north_m)])
    _, _, vt = np.linalg.svd(pts, full_matrices=False)
    proj1 = pts @ vt[0]
    proj1 -= float(np.min(proj1))
    span1 = float(np.max(proj1))
    if span1 < 50.0:
        return proj1

    # Build smooth 1D backbone nodes every ~250 m along principal axis to capture curved highway arc length
    n_knots = max(2, min(80, int(math.ceil(span1 / 250.0)) + 1))
    edges = np.linspace(0.0, span1 + 1e-6, n_knots + 1)
    knots_xy: list[np.ndarray] = []
    for k in range(n_knots):
        sel = (proj1 >= edges[k]) & (proj1 < edges[k + 1])
        if np.any(sel):
            knots_xy.append(np.array([float(np.median(pts[sel, 0])), float(np.median(pts[sel, 1]))]))

    if len(knots_xy) < 2:
        return proj1

    backbone = np.vstack(knots_xy)  # (K, 2)
    seg_vecs = backbone[1:] - backbone[:-1]  # (K-1, 2)
    seg_lens = np.hypot(seg_vecs[:, 0], seg_vecs[:, 1])
    cum_s = np.concatenate(([0.0], np.cumsum(seg_lens)))

    # Project every point onto its nearest backbone segment
    best_dist2 = np.full(n, np.inf, dtype=np.float64)
    best_chain = np.zeros(n, dtype=np.float64)
    for k in range(len(seg_lens)):
        slen = float(seg_lens[k])
        a = backbone[k]
        if slen < 1e-6:
            d2 = (pts[:, 0] - a[0]) ** 2 + (pts[:, 1] - a[1]) ** 2
            t_proj = np.zeros(n, dtype=np.float64)
        else:
            v = seg_vecs[k]
            rel = pts - a[None, :]
            t_proj = np.clip((rel @ v) / (slen * slen), 0.0, 1.0)
            closest = a[None, :] + t_proj[:, None] * v[None, :]
            d2 = np.sum((pts - closest) ** 2, axis=1)
        improved = d2 < best_dist2
        best_dist2 = np.where(improved, d2, best_dist2)
        best_chain = np.where(improved, cum_s[k] + t_proj * slen, best_chain)

    return best_chain - float(np.min(best_chain))


def _connected_spatial_components(xyz_m: np.ndarray, link_radius_m: float = 2400.0) -> np.ndarray:
    """Find connected geographic highway components within `link_radius_m` using sparse `cKDTree` graph."""
    n = len(xyz_m)
    if n == 0:
        return np.zeros(0, dtype=np.int32)
    if n == 1:
        return np.zeros(1, dtype=np.int32)
    tree = cKDTree(xyz_m)
    pairs = tree.query_pairs(r=float(link_radius_m), output_type="ndarray")
    if len(pairs) == 0:
        return np.arange(n, dtype=np.int32)
    rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
    cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
    data = np.ones(rows.size, dtype=np.uint8)
    graph = csr_matrix((data, (rows, cols)), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    return labels.astype(np.int32)


def assign_spatial_geoblocks_and_splits(
    raw_frames: list[dict[str, Any]],
    rfp_merged_source: Path | str | list[Any] | None = None,
    cfg: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Cluster frames into `2.0 km` spatial geo-blocks, lock `rfp_merged` (`<= 500 m`) to `test`,
    stratify `80/10/10` across all highway stretches, and enforce `>= 150 m` Train-to-Val/Test buffer gap.

    Returns:
        `(active_manifest_frames, buffer_excluded_frames, split_summary_dict)`
    """
    gcfg = (cfg or {}).get("geoblock_splitter", {})
    block_len_m = float(gcfg.get("block_length_m", 2000.0))
    buffer_m = float(gcfg.get("buffer_gap_m", 150.0))
    rfp_rad_m = float(gcfg.get("rfp_overlap_radius_m", 500.0))
    val_ratio = float(gcfg.get("val_ratio", 0.10))
    test_ratio = float(gcfg.get("test_ratio", 0.10))

    rfp_total_count, rfp_lats, rfp_lons = load_rfp_merged_gps_points(rfp_merged_source)

    if not raw_frames:
        empty_summary = {
            "total_extracted_frames": 0,
            "active_frames": 0,
            "buffer_excluded_frames": 0,
            "rfp_merged_holdout_frames": rfp_total_count,
            "rfp_merged_valid_gps_frames": int(rfp_lats.size),
            "splits": {"train": 0, "val": 0, "test": 0},
            "min_train_to_val_gps_m": None,
            "min_train_to_test_gps_m": None,
            "min_train_to_rfp_merged_gps_m": None,
            "per_stretch": {},
        }
        return [], [], empty_summary

    frames = [dict(f) for f in raw_frames]
    n_all = len(frames)
    lats_all = np.array([float(f["lat"]) for f in frames], dtype=np.float64)
    lons_all = np.array([float(f["lon"]) for f in frames], dtype=np.float64)
    xyz_all = latlon_to_ecef_sphere_m(lats_all, lons_all)

    # Step 1: Query distance from every video frame to `rfp_merged` Golden Holdout GPS coordinates
    if rfp_lats.size > 0:
        rfp_tree = cKDTree(latlon_to_ecef_sphere_m(rfp_lats, rfp_lons))
        d_rfp_chord, _ = rfp_tree.query(xyz_all, k=1)
        dist_to_rfp_m = np.asarray(chord_to_arc_m(d_rfp_chord), dtype=np.float64)
    else:
        dist_to_rfp_m = np.full(n_all, np.inf, dtype=np.float64)

    rfp_test_mask = dist_to_rfp_m <= rfp_rad_m
    rfp_buffer_mask = (dist_to_rfp_m > rfp_rad_m) & (dist_to_rfp_m < (rfp_rad_m + buffer_m))
    clean_mask = ~(rfp_test_mask | rfp_buffer_mask)

    # Assign 2.0 km spatial geo-block IDs to `rfp_overlap` test frames
    rfp_idxs = np.flatnonzero(rfp_test_mask)
    if rfp_idxs.size > 0:
        rfp_comps = _connected_spatial_components(xyz_all[rfp_idxs], link_radius_m=max(2400.0, block_len_m * 1.2))
        for comp_id in np.unique(rfp_comps):
            sub = rfp_idxs[rfp_comps == comp_id]
            e_m, n_m = latlon_to_local_enu_m(lats_all[sub], lons_all[sub])
            chain_m = _compute_1d_corridor_chainage_m(e_m, n_m)
            bins = np.floor(chain_m / max(block_len_m, 100.0)).astype(int)
            for idx_f, b_i in zip(sub.tolist(), bins.tolist()):
                frames[idx_f]["geoblock_id"] = f"gb_rfp_{int(comp_id):02d}_{int(b_i):03d}"
                frames[idx_f]["split"] = "test"
                frames[idx_f]["_split_locked"] = "rfp_overlap_test"

    # Mark upfront `[500m, 650m)` rfp transition halo frames as buffer-isolated
    for idx_b in np.flatnonzero(rfp_buffer_mask).tolist():
        frames[idx_b]["geoblock_id"] = "gb_buffer_rfp_halo"
        frames[idx_b]["split"] = "buffer"
        frames[idx_b]["_buffer_reason"] = "within_150m_of_rfp_overlap_test_zone"

    # Step 2: Cluster clean (`> 650 m` from rfp_merged) frames into connected `2.0 km` highway geo-blocks
    # Note: Clustering in 3D geographic space merges parallel `MCW` + `SR` and opposite-direction passes!
    clean_idxs = np.flatnonzero(clean_mask)
    block_to_indices: dict[str, list[int]] = defaultdict(list)
    block_chain_order: dict[str, tuple[int, float]] = {}

    if clean_idxs.size > 0:
        clean_comps = _connected_spatial_components(xyz_all[clean_idxs], link_radius_m=max(2400.0, block_len_m * 1.2))
        # Count total clean span per stretch to know if a small corridor (e.g. Badarpur or 1-clip test)
        # needs sub-2km proportional slicing to populate train + val (+ test if no rfp_overlap)
        stretch_has_rfp_test: dict[str, bool] = defaultdict(bool)
        for i_r in rfp_idxs.tolist():
            stretch_has_rfp_test[str(frames[i_r]["stretch_id"])] = True

        comp_spans_by_stretch: dict[str, list[float]] = defaultdict(list)
        comp_cache: list[tuple[int, np.ndarray, np.ndarray, str]] = []
        for comp_id in np.unique(clean_comps):
            sub = clean_idxs[clean_comps == comp_id]
            e_m, n_m = latlon_to_local_enu_m(lats_all[sub], lons_all[sub])
            chain_m = _compute_1d_corridor_chainage_m(e_m, n_m)
            dom_stretch = Counter(str(frames[i]["stretch_id"]) for i in sub.tolist()).most_common(1)[0][0]
            span_m = float(np.max(chain_m)) if chain_m.size else 0.0
            comp_spans_by_stretch[dom_stretch].append(span_m)
            comp_cache.append((int(comp_id), sub, chain_m, dom_stretch))

        for comp_id, sub, chain_m, dom_stretch in comp_cache:
            span_m = float(np.max(chain_m)) if chain_m.size else 0.0
            est_std_blocks = sum(max(1, int(math.ceil(sp / block_len_m))) for sp in comp_spans_by_stretch[dom_stretch])
            need_min_blocks = 2 if stretch_has_rfp_test[dom_stretch] else 3

            # Use standard 2.0 km blocks whenever stretch has >= need_min_blocks;
            # on compact stretches/subset runs, slice into 3 blocks (>= 740m) or 2 blocks (>= 410m)
            # so train & val (& test) remain spatially separated by >= 150m!
            eff_block_len = block_len_m
            if est_std_blocks < need_min_blocks and span_m >= (need_min_blocks * 145.0 + (need_min_blocks - 1) * buffer_m):
                eff_block_len = max(200.0, span_m / float(need_min_blocks + 0.20))
            elif est_std_blocks < 2 and span_m >= (2 * 130.0 + buffer_m):
                eff_block_len = max(180.0, span_m / 2.20)

            bins = np.floor(chain_m / max(eff_block_len, 100.0)).astype(int)
            for idx_f, b_i, ch_v in zip(sub.tolist(), bins.tolist(), chain_m.tolist()):
                gid = f"gb_{comp_id:02d}_{int(b_i):03d}"
                frames[idx_f]["geoblock_id"] = gid
                block_to_indices[gid].append(idx_f)
                if gid not in block_chain_order:
                    block_chain_order[gid] = (comp_id, float(ch_v))
                else:
                    prev_c, prev_ch = block_chain_order[gid]
                    block_chain_order[gid] = (prev_c, min(prev_ch, float(ch_v)))

    # Step 3: Joint Multi-Stretch Stratified `80 / 10 / 10` (`train / val / test`) Geo-Block Assignment
    # Accounts for co-located parallel corridors (e.g. `MCW` + `SR` sharing the same 2.0 km spatial block)
    # so neither carriageway gets over-allocated to `val` or `test`.
    all_gids = sorted(block_to_indices.keys(), key=lambda g: block_chain_order[g])
    block_st_counts: dict[str, dict[str, int]] = {}
    for g in all_gids:
        cnt_g: dict[str, int] = Counter(str(frames[i]["stretch_id"]) for i in block_to_indices[g])
        block_st_counts[g] = dict(cnt_g)

    total_by_stretch = Counter(str(f["stretch_id"]) for f in frames if f.get("split") != "buffer")
    rfp_test_by_stretch = Counter(str(frames[i]["stretch_id"]) for i in rfp_idxs.tolist())
    all_stretches = sorted(total_by_stretch.keys())

    want_val: dict[str, float] = {
        st: max(1.0, val_ratio * float(total_by_stretch[st])) for st in all_stretches
    }
    want_extra_test: dict[str, float] = {
        st: max(0.0, test_ratio * float(total_by_stretch[st]) - float(rfp_test_by_stretch[st]))
        for st in all_stretches
    }

    assigned: dict[str, str] = {g: "train" for g in all_gids}
    cur_val: dict[str, float] = {st: 0.0 for st in all_stretches}
    cur_extra_test: dict[str, float] = {st: 0.0 for st in all_stretches}

    # Group blocks per stretch (every block touching stretch `st`) to check single-block stretches
    stretches_blocks: dict[str, list[str]] = {
        st: [g for g in all_gids if block_st_counts[g].get(st, 0) > 0] for st in all_stretches
    }

    def _can_take_from_train(cand_g: str) -> bool:
        # Never drain the last remaining `train` block of any stretch!
        for st_k, c_k in block_st_counts[cand_g].items():
            if c_k <= 0:
                continue
            rem_train_blocks = sum(
                1 for g_other in stretches_blocks[st_k] if g_other != cand_g and assigned[g_other] == "train"
            )
            if rem_train_blocks < 1:
                return False
        return True

    def _assign_block(g_pick: str, split_lbl: str) -> None:
        assigned[g_pick] = split_lbl
        for st_k, c_k in block_st_counts[g_pick].items():
            if split_lbl == "val":
                cur_val[st_k] += float(c_k)
            elif split_lbl == "test":
                cur_extra_test[st_k] += float(c_k)

    # 3A. Ensure every stretch with zero `rfp_overlap` test frames and >= 3 blocks gets a clean `test` block first
    for st in all_stretches:
        if rfp_test_by_stretch[st] > 0 or cur_extra_test[st] > 0:
            continue
        st_gids = stretches_blocks[st]
        if len(st_gids) < 3:
            continue
        cands = [g for g in st_gids if assigned[g] == "train" and _can_take_from_train(g)]
        if not cands:
            continue
        # Pick interior-leaning block closest to want_extra_test[st] without overshooting co-located stretches
        best_g = min(
            cands,
            key=lambda g: sum(
                ((cur_extra_test[s2] + block_st_counts[g].get(s2, 0) - want_extra_test[s2]) / max(10.0, float(total_by_stretch[s2]))) ** 2
                for s2 in all_stretches
            ),
        )
        _assign_block(best_g, "test")

    # 3B. Ensure every stretch with >= 2 clean blocks has at least 1 `val` block
    for st in all_stretches:
        if cur_val[st] > 0:
            continue
        st_gids = stretches_blocks[st]
        if len(st_gids) < 2:
            continue
        cands = [g for g in st_gids if assigned[g] == "train" and _can_take_from_train(g)]
        if not cands:
            continue
        best_g = min(
            cands,
            key=lambda g: sum(
                ((cur_val[s2] + block_st_counts[g].get(s2, 0) - want_val[s2]) / max(10.0, float(total_by_stretch[s2]))) ** 2
                for s2 in all_stretches
            ),
        )
        _assign_block(best_g, "val")

    # 3C. Greedily add `val` and `test` blocks while doing so strictly reduces global multi-stretch relative L2 error
    def _global_split_loss(val_map: dict[str, float], ext_test_map: dict[str, float]) -> float:
        loss = 0.0
        for st_k in all_stretches:
            denom = max(20.0, float(total_by_stretch[st_k]))
            dv = (val_map[st_k] - want_val[st_k]) / denom
            # Penalize over-allocating val slightly more than under-allocating to protect >=80% train
            w_v = 1.35 if dv > 0 else 1.0
            loss += w_v * (dv * dv)
            if want_extra_test[st_k] > 0:
                dt = (ext_test_map[st_k] - want_extra_test[st_k]) / denom
                w_t = 1.35 if dt > 0 else 1.0
                loss += w_t * (dt * dt)
        return loss

    while True:
        base_loss = _global_split_loss(cur_val, cur_extra_test)
        best_step: tuple[float, str, str] | None = None  # (new_loss, gid, split_lbl)
        for idx_g, g in enumerate(all_gids):
            if assigned[g] != "train" or not _can_take_from_train(g):
                continue
            # Small boundary-transition penalty if neighbors are already non-train of different split
            adj_hold = sum(
                1
                for nb in (idx_g - 1, idx_g + 1)
                if 0 <= nb < len(all_gids)
                and block_chain_order[all_gids[nb]][0] == block_chain_order[g][0]
                and assigned[all_gids[nb]] != "train"
            )
            pen = 0.0008 * (1 if adj_hold == 0 else 0)

            # Try assigning `g` to `val`
            trial_val = dict(cur_val)
            for st_k, c_k in block_st_counts[g].items():
                trial_val[st_k] += float(c_k)
            l_val = _global_split_loss(trial_val, cur_extra_test) + pen
            if l_val + 1e-6 < base_loss and (best_step is None or l_val < best_step[0]):
                best_step = (l_val, g, "val")

            # Try assigning `g` to `test` (only if at least one touched stretch still wants extra test frames)
            if any(want_extra_test[st_k] > cur_extra_test[st_k] for st_k in block_st_counts[g]):
                trial_te = dict(cur_extra_test)
                for st_k, c_k in block_st_counts[g].items():
                    trial_te[st_k] += float(c_k)
                l_te = _global_split_loss(cur_val, trial_te) + pen
                if l_te + 1e-6 < base_loss and (best_step is None or l_te < best_step[0]):
                    best_step = (l_te, g, "test")

        if best_step is None:
            break
        _assign_block(best_step[1], best_step[2])

    for g, sp_lbl in assigned.items():
        for idx_f in block_to_indices[g]:
            frames[idx_f]["split"] = sp_lbl

    # Step 4: Enforce Hard `>= 150.0 m` Spatial Buffer Gap at ALL Train <-> Val and Train <-> Test Transitions!
    val_idxs = [i for i, f in enumerate(frames) if f.get("split") == "val"]
    test_idxs = [i for i, f in enumerate(frames) if f.get("split") == "test"]

    holdout_xyz_parts: list[np.ndarray] = []
    if val_idxs:
        holdout_xyz_parts.append(xyz_all[val_idxs])
    if test_idxs:
        holdout_xyz_parts.append(xyz_all[test_idxs])
    if rfp_lats.size > 0:
        holdout_xyz_parts.append(latlon_to_ecef_sphere_m(rfp_lats, rfp_lons))

    if holdout_xyz_parts:
        hold_tree = cKDTree(np.vstack(holdout_xyz_parts))
        for i, f in enumerate(frames):
            if f.get("split") != "train":
                continue
            d_ch, _ = hold_tree.query(xyz_all[i], k=1)
            d_arc = float(chord_to_arc_m(float(d_ch)))
            if d_arc < buffer_m:
                f["split"] = "buffer"
                f["_buffer_reason"] = f"train_within_{d_arc:.1f}m_of_val_or_test"

    active_frames: list[dict[str, Any]] = []
    buffer_frames: list[dict[str, Any]] = []
    for f in frames:
        f_clean = {k: v for k, v in f.items() if not k.startswith("_")}
        if f.get("split") == "buffer":
            f_clean["buffer_reason"] = f.get("_buffer_reason", "boundary_buffer_150m")
            buffer_frames.append(f_clean)
        else:
            assert f_clean["split"] in ("train", "val", "test"), f"Unexpected split={f_clean.get('split')}"
            active_frames.append(f_clean)

    # Step 5: Mandatory Zero-Leakage Geodesic Distance Verification (`must be >= 150.0 m`)
    tr_f = [f for f in active_frames if f["split"] == "train"]
    va_f = [f for f in active_frames if f["split"] == "val"]
    te_f = [f for f in active_frames if f["split"] == "test"]

    tr_la = np.array([float(f["lat"]) for f in tr_f], dtype=np.float64)
    tr_lo = np.array([float(f["lon"]) for f in tr_f], dtype=np.float64)
    va_la = np.array([float(f["lat"]) for f in va_f], dtype=np.float64)
    va_lo = np.array([float(f["lon"]) for f in va_f], dtype=np.float64)
    te_la = np.array([float(f["lat"]) for f in te_f], dtype=np.float64)
    te_lo = np.array([float(f["lon"]) for f in te_f], dtype=np.float64)

    all_te_la = np.concatenate([te_la, rfp_lats]) if rfp_lats.size > 0 else te_la
    all_te_lo = np.concatenate([te_lo, rfp_lons]) if rfp_lons.size > 0 else te_lo

    min_tr_val = min_cross_set_gps_distance_m(tr_la, tr_lo, va_la, va_lo)
    min_tr_test = min_cross_set_gps_distance_m(tr_la, tr_lo, all_te_la, all_te_lo)
    min_tr_rfp = min_cross_set_gps_distance_m(tr_la, tr_lo, rfp_lats, rfp_lons)

    if min_tr_val is not None and min_tr_val < buffer_m - 1e-3:
        raise AssertionError(f"Spatial leakage detected! min(Train, Val) = {min_tr_val:.2f} m < {buffer_m:.1f} m")
    if min_tr_test is not None and min_tr_test < buffer_m - 1e-3:
        raise AssertionError(f"Spatial leakage detected! min(Train, Test/RFP) = {min_tr_test:.2f} m < {buffer_m:.1f} m")

    per_stretch: dict[str, dict[str, int]] = defaultdict(lambda: {"train": 0, "val": 0, "test": 0, "buffer": 0, "geoblocks": 0})
    gbs_per_stretch: dict[str, set[str]] = defaultdict(set)
    for f in active_frames:
        st = str(f["stretch_id"])
        per_stretch[st][str(f["split"])] += 1
        gbs_per_stretch[st].add(str(f["geoblock_id"]))
    for f in buffer_frames:
        per_stretch[str(f["stretch_id"])]["buffer"] += 1
    for st, gset in gbs_per_stretch.items():
        per_stretch[st]["geoblocks"] = len(gset)

    n_act = max(1, len(active_frames))
    summary = {
        "total_extracted_frames": n_all,
        "active_frames": len(active_frames),
        "buffer_excluded_frames": len(buffer_frames),
        "rfp_merged_holdout_frames": rfp_total_count,
        "rfp_merged_valid_gps_frames": int(rfp_lats.size),
        "rfp_overlap_locked_video_frames": int(rfp_idxs.size),
        "block_length_m": block_len_m,
        "buffer_gap_m": buffer_m,
        "rfp_overlap_radius_m": rfp_rad_m,
        "splits": {
            "train": len(tr_f),
            "val": len(va_f),
            "test": len(te_f),
            "train_pct": round(100.0 * len(tr_f) / n_act, 2),
            "val_pct": round(100.0 * len(va_f) / n_act, 2),
            "test_pct": round(100.0 * len(te_f) / n_act, 2),
        },
        "min_train_to_val_gps_m": round(min_tr_val, 2) if min_tr_val is not None else None,
        "min_train_to_test_gps_m": round(min_tr_test, 2) if min_tr_test is not None else None,
        "min_train_to_rfp_merged_gps_m": round(min_tr_rfp, 2) if min_tr_rfp is not None else None,
        "unique_geoblocks": len({str(f["geoblock_id"]) for f in active_frames}),
        "per_stretch": dict(sorted(per_stretch.items())),
    }
    return active_frames, buffer_frames, summary


def write_dataset_manifests_and_report(
    dataset_dir: Path | str,
    active_frames: list[dict[str, Any]],
    buffer_frames: list[dict[str, Any]],
    split_summary: dict[str, Any],
    extraction_stats: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Write `frames_manifest.jsonl`, `frames_manifest.csv`, `split_summary.json`, and `EXTRACTION_REPORT.md`."""
    ddir = Path(dataset_dir)
    ddir.mkdir(parents=True, exist_ok=True)

    jsonl_p = ddir / "frames_manifest.jsonl"
    csv_p = ddir / "frames_manifest.csv"
    buf_p = ddir / "buffer_excluded_frames.jsonl"
    sum_p = ddir / "split_summary.json"
    rep_p = ddir / "EXTRACTION_REPORT.md"

    with jsonl_p.open("w", encoding="utf-8") as fj, csv_p.open("w", encoding="utf-8", newline="") as fc:
        writer = csv.DictWriter(fc, fieldnames=list(MANIFEST_COLUMNS))
        writer.writeheader()
        for row in active_frames:
            ordered = {col: row.get(col) for col in MANIFEST_COLUMNS}
            fj.write(json.dumps(ordered, ensure_ascii=False) + "\n")
            writer.writerow(ordered)

    with buf_p.open("w", encoding="utf-8") as fb:
        for row in buffer_frames:
            fb.write(json.dumps(row, ensure_ascii=False) + "\n")

    merged_summary = dict(split_summary)
    if extraction_stats:
        merged_summary["extraction"] = extraction_stats
    sum_p.write_text(json.dumps(merged_summary, indent=2), encoding="utf-8")

    # Build Markdown Audit Report (`EXTRACTION_REPORT.md`)
    ext = extraction_stats or {}
    sp = split_summary["splits"]
    lines = [
        "# NHAI `8.0 m` Dataset Pool — Extraction, Dedup & `2.0 km` Geo-Block Split Report",
        "",
        "## 1. Executive Summary",
        "",
        f"- **Total Driven Highway Distance Integrated:** `{ext.get('total_driven_km', 'N/A')} km` across `{ext.get('total_clips', 'N/A')}` clips (`{ext.get('parked_clips_skipped', 0)}` parked/standstill clips skipped)",
        f"- **Pre-Dedup `8.0 m` Sharpest Candidates:** `{ext.get('total_8m_triggers', split_summary['total_extracted_frames'])}`",
        f"- **Post-`DINOv2` Kept Frames Saved (`2560x1440` Q92 JPEGs):** `{split_summary['total_extracted_frames']}` (dedup drop ratio: `{ext.get('dedup_drop_ratio', 0.0):.2%}`)",
        f"- **Active Split Frames (`frames_manifest.jsonl`):** `{split_summary['active_frames']}` (`{split_summary['buffer_excluded_frames']}` transition frames isolated in `>= {split_summary['buffer_gap_m']:.0f} m` boundary buffers)",
        f"- **Golden Holdout (`data/rfp_merged`):** `{split_summary['rfp_merged_holdout_frames']}` frames locked strictly to `test` (`{split_summary['rfp_overlap_locked_video_frames']}` overlapping `<= {split_summary['rfp_overlap_radius_m']:.0f} m` video frames also locked to `test`)",
        f"- **Split Distribution:** `train = {sp['train']} ({sp['train_pct']}%)` | `val = {sp['val']} ({sp['val_pct']}%)` | `test = {sp['test']} ({sp['test_pct']}%)` across `{split_summary['unique_geoblocks']}` spatial geo-blocks",
        "",
        "## 2. Zero-Leakage Spatial Verification (`must be >= 150.0 m`)",
        "",
        f"- **Minimum `Train` to `Val` GPS Distance:** `{split_summary['min_train_to_val_gps_m']} m`",
        f"- **Minimum `Train` to `Test` (Video + `rfp_merged`) GPS Distance:** `{split_summary['min_train_to_test_gps_m']} m`",
        f"- **Minimum `Train` to `rfp_merged` Holdout GPS Distance:** `{split_summary['min_train_to_rfp_merged_gps_m']} m`",
        "",
        "## 3. Per-Stretch Spatial Geo-Block Breakdown",
        "",
        "| Highway Stretch (`stretch_id`) | Geo-Blocks | `train` | `val` | `test` | `150m` Buffer |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for st_id, counts in split_summary["per_stretch"].items():
        lines.append(
            f"| `{st_id}` | {counts['geoblocks']} | {counts['train']} | {counts['val']} | {counts['test']} | {counts['buffer']} |"
        )
    lines.append("")
    rep_p.write_text("\n".join(lines), encoding="utf-8")

    return {
        "jsonl": jsonl_p,
        "csv": csv_p,
        "buffer_jsonl": buf_p,
        "split_summary": sum_p,
        "report_md": rep_p,
    }
