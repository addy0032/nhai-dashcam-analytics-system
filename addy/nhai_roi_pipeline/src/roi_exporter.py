"""Module 4: Standardized ROI JSON, Pre-CVAT Visual QA (PNG/SVG/HTML), CVAT 1.1 XML, and Ignore Masks."""

from __future__ import annotations

import base64
import json
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from typing import Any
from xml.dom import minidom

import cv2
import numpy as np
from jinja2 import Template

from .config import PipelineConfig
from .geometry import assert_strict_iso_monotonicity, build_ignore_mask, decode_coco_rle, polygons_to_mask
from .roi_masks import (
    CLASS_ROI_ALIASES,
    CLASS_ROI_REGISTRY,
    ClassROISpec,
    apply_ego_neutral_fill,
    build_class_ignore_mask,
    build_multiclass_ignore_masks,
    check_instance_in_class_roi,
    compute_foreground_tile_windows,
    get_class_roi_spec,
    pixel_to_metric_xz,
    slice_ground_marking_strips,
    slice_vertical_wall_bays,
)

__all__ = [
    "CLASS_ROI_ALIASES",
    "CLASS_ROI_REGISTRY",
    "ClassROISpec",
    "apply_ego_neutral_fill",
    "assert_strict_iso_monotonicity",
    "build_class_ignore_mask",
    "build_ignore_mask",
    "build_multiclass_ignore_masks",
    "check_instance_in_class_roi",
    "compute_foreground_tile_windows",
    "encode_qa_jpeg_b64",
    "get_class_roi_spec",
    "pixel_to_metric_xz",
    "save_roi_json",
    "save_roi_manifest",
    "slice_ground_marking_strips",
    "slice_vertical_wall_bays",
    "render_transparent_overlay_png",
    "render_svg_overlay",
    "render_composite_preview",
    "export_cvat_guides",
    "generate_qa_report_html",
]


def _default_cutoff_color(dist_m: float, cfg: PipelineConfig) -> tuple[int, int, int]:
    key = int(round(dist_m))
    if key in cfg.export.cutoff_colors_bgr:
        return cfg.export.cutoff_colors_bgr[key]
    # Smooth green -> yellow -> orange -> magenta gradient across 4m..45m
    t = float(np.clip((dist_m - 4.0) / 41.0, 0.0, 1.0))
    b = int(round(60 + 195 * t))
    g = int(round(255 * (1.0 - 0.65 * t)))
    r = int(round(255 * min(1.0, 0.4 + 0.9 * t)))
    return (b, g, r)


def _bgr_to_hex(bgr: tuple[int, int, int]) -> str:
    b, g, r = bgr
    return f"#{r:02x}{g:02x}{b:02x}"


def save_roi_json(roi_dict: dict[str, Any], output_path: Path | str) -> Path:
    """Validate strict iso-distance monotonicity and save calibration/ROI dict as pretty JSON."""
    assert_strict_iso_monotonicity(
        roi_dict.get("iso_distance_polylines", {}),
        roi_dict.get("horizon_polyline", []),
        int(roi_dict["width"]),
        int(roi_dict["height"]),
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(roi_dict, f, indent=2)
    return out


def save_roi_manifest(
    entries: list[dict[str, Any]],
    output_path: Path | str,
    failed_items: list[dict[str, str]] | None = None,
) -> Path:
    """Save consolidated manifest JSON (including optional failed_items fault-isolation log)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    failed = failed_items or []
    manifest = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "count": len(entries),
        "failed_count": len(failed),
        "failed_items": failed,
        "items": entries,
    }
    with out.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return out


def _decode_ego_mask_from_roi(roi_dict: dict[str, Any]) -> np.ndarray:
    W = int(roi_dict["width"])
    H = int(roi_dict["height"])
    ego = roi_dict.get("ego_vehicle_mask", {})
    if isinstance(ego, dict) and ego.get("rle", {}).get("counts"):
        mask = decode_coco_rle(ego["rle"])
        if mask.shape != (H, W):
            mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST)
        return mask
    if isinstance(ego, dict) and ego.get("polygons"):
        return polygons_to_mask(ego["polygons"], W, H)
    return np.zeros((H, W), dtype=np.uint8)


# Staggered normalized horizontal badge anchor columns across [0, W-1]
# so none of the 8 highlight cutoffs (5, 9, 10, 15, 20, 25, 35, 45) collide and 5m clears left OSD
_BADGE_U_NORM: dict[int, float] = {
    5: 0.62,
    9: 0.88,
    10: 0.10,
    15: 0.76,
    20: 0.22,
    25: 0.56,
    35: 0.34,
    45: 0.84,
}


def _badge_u_fraction(dist_val: float) -> float:
    key = int(round(dist_val))
    if key in _BADGE_U_NORM:
        return _BADGE_U_NORM[key]
    # Deterministic fallback across [0.10, 0.86]
    return 0.10 + ((key * 23) % 77) / 100.0


def _boxes_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int], pad: int = 4) -> bool:
    return not (a[2] + pad < b[0] or b[2] + pad < a[0] or a[3] + pad < b[1] or b[3] + pad < a[1])


def render_transparent_overlay_png(
    roi_dict: dict[str, Any],
    cfg: PipelineConfig,
    output_path: Path | str | None = None,
    highlight_only: bool = True,
    ego_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Render a non-destructive BGRA transparent guide overlay (ego mask + iso-distance lines + horizon)."""
    W = int(roi_dict["width"])
    H = int(roi_dict["height"])
    overlay = np.zeros((H, W, 4), dtype=np.uint8)

    # Scale stroke thickness & font size proportionally to resolution (never hardcoded to 2560!)
    scale = max(0.55, W / 1920.0)
    line_thick = max(2, int(round(2.4 * scale)))
    font_scale = 0.65 * scale
    font_thick = max(1, int(round(1.8 * scale)))

    # 1. Translucent red ego_vehicle_mask (accept pre-decoded mask directly when available)
    if ego_mask is None:
        ego_mask = _decode_ego_mask_from_roi(roi_dict)
    elif ego_mask.shape != (H, W):
        ego_mask = cv2.resize(ego_mask, (W, H), interpolation=cv2.INTER_NEAREST)

    ego_bool = ego_mask > 0
    if np.any(ego_bool):
        b, g, r = cfg.export.ego_mask_color_bgr
        alpha_val = int(round(cfg.export.overlay_alpha * 255))
        overlay[ego_bool] = (b, g, r, alpha_val)

        # Crisp ego contour outline
        contours, _ = cv2.findContours(ego_bool.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (b, g, r, 210), max(1, line_thick - 1), cv2.LINE_AA)

    # 2. Horizon dashed line + vanishing point crosshair
    hor_pts = roi_dict.get("horizon_polyline", [])
    if len(hor_pts) >= 2:
        hb, hg, hr = cfg.export.horizon_color_bgr
        for i in range(0, len(hor_pts) - 1, 2):
            p1 = (int(round(hor_pts[i][0])), int(round(hor_pts[i][1])))
            p2 = (int(round(hor_pts[i + 1][0])), int(round(hor_pts[i + 1][1])))
            cv2.line(overlay, p1, p2, (hb, hg, hr, 220), max(1, line_thick - 1), cv2.LINE_AA)

    vp = roi_dict.get("vanishing_point")
    if vp:
        vx, vy = int(round(float(vp["u"]))), int(round(float(vp["v"])))
        vb, vg, vr = cfg.export.vp_color_bgr
        r_cross = max(8, int(round(12 * scale)))
        cv2.drawMarker(
            overlay,
            (vx, vy),
            (vb, vg, vr, 245),
            markerType=cv2.MARKER_CROSS,
            markerSize=r_cross * 2,
            thickness=line_thick,
            line_type=cv2.LINE_AA,
        )

    # 3. Color-coded full-width 2D ground iso-distance curves (Two-pass: lines first, badges on top!)
    iso_map: dict[str, list[list[float]]] = roi_dict.get("iso_distance_polylines", {})
    highlight_set = {f"{int(d)}m" for d in cfg.geometry.qa_highlight_cutoffs_m}
    badge_specs: list[tuple[str, float, int, int, int, list[list[float]]]] = []

    # Pass 1: draw clean full-width 2D ground iso-distance polylines (zero vertical goalposts or dotted wings)
    for key, pts in iso_map.items():
        if len(pts) < 2:
            continue
        if highlight_only and key not in highlight_set:
            continue
        try:
            dist_val = float(key.rstrip("m"))
        except ValueError:
            continue

        cb, cg, cr = _default_cutoff_color(dist_val, cfg)
        pts_np = np.round(np.asarray(pts, dtype=np.float64)).astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(
            overlay,
            [pts_np],
            isClosed=False,
            color=(cb, cg, cr, 248),
            thickness=line_thick,
            lineType=cv2.LINE_AA,
        )
        badge_specs.append((key, dist_val, cb, cg, cr, pts))

    # Pass 2: draw all staggered anti-collision badge pills on top of polylines
    placed_boxes: list[tuple[int, int, int, int]] = []
    for key, dist_val, cb, cg, cr, pts in badge_specs:
        label_txt = key
        (tw, th), _ = cv2.getTextSize(label_txt, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thick)

        base_frac = _badge_u_fraction(dist_val)
        cand_fracs = [base_frac] + [
            float(np.clip(base_frac + delta, 0.04, 0.96))
            for delta in (-0.12, 0.12, -0.24, 0.24, -0.36, 0.36, -0.48, 0.48)
        ]
        chosen_pos: tuple[int, int, tuple[int, int, int, int]] | None = None
        for frac in cand_fracs:
            idx_lbl = min(len(pts) - 1, max(0, int(round(frac * (len(pts) - 1)))))
            lx = int(np.clip(round(pts[idx_lbl][0]) - tw // 2, 6, max(6, W - tw - 12)))
            ly = int(np.clip(round(pts[idx_lbl][1]) - 5, th + 6, H - 6))
            rect = (lx - 4, ly - th - 4, lx + tw + 4, ly + 4)
            if not any(_boxes_overlap(rect, pb, pad=4) for pb in placed_boxes):
                chosen_pos = (lx, ly, rect)
                break

        if chosen_pos is None:
            idx_lbl = min(len(pts) - 1, max(0, int(round(base_frac * (len(pts) - 1)))))
            lx = int(np.clip(round(pts[idx_lbl][0]) - tw // 2, 6, max(6, W - tw - 12)))
            ly = int(np.clip(round(pts[idx_lbl][1]) - 5, th + 6, H - 6))
            chosen_pos = (lx, ly, (lx - 4, ly - th - 4, lx + tw + 4, ly + 4))

        lx, ly, rect = chosen_pos
        placed_boxes.append(rect)
        cv2.rectangle(overlay, (rect[0], rect[1]), (rect[2], rect[3]), (15, 15, 18, 220), -1)
        cv2.putText(
            overlay,
            label_txt,
            (lx, ly),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (cb, cg, cr, 255),
            font_thick,
            cv2.LINE_AA,
        )

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        # Lossless PNG zlib level 1 (~3x faster than OpenCV default level 3 with zero pixel change)
        cv2.imwrite(str(out), overlay, [int(cv2.IMWRITE_PNG_COMPRESSION), 1])
    return overlay


def render_svg_overlay(
    roi_dict: dict[str, Any],
    cfg: PipelineConfig,
    output_path: Path | str,
    highlight_only: bool = True,
) -> Path:
    """Export resolution-independent transparent SVG guide overlay."""
    W = int(roi_dict["width"])
    H = int(roi_dict["height"])
    scale = max(0.6, W / 1920.0)
    stroke_w = round(2.5 * scale, 2)
    font_px = round(18.0 * scale, 1)

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        "  <!-- Non-destructive NHAI Metric Distance ROI Guide Overlay -->",
    ]

    # Ego mask polygons
    ego_hex = _bgr_to_hex(cfg.export.ego_mask_color_bgr)
    ego_polys = roi_dict.get("ego_vehicle_mask", {}).get("polygons", [])
    if ego_polys:
        lines.append(f'  <g id="ego_vehicle_mask" fill="{ego_hex}" fill-opacity="{cfg.export.overlay_alpha}" stroke="{ego_hex}" stroke-width="{stroke_w}">')
        for poly in ego_polys:
            pts_str = " ".join(f"{p[0]:.1f},{p[1]:.1f}" for p in poly)
            lines.append(f'    <polygon points="{pts_str}" />')
        lines.append("  </g>")

    # Horizon line
    hor_pts = roi_dict.get("horizon_polyline", [])
    if len(hor_pts) >= 2:
        hor_hex = _bgr_to_hex(cfg.export.horizon_color_bgr)
        pts_str = " ".join(f"{p[0]:.1f},{p[1]:.1f}" for p in hor_pts)
        lines.append(
            f'  <polyline id="horizon" fill="none" stroke="{hor_hex}" stroke-width="{stroke_w}" '
            f'stroke-dasharray="14,10" points="{pts_str}" />'
        )

    # Clean full-width 2D ground iso-distance curves (two-pass: lines first, labels on top!)
    iso_map: dict[str, list[list[float]]] = roi_dict.get("iso_distance_polylines", {})
    highlight_set = {f"{int(d)}m" for d in cfg.geometry.qa_highlight_cutoffs_m}
    svg_labels: list[str] = []
    lines.append('  <g id="iso_distance_guides">')
    for key, pts in iso_map.items():
        if len(pts) < 2 or (highlight_only and key not in highlight_set):
            continue
        try:
            dist_val = float(key.rstrip("m"))
        except ValueError:
            continue
        col_hex = _bgr_to_hex(_default_cutoff_color(dist_val, cfg))
        pts_str = " ".join(f"{p[0]:.1f},{p[1]:.1f}" for p in pts)
        lines.append(
            f'    <polyline id="guide_{key}" fill="none" stroke="{col_hex}" stroke-width="{stroke_w}" points="{pts_str}" />'
        )
        idx_lbl = min(len(pts) - 1, max(0, int(round(_badge_u_fraction(dist_val) * (len(pts) - 1)))))
        lx, ly = pts[idx_lbl]
        lx_clamped = float(np.clip(lx, 8.0, max(8.0, W - font_px * 3.0)))
        svg_labels.append(
            f'    <text x="{lx_clamped:.1f}" y="{max(font_px, ly - 5):.1f}" fill="{col_hex}" '
            f'font-family="monospace" font-size="{font_px}" font-weight="bold">{key}</text>'
        )
    lines.extend(svg_labels)
    lines.append("  </g>")
    lines.append("</svg>")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def render_composite_preview(
    frame_bgr: np.ndarray,
    roi_dict: dict[str, Any],
    cfg: PipelineConfig,
    output_path: Path | str | None = None,
    overlay_bgra: np.ndarray | None = None,
    draw_hud: bool = True,
    ego_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Blend transparent ROI overlay onto a copy of frame_bgr (read-only on input) with a concise HUD."""
    H, W = frame_bgr.shape[:2]
    if overlay_bgra is None:
        overlay_bgra = render_transparent_overlay_png(
            roi_dict, cfg, output_path=None, highlight_only=True, ego_mask=ego_mask
        )
    if overlay_bgra.shape[:2] != (H, W):
        overlay_bgra = cv2.resize(overlay_bgra, (W, H), interpolation=cv2.INTER_LINEAR)

    # Sparse active-alpha blend (~6% of pixels): ~12x faster than full-frame 3-ch float32 blend & bit-identical!
    comp_u8 = frame_bgr.copy()
    active = overlay_bgra[:, :, 3] > 0
    if np.any(active):
        alpha = overlay_bgra[active, 3:4].astype(np.float32) * (1.0 / 255.0)
        blended = (
            frame_bgr[active].astype(np.float32) * (1.0 - alpha)
            + overlay_bgra[active, :3].astype(np.float32) * alpha
        )
        comp_u8[active] = np.clip(blended, 0.0, 255.0).astype(np.uint8)

    if draw_hud:
        scale = max(0.55, W / 1920.0)
        font_scale = 0.62 * scale
        thick = max(1, int(round(1.6 * scale)))
        vp = roi_dict.get("vanishing_point", {})
        hud_lines = [
            f"{roi_dict.get('mode', '?').upper()} | {roi_dict.get('camera_profile', '?')} | {W}x{H} | conf={roi_dict.get('confidence_score', 0):.2f}",
            f"h_cam={roi_dict.get('h_cam_m', 0):.2f}m | v_vp={vp.get('v_norm', 0):.3f} | roll={roi_dict.get('roll_deg', 0):+.2f}deg | pitch={roi_dict.get('pitch_deg', 0):+.2f}deg | k1={roi_dict.get('k1', 0):+.4f}",
            f"method={roi_dict.get('calibration_method', '?')} | flags={','.join(roi_dict.get('flags', [])) or 'none'}",
        ]
        pad = int(round(10 * scale))
        line_h = int(round(26 * scale))
        max_avail_w = max(200, W - 20 - 2 * pad)
        max_txt_w = max(cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thick)[0][0] for txt in hud_lines)
        if max_txt_w > max_avail_w:
            shrink = max_avail_w / float(max(max_txt_w, 1))
            font_scale = max(0.32, font_scale * shrink)
            line_h = max(16, int(round(line_h * max(0.75, shrink))))
            max_txt_w = max(cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thick)[0][0] for txt in hud_lines)
        box_h = pad * 2 + line_h * len(hud_lines)
        box_w = min(W - 20, max(int(round(520 * scale)), max_txt_w + 2 * pad + 6))
        # Semi-transparent top-right HUD so top-left OSD boxes remain fully visible
        x0 = W - box_w - 10
        y0 = 10
        sub = comp_u8[y0 : y0 + box_h, x0 : x0 + box_w].copy()
        cv2.rectangle(comp_u8, (x0, y0), (x0 + box_w, y0 + box_h), (16, 18, 24), -1)
        comp_u8[y0 : y0 + box_h, x0 : x0 + box_w] = cv2.addWeighted(
            comp_u8[y0 : y0 + box_h, x0 : x0 + box_w], 0.72, sub, 0.28, 0
        )
        for i, txt in enumerate(hud_lines):
            ty = y0 + pad + int(round((i + 0.8) * line_h))
            cv2.putText(comp_u8, txt, (x0 + pad, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (235, 242, 250), thick, cv2.LINE_AA)

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), comp_u8)
    return comp_u8


def export_cvat_guides(
    roi_entries: list[dict[str, Any]],
    cfg: PipelineConfig,
    output_xml_path: Path | str,
    task_name: str = "nhai_roi_guides",
) -> Path:
    """Export distance guide polylines (`_guide_9m`..`_guide_45m`) and `_ego_ignore_mask` in CVAT for Images 1.1 XML."""
    annotations = ET.Element("annotations")
    version = ET.SubElement(annotations, "version")
    version.text = "1.1"

    meta = ET.SubElement(annotations, "meta")
    task = ET.SubElement(meta, "task")
    ET.SubElement(task, "name").text = task_name
    ET.SubElement(task, "size").text = str(len(roi_entries))
    ET.SubElement(task, "mode").text = "annotation"
    ET.SubElement(task, "created").text = datetime.now().isoformat(timespec="seconds")

    labels_el = ET.SubElement(task, "labels")
    highlight_cutoffs = sorted(cfg.geometry.qa_highlight_cutoffs_m)
    label_specs: list[tuple[str, str, str]] = [
        ("_ego_ignore_mask", _bgr_to_hex(cfg.export.ego_mask_color_bgr), "polygon"),
    ]
    for d in highlight_cutoffs:
        key = f"{int(d)}m" if float(d).is_integer() else f"{d:g}m"
        label_specs.append((f"_guide_{key}", _bgr_to_hex(_default_cutoff_color(d, cfg)), "polyline"))

    for lname, lcolor, ltype in label_specs:
        lbl = ET.SubElement(labels_el, "label")
        ET.SubElement(lbl, "name").text = lname
        ET.SubElement(lbl, "color").text = lcolor
        ET.SubElement(lbl, "type").text = ltype
        ET.SubElement(lbl, "attributes")

    highlight_keys = {f"{int(d)}m" if float(d).is_integer() else f"{d:g}m" for d in highlight_cutoffs}

    for img_id, entry in enumerate(roi_entries):
        src_name = Path(entry.get("source_path", f"frame_{img_id:04d}.jpg")).name
        img_el = ET.SubElement(
            annotations,
            "image",
            {
                "id": str(img_id),
                "name": src_name,
                "width": str(int(entry["width"])),
                "height": str(int(entry["height"])),
            },
        )
        # Ego ignore mask polygons (z_order=0)
        for poly in entry.get("ego_vehicle_mask", {}).get("polygons", []):
            if len(poly) < 3:
                continue
            pts_str = ";".join(f"{p[0]:.2f},{p[1]:.2f}" for p in poly)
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
        # Clean full-width 2D ground distance guide polylines (z_order=1)
        for key, pts in entry.get("iso_distance_polylines", {}).items():
            if key not in highlight_keys or len(pts) < 2:
                continue
            pts_str = ";".join(f"{p[0]:.2f},{p[1]:.2f}" for p in pts)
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

    out = Path(output_xml_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(pretty_xml)
    return out


# ---------------------------------------------------------------------------
# Self-Contained HTML Pre-CVAT Visual QA Dashboard
# ---------------------------------------------------------------------------

_QA_HTML_TEMPLATE = Template(
    """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>NHAI ROI &amp; Self-Calibration — Pre-CVAT Visual QA Report</title>
<style>
  :root {
    --bg: #0f1219; --card: #171c26; --border: #273043;
    --text: #e6edf7; --muted: #9aa7bd; --accent: #38bdf8;
    --ok: #22c55e; --warn: #f59e0b; --bad: #ef4444;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 24px 28px; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    line-height: 1.45;
  }
  h1 { margin: 0 0 6px; font-size: 1.65rem; color: #fff; }
  .subtitle { color: var(--muted); margin-bottom: 22px; font-size: 0.92rem; }
  .kpi-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
    gap: 12px; margin-bottom: 26px;
  }
  .kpi {
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 14px 16px;
  }
  .kpi .label { color: var(--muted); font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.05em; }
  .kpi .val { font-size: 1.45rem; font-weight: 700; margin-top: 4px; color: var(--accent); }
  .section-title {
    font-size: 1.15rem; margin: 26px 0 12px; padding-bottom: 6px;
    border-bottom: 1px solid var(--border); color: #f8fafc;
  }
  table {
    width: 100%; border-collapse: collapse; background: var(--card);
    border: 1px solid var(--border); border-radius: 8px; overflow: hidden;
    font-size: 0.86rem; margin-bottom: 24px;
  }
  th, td { padding: 9px 12px; text-align: left; border-bottom: 1px solid var(--border); }
  th { background: #1e2533; color: #cbd5e1; font-weight: 600; }
  .badge {
    display: inline-block; padding: 2px 8px; border-radius: 999px;
    font-size: 0.74rem; font-weight: 600; margin-right: 4px;
  }
  .b-video { background: #1d4ed8; color: #dbeafe; }
  .b-img { background: #6d28d9; color: #ede9fe; }
  .b-ok { background: #15803d; color: #dcfce7; }
  .b-warn { background: #b45309; color: #fef3c7; }
  .b-prof { background: #0f766e; color: #ccfbf1; }
  .card-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(560px, 1fr));
    gap: 18px;
  }
  .card {
    background: var(--card); border: 1px solid var(--border); border-radius: 12px;
    overflow: hidden;
  }
  .card-hdr {
    padding: 12px 15px; border-bottom: 1px solid var(--border);
    display: flex; justify-content: space-between; align-items: center; gap: 10px;
    flex-wrap: wrap;
  }
  .card-title { font-weight: 600; font-size: 0.94rem; word-break: break-all; }
  .img-pair {
    display: grid; grid-template-columns: 1fr 1fr; gap: 6px;
    padding: 10px; background: #0b0e14;
  }
  .img-box { position: relative; }
  .img-box img { width: 100%; display: block; border-radius: 6px; border: 1px solid #263042; }
  .img-cap {
    position: absolute; bottom: 6px; left: 6px; background: rgba(10,12,18,0.78);
    padding: 2px 7px; border-radius: 4px; font-size: 0.72rem; color: #e2e8f0;
  }
  .metrics {
    padding: 11px 15px 14px; font-size: 0.82rem; color: #cbd5e1;
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px 12px;
  }
  .metrics div span { color: var(--muted); }
  .ocr-bar {
    grid-column: 1 / -1; background: #101520; border: 1px solid #232d40;
    border-radius: 6px; padding: 6px 10px; font-family: ui-monospace, Consolas, monospace;
    font-size: 0.76rem; color: #93c5fd; word-break: break-word;
  }
</style>
</head>
<body>
  <h1>NHAI Metric Distance ROI &amp; Self-Calibration — Visual QA Report</h1>
  <div class="subtitle">Generated {{ generated_at }} &middot; Dual-Mode Pipeline (Video Pathway A &amp; Single-Frame Pathway B) &middot; Strictly Non-Destructive</div>

  <div class="kpi-grid">
    <div class="kpi"><div class="label">Total Calibrated</div><div class="val">{{ kpis.total }}</div></div>
    <div class="kpi"><div class="label">Video Clips</div><div class="val">{{ kpis.videos }}</div></div>
    <div class="kpi"><div class="label">Standalone Images</div><div class="val">{{ kpis.images }}</div></div>
    <div class="kpi"><div class="label">Mean h_cam</div><div class="val">{{ kpis.mean_h_cam }} m</div></div>
    <div class="kpi"><div class="label">Mean Confidence</div><div class="val">{{ kpis.mean_conf }}</div></div>
    <div class="kpi"><div class="label">Resolutions Tested</div><div class="val">{{ kpis.resolutions }}</div></div>
  </div>

  {% if consistency_rows %}
  <div class="section-title">2K (2560&times;1440) vs. 1080p (1920&times;1080) Normalized Consistency Check</div>
  <table>
    <thead>
      <tr>
        <th>Sample Pair</th>
        <th>Mode</th>
        <th>v_vp_norm (2K / 1080p)</th>
        <th>|&Delta;v_vp_norm|</th>
        <th>h_cam (2K / 1080p)</th>
        <th>|&Delta;h_cam|</th>
        <th>Max Iso-Line &Delta;v_norm (10–35m)</th>
        <th>Status</th>
      </tr>
    </thead>
    <tbody>
      {% for r in consistency_rows %}
      <tr>
        <td>{{ r.name }}</td>
        <td>{{ r.mode }}</td>
        <td>{{ "%.4f"|format(r.vp_2k) }} / {{ "%.4f"|format(r.vp_1080) }}</td>
        <td>{{ "%.4f"|format(r.dvp) }}</td>
        <td>{{ "%.2f"|format(r.h_2k) }}m / {{ "%.2f"|format(r.h_1080) }}m</td>
        <td>{{ "%.3f"|format(r.dh) }}m</td>
        <td>{{ "%.4f"|format(r.max_iso_dv) }}</td>
        <td><span class="badge {{ 'b-ok' if r.passed else 'b-warn' }}">{{ 'PASS' if r.passed else 'CHECK' }}</span></td>
      </tr>
      {% endfor %}
    </tbody>
  </table>
  {% endif %}

  <div class="section-title">Side-by-Side Calibration &amp; Metric ROI Previews</div>
  <div class="card-grid">
    {% for item in cards %}
    <div class="card">
      <div class="card-hdr">
        <div class="card-title">{{ item.title }}</div>
        <div>
          <span class="badge {{ 'b-video' if item.mode == 'video' else 'b-img' }}">{{ item.mode }}</span>
          <span class="badge b-prof">{{ item.camera_profile }}</span>
          <span class="badge {{ 'b-ok' if item.confidence_score >= 0.65 else 'b-warn' }}">conf {{ "%.2f"|format(item.confidence_score) }}</span>
        </div>
      </div>
      <div class="img-pair">
        <div class="img-box">
          <img src="data:image/jpeg;base64,{{ item.orig_b64 }}" alt="Original" />
          <div class="img-cap">Original ({{ item.width }}&times;{{ item.height }})</div>
        </div>
        <div class="img-box">
          <img src="data:image/jpeg;base64,{{ item.comp_b64 }}" alt="ROI Overlay" />
          <div class="img-cap">3D Metric ROI Portals (5m–45m) + Ego Mask</div>
        </div>
      </div>
      <div class="metrics">
        <div><span>h_cam:</span> <b>{{ "%.2f"|format(item.h_cam_m) }} m</b></div>
        <div><span>v_vp_norm:</span> <b>{{ "%.3f"|format(item.v_vp_norm) }}</b></div>
        <div><span>v_bonnet_norm:</span> <b>{{ "%.3f"|format(item.v_bonnet_norm) }}</b></div>
        <div><span>Roll / Pitch:</span> {{ "%+.2f"|format(item.roll_deg) }}&deg; / {{ "%+.2f"|format(item.pitch_deg) }}&deg;</div>
        <div><span>fx / k1:</span> {{ "%.1f"|format(item.fx) }}px / {{ "%+.4f"|format(item.k1) }}</div>
        <div><span>Method:</span> {{ item.calibration_method }}</div>
        <div class="ocr-bar">
          <b>OSD:</b> {{ item.osd_summary }} &nbsp;|&nbsp; <b>Flags:</b> {{ item.flags_str }}
        </div>
      </div>
    </div>
    {% endfor %}
  </div>
</body>
</html>
"""
)


def encode_qa_jpeg_b64(img_bgr: np.ndarray, max_width: int = 760, quality: int = 82) -> str:
    """Downscale and JPEG-encode a frame to base64 immediately for constant-RAM QA gallery retention."""
    h, w = img_bgr.shape[:2]
    if w > max_width:
        nh = max(1, int(round(h * (max_width / float(w)))))
        img_bgr = cv2.resize(img_bgr, (max_width, nh), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _encode_jpeg_b64(img_bgr: np.ndarray, max_width: int = 760, quality: int = 82) -> str:
    return encode_qa_jpeg_b64(img_bgr, max_width=max_width, quality=quality)


def compute_2k_1080p_consistency(
    roi_2k: dict[str, Any],
    roi_1080: dict[str, Any],
    name: str,
) -> dict[str, Any]:
    """Compare normalized horizon, h_cam, and iso-distance polylines between 2K and 1080p outputs."""
    vp_2k = float(roi_2k["vanishing_point"]["v_norm"])
    vp_1080 = float(roi_1080["vanishing_point"]["v_norm"])
    h_2k = float(roi_2k["h_cam_m"])
    h_1080 = float(roi_1080["h_cam_m"])
    H_2k = float(roi_2k["height"])
    H_1080 = float(roi_1080["height"])

    max_iso_dv = 0.0
    for key in ("10m", "15m", "20m", "25m", "35m"):
        p2k = roi_2k.get("iso_distance_polylines", {}).get(key, [])
        p1080 = roi_1080.get("iso_distance_polylines", {}).get(key, [])
        if len(p2k) >= 2 and len(p1080) >= 2:
            v2_mid = float(np.median([p[1] for p in p2k])) / H_2k
            v1_mid = float(np.median([p[1] for p in p1080])) / H_1080
            max_iso_dv = max(max_iso_dv, abs(v2_mid - v1_mid))

    dvp = abs(vp_2k - vp_1080)
    dh = abs(h_2k - h_1080)
    passed = (dvp <= 0.035) and (dh <= 0.25) and (max_iso_dv <= 0.04)
    return {
        "name": name,
        "mode": roi_2k.get("mode", "?"),
        "vp_2k": vp_2k,
        "vp_1080": vp_1080,
        "dvp": dvp,
        "h_2k": h_2k,
        "h_1080": h_1080,
        "dh": dh,
        "max_iso_dv": max_iso_dv,
        "passed": passed,
    }


def generate_qa_report_html(
    qa_items: list[dict[str, Any]],
    output_html_path: Path | str,
    consistency_rows: list[dict[str, Any]] | None = None,
) -> Path:
    """Generate a self-contained HTML Pre-CVAT Visual QA dashboard.

    Each item in `qa_items` must contain:
        - "roi": standardized ROI calibration dict
        - "orig_bgr": np.ndarray (BGR original frame)
        - "comp_bgr": np.ndarray (BGR composite preview frame)
        - optional "title": display title
    """
    cards: list[dict[str, Any]] = []
    resolutions: set[str] = set()
    n_vid = 0
    n_img = 0
    h_cams: list[float] = []
    confs: list[float] = []

    for item in qa_items:
        roi = item["roi"]
        W, H = int(roi["width"]), int(roi["height"])
        resolutions.add(f"{W}x{H}")
        mode = roi.get("mode", "unknown")
        if mode == "video":
            n_vid += 1
        else:
            n_img += 1
        h_cams.append(float(roi.get("h_cam_m", 0.0)))
        confs.append(float(roi.get("confidence_score", 0.0)))

        osd = roi.get("osd", {})
        if osd.get("has_osd"):
            parts = []
            if osd.get("sample_text"):
                parts.append(str(osd["sample_text"]))
            if osd.get("speed_kmh") is not None:
                parts.append(f"speed={osd['speed_kmh']} km/h")
            if osd.get("lat") is not None and osd.get("lon") is not None:
                parts.append(f"GPS=({osd['lat']}, {osd['lon']})")
            osd_summary = " | ".join(parts) if parts else "Detected (no numeric fields)"
        else:
            osd_summary = "None detected"

        vp = roi.get("vanishing_point", {})
        intr = roi.get("intrinsics", {})
        cards.append(
            {
                "title": item.get("title") or Path(roi.get("source_path", roi.get("stem", "item"))).name,
                "mode": mode,
                "camera_profile": roi.get("camera_profile", "unknown"),
                "confidence_score": float(roi.get("confidence_score", 0.0)),
                "width": W,
                "height": H,
                "h_cam_m": float(roi.get("h_cam_m", 0.0)),
                "v_vp_norm": float(vp.get("v_norm", 0.5)),
                "v_bonnet_norm": float(roi.get("v_bonnet_norm", 1.0)),
                "roll_deg": float(roi.get("roll_deg", 0.0)),
                "pitch_deg": float(roi.get("pitch_deg", 0.0)),
                "fx": float(intr.get("fx", 0.0)),
                "k1": float(roi.get("k1", 0.0)),
                "calibration_method": roi.get("calibration_method", "unknown"),
                "osd_summary": osd_summary,
                "flags_str": ", ".join(roi.get("flags", [])) or "none",
                "orig_b64": item["orig_b64"] if "orig_b64" in item else _encode_jpeg_b64(item["orig_bgr"]),
                "comp_b64": item["comp_b64"] if "comp_b64" in item else _encode_jpeg_b64(item["comp_bgr"]),
            }
        )

    kpis = {
        "total": len(qa_items),
        "videos": n_vid,
        "images": n_img,
        "mean_h_cam": f"{float(np.mean(h_cams)):.2f}" if h_cams else "0.00",
        "mean_conf": f"{float(np.mean(confs)):.2f}" if confs else "0.00",
        "resolutions": ", ".join(sorted(resolutions)) or "none",
    }

    html = _QA_HTML_TEMPLATE.render(
        generated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        kpis=kpis,
        consistency_rows=consistency_rows or [],
        cards=cards,
    )
    out = Path(output_html_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out
