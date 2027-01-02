"""Generate side-by-side CVAT polygon mask comparison images for Addy and Sid."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_TEMP = REPO_ROOT / "data" / "temp"
OUTPUT_ROOT = Path(__file__).resolve().parent / "output" / "cvat_comparison"

FOLDERS = {
    "addy": DATA_TEMP / "segmented_road_addy",
    "sid": DATA_TEMP / "segmented_road_sid",
}

FRAME_GROUPS: dict[str, list[int]] = {
    "sid": [
        79, 141, 150, 244, 326, 328, 329, 330, 363, 368, 406, 426, 430, 432,
        433, 437, 442, 446, 456, 457, 459, 460, 466, 467, 20, 29, 32, 33, 34,
        35, 316, 0, 30,
    ],
    "addy": [284, 287, 205, 206, 166],
}


def hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
    """Convert #RRGGBB hex string to OpenCV BGR tuple."""
    hex_color = hex_color.lstrip("#")
    r = int(hex_color[0:2], 16)
    g = int(hex_color[2:4], 16)
    b = int(hex_color[4:6], 16)
    return (b, g, r)


def parse_cvat_xml(xml_path: Path) -> tuple[dict[int, ET.Element], dict[str, tuple[int, int, int]]]:
    """Parse CVAT XML into {frame_id: image_element} and {label_name: bgr_color}."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    labels: dict[str, tuple[int, int, int]] = {}
    for lbl in root.findall(".//label"):
        name_el = lbl.find("name")
        color_el = lbl.find("color")
        if name_el is not None and color_el is not None and name_el.text and color_el.text:
            labels[name_el.text] = hex_to_bgr(color_el.text)

    images = {int(el.attrib["id"]): el for el in root.findall("image")}
    return images, labels


def render_annotated_image(
    img_dir: Path,
    img_el: ET.Element,
    label_colors: dict[str, tuple[int, int, int]],
    alpha: float = 0.5,
) -> np.ndarray:
    """Load an image and overlay CVAT polygon masks at the given opacity."""
    img_path = img_dir / img_el.attrib["name"]
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {img_path}")

    h, w = img.shape[:2]
    mask_bgr = np.zeros((h, w, 3), dtype=np.uint8)
    painted = np.zeros((h, w), dtype=np.uint8)

    polygons = sorted(
        img_el.findall("polygon"),
        key=lambda p: int(p.attrib.get("z_order", 0)),
    )
    for poly in polygons:
        label = poly.attrib["label"]
        color = label_colors.get(label, (255, 255, 255))
        pts_str = poly.attrib["points"].strip()
        if not pts_str:
            continue
        pts = np.array(
            [[float(x), float(y)] for pair in pts_str.split(";") for x, y in [pair.split(",")]],
            dtype=np.int32,
        )
        cv2.fillPoly(mask_bgr, [pts], color)
        cv2.fillPoly(painted, [pts], 1)

    blended = img.copy()
    mask_bool = painted.astype(bool)
    blended[mask_bool] = (
        (1.0 - alpha) * img[mask_bool].astype(np.float32)
        + alpha * mask_bgr[mask_bool].astype(np.float32)
    ).astype(np.uint8)
    return blended


def add_header(img: np.ndarray, text: str, bar_height: int = 56) -> np.ndarray:
    """Prepend a dark header bar with label text above an image."""
    w = img.shape[1]
    bar = np.zeros((bar_height, w, 3), dtype=np.uint8)
    cv2.putText(
        bar,
        text,
        (24, int(bar_height * 0.7)),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return np.vstack([bar, img])


def main() -> None:
    parsed = {
        person: parse_cvat_xml(folder / "annotations.xml")
        for person, folder in FOLDERS.items()
    }

    total_written = 0
    for right_person, frame_ids in FRAME_GROUPS.items():
        left_person = "addy" if right_person == "sid" else "sid"
        out_dir = OUTPUT_ROOT / f"{right_person}_list"
        out_dir.mkdir(parents=True, exist_ok=True)

        left_imgs, left_colors = parsed[left_person]
        right_imgs, right_colors = parsed[right_person]

        for frame_id in frame_ids:
            left_rendered = render_annotated_image(
                FOLDERS[left_person] / "images",
                left_imgs[frame_id],
                left_colors,
                alpha=0.5,
            )
            right_rendered = render_annotated_image(
                FOLDERS[right_person] / "images",
                right_imgs[frame_id],
                right_colors,
                alpha=0.5,
            )

            left_panel = add_header(
                left_rendered,
                f"OLD | {left_imgs[frame_id].attrib['name']}",
            )
            right_panel = add_header(
                right_rendered,
                f"NEW | {right_imgs[frame_id].attrib['name']}",
            )

            divider = np.full((left_panel.shape[0], 6, 3), 255, dtype=np.uint8)
            combined = np.hstack([left_panel, divider, right_panel])

            out_path = out_dir / f"frame_{frame_id}.jpg"
            cv2.imwrite(str(out_path), combined, [cv2.IMWRITE_JPEG_QUALITY, 95])
            total_written += 1

    print(f"Done. Wrote {total_written} comparison images to {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
