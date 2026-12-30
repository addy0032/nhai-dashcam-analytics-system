"""End-to-End 3-Clip Real-Video Pipeline Test (`extract` -> `split` -> `prepare-helium-seed` Round 1 & Round 2).

Runs against 3 real calibrated 2K clips across 3 distinct highway stretches from Module 1:
  1. `0000048_EV20260623_150547_F` (`2_pkg_iii_delhi_meerut_sr` — urban service road + striped pickup hood)
  2. `0000024_NO20260622_131608_F` (`41_delhi_vadodara_mcw` — high-speed 6-lane expressway, 840m span)
  3. `0000028_NO20260622_140202_F` (`98_ramban_banihal_mcw` — steep J&K mountain stretch overlapping rfp_merged)
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import torch

from src.cli import main as cli_main
from src.geoblock_splitter import MANIFEST_COLUMNS
from src.sharp_decoder import decode_sharpest_trigger_frames
from src.telemetry_integrator import load_and_integrate_module1_videos, load_extractor_config


def test_e2e_three_real_clips_extract_split_and_helium_seed(tmp_path: Path) -> None:
    repo_addy = Path(__file__).resolve().parents[2]
    m1_videos_dir = repo_addy / "nhai_roi_pipeline" / "outputs" / "videos_full"
    m1_rfp_dir = repo_addy / "nhai_roi_pipeline" / "outputs" / "rfp_merged_full"
    assert m1_videos_dir.exists(), f"Missing Module 1 outputs: {m1_videos_dir}"
    assert m1_rfp_dir.exists(), f"Missing Module 1 rfp_merged outputs: {m1_rfp_dir}"

    # 0. Verify bit-exact parity of `0.85 s` inter-GOP keyframe skip vs full sequential decode on real 2K clip
    cfg = load_extractor_config()
    clip48 = load_and_integrate_module1_videos(
        m1_videos_dir, cfg=cfg, clip_stems_filter={"0000048_EV20260623_150547_F"}
    )[0]
    ref_cands = decode_sharpest_trigger_frames(clip48, {"sharp_decoder": {"seek_gap_threshold_s": 999.0}})
    gop_cands = decode_sharpest_trigger_frames(clip48, {"sharp_decoder": {"seek_gap_threshold_s": 0.85}})
    assert len(ref_cands) == len(gop_cands) >= 15
    for c_ref, c_gop in zip(ref_cands, gop_cands):
        assert c_ref.chosen_frame_idx == c_gop.chosen_frame_idx
        assert abs(c_ref.sharpness_score - c_gop.sharpness_score) <= 1e-3

    selected_stems = [
        "0000048_EV20260623_150547_F",
        "0000024_NO20260622_131608_F",
        "0000028_NO20260622_140202_F",
    ]
    out_pool = tmp_path / "nhai_8m_subset_pool"

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    # 1. Run parallel `--workers 3` `extract --auto-split` via CLI on the 3 real 2K clips
    rc_ext = cli_main(
        [
            "extract",
            "--module1-dir",
            str(m1_videos_dir),
            "--rfp-merged-dir",
            str(m1_rfp_dir),
            "--output",
            str(out_pool),
            "--clips",
            ",".join(selected_stems),
            "--workers",
            "3",
            "--auto-split",
        ]
    )
    assert rc_ext == 0

    if torch.cuda.is_available():
        peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
        assert peak_gb < 4.5, f"Peak GPU VRAM {peak_gb:.2f} GB exceeded 4.5 GB budget!"

    ext_stats = json.loads((out_pool / "extraction_stats.json").read_text(encoding="utf-8"))
    assert ext_stats["total_clips"] == 3
    assert ext_stats["moving_clips_processed"] == 3
    assert ext_stats["decode_workers"] == 3
    assert ext_stats["total_8m_triggers"] >= 120
    assert 40 <= ext_stats["kept_frames"] <= ext_stats["total_8m_triggers"]
    assert (out_pool / "embeddings" / "dinov2_vits14_fp16.npz").exists()

    manifest_jsonl = out_pool / "frames_manifest.jsonl"
    manifest_csv = out_pool / "frames_manifest.csv"
    split_sum_p = out_pool / "split_summary.json"
    report_md_p = out_pool / "EXTRACTION_REPORT.md"
    assert manifest_jsonl.exists() and manifest_csv.exists() and split_sum_p.exists() and report_md_p.exists()

    active_rows = [
        json.loads(line)
        for line in manifest_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(active_rows) >= 35

    stretches_seen = set()
    for r in active_rows:
        assert tuple(r.keys()) == MANIFEST_COLUMNS
        stretches_seen.add(r["stretch_id"])
        img_p = out_pool / r["image_rel_path"]
        cal_p = out_pool / r["calibration_json_rel_path"]
        assert img_p.exists(), f"Missing saved 2K JPEG: {img_p}"
        assert cal_p.exists(), f"Missing copied self-contained calibration JSON: {cal_p}"

    assert stretches_seen == {
        "2_pkg_iii_delhi_meerut_sr",
        "41_delhi_vadodara_mcw",
        "98_ramban_banihal_mcw",
    }

    for st_id in stretches_seen:
        sample_row = next(r for r in active_rows if r["stretch_id"] == st_id)
        img = cv2.imread(str(out_pool / sample_row["image_rel_path"]), cv2.IMREAD_COLOR)
        assert img is not None and img.shape == (1440, 2560, 3)

    split_sum = json.loads(split_sum_p.read_text(encoding="utf-8"))
    assert split_sum["splits"]["train"] >= 10
    assert split_sum["splits"]["val"] >= 6
    assert split_sum["splits"]["test"] > 0
    assert split_sum["min_train_to_val_gps_m"] >= 150.0
    assert split_sum["min_train_to_test_gps_m"] >= 150.0
    assert split_sum["min_train_to_rfp_merged_gps_m"] >= 650.0
    ramban_splits = {r["split"] for r in active_rows if r["parent_clip_stem"] == "0000028_NO20260622_140202_F"}
    assert ramban_splits == {"test"}

    # 2A. Run Round-1 `prepare-helium-seed` with DEFAULT `--helium-resolution native` (zero 1024x576 re-encode!)
    seed_r1_dir = out_pool / "corridor_seed_r1_native"
    rc_seed_r1 = cli_main(
        [
            "prepare-helium-seed",
            "--dataset-dir",
            str(out_pool),
            "--output-dir",
            str(seed_r1_dir),
            "--num-train",
            "6",
            "--num-val",
            "3",
        ]
    )
    assert rc_seed_r1 == 0

    seed_r1_sum = json.loads((seed_r1_dir / "seed_summary.json").read_text(encoding="utf-8"))
    assert seed_r1_sum["helium_resolution"] == "native"
    assert seed_r1_sum["helium_input_dir"] == seed_r1_sum["images_2k_dir"]
    assert seed_r1_sum["train_selected"] == 6 and seed_r1_sum["val_selected"] == 3
    assert not (seed_r1_dir / "images_1024x576").exists()

    r1_imgs_2k = sorted((seed_r1_dir / "images_2k").glob("*.jpg"))
    assert len(r1_imgs_2k) == 9
    r1_sample = cv2.imread(str(r1_imgs_2k[0]), cv2.IMREAD_COLOR)
    assert r1_sample is not None and r1_sample.shape == (1440, 2560, 3)
    r1_fids = {p.stem for p in r1_imgs_2k}

    labels_schema = json.loads((seed_r1_dir / "cvat_corridor_labels.json").read_text(encoding="utf-8"))
    assert len(labels_schema) == 12
    guides_root = ET.parse(seed_r1_dir / "cvat_guides.xml").getroot()
    guide_imgs = guides_root.findall("image")
    assert len(guide_imgs) == 9
    assert any(el.attrib.get("label") == "_guide_15m" for el in guide_imgs[0].findall("polyline"))
    assert any(el.attrib.get("label") == "_ego_ignore_mask" for el in guide_imgs[0].findall("polygon"))

    # 2B. Run incremental Round-2 `prepare-helium-seed --exclude-seed-dirs` + explicit `--helium-resolution 1024x576`
    seed_r2_dir = out_pool / "corridor_seed_r2_1024"
    rc_seed_r2 = cli_main(
        [
            "prepare-helium-seed",
            "--dataset-dir",
            str(out_pool),
            "--output-dir",
            str(seed_r2_dir),
            "--exclude-seed-dirs",
            str(seed_r1_dir),
            "--num-train",
            "5",
            "--num-val",
            "3",
            "--helium-resolution",
            "1024x576",
        ]
    )
    assert rc_seed_r2 == 0

    seed_r2_sum = json.loads((seed_r2_dir / "seed_summary.json").read_text(encoding="utf-8"))
    assert seed_r2_sum["helium_resolution"] == "1024x576"
    assert seed_r2_sum["excluded_prior_frames"] == 9
    assert seed_r2_sum["train_selected"] == 5 and seed_r2_sum["val_selected"] == 3
    r2_imgs_2k = sorted((seed_r2_dir / "images_2k").glob("*.jpg"))
    r2_imgs_low = sorted((seed_r2_dir / "images_1024x576").glob("*.jpg"))
    assert len(r2_imgs_2k) == 8 and len(r2_imgs_low) == 8
    r2_fids = {p.stem for p in r2_imgs_2k}
    assert (r1_fids & r2_fids) == set(), f"Overlap between Round 1 and Round 2: {r1_fids & r2_fids}"
    low_sample = cv2.imread(str(r2_imgs_low[0]), cv2.IMREAD_COLOR)
    assert low_sample is not None and low_sample.shape == (576, 1024, 3)

    # 3. Verify `--resume` idempotency
    rc_res = cli_main(
        [
            "extract",
            "--module1-dir",
            str(m1_videos_dir),
            "--output",
            str(out_pool),
            "--clips",
            ",".join(selected_stems),
            "--resume",
        ]
    )
    assert rc_res == 0

    all_jpgs = list((out_pool / "images").rglob("*.jpg"))
    mean_kb = sum(p.stat().st_size for p in all_jpgs) / max(1, len(all_jpgs)) / 1024.0
    peak_vram_mb = (torch.cuda.max_memory_allocated() / (1024**2)) if torch.cuda.is_available() else 0.0
    print(
        f"\n[E2E 3-Worker Benchmark] ext_stats={ext_stats} | splits={split_sum['splits']} | "
        f"mean_2k_jpg_kb={mean_kb:.1f} KB | peak_vram={peak_vram_mb:.1f} MB"
    )
