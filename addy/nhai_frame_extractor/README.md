# NHAI `8.0 m` Sharpest-Frame Extractor, `DINOv2` Deduplicator, `2.0 km` Geo-Block Splitter & `Gemini 4 Helium` Seed Tools (`nhai_frame_extractor`)

Module 2 of the NHAI Highway Asset & Defect Detection system. Consumes Module 1 (`addy/nhai_roi_pipeline/outputs/videos_full/` and `outputs/rfp_merged_full/`) directly with **zero redundant OCR, camera calibration, or bonnet segmentation**, producing the canonical self-contained dataset pool at `addy/datasets/nhai_8m_pool/`.

---

## Architecture

| Module | File | Responsibility |
| :--- | :--- | :--- |
| **Telemetry Integrator** | `src/telemetry_integrator.py` | Trapezoidal `1 Hz` speed integration (`8.0 m` triggers), standstill suppression (`< 5.0 km/h`), short `<= 3.0 s` speed-gap bridging, in-clip distance-parameterized GPS interpolation, and chronological session-spine GPS fallback + kinematic OCR outlier filtering (`100%` valid `(lat, lon)` coverage). |
| **Sharp Window Decoder** | `src/sharp_decoder.py` | Parallel multi-clip PyAV HEVC/H.264 decoder (`--workers 3`) with smart inter-GOP keyframe skipping (`0.85 s` threshold), inspecting `[idx - 2 .. idx + 2]` (`±67 ms` @ 30 fps) on 1-channel luma strictly inside `y ∈ [v_vp - 0.05*H : v_bonnet]` (`ego_vehicle_mask == 0`) and converting only the winning frame to clean `2560×1440` BGR. |
| **`DINOv2` Deduplicator** | `src/dinov2_dedup.py` | Persistent FP16 GPU `facebook/dinov2-small` (`B=32`, `< 0.25 GB` VRAM) on road-median neutral-filled `518×294` horizon crops (`y >= v_vp - 0.12*H`), rolling `K=5` (`<= 40 m`) cosine pruning (`> 0.945`), vectorized `p85` foreground `road_edge_entropy` anomaly preservation, and hard `<= 24.0 m` max-gap guard. |
| **`2.0 km` Geo-Block Splitter** | `src/geoblock_splitter.py` | Metric tangent-plane & 3D `cKDTree` geodesic clustering into connected `2.0 km` highway geo-blocks (coupling parallel `MCW` + `SR` and opposite-direction passes), locking `data/rfp_merged` (`493` frames) + `<= 500 m` overlapping video sub-blocks to `test`, stratified `80/10/10` splitting across all 7 stretches, and strict `>= 150 m` boundary buffer isolation. |
| **`Gemini 4 Helium` Seed Tools** | `src/helium_seed_tools.py` | `prepare-helium-seed` (**native `2560×1440` zero-copy default** via `--helium-resolution native`, or optional `WxH` e.g. `1024x576`; arbitrary seed counts + incremental non-overlapping Round-2+ expansion via `--exclude-seed-dirs` with `DINOv2` & spatial repulsion) and `convert-helium-to-cvat` (`[y, x]` `0..1000` -> native CVAT 1.1 XML + `1024×576` or `native` indexed PNG masks with automatic Module 1 `SAM 2.1` `ignore_region` replacement). |
| **CLI** | `src/cli.py` | Unified `extract`, `split`, `prepare-helium-seed`, and `convert-helium-to-cvat` subcommands (including single-command `--auto-split --prepare-helium-seed` execution). |

---

## CLI Usage (Run from `addy/nhai_frame_extractor/`)

### A. Full 150-Video Extraction + `2.0 km` Split + Native-2K `480`-Frame Helium Seed Pack
```powershell
cd c:\Data\freelance\nhai-dashcam-analytics-system\addy\nhai_frame_extractor
uv run python -m src.cli extract `
  --module1-dir ..\nhai_roi_pipeline\outputs\videos_full `
  --rfp-merged-dir ..\nhai_roi_pipeline\outputs\rfp_merged_full `
  --output ..\datasets\nhai_8m_pool `
  --workers 3 `
  --auto-split `
  --prepare-helium-seed `
  --helium-resolution native `
  --helium-num-train 400 `
  --helium-num-val 80 `
  --resume
```

### B. Incremental Non-Overlapping Expansion Batch Later (e.g., `+520` Native-2K Frames for Round 2)
```powershell
cd c:\Data\freelance\nhai-dashcam-analytics-system\addy\nhai_frame_extractor
uv run python -m src.cli prepare-helium-seed `
  --dataset-dir ..\datasets\nhai_8m_pool `
  --exclude-seed-dirs ..\datasets\nhai_8m_pool\corridor_seed_480 `
  --total-frames 520 `
  --helium-resolution native `
  --append-round 2
```

### C. Convert `Gemini 4 Helium` `[y, x]` (`0..1000`) Predictions to Native-2K CVAT 1.1 XML, Dual Masks & QA Triage
```powershell
uv run python -m src.cli convert-helium-to-cvat `
  --predictions ..\datasets\vertex_batch_helium\outputs\polygons_json `
  --dataset-dir ..\datasets\nhai_8m_pool\corridor_seed_480 `
  --output-dir ..\datasets\nhai_8m_pool\corridor_seed_480\helium_cvat_2k `
  --qa-overlays flagged
```
*(Projects `[y_0_1000, x_0_1000]` directly onto `2560×1440`, repairs bowtie/hairpin polygon loops, includes all `480/480` seed frames with `SAM 2.1` `ignore_region`, and writes `helium_prelabels_cvat.xml`, `masks_2560x1440/`, `masks_1024x576/`, `cvat_review_triage.csv`, `CVAT_CLEANUP_GUIDE.md`, and 2K QA overlays.)*

### Run Unit & E2E Tests
```powershell
uv run pytest -v -s
```
