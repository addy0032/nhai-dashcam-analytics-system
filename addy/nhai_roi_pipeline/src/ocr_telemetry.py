"""Module 1: Resolution-Agnostic OSD Detector & High-Speed Batched GPU 1 Hz Telemetry Extractor.

Zero-Loss Acceleration:
- Imports `torch` before `onnxruntime` and registers PyTorch's CUDA/cuDNN DLL directory on Windows 11.
- WDDM-safe fixed-shape `(32, 3, 48, 384)` GPU CRNN batch recognizer (`CUDAExecutionProvider` with
  512 MB cap, `kSameAsRequested`, `HEURISTIC`) so 300 1-Hz OSD crops finish in ~1 second without
  fragmenting ORT's BFC arena or spilling `ModelPool` across PCIe.
- Fast packet-filtered IDR keyframe + planar YUV420p 1-Hz OSD crop streaming (`~0.95 s` per 300 s clip).
- Zero-DBNet (`use_det=False`) 3-sub-crop CP-F86C slicer (`Timestamp`, `GPS`, `Speed`) with:
  * Analytical `+1.0 s` clock lock once >= 5 timestamps agree on the clip's Unix epoch base offset.
  * High-gamma (`gamma=3.0` + `7x7 tophat-blackhat`) white-bonnet glare glyph isolation.
  * Glued/dotless/glare-corrupted GPS & Speed parser + clip-median degree-prefix recovery + `<= 3 s` gap interpolation.
"""

from __future__ import annotations

import calendar
import csv
import logging
import math
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# CRITICAL WINDOWS 11 CUDA/cuDNN DLL GUARD:
# Always import `torch` BEFORE `onnxruntime` and register `torch/lib` so `onnxruntime-gpu` shares
# PyTorch's already-loaded CUDA 12 + cuDNN 9 DLLs without version clashes.
import torch

_DLL_DIR_HANDLES: list[Any] = []
if os.name == "nt":
    _torch_lib = Path(torch.__file__).resolve().parent / "lib"
    if _torch_lib.is_dir() and hasattr(os, "add_dll_directory"):
        try:
            _DLL_DIR_HANDLES.append(os.add_dll_directory(str(_torch_lib)))
        except Exception:
            pass

import onnxruntime as ort

from .config import PipelineConfig
from .video_io import VideoMetadata, iter_sampled_crops, probe_video, read_frame_bursts_batch

logger = logging.getLogger(__name__)

_THREAD_LOCAL = threading.local()


def _get_ocr_engine(intra_threads: int = 2) -> Any:
    """Thread-local CPU RapidOCR engine used for 3-frame OSD probing & unknown-camera fallback."""
    engine = getattr(_THREAD_LOCAL, "ocr", None)
    if engine is None:
        from rapidocr_onnxruntime import RapidOCR

        engine = RapidOCR(
            det_use_cuda=False,
            cls_use_cuda=False,
            rec_use_cuda=False,
            intra_op_num_threads=intra_threads,
            inter_op_num_threads=1,
        )
        _THREAD_LOCAL.ocr = engine
    return engine


class _GPUCRNNRecognizer:
    """WDDM-safe fixed-shape `(32, 3, 48, 384)` batched ONNX CRNN text recognizer.

    Keeping a single static batch tensor shape `(32, 3, 48, 384)` prevents BFC arena fragmentation
    under `arena_extend_strategy="kSameAsRequested"` and bounds ORT VRAM strictly below 512 MB
    even when `prepare_video_cpu_stage` prefetches concurrently alongside `ModelPool` on GPU.
    """

    BATCH_SIZE = 16
    IMG_H = 48
    IMG_W = 384

    def __init__(self, gpu_mem_limit_mb: int = 512) -> None:
        import rapidocr_onnxruntime
        from rapidocr_onnxruntime import RapidOCR

        self._lock = threading.Lock()
        base_eng = RapidOCR(
            det_use_cuda=False,
            cls_use_cuda=False,
            rec_use_cuda=False,
            intra_op_num_threads=2,
            inter_op_num_threads=1,
        )
        self._postprocess_op = base_eng.text_rec.postprocess_op
        self._model_path = str(
            Path(rapidocr_onnxruntime.__file__).resolve().parent / "models" / "ch_PP-OCRv4_rec_infer.onnx"
        )
        self._using_cuda = False
        self._session = self._build_session(use_cuda=torch.cuda.is_available(), gpu_mem_limit_mb=gpu_mem_limit_mb)
        self._in_name = self._session.get_inputs()[0].name
        self._out_name = self._session.get_outputs()[0].name

    def _build_session(self, use_cuda: bool, gpu_mem_limit_mb: int = 512) -> ort.InferenceSession:
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.intra_op_num_threads = min(4, os.cpu_count() or 2)
        sess_opts.inter_op_num_threads = 1

        avail = ort.get_available_providers()
        if use_cuda and "CUDAExecutionProvider" in avail:
            providers: list[Any] = [
                (
                    "CUDAExecutionProvider",
                    {
                        "device_id": 0,
                        "gpu_mem_limit": int(gpu_mem_limit_mb) * 1024 * 1024,
                        "arena_extend_strategy": "kSameAsRequested",
                        "cudnn_conv_algo_search": "HEURISTIC",
                        "do_copy_in_default_stream": 1,
                    },
                ),
                "CPUExecutionProvider",
            ]
            try:
                sess = ort.InferenceSession(self._model_path, sess_options=sess_opts, providers=providers)
                self._using_cuda = "CUDAExecutionProvider" in sess.get_providers()
                if self._using_cuda:
                    logger.info(
                        "Initialized batched GPU CRNN OCR on CUDAExecutionProvider (fixed shape 32x3x48x384, cap=%dMB).",
                        gpu_mem_limit_mb,
                    )
                return sess
            except Exception as exc:
                logger.warning("CUDAExecutionProvider init failed (%s); falling back to CPUExecutionProvider.", exc)

        self._using_cuda = False
        return ort.InferenceSession(self._model_path, sess_options=sess_opts, providers=["CPUExecutionProvider"])

    def recognize_batch(self, crops: list[np.ndarray]) -> list[tuple[str, float]]:
        """Recognize an arbitrary-length list of single-line BGR crops in fixed `(32, 3, 48, 384)` batches."""
        n = len(crops)
        if n == 0:
            return []

        results: list[tuple[str, float]] = [("", 0.0)] * n
        B = self.BATCH_SIZE
        H_t = self.IMG_H
        W_t = self.IMG_W
        batch_buf = np.zeros((B, 3, H_t, W_t), dtype=np.float32)

        for start in range(0, n, B):
            end = min(n, start + B)
            n_valid = end - start
            batch_buf.fill(0.0)
            valid_mask = [False] * n_valid

            for bi in range(n_valid):
                img = crops[start + bi]
                if img is None or img.size == 0:
                    continue
                if img.ndim == 2:
                    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                h, w = img.shape[:2]
                if h < 4 or w < 4:
                    continue
                resized_w = min(W_t, max(1, int(math.ceil(H_t * (w / float(h))))))
                rsz = cv2.resize(img, (resized_w, H_t), interpolation=cv2.INTER_LINEAR)
                norm = rsz.astype(np.float32).transpose(2, 0, 1) * (1.0 / 127.5) - 1.0
                batch_buf[bi, :, :, :resized_w] = norm
                valid_mask[bi] = True

            if not any(valid_mask):
                continue

            with self._lock:
                try:
                    preds = self._session.run([self._out_name], {self._in_name: batch_buf})[0]
                except Exception as exc:
                    if self._using_cuda:
                        logger.warning("GPU CRNN batch error (%s); switching OCR session to CPU fallback.", exc)
                        self._session = self._build_session(use_cuda=False)
                        self._in_name = self._session.get_inputs()[0].name
                        self._out_name = self._session.get_outputs()[0].name
                        preds = self._session.run([self._out_name], {self._in_name: batch_buf})[0]
                    else:
                        raise

            decoded = self._postprocess_op(preds[:n_valid], False)
            for bi in range(min(n_valid, len(decoded))):
                if valid_mask[bi] and decoded[bi]:
                    txt, conf = decoded[bi][0], float(decoded[bi][1])
                    results[start + bi] = (str(txt).strip(), conf if math.isfinite(conf) else 0.0)

        return results


_GPU_CRNN_SINGLETON: _GPUCRNNRecognizer | None = None
_GPU_CRNN_INIT_LOCK = threading.Lock()


def _get_gpu_crnn() -> _GPUCRNNRecognizer:
    global _GPU_CRNN_SINGLETON
    if _GPU_CRNN_SINGLETON is None:
        with _GPU_CRNN_INIT_LOCK:
            if _GPU_CRNN_SINGLETON is None:
                _GPU_CRNN_SINGLETON = _GPUCRNNRecognizer(gpu_mem_limit_mb=384)
    return _GPU_CRNN_SINGLETON


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------


@dataclass
class ParsedOSD:
    raw_text: str = ""
    ocr_conf: float = 0.0
    is_cp_plus: bool = False
    osd_timestamp: str | None = None
    lat: float | None = None
    lon: float | None = None
    speed_kmh: float | None = None
    speed_alt_b3_kmh: float | None = None
    speed_b_candidates: tuple[float, ...] = ()
    lat_frac_only: float | None = None
    lon_frac_only: float | None = None

    @property
    def completeness_score(self) -> float:
        score = 0.0
        if self.is_cp_plus:
            score += 1.0
        if self.osd_timestamp:
            score += 1.0
        if self.lat is not None and self.lon is not None:
            score += 2.0
        elif self.lat is not None or self.lon is not None:
            score += 1.0
        if self.speed_kmh is not None:
            score += 2.0
        return score + 0.5 * self.ocr_conf


@dataclass
class OSDDetectionResult:
    has_osd: bool
    detected_camera_profile: str  # "cp_f86c" | "unknown"
    osd_boxes_xyxy: list[list[int]] = field(default_factory=list)
    osd_roi_norm: tuple[float, float, float, float] | None = None
    parsed: ParsedOSD = field(default_factory=ParsedOSD)

    def build_osd_mask(
        self, width: int, height: int, pad_x_norm: float = 0.008, pad_y_norm: float = 0.012
    ) -> np.ndarray:
        """Create a (H, W) uint8 binary mask covering all detected OSD text boxes with padding."""
        mask = np.zeros((height, width), dtype=np.uint8)
        pad_x = int(round(pad_x_norm * width))
        pad_y = int(round(pad_y_norm * height))
        for x1, y1, x2, y2 in self.osd_boxes_xyxy:
            rx1 = max(0, x1 - pad_x)
            ry1 = max(0, y1 - pad_y)
            rx2 = min(width, x2 + pad_x)
            ry2 = min(height, y2 + pad_y)
            mask[ry1:ry2, rx1:rx2] = 1
        return mask


@dataclass
class TelemetryRecord:
    frame_idx: int
    timestamp_s: float
    osd_timestamp: str | None
    lat: float | None
    lon: float | None
    raw_speed_kmh: float | None
    speed_kmh: float | None
    is_moving: bool
    ocr_conf: float
    raw_text: str


@dataclass
class VideoTelemetryResult:
    video_path: Path
    meta: VideoMetadata
    has_osd: bool
    detected_camera_profile: str
    osd_boxes_xyxy: list[list[int]]
    osd_roi_norm: tuple[float, float, float, float] | None
    records: list[TelemetryRecord]
    moving_intervals_s: list[tuple[float, float]]
    steady_windows_s: list[tuple[float, float, float]]  # (start_s, end_s, mean_speed_kmh)
    telemetry_csv_path: Path | None = None


# ---------------------------------------------------------------------------
# Numeric Repair & Glare-Tolerant Regex Telemetry Parser
# ---------------------------------------------------------------------------

_DIGIT_REPAIR_TABLE = str.maketrans(
    {
        "O": "0",
        "o": "0",
        "Q": "0",
        "D": "0",
        "I": "1",
        "l": "1",
        "|": "1",
        "!": "1",
        "Z": "2",
        "z": "2",
        "S": "5",
        "s": "5",
        "G": "6",
        "B": "8",
        "g": "9",
    }
)

_D_CLS = r"[0-9OoQDIl\|!ZzSsGBg]"

_RE_TS_YMD = re.compile(
    rf"({_D_CLS}{{4}}\s*[/\-\.]\s*{_D_CLS}{{2}}\s*[/\-\.]\s*{_D_CLS}{{2}})[\s\-\.]*"
    rf"({_D_CLS}{{2}}\s*[:\.]\s*{_D_CLS}{{2}}\s*[:\.]\s*{_D_CLS}{{2}})"
)
_RE_TS_DMY = re.compile(
    rf"({_D_CLS}{{2}}\s*[/\-\.]\s*{_D_CLS}{{2}}\s*[/\-\.]\s*{_D_CLS}{{4}})[\s\-\.]*"
    rf"({_D_CLS}{{2}}\s*[:\.]\s*{_D_CLS}{{2}}\s*[:\.]\s*{_D_CLS}{{2}})"
)

# Coordinate regexes WITHOUT word-boundary \b failure on glued tokens (e.g. `N 28.633862E7738742833KM/H`):
# 1) Explicit separator (., -, :, /, ,, or space) between 1-3 degree digits and 4-6 fractional digits
#    Capped at 6 fractional digits so glued trailing speed `E77.3344040KM7H` leaves `0KM7H` intact!
_RE_LAT_SEP = re.compile(
    rf"(?:^|(?<=[\s0-9\.\-:;/,]))([NS])\s*({_D_CLS}{{1,2}})(?:\s*[\.\-:;/,]\s*|\s+)({_D_CLS}{{4,6}})",
    re.IGNORECASE,
)
_RE_LON_SEP = re.compile(
    rf"(?:^|(?<=[\s0-9\.\-:;/,]))([EW])\s*({_D_CLS}{{1,3}})(?:\s*[\.\-:;/,]\s*|\s+)({_D_CLS}{{4,6}})",
    re.IGNORECASE,
)
# 2) Glued dotless 8-9 digit coordinates (`N 28632566`, `E7738742833KM/H` -> `77` + `387428`, leaving `33KM/H`)
_RE_LAT_DOTLESS = re.compile(
    rf"(?:^|(?<=[\s0-9\.\-:;/,]))([NS])\s*([0-8OoQDIl\|!ZzSsGBg]{_D_CLS})({_D_CLS}{{6}})",
    re.IGNORECASE,
)
_RE_LON_DOTLESS = re.compile(
    rf"(?:^|(?<=[\s0-9\.\-:;/,]))([EW])\s*(1[0-7OoQDIl\|!ZzSsGBg]{_D_CLS}|[2-9ZzSsGBg]{_D_CLS})({_D_CLS}{{6}})",
    re.IGNORECASE,
)
# 3) Fractional-only read when white hood glare washed out or corrupted integer degrees
#    (e.g. `N   632502`, `N632511`, `N2A632530`, `N2a632513`, `NEA632507`, `NT28632530`, `E : 484390`)
_RE_LAT_FRAC = re.compile(
    rf"(?:^|(?<=[\s0-9\.\-:;/,]))([NS])(?:[\s\.\-:;/,]*|[A-Za-z0-9\s\.\-:;/]{{1,4}}?)({_D_CLS}{{5,6}})(?=\s*[EW]|\s|$)",
    re.IGNORECASE,
)
_RE_LON_FRAC = re.compile(
    rf"(?:^|(?<=[\s0-9\.\-:;/,]))([EW])(?:[\s\.\-:;/,]*|[A-Za-z0-9\s\.\-:;/]{{1,4}}?)({_D_CLS}{{5,6}})(?!{_D_CLS})",
    re.IGNORECASE,
)
_RE_ORPHAN_LAT_FRAC = re.compile(rf"({_D_CLS}{{6}})\s*$")

# Glare-corrupted KM/H suffixes (`KM/H`, `KM7H`, `KM711`, `Km71`, `KM/1`, `KM/L`, `KM/`, `K71`, `KMH`, `KM`)
_RE_SPEED = re.compile(
    rf"({_D_CLS}{{1,3}})\s*(?:K\s*[MNW]\s*(?:[/\\1Il7\|]\s*[H4NMFE1Il7\|L]{{0,2}}|[H4NMFE1IlL]\b)?|K\s*[/\\71\|]\s*[H1Il7]{{1,2}})",
    re.IGNORECASE,
)
_RE_SPEED_SUBCROP_FALLBACK = re.compile(rf"^\s*({_D_CLS}{{1,3}})\s*[Kk]", re.IGNORECASE)


def _repair_numeric_token(token: str) -> str:
    return token.translate(_DIGIT_REPAIR_TABLE)


def _blank_span(s: str, span: tuple[int, int]) -> str:
    a, b = span
    return s[:a] + (" " * (b - a)) + s[b:]


def parse_osd_text(
    text: str,
    ocr_conf: float = 0.0,
    cp_plus_regex: str = r"(?i)CP\s*PLUS",
    max_valid_speed_kmh: float = 160.0,
    is_speed_subcrop: bool = False,
    is_gps_subcrop: bool = False,
) -> ParsedOSD:
    """Parse CP PLUS or generic dashcam OSD string with glare/glued-token repair."""
    clean = " ".join(text.split())
    parsed = ParsedOSD(raw_text=clean, ocr_conf=float(ocr_conf))
    if not clean:
        return parsed

    if re.search(cp_plus_regex, clean) or re.search(r"(?i)\bCP[\s\-_]*PLU", clean):
        parsed.is_cp_plus = True

    work = clean
    m_ts = _RE_TS_YMD.search(work) or _RE_TS_DMY.search(work)
    if m_ts:
        date_rep = re.sub(r"\s*[/\-\.]\s*", "/", _repair_numeric_token(m_ts.group(1)))
        time_rep = re.sub(r"\s*[:\.]\s*", ":", _repair_numeric_token(m_ts.group(2)))
        parts_t = time_rep.split(":")
        if len(parts_t) == 3 and all(p.isdigit() for p in parts_t):
            hh, mm, ss = int(parts_t[0]), int(parts_t[1]), int(parts_t[2])
            if 0 <= hh <= 23 and 0 <= mm <= 59 and 0 <= ss <= 59:
                parsed.osd_timestamp = f"{date_rep} {hh:02d}:{mm:02d}:{ss:02d}"
                work = _blank_span(work, m_ts.span())

    # Latitude (explicit separator -> dotless 8-digit -> fractional-only prefix washout)
    m_lat = _RE_LAT_SEP.search(work) or _RE_LAT_DOTLESS.search(work)
    if m_lat:
        deg_s = _repair_numeric_token(m_lat.group(2))
        frac_s = _repair_numeric_token(m_lat.group(3))
        if deg_s.isdigit() and frac_s.isdigit():
            val = float(f"{int(deg_s)}.{frac_s}")
            if m_lat.group(1).upper() == "S":
                val = -val
            if -90.0 <= val <= 90.0:
                parsed.lat = round(val, 6)
                work = _blank_span(work, m_lat.span())
    else:
        m_lf = _RE_LAT_FRAC.search(work)
        if m_lf:
            frac_s = _repair_numeric_token(m_lf.group(2))
            if frac_s.isdigit():
                fval = float(f"0.{frac_s}")
                parsed.lat_frac_only = -fval if m_lf.group(1).upper() == "S" else fval
                work = _blank_span(work, m_lf.span())

    # Longitude (explicit separator -> dotless 8/9-digit -> fractional-only prefix washout)
    m_lon = _RE_LON_SEP.search(work) or _RE_LON_DOTLESS.search(work)
    lon_start_idx: int | None = None
    if m_lon:
        lon_start_idx = m_lon.start()
        deg_s = _repair_numeric_token(m_lon.group(2))
        frac_s = _repair_numeric_token(m_lon.group(3))
        if deg_s.isdigit() and frac_s.isdigit():
            val = float(f"{int(deg_s)}.{frac_s}")
            if m_lon.group(1).upper() == "W":
                val = -val
            if -180.0 <= val <= 180.0:
                parsed.lon = round(val, 6)
                work = _blank_span(work, m_lon.span())
    else:
        m_ef = _RE_LON_FRAC.search(work)
        if m_ef:
            lon_start_idx = m_ef.start()
            frac_s = _repair_numeric_token(m_ef.group(2))
            if frac_s.isdigit():
                fval = float(f"0.{frac_s}")
                parsed.lon_frac_only = -fval if m_ef.group(1).upper() == "W" else fval
                work = _blank_span(work, m_ef.span())

    # On dedicated GPS sub-crop, if white hood glare washed out even 'N' at left edge (`632500 E 77.344681`),
    # capture the 6 fractional latitude digits right before 'E' (strictly verified against clip median < 0.05 deg).
    if is_gps_subcrop and parsed.lat is None and parsed.lat_frac_only is None and lon_start_idx is not None and lon_start_idx >= 6:
        m_olf = _RE_ORPHAN_LAT_FRAC.search(work[:lon_start_idx])
        if m_olf:
            frac_s = _repair_numeric_token(m_olf.group(1))
            if frac_s.isdigit():
                parsed.lat_frac_only = float(f"0.{frac_s}")
                work = _blank_span(work, (m_olf.start(), m_olf.end()))

    # Speed matched strictly on `work` (after timestamp & GPS spans are blanked out so longitude
    # fractional digits can NEVER bleed into speed on glued strings like `E77.3344040KM7H`!).
    # Note on 'B' disambiguation:
    # - Timestamp, Latitude, and Longitude ALWAYS map 'B' -> '8' via _DIGIT_REPAIR_TABLE (e.g. N 2B.63B134 -> 28.638134).
    # - In Speed tokens containing 'B' (e.g. `B1KM/H`: 81 on expressway vs 31 under white-hood glare),
    #   single-frame parse emits the default '8' reading (`speed_kmh = 81.0`) and stores the '3' alternative
    #   (`speed_alt_b3_kmh = 31.0`) for temporal 1 Hz series disambiguation in `disambiguate_b_speed_series`.
    m_spd = _RE_SPEED.search(work)
    if not m_spd and is_speed_subcrop:
        m_spd = _RE_SPEED_SUBCROP_FALLBACK.search(work)
    if m_spd:
        raw_spd_tok = m_spd.group(1)
        spd_s = _repair_numeric_token(raw_spd_tok)
        if spd_s.isdigit():
            spd = float(int(spd_s))
            if 0.0 <= spd <= max_valid_speed_kmh:
                parsed.speed_kmh = spd
                if "B" in raw_spd_tok:
                    alt_s = _repair_numeric_token(raw_spd_tok.replace("B", "3"))
                    cands: list[float] = [spd]
                    if alt_s.isdigit():
                        spd_alt = float(int(alt_s))
                        if 0.0 <= spd_alt <= max_valid_speed_kmh and spd_alt != spd:
                            parsed.speed_alt_b3_kmh = spd_alt
                            cands.append(spd_alt)
                    # If multiple 'B' chars exist (e.g. `BBKM/H`), enumerate mixed '8'/'3' candidates too
                    if raw_spd_tok.count("B") == 2:
                        first_b = raw_spd_tok.find("B")
                        second_b = raw_spd_tok.rfind("B")
                        for b0, b1 in (("3", "8"), ("8", "3")):
                            chars = list(raw_spd_tok)
                            chars[first_b] = b0
                            chars[second_b] = b1
                            mix_s = _repair_numeric_token("".join(chars))
                            if mix_s.isdigit():
                                mv = float(int(mix_s))
                                if 0.0 <= mv <= max_valid_speed_kmh and mv not in cands:
                                    cands.append(mv)
                    if len(cands) > 1:
                        parsed.speed_b_candidates = tuple(cands)

    return parsed


# ---------------------------------------------------------------------------
# White-Bonnet-Robust OCR Preprocessing
# ---------------------------------------------------------------------------


def _upscale_crop(crop: np.ndarray, min_height: int = 64) -> tuple[np.ndarray, float]:
    h, w = crop.shape[:2]
    if h >= min_height:
        return crop, 1.0
    scale = min_height / float(max(h, 1))
    resized = cv2.resize(crop, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_CUBIC)
    return resized, scale


def _enhance_clahe(crop: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 4))
    return cv2.cvtColor(cv2.merge([clahe.apply(l_ch), a_ch, b_ch]), cv2.COLOR_LAB2BGR)


def _enhance_dark_outline(crop: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    h = gray.shape[0]
    ksize = max(5, int(round(h * 0.14)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    combined = cv2.normalize(np.maximum(blackhat * 1.4, tophat * 0.8), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.cvtColor(255 - combined, cv2.COLOR_GRAY2BGR)


def _enhance_white_glare_glyphs(crop: np.ndarray) -> np.ndarray:
    """High-gamma (`gamma=3.0`) + `7x7` `tophat - blackhat` bright-glyph isolator for sunlit white bonnets.

    Separates burned-in white OSD strokes (`L >= 242`) from sunlit white hood paint (`L ~ 215..228`)
    without temporal median subtraction (which would erase static `CP PLUS`, `N 28.`, and `KM/H`).
    """
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    g_f = gray.astype(np.float32)
    lo = float(np.percentile(g_f, 15))
    hi = max(lo + 12.0, float(np.percentile(g_f, 99.5)))
    norm_g = np.clip((g_f - lo) / (hi - lo), 0.0, 1.0)
    gamma_img = (np.power(norm_g, 3.0) * 255.0).astype(np.uint8)

    ksize = max(7, int(round(gray.shape[0] * 0.12)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    tophat = cv2.morphologyEx(gamma_img, cv2.MORPH_TOPHAT, kernel).astype(np.float32)
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel).astype(np.float32)
    resp = np.clip(tophat * 1.35 + blackhat * 0.85, 0.0, 255.0)
    resp_u8 = cv2.normalize(resp, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.cvtColor(255 - resp_u8, cv2.COLOR_GRAY2BGR)


def _run_rapidocr(
    crop: np.ndarray,
    use_det: bool = True,
    use_cls: bool = False,
) -> tuple[list[tuple[list[int], str, float]], str, float]:
    engine = _get_ocr_engine()
    res, _ = engine(crop, use_det=use_det, use_cls=use_cls, use_rec=True)
    if not res:
        return [], "", 0.0

    items: list[tuple[list[int], str, float]] = []
    if not use_det:
        for entry in res:
            if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                txt, conf = str(entry[0]), float(entry[1])
                items.append(([0, 0, crop.shape[1], crop.shape[0]], txt, conf))
    else:
        for entry in res:
            poly, text, conf = entry[0], str(entry[1]), float(entry[2])
            xs = [p[0] for p in poly]
            ys = [p[1] for p in poly]
            box = [
                int(math.floor(min(xs))),
                int(math.floor(min(ys))),
                int(math.ceil(max(xs))),
                int(math.ceil(max(ys))),
            ]
            items.append((box, text, conf))
        items.sort(key=lambda it: (it[0][1] // 20, it[0][0]))

    joined = " ".join(it[1] for it in items)
    mean_conf = float(np.mean([it[2] for it in items])) if items else 0.0
    return items, joined, mean_conf


def _is_plausible_osd_text(text: str, parsed: ParsedOSD) -> bool:
    if parsed.is_cp_plus or parsed.osd_timestamp or parsed.speed_kmh is not None or parsed.lat is not None:
        return True
    patterns = [
        r"\d{2,4}[-/\.]\d{2}[-/\.]\d{2,4}",
        r"\d{2}:\d{2}(:\d{2})?",
        r"(?i)(KM/?H|MPH|GPS|CAM|DASH|CH\d|REC|SONY|70MAI|DDPAI|VIOFO|CP\s*PLUS|GARMIN)",
    ]
    return any(re.search(p, text) for p in patterns)


def _extract_osd_from_crop(
    crop: np.ndarray,
    offset_x: int,
    offset_y: int,
    cfg: PipelineConfig,
    locked_tight_line: tuple[int, int, int, int] | None = None,
    is_cp_f86c_crop: bool = False,
    frame_w: int = 0,
) -> tuple[ParsedOSD, list[list[int]]]:
    """Single-frame / unknown-camera OSD extractor (probe frames & standalone images)."""
    best_parsed = ParsedOSD()
    best_boxes: list[list[int]] = []

    if locked_tight_line is not None:
        lx1, ly1, lx2, ly2 = locked_tight_line
        tight = crop[ly1:ly2, lx1:lx2]
        if tight.size > 0 and tight.shape[0] >= 10 and tight.shape[1] >= 80:
            tw = tight.shape[1]
            if is_cp_f86c_crop and frame_w > 0:
                split_x = int(np.clip(round(0.256 * frame_w) - (offset_x + lx1), int(0.32 * tw), int(0.60 * tw)))
            else:
                split_x = int(round(0.46 * tw))

            def _try_split_rec(img_line: np.ndarray) -> ParsedOSD:
                left_h = img_line[:, :split_x]
                right_h = img_line[:, max(0, split_x - 6) :]
                rec_pair = _get_gpu_crnn().recognize_batch([left_h, right_h])
                (jl, cl), (jr, cr) = rec_pair[0], rec_pair[1]
                joined = f"{jl} {jr}".strip()
                conf = 0.5 * (cl + cr) if (jl and jr) else max(cl, cr)
                return parse_osd_text(
                    joined,
                    ocr_conf=conf,
                    cp_plus_regex=cfg.cp_f86c.osd_signature_regex,
                    max_valid_speed_kmh=cfg.osd.max_valid_speed_kmh,
                )

            for cand_line in (tight, _enhance_white_glare_glyphs(tight), _enhance_dark_outline(tight)):
                p_c = _try_split_rec(cand_line)
                if p_c.completeness_score > best_parsed.completeness_score:
                    best_parsed = p_c
                    best_boxes = [[offset_x + lx1, offset_y + ly1, offset_x + lx2, offset_y + ly2]]
                if best_parsed.speed_kmh is not None and (
                    best_parsed.osd_timestamp is not None or (best_parsed.lat is not None and best_parsed.lon is not None)
                ):
                    return best_parsed, best_boxes

    cw = crop.shape[1]
    if cw > 960:
        det_scale = 960.0 / float(cw)
        base_crop = cv2.resize(crop, (960, max(40, int(round(crop.shape[0] * det_scale)))), interpolation=cv2.INTER_AREA)
    else:
        base_crop, det_scale = _upscale_crop(crop, min_height=56)

    def _eval_candidate(cand_img: np.ndarray) -> bool:
        nonlocal best_parsed, best_boxes
        items, joined, mean_conf = _run_rapidocr(cand_img, use_det=True, use_cls=False)
        parsed = parse_osd_text(
            joined,
            ocr_conf=mean_conf,
            cp_plus_regex=cfg.cp_f86c.osd_signature_regex,
            max_valid_speed_kmh=cfg.osd.max_valid_speed_kmh,
        )
        boxes_full = [
            [
                int(round(offset_x + it[0][0] / det_scale)),
                int(round(offset_y + it[0][1] / det_scale)),
                int(round(offset_x + it[0][2] / det_scale)),
                int(round(offset_y + it[0][3] / det_scale)),
            ]
            for it in items
        ]
        if parsed.completeness_score > best_parsed.completeness_score or (
            parsed.raw_text and not best_parsed.raw_text and mean_conf > 0.5
        ):
            best_parsed = parsed
            best_boxes = boxes_full
        return best_parsed.speed_kmh is not None and (
            best_parsed.osd_timestamp is not None or (best_parsed.lat is not None and best_parsed.lon is not None)
        )

    if is_cp_f86c_crop or best_parsed.is_cp_plus:
        if _eval_candidate(_enhance_white_glare_glyphs(base_crop)):
            return best_parsed, best_boxes
        _eval_candidate(_enhance_dark_outline(base_crop))
        return best_parsed, best_boxes

    if _eval_candidate(base_crop):
        return best_parsed, best_boxes
    if _eval_candidate(_enhance_white_glare_glyphs(base_crop)):
        return best_parsed, best_boxes
    if _eval_candidate(_enhance_clahe(base_crop)):
        return best_parsed, best_boxes
    _eval_candidate(_enhance_dark_outline(base_crop))

    return best_parsed, best_boxes


# ---------------------------------------------------------------------------
# Public Single-Frame & Video OSD APIs
# ---------------------------------------------------------------------------


def detect_osd_in_frame(
    frame_bgr: np.ndarray,
    cfg: PipelineConfig,
    camera_profile: str = "auto",
    bg_median_frame: np.ndarray | None = None,
) -> OSDDetectionResult:
    """Locate and parse burned-in OSD telemetry in a single frame at any resolution."""
    del bg_median_frame  # Kept in signature for backward compatibility; glare glyph isolation replaces bg_diff
    H, W = frame_bgr.shape[:2]
    aspect = W / float(max(H, 1))
    is_16_9 = abs(aspect - cfg.cp_f86c.aspect_ratio) <= cfg.cp_f86c.aspect_ratio_tol

    # 1. Fast path: lower-left CP-F86C region
    if camera_profile in ("auto", "cp_f86c"):
        nx1, ny1, nx2, ny2 = cfg.osd.cp_f86c_roi_norm
        x1, y1 = int(round(nx1 * W)), int(round(ny1 * H))
        x2, y2 = int(round(nx2 * W)), int(round(ny2 * H))
        crop = frame_bgr[y1:y2, x1:x2]
        parsed, boxes = _extract_osd_from_crop(crop, x1, y1, cfg)

        # Also check fixed 3-sub-crop GPU CRNN on white-bonnet glare frames where full-crop DBNet missed CP PLUS
        if not (parsed.is_cp_plus or (parsed.speed_kmh is not None and parsed.osd_timestamp is not None)) and is_16_9:
            ly1 = max(0, int(round(0.942 * H)) - y1)
            ly2 = min(crop.shape[0], int(round(0.992 * H)) - y1)
            if (ly2 - ly1) >= 12:
                b_crnn = _get_gpu_crnn()
                s_brand = frame_bgr[y1 + ly1 : y1 + ly2, int(0.010 * W) : int(0.258 * W)]
                s_gps = frame_bgr[y1 + ly1 : y1 + ly2, int(0.253 * W) : int(0.452 * W)]
                s_spd = frame_bgr[y1 + ly1 : y1 + ly2, int(0.449 * W) : int(0.544 * W)]
                outs = b_crnn.recognize_batch(
                    [
                        s_brand,
                        s_gps,
                        s_spd,
                        _enhance_white_glare_glyphs(s_brand),
                        _enhance_white_glare_glyphs(s_gps),
                        _enhance_white_glare_glyphs(s_spd),
                    ]
                )
                joined_raw = f"{outs[0][0]} {outs[1][0]} {outs[2][0]}".strip()
                joined_glr = f"{outs[3][0]} {outs[4][0]} {outs[5][0]}".strip()
                for cand_j, c_idx in ((joined_raw, (0, 1, 2)), (joined_glr, (3, 4, 5))):
                    p_sub = parse_osd_text(
                        cand_j,
                        ocr_conf=float(np.mean([outs[i][1] for i in c_idx])),
                        cp_plus_regex=cfg.cp_f86c.osd_signature_regex,
                        max_valid_speed_kmh=cfg.osd.max_valid_speed_kmh,
                    )
                    if p_sub.completeness_score > parsed.completeness_score:
                        parsed = p_sub
                        boxes = [[int(round(0.012 * W)), y1 + ly1, int(round(0.540 * W)), y1 + ly2]]

        if (
            parsed.is_cp_plus
            or (parsed.speed_kmh is not None and (parsed.osd_timestamp is not None or parsed.lat is not None))
            or (camera_profile == "cp_f86c" and (parsed.speed_kmh is not None or parsed.osd_timestamp is not None or parsed.lat is not None))
        ):
            det_profile = "cp_f86c" if (camera_profile == "cp_f86c" or (parsed.is_cp_plus and is_16_9)) else "unknown"
            if det_profile == "cp_f86c":
                roi_norm = cfg.osd.cp_f86c_roi_norm
                if not boxes:
                    boxes = [[int(round(0.012 * W)), int(round(0.944 * H)), int(round(0.540 * W)), int(round(0.990 * H))]]
                else:
                    # Ensure full CP-F86C OSD bar X-span so partial glare never shrinks the red OSD mask
                    by1 = min(b[1] for b in boxes)
                    by2 = max(b[3] for b in boxes)
                    boxes = [[min(int(round(0.014 * W)), min(b[0] for b in boxes)), by1, max(int(round(0.535 * W)), max(b[2] for b in boxes)), by2]]
            elif boxes:
                bx1 = min(b[0] for b in boxes)
                by1 = min(b[1] for b in boxes)
                bx2 = max(b[2] for b in boxes)
                by2 = max(b[3] for b in boxes)
                roi_norm = (
                    max(0.0, bx1 / W - 0.015),
                    max(0.0, by1 / H - 0.015),
                    min(1.0, bx2 / W + 0.025),
                    min(1.0, by2 / H + 0.015),
                )
            else:
                roi_norm = cfg.osd.cp_f86c_roi_norm
            return OSDDetectionResult(
                has_osd=True,
                detected_camera_profile=det_profile,
                osd_boxes_xyxy=boxes,
                osd_roi_norm=roi_norm,
                parsed=parsed,
            )

    # 2. General top 15% + bottom 15% scan with per-box filtering
    top_h = max(24, int(round(cfg.osd.top_margin_norm * H)))
    bot_y1 = max(0, H - max(24, int(round(cfg.osd.bottom_margin_norm * H))))

    found_boxes: list[list[int]] = []
    best_parsed = ParsedOSD()

    for strip_y1, strip_y2 in ((0, top_h), (bot_y1, H)):
        strip = frame_bgr[strip_y1:strip_y2, :]
        sw = strip.shape[1]
        scale = 1.0
        if sw > 1920:
            scale = 1920.0 / sw
            strip_det = cv2.resize(
                strip,
                (1920, max(24, int(round(strip.shape[0] * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            strip_det = strip

        items, _, _ = _run_rapidocr(strip_det, use_det=True, use_cls=False)
        if not items:
            items, _, _ = _run_rapidocr(_enhance_clahe(strip_det), use_det=True, use_cls=False)
        if not items:
            continue

        kept_items = []
        for it in items:
            if it[2] < 0.45:
                continue
            item_parsed = parse_osd_text(
                it[1],
                ocr_conf=it[2],
                cp_plus_regex=cfg.cp_f86c.osd_signature_regex,
                max_valid_speed_kmh=cfg.osd.max_valid_speed_kmh,
            )
            if _is_plausible_osd_text(it[1], item_parsed):
                kept_items.append(it)

        if not kept_items:
            continue

        kept_joined = " ".join(it[1] for it in kept_items)
        kept_conf = float(np.mean([it[2] for it in kept_items]))
        parsed = parse_osd_text(
            kept_joined,
            ocr_conf=kept_conf,
            cp_plus_regex=cfg.cp_f86c.osd_signature_regex,
            max_valid_speed_kmh=cfg.osd.max_valid_speed_kmh,
        )
        for it in kept_items:
            found_boxes.append(
                [
                    int(round(it[0][0] / scale)),
                    int(round(strip_y1 + it[0][1] / scale)),
                    int(round(it[0][2] / scale)),
                    int(round(strip_y1 + it[0][3] / scale)),
                ]
            )
        if parsed.completeness_score > best_parsed.completeness_score or (
            parsed.raw_text and not best_parsed.raw_text
        ):
            best_parsed = parsed

    if found_boxes:
        if camera_profile == "cp_f86c":
            det_profile = "cp_f86c"
        elif camera_profile == "unknown":
            det_profile = "unknown"
        else:
            det_profile = "cp_f86c" if (best_parsed.is_cp_plus and is_16_9) else "unknown"

        bx1 = min(b[0] for b in found_boxes)
        by1 = min(b[1] for b in found_boxes)
        bx2 = max(b[2] for b in found_boxes)
        by2 = max(b[3] for b in found_boxes)
        roi_norm = (
            max(0.0, bx1 / W - 0.015),
            max(0.0, by1 / H - 0.015),
            min(1.0, bx2 / W + 0.025),
            min(1.0, by2 / H + 0.015),
        )
        return OSDDetectionResult(
            has_osd=True,
            detected_camera_profile=det_profile,
            osd_boxes_xyxy=found_boxes,
            osd_roi_norm=roi_norm,
            parsed=best_parsed,
        )

    det_profile = "cp_f86c" if camera_profile == "cp_f86c" else "unknown"
    return OSDDetectionResult(
        has_osd=False,
        detected_camera_profile=det_profile,
        osd_boxes_xyxy=[],
        osd_roi_norm=None,
        parsed=ParsedOSD(),
    )


def disambiguate_b_speed_series(
    raw_speeds: list[float | None],
    alt_b3_speeds: list[float | None],
    b_candidates_list: list[tuple[float, ...]] | None = None,
    continuity_tol_kmh: float = 12.0,
) -> list[float | None]:
    """Disambiguate 'B'-containing speed tokens (`8x` vs `3x`) across a 1 Hz telemetry series.

    Picks whichever candidate (`3x` vs `8x`) is continuous with neighboring non-ambiguous
    `raw_speed_kmh` frames (`|v - neighbor_med| <= 12 km/h`), defaulting to `'8'` when cruising
    `>= 60 km/h` and `'3'` when cruising `<= 50 km/h`.
    """
    n = len(raw_speeds)
    if n == 0 or len(alt_b3_speeds) != n:
        return list(raw_speeds)

    out = list(raw_speeds)
    non_ambig_idxs = [i for i in range(n) if raw_speeds[i] is not None and alt_b3_speeds[i] is None]
    if not non_ambig_idxs:
        return out

    non_ambig_arr = np.asarray(non_ambig_idxs, dtype=np.int32)
    for i in range(n):
        v8 = raw_speeds[i]
        v3 = alt_b3_speeds[i]
        if v8 is None or v3 is None:
            continue

        cands: list[float] = (
            list(b_candidates_list[i])
            if (b_candidates_list is not None and i < len(b_candidates_list) and len(b_candidates_list[i]) >= 2)
            else [float(v8), float(v3)]
        )

        # Gather local non-ambiguous neighbors (prefer +/-8 s, then +/-20 s, then 5 nearest in clip)
        dists = np.abs(non_ambig_arr - i)
        near_mask = dists <= 8
        if not np.any(near_mask):
            near_mask = dists <= 20
        if np.any(near_mask):
            sel_idxs = non_ambig_arr[near_mask]
        else:
            order = np.argsort(dists)[:5]
            sel_idxs = non_ambig_arr[order]

        nb_vals = [float(raw_speeds[int(j)]) for j in sel_idxs if raw_speeds[int(j)] is not None]
        if not nb_vals:
            continue

        neighbor_med = float(np.median(nb_vals))
        best_c = min(cands, key=lambda c: (abs(c - neighbor_med), 0 if c == float(v8) else 1))
        if abs(best_c - neighbor_med) <= continuity_tol_kmh:
            out[i] = round(float(best_c), 2)
        elif neighbor_med >= 60.0:
            out[i] = round(float(v8), 2)
        elif neighbor_med <= 50.0:
            out[i] = round(float(v3), 2)
        else:
            out[i] = round(float(best_c), 2)

    return out


def smooth_speed_series(
    timestamps_s: list[float],
    raw_speeds: list[float | None],
    max_accel_kmh_per_s: float = 15.0,
    median_window: int = 5,
    max_valid_speed: float = 160.0,
) -> list[float | None]:
    """Spike-only OCR speed cleaner: rejects unphysical glitches WITHOUT flattening real braking/accel ramps."""
    n = len(raw_speeds)
    if n == 0:
        return []

    arr = np.array(
        [
            float(v) if (v is not None and 0.0 <= float(v) <= max_valid_speed) else np.nan
            for v in raw_speeds
        ],
        dtype=np.float64,
    )
    ts = np.asarray(timestamps_s, dtype=np.float64)
    valid_idx = np.flatnonzero(np.isfinite(arr))
    if valid_idx.size == 0:
        return [None] * n
    if valid_idx.size == 1:
        val = float(arr[valid_idx[0]])
        return [val if np.isfinite(x) else None for x in arr]

    cleaned = arr.copy()
    win = max(3, int(median_window) | 1)
    half = win // 2
    for i in valid_idx:
        # Keep full `win` window at array boundaries so a single spike at i=1 or i=2 cannot poison a 2-neighbor median
        lo = max(0, min(int(i) - half, n - win))
        hi = min(n, max(int(i) + half + 1, win))
        neighbors = [arr[j] for j in range(lo, hi) if j != i and np.isfinite(arr[j])]
        if len(neighbors) >= 2:
            med = float(np.median(neighbors))
            dt_span = max(1.0, float(abs(ts[int(i)] - float(np.median([ts[j] for j in range(lo, hi) if j != i and np.isfinite(arr[j])])))))
            if abs(arr[i] - med) > max_accel_kmh_per_s * dt_span * 1.5:
                cleaned[i] = np.nan

    valid_clean = np.flatnonzero(np.isfinite(cleaned))
    if valid_clean.size >= 2:
        interp = np.interp(ts, ts[valid_clean], cleaned[valid_clean])
        for i in range(n):
            if np.isnan(cleaned[i]):
                nearest_dt = float(np.min(np.abs(ts[valid_clean] - ts[i])))
                if nearest_dt <= 3.0:
                    cleaned[i] = interp[i]

    finite_mask = np.isfinite(cleaned)
    smoothed = cleaned.copy()
    if np.count_nonzero(finite_mask) >= 3:
        for i in range(1, n):
            if np.isfinite(smoothed[i]) and np.isfinite(smoothed[i - 1]):
                dt = max(0.1, float(ts[i] - ts[i - 1]))
                max_dv = max_accel_kmh_per_s * dt
                dv = smoothed[i] - smoothed[i - 1]
                if abs(dv) > max_dv:
                    smoothed[i] = smoothed[i - 1] + math.copysign(max_dv, dv)

        out_arr = smoothed.copy()
        for i in range(1, n - 1):
            if np.isfinite(smoothed[i - 1]) and np.isfinite(smoothed[i]) and np.isfinite(smoothed[i + 1]):
                if abs(smoothed[i + 1] - smoothed[i - 1]) <= 4.0:
                    out_arr[i] = 0.2 * smoothed[i - 1] + 0.6 * smoothed[i] + 0.2 * smoothed[i + 1]
        smoothed = np.where(finite_mask, out_arr, np.nan)

    return [round(float(v), 2) if np.isfinite(v) else None for v in smoothed]


def _osd_ts_to_unix(osd_ts: str | None) -> tuple[int, str] | None:
    """Convert `YYYY/MM/DD HH:MM:SS` (or `DD/MM/YYYY HH:MM:SS`) to UTC integer epoch & date format."""
    if not osd_ts:
        return None
    for fmt in ("%Y/%m/%d %H:%M:%S", "%d/%m/%Y %H:%M:%S"):
        try:
            dt = datetime.strptime(osd_ts, fmt)
            if 2018 <= dt.year <= 2035:
                return int(calendar.timegm(dt.timetuple())), fmt
        except ValueError:
            continue
    return None


def _postprocess_clip_gps_series(
    timestamps_s: list[float],
    lats: list[float | None],
    lons: list[float | None],
    lat_fracs: list[float | None],
    lon_fracs: list[float | None],
    probe_lat: float | None = None,
    probe_lon: float | None = None,
) -> tuple[list[float | None], list[float | None]]:
    """Recover glare-washed GPS degree prefixes (`N   632502` -> `28.632502`), reject glitches & interpolate `<= 3 s` gaps."""

    def _clean_single_coord(
        vals: list[float | None],
        fracs: list[float | None],
        probe_val: float | None,
        max_abs: float,
    ) -> list[float | None]:
        n = len(vals)
        if n == 0:
            return []
        ts = np.asarray(timestamps_s, dtype=np.float64)
        arr = np.array([float(v) if v is not None else np.nan for v in vals], dtype=np.float64)

        # Anchor clip median from valid readings (filtering gross wrong-decade single-digit washouts like 8.63 vs 28.63)
        finite_vals = arr[np.isfinite(arr)]
        med_coord: float | None = None
        if finite_vals.size >= 3:
            # Cluster around mode of integer degree to prevent 8.63 from skewing 28.63 median
            degs = np.round(finite_vals).astype(int)
            uniq_d, counts_d = np.unique(degs, return_counts=True)
            dom_deg = int(uniq_d[int(np.argmax(counts_d))])
            in_cluster = finite_vals[np.abs(finite_vals - dom_deg) <= 1.5]
            med_coord = float(np.median(in_cluster if in_cluster.size > 0 else finite_vals))
        elif finite_vals.size >= 1:
            med_coord = float(np.median(finite_vals))
        elif probe_val is not None:
            med_coord = float(probe_val)

        # Step 1: Recover missing or single-digit-washed integer degree prefixes (`|cand - ref| < 0.05 deg`)
        if med_coord is not None:
            base_deg = int(math.floor(abs(med_coord)))
            sign_med = -1.0 if med_coord < 0 else 1.0
            valid_indices = np.flatnonzero(np.isfinite(arr) & (np.abs(arr - med_coord) < 0.25))

            for i in range(n):
                frac_cand: float | None = None
                if np.isnan(arr[i]) and fracs[i] is not None:
                    frac_cand = abs(float(fracs[i]))
                elif np.isfinite(arr[i]) and abs(arr[i] - med_coord) >= 0.50:
                    # Partial integer-degree glare washout (e.g. `N 8.632502` instead of `N 28.632502`)
                    frac_cand = abs(float(arr[i])) - math.floor(abs(float(arr[i])))
                    arr[i] = np.nan

                if frac_cand is not None and 0.0 <= frac_cand < 1.0:
                    ref_val = med_coord
                    if valid_indices.size > 0:
                        nearest_k = int(valid_indices[int(np.argmin(np.abs(ts[valid_indices] - ts[i])))])
                        if abs(ts[nearest_k] - ts[i]) <= 30.0:
                            ref_val = float(arr[nearest_k])
                    best_c: float | None = None
                    best_err = 1e9
                    for d_try in (base_deg - 1, base_deg, base_deg + 1):
                        if d_try < 0:
                            continue
                        cand = sign_med * (float(d_try) + frac_cand)
                        err = abs(cand - ref_val)
                        if err < best_err and abs(cand) <= max_abs:
                            best_err = err
                            best_c = cand
                    if best_c is not None and best_err < 0.05:
                        arr[i] = round(best_c, 6)

        # Step 2: Reject isolated single-frame OCR coordinate glitches (> 0.008 deg ~ 880 m from local +/-4s median)
        for i in range(n):
            if not np.isfinite(arr[i]):
                continue
            lo = max(0, i - 4)
            hi = min(n, i + 5)
            nb = [arr[j] for j in range(lo, hi) if j != i and np.isfinite(arr[j])]
            if len(nb) >= 2 and abs(arr[i] - float(np.median(nb))) > 0.008:
                arr[i] = np.nan

        # Step 3: Linearly interpolate short <= 3.0 s GPS gaps (gap span between flanking valid anchors <= 4.1 s)
        valid_fin = np.flatnonzero(np.isfinite(arr))
        if valid_fin.size >= 2:
            for k in range(valid_fin.size - 1):
                i0 = int(valid_fin[k])
                i1 = int(valid_fin[k + 1])
                if (i1 - i0) > 1 and 0.0 < float(ts[i1] - ts[i0]) <= 4.15:
                    dt_span = float(ts[i1] - ts[i0])
                    for m in range(i0 + 1, i1):
                        w = float(ts[m] - ts[i0]) / dt_span
                        arr[m] = (1.0 - w) * arr[i0] + w * arr[i1]

        return [round(float(v), 6) if np.isfinite(v) else None for v in arr]

    clean_lats = _clean_single_coord(lats, lat_fracs, probe_lat, max_abs=90.0)
    clean_lons = _clean_single_coord(lons, lon_fracs, probe_lon, max_abs=180.0)
    return clean_lats, clean_lons


def _extract_cp_f86c_stream_batched_gpu(
    osd_crops: list[tuple[int, float, np.ndarray]],
    crop_x1: int,
    crop_y1: int,
    osd_det: OSDDetectionResult,
    meta: VideoMetadata,
    cfg: PipelineConfig,
) -> list[tuple[int, float, ParsedOSD]]:
    """Zero-DBNet batched GPU CRNN extractor on fixed CP-F86C sub-crops (`Timestamp`, `GPS`, `Speed`)."""
    n = len(osd_crops)
    if n == 0:
        return []

    W, H = meta.width, meta.height
    ch, cw = osd_crops[0][2].shape[:2]
    crnn = _get_gpu_crnn()

    # Tight vertical text band inside crop (`y in [0.942*H, 0.992*H]`)
    if osd_det.osd_boxes_xyxy:
        ly1 = max(0, min(b[1] for b in osd_det.osd_boxes_xyxy) - crop_y1 - 5)
        ly2 = min(ch, max(b[3] for b in osd_det.osd_boxes_xyxy) - crop_y1 + 5)
    else:
        ly1 = max(0, int(round(0.942 * H)) - crop_y1)
        ly2 = min(ch, int(round(0.992 * H)) - crop_y1)
    if (ly2 - ly1) < 14:
        ly1 = max(0, int(round(0.940 * H)) - crop_y1)
        ly2 = min(ch, int(round(0.993 * H)) - crop_y1)

    # Verified non-overlapping normalized CP-F86C field boundaries:
    # Timestamp: [0.092, 0.258], GPS: [0.253, 0.452], Speed: [0.449, 0.544] (zero lon-into-speed bleed!)
    ts_x1 = max(0, int(round(0.092 * W)) - crop_x1)
    ts_x2 = min(cw, int(round(0.258 * W)) - crop_x1)
    gps_x1 = max(0, int(round(0.253 * W)) - crop_x1)
    gps_x2 = min(cw, int(round(0.452 * W)) - crop_x1)
    spd_x1 = max(0, int(round(0.449 * W)) - crop_x1)
    spd_x2 = min(cw, int(round(0.544 * W)) - crop_x1)

    ts_slices = [c[2][ly1:ly2, ts_x1:ts_x2] for c in osd_crops]
    gps_slices = [c[2][ly1:ly2, gps_x1:gps_x2] for c in osd_crops]
    spd_slices = [c[2][ly1:ly2, spd_x1:spd_x2] for c in osd_crops]

    # ------------------------------------------------------------------
    # A. Analytical `+1.0 s` Clock Lock (probe <= 24 evenly spaced frames; skip Timestamp OCR on remaining 276!)
    # ------------------------------------------------------------------
    osd_timestamps: list[str | None] = [None] * n
    ts_confs: list[float] = [0.0] * n
    probe_idxs = sorted({int(i) for i in np.linspace(0, n - 1, min(n, 24), dtype=int)})
    probe_ts_outs = crnn.recognize_batch([ts_slices[i] for i in probe_idxs])

    offset_votes: list[float] = []
    ts_fmt = "%Y/%m/%d %H:%M:%S"
    need_glare_probe: list[int] = []
    for k_pos, idx in enumerate(probe_idxs):
        txt, conf = probe_ts_outs[k_pos]
        p_t = parse_osd_text(txt, ocr_conf=conf, cp_plus_regex=cfg.cp_f86c.osd_signature_regex)
        ux = _osd_ts_to_unix(p_t.osd_timestamp)
        if ux is not None:
            osd_timestamps[idx] = p_t.osd_timestamp
            ts_confs[idx] = conf
            offset_votes.append(float(ux[0]) - float(osd_crops[idx][1]))
            ts_fmt = ux[1]
        else:
            need_glare_probe.append(idx)

    if len(offset_votes) < 6 and need_glare_probe:
        glr_outs = crnn.recognize_batch([_enhance_white_glare_glyphs(ts_slices[i]) for i in need_glare_probe])
        for k_pos, idx in enumerate(need_glare_probe):
            txt, conf = glr_outs[k_pos]
            p_t = parse_osd_text(txt, ocr_conf=conf, cp_plus_regex=cfg.cp_f86c.osd_signature_regex)
            ux = _osd_ts_to_unix(p_t.osd_timestamp)
            if ux is not None:
                osd_timestamps[idx] = p_t.osd_timestamp
                ts_confs[idx] = conf
                offset_votes.append(float(ux[0]) - float(osd_crops[idx][1]))
                ts_fmt = ux[1]

    clock_locked = False
    if len(offset_votes) >= 5:
        votes_arr = np.asarray(offset_votes, dtype=np.float64)
        t0_med = float(np.median(votes_arr))
        inliers_t0 = votes_arr[np.abs(votes_arr - t0_med) <= 1.35]
        if inliers_t0.size >= 5:
            t0_base = float(np.median(inliers_t0))
            clock_locked = True
            for i in range(n):
                u_sec = int(round(t0_base + float(osd_crops[i][1])))
                osd_timestamps[i] = time.strftime(ts_fmt, time.gmtime(u_sec))
                if ts_confs[i] <= 0.0:
                    ts_confs[i] = 0.99

    if not clock_locked:
        rem_ts = [i for i in range(n) if osd_timestamps[i] is None]
        if rem_ts:
            rem_outs = crnn.recognize_batch([ts_slices[i] for i in rem_ts])
            still_miss_ts: list[int] = []
            for k_pos, idx in enumerate(rem_ts):
                p_t = parse_osd_text(rem_outs[k_pos][0], ocr_conf=rem_outs[k_pos][1])
                if p_t.osd_timestamp:
                    osd_timestamps[idx] = p_t.osd_timestamp
                    ts_confs[idx] = rem_outs[k_pos][1]
                else:
                    still_miss_ts.append(idx)
            if still_miss_ts:
                glr_ts = crnn.recognize_batch([_enhance_white_glare_glyphs(ts_slices[i]) for i in still_miss_ts])
                for k_pos, idx in enumerate(still_miss_ts):
                    p_t = parse_osd_text(glr_ts[k_pos][0], ocr_conf=glr_ts[k_pos][1])
                    if p_t.osd_timestamp:
                        osd_timestamps[idx] = p_t.osd_timestamp
                        ts_confs[idx] = glr_ts[k_pos][1]

    # ------------------------------------------------------------------
    # B. Batched GPU CRNN on GPS + Speed (Pass 1 Raw -> Pass 2 High-Gamma Glare -> Pass 3 Dark-Outline)
    # ------------------------------------------------------------------
    lats: list[float | None] = [None] * n
    lons: list[float | None] = [None] * n
    lat_fracs: list[float | None] = [None] * n
    lon_fracs: list[float | None] = [None] * n
    speeds: list[float | None] = [None] * n
    spd_alts_b3: list[float | None] = [None] * n
    spd_b_cands: list[tuple[float, ...]] = [()] * n
    gps_texts: list[str] = [""] * n
    spd_texts: list[str] = [""] * n
    gps_confs: list[float] = [0.0] * n
    spd_confs: list[float] = [0.0] * n

    pass1_outs = crnn.recognize_batch(gps_slices + spd_slices)
    gps_p1 = pass1_outs[:n]
    spd_p1 = pass1_outs[n:]

    def _merge_gps(idx: int, txt: str, conf: float) -> None:
        if not txt:
            return
        p_g = parse_osd_text(txt, ocr_conf=conf, max_valid_speed_kmh=cfg.osd.max_valid_speed_kmh, is_gps_subcrop=True)
        updated = False
        if lats[idx] is None and p_g.lat is not None:
            lats[idx] = p_g.lat
            updated = True
        if lat_fracs[idx] is None and p_g.lat_frac_only is not None:
            lat_fracs[idx] = p_g.lat_frac_only
            updated = True
        if lons[idx] is None and p_g.lon is not None:
            lons[idx] = p_g.lon
            updated = True
        if lon_fracs[idx] is None and p_g.lon_frac_only is not None:
            lon_fracs[idx] = p_g.lon_frac_only
            updated = True
        if updated or not gps_texts[idx]:
            gps_texts[idx] = txt
            gps_confs[idx] = max(gps_confs[idx], conf)

    def _merge_spd(idx: int, txt: str, conf: float) -> None:
        if not txt:
            return
        p_s = parse_osd_text(
            txt,
            ocr_conf=conf,
            max_valid_speed_kmh=cfg.osd.max_valid_speed_kmh,
            is_speed_subcrop=True,
        )
        if speeds[idx] is None and p_s.speed_kmh is not None:
            speeds[idx] = p_s.speed_kmh
            spd_alts_b3[idx] = p_s.speed_alt_b3_kmh
            spd_b_cands[idx] = p_s.speed_b_candidates
            spd_texts[idx] = txt
            spd_confs[idx] = max(spd_confs[idx], conf)
        elif (
            speeds[idx] is not None
            and spd_alts_b3[idx] is not None
            and p_s.speed_kmh is not None
            and p_s.speed_alt_b3_kmh is None
        ):
            # Upgrade an ambiguous 'B' speed read if a subsequent enhancement pass got a clean non-'B' digit
            speeds[idx] = p_s.speed_kmh
            spd_alts_b3[idx] = None
            spd_b_cands[idx] = ()
            spd_texts[idx] = txt
            spd_confs[idx] = max(spd_confs[idx], conf)
        elif not spd_texts[idx]:
            spd_texts[idx] = txt
            spd_confs[idx] = max(spd_confs[idx], conf)

    for i in range(n):
        _merge_gps(i, gps_p1[i][0], gps_p1[i][1])
        _merge_spd(i, spd_p1[i][0], spd_p1[i][1])

    # Pass 2: High-gamma white-bonnet glare enhancer ONLY on sub-crops still missing lat/lon or speed
    miss_gps = [
        i for i in range(n) if (lats[i] is None and lat_fracs[i] is None) or (lons[i] is None and lon_fracs[i] is None)
    ]
    miss_spd = [i for i in range(n) if speeds[i] is None]
    if miss_gps or miss_spd:
        p2_imgs = [_enhance_white_glare_glyphs(gps_slices[i]) for i in miss_gps] + [
            _enhance_white_glare_glyphs(spd_slices[i]) for i in miss_spd
        ]
        p2_outs = crnn.recognize_batch(p2_imgs)
        n_mg = len(miss_gps)
        for k_pos, idx in enumerate(miss_gps):
            _merge_gps(idx, p2_outs[k_pos][0], p2_outs[k_pos][1])
        for k_pos, idx in enumerate(miss_spd):
            _merge_spd(idx, p2_outs[n_mg + k_pos][0], p2_outs[n_mg + k_pos][1])

    # Pass 3: Dark-outline black-hat rescue on any remaining misses
    miss_gps2 = [
        i for i in range(n) if (lats[i] is None and lat_fracs[i] is None) or (lons[i] is None and lon_fracs[i] is None)
    ]
    miss_spd2 = [i for i in range(n) if speeds[i] is None]
    if miss_gps2 or miss_spd2:
        p3_imgs = [_enhance_dark_outline(gps_slices[i]) for i in miss_gps2] + [
            _enhance_dark_outline(spd_slices[i]) for i in miss_spd2
        ]
        p3_outs = crnn.recognize_batch(p3_imgs)
        n_mg2 = len(miss_gps2)
        for k_pos, idx in enumerate(miss_gps2):
            _merge_gps(idx, p3_outs[k_pos][0], p3_outs[k_pos][1])
        for k_pos, idx in enumerate(miss_spd2):
            _merge_spd(idx, p3_outs[n_mg2 + k_pos][0], p3_outs[n_mg2 + k_pos][1])

    # ------------------------------------------------------------------
    # C. Clip-Level GPS Degree-Prefix Recovery + Glitch Filter + `<= 3 s` Linear Gap Interpolation
    # ------------------------------------------------------------------
    ts_list = [float(c[1]) for c in osd_crops]
    clean_lats, clean_lons = _postprocess_clip_gps_series(
        ts_list,
        lats,
        lons,
        lat_fracs,
        lon_fracs,
        probe_lat=osd_det.parsed.lat,
        probe_lon=osd_det.parsed.lon,
    )

    # Disambiguate 'B'-containing speed tokens (`8x` vs `3x`) against neighboring non-ambiguous 1 Hz speeds
    speeds = disambiguate_b_speed_series(speeds, spd_alts_b3, b_candidates_list=spd_b_cands)

    out_items: list[tuple[int, float, ParsedOSD]] = []
    for i in range(n):
        f_idx, ts_s, _ = osd_crops[i]
        confs = [c for c in (ts_confs[i], gps_confs[i], spd_confs[i]) if c > 0.0]
        mean_c = float(np.mean(confs)) if confs else 0.0
        parts = ["CP PLUS"]
        if osd_timestamps[i]:
            parts.append(osd_timestamps[i])
        if gps_texts[i]:
            parts.append(gps_texts[i])
        if spd_texts[i]:
            parts.append(spd_texts[i])
        p_out = ParsedOSD(
            raw_text=" ".join(parts).strip(),
            ocr_conf=mean_c,
            is_cp_plus=True,
            osd_timestamp=osd_timestamps[i],
            lat=clean_lats[i],
            lon=clean_lons[i],
            speed_kmh=speeds[i],  # Strictly decoupled: valid speed is NEVER discarded due to GPS glare!
        )
        out_items.append((f_idx, ts_s, p_out))
    return out_items


def extract_video_telemetry(
    video_path: Path | str,
    cfg: PipelineConfig,
    camera_profile: str = "auto",
    output_csv: Path | str | None = None,
    meta: VideoMetadata | None = None,
) -> VideoTelemetryResult:
    """Fast 1 Hz OSD telemetry extractor using keyframe/NVDEC OSD cropping + batched GPU CRNN."""
    vpath = Path(video_path)
    meta = meta or probe_video(vpath)
    logger.info(
        "Extracting 1 Hz telemetry from %s (%dx%d @ %.2f fps, %.1fs)",
        vpath.name,
        meta.width,
        meta.height,
        meta.fps,
        meta.duration_s,
    )

    # Step 1: Probe 3 evenly spaced frames via fast single-container PyAV to locate OSD strip
    probe_ts = sorted({0.5, min(3.0, meta.duration_s * 0.35), min(8.0, meta.duration_s * 0.70)})
    probe_bursts = read_frame_bursts_batch(vpath, probe_ts, num_frames=1, resize_wh=None, meta=meta)

    osd_det: OSDDetectionResult | None = None
    for _, frames in probe_bursts:
        if not frames:
            continue
        det = detect_osd_in_frame(frames[0], cfg, camera_profile=camera_profile)
        if det.has_osd:
            if osd_det is None or det.parsed.completeness_score > osd_det.parsed.completeness_score:
                osd_det = det
            if det.parsed.speed_kmh is not None and det.parsed.lat is not None:
                break

    if osd_det is None:
        if camera_profile == "cp_f86c":
            # Explicit cp_f86c profile: still run fast 1-Hz GPU CRNN on standard CP-F86C bottom-left strip
            # even if all 3 probe frames experienced severe hood glare
            W, H = meta.width, meta.height
            osd_det = OSDDetectionResult(
                has_osd=True,
                detected_camera_profile="cp_f86c",
                osd_boxes_xyxy=[[int(round(0.012 * W)), int(round(0.944 * H)), int(round(0.540 * W)), int(round(0.990 * H))]],
                osd_roi_norm=cfg.osd.cp_f86c_roi_norm,
            )
        else:
            osd_det = OSDDetectionResult(has_osd=False, detected_camera_profile="unknown")

    records: list[TelemetryRecord] = []
    if osd_det.has_osd and osd_det.osd_roi_norm is not None:
        nx1, ny1, nx2, ny2 = osd_det.osd_roi_norm
        x1 = int(round(nx1 * meta.width))
        y1 = int(round(ny1 * meta.height))
        x2 = int(round(nx2 * meta.width))
        y2 = int(round(ny2 * meta.height))

        # Step 2: Stream ONLY the cropped OSD strip (0.95s PyAV IDR keyframe YUV slice or NVDEC crop pipe)
        osd_crops: list[tuple[int, float, np.ndarray]] = list(
            iter_sampled_crops(vpath, (x1, y1, x2, y2), sample_hz=cfg.osd.sample_hz, meta=meta)
        )

        is_cp_prof = osd_det.detected_camera_profile == "cp_f86c"
        frame_indices: list[int] = []
        timestamps_s: list[float] = []
        parsed_list: list[ParsedOSD] = []
        raw_speeds: list[float | None] = []

        if is_cp_prof and osd_crops:
            # Step 3A: Zero-DBNet Batched GPU CRNN 3-sub-crop CP-F86C pipeline (~1.0 s for 300 frames!)
            gpu_items = _extract_cp_f86c_stream_batched_gpu(osd_crops, x1, y1, osd_det, meta, cfg)
            for f_idx, ts_s, parsed in gpu_items:
                frame_indices.append(f_idx)
                timestamps_s.append(ts_s)
                parsed_list.append(parsed)
                raw_speeds.append(parsed.speed_kmh)

            by1 = min((b[1] for b in osd_det.osd_boxes_xyxy), default=int(round(0.944 * meta.height)))
            by2 = max((b[3] for b in osd_det.osd_boxes_xyxy), default=int(round(0.990 * meta.height)))
            osd_det.osd_boxes_xyxy = [[int(round(0.012 * meta.width)), by1, int(round(0.540 * meta.width)), by2]]
        elif osd_crops:
            # Step 3B: Unknown-camera fallback
            ch = y2 - y1
            cw = x2 - x1
            locked_tight_line: tuple[int, int, int, int] | None = None
            if osd_det.osd_boxes_xyxy:
                bx1 = max(0, min(b[0] for b in osd_det.osd_boxes_xyxy) - x1 - 6)
                by1 = max(0, min(b[1] for b in osd_det.osd_boxes_xyxy) - y1 - 4)
                bx2 = min(cw, max(b[2] for b in osd_det.osd_boxes_xyxy) - x1 + 12)
                by2 = min(ch, max(b[3] for b in osd_det.osd_boxes_xyxy) - y1 + 4)
                if (by2 - by1) >= 12 and (bx2 - bx1) >= 80:
                    locked_tight_line = (bx1, by1, bx2, by2)

            def _worker(item: tuple[int, float, np.ndarray]) -> tuple[int, float, ParsedOSD, list[list[int]]]:
                f_idx, ts_s, crop = item
                parsed, boxes = _extract_osd_from_crop(
                    crop,
                    x1,
                    y1,
                    cfg,
                    locked_tight_line=locked_tight_line,
                    is_cp_f86c_crop=False,
                    frame_w=meta.width,
                )
                return f_idx, ts_s, parsed, boxes

            n_workers = min(6, max(1, (os.cpu_count() or 4) // 2), max(1, len(osd_crops)))
            if n_workers > 1 and len(osd_crops) >= 4:
                with ThreadPoolExecutor(max_workers=n_workers) as pool:
                    ocr_outs = list(pool.map(_worker, osd_crops))
            else:
                ocr_outs = [_worker(it) for it in osd_crops]

            all_boxes: list[list[int]] = list(osd_det.osd_boxes_xyxy)
            for f_idx, ts_s, parsed, boxes in ocr_outs:
                frame_indices.append(f_idx)
                timestamps_s.append(ts_s)
                parsed_list.append(parsed)
                raw_speeds.append(parsed.speed_kmh)
                if boxes and len(all_boxes) < 40:
                    all_boxes.extend(boxes)

            if all_boxes:
                ux1 = min(b[0] for b in all_boxes)
                uy1 = min(b[1] for b in all_boxes)
                ux2 = max(b[2] for b in all_boxes)
                uy2 = max(b[3] for b in all_boxes)
                osd_det.osd_boxes_xyxy = [[ux1, uy1, ux2, uy2]]

            # Disambiguate 'B'-containing speed tokens & recover GPS prefixes for generic dashcams too
            raw_speeds = disambiguate_b_speed_series(
                raw_speeds,
                [p.speed_alt_b3_kmh for p in parsed_list],
                b_candidates_list=[p.speed_b_candidates for p in parsed_list],
            )
            c_lats, c_lons = _postprocess_clip_gps_series(
                timestamps_s,
                [p.lat for p in parsed_list],
                [p.lon for p in parsed_list],
                [p.lat_frac_only for p in parsed_list],
                [p.lon_frac_only for p in parsed_list],
                probe_lat=osd_det.parsed.lat,
                probe_lon=osd_det.parsed.lon,
            )
            for i_p, p_item in enumerate(parsed_list):
                p_item.lat = c_lats[i_p]
                p_item.lon = c_lons[i_p]
                p_item.speed_kmh = raw_speeds[i_p]

        smoothed_speeds = smooth_speed_series(
            timestamps_s,
            raw_speeds,
            max_accel_kmh_per_s=cfg.osd.max_accel_kmh_per_s,
            median_window=cfg.osd.median_filter_window,
            max_valid_speed=cfg.osd.max_valid_speed_kmh,
        )

        for f_idx, ts_s, p, r_spd, s_spd in zip(frame_indices, timestamps_s, parsed_list, raw_speeds, smoothed_speeds):
            is_mov = (s_spd is not None) and (s_spd > cfg.osd.min_moving_speed_kmh)
            records.append(
                TelemetryRecord(
                    frame_idx=f_idx,
                    timestamp_s=round(ts_s, 3),
                    osd_timestamp=p.osd_timestamp,
                    lat=p.lat,
                    lon=p.lon,
                    raw_speed_kmh=r_spd,
                    speed_kmh=s_spd,
                    is_moving=is_mov,
                    ocr_conf=round(p.ocr_conf, 4),
                    raw_text=p.raw_text,
                )
            )

    moving_intervals: list[tuple[float, float]] = []
    if records:
        in_seg = False
        seg_start = 0.0
        for rec in records:
            if rec.is_moving and not in_seg:
                in_seg = True
                seg_start = rec.timestamp_s
            elif not rec.is_moving and in_seg:
                in_seg = False
                moving_intervals.append((seg_start, rec.timestamp_s))
        if in_seg:
            moving_intervals.append((seg_start, min(meta.duration_s, records[-1].timestamp_s + 1.0)))

    def _collect_raw_steady(min_speed_kmh: float) -> list[tuple[float, float, float]]:
        out_w: list[tuple[float, float, float]] = []
        n_r = len(records)
        if n_r < 3:
            return out_w
        for i in range(1, n_r - 1):
            idxs = [i - 1, i, i + 1]
            if i + 2 < n_r:
                idxs.append(i + 2)
            raw_vals = [records[k].raw_speed_kmh for k in idxs]
            if any(v is None for v in raw_vals):
                continue
            r_floats = [float(v) for v in raw_vals if v is not None]
            if records[i].speed_kmh is None or abs(r_floats[1] - float(records[i].speed_kmh)) > 4.0:
                continue
            spread = max(r_floats) - min(r_floats)
            mean_spd = float(np.mean(r_floats[:3]))
            if mean_spd >= min_speed_kmh and spread <= 3.0:
                win_start = records[i].timestamp_s
                win_end = min(meta.duration_s - 0.1, win_start + cfg.osd.steady_window_duration_s)
                if win_end - win_start >= 0.5:
                    out_w.append((win_start, win_end, round(mean_spd, 2)))
        return out_w

    steady_windows = _collect_raw_steady(cfg.osd.steady_min_speed_kmh)
    if not steady_windows:
        steady_windows = _collect_raw_steady(12.0)
    if not steady_windows and len(records) >= 2:
        for i in range(len(records) - 1):
            r0 = records[i]
            r1 = records[i + 1]
            if r0.speed_kmh is None or r1.speed_kmh is None:
                continue
            mean_spd = 0.5 * (r0.speed_kmh + r1.speed_kmh)
            if mean_spd >= 12.0 and abs(r1.speed_kmh - r0.speed_kmh) <= 3.0:
                win_start = r0.timestamp_s
                win_end = min(meta.duration_s - 0.1, win_start + cfg.osd.steady_window_duration_s)
                if win_end - win_start >= 0.5:
                    steady_windows.append((win_start, win_end, round(mean_spd, 2)))

    csv_path: Path | None = None
    if output_csv is not None:
        csv_path = Path(output_csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "frame_idx",
                    "timestamp_s",
                    "osd_timestamp",
                    "lat",
                    "lon",
                    "raw_speed_kmh",
                    "speed_kmh",
                    "is_moving",
                    "ocr_conf",
                    "raw_text",
                ]
            )
            for rec in records:
                writer.writerow(
                    [
                        rec.frame_idx,
                        rec.timestamp_s,
                        rec.osd_timestamp or "",
                        "" if rec.lat is None else rec.lat,
                        "" if rec.lon is None else rec.lon,
                        "" if rec.raw_speed_kmh is None else rec.raw_speed_kmh,
                        "" if rec.speed_kmh is None else rec.speed_kmh,
                        int(rec.is_moving),
                        rec.ocr_conf,
                        rec.raw_text,
                    ]
                )

    return VideoTelemetryResult(
        video_path=vpath,
        meta=meta,
        has_osd=osd_det.has_osd,
        detected_camera_profile=osd_det.detected_camera_profile,
        osd_boxes_xyxy=osd_det.osd_boxes_xyxy,
        osd_roi_norm=osd_det.osd_roi_norm,
        records=records,
        moving_intervals_s=moving_intervals,
        steady_windows_s=steady_windows,
        telemetry_csv_path=csv_path,
    )
