"""Hardware-accelerated video I/O for Windows 11 (FFmpeg NVDEC + PyAV/OpenCV fallback).

Supports HEVC (`hevc_cuvid`) and H.264 (`h264_cuvid`) hardware decoding on NVIDIA RTX 4060
with automatic fallback to `d3d11va`, software FFmpeg, PyAV, or OpenCV VideoCapture.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class VideoMetadata:
    path: Path
    width: int
    height: int
    fps: float
    duration_s: float
    nb_frames: int
    codec_name: str
    pix_fmt: str = "yuv420p"


def _has_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def _parse_fps(rate_str: str) -> float:
    if not rate_str or rate_str == "0/0":
        return 0.0
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        den_f = float(den)
        return float(num) / den_f if den_f > 0 else 0.0
    return float(rate_str)


def probe_video(video_path: Path | str) -> VideoMetadata:
    """Probe exact video stream dimensions, FPS, codec, and frame count."""
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video not found: {path}")

    if shutil.which("ffprobe"):
        cmd = [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,width,height,r_frame_rate,avg_frame_rate,pix_fmt,duration,nb_frames",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode == 0 and res.stdout.strip():
            data = json.loads(res.stdout)
            streams = data.get("streams", [])
            if streams:
                s = streams[0]
                width = int(s["width"])
                height = int(s["height"])
                fps = _parse_fps(s.get("avg_frame_rate", "")) or _parse_fps(s.get("r_frame_rate", "")) or 30.0
                dur_str = s.get("duration") or data.get("format", {}).get("duration") or "0"
                duration_s = float(dur_str) if dur_str != "N/A" else 0.0
                nb_raw = s.get("nb_frames")
                if nb_raw and str(nb_raw).isdigit():
                    nb_frames = int(nb_raw)
                else:
                    nb_frames = max(1, int(round(duration_s * fps)))
                if duration_s <= 0 and nb_frames > 0:
                    duration_s = nb_frames / fps
                return VideoMetadata(
                    path=path,
                    width=width,
                    height=height,
                    fps=fps,
                    duration_s=duration_s,
                    nb_frames=nb_frames,
                    codec_name=str(s.get("codec_name", "unknown")),
                    pix_fmt=str(s.get("pix_fmt", "yuv420p")),
                )

    # Fallback: OpenCV VideoCapture
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    nb_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return VideoMetadata(
        path=path,
        width=width,
        height=height,
        fps=fps,
        duration_s=nb_frames / fps if fps > 0 else 0.0,
        nb_frames=nb_frames,
        codec_name="unknown",
    )


def _hw_decode_args(codec_name: str, backend: str = "cuda") -> list[str]:
    codec = codec_name.lower()
    if backend == "cuda":
        if codec in ("hevc", "h265"):
            return ["-hwaccel", "cuda", "-c:v", "hevc_cuvid"]
        if codec in ("h264", "avc"):
            return ["-hwaccel", "cuda", "-c:v", "h264_cuvid"]
        return ["-hwaccel", "cuda"]
    if backend == "d3d11va":
        return ["-hwaccel", "d3d11va"]
    return []


def iter_sampled_frames(
    video_path: Path | str,
    sample_hz: float = 1.0,
    resize_wh: tuple[int, int] | None = None,
    meta: VideoMetadata | None = None,
) -> Iterator[tuple[int, float, np.ndarray]]:
    """Yield (approx_frame_idx, timestamp_s, bgr_frame) at ~sample_hz using FFmpeg NVDEC.

    Falls back automatically through cuda -> d3d11va -> software FFmpeg -> PyAV/OpenCV.
    """
    path = Path(video_path)
    meta = meta or probe_video(path)
    out_w, out_h = resize_wh if resize_wh else (meta.width, meta.height)
    step_frames = max(1, int(round(meta.fps / sample_hz)))

    if _has_ffmpeg():
        vf_parts = [f"fps={sample_hz:.4f}"]
        if resize_wh:
            vf_parts.append(f"scale={out_w}:{out_h}")
        vf_str = ",".join(vf_parts)

        for backend in ("cuda", "d3d11va", "cpu"):
            cmd = [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                *_hw_decode_args(meta.codec_name, backend),
                "-i",
                str(path),
                "-vf",
                vf_str,
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-",
            ]
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            frame_bytes = out_w * out_h * 3
            yielded = 0
            assert proc.stdout is not None
            try:
                while True:
                    raw = proc.stdout.read(frame_bytes)
                    if len(raw) < frame_bytes:
                        break
                    frame = np.frombuffer(raw, dtype=np.uint8).reshape((out_h, out_w, 3)).copy()
                    frame_idx = yielded * step_frames
                    ts_s = frame_idx / meta.fps
                    yielded += 1
                    yield frame_idx, ts_s, frame
            finally:
                proc.stdout.close()
                proc.wait()

            if yielded > 0:
                return
            logger.warning("FFmpeg backend '%s' yielded 0 frames; trying fallback.", backend)

    # Final fallback: PyAV or OpenCV
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to decode video {path} with all backends.")
    idx = 0
    try:
        while True:
            ret = cap.grab()
            if not ret:
                break
            if idx % step_frames == 0:
                ok, frame = cap.retrieve()
                if ok and frame is not None:
                    if resize_wh and (frame.shape[1], frame.shape[0]) != (out_w, out_h):
                        frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
                    yield idx, idx / meta.fps, frame
            idx += 1
    finally:
        cap.release()


def iter_sampled_crops(
    video_path: Path | str,
    crop_xyxy: tuple[int, int, int, int],
    sample_hz: float = 1.0,
    meta: VideoMetadata | None = None,
) -> Iterator[tuple[int, float, np.ndarray]]:
    """Stream ONLY a cropped region at ~sample_hz directly from FFmpeg NVDEC (16x-20x lower pipe I/O).

    Instead of piping 11 MB uncompressed 2K frames to Python just to crop the bottom-left OSD strip,
    FFmpeg crops directly in its filtergraph (`fps=<hz>,crop=w:h:x:y`) piping only ~0.4-0.6 MB/frame.
    """
    path = Path(video_path)
    meta = meta or probe_video(path)
    x1, y1, x2, y2 = crop_xyxy
    # yuv420p / yuvj420p requires strictly EVEN crop origin and dimensions; otherwise FFmpeg rounds cw/ch
    # down by 1 px and causes rawvideo stdout byte-stride wraparound drift!
    x1 = (max(0, min(int(x1), meta.width - 2)) // 2) * 2
    y1 = (max(0, min(int(y1), meta.height - 2)) // 2) * 2
    x2 = max(x1 + 2, min(int(x2), meta.width))
    y2 = max(y1 + 2, min(int(y2), meta.height))
    cw = max(2, ((x2 - x1) // 2) * 2)
    ch = max(2, ((y2 - y1) // 2) * 2)
    step_frames = max(1, int(round(meta.fps / sample_hz)))

    if _has_ffmpeg():
        vf_str = f"fps={sample_hz:.4f},crop={cw}:{ch}:{x1}:{y1}"
        frame_bytes = cw * ch * 3

        for backend in ("cuda", "d3d11va", "cpu"):
            cmd = [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                *_hw_decode_args(meta.codec_name, backend),
                "-i",
                str(path),
                "-vf",
                vf_str,
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-",
            ]
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            yielded = 0
            assert proc.stdout is not None
            try:
                while True:
                    raw = proc.stdout.read(frame_bytes)
                    if len(raw) < frame_bytes:
                        break
                    crop = np.frombuffer(raw, dtype=np.uint8).reshape((ch, cw, 3)).copy()
                    frame_idx = yielded * step_frames
                    ts_s = frame_idx / meta.fps
                    yielded += 1
                    yield frame_idx, ts_s, crop
            finally:
                proc.stdout.close()
                proc.wait()

            if yielded > 0:
                return

    # Fallback: crop from full iter_sampled_frames
    for f_idx, ts_s, frame in iter_sampled_frames(path, sample_hz=sample_hz, meta=meta):
        yield f_idx, ts_s, frame[y1:y2, x1:x2].copy()


def read_frame_burst(
    video_path: Path | str,
    start_time_s: float,
    num_frames: int = 2,
    resize_wh: tuple[int, int] | None = None,
    meta: VideoMetadata | None = None,
) -> list[np.ndarray]:
    """Read `num_frames` consecutive BGR frames starting at `start_time_s` using NVDEC seek."""
    path = Path(video_path)
    meta = meta or probe_video(path)
    out_w, out_h = resize_wh if resize_wh else (meta.width, meta.height)
    start_s = max(0.0, min(float(start_time_s), max(0.0, meta.duration_s - 0.1)))

    if _has_ffmpeg():
        vf_args: list[str] = []
        if resize_wh:
            vf_args = ["-vf", f"scale={out_w}:{out_h}"]
        frame_bytes = out_w * out_h * 3

        for backend in ("cuda", "d3d11va", "cpu"):
            cmd = [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                *_hw_decode_args(meta.codec_name, backend),
                "-ss",
                f"{start_s:.4f}",
                "-i",
                str(path),
                "-frames:v",
                str(int(num_frames)),
                *vf_args,
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-",
            ]
            res = subprocess.run(cmd, capture_output=True, check=False)
            if res.returncode == 0 and len(res.stdout) >= frame_bytes:
                n_got = len(res.stdout) // frame_bytes
                frames = [
                    np.frombuffer(res.stdout[i * frame_bytes : (i + 1) * frame_bytes], dtype=np.uint8)
                    .reshape((out_h, out_w, 3))
                    .copy()
                    for i in range(min(n_got, num_frames))
                ]
                return frames

    # Fallback: PyAV / OpenCV
    cap = cv2.VideoCapture(str(path))
    frames: list[np.ndarray] = []
    try:
        target_frame = int(round(start_s * meta.fps))
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
        for _ in range(num_frames):
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if resize_wh and (frame.shape[1], frame.shape[0]) != (out_w, out_h):
                frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
            frames.append(frame)
    finally:
        cap.release()
    return frames


def read_frame_bursts_batch(
    video_path: Path | str,
    start_times_s: list[float],
    num_frames: int = 2,
    resize_wh: tuple[int, int] | None = None,
    meta: VideoMetadata | None = None,
) -> list[tuple[float, list[np.ndarray]]]:
    """Read `num_frames` consecutive frames at each timestamp using a SINGLE open PyAV container.

    Avoids per-timestamp FFmpeg/CUVID subprocess startup overhead (~1.2s per call), giving a
    10x-20x speedup when sampling 40-80 optical-flow pairs or 30 straight frames from a clip.
    """
    if not start_times_s:
        return []
    path = Path(video_path)
    meta = meta or probe_video(path)
    out_w, out_h = resize_wh if resize_wh else (meta.width, meta.height)

    try:
        import av

        results: list[tuple[float, list[np.ndarray]]] = []
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            try:
                stream.codec_context.thread_type = "AUTO"
            except Exception:
                pass
            time_base = float(stream.time_base) if stream.time_base else (1.0 / meta.fps)

            for raw_t in sorted(start_times_s):
                target_s = max(0.0, min(float(raw_t), max(0.0, meta.duration_s - 0.1)))
                target_pts = int(round(target_s / time_base))
                try:
                    container.seek(target_pts, stream=stream, backward=True, any_frame=False)
                except Exception:
                    container.seek(0)

                burst: list[np.ndarray] = []
                # Decode forward from nearest keyframe until target_s, then collect `num_frames`
                max_skip = int(meta.fps * 6.0) + 30
                skipped = 0
                for frame in container.decode(stream):
                    ft = float(frame.pts * time_base) if frame.pts is not None else target_s
                    if ft + (0.5 / meta.fps) < target_s and skipped < max_skip:
                        skipped += 1
                        continue
                    if resize_wh:
                        arr = frame.reformat(width=out_w, height=out_h, format="bgr24").to_ndarray()
                    else:
                        arr = frame.to_ndarray(format="bgr24")
                    burst.append(arr)
                    if len(burst) >= num_frames:
                        break
                if burst:
                    results.append((raw_t, burst))
        if results:
            return results
    except Exception as exc:
        logger.warning("PyAV batch burst read failed (%s); falling back to per-timestamp FFmpeg.", exc)

    # Fallback: per-timestamp NVDEC FFmpeg burst
    fallback_out: list[tuple[float, list[np.ndarray]]] = []
    for t_s in start_times_s:
        b = read_frame_burst(path, t_s, num_frames=num_frames, resize_wh=resize_wh, meta=meta)
        if b:
            fallback_out.append((t_s, b))
    return fallback_out


def create_downscaled_video_fixture(
    src_video: Path | str,
    dst_video: Path | str,
    target_w: int = 1920,
    target_h: int = 1080,
    max_duration_s: float = 35.0,
) -> Path:
    """Create a temporary downscaled 1080p clip from a 2K raw video (strictly read-only on src)."""
    src = Path(src_video)
    dst = Path(dst_video)
    dst.parent.mkdir(parents=True, exist_ok=True)
    meta = probe_video(src)

    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        *_hw_decode_args(meta.codec_name, "cuda"),
        "-i",
        str(src),
        "-t",
        f"{min(max_duration_s, meta.duration_s):.2f}",
        "-vf",
        f"scale={target_w}:{target_h}",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "20",
        "-an",
        str(dst),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        # Software decode retry
        cmd_sw = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(src),
            "-t",
            f"{min(max_duration_s, meta.duration_s):.2f}",
            "-vf",
            f"scale={target_w}:{target_h}",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "20",
            "-an",
            str(dst),
        ]
        subprocess.run(cmd_sw, check=True)
    return dst
