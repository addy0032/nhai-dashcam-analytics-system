"""Resolution-independent camera geometry, 3D gravity-aligned ground fitting, BEV IRC lane meter,
RLE masks, strict iso-distance monotonicity verification, and training ignore regions.

Coordinate conventions (strictly enforced & unit-tested):
- Image pixel coordinates: u in [0, W) left-to-right, v in [0, H) top-to-bottom.
- Camera 3D frame: X_c right, Y_c down, Z_c forward (optical axis).
- World road frame (origin at camera optical centre):
    X_w right (across road), Y_w down (road plane is at Y_w = +h_cam > 0),
    Z_w forward (along road heading, parallel to road plane).
- Vanishing point (u_vp, v_vp) and roll angle phi (radians):
    Undistorted horizon line is:
        v_horizon(u) = v_vp + (u - u_vp) * (fy / fx) * tan(phi)
    For any pixel below the horizon (v > v_horizon(u)):
        - As v -> v_horizon(u)+, Z(v) -> +infinity.
        - As v increases from v_horizon(u) + eps down to H, Z(v) decreases monotonically.
    For every pair of cutoff distances d_near < d_far:
        v(u, d_near) > v(u, d_far) > v_horizon(u) strictly across all columns u.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import torch
from scipy.interpolate import PchipInterpolator
from sklearn.isotonic import IsotonicRegression


@dataclass
class CameraIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    k1: float = 0.0

    def as_matrix(self) -> np.ndarray:
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    def scaled_to(self, new_width: int, new_height: int) -> "CameraIntrinsics":
        """Scale intrinsics linearly to a new resolution (k1 is normalized-coord invariant)."""
        sx = new_width / float(self.width)
        sy = new_height / float(self.height)
        return CameraIntrinsics(
            width=int(new_width),
            height=int(new_height),
            fx=self.fx * sx,
            fy=self.fy * sy,
            cx=self.cx * sx,
            cy=self.cy * sy,
            k1=self.k1,
        )

    def hfov_deg(self) -> float:
        return math.degrees(2.0 * math.atan((self.width / 2.0) / self.fx))

    def vfov_deg(self) -> float:
        return math.degrees(2.0 * math.atan((self.height / 2.0) / self.fy))

    def to_dict(self) -> dict[str, Any]:
        return {
            "width": int(self.width),
            "height": int(self.height),
            "fx": round(float(self.fx), 4),
            "fy": round(float(self.fy), 4),
            "cx": round(float(self.cx), 4),
            "cy": round(float(self.cy), 4),
            "k1": round(float(self.k1), 6),
            "hfov_deg": round(float(self.hfov_deg()), 3),
            "vfov_deg": round(float(self.vfov_deg()), 3),
        }


def intrinsics_from_hfov(width: int, height: int, hfov_deg: float = 106.0, k1: float = 0.0) -> CameraIntrinsics:
    """Compute resolution-independent square-pixel intrinsics from horizontal FoV."""
    fx = (width / 2.0) / math.tan(math.radians(hfov_deg / 2.0))
    return CameraIntrinsics(
        width=int(width),
        height=int(height),
        fx=float(fx),
        fy=float(fx),
        cx=width / 2.0,
        cy=height / 2.0,
        k1=float(k1),
    )


def undistort_normalized(x_d: np.ndarray, y_d: np.ndarray, k1: float, iters: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Invert COLMAP/OpenCV simple-radial distortion: x_d = x_n * (1 + k1 * r_n^2)."""
    x_d = np.asarray(x_d, dtype=np.float64)
    y_d = np.asarray(y_d, dtype=np.float64)
    if abs(k1) < 1e-10:
        return x_d.copy(), y_d.copy()

    x_n = x_d.copy()
    y_n = y_d.copy()
    r_d = np.hypot(x_d, y_d)
    for _ in range(iters):
        r_n = np.hypot(x_n, y_n)
        f = r_n * (1.0 + k1 * r_n * r_n) - r_d
        df = 1.0 + 3.0 * k1 * r_n * r_n
        df = np.where(np.abs(df) < 0.15, 0.15, df)
        r_next = np.maximum(0.0, r_n - f / df)
        scale = np.where(r_n > 1e-12, r_next / np.maximum(r_n, 1e-12), 1.0)
        x_n = x_n * scale
        y_n = y_n * scale
    return x_n, y_n


def distort_normalized(x_n: np.ndarray, y_n: np.ndarray, k1: float) -> tuple[np.ndarray, np.ndarray]:
    """Apply COLMAP/OpenCV simple-radial distortion to normalized coordinates."""
    x_n = np.asarray(x_n, dtype=np.float64)
    y_n = np.asarray(y_n, dtype=np.float64)
    if abs(k1) < 1e-10:
        return x_n.copy(), y_n.copy()
    r2 = x_n * x_n + y_n * y_n
    if k1 < 0.0:
        max_r2 = -0.30 / k1
        r2 = np.minimum(r2, max_r2)
    factor = 1.0 + k1 * r2
    return x_n * factor, y_n * factor


def undistort_pixels(u: np.ndarray, v: np.ndarray, K: CameraIntrinsics) -> tuple[np.ndarray, np.ndarray]:
    """Map distorted pixel coordinates (u, v) to undistorted pixel coordinates."""
    x_d = (np.asarray(u, dtype=np.float64) - K.cx) / K.fx
    y_d = (np.asarray(v, dtype=np.float64) - K.cy) / K.fy
    x_n, y_n = undistort_normalized(x_d, y_d, K.k1)
    return K.cx + K.fx * x_n, K.cy + K.fy * y_n


def distort_pixels(u: np.ndarray, v: np.ndarray, K: CameraIntrinsics) -> tuple[np.ndarray, np.ndarray]:
    """Map undistorted pixel coordinates (u, v) to distorted pixel coordinates."""
    x_n = (np.asarray(u, dtype=np.float64) - K.cx) / K.fx
    y_n = (np.asarray(v, dtype=np.float64) - K.cy) / K.fy
    x_d, y_d = distort_normalized(x_n, y_n, K.k1)
    return K.cx + K.fx * x_d, K.cy + K.fy * y_d


def _longest_contiguous_true_run(mask_1d: np.ndarray) -> tuple[int, int] | None:
    """Return (start_idx, end_idx_exclusive) of the longest contiguous True run in a 1D bool array."""
    if mask_1d.size == 0 or not np.any(mask_1d):
        return None
    padded = np.concatenate(([False], mask_1d, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    lengths = ends - starts
    best = int(np.argmax(lengths))
    if int(lengths[best]) < 2:
        return None
    return int(starts[best]), int(ends[best])


@dataclass
class PlanarRoadGeometry:
    """Exact 3D-to-2D and 2D-to-3D flat-road camera model with roll, pitch, yaw, and radial k1."""

    intrinsics: CameraIntrinsics
    u_vp: float  # Vanishing point u in undistorted pixel coords
    v_vp: float  # Vanishing point v in undistorted pixel coords
    roll_deg: float  # Horizon tilt angle in degrees (positive = right side lower)
    h_cam_m: float  # Camera optical centre height above road surface (metres)

    def __post_init__(self) -> None:
        self._build_basis()

    def _build_basis(self) -> None:
        """Construct orthonormal camera-to-road rotation R_wc = [r_c; n_c; f_c]."""
        K = self.intrinsics
        x_vp = (self.u_vp - K.cx) / K.fx
        y_vp = (self.v_vp - K.cy) / K.fy
        phi = math.radians(self.roll_deg)

        f_c = np.array([x_vp, y_vp, 1.0], dtype=np.float64)
        f_c /= np.linalg.norm(f_c)

        # Ground-plane downward normal in camera coords (orthogonal to horizon y_n - y_vp = tan(phi)*(x_n - x_vp))
        n_c = np.array(
            [-math.sin(phi), math.cos(phi), math.sin(phi) * x_vp - math.cos(phi) * y_vp],
            dtype=np.float64,
        )
        n_c /= np.linalg.norm(n_c)
        if n_c[1] < 0.0:
            n_c = -n_c

        f_c = f_c - np.dot(f_c, n_c) * n_c
        f_c /= np.linalg.norm(f_c)

        r_c = np.cross(n_c, f_c)
        r_c /= np.linalg.norm(r_c)

        self.r_c = r_c  # World +X (road right) in camera coords
        self.n_c = n_c  # World +Y (road downward normal) in camera coords
        self.f_c = f_c  # World +Z (horizontal forward along road) in camera coords
        self.R_wc = np.vstack([r_c, n_c, f_c])

    @property
    def pitch_deg(self) -> float:
        """Camera upward pitch in degrees (positive = camera nose pitched up, v_vp > cy)."""
        return math.degrees(math.asin(float(np.clip(-self.n_c[2], -1.0, 1.0))))

    @property
    def yaw_deg(self) -> float:
        """Camera yaw relative to road axis in degrees."""
        return math.degrees(math.atan2(float(self.f_c[0]), float(self.f_c[2])))

    def horizon_v_undistorted(self, u: np.ndarray | float) -> np.ndarray:
        """Undistorted horizon v(u) at given pixel column(s) u."""
        u_arr = np.asarray(u, dtype=np.float64)
        K = self.intrinsics
        phi = math.radians(self.roll_deg)
        slope = (K.fy / K.fx) * math.tan(phi)
        return self.v_vp + (u_arr - self.u_vp) * slope

    def horizon_polyline(self, num_points: int = 48) -> list[list[float]]:
        """Full-width distorted horizon polyline [[u, v], ...] clipped to image bounds."""
        K = self.intrinsics
        u_undist = np.linspace(0.0, float(K.width - 1), num_points)
        v_undist = self.horizon_v_undistorted(u_undist)
        u_d, v_d = distort_pixels(u_undist, v_undist, K)
        # Re-interpolate onto exact full-width [0, W-1] so horizon spans the full image cleanly
        order = np.argsort(u_d)
        u_d, v_d = u_d[order], v_d[order]
        u_grid = np.linspace(0.0, float(K.width - 1), num_points)
        v_grid = np.interp(u_grid, u_d, v_d)
        v_grid = np.clip(v_grid, 0.0, float(K.height - 1))
        return [[round(float(ui), 2), round(float(vi), 2)] for ui, vi in zip(u_grid, v_grid)]

    def pixel_to_plane(
        self,
        u: np.ndarray | float,
        v: np.ndarray | float,
        h_above_road_m: float = 0.0,
        is_undistorted: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project pixel(s) (u, v) onto horizontal plane at elevation `h_above_road_m` above road.

        World plane is `Y_w = h_cam_m - h_above_road_m`. Handles BOTH planes below camera
        (`h_above_road_m < h_cam_m`, pixels below horizon) AND elevated planes above camera
        (`h_above_road_m > h_cam_m`, e.g. overhead VMS/luminaire pixels above horizon).
        """
        K = self.intrinsics
        u_arr = np.asarray(u, dtype=np.float64)
        v_arr = np.asarray(v, dtype=np.float64)
        u_arr, v_arr = np.broadcast_arrays(u_arr, v_arr)

        if is_undistorted:
            x_n = (u_arr - K.cx) / K.fx
            y_n = (v_arr - K.cy) / K.fy
        else:
            x_d = (u_arr - K.cx) / K.fx
            y_d = (v_arr - K.cy) / K.fy
            x_n, y_n = undistort_normalized(x_d, y_d, K.k1)

        d_x = self.r_c[0] * x_n + self.r_c[1] * y_n + self.r_c[2]
        d_y = self.n_c[0] * x_n + self.n_c[1] * y_n + self.n_c[2]
        d_z = self.f_c[0] * x_n + self.f_c[1] * y_n + self.f_c[2]

        delta_y = float(self.h_cam_m - float(h_above_road_m))
        if abs(delta_y) <= 1e-5:
            valid = np.zeros_like(d_y, dtype=bool)
            return np.full_like(d_x, np.nan), np.full_like(d_z, np.inf), valid

        # Ray parameter t = delta_y / d_y must be strictly positive and forward (t * d_z > 0)
        same_sign = (delta_y * d_y) > 1e-7
        safe_dy = np.where(same_sign, d_y, 1.0)
        t = np.where(same_sign, delta_y / safe_dy, -1.0)
        valid = same_sign & (t > 1e-5) & ((t * d_z) > 1e-4)
        X_w = np.where(valid, t * d_x, np.nan)
        Z_w = np.where(valid, t * d_z, np.inf)
        return X_w, Z_w, valid

    def pixel_to_ground(
        self,
        u: np.ndarray | float,
        v: np.ndarray | float,
        is_undistorted: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project pixel(s) (u, v) onto the flat road plane Y_w = h_cam_m."""
        return self.pixel_to_plane(u, v, h_above_road_m=0.0, is_undistorted=is_undistorted)

    def world_3d_to_pixel(
        self,
        X_w: np.ndarray | float,
        H_above_road_m: np.ndarray | float,
        Z_w: np.ndarray | float,
        apply_distortion: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project 3D world points at elevation `H_above_road_m` above road (`Y_w = h_cam_m - H`) into `(u, v, valid)`."""
        K = self.intrinsics
        X_arr, H_arr, Z_arr = np.broadcast_arrays(
            np.asarray(X_w, dtype=np.float64),
            np.asarray(H_above_road_m, dtype=np.float64),
            np.asarray(Z_w, dtype=np.float64),
        )
        Y_arr = self.h_cam_m - H_arr

        P_cx = self.r_c[0] * X_arr + self.n_c[0] * Y_arr + self.f_c[0] * Z_arr
        P_cy = self.r_c[1] * X_arr + self.n_c[1] * Y_arr + self.f_c[1] * Z_arr
        P_cz = self.r_c[2] * X_arr + self.n_c[2] * Y_arr + self.f_c[2] * Z_arr

        valid = P_cz > 1e-4
        safe_z = np.where(valid, P_cz, 1.0)
        x_n = P_cx / safe_z
        y_n = P_cy / safe_z

        if apply_distortion and abs(K.k1) > 1e-10:
            x_d, y_d = distort_normalized(x_n, y_n, K.k1)
        else:
            x_d, y_d = x_n, y_n

        u = K.cx + K.fx * x_d
        v = K.cy + K.fy * y_d
        return u, v, valid

    def ground_to_pixel(
        self,
        X_w: np.ndarray | float,
        Z_w: np.ndarray | float,
        apply_distortion: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project world ground points (X_w, h_cam_m, Z_w) into image pixels (u, v)."""
        return self.world_3d_to_pixel(X_w, 0.0, Z_w, apply_distortion=apply_distortion)

    def iso_distance_polyline(self, z_m: float, num_points: int = 48) -> list[list[float]]:
        """Compute a full-width 2D iso-distance polyline at longitudinal distance z_m (metres)."""
        K = self.intrinsics
        if z_m <= 0.1 or self.h_cam_m <= 0.1:
            return []

        half_fov_rad = math.atan((K.width / 2.0) / K.fx)
        max_lat = max(18.0, z_m * math.tan(min(math.radians(80.0), half_fov_rad * 1.35)) + 6.0)
        X_samples = np.linspace(-max_lat, max_lat, num_points * 4)
        u_proj, v_proj, valid = self.ground_to_pixel(X_samples, np.full_like(X_samples, z_m), apply_distortion=True)

        # Interpolate across ALL in-FOV front-of-camera points BEFORE vertical [0, H-1] clipping!
        # Filtering v <= H-1 before np.interp would linearly bridge a straight secant chord across an
        # off-screen bottom valley (e.g. negative roll + negative k1 at 4m), cutting above 5m's curve.
        in_x = (
            valid
            & np.isfinite(u_proj)
            & np.isfinite(v_proj)
            & (u_proj >= -0.10 * K.width)
            & (u_proj <= 1.10 * K.width)
        )
        if np.count_nonzero(in_x) < 2:
            return []

        u_f = u_proj[in_x]
        v_f = v_proj[in_x]
        order = np.argsort(u_f)
        u_f = u_f[order]
        v_f = v_f[order]

        u_min = max(0.0, float(u_f[0]))
        u_max = min(float(K.width - 1), float(u_f[-1]))
        if u_max - u_min < 2.0:
            return []

        u_grid = np.linspace(u_min, u_max, num_points)
        v_grid = np.interp(u_grid, u_f, v_f)

        in_y = (v_grid >= 0.0) & (v_grid <= float(K.height - 1))
        run = _longest_contiguous_true_run(in_y)
        if run is None:
            return []
        s_i, e_i = run
        return [
            [round(float(ui), 2), round(float(vi), 2)]
            for ui, vi in zip(u_grid[s_i:e_i], v_grid[s_i:e_i])
        ]

    def all_iso_distance_polylines(
        self,
        cutoffs_m: list[float],
        num_points: int = 48,
    ) -> dict[str, list[list[float]]]:
        """Compute iso-distance polylines for every cutoff distance in metres."""
        out: dict[str, list[list[float]]] = {}
        for z in cutoffs_m:
            key = f"{int(z)}m" if float(z).is_integer() else f"{z:g}m"
            out[key] = self.iso_distance_polyline(float(z), num_points=num_points)
        return out

    def scaled_to(self, new_width: int, new_height: int) -> "PlanarRoadGeometry":
        """Return an equivalent PlanarRoadGeometry scaled to a new resolution."""
        sx = new_width / float(self.intrinsics.width)
        sy = new_height / float(self.intrinsics.height)
        return PlanarRoadGeometry(
            intrinsics=self.intrinsics.scaled_to(new_width, new_height),
            u_vp=self.u_vp * sx,
            v_vp=self.v_vp * sy,
            roll_deg=self.roll_deg,
            h_cam_m=self.h_cam_m,
        )


# ---------------------------------------------------------------------------
# GPU-Vectorized 3D Gravity-Aligned Ground Surface & Strict Monotonic Contours
# ---------------------------------------------------------------------------


def _huber_location(values: np.ndarray, delta: float = 0.20, iters: int = 12) -> float:
    """Compute robust Huber M-estimator location (immune to occasional outlier road pixels)."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return float("nan")
    mu = float(np.median(arr))
    for _ in range(iters):
        resid = arr - mu
        abs_r = np.abs(resid)
        w = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-8))
        mu_next = float(np.sum(w * arr) / max(float(np.sum(w)), 1e-8))
        if abs(mu_next - mu) < 1e-5:
            return mu_next
        mu = mu_next
    return mu


def undistort_mask(mask: np.ndarray, K: CameraIntrinsics) -> np.ndarray:
    """Undistort a binary mask with (K, k1) using INTER_NEAREST to align with undistorted UniDepthV2 points."""
    if abs(K.k1) <= 0.015:
        return mask
    dist = np.array([K.k1, 0.0, 0.0, 0.0], dtype=np.float64)
    return cv2.undistort(mask, K.as_matrix(), dist)


def compute_road_apex_v(road_mask: np.ndarray) -> float | None:
    """Compute robust far-road apex v_road_apex (p0.1 of morphologically opened main bottom-connected road component)."""
    H, W = road_mask.shape[:2]
    mask_u8 = (road_mask > 0).astype(np.uint8)
    if np.count_nonzero(mask_u8) < 100:
        return None
    k = max(3, int(round(5.0 * (W / 2560.0))) | 1)
    opened = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    if num_l <= 1:
        ys, _ = np.nonzero(mask_u8 > 0)
        return float(np.percentile(ys, 0.1)) if ys.size else None

    bottom_reach_y = int(round(0.65 * H))
    best_cid = -1
    best_area = 0
    for cid in range(1, num_l):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        y = int(stats[cid, cv2.CC_STAT_TOP])
        h = int(stats[cid, cv2.CC_STAT_HEIGHT])
        if (y + h) >= bottom_reach_y and area > best_area:
            best_area = area
            best_cid = cid

    if best_cid < 0:
        # Fallback to largest component overall
        areas = stats[1:, cv2.CC_STAT_AREA]
        best_cid = int(np.argmax(areas)) + 1

    ys, _ = np.nonzero(labels == best_cid)
    if ys.size < 20:
        return None
    return float(np.percentile(ys, 0.1))


def build_road_corridor_mask(road_mask: np.ndarray, ego_mask: np.ndarray) -> np.ndarray:
    """Build generously dilated road-corridor mask (ellipse 0.05*W x 0.03*H) excluding ego_mask.

    Keeps lane markings, road edges, curbs, and low highway barriers inside the VP line-detection ROI
    while semantically excluding overhead viaducts, toll canopies, buildings, and mountain cliffs.
    """
    H, W = road_mask.shape[:2]
    mask_u8 = (road_mask > 0).astype(np.uint8)
    if not np.any(mask_u8):
        return (ego_mask == 0).astype(np.uint8)
    kw = max(9, int(round(0.05 * W)) | 1)
    kh = max(9, int(round(0.03 * H)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kw, kh))
    dilated = cv2.dilate(mask_u8, kernel)
    return ((dilated > 0) & (ego_mask == 0)).astype(np.uint8)


def extract_gravity_aligned_road_stats_gpu(
    points_3d: np.ndarray | torch.Tensor,
    road_mask: np.ndarray | torch.Tensor,
    geom: PlanarRoadGeometry,
    near_z_range: tuple[float, float] = (10.0, 18.0),
    fallback_z_range: tuple[float, float] = (5.0, 18.0),
) -> tuple[float | None, np.ndarray, np.ndarray, np.ndarray]:
    """Transform UniDepthV2 camera-frame 3D points into gravity-aligned road frame on GPU.

    Supports `points_3d` at either full frame `(3, oh, ow)` or UniDepthV2's native ViT inference
    grid `(3, ih, iw)` directly on CUDA (resizing binary `road_mask` to `(ih, iw)` via nearest-neighbor
    and mapping ViT pixel centers back to `geom.intrinsics` `(ow, oh)` coordinates with zero
    `GPU -> CPU -> 3ch resize -> GPU` roundtrip!).

    Returns:
        (h_cam_huber_m, dv_road_samples_fullres_np, z_ground_road_samples_np, z_planar_unit_samples_np)
    """
    device = (
        points_3d.device
        if (isinstance(points_3d, torch.Tensor) and points_3d.is_cuda)
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    pts_t = (
        points_3d.to(device=device, dtype=torch.float32)
        if isinstance(points_3d, torch.Tensor)
        else torch.from_numpy(np.asarray(points_3d, dtype=np.float32)).to(device, non_blocking=True)
    )
    _, H_p, W_p = pts_t.shape
    if H_p == 0 or W_p == 0:
        empty = np.empty(0, dtype=np.float64)
        return None, empty, empty, empty

    K = geom.intrinsics
    orig_H, orig_W = int(K.height), int(K.width)
    scale_x = float(orig_W) / float(W_p)
    scale_y = float(orig_H) / float(H_p)
    area_ratio = min(1.0, float(H_p * W_p) / max(1.0, float(orig_H * orig_W)))

    if isinstance(road_mask, torch.Tensor):
        if tuple(road_mask.shape[-2:]) != (H_p, W_p):
            m_f = (road_mask > 0).to(device=device, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
            mask_t = torch.nn.functional.interpolate(m_f, size=(H_p, W_p), mode="nearest")[0, 0] > 0.5
        else:
            mask_t = road_mask.to(device=device) > 0
    else:
        rm_np = np.asarray(road_mask)
        if rm_np.shape[:2] != (H_p, W_p):
            rm_u8 = cv2.resize((rm_np > 0).astype(np.uint8), (W_p, H_p), interpolation=cv2.INTER_NEAREST)
            mask_t = torch.from_numpy(rm_u8 > 0).to(device, non_blocking=True)
        else:
            mask_t = torch.from_numpy(rm_np > 0).to(device, non_blocking=True)

    n_c = torch.tensor(geom.n_c, dtype=torch.float32, device=device)
    f_c = torch.tensor(geom.f_c, dtype=torch.float32, device=device)

    # Map ViT grid pixel centers onto full-resolution (orig_W, orig_H) undistorted pixel coords
    if (H_p, W_p) == (orig_H, orig_W):
        u_cols = torch.arange(W_p, dtype=torch.float32, device=device)
        v_rows = torch.arange(H_p, dtype=torch.float32, device=device)
    else:
        u_cols = (torch.arange(W_p, dtype=torch.float32, device=device) + 0.5) * scale_x - 0.5
        v_rows = (torch.arange(H_p, dtype=torch.float32, device=device) + 0.5) * scale_y - 0.5

    phi = math.radians(geom.roll_deg)
    slope = (K.fy / K.fx) * math.tan(phi)
    v_hor = float(geom.v_vp) + (u_cols - float(geom.u_vp)) * float(slope)
    dv_grid = v_rows[:, None] - v_hor[None, :]

    x_n = (u_cols[None, :] - float(K.cx)) / float(K.fx)
    y_n = (v_rows[:, None] - float(K.cy)) / float(K.fy)
    d_y = n_c[0] * x_n + n_c[1] * y_n + n_c[2]
    d_z = f_c[0] * x_n + f_c[1] * y_n + f_c[2]
    z_planar_unit = d_z / torch.clamp(d_y, min=1e-5)

    # True 3D projection into road frame (handles tilted camera pitch + roll!)
    h_map = n_c[0] * pts_t[0] + n_c[1] * pts_t[1] + n_c[2] * pts_t[2]
    zg_map = f_c[0] * pts_t[0] + f_c[1] * pts_t[1] + f_c[2] * pts_t[2]

    min_valid_px = max(30, int(round(200 * area_ratio)))
    min_near_px = max(25, int(round(150 * area_ratio)))

    valid = (
        mask_t
        & (dv_grid >= 4.0)
        & (d_y > 1e-4)
        & (d_z > 1e-4)
        & torch.isfinite(h_map)
        & torch.isfinite(zg_map)
        & (zg_map >= 2.0)
        & (zg_map <= 100.0)
        & (h_map > 0.2)
    )
    n_valid = int(valid.sum().item())
    if n_valid < min_valid_px:
        empty = np.empty(0, dtype=np.float64)
        return None, empty, empty, empty

    near = valid & (zg_map >= near_z_range[0]) & (zg_map <= near_z_range[1])
    fallback_near = valid & (zg_map >= fallback_z_range[0]) & (zg_map <= fallback_z_range[1])
    if int(near.sum().item()) >= min_near_px:
        h_samples = h_map[near].detach().cpu().numpy().astype(np.float64)
    elif int(fallback_near.sum().item()) >= min_near_px:
        h_samples = h_map[fallback_near].detach().cpu().numpy().astype(np.float64)
    else:
        h_samples = h_map[valid].detach().cpu().numpy().astype(np.float64)

    if h_samples.size >= 20:
        lo, hi = np.percentile(h_samples, [5, 95])
        h_trim = h_samples[(h_samples >= lo) & (h_samples <= hi)]
        h_cam_est = _huber_location(h_trim) if h_trim.size >= 12 else float(np.median(h_samples))
    else:
        h_cam_est = float(np.median(h_samples))

    dv_valid = dv_grid[valid]
    zg_valid = zg_map[valid]
    zpu_valid = z_planar_unit[valid]
    if n_valid > 40000:
        step = max(1, n_valid // 40000)
        dv_valid = dv_valid[::step]
        zg_valid = zg_valid[::step]
        zpu_valid = zpu_valid[::step]

    return (
        float(h_cam_est),
        dv_valid.detach().cpu().numpy().astype(np.float64),
        zg_valid.detach().cpu().numpy().astype(np.float64),
        zpu_valid.detach().cpu().numpy().astype(np.float64),
    )


def fit_horizon_anchored_iso_polylines(
    dv_samples: np.ndarray,
    zg_samples: np.ndarray,
    geom: PlanarRoadGeometry,
    cutoffs_m: list[float],
    n_bins: int = 16,
    num_points: int = 48,
    scale_factor: float = 1.0,
) -> tuple[dict[str, list[list[float]]], float]:
    """Fit a C1-smooth, strictly increasing 1/Z_ground(dv) profile anchored strictly at (dv=0 -> 1/Z=0).

    Because 1/Z_ground(dv) increases strictly monotonically from 0 at the roll-tilted horizon
    v_horizon(u) down to the bottom edge of the frame, EVERY cutoff distance 4m..45m inverts
    analytically to a unique strictly ordered row offset dv(Z):
        dv(4m) > dv(5m) > ... > dv(45m) > 0
    eliminating any possibility of distant contours (35m/45m) falling below near contours (10m/15m)!

    Returns:
        (iso_distance_polylines_dict, fit_quality_0_to_1)
    """
    K = geom.intrinsics
    H, W = K.height, K.width
    dv = np.asarray(dv_samples, dtype=np.float64)
    zg = np.asarray(zg_samples, dtype=np.float64) * float(scale_factor)

    valid = np.isfinite(dv) & np.isfinite(zg) & (dv >= 3.0) & (zg >= 1.5) & (zg <= 140.0)
    dv = dv[valid]
    zg = zg[valid]
    if dv.size < 150:
        return geom.all_iso_distance_polylines(cutoffs_m, num_points=num_points), 0.0

    inv_z = 1.0 / zg

    # Bin unobstructed road pixels across dv and take robust bin medians
    lo_dv = float(np.percentile(dv, 2))
    hi_dv = float(np.percentile(dv, 98))
    if hi_dv - lo_dv < 10.0:
        return geom.all_iso_distance_polylines(cutoffs_m, num_points=num_points), 0.25

    edges = np.linspace(lo_dv, hi_dv, max(8, n_bins) + 1)
    bx_raw: list[float] = []
    by_raw: list[float] = []
    for i in range(len(edges) - 1):
        m = (dv >= edges[i]) & (dv < edges[i + 1])
        if np.count_nonzero(m) >= 20:
            bx_raw.append(float(np.median(dv[m])))
            by_raw.append(float(np.median(inv_z[m])))

    if len(bx_raw) < 3:
        return geom.all_iso_distance_polylines(cutoffs_m, num_points=num_points), 0.25

    # Step 1: Isotonic monotonicity over data bins ONLY (keeping origin (0, 0) strictly fixed!)
    bx_data = np.asarray(bx_raw, dtype=np.float64)
    by_data = np.asarray(by_raw, dtype=np.float64)
    iso = IsotonicRegression(y_min=1e-5, increasing=True, out_of_bounds="clip")
    by_iso = iso.fit_transform(bx_data, by_data)

    # Step 2: Enforce STRICT positive increase between consecutive knots + strict anchor at (0, 0)
    # Reference planar slope near horizon: 1/Z ≈ dv / (h_cam * fy)
    planar_slope = 1.0 / max(geom.h_cam_m * K.fy, 100.0)
    min_slope = 0.20 * planar_slope

    knots_x: list[float] = [0.0]
    knots_y: list[float] = [0.0]
    for xi, yi in zip(bx_data, by_iso):
        dx = xi - knots_x[-1]
        if dx < 2.0:
            continue
        # Ensure strict positive slope from previous knot so curve is invertible everywhere
        min_y = knots_y[-1] + min_slope * dx
        y_clean = max(float(yi), min_y)
        knots_x.append(float(xi))
        knots_y.append(y_clean)

    if len(knots_x) < 3:
        return geom.all_iso_distance_polylines(cutoffs_m, num_points=num_points), 0.25

    kx = np.asarray(knots_x, dtype=np.float64)
    ky = np.asarray(knots_y, dtype=np.float64)

    # Add smooth tail knot beyond bottom edge of frame using robust upper-half slope (for close 4m..8m cutoffs)
    max_possible_dv = float(H) * 1.25
    if kx[-1] < max_possible_dv:
        k_tail = min(3, len(kx) - 1)
        tail_slope = max(min_slope, float((ky[-1] - ky[-1 - k_tail]) / max(kx[-1] - kx[-1 - k_tail], 1.0)))
        dx_tail = max_possible_dv - float(kx[-1])
        kx = np.append(kx, max_possible_dv)
        ky = np.append(ky, float(ky[-1]) + tail_slope * dx_tail)

    # C1-continuous, shape-preserving monotone PCHIP spline mapping dv -> 1/Z and its exact inverse 1/Z -> dv!
    # Since both kx and ky are strictly increasing, PchipInterpolator(ky, kx) is EXACTLY C1-smooth and strictly monotonic!
    fwd_spline = PchipInterpolator(kx, ky, extrapolate=True)
    inv_spline = PchipInterpolator(ky, kx, extrapolate=True)

    # Measure fit quality on unobstructed road pixels
    pred_inv = np.clip(fwd_spline(dv), 1e-6, None)
    rel_err = float(np.median(np.abs(pred_inv - inv_z) / np.maximum(inv_z, 1e-5)))
    fit_quality = float(np.clip(1.0 - rel_err * 2.0, 0.30, 0.98))

    # Generate full-width polylines for EVERY cutoff distance with optional radial k1 curvature
    u_undist = np.linspace(0.0, float(W - 1), num_points)
    v_hor_undist = geom.horizon_v_undistorted(u_undist)

    out: dict[str, list[list[float]]] = {}
    sorted_cutoffs = sorted([float(z) for z in cutoffs_m])
    prev_v_grid: np.ndarray | None = None

    # Evaluate far -> near or near -> far; computing in distorted coords cleanly across [0, W-1]
    u_grid = np.linspace(0.0, float(W - 1), num_points)
    v_hor_d = np.interp(
        u_grid,
        *distort_pixels(u_undist, v_hor_undist, K),
    )

    # Build from farthest (smallest dv) to nearest (largest dv) to guarantee strict v_near > v_far > v_hor!
    for z_m in sorted(sorted_cutoffs, reverse=True):
        key = f"{int(z_m)}m" if float(z_m).is_integer() else f"{z_m:g}m"
        target_inv_z = 1.0 / z_m
        dv_target = float(inv_spline(target_inv_z))
        if not math.isfinite(dv_target) or dv_target <= 0.5:
            out[key] = []
            continue

        v_und = v_hor_undist + dv_target
        if abs(K.k1) > 1e-6:
            # Sample slightly wider undistorted u so distorted endpoints cover full [0, W-1] cleanly
            u_wide = np.linspace(-0.12 * W, 1.12 * W, num_points * 2)
            v_wide = geom.horizon_v_undistorted(u_wide) + dv_target
            u_d, v_d = distort_pixels(u_wide, v_wide, K)
            order = np.argsort(u_d)
            u_d, v_d = u_d[order], v_d[order]
            v_line = np.interp(u_grid, u_d, v_d)
        else:
            v_line = v_und

        # Enforce strict ordering above horizon and strictly below the previous farther distance line
        v_min_allowed = v_hor_d + 1.0
        if prev_v_grid is not None:
            v_min_allowed = np.maximum(v_min_allowed, prev_v_grid + 0.25)
        v_line = np.maximum(v_line, v_min_allowed)

        # Keep ONLY the single longest contiguous in-frame vertical run (never bridge across off-screen bottom valleys)
        in_y = (v_line >= 0.0) & (v_line <= H - 1.0)
        run = _longest_contiguous_true_run(in_y)
        if run is None:
            out[key] = []
            prev_v_grid = v_line
            continue

        s_i, e_i = run
        pts = [[round(float(ui), 2), round(float(vi), 2)] for ui, vi in zip(u_grid[s_i:e_i], v_line[s_i:e_i])]
        out[key] = pts
        prev_v_grid = v_line

    # Return keys in canonical ascending cutoff order
    ordered_out: dict[str, list[list[float]]] = {}
    for z_m in cutoffs_m:
        key = f"{int(z_m)}m" if float(z_m).is_integer() else f"{z_m:g}m"
        ordered_out[key] = out.get(key, [])

    return ordered_out, fit_quality


def assert_strict_iso_monotonicity(
    iso_polylines: dict[str, list[list[float]]],
    horizon_polyline: list[list[float]],
    width: int,
    height: int,
    tol_px: float = 0.05,
) -> None:
    """Mandatory invariant check: for every sampled column u and pair d_near < d_far,
    v(u, d_near) > v(u, d_far) > v_horizon(u) must hold strictly.

    Raises AssertionError with detailed diagnostics if any crossing or inversion occurs.
    """
    if len(horizon_polyline) < 2:
        return
    hor_arr = np.asarray(horizon_polyline, dtype=np.float64)
    hor_order = np.argsort(hor_arr[:, 0])
    hor_u = hor_arr[hor_order, 0]
    hor_v = hor_arr[hor_order, 1]

    # Parse available polylines sorted by ascending distance (near -> far)
    parsed: list[tuple[float, str, np.ndarray, np.ndarray]] = []
    for key, pts in iso_polylines.items():
        if len(pts) < 2 or not key.endswith("m"):
            continue
        try:
            dist = float(key[:-1])
        except ValueError:
            continue
        arr = np.asarray(pts, dtype=np.float64)
        ord_i = np.argsort(arr[:, 0])
        parsed.append((dist, key, arr[ord_i, 0], arr[ord_i, 1]))

    parsed.sort(key=lambda item: item[0])
    if not parsed:
        return

    u_probe = np.linspace(0.05 * width, 0.95 * width, 32)
    v_hor_probe = np.interp(u_probe, hor_u, hor_v)

    # Check every polyline sits strictly below horizon
    for dist, key, pu, pv in parsed:
        in_span = (u_probe >= pu[0]) & (u_probe <= pu[-1])
        if not np.any(in_span):
            continue
        v_p = np.interp(u_probe[in_span], pu, pv)
        vh_p = v_hor_probe[in_span]
        violations = v_p <= (vh_p - tol_px)
        if np.any(violations):
            idx = int(np.flatnonzero(violations)[0])
            raise AssertionError(
                f"Iso-distance {key} violates horizon bound at u={u_probe[in_span][idx]:.1f}: "
                f"v={v_p[idx]:.2f} <= v_horizon={vh_p[idx]:.2f}"
            )

    # Check strict pairwise ordering: near line MUST have larger v (lower in image) than far line
    for i in range(len(parsed) - 1):
        d_near, k_near, un, vn = parsed[i]
        d_far, k_far, uf, vf = parsed[i + 1]
        u_lo = max(un[0], uf[0])
        u_hi = min(un[-1], uf[-1])
        in_both = (u_probe >= u_lo) & (u_probe <= u_hi)
        if not np.any(in_both):
            continue
        v_near = np.interp(u_probe[in_both], un, vn)
        v_far = np.interp(u_probe[in_both], uf, vf)
        bad = v_near <= (v_far - tol_px)
        if np.any(bad):
            idx = int(np.flatnonzero(bad)[0])
            raise AssertionError(
                f"Iso-distance monotonicity violated between {k_near} and {k_far} at u={u_probe[in_both][idx]:.1f}: "
                f"v({k_near})={v_near[idx]:.2f} <= v({k_far})={v_far[idx]:.2f}"
            )


def assert_nearfield_planar_consistency(
    roi_dict: dict[str, Any],
    tol_rel: float = 0.08,
    distances_m: tuple[float, ...] = (9.0, 10.0),
) -> None:
    """Verify near-field drawn iso-distance polylines match PlanarRoadGeometry at optical center cx.

    Reconstructs PlanarRoadGeometry from roi_dict's (intrinsics, k1, vanishing_point, roll_deg, h_cam_m).
    For d in (9.0, 10.0), interpolates v_drawn(cx), v_planar(cx), and v_hor(cx). Whenever
    v_planar(cx) < H - 15, asserts:
        abs((v_drawn - v_hor) - (v_planar - v_hor)) / (v_planar - v_hor) <= tol_rel.
    """
    W = int(roi_dict["width"])
    H = int(roi_dict["height"])
    intr = roi_dict["intrinsics"]
    vp = roi_dict["vanishing_point"]
    K = CameraIntrinsics(
        width=W,
        height=H,
        fx=float(intr["fx"]),
        fy=float(intr["fy"]),
        cx=float(intr["cx"]),
        cy=float(intr["cy"]),
        k1=float(roi_dict.get("k1", intr.get("k1", 0.0))),
    )
    geom = PlanarRoadGeometry(
        intrinsics=K,
        u_vp=float(vp["u"]),
        v_vp=float(vp["v"]),
        roll_deg=float(roi_dict.get("roll_deg", 0.0)),
        h_cam_m=float(roi_dict["h_cam_m"]),
    )

    cx = K.cx
    hor_pts = roi_dict.get("horizon_polyline", [])
    if len(hor_pts) >= 2:
        hor_arr = np.asarray(hor_pts, dtype=np.float64)
        ord_h = np.argsort(hor_arr[:, 0])
        v_hor_cx = float(np.interp(cx, hor_arr[ord_h, 0], hor_arr[ord_h, 1]))
    else:
        v_hor_cx = float(geom.horizon_v_undistorted(cx))

    iso_map = roi_dict.get("iso_distance_polylines", {})
    for d in distances_m:
        key = f"{int(d)}m" if float(d).is_integer() else f"{d:g}m"
        planar_pts = geom.iso_distance_polyline(float(d), num_points=48)
        if len(planar_pts) < 2:
            continue
        p_arr = np.asarray(planar_pts, dtype=np.float64)
        p_ord = np.argsort(p_arr[:, 0])
        if not (p_arr[p_ord[0], 0] <= cx <= p_arr[p_ord[-1], 0]):
            continue
        v_planar_cx = float(np.interp(cx, p_arr[p_ord, 0], p_arr[p_ord, 1]))
        if v_planar_cx >= H - 15.0:
            continue

        drawn_pts = iso_map.get(key, [])
        assert len(drawn_pts) >= 2, f"Missing drawn near-field polyline at {key} (v_planar={v_planar_cx:.1f} < H-15)"
        d_arr = np.asarray(drawn_pts, dtype=np.float64)
        d_ord = np.argsort(d_arr[:, 0])
        v_drawn_cx = float(np.interp(cx, d_arr[d_ord, 0], d_arr[d_ord, 1]))

        dv_planar = v_planar_cx - v_hor_cx
        dv_drawn = v_drawn_cx - v_hor_cx
        assert dv_planar > 1.0, f"Invalid planar near-field dv={dv_planar:.2f} at {key}"
        rel_err = abs(dv_drawn - dv_planar) / dv_planar
        assert rel_err <= tol_rel, (
            f"Near-field planar consistency violated at {key}: "
            f"v_drawn={v_drawn_cx:.2f}, v_planar={v_planar_cx:.2f}, v_hor={v_hor_cx:.2f}, "
            f"rel_err={rel_err:.4f} > {tol_rel:.4f}"
        )


def iso_polylines_from_depth_surface(
    z_surface: np.ndarray,
    cutoffs_m: list[float],
    v_horizon_fn: Any,
    num_points: int = 48,
) -> dict[str, list[list[float]]]:
    """Extract smooth full-width 2D iso-distance polylines from a dense 2D road depth map Z(v, u)."""
    H, W = z_surface.shape[:2]
    u_cols = np.linspace(0, W - 1, num_points)
    out: dict[str, list[list[float]]] = {}

    for z_target in cutoffs_m:
        key = f"{int(z_target)}m" if float(z_target).is_integer() else f"{z_target:g}m"
        pts: list[list[float]] = []
        for u_val in u_cols:
            ui = int(np.clip(round(float(u_val)), 0, W - 1))
            v_hor = float(v_horizon_fn(u_val))
            v_start = int(np.clip(math.ceil(v_hor) + 2, 0, H - 1))
            col = z_surface[v_start:, ui]
            if col.size < 2:
                continue
            finite = np.isfinite(col) & (col > 0.5) & (col < 250.0)
            if np.count_nonzero(finite) < 2:
                continue
            valid_idx = np.flatnonzero(finite)
            vals = col[valid_idx]
            below = np.flatnonzero(vals <= z_target)
            if below.size == 0:
                continue
            first_b = int(below[0])
            if first_b == 0:
                if abs(vals[0] - z_target) < 0.5:
                    pts.append([round(float(u_val), 2), round(float(v_start + valid_idx[0]), 2)])
                continue
            z_hi = float(vals[first_b - 1])
            z_lo = float(vals[first_b])
            v_hi = float(v_start + valid_idx[first_b - 1])
            v_lo = float(v_start + valid_idx[first_b])
            if z_hi >= z_target >= z_lo and (z_hi - z_lo) > 1e-6:
                alpha = (z_hi - z_target) / (z_hi - z_lo)
                v_cross = v_hi + alpha * (v_lo - v_hi)
                if 0.0 <= v_cross <= H - 1:
                    pts.append([round(float(u_val), 2), round(float(v_cross), 2)])

        if len(pts) >= 5:
            vs = np.array([p[1] for p in pts], dtype=np.float64)
            kernel = np.array([0.15, 0.2, 0.3, 0.2, 0.15], dtype=np.float64)
            vs_smooth = np.convolve(np.pad(vs, 2, mode="edge"), kernel, mode="valid")
            pts = [[pts[i][0], round(float(np.clip(vs_smooth[i], 0.0, H - 1)), 2)] for i in range(len(pts))]
        out[key] = pts
    return out


# ---------------------------------------------------------------------------
# Metric Bird's-Eye-View (IPM) IRC 3.50 m Lane-Width Meter
# ---------------------------------------------------------------------------


def measure_bev_lane_width_m(
    frame_bgr: np.ndarray,
    geom: PlanarRoadGeometry,
    ego_mask: np.ndarray,
    lane_marking_mask: np.ndarray | None = None,
    road_mask: np.ndarray | None = None,
    x_span_m: float = 5.5,
    z_min_m: float = 6.0,
    z_max_m: float = 22.0,
    res_m_per_px: float = 0.05,
) -> tuple[float | None, float]:
    """High-recall hybrid BEV (IPM) IRC 3.50 m lane-width meter.

    1. Hybrid signal: ALWAYS computes normalized grayscale top-hat x bright-value lane paint
       contrast inside dilated road_mask (ego_mask==0) and fuses `np.maximum(tophat_norm, lane_mask)`
       so both semantic lane markings and faded Indian edge lines are visible.
    2. Gap-proof overlapping 7.0 m slices: (6..13), (9..16), (12..19), (15..22) m so every slice
       spans at least one 3.0 m dash of a 9.0 m highway cycle.
    3. Offset-agnostic peak pairing: finds all prominent local SNR peaks across X in [-4.8, +4.8] m
       (min separation 2.4 m) and selects the highest-SNR adjacent pair bounding/near the vehicle
       (x_l <= 0.6, x_r >= -0.6, 2.4 <= x_r - x_l <= 4.8 m), requiring >= 2 slices within +/-0.30 m.
    """
    H, W = frame_bgr.shape[:2]
    bev_w = int(round((2.0 * x_span_m) / res_m_per_px))
    bev_h = int(round((z_max_m - z_min_m) / res_m_per_px))

    xs = np.linspace(-x_span_m, x_span_m, bev_w, dtype=np.float64)
    zs = np.linspace(z_max_m, z_min_m, bev_h, dtype=np.float64)
    X_grid, Z_grid = np.meshgrid(xs, zs)

    u_map, v_map, valid = geom.ground_to_pixel(X_grid, Z_grid, apply_distortion=True)
    in_bounds = valid & (u_map >= 0) & (u_map < W - 1) & (v_map >= 0) & (v_map < H - 1)
    if np.mean(in_bounds) < 0.20:
        return None, 0.0

    map_x = np.where(in_bounds, u_map, -1.0).astype(np.float32)
    map_y = np.where(in_bounds, v_map, -1.0).astype(np.float32)

    # Always compute top-hat paint contrast inside dilated road_mask (never discarded!)
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    k_w = max(15, int(round(0.025 * W)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_w, 3))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    val_mask = (hsv[:, :, 2] > 105).astype(np.float32)
    th_sig = tophat.astype(np.float32) * val_mask
    th_sig[ego_mask > 0] = 0.0
    if road_mask is not None and np.count_nonzero(road_mask) > 500:
        kd = max(7, int(round(0.012 * W)) | 1)
        road_dil = cv2.dilate((road_mask > 0).astype(np.uint8), np.ones((kd, kd), np.uint8))
        th_sig[road_dil == 0] = 0.0

    pos_vals = th_sig[th_sig > 0]
    p99 = float(np.percentile(pos_vals, 99.5)) if pos_vals.size >= 50 else 25.0
    tophat_norm = np.clip(th_sig / max(p99, 18.0), 0.0, 1.0)

    if lane_marking_mask is not None and np.count_nonzero(lane_marking_mask) >= 40:
        lane_sig = ((lane_marking_mask > 0) & (ego_mask == 0)).astype(np.float32)
        src_signal = np.maximum(tophat_norm, lane_sig) * 255.0
    else:
        src_signal = tophat_norm * 255.0

    bev_sig = cv2.remap(src_signal, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    bev_ego = cv2.remap((ego_mask > 0).astype(np.float32), map_x, map_y, interpolation=cv2.INTER_NEAREST, borderValue=1)
    bev_sig[bev_ego > 0.5] = 0.0

    search_idx = np.flatnonzero((xs >= -4.8) & (xs <= 4.8))
    if search_idx.size < 20:
        return None, 0.0
    xs_s = xs[search_idx]
    local_r = max(3, int(round(0.35 / res_m_per_px)))

    # Four overlapping 7.0 m longitudinal slices (guaranteed to cover >= 1 dash of 3m+6m=9m cycle!)
    slice_edges = [(6.0, 13.0), (9.0, 16.0), (12.0, 19.0), (15.0, 22.0)]
    slice_measurements: list[tuple[float, float]] = []

    for z_lo, z_hi in slice_edges:
        row_mask = (zs >= z_lo) & (zs < z_hi)
        if np.count_nonzero(row_mask) < 8:
            continue
        sub_bev = bev_sig[row_mask, :]
        col_prof = np.mean(sub_bev, axis=0)
        col_smooth = cv2.GaussianBlur(col_prof.reshape(1, -1).astype(np.float32), (7, 1), 0).ravel()

        prof_s = col_smooth[search_idx]
        bg = float(np.median(prof_s))
        mad = float(np.median(np.abs(prof_s - bg))) + 1e-4
        snr = (prof_s - bg) / max(mad * 1.4826, 2.0)

        # Find all prominent local maxima (SNR >= 2.5) and apply greedy 1D NMS (min sep 1.2 m for candidates)
        cand_peaks: list[tuple[float, float]] = []  # (snr, x_m)
        for k in range(local_r, len(snr) - local_r):
            val = float(snr[k])
            if val < 2.5:
                continue
            win_seg = snr[k - local_r : k + local_r + 1]
            if val >= float(np.max(win_seg)) - 1e-6:
                cand_peaks.append((val, float(xs_s[k])))

        cand_peaks.sort(key=lambda item: -item[0])
        peaks: list[tuple[float, float]] = []
        for val, x_m in cand_peaks:
            if all(abs(x_m - px) >= 1.2 for _, px in peaks):
                peaks.append((val, x_m))
        if len(peaks) < 2:
            continue

        # Pair prominent peaks bounding/near the ego vehicle (x_l <= 0.6, x_r >= -0.6, width in [2.4, 4.8] m)
        peaks_x = sorted(peaks, key=lambda item: item[1])
        best_pair: tuple[float, float, float] | None = None  # (score, width_m, min_snr)
        for a in range(len(peaks_x)):
            snr_l, xl = peaks_x[a]
            if xl > 0.6:
                continue
            for b in range(a + 1, len(peaks_x)):
                snr_r, xr = peaks_x[b]
                if xr < -0.6:
                    continue
                w_m = xr - xl
                if not (2.4 <= w_m <= 5.6):
                    continue
                straddle_bonus = 1.20 if (xl <= 0.2 and xr >= -0.2) else 1.0
                score = (min(snr_l, snr_r) + 0.25 * (snr_l + snr_r)) * straddle_bonus
                if best_pair is None or score > best_pair[0]:
                    best_pair = (score, w_m, min(snr_l, snr_r))

        if best_pair is not None:
            _, lane_w, min_snr = best_pair
            slice_conf = float(np.clip(min_snr / 10.0, 0.25, 0.95))
            slice_measurements.append((lane_w, slice_conf))

    if len(slice_measurements) < 2:
        return None, 0.0

    widths = np.array([m[0] for m in slice_measurements], dtype=np.float64)
    confs = np.array([m[1] for m in slice_measurements], dtype=np.float64)
    best_cluster = np.zeros(len(widths), dtype=bool)
    for w_c in widths:
        clust = np.abs(widths - w_c) <= 0.30
        if np.count_nonzero(clust) > np.count_nonzero(best_cluster):
            best_cluster = clust

    if int(np.count_nonzero(best_cluster)) < 2:
        return None, 0.0

    med_width = float(np.median(widths[best_cluster]))
    mean_conf = float(np.mean(confs[best_cluster]))
    return round(med_width, 3), round(mean_conf, 3)


# ---------------------------------------------------------------------------
# COCO Uncompressed RLE & Polygon Mask Utilities (Pure NumPy, Windows-safe)
# ---------------------------------------------------------------------------


def encode_coco_rle(binary_mask: np.ndarray) -> dict[str, Any]:
    """Encode a 2D binary mask (H, W) into COCO uncompressed RLE (Fortran order)."""
    mask = (np.asarray(binary_mask) > 0).astype(np.uint8)
    h, w = mask.shape[:2]
    flat = mask.ravel(order="F")
    if flat.size == 0:
        return {"size": [int(h), int(w)], "counts": []}

    changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    starts = np.concatenate(([0], changes))
    ends = np.concatenate((changes, [flat.size]))
    runs = (ends - starts).tolist()
    if flat[0] == 1:
        runs = [0] + runs
    return {"size": [int(h), int(w)], "counts": [int(r) for r in runs]}


def decode_coco_rle(rle: dict[str, Any]) -> np.ndarray:
    """Decode COCO uncompressed RLE back into a (H, W) uint8 binary mask (0 or 1) via vectorized NumPy."""
    h, w = int(rle["size"][0]), int(rle["size"][1])
    counts = rle.get("counts", [])
    if not counts:
        return np.zeros((h, w), dtype=np.uint8)
    runs = np.asarray(counts, dtype=np.int64)
    vals = np.zeros(runs.size, dtype=np.uint8)
    vals[1::2] = 1
    flat = np.repeat(vals, runs)
    total = h * w
    if flat.size != total:
        out = np.zeros(total, dtype=np.uint8)
        n_copy = min(flat.size, total)
        out[:n_copy] = flat[:n_copy]
        flat = out
    return flat.reshape((h, w), order="F")


def mask_to_polygons(
    binary_mask: np.ndarray,
    simplify_eps_frac: float = 0.004,
    min_area_px: float | None = None,
) -> list[list[list[float]]]:
    """Convert a 2D binary mask into a list of simplified closed polygons [[[x, y], ...], ...]."""
    H, W = binary_mask.shape[:2]
    if min_area_px is None:
        # Resolution-scaled minimum contour area (~64 px at 2560x1440)
        min_area_px = max(16.0, 64.0 * ((W * H) / (2560.0 * 1440.0)))
    mask_u8 = ((np.asarray(binary_mask) > 0).astype(np.uint8)) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons: list[list[list[float]]] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area_px:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, max(1.5, simplify_eps_frac * peri), True)
        if len(approx) < 3:
            continue
        poly = [[round(float(pt[0][0]), 2), round(float(pt[0][1]), 2)] for pt in approx]
        polygons.append(poly)
    return polygons


def polygons_to_mask(polygons: list[list[list[float]]], width: int, height: int) -> np.ndarray:
    """Rasterize a list of polygons into a (height, width) uint8 binary mask (0 or 1)."""
    mask = np.zeros((int(height), int(width)), dtype=np.uint8)
    for poly in polygons:
        if len(poly) < 3:
            continue
        pts = np.round(np.asarray(poly, dtype=np.float64)).astype(np.int32)
        cv2.fillPoly(mask, [pts], 1)
    return mask


# ---------------------------------------------------------------------------
# Model Training Ignore-Region API
# ---------------------------------------------------------------------------


def _interpolate_iso_polyline(roi_dict: dict[str, Any], z_max_m: float) -> list[list[float]]:
    """Retrieve or interpolate the iso-distance polyline at z_max_m from a standardized ROI dict."""
    iso_map: dict[str, list[list[float]]] = roi_dict.get("iso_distance_polylines", {})
    exact_key = f"{int(z_max_m)}m" if float(z_max_m).is_integer() else f"{z_max_m:g}m"
    if exact_key in iso_map and len(iso_map[exact_key]) >= 2:
        return iso_map[exact_key]

    available: list[tuple[float, list[list[float]]]] = []
    for k, pts in iso_map.items():
        if len(pts) >= 2 and k.endswith("m"):
            try:
                available.append((float(k[:-1]), pts))
            except ValueError:
                pass
    if available:
        available.sort(key=lambda item: item[0])
        if z_max_m <= available[0][0]:
            return available[0][1]
        if z_max_m >= available[-1][0]:
            return available[-1][1]
        for i in range(len(available) - 1):
            z0, p0 = available[i]
            z1, p1 = available[i + 1]
            if z0 <= z_max_m <= z1:
                w1 = ((1.0 / z_max_m) - (1.0 / z0)) / ((1.0 / z1) - (1.0 / z0))
                u0 = np.array([p[0] for p in p0], dtype=np.float64)
                v0 = np.array([p[1] for p in p0], dtype=np.float64)
                u1 = np.array([p[0] for p in p1], dtype=np.float64)
                v1 = np.array([p[1] for p in p1], dtype=np.float64)
                u_min = max(u0[0], u1[0])
                u_max = min(u0[-1], u1[-1])
                u_grid = np.linspace(u_min, u_max, 48)
                v_interp = (1.0 - w1) * np.interp(u_grid, u0, v0) + w1 * np.interp(u_grid, u1, v1)
                return [[round(float(u), 2), round(float(v), 2)] for u, v in zip(u_grid, v_interp)]

    intr = roi_dict.get("intrinsics")
    vp = roi_dict.get("vanishing_point")
    h_cam = roi_dict.get("h_cam_m")
    if intr and vp and h_cam:
        K = CameraIntrinsics(
            width=int(roi_dict["width"]),
            height=int(roi_dict["height"]),
            fx=float(intr["fx"]),
            fy=float(intr["fy"]),
            cx=float(intr["cx"]),
            cy=float(intr["cy"]),
            k1=float(roi_dict.get("k1", intr.get("k1", 0.0))),
        )
        geom = PlanarRoadGeometry(
            intrinsics=K,
            u_vp=float(vp["u"]),
            v_vp=float(vp["v"]),
            roll_deg=float(roi_dict.get("roll_deg", 0.0)),
            h_cam_m=float(h_cam),
        )
        return geom.iso_distance_polyline(float(z_max_m))
    return []


def geometry_from_roi_dict(roi_dict: dict[str, Any]) -> PlanarRoadGeometry:
    """Reconstruct `PlanarRoadGeometry` directly from a standardized ROI calibration dictionary."""
    W = int(roi_dict["width"])
    H = int(roi_dict["height"])
    intr = roi_dict.get("intrinsics") or {}
    vp = roi_dict.get("vanishing_point") or {"u": W / 2.0, "v": H * 0.58}
    fx = float(intr.get("fx", (W / 2.0) / math.tan(math.radians(53.0))))
    fy = float(intr.get("fy", fx))
    cx = float(intr.get("cx", W / 2.0))
    cy = float(intr.get("cy", H / 2.0))
    k1 = float(roi_dict.get("k1", intr.get("k1", 0.0)))
    K = CameraIntrinsics(width=W, height=H, fx=fx, fy=fy, cx=cx, cy=cy, k1=k1)
    return PlanarRoadGeometry(
        intrinsics=K,
        u_vp=float(vp["u"]),
        v_vp=float(vp["v"]),
        roll_deg=float(roi_dict.get("roll_deg", 0.0)),
        h_cam_m=float(roi_dict.get("h_cam_m", 1.55)),
    )


def prune_floating_ego_mask_components(
    ego_mask: np.ndarray,
    osd_boxes_xyxy: list[list[int]] | list[tuple[int, int, int, int]] | None = None,
    frame_bgr: np.ndarray | None = None,
) -> np.ndarray:
    """Purge disconnected non-bottom-touching floating ego_vehicle_mask blobs.

    Keeps ONLY connected components that:
      1. Physically touch the bottom border of the frame (`y + h >= H - 3`) — excluding detached
         hollow lower-road side-asphalt grazes (`bot_cols < 0.40 * w`) alongside an existing hood; OR
      2. Overlap a detected `osd.boxes_xyxy` region (e.g. bottom-left `CP PLUS` strip or top-left OSD); OR
      3. Are verified dark opaque full-height windshield A-pillars (`y <= 0.25*H`, `h >= 0.40*H`,
         `w <= 0.14*W`, touching `x <= 3` or `x + w >= W - 3`, `mean_L < 80`) or dark top-center
         mirror mounts (`0.30*W <= x`, `x + w <= 0.70*W`, `y <= 3`, `mean_L < 75`).
    """
    H, W = ego_mask.shape[:2]
    m = (np.asarray(ego_mask) > 0).astype(np.uint8)
    if not np.any(m):
        return m

    num_cc, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if num_cc <= 1:
        return np.zeros((H, W), dtype=np.uint8)

    gray: np.ndarray | None = None
    if frame_bgr is not None and frame_bgr.shape[:2] == (H, W):
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

    pad_ox = max(6, int(round(0.008 * W)))
    pad_oy = max(6, int(round(0.012 * H)))
    osd_rects: list[tuple[int, int, int, int]] = []
    for box in osd_boxes_xyxy or []:
        if len(box) == 4:
            osd_rects.append(
                (
                    int(round(float(box[0]))) - pad_ox,
                    int(round(float(box[1]))) - pad_oy,
                    int(round(float(box[2]))) + pad_ox,
                    int(round(float(box[3]))) + pad_oy,
                )
            )

    min_area = max(24, int(round(40.0 * ((W * H) / (2560.0 * 1440.0)))))

    # Identify if a full-width primary vehicle bonnet already spans >= 56% of frame width at bottom
    primary_hood_area = 0
    primary_hood_top = H
    has_wide_hood = False
    for cid in range(1, num_cc):
        x = int(stats[cid, cv2.CC_STAT_LEFT])
        y = int(stats[cid, cv2.CC_STAT_TOP])
        w = int(stats[cid, cv2.CC_STAT_WIDTH])
        h = int(stats[cid, cv2.CC_STAT_HEIGHT])
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if (y + h) >= (H - 3) and w >= int(round(0.56 * W)) and area > primary_hood_area:
            has_wide_hood = True
            primary_hood_area = area
            primary_hood_top = y

    out = np.zeros((H, W), dtype=np.uint8)
    for cid in range(1, num_cc):
        x = int(stats[cid, cv2.CC_STAT_LEFT])
        y = int(stats[cid, cv2.CC_STAT_TOP])
        w = int(stats[cid, cv2.CC_STAT_WIDTH])
        h = int(stats[cid, cv2.CC_STAT_HEIGHT])
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < min_area:
            continue

        overlaps_osd = any(
            not (x + w < bx1 or x > bx2 or y + h < by1 or y > by2)
            for bx1, by1, bx2, by2 in osd_rects
        )
        if overlaps_osd:
            out[labels == cid] = 1
            continue

        touches_bot = (y + h) >= (H - 3)
        if touches_bot:
            bot_cols = int(np.count_nonzero(np.any(labels[max(0, H - 3) :, :] == cid, axis=0)))
            # Reject detached lower-road side-asphalt grazes (e.g. 0000035/0000031 right-edge dark asphalt
            # blob that barely touches H-1 over <40% of its width while ballooning higher than the hood)
            if has_wide_hood and area < int(0.25 * primary_hood_area):
                touches_side = (x <= 4) or (x + w >= W - 4)
                if touches_side and y > int(0.35 * H) and (bot_cols < int(round(0.42 * w)) or y < primary_hood_top - int(0.015 * H)):
                    continue
            # Even without a wide hood, reject tall side-border lower-half vehicle/asphalt blobs (y in 0.35..0.87*H)
            # that are neither an upper-windshield A-pillar nor a low solid bottom corner cowl
            if ((x <= 4) or (x + w >= W - 4)) and int(0.35 * H) < y < int(0.875 * H) and bot_cols < int(round(0.42 * w)):
                continue
            out[labels == cid] = 1
            continue

        # Non-bottom-touching, non-OSD component: ONLY keep true full-height dark side A-pillar or top-center mirror
        comp_mask = labels == cid
        is_side_pillar = (
            ((x <= 3) or (x + w >= W - 3))
            and y <= int(round(0.25 * H))
            and h >= int(round(0.40 * H))
            and w <= int(round(0.14 * W))
        )
        is_top_center_mirror = (
            y <= 3
            and (y + h) <= int(round(0.12 * H))
            and x >= int(round(0.30 * W))
            and (x + w) <= int(round(0.70 * W))
            and h >= int(round(0.035 * H))
        )
        if is_side_pillar:
            if gray is None or float(np.mean(gray[comp_mask])) < 80.0:
                out[comp_mask] = 1
        elif is_top_center_mirror and gray is not None and float(np.mean(gray[comp_mask])) < 75.0:
            out[comp_mask] = 1

    return out


def build_ignore_mask(
    roi_dict: dict[str, Any],
    z_max_m: float,
    horizon_margin_norm: float = 0.015,
) -> dict[str, Any]:
    """Build full-width flat-ground (`H = 0`) training ignore mask & polygons for cutoff `z_max_m`.

    Unions `ego_vehicle_mask` with the full-width `[0, W - 1]` distant ground band from
    `iso_line(z_max_m)` up to `horizon_polyline - horizon_margin_norm * H` (used strictly for flat
    `H = 0` pavement/asphalt surface classes in Model 2).
    """
    W = int(roi_dict["width"])
    H = int(roi_dict["height"])

    ego = roi_dict.get("ego_vehicle_mask", {})
    if isinstance(ego, dict) and ego.get("rle", {}).get("counts"):
        ego_mask = decode_coco_rle(ego["rle"])
        if ego_mask.shape != (H, W):
            ego_mask = cv2.resize(ego_mask, (W, H), interpolation=cv2.INTER_NEAREST)
    elif isinstance(ego, dict) and ego.get("polygons"):
        ego_mask = polygons_to_mask(ego["polygons"], W, H)
    else:
        ego_mask = np.zeros((H, W), dtype=np.uint8)

    iso_pts = _interpolate_iso_polyline(roi_dict, float(z_max_m))
    vp = roi_dict.get("vanishing_point", {"u": W / 2.0, "v": H * 0.55})
    roll_deg = float(roi_dict.get("roll_deg", 0.0))
    u_vp = float(vp["u"])
    v_vp = float(vp["v"])
    slope = math.tan(math.radians(roll_deg))
    margin_px = float(horizon_margin_norm) * H

    hor_pts = roi_dict.get("horizon_polyline", [])
    if len(hor_pts) >= 2:
        hor_arr = np.asarray(hor_pts, dtype=np.float64)
        ord_h = np.argsort(hor_arr[:, 0])
        hor_u, hor_v = hor_arr[ord_h, 0], hor_arr[ord_h, 1]
    else:
        hor_u = np.array([0.0, float(W - 1)], dtype=np.float64)
        hor_v = np.clip(v_vp + (hor_u - u_vp) * slope, 0.0, float(H - 1))

    distant_mask = np.zeros((H, W), dtype=np.uint8)
    distant_band_poly: list[list[float]] = []

    if len(iso_pts) >= 2:
        iso_arr = np.asarray(iso_pts, dtype=np.float64)
        iso_arr = iso_arr[np.argsort(iso_arr[:, 0])]
        u_vals = iso_arr[:, 0].copy()
        v_bot = iso_arr[:, 1].copy()
        if u_vals[0] > 0.0:
            u_vals = np.concatenate(([0.0], u_vals))
            v_bot = np.concatenate(([v_bot[0]], v_bot))
        if u_vals[-1] < W - 1.0:
            u_vals = np.concatenate((u_vals, [float(W - 1)]))
            v_bot = np.concatenate((v_bot, [v_bot[-1]]))

        v_top = np.clip(np.interp(u_vals, hor_u, hor_v) - margin_px, 0.0, float(H - 1))
        v_bot = np.clip(np.maximum(v_bot, v_top + 1.0), 0.0, float(H - 1))
        top_pts = [[round(float(u), 2), round(float(v), 2)] for u, v in zip(u_vals, v_top)]
        bot_pts = [[round(float(u), 2), round(float(v), 2)] for u, v in zip(u_vals[::-1], v_bot[::-1])]
        distant_band_poly = top_pts + bot_pts
        if len(distant_band_poly) >= 3:
            poly_np = np.round(np.asarray(distant_band_poly, dtype=np.float64)).astype(np.int32)
            cv2.fillPoly(distant_mask, [poly_np], 1)

    combined = ((ego_mask > 0) | (distant_mask > 0)).astype(np.uint8)
    polygons = mask_to_polygons(combined, simplify_eps_frac=0.003)
    return {
        "mask": combined,
        "polygons": polygons,
        "rle": encode_coco_rle(combined),
        "z_max_m": float(z_max_m),
        "distant_band_polygon": distant_band_poly,
    }
