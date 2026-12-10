from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from src.datasets.nuscenes_loader import SensorSampleData
from src.geometry.transforms import invert_se3


def scale_intrinsics(
    K: np.ndarray,
    src_width: int,
    src_height: int,
    dst_width: int,
    dst_height: int,
) -> np.ndarray:
    """
    Scale a 3x3 pinhole intrinsic matrix K when resizing an image from
    (src_width, src_height) to (dst_width, dst_height).
    Matches OpenCV/PyTorch bilinear area scaling (sx = dst_w / src_w, sy = dst_h / src_h).
    """
    if src_width <= 0 or src_height <= 0 or dst_width <= 0 or dst_height <= 0:
        raise ValueError(
            f"Invalid dimensions for scale_intrinsics: ({src_width}x{src_height}) -> ({dst_width}x{dst_height})"
        )
    sx = float(dst_width) / float(src_width)
    sy = float(dst_height) / float(src_height)
    K_out = np.asarray(K, dtype=np.float64).copy()
    if K_out.shape != (3, 3):
        raise ValueError(f"Expected 3x3 intrinsic matrix, got {K_out.shape}")
    K_out[0, 0] *= sx
    K_out[0, 1] *= sx
    K_out[0, 2] *= sx
    K_out[1, 1] *= sy
    K_out[1, 2] *= sy
    return K_out


def z_depth_to_euclidean_range(
    z_depth: np.ndarray,
    K: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
) -> np.ndarray:
    """
    Convert optical-axis Z-depth (z_cam) to Euclidean ray range ||p_cam||:
        range = z_cam * sqrt(((u - cx)/fx)^2 + ((v - cy)/fy)^2 + 1)
    Explicitly distinguishes optical-axis Z-depth from radial Euclidean distance.
    """
    xn = (u - K[0, 2]) / K[0, 0]
    yn = (v - K[1, 2]) / K[1, 1]
    return z_depth * np.sqrt(xn * xn + yn * yn + 1.0)


def euclidean_range_to_z_depth(
    euclid_range: np.ndarray,
    K: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
) -> np.ndarray:
    """Convert Euclidean ray range ||p_cam|| to optical-axis Z-depth (z_cam)."""
    xn = (u - K[0, 2]) / K[0, 0]
    yn = (v - K[1, 2]) / K[1, 1]
    return euclid_range / np.sqrt(xn * xn + yn * yn + 1.0)


def validate_depth_map(
    depth_z: np.ndarray,
    min_depth_m: float = 0.5,
    max_depth_m: float = 80.0,
) -> np.ndarray:
    """Reject NaN, Inf, non-positive, and out-of-range optical-axis Z-depths."""
    arr = np.asarray(depth_z)
    return np.isfinite(arr) & (arr > float(min_depth_m)) & (arr <= float(max_depth_m))


def detect_depth_discontinuities(
    depth_z: np.ndarray,
    valid_mask: np.ndarray,
    no_splat_rel_thresh: float = 0.06,
    drop_rel_thresh: float = 0.15,
) -> dict[str, np.ndarray | float]:
    """
    Detect sharp depth discontinuities in a dense optical-axis Z-depth map using
    the maximum symmetric relative jump across 4-connected neighbors:
        rel_jump = max_nbr |Z(p) - Z(q)| / min(Z(p), Z(q))

    Returns:
      - rel_jump:      (H, W) float32 maximum relative depth jump
      - no_splat_mask: (H, W) bool pixels that must NOT splat across edges
      - drop_mask:     (H, W) bool extreme discontinuity pixels (flying-pixel edges)
      - summary stats (ratios over valid pixels)
    """
    z = np.where(valid_mask, np.asarray(depth_z, dtype=np.float32), 0.0)
    H, W = z.shape
    max_rel = np.zeros((H, W), dtype=np.float32)

    # Compare against up, down, left, right valid neighbors
    def _update_pair(z1: np.ndarray, v1: np.ndarray, z2: np.ndarray, v2: np.ndarray, out_slice: np.ndarray) -> None:
        both = v1 & v2
        denom = np.maximum(np.minimum(z1, z2), 1e-4)
        rel = np.where(both, np.abs(z1 - z2) / denom, 0.0).astype(np.float32)
        np.maximum(out_slice, rel, out=out_slice)

    _update_pair(z[:-1, :], valid_mask[:-1, :], z[1:, :], valid_mask[1:, :], max_rel[:-1, :])
    _update_pair(z[1:, :], valid_mask[1:, :], z[:-1, :], valid_mask[:-1, :], max_rel[1:, :])
    _update_pair(z[:, :-1], valid_mask[:, :-1], z[:, 1:], valid_mask[:, 1:], max_rel[:, :-1])
    _update_pair(z[:, 1:], valid_mask[:, 1:], z[:, :-1], valid_mask[:, :-1], max_rel[:, 1:])

    no_splat = valid_mask & (max_rel >= float(no_splat_rel_thresh))
    drop = valid_mask & (max_rel >= float(drop_rel_thresh))
    n_valid = max(int(np.count_nonzero(valid_mask)), 1)

    return {
        "rel_jump": max_rel,
        "no_splat_mask": no_splat,
        "drop_mask": drop,
        "no_splat_ratio": float(np.count_nonzero(no_splat)) / float(n_valid),
        "drop_ratio": float(np.count_nonzero(drop)) / float(n_valid),
    }


def source_view_lidar_occlusion_filter(
    uv: np.ndarray,
    z_cam: np.ndarray,
    width: int,
    height: int,
    cell_px: int = 8,
    abs_margin_m: float = 1.0,
    rel_margin: float = 0.15,
) -> np.ndarray:
    """
    Source-view visibility/occlusion check for sparse LiDAR points projected into a camera.
    Bins projected points onto a coarse grid of `cell_px`, computes the 3x3 local minimum
    Z-depth via morphological erosion, and rejects background LiDAR points hidden behind
    closer foreground points (parallax/asynchrony occlusion):
        keep iff z_cam <= z_min_local + max(abs_margin_m, rel_margin * z_min_local)
    """
    n = int(z_cam.shape[0])
    if n == 0:
        return np.zeros(0, dtype=bool)

    cell = max(int(cell_px), 1)
    gw = (int(width) + cell - 1) // cell
    gh = (int(height) + cell - 1) // cell

    gx = np.clip((uv[:, 0] // cell).astype(np.int32), 0, gw - 1)
    gy = np.clip((uv[:, 1] // cell).astype(np.int32), 0, gh - 1)

    BIG = np.float32(1e9)
    grid_min = np.full((gh, gw), BIG, dtype=np.float32)
    np.minimum.at(grid_min, (gy, gx), z_cam.astype(np.float32))

    # 3x3 local minimum depth across neighboring coarse cells
    kernel = np.ones((3, 3), dtype=np.uint8)
    local_min = cv2.erode(grid_min, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=float(BIG))

    z_ref = local_min[gy, gx].astype(np.float64)
    allowed_margin = np.maximum(float(abs_margin_m), float(rel_margin) * z_ref)
    return z_cam <= (z_ref + allowed_margin)


def spatial_disjoint_anchor_split(
    uv: np.ndarray,
    block_size_px: int = 64,
    guard_band_px: int = 6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Deterministic, spatially disjoint split of LiDAR anchors in camera image coordinates:
      - Partition image into square blocks of `block_size_px`.
      - Exclude a `guard_band_px` strip on both sides of every block boundary from BOTH sets
        to prevent spatial correlation leakage across edges.
      - Even blocks ((bx + by) % 2 == 0) -> fit_mask          (alignment fitting ONLY)
      - Odd  blocks ((bx + by) % 2 == 1) -> eval_heldout_mask (independent evaluation ONLY)
    Returns (fit_mask, eval_heldout_mask, guard_excluded_mask).
    """
    u = np.asarray(uv[:, 0], dtype=np.float64)
    v = np.asarray(uv[:, 1], dtype=np.float64)
    B = max(int(block_size_px), 4)
    G = max(int(guard_band_px), 0)
    if 2 * G >= B:
        raise ValueError(f"guard_band_px ({G}) must be < block_size_px/2 ({B/2}).")

    bx = np.floor(u / B).astype(np.int64)
    by = np.floor(v / B).astype(np.int64)
    mod_u = u - bx * B
    mod_v = v - by * B

    inside_core = (mod_u >= G) & (mod_u < (B - G)) & (mod_v >= G) & (mod_v < (B - G))
    is_even = ((bx + by) & 1) == 0

    fit_mask = inside_core & is_even
    eval_heldout_mask = inside_core & (~is_even)
    guard_excluded_mask = ~inside_core
    return fit_mask, eval_heldout_mask, guard_excluded_mask


@dataclass(frozen=True)
class AlignmentResult:
    scale: float
    shift_m: float
    method: str                 # "ransac_huber_affine" | "median_scale_fallback" | "identity_insufficient_anchors"
    fit_anchor_count: int
    inlier_count: int
    inlier_ratio: float
    median_scale_only: float
    fallback_used: bool


def fit_robust_metric_alignment(
    z_pred_fit: np.ndarray,
    z_lidar_fit: np.ndarray,
    ransac_iterations: int = 300,
    ransac_rel_thresh: float = 0.15,
    min_fit_anchors: int = 20,
    scale_min: float = 0.25,
    scale_max: float = 4.0,
    shift_abs_max_m: float = 5.0,
    seed: int = 42,
) -> AlignmentResult:
    """
    Fit robust optical-axis Z-depth alignment z_aligned = scale * z_pred + shift_m
    using ONLY designated fit anchors (NEVER touches held-out evaluation anchors).

    Uses deterministic 2-point RANSAC maximizing relative-error inliers followed by
    weighted Huber-IRLS refinement, with strict physical bounds and median-scale fallback.
    """
    xp = np.asarray(z_pred_fit, dtype=np.float64)
    yg = np.asarray(z_lidar_fit, dtype=np.float64)
    valid = np.isfinite(xp) & np.isfinite(yg) & (xp > 0.1) & (yg > 0.1)
    xp = xp[valid]
    yg = yg[valid]
    n = int(xp.size)

    if n == 0:
        return AlignmentResult(
            scale=1.0,
            shift_m=0.0,
            method="identity_insufficient_anchors",
            fit_anchor_count=0,
            inlier_count=0,
            inlier_ratio=0.0,
            median_scale_only=1.0,
            fallback_used=True,
        )

    med_scale = float(np.median(yg / xp))
    med_scale_clamped = float(np.clip(med_scale, scale_min, scale_max))

    if n < int(min_fit_anchors):
        inliers = np.abs(med_scale_clamped * xp - yg) / yg <= float(ransac_rel_thresh)
        cnt = int(np.count_nonzero(inliers))
        return AlignmentResult(
            scale=med_scale_clamped,
            shift_m=0.0,
            method="median_scale_fallback",
            fit_anchor_count=n,
            inlier_count=cnt,
            inlier_ratio=float(cnt) / float(n),
            median_scale_only=med_scale,
            fallback_used=True,
        )

    rng = np.random.default_rng(int(seed))
    best_inliers: np.ndarray | None = None
    best_count = -1

    # Seed candidate 0: pure median scale (a = med_scale, b = 0)
    cand_inl = np.abs(med_scale_clamped * xp - yg) / yg <= float(ransac_rel_thresh)
    best_count = int(np.count_nonzero(cand_inl))
    best_inliers = cand_inl

    for _ in range(int(ransac_iterations)):
        idx = rng.choice(n, size=2, replace=False)
        x0, x1 = xp[idx[0]], xp[idx[1]]
        if abs(x1 - x0) < 0.5:
            continue
        a = (yg[idx[1]] - yg[idx[0]]) / (x1 - x0)
        b = yg[idx[0]] - a * x0
        if not (scale_min <= a <= scale_max and abs(b) <= shift_abs_max_m):
            continue
        rel_err = np.abs((a * xp + b) - yg) / yg
        inl = rel_err <= float(ransac_rel_thresh)
        cnt = int(np.count_nonzero(inl))
        if cnt > best_count:
            best_count = cnt
            best_inliers = inl

    if best_inliers is None or best_count < max(10, int(0.25 * n)):
        inl = np.abs(med_scale_clamped * xp - yg) / yg <= float(ransac_rel_thresh)
        cnt = int(np.count_nonzero(inl))
        return AlignmentResult(
            scale=med_scale_clamped,
            shift_m=0.0,
            method="median_scale_fallback",
            fit_anchor_count=n,
            inlier_count=cnt,
            inlier_ratio=float(cnt) / float(n),
            median_scale_only=med_scale,
            fallback_used=True,
        )

    # Huber-IRLS refinement on RANSAC inliers minimizing relative residuals
    xi = xp[best_inliers]
    yi = yg[best_inliers]
    A_mat = np.column_stack([xi, np.ones_like(xi)])
    # Initial relative-weighted least squares (weight ~ 1/y^2)
    base_w = 1.0 / np.maximum(yi * yi, 1.0)
    w = base_w.copy()
    a_est, b_est = med_scale_clamped, 0.0
    delta = 0.10  # Huber threshold in relative error

    for _ in range(8):
        sw = np.sqrt(w)
        Aw = A_mat * sw[:, None]
        yw = yi * sw
        sol, _, _, _ = np.linalg.lstsq(Aw, yw, rcond=None)
        a_est, b_est = float(sol[0]), float(sol[1])
        rel_r = np.abs((a_est * xi + b_est) - yi) / yi
        huber_w = np.where(rel_r <= delta, 1.0, delta / np.maximum(rel_r, 1e-6))
        w = base_w * huber_w

    if not (np.isfinite(a_est) and np.isfinite(b_est) and scale_min <= a_est <= scale_max and abs(b_est) <= shift_abs_max_m):
        inl = np.abs(med_scale_clamped * xp - yg) / yg <= float(ransac_rel_thresh)
        cnt = int(np.count_nonzero(inl))
        return AlignmentResult(
            scale=med_scale_clamped,
            shift_m=0.0,
            method="median_scale_fallback",
            fit_anchor_count=n,
            inlier_count=cnt,
            inlier_ratio=float(cnt) / float(n),
            median_scale_only=med_scale,
            fallback_used=True,
        )

    final_inl = np.abs((a_est * xp + b_est) - yg) / yg <= float(ransac_rel_thresh)
    final_cnt = int(np.count_nonzero(final_inl))
    return AlignmentResult(
        scale=a_est,
        shift_m=b_est,
        method="ransac_huber_affine",
        fit_anchor_count=n,
        inlier_count=final_cnt,
        inlier_ratio=float(final_cnt) / float(n),
        median_scale_only=med_scale,
        fallback_used=False,
    )


def compute_depth_error_metrics(
    z_pred: np.ndarray,
    z_gt: np.ndarray,
) -> dict[str, float | int | None]:
    """Compute AbsRel, MAE (m), RMSE (m), delta1 (<1.25), and median ratio on valid pairs."""
    p = np.asarray(z_pred, dtype=np.float64)
    g = np.asarray(z_gt, dtype=np.float64)
    valid = np.isfinite(p) & np.isfinite(g) & (p > 0.1) & (g > 0.1)
    p = p[valid]
    g = g[valid]
    n = int(p.size)
    if n == 0:
        return {
            "count": 0,
            "abs_rel": None,
            "mae_m": None,
            "rmse_m": None,
            "delta1": None,
            "median_pred_over_gt": None,
        }

    abs_err = np.abs(p - g)
    abs_rel = float(np.mean(abs_err / g))
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean((p - g) ** 2)))
    ratio = np.maximum(p / g, g / p)
    delta1 = float(np.mean(ratio < 1.25))
    med_ratio = float(np.median(p / g))
    return {
        "count": n,
        "abs_rel": round(abs_rel, 5),
        "mae_m": round(mae, 4),
        "rmse_m": round(rmse, 4),
        "delta1": round(delta1, 5),
        "median_pred_over_gt": round(med_ratio, 4),
    }


ADJACENT_CAMERA_PAIRS: tuple[tuple[str, str], ...] = (
    ("CAM_FRONT", "CAM_FRONT_LEFT"),
    ("CAM_FRONT", "CAM_FRONT_RIGHT"),
    ("CAM_BACK", "CAM_BACK_LEFT"),
    ("CAM_BACK", "CAM_BACK_RIGHT"),
    ("CAM_FRONT_LEFT", "CAM_BACK_LEFT"),
    ("CAM_FRONT_RIGHT", "CAM_BACK_RIGHT"),
)


def compute_multicam_depth_consistency(
    depth_maps_by_cam: dict[str, np.ndarray],
    valid_interior_by_cam: dict[str, np.ndarray],
    K_work_by_cam: dict[str, np.ndarray],
    cam_samples: dict[str, SensorSampleData | None],
    stride_px: int = 2,
    max_depth_m: float = 60.0,
    consistent_rel_thresh: float = 0.10,
) -> dict[str, Any]:
    """
    Evaluate cross-camera geometric depth consistency across overlapping adjacent camera pairs.
    Unprojects valid interior pixels of camera A to Global (using A's exact motion-compensated pose),
    reprojects into camera B (using B's exact pose), and compares optical-axis Z-depth z_A_in_B
    against camera B's depth map Z_B(u_B, v_B).
    """
    per_pair: dict[str, Any] = {}
    all_abs_diff: list[np.ndarray] = []
    all_rel_diff: list[np.ndarray] = []

    stride = max(int(stride_px), 1)
    for cam_a, cam_b in ADJACENT_CAMERA_PAIRS:
        pair_key = f"{cam_a}_to_{cam_b}"
        sd_a = cam_samples.get(cam_a)
        sd_b = cam_samples.get(cam_b)
        if (
            sd_a is None
            or sd_b is None
            or cam_a not in depth_maps_by_cam
            or cam_b not in depth_maps_by_cam
        ):
            per_pair[pair_key] = {"overlap_pixels": 0, "status": "unavailable"}
            continue

        z_a = depth_maps_by_cam[cam_a]
        z_b = depth_maps_by_cam[cam_b]
        v_a = valid_interior_by_cam[cam_a] & (z_a <= max_depth_m)
        v_b = valid_interior_by_cam[cam_b] & (z_b <= max_depth_m)
        K_a = K_work_by_cam[cam_a]
        K_b = K_work_by_cam[cam_b]
        H, W = z_a.shape

        ys, xs = np.nonzero(v_a[::stride, ::stride])
        if ys.size == 0:
            per_pair[pair_key] = {"overlap_pixels": 0, "status": "no_valid_src"}
            continue
        ys = ys * stride
        xs = xs * stride
        za_pts = z_a[ys, xs].astype(np.float64)
        u_a = xs.astype(np.float64) + 0.5
        v_a_coord = ys.astype(np.float64) + 0.5

        # Unproject camera A pixel centers using optical-axis Z-depth
        xa_c = (u_a - K_a[0, 2]) * za_pts / K_a[0, 0]
        ya_c = (v_a_coord - K_a[1, 2]) * za_pts / K_a[1, 1]
        pts_a = np.column_stack([xa_c, ya_c, za_pts])

        T_b_from_a = invert_se3(sd_b.T_global_from_sensor) @ sd_a.T_global_from_sensor
        pts_b = pts_a @ T_b_from_a[:3, :3].T + T_b_from_a[:3, 3]
        zb_proj = pts_b[:, 2]
        ok_z = (zb_proj > 0.5) & (zb_proj <= max_depth_m)
        if not np.any(ok_z):
            per_pair[pair_key] = {"overlap_pixels": 0, "status": "no_overlap"}
            continue

        pts_b = pts_b[ok_z]
        zb_proj = zb_proj[ok_z]
        u_b = pts_b[:, 0] * K_b[0, 0] / zb_proj + K_b[0, 2]
        v_b_coord = pts_b[:, 1] * K_b[1, 1] / zb_proj + K_b[1, 2]
        ub_i = np.floor(u_b).astype(np.int32)
        vb_i = np.floor(v_b_coord).astype(np.int32)
        inb = (ub_i >= 0) & (ub_i < W) & (vb_i >= 0) & (vb_i < H)
        if not np.any(inb):
            per_pair[pair_key] = {"overlap_pixels": 0, "status": "no_overlap"}
            continue

        ub_i, vb_i, zb_proj = ub_i[inb], vb_i[inb], zb_proj[inb]
        target_valid = v_b[vb_i, ub_i]
        if not np.any(target_valid):
            per_pair[pair_key] = {"overlap_pixels": 0, "status": "no_valid_overlap"}
            continue

        zb_proj = zb_proj[target_valid]
        zb_meas = z_b[vb_i[target_valid], ub_i[target_valid]].astype(np.float64)

        abs_diff = np.abs(zb_proj - zb_meas)
        rel_diff = abs_diff / np.maximum(0.5 * (zb_proj + zb_meas), 0.1)
        all_abs_diff.append(abs_diff)
        all_rel_diff.append(rel_diff)

        per_pair[pair_key] = {
            "overlap_pixels": int(abs_diff.size),
            "median_abs_diff_m": round(float(np.median(abs_diff)), 4),
            "mean_abs_diff_m": round(float(np.mean(abs_diff)), 4),
            "abs_rel_diff": round(float(np.mean(rel_diff)), 5),
            "pct_within_10pct": round(100.0 * float(np.mean(rel_diff <= consistent_rel_thresh)), 2),
        }

    if all_abs_diff:
        cat_abs = np.concatenate(all_abs_diff)
        cat_rel = np.concatenate(all_rel_diff)
        overall = {
            "total_overlap_pixels": int(cat_abs.size),
            "median_abs_diff_m": round(float(np.median(cat_abs)), 4),
            "mean_abs_diff_m": round(float(np.mean(cat_abs)), 4),
            "abs_rel_diff": round(float(np.mean(cat_rel)), 5),
            "pct_within_10pct": round(100.0 * float(np.mean(cat_rel <= consistent_rel_thresh)), 2),
        }
    else:
        overall = {
            "total_overlap_pixels": 0,
            "median_abs_diff_m": None,
            "mean_abs_diff_m": None,
            "abs_rel_diff": None,
            "pct_within_10pct": None,
        }

    return {"overall": overall, "per_pair": per_pair}