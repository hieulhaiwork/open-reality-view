from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.geometry.transforms import invert_se3, make_se3


@dataclass(frozen=True)
class GroundPlaneEstimate:
    """Single-frame raw RANSAC + SVD local road plane estimate in Ego frame (n . p + d = 0)."""

    normal: np.ndarray       # (3,) unit normal with normal[2] > 0
    d: float                 # plane offset: normal . p + d = 0
    z_ground_ego_m: float    # plane height z at ego (x=0, y=0)
    tilt_deg: float          # angle between normal and Ego +Z
    roi_points: int
    inlier_count: int
    inlier_ratio: float
    rmse_m: float
    raw_confident: bool
    raw_reason: str


@dataclass(frozen=True)
class GroundPlaneState:
    """Output state after causal filtering (or offline reference aggregation)."""

    timestamp_us: int
    mode: str                # "causal_running_median" | "offline_scene_median"
    is_causal: bool
    available: bool
    source: str              # "causal_running_median" | "held_last_reliable" | "initial_prior" | "unavailable" | "offline_scene_median"
    accepted_current: bool
    reject_reason: str
    normal: np.ndarray       # (3,) unit normal (n[2] > 0)
    d: float                 # plane offset
    z_ground_ego_m: float    # z at ego (0, 0)
    tilt_deg: float
    history_size: int
    raw_estimate: GroundPlaneEstimate
    staleness_frames: int = 0
    staleness_s: float = 0.0


def estimate_local_ground_plane(
    points_ego: np.ndarray,
    gp_cfg: dict[str, Any],
    rng: np.random.Generator,
) -> GroundPlaneEstimate:
    """
    Estimate local road plane in Ego frame (FLU: +X fwd, +Y left, +Z up) from LiDAR points
    using deterministic RANSAC + SVD least-squares refit on inliers.
    Does NOT assume Ego origin z == 0 lies on the road surface.
    """
    x, y, z = points_ego[:, 0], points_ego[:, 1], points_ego[:, 2]
    in_roi = (
        (x >= gp_cfg["roi_x_min"])
        & (x <= gp_cfg["roi_x_max"])
        & (y >= gp_cfg["roi_y_min"])
        & (y <= gp_cfg["roi_y_max"])
        & (z >= gp_cfg["roi_z_min"])
        & (z <= gp_cfg["roi_z_max"])
    )
    in_ego_box = (
        (x >= gp_cfg["ego_exclude_x_min"])
        & (x <= gp_cfg["ego_exclude_x_max"])
        & (y >= gp_cfg["ego_exclude_y_min"])
        & (y <= gp_cfg["ego_exclude_y_max"])
    )
    pts = points_ego[in_roi & (~in_ego_box)]
    n_roi = int(pts.shape[0])

    if n_roi < 50:
        return GroundPlaneEstimate(
            normal=np.array([0.0, 0.0, 1.0], dtype=np.float64),
            d=0.0,
            z_ground_ego_m=float("nan"),
            tilt_deg=float("nan"),
            roi_points=n_roi,
            inlier_count=0,
            inlier_ratio=0.0,
            rmse_m=float("nan"),
            raw_confident=False,
            raw_reason=f"too_few_roi_points({n_roi})",
        )

    dist_thresh = float(gp_cfg["distance_threshold_m"])
    min_nz = float(np.cos(np.radians(gp_cfg["max_candidate_tilt_deg"])))
    n_iters = int(gp_cfg["ransac_iterations"])

    best_inliers: np.ndarray | None = None
    best_count = -1

    for _ in range(n_iters):
        idx = rng.choice(n_roi, size=3, replace=False)
        p0, p1, p2 = pts[idx[0]], pts[idx[1]], pts[idx[2]]
        n = np.cross(p1 - p0, p2 - p0)
        norm_n = float(np.linalg.norm(n))
        if norm_n < 1e-6:
            continue
        n /= norm_n
        if n[2] < 0.0:
            n = -n
        if n[2] < min_nz:
            continue

        d = -float(np.dot(n, p0))
        dists = np.abs(pts @ n + d)
        inliers = dists <= dist_thresh
        count = int(np.count_nonzero(inliers))
        if count > best_count:
            best_count = count
            best_inliers = inliers

    if best_inliers is None or best_count < 20:
        return GroundPlaneEstimate(
            normal=np.array([0.0, 0.0, 1.0], dtype=np.float64),
            d=0.0,
            z_ground_ego_m=float("nan"),
            tilt_deg=float("nan"),
            roi_points=n_roi,
            inlier_count=max(best_count, 0),
            inlier_ratio=float(max(best_count, 0)) / float(n_roi),
            rmse_m=float("nan"),
            raw_confident=False,
            raw_reason="ransac_failed",
        )

    inlier_pts = pts[best_inliers]
    centroid = np.mean(inlier_pts, axis=0)
    _, _, vt = np.linalg.svd(inlier_pts - centroid, full_matrices=False)
    normal = vt[-1]
    normal /= float(np.linalg.norm(normal))
    if normal[2] < 0.0:
        normal = -normal
    d_refit = -float(np.dot(normal, centroid))

    all_dists = np.abs(pts @ normal + d_refit)
    final_inliers = all_dists <= dist_thresh
    final_count = int(np.count_nonzero(final_inliers))
    inlier_ratio = float(final_count) / float(n_roi)
    rmse = (
        float(np.sqrt(np.mean(all_dists[final_inliers] ** 2)))
        if final_count > 0
        else float("nan")
    )
    tilt_deg = float(np.degrees(np.arccos(np.clip(normal[2], -1.0, 1.0))))
    z_ground_ego = float(-d_refit / normal[2])

    reasons: list[str] = []
    if final_count < int(gp_cfg["min_inliers"]):
        reasons.append(f"low_inliers({final_count})")
    if inlier_ratio < float(gp_cfg["min_inlier_ratio"]):
        reasons.append(f"low_inlier_ratio({inlier_ratio:.2f})")
    if not np.isfinite(rmse) or rmse > float(gp_cfg["max_rmse_m"]):
        reasons.append(f"high_rmse({rmse:.4f}m)")
    if tilt_deg > float(gp_cfg["max_valid_tilt_deg"]):
        reasons.append(f"high_tilt({tilt_deg:.2f}deg)")

    raw_confident = len(reasons) == 0
    return GroundPlaneEstimate(
        normal=normal,
        d=d_refit,
        z_ground_ego_m=z_ground_ego,
        tilt_deg=tilt_deg,
        roi_points=n_roi,
        inlier_count=final_count,
        inlier_ratio=inlier_ratio,
        rmse_m=rmse,
        raw_confident=raw_confident,
        raw_reason="ok" if raw_confident else ";".join(reasons),
    )


class CausalGroundPlaneTracker:
    """
    Strictly causal local road plane tracker (mode = 'causal_running_median').
    Uses ONLY reliable observations with timestamp <= current timestamp.
    Supports bounded causal window and explicit staleness logging.
    """

    def __init__(self, gp_cfg: dict[str, Any]) -> None:
        self.max_z_jump_m = float(gp_cfg.get("max_z_jump_m", 0.08))
        self.max_normal_jump_deg = float(gp_cfg.get("max_normal_jump_deg", 3.0))
        win = gp_cfg.get("causal_window_size", None)
        self.window_size: int | None = int(win) if win is not None else None

        prior_z = gp_cfg.get("initial_prior_z_ego_m", 0.0)
        self.initial_prior_z_ego_m: float | None = float(prior_z) if prior_z is not None else None

        self._z_history: deque[float] = deque(maxlen=self.window_size)
        self._normal_history: deque[np.ndarray] = deque(maxlen=self.window_size)
        self._last_timestamp_us: int | None = None
        self._last_accepted_ts_us: int | None = None
        self._frames_since_accepted: int = 0

    def _current_running_plane(self) -> tuple[np.ndarray, float, float, float]:
        z_med = float(np.median(np.asarray(self._z_history, dtype=np.float64)))
        n_stack = np.stack(list(self._normal_history), axis=0)
        n_med = np.median(n_stack, axis=0)
        n_norm = float(np.linalg.norm(n_med))
        if n_norm < 1e-9:
            n_med = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        else:
            n_med = n_med / n_norm
        if n_med[2] < 0.0:
            n_med = -n_med
        d_med = float(-n_med[2] * z_med)
        tilt_deg = float(np.degrees(np.arccos(np.clip(n_med[2], -1.0, 1.0))))
        return n_med, d_med, z_med, tilt_deg

    def update(self, timestamp_us: int, raw: GroundPlaneEstimate) -> GroundPlaneState:
        if self._last_timestamp_us is not None and timestamp_us < self._last_timestamp_us:
            raise ValueError(
                f"CausalGroundPlaneTracker received out-of-order timestamp: "
                f"{timestamp_us} < {self._last_timestamp_us}"
            )
        self._last_timestamp_us = int(timestamp_us)

        reject_reasons: list[str] = []
        if not raw.raw_confident:
            reject_reasons.append(raw.raw_reason)
        if not np.isfinite(raw.z_ground_ego_m):
            reject_reasons.append("non_finite_z")

        if len(self._z_history) > 0 and np.isfinite(raw.z_ground_ego_m):
            ref_n, _, ref_z, _ = self._current_running_plane()
            dz = abs(raw.z_ground_ego_m - ref_z)
            if dz > self.max_z_jump_m:
                reject_reasons.append(f"temporal_z_jump({dz:.3f}m>{self.max_z_jump_m:.3f}m)")
            cos_ang = float(np.clip(np.dot(raw.normal, ref_n), -1.0, 1.0))
            ang_deg = float(np.degrees(np.arccos(cos_ang)))
            if ang_deg > self.max_normal_jump_deg:
                reject_reasons.append(
                    f"temporal_normal_jump({ang_deg:.2f}deg>{self.max_normal_jump_deg:.2f}deg)"
                )

        accepted = len(reject_reasons) == 0
        if accepted:
            self._z_history.append(float(raw.z_ground_ego_m))
            self._normal_history.append(raw.normal.copy())
            self._last_accepted_ts_us = int(timestamp_us)
            self._frames_since_accepted = 0
            n_out, d_out, z_out, tilt_out = self._current_running_plane()
            return GroundPlaneState(
                timestamp_us=int(timestamp_us),
                mode="causal_running_median",
                is_causal=True,
                available=True,
                source="causal_running_median",
                accepted_current=True,
                reject_reason="ok",
                normal=n_out,
                d=d_out,
                z_ground_ego_m=z_out,
                tilt_deg=tilt_out,
                history_size=len(self._z_history),
                raw_estimate=raw,
                staleness_frames=0,
                staleness_s=0.0,
            )

        self._frames_since_accepted += 1
        stale_s = (
            float(timestamp_us - self._last_accepted_ts_us) / 1e6
            if self._last_accepted_ts_us is not None
            else float("nan")
        )
        reason_str = ";".join(reject_reasons)
        if len(self._z_history) > 0:
            n_out, d_out, z_out, tilt_out = self._current_running_plane()
            return GroundPlaneState(
                timestamp_us=int(timestamp_us),
                mode="causal_running_median",
                is_causal=True,
                available=True,
                source="held_last_reliable",
                accepted_current=False,
                reject_reason=reason_str,
                normal=n_out,
                d=d_out,
                z_ground_ego_m=z_out,
                tilt_deg=tilt_out,
                history_size=len(self._z_history),
                raw_estimate=raw,
                staleness_frames=self._frames_since_accepted,
                staleness_s=stale_s,
            )

        if self.initial_prior_z_ego_m is not None:
            n_prior = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            z_prior = self.initial_prior_z_ego_m
            return GroundPlaneState(
                timestamp_us=int(timestamp_us),
                mode="causal_running_median",
                is_causal=True,
                available=True,
                source="initial_prior",
                accepted_current=False,
                reject_reason=reason_str,
                normal=n_prior,
                d=-z_prior,
                z_ground_ego_m=z_prior,
                tilt_deg=0.0,
                history_size=0,
                raw_estimate=raw,
                staleness_frames=self._frames_since_accepted,
                staleness_s=0.0,
            )

        return GroundPlaneState(
            timestamp_us=int(timestamp_us),
            mode="causal_running_median",
            is_causal=True,
            available=False,
            source="unavailable",
            accepted_current=False,
            reject_reason=reason_str,
            normal=np.array([0.0, 0.0, 1.0], dtype=np.float64),
            d=float("nan"),
            z_ground_ego_m=float("nan"),
            tilt_deg=float("nan"),
            history_size=0,
            raw_estimate=raw,
            staleness_frames=self._frames_since_accepted,
            staleness_s=float("nan"),
        )


def compute_offline_scene_median(
    raw_estimates: list[GroundPlaneEstimate],
) -> dict[str, Any]:
    """
    OFFLINE AUDIT/REFERENCE ONLY (uses full scene including future frames).
    Must NEVER be used inside causal online benchmarks.
    """
    confident = [g for g in raw_estimates if g.raw_confident and np.isfinite(g.z_ground_ego_m)]
    used = confident if confident else [g for g in raw_estimates if np.isfinite(g.z_ground_ego_m)]
    if not used:
        return {
            "is_causal": False,
            "available": False,
            "z_ground_ego_median_m": float("nan"),
            "normal_median": [0.0, 0.0, 1.0],
            "d_median": float("nan"),
            "confident_count": 0,
            "total_count": len(raw_estimates),
        }

    z_arr = np.asarray([g.z_ground_ego_m for g in used], dtype=np.float64)
    n_arr = np.stack([g.normal for g in used], axis=0)
    z_med = float(np.median(z_arr))
    n_med = np.median(n_arr, axis=0)
    n_med /= float(np.linalg.norm(n_med))
    if n_med[2] < 0.0:
        n_med = -n_med
    d_med = float(-n_med[2] * z_med)

    return {
        "is_causal": False,
        "available": True,
        "z_ground_ego_median_m": z_med,
        "z_ground_ego_std_m": float(np.std(z_arr)),
        "normal_median": n_med.tolist(),
        "d_median": d_med,
        "confident_count": len(confident),
        "total_count": len(raw_estimates),
    }


def build_ground_aligned_frame(normal_ego: np.ndarray, d_ego: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Build an orthonormal right-handed ground-aligned frame inside Ego coordinates:
      - Origin lies on the ground plane at Ego (x=0, y=0, z=-d/n_z)
      - +Z_ground = normal_ego (pointing up)
      - +X_ground = Ego +X projected onto ground plane (pointing forward)
      - +Y_ground = +Z_ground x +X_ground (pointing left)
    Returns (T_ego_from_ground, T_ground_from_ego).
    """
    n = np.asarray(normal_ego, dtype=np.float64).reshape(3)
    n = n / float(np.linalg.norm(n))
    if n[2] < 0.0:
        n = -n
        d_ego = -d_ego
    if n[2] < 1e-6:
        raise ValueError(f"Degenerate near-vertical ground plane normal: {n}")

    z_origin = float(-d_ego / n[2])
    origin_ego = np.array([0.0, 0.0, z_origin], dtype=np.float64)

    x_axis = np.array([1.0, 0.0, 0.0], dtype=np.float64) - n[0] * n
    x_axis /= float(np.linalg.norm(x_axis))
    y_axis = np.cross(n, x_axis)
    y_axis /= float(np.linalg.norm(y_axis))

    R_ego_from_ground = np.column_stack([x_axis, y_axis, n])
    T_ego_from_ground = make_se3(R_ego_from_ground, origin_ego)
    T_ground_from_ego = invert_se3(T_ego_from_ground)
    return T_ego_from_ground, T_ground_from_ego