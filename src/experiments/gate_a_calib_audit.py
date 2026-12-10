from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from src.datasets.nuscenes_loader import (
    AUDIT_CHANNELS,
    CAMERA_CHANNELS,
    LIDAR_CHANNEL,
    KeyframeSample,
    NuScenesRawLoader,
)
from src.geometry.transforms import (
    invert_se3,
    rotation_angle_deg,
    se3_roundtrip_error,
    transform_points,
    validate_se3,
    yaw_deg_from_rotmat,
)
from src.geometry.virtual_camera import (
    build_chase_camera_ego_pose,
    build_intrinsics_from_hfov,
    compute_chase_camera_trajectory,
    fov_from_intrinsics,
    project_points_opencv,
)


@dataclass(frozen=True)
class GroundPlaneEstimate:
    normal: np.ndarray          # (3,) unit normal oriented with normal[2] > 0
    d: float                    # plane equation: normal . x + d = 0
    z_ground_ego_m: float       # z height of plane at ego (x=0, y=0)
    tilt_deg: float             # angle between normal and Ego +Z
    roi_points: int
    inlier_count: int
    inlier_ratio: float
    rmse_m: float
    confident: bool
    reason: str


def _to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def estimate_local_ground_plane(
    points_ego: np.ndarray,
    gp_cfg: dict[str, Any],
    rng: np.random.Generator,
) -> GroundPlaneEstimate:
    """
    Estimate local road plane in Ego frame (FLU: +X fwd, +Y left, +Z up) from LiDAR points
    using deterministic RANSAC + SVD least-squares refit on inliers.
    Does NOT assume ego origin z == 0 is the road surface.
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
            confident=False,
            reason=f"too_few_roi_points({n_roi})",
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
            confident=False,
            reason="ransac_failed",
        )

    # Least-squares plane refit via SVD on best inliers
    inlier_pts = pts[best_inliers]
    centroid = np.mean(inlier_pts, axis=0)
    _, _, vt = np.linalg.svd(inlier_pts - centroid, full_matrices=False)
    normal = vt[-1]
    normal /= float(np.linalg.norm(normal))
    if normal[2] < 0.0:
        normal = -normal
    d_refit = -float(np.dot(normal, centroid))

    # Recompute final inliers after SVD refit
    all_dists = np.abs(pts @ normal + d_refit)
    final_inliers = all_dists <= dist_thresh
    final_count = int(np.count_nonzero(final_inliers))
    inlier_ratio = float(final_count) / float(n_roi)
    rmse = float(np.sqrt(np.mean(all_dists[final_inliers] ** 2))) if final_count > 0 else float("nan")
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

    confident = len(reasons) == 0
    return GroundPlaneEstimate(
        normal=normal,
        d=d_refit,
        z_ground_ego_m=z_ground_ego,
        tilt_deg=tilt_deg,
        roi_points=n_roi,
        inlier_count=final_count,
        inlier_ratio=inlier_ratio,
        rmse_m=rmse,
        confident=confident,
        reason="ok" if confident else ";".join(reasons),
    )


def audit_legacy_lidar_poses(
    legacy_dir: Path | None,
    raw_lidar_global_seq: np.ndarray,
    lidar_height_above_ground_m: float,
    legacy_chase_up_dist_m: float = 3.8,
) -> dict[str, Any]:
    """
    Optional comparison against DriveStudio's preprocessed lidar_pose/*.txt directory.
    Never creates a hard dependency on the legacy repository.
    """
    if legacy_dir is None:
        return {"enabled": False, "status": "not_provided"}

    legacy_dir = Path(legacy_dir).expanduser().resolve()
    if not legacy_dir.exists():
        return {
            "enabled": False,
            "status": f"path_not_found: {legacy_dir}",
        }

    files = sorted(legacy_dir.glob("*.txt"))
    if not files:
        return {
            "enabled": False,
            "status": f"no_txt_files_in: {legacy_dir}",
        }

    mats = np.stack([np.loadtxt(p, dtype=np.float64).reshape(4, 4) for p in files], axis=0)
    se3_checks = [validate_se3(m, atol=1e-4) for m in mats]
    valid_count = sum(1 for c in se3_checks if c["is_valid"])

    legacy_xyz = mats[:, :3, 3]
    legacy_arc_m = float(np.sum(np.linalg.norm(np.diff(legacy_xyz, axis=0), axis=1))) if len(mats) > 1 else 0.0

    raw_xyz = raw_lidar_global_seq[:, :3, 3]
    raw_arc_m = float(np.sum(np.linalg.norm(np.diff(raw_xyz, axis=0), axis=1))) if len(raw_xyz) > 1 else 0.0

    return {
        "enabled": True,
        "status": "compared",
        "legacy_dir": str(legacy_dir),
        "legacy_pose_count": int(len(mats)),
        "raw_keyframe_count": int(len(raw_xyz)),
        "legacy_se3_valid_count": int(valid_count),
        "legacy_trajectory_arc_length_m": round(legacy_arc_m, 3),
        "raw_lidar_trajectory_arc_length_m": round(raw_arc_m, 3),
        "arc_length_diff_m": round(abs(legacy_arc_m - raw_arc_m), 3),
        "legacy_first_pose_translation": legacy_xyz[0].tolist(),
        "raw_first_lidar_translation": raw_xyz[0].tolist(),
        "implied_legacy_chase_height_above_ground_m": round(
            float(lidar_height_above_ground_m + legacy_chase_up_dist_m), 3
        ),
        "note": (
            "DriveStudio lidar_pose is centered at LIDAR_TOP (not ground); adding up_dist=+3.8m "
            "directly on top of lidar_pose places the chase camera ~5.6m above the road surface."
        ),
    }


def plot_trajectory(
    out_path: Path,
    scene_name: str,
    ego_xyz: np.ndarray,
    ego_yaws_deg: np.ndarray,
    timestamps_s: np.ndarray,
    speeds_mps: np.ndarray,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=150)

    # Panel 1: Top-down XY global trajectory (shifted by start for readable meters)
    rel_xy = ego_xyz[:, :2] - ego_xyz[0, :2]
    ax = axes[0]
    ax.plot(rel_xy[:, 0], rel_xy[:, 1], "-o", markersize=3, linewidth=1.6, color="#1f77b4", label="Ego path")
    ax.scatter(rel_xy[0, 0], rel_xy[0, 1], color="#2ca02c", s=70, zorder=5, label="Start (f0)")
    ax.scatter(rel_xy[-1, 0], rel_xy[-1, 1], color="#d62728", s=70, zorder=5, label=f"End (f{len(ego_xyz)-1})")

    step = max(1, len(rel_xy) // 10)
    yaw_rad = np.radians(ego_yaws_deg[::step])
    ax.quiver(
        rel_xy[::step, 0],
        rel_xy[::step, 1],
        np.cos(yaw_rad),
        np.sin(yaw_rad),
        color="#ff7f0e",
        scale=15,
        width=0.005,
        label="Ego +X heading",
    )
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_title(f"{scene_name}: Ego XY Trajectory (rel. to start)")
    ax.set_xlabel("Global dX (m)")
    ax.set_ylabel("Global dY (m)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 2: Ego Z elevation over time
    ax = axes[1]
    ax.plot(timestamps_s, ego_xyz[:, 2], "-o", markersize=3, color="#9467bd")
    ax.set_title("Global Ego Z Elevation")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Global Z (m)")
    ax.grid(True, alpha=0.3)

    # Panel 3: Speed profile
    ax = axes[2]
    ax.plot(timestamps_s, speeds_mps, "-o", markersize=3, color="#17becf")
    ax.set_title("Ego Horizontal Speed")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Speed (m/s)")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_sensor_layout(
    out_path: Path,
    scene_name: str,
    calib_by_channel: dict[str, Any],
    z_ground_ego_m: float,
    chase_poses_ego: dict[float, np.ndarray],
    lookahead_dist_m: float,
    target_height_above_ground_m: float,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=150)

    # Panel 1: Top-down (X-Y) in Ego frame
    ax = axes[0]
    # Approximate sedan footprint around Ego origin (nuScenes Renault Zoe ~4.08m x 1.73m)
    ego_x = [-0.9, 3.2, 3.2, -0.9, -0.9]
    ego_y = [-0.88, -0.88, 0.88, 0.88, -0.88]
    ax.plot(ego_x, ego_y, "-", color="#444444", linewidth=2.0, label="Approx Ego body")
    ax.scatter([0.0], [0.0], color="black", marker="+", s=90, label="Ego origin (0,0)")

    # LIDAR_TOP
    T_lidar = calib_by_channel[LIDAR_CHANNEL].T_ego_from_sensor
    ax.scatter(T_lidar[0, 3], T_lidar[1, 3], color="#d62728", marker="^", s=90, label="LIDAR_TOP")

    # 6 Cameras + optical axes (+Z_cam)
    cam_colors = plt.cm.tab10(np.linspace(0, 0.7, len(CAMERA_CHANNELS)))
    for color, ch in zip(cam_colors, CAMERA_CHANNELS):
        T_cam = calib_by_channel[ch].T_ego_from_sensor
        pos = T_cam[:3, 3]
        fwd = T_cam[:3, 2] * 2.2
        ax.scatter(pos[0], pos[1], color=color, s=55)
        ax.arrow(pos[0], pos[1], fwd[0], fwd[1], head_width=0.18, color=color, length_includes_head=True)
        ax.text(pos[0] + fwd[0] * 0.55, pos[1] + fwd[1] * 0.55, ch.replace("CAM_", ""), fontsize=7.5, color=color)

    # Chase cameras (top-down overlap at same XY)
    first_h = sorted(chase_poses_ego.keys())[0]
    p_chase = chase_poses_ego[first_h][:3, 3]
    ax.scatter(p_chase[0], p_chase[1], color="#2ca02c", marker="s", s=85, label="Chase-cam XY")
    ax.plot([p_chase[0], lookahead_dist_m], [p_chase[1], 0.0], "--", color="#2ca02c", alpha=0.7, label="Chase look-at")

    ax.set_aspect("equal", adjustable="datalim")
    ax.set_title(f"{scene_name}: Sensor Layout Top-Down (Ego FLU)")
    ax.set_xlabel("Ego +X Forward (m)")
    ax.set_ylabel("Ego +Y Left (m)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")

    # Panel 2: Side view (X-Z) in Ego frame
    ax = axes[1]
    ax.axhline(z_ground_ego_m, color="#8c564b", linewidth=2.2, linestyle="-", label=f"Est. road plane (z={z_ground_ego_m:+.3f}m)")
    ax.axhline(0.0, color="#999999", linewidth=1.0, linestyle=":", label="Ego Z = 0.0m")
    ax.scatter([0.0], [0.0], color="black", marker="+", s=90)

    ax.scatter(T_lidar[0, 3], T_lidar[2, 3], color="#d62728", marker="^", s=90, label=f"LIDAR_TOP (z={T_lidar[2,3]:.2f}m)")
    for ch in CAMERA_CHANNELS:
        T_cam = calib_by_channel[ch].T_ego_from_sensor
        ax.scatter(T_cam[0, 3], T_cam[2, 3], color="#1f77b4", s=45)
    ax.scatter([], [], color="#1f77b4", s=45, label="6 nuScenes Cameras")

    target_z = z_ground_ego_m + target_height_above_ground_m
    chase_colors = ["#2ca02c", "#ff7f0e", "#9467bd"]
    for color, h in zip(chase_colors, sorted(chase_poses_ego.keys())):
        pos = chase_poses_ego[h][:3, 3]
        ax.scatter(pos[0], pos[2], color=color, marker="s", s=80, label=f"Chase h={h:.1f}m (z_ego={pos[2]:.2f}m)")
        ax.plot([pos[0], lookahead_dist_m], [pos[2], target_z], "--", color=color, alpha=0.8)

    # Show legacy ~5.6m reference line for visual contrast
    legacy_z = float(T_lidar[2, 3]) + 3.8
    ax.axhline(legacy_z, color="#d62728", linestyle="-.", alpha=0.55, label=f"Legacy lidar+3.8m (z_ego={legacy_z:.2f}m)")

    ax.scatter([lookahead_dist_m], [target_z], color="black", marker="x", s=70, label="Look-at target")
    ax.set_title(f"{scene_name}: Side Elevation Profile (Ego X-Z)")
    ax.set_xlabel("Ego +X Forward (m)")
    ax.set_ylabel("Ego +Z Up (m)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_height_audit(
    out_path: Path,
    scene_name: str,
    frame_indices: np.ndarray,
    z_ground_per_frame: np.ndarray,
    z_ground_median: float,
    confident_mask: np.ndarray,
    lidar_z_ego: float,
    rmse_per_frame: np.ndarray,
    inlier_ratio_per_frame: np.ndarray,
    heights_m: list[float],
) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(12, 9.5), dpi=150, sharex=True)

    # Panel 1: Ground plane height in Ego frame
    ax = axes[0]
    ax.plot(frame_indices, z_ground_per_frame, "-", color="#8c564b", alpha=0.65, label="Per-frame RANSAC z_ground (Ego)")
    ax.scatter(
        frame_indices[confident_mask],
        z_ground_per_frame[confident_mask],
        color="#2ca02c",
        s=24,
        label="Confident frame",
    )
    if np.any(~confident_mask):
        ax.scatter(
            frame_indices[~confident_mask],
            z_ground_per_frame[~confident_mask],
            color="#d62728",
            marker="x",
            s=40,
            label="Low-confidence frame",
        )
    ax.axhline(z_ground_median, color="#1f77b4", linestyle="--", linewidth=1.6, label=f"Robust median z_ground={z_ground_median:+.4f}m")
    ax.axhline(0.0, color="#888888", linestyle=":", label="Ego origin (z=0.0m)")
    ax.set_ylabel("z_ground in Ego (m)")
    ax.set_title(f"{scene_name}: Local Road Plane Estimation & Height Audit")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="best")

    # Panel 2: Resulting heights above estimated ground plane
    ax = axes[1]
    lidar_h_per_frame = lidar_z_ego - z_ground_per_frame
    ax.plot(frame_indices, lidar_h_per_frame, "-o", markersize=3, color="#d62728", label=f"LIDAR_TOP above ground (med={lidar_z_ego - z_ground_median:.2f}m)")
    for h in heights_m:
        ax.axhline(h, linestyle="--", linewidth=1.4, label=f"Target chase-cam height = {h:.1f}m")
    ax.axhline(
        (lidar_z_ego - z_ground_median) + 3.8,
        color="#d62728",
        linestyle="-.",
        alpha=0.5,
        label=f"Legacy lidar_pose + 3.8m ({(lidar_z_ego - z_ground_median) + 3.8:.2f}m)",
    )
    ax.set_ylabel("Height above road (m)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="best", ncol=2)

    # Panel 3: RANSAC RMSE & Inlier ratio
    ax = axes[2]
    ax.plot(frame_indices, rmse_per_frame * 100.0, "-o", markersize=3, color="#ff7f0e", label="Plane fit RMSE (cm)")
    ax.set_ylabel("RMSE (cm)", color="#ff7f0e")
    ax.set_xlabel("Keyframe Index")
    ax.grid(True, alpha=0.3)

    ax2 = ax.twinx()
    ax2.plot(frame_indices, inlier_ratio_per_frame * 100.0, "-s", markersize=3, color="#1f77b4", alpha=0.75, label="Inlier ratio (%)")
    ax2.set_ylabel("Inlier ratio (%)", color="#1f77b4")

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="best")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_gate_a(
    cfg: dict[str, Any],
    dataroot_override: str | None = None,
    scene_override: str | None = None,
    legacy_dir_override: str | None = None,
    out_dir_override: str | None = None,
) -> Path:
    ds_cfg = cfg["dataset"]
    gp_cfg = cfg["ground_plane"]
    cc_cfg = cfg["chase_camera"]
    au_cfg = cfg["audit"]

    dataroot = (
        dataroot_override
        or os.environ.get("ORV_NUSCENES_ROOT")
        or ds_cfg["dataroot"]
    )
    out_dir = Path(out_dir_override or au_cfg["output_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    loader = NuScenesRawLoader(dataroot=dataroot, version=ds_cfg["version"])

    scene_token = ds_cfg.get("scene_token")
    scene_name = ds_cfg.get("scene_name")
    if scene_override:
        if len(scene_override) == 32 and all(c in "0123456789abcdef" for c in scene_override.lower()):
            scene_token = scene_override
            scene_name = None
        else:
            scene_name = scene_override
            scene_token = None

    scene = loader.resolve_scene(
        scene_token=scene_token,
        scene_name=scene_name,
        scene_index=int(ds_cfg.get("scene_index", 0)),
    )
    keyframes: list[KeyframeSample] = loader.load_scene_keyframes(scene, channels=AUDIT_CHANNELS)
    sweep_stats = loader.audit_channel_sweeps(keyframes[0], channels=AUDIT_CHANNELS)

    num_frames = len(keyframes)
    roundtrip_tol = float(au_cfg["roundtrip_tol"])
    rng = np.random.default_rng(int(gp_cfg["seed"]))

    # 1. Static sensor calibration & quaternion / SE(3) checks across all keyframes
    ref_kf0 = keyframes[0]
    calib_by_channel = {ch: ref_kf0.sensors[ch].calibrated_sensor for ch in AUDIT_CHANNELS}
    calib_consistency: dict[str, dict[str, Any]] = {}
    max_quat_norm_err = 0.0
    max_se3_ortho_err = 0.0
    max_se3_det_err = 0.0
    max_roundtrip_mat_err = 0.0
    max_roundtrip_pt_err = 0.0

    for ch in AUDIT_CHANNELS:
        tokens = {kf.sensors[ch].calibrated_sensor.token for kf in keyframes}
        T_ref = calib_by_channel[ch].T_ego_from_sensor
        q_ref = calib_by_channel[ch].rotation_wxyz
        q_norm_err = abs(float(np.linalg.norm(q_ref)) - 1.0)
        max_quat_norm_err = max(max_quat_norm_err, q_norm_err)
        se3_val = validate_se3(T_ref, atol=1e-6)
        max_se3_ortho_err = max(max_se3_ortho_err, float(se3_val["orthogonality_err"]))
        max_se3_det_err = max(max_se3_det_err, float(se3_val["det_err"]))

        rt_val = se3_roundtrip_error(T_ref)
        max_roundtrip_mat_err = max(max_roundtrip_mat_err, rt_val["matrix_max_err"])
        max_roundtrip_pt_err = max(max_roundtrip_pt_err, rt_val["point_max_err_m"])

        calib_consistency[ch] = {
            "unique_calibrated_sensor_tokens": int(len(tokens)),
            "is_constant_across_scene": len(tokens) == 1,
            "quat_norm_err": q_norm_err,
            "se3_valid": bool(se3_val["is_valid"]),
            "se3_ortho_err": float(se3_val["orthogonality_err"]),
            "se3_det": float(se3_val["det"]),
            "roundtrip_matrix_err": rt_val["matrix_max_err"],
            "roundtrip_point_err_m": rt_val["point_max_err_m"],
        }

    # 2. Per-frame pose audit, timestamp sync audit, LiDAR-to-camera projection check, and ground plane estimation
    T_global_from_ego_list: list[np.ndarray] = []
    T_global_from_lidar_list: list[np.ndarray] = []
    timestamps_us_list: list[int] = []
    sample_tokens_list: list[str] = []

    ego_xyz_list: list[np.ndarray] = []
    ego_yaws_list: list[float] = []
    gp_estimates: list[GroundPlaneEstimate] = []
    frame_roundtrip_errs: list[float] = []
    sensor_dt_ms_by_ch: dict[str, list[float]] = {ch: [] for ch in AUDIT_CHANNELS}
    max_sensor_spread_ms_list: list[float] = []
    cam_proj_counts: dict[str, list[int]] = {ch: [] for ch in CAMERA_CHANNELS}
    cam_motion_comp_shift_m: dict[str, list[float]] = {ch: [] for ch in CAMERA_CHANNELS}

    for kf in keyframes:
        lidar_sd = kf.sensors[LIDAR_CHANNEL]
        T_g_e = lidar_sd.ego_pose.T_global_from_ego
        T_g_l = lidar_sd.T_global_from_sensor

        # Check ego pose quaternion & SE(3)
        q_norm_err = abs(float(np.linalg.norm(lidar_sd.ego_pose.rotation_wxyz)) - 1.0)
        max_quat_norm_err = max(max_quat_norm_err, q_norm_err)
        val_ep = validate_se3(T_g_e, atol=1e-6)
        max_se3_ortho_err = max(max_se3_ortho_err, float(val_ep["orthogonality_err"]))
        max_se3_det_err = max(max_se3_det_err, float(val_ep["det_err"]))

        # Full chain round-trip: sensor -> ego -> global -> ego -> sensor
        rt_chain = se3_roundtrip_error(T_g_l)
        frame_rt_max = max(rt_chain["matrix_max_err"], rt_chain["point_max_err_m"])

        T_global_from_ego_list.append(T_g_e)
        T_global_from_lidar_list.append(T_g_l)
        timestamps_us_list.append(kf.timestamp_us)
        sample_tokens_list.append(kf.sample_token)
        ego_xyz_list.append(T_g_e[:3, 3])
        ego_yaws_list.append(yaw_deg_from_rotmat(T_g_e[:3, :3]))

        # Sensor timestamp audit relative to LIDAR_TOP
        ts_all = [kf.sensors[ch].timestamp_us for ch in AUDIT_CHANNELS]
        max_sensor_spread_ms_list.append(float(max(ts_all) - min(ts_all)) / 1000.0)
        for ch in AUDIT_CHANNELS:
            dt_ms = float(kf.sensors[ch].timestamp_us - lidar_sd.timestamp_us) / 1000.0
            sensor_dt_ms_by_ch[ch].append(dt_ms)

        # Load LiDAR points -> Ego frame -> Local ground plane
        pts_lidar = loader.load_lidar_xyz(lidar_sd)
        pts_ego = transform_points(lidar_sd.calibrated_sensor.T_ego_from_sensor, pts_lidar)
        gp = estimate_local_ground_plane(pts_ego, gp_cfg, rng)
        gp_estimates.append(gp)

        # Cross-sensor projection sanity: LiDAR -> Global -> Camera (exact per-sensor ego_pose)
        for ch in CAMERA_CHANNELS:
            cam_sd = kf.sensors[ch]
            T_cam_from_global = invert_se3(cam_sd.T_global_from_sensor)
            T_cam_from_lidar_exact = T_cam_from_global @ T_g_l

            # Compare with naive static-ego transform (ignoring ego motion between lidar & cam timestamps)
            T_cam_from_lidar_static = (
                invert_se3(cam_sd.calibrated_sensor.T_ego_from_sensor)
                @ lidar_sd.calibrated_sensor.T_ego_from_sensor
            )
            shift_m = float(
                np.linalg.norm(T_cam_from_lidar_exact[:3, 3] - T_cam_from_lidar_static[:3, 3])
            )
            cam_motion_comp_shift_m[ch].append(shift_m)

            rt_cl = se3_roundtrip_error(T_cam_from_lidar_exact)
            frame_rt_max = max(frame_rt_max, rt_cl["matrix_max_err"], rt_cl["point_max_err_m"])

            K = cam_sd.calibrated_sensor.camera_intrinsic
            assert K is not None
            _, _, in_bounds = project_points_opencv(
                K=K,
                T_cam_from_src=T_cam_from_lidar_exact,
                points_src=pts_lidar,
                width=cam_sd.width,
                height=cam_sd.height,
                min_depth=1.0,
            )
            cam_proj_counts[ch].append(int(np.count_nonzero(in_bounds)))

        max_roundtrip_mat_err = max(max_roundtrip_mat_err, frame_rt_max)
        max_roundtrip_pt_err = max(max_roundtrip_pt_err, frame_rt_max)
        frame_roundtrip_errs.append(frame_rt_max)

    T_global_from_ego_seq = np.stack(T_global_from_ego_list, axis=0)
    T_global_from_lidar_seq = np.stack(T_global_from_lidar_list, axis=0)
    timestamps_us = np.asarray(timestamps_us_list, dtype=np.int64)
    timestamps_s = (timestamps_us - timestamps_us[0]) / 1e6
    ego_xyz = np.stack(ego_xyz_list, axis=0)
    ego_yaws_deg = np.asarray(ego_yaws_list, dtype=np.float64)

    # Horizontal ego speed (m/s)
    speeds_mps = np.zeros(num_frames, dtype=np.float64)
    if num_frames > 1:
        dt_s = np.diff(timestamps_s)
        disp_xy = np.linalg.norm(np.diff(ego_xyz[:, :2], axis=0), axis=1)
        seg_speed = np.where(dt_s > 1e-6, disp_xy / dt_s, 0.0)
        speeds_mps[:-1] = seg_speed
        speeds_mps[-1] = seg_speed[-1]

    # 3. Ground plane summary & robust ego-to-ground offset
    z_ground_per_frame = np.asarray([g.z_ground_ego_m for g in gp_estimates], dtype=np.float64)
    confident_mask = np.asarray([g.confident for g in gp_estimates], dtype=bool)
    rmse_per_frame = np.asarray([g.rmse_m for g in gp_estimates], dtype=np.float64)
    inlier_ratio_per_frame = np.asarray([g.inlier_ratio for g in gp_estimates], dtype=np.float64)
    tilt_per_frame = np.asarray([g.tilt_deg for g in gp_estimates], dtype=np.float64)

    valid_z = z_ground_per_frame[confident_mask & np.isfinite(z_ground_per_frame)]
    if valid_z.size == 0:
        valid_z = z_ground_per_frame[np.isfinite(z_ground_per_frame)]
    if valid_z.size == 0:
        raise RuntimeError("Ground plane estimation failed on all frames; cannot anchor chase camera.")

    z_ground_median = float(np.median(valid_z))
    z_ground_std = float(np.std(valid_z))
    z_ground_used = (
        np.full(num_frames, z_ground_median, dtype=np.float64)
        if bool(gp_cfg.get("use_scene_median_for_chase_cam", True))
        else np.where(confident_mask & np.isfinite(z_ground_per_frame), z_ground_per_frame, z_ground_median)
    )

    lidar_z_ego = float(calib_by_channel[LIDAR_CHANNEL].T_ego_from_sensor[2, 3])
    lidar_height_above_ground_m = float(lidar_z_ego - z_ground_median)

    # 4. Build chase-camera poses at 2.2m, 2.6m, 3.2m above estimated road surface
    chase_intr = build_intrinsics_from_hfov(
        width=int(cc_cfg["width"]),
        height=int(cc_cfg["height"]),
        hfov_deg=float(cc_cfg["hfov_deg"]),
    )
    heights_m = [float(h) for h in cc_cfg["heights_above_ground_m"]]
    chase_poses_ego: dict[float, np.ndarray] = {}
    npz_payload: dict[str, Any] = {
        "scene_name": np.array(scene.name),
        "scene_token": np.array(scene.token),
        "sample_tokens": np.array(sample_tokens_list),
        "timestamps_us": timestamps_us,
        "T_global_from_ego": T_global_from_ego_seq,
        "T_global_from_lidar": T_global_from_lidar_seq,
        "T_ego_from_lidar": calib_by_channel[LIDAR_CHANNEL].T_ego_from_sensor,
        "z_ground_ego_per_frame": z_ground_per_frame,
        "z_ground_ego_used": z_ground_used,
        "z_ground_ego_median": np.array(z_ground_median, dtype=np.float64),
        "ground_confident_mask": confident_mask,
        "heights_above_ground_m": np.asarray(heights_m, dtype=np.float64),
        "K_chase": chase_intr.K,
        "image_size_hw": np.array([chase_intr.height, chase_intr.width], dtype=np.int32),
    }

    chase_summary: dict[str, Any] = {}
    for h in heights_m:
        tag = f"h_{h:.1f}".replace(".", "p")
        T_ego_from_chase_med = build_chase_camera_ego_pose(
            height_above_ground_m=h,
            z_ground_ego_m=z_ground_median,
            back_dist_m=float(cc_cfg["back_dist_m"]),
            lookahead_dist_m=float(cc_cfg["lookahead_dist_m"]),
            target_height_above_ground_m=float(cc_cfg["target_height_above_ground_m"]),
            lateral_offset_m=float(cc_cfg.get("lateral_offset_m", 0.0)),
        )
        chase_poses_ego[h] = T_ego_from_chase_med

        if bool(gp_cfg.get("use_scene_median_for_chase_cam", True)):
            T_g_c, T_c_g = compute_chase_camera_trajectory(T_global_from_ego_seq, T_ego_from_chase_med)
            T_e_c_seq = np.repeat(T_ego_from_chase_med[None, :, :], num_frames, axis=0)
        else:
            T_e_c_list = [
                build_chase_camera_ego_pose(
                    height_above_ground_m=h,
                    z_ground_ego_m=float(z_ground_used[i]),
                    back_dist_m=float(cc_cfg["back_dist_m"]),
                    lookahead_dist_m=float(cc_cfg["lookahead_dist_m"]),
                    target_height_above_ground_m=float(cc_cfg["target_height_above_ground_m"]),
                    lateral_offset_m=float(cc_cfg.get("lateral_offset_m", 0.0)),
                )
                for i in range(num_frames)
            ]
            T_e_c_seq = np.stack(T_e_c_list, axis=0)
            T_g_c = T_global_from_ego_seq @ T_e_c_seq
            T_c_g = np.stack([invert_se3(T) for T in T_g_c], axis=0)

        # Verify target projects to principal point at frame 0
        target_ego = np.array(
            [
                float(cc_cfg["lookahead_dist_m"]),
                0.0,
                z_ground_median + float(cc_cfg["target_height_above_ground_m"]),
            ],
            dtype=np.float64,
        )
        uv_t, depth_t, valid_t = project_points_opencv(
            chase_intr.K,
            invert_se3(T_ego_from_chase_med),
            target_ego[None, :],
            chase_intr.width,
            chase_intr.height,
        )
        principal_err_px = float(np.linalg.norm(uv_t[0] - np.array([chase_intr.cx, chase_intr.cy])))

        # Pitch angle downward relative to horizontal Ego XY plane
        z_axis_ego = T_ego_from_chase_med[:3, 2]
        pitch_deg = float(np.degrees(np.arcsin(np.clip(z_axis_ego[2], -1.0, 1.0))))

        npz_payload[f"T_ego_from_cam_{tag}"] = T_e_c_seq
        npz_payload[f"T_global_from_cam_{tag}"] = T_g_c
        npz_payload[f"T_cam_from_global_{tag}"] = T_c_g

        chase_summary[tag] = {
            "height_above_ground_m": h,
            "z_in_ego_frame_m": round(float(T_ego_from_chase_med[2, 3]), 4),
            "position_in_ego_m": T_ego_from_chase_med[:3, 3].tolist(),
            "optical_axis_in_ego": z_axis_ego.tolist(),
            "pitch_deg": round(pitch_deg, 3),
            "target_depth_m": round(float(depth_t[0]), 4),
            "target_principal_point_err_px": principal_err_px,
            "target_in_bounds": bool(valid_t[0]),
            "T_ego_from_cam": T_ego_from_chase_med.tolist(),
        }

    # 5. Optional legacy lidar_pose comparison
    legacy_dir = legacy_dir_override or au_cfg.get("legacy_lidar_pose_dir")
    legacy_audit = audit_legacy_lidar_poses(
        legacy_dir=Path(legacy_dir) if legacy_dir else None,
        raw_lidar_global_seq=T_global_from_lidar_seq,
        lidar_height_above_ground_m=lidar_height_above_ground_m,
    )

    # 6. Export camera_parameters.json (6 real nuScenes cameras + virtual chase-cameras)
    real_cameras_info: dict[str, Any] = {}
    for ch in CAMERA_CHANNELS:
        sd0 = ref_kf0.sensors[ch]
        calib = sd0.calibrated_sensor
        assert calib.camera_intrinsic is not None
        hfov, vfov = fov_from_intrinsics(calib.camera_intrinsic, sd0.width, sd0.height)
        T_e_c = calib.T_ego_from_sensor
        T_c_e = invert_se3(T_e_c)
        real_cameras_info[ch] = {
            "width": sd0.width,
            "height": sd0.height,
            "hfov_deg": round(hfov, 3),
            "vfov_deg": round(vfov, 3),
            "K": calib.camera_intrinsic.tolist(),
            "translation_in_ego_m": calib.translation.tolist(),
            "height_above_estimated_ground_m": round(float(calib.translation[2] - z_ground_median), 4),
            "rotation_wxyz": calib.rotation_wxyz.tolist(),
            "optical_axis_in_ego": T_e_c[:3, 2].tolist(),
            "T_ego_from_cam": T_e_c.tolist(),
            "T_cam_from_ego": T_c_e.tolist(),
            "lidar_points_projected_in_bounds_mean": round(float(np.mean(cam_proj_counts[ch])), 1),
            "lidar_points_projected_in_bounds_min": int(np.min(cam_proj_counts[ch])),
            "motion_comp_translation_shift_max_m": round(float(np.max(cam_motion_comp_shift_m[ch])), 4),
        }

    camera_parameters_doc = {
        "scene_name": scene.name,
        "scene_token": scene.token,
        "coordinate_conventions": {
            "global": "nuScenes Global frame (right-handed, +Z up)",
            "ego": "nuScenes Ego vehicle frame (FLU: +X forward, +Y left, +Z up; origin NOT assumed on road surface)",
            "lidar": "LIDAR_TOP sensor frame (right-handed; calibrated to Ego via T_ego_from_lidar)",
            "camera": "OpenCV pinhole convention (+X right, +Y down, +Z forward optical axis)",
            "quaternion": "Hamilton scalar-first [w, x, y, z] transforming sensor->ego or ego->global",
        },
        "estimated_ground_z_in_ego_m": round(z_ground_median, 5),
        "lidar_top": {
            "translation_in_ego_m": calib_by_channel[LIDAR_CHANNEL].translation.tolist(),
            "height_above_estimated_ground_m": round(lidar_height_above_ground_m, 4),
            "rotation_wxyz": calib_by_channel[LIDAR_CHANNEL].rotation_wxyz.tolist(),
            "T_ego_from_lidar": calib_by_channel[LIDAR_CHANNEL].T_ego_from_sensor.tolist(),
            "T_lidar_from_ego": invert_se3(calib_by_channel[LIDAR_CHANNEL].T_ego_from_sensor).tolist(),
            "yaw_deg_in_ego": round(
                yaw_deg_from_rotmat(calib_by_channel[LIDAR_CHANNEL].T_ego_from_sensor[:3, :3]), 3
            ),
        },
        "real_cameras": real_cameras_info,
        "virtual_chase_cameras": {
            "intrinsics": {
                "width": chase_intr.width,
                "height": chase_intr.height,
                "fx": chase_intr.fx,
                "fy": chase_intr.fy,
                "cx": chase_intr.cx,
                "cy": chase_intr.cy,
                "hfov_deg": chase_intr.hfov_deg,
                "vfov_deg": round(chase_intr.vfov_deg, 3),
                "K": chase_intr.K.tolist(),
            },
            "configs": chase_summary,
        },
    }

    # 7. Timestamp sync summary
    timestamp_sync_summary: dict[str, Any] = {
        "max_inter_sensor_spread_ms": round(float(np.max(max_sensor_spread_ms_list)), 3),
        "median_inter_sensor_spread_ms": round(float(np.median(max_sensor_spread_ms_list)), 3),
        "warn_threshold_ms": float(au_cfg["max_sensor_dt_warn_ms"]),
        "per_channel_dt_vs_lidar_ms": {},
    }
    for ch in AUDIT_CHANNELS:
        arr = np.asarray(sensor_dt_ms_by_ch[ch], dtype=np.float64)
        timestamp_sync_summary["per_channel_dt_vs_lidar_ms"][ch] = {
            "mean_ms": round(float(np.mean(arr)), 3),
            "min_ms": round(float(np.min(arr)), 3),
            "max_ms": round(float(np.max(arr)), 3),
            "max_abs_ms": round(float(np.max(np.abs(arr))), 3),
        }

    # 8. Overall Gate A pass/fail checklist
    all_cams_see_lidar = all(int(np.min(cam_proj_counts[ch])) > 50 for ch in CAMERA_CHANNELS)
    se3_ok = (max_se3_ortho_err < 1e-6) and (max_se3_det_err < 1e-6) and (max_quat_norm_err < 1e-5)
    roundtrip_ok = (max_roundtrip_mat_err < roundtrip_tol) and (max_roundtrip_pt_err < roundtrip_tol)
    ground_conf_ratio = float(np.mean(confident_mask))
    ground_ok = ground_conf_ratio >= 0.70 and np.isfinite(z_ground_median)
    chase_ok = all(
        c["target_in_bounds"] and c["target_principal_point_err_px"] < 1e-6
        for c in chase_summary.values()
    )
    overall_pass = bool(se3_ok and roundtrip_ok and all_cams_see_lidar and ground_ok and chase_ok)

    # Check static ego-to-lidar rotation vs ego axes
    lidar_ego_rot_angle_deg = rotation_angle_deg(
        calib_by_channel[LIDAR_CHANNEL].T_ego_from_sensor[:3, :3], np.eye(3)
    )

    calibration_report = {
        "gate": "Gate A — Coordinate & Calibration Audit",
        "overall_status": "PASS" if overall_pass else "WARN_OR_FAIL",
        "checks": {
            "se3_and_quaternion_valid": se3_ok,
            "roundtrip_within_tol": roundtrip_ok,
            "all_6_cameras_lidar_projection_sanity": all_cams_see_lidar,
            "ground_plane_confident_ratio_ge_70pct": ground_ok,
            "chase_camera_lookat_exact": chase_ok,
        },
        "dataset": {
            "dataroot": str(loader.dataroot),
            "version": loader.version,
            "scene_name": scene.name,
            "scene_token": scene.token,
            "scene_description": scene.description,
            "keyframe_count": num_frames,
            "duration_s": round(float(timestamps_s[-1]), 3) if num_frames > 1 else 0.0,
            "trajectory_length_m": round(
                float(np.sum(np.linalg.norm(np.diff(ego_xyz[:, :2], axis=0), axis=1))), 3
            )
            if num_frames > 1
            else 0.0,
            "mean_speed_mps": round(float(np.mean(speeds_mps)), 3),
            "max_speed_mps": round(float(np.max(speeds_mps)), 3),
        },
        "sensor_sweep_timelines": sweep_stats,
        "transform_integrity": {
            "max_quaternion_norm_err": max_quat_norm_err,
            "max_se3_orthogonality_err": max_se3_ortho_err,
            "max_se3_det_err": max_se3_det_err,
            "max_roundtrip_matrix_err": max_roundtrip_mat_err,
            "max_roundtrip_point_err_m": max_roundtrip_pt_err,
            "roundtrip_tol": roundtrip_tol,
            "lidar_to_ego_rotation_angle_deg": round(lidar_ego_rot_angle_deg, 3),
            "per_channel_calibration": calib_consistency,
        },
        "timestamp_synchronization": timestamp_sync_summary,
        "ground_plane_audit": {
            "confident_frames": int(np.count_nonzero(confident_mask)),
            "total_frames": num_frames,
            "confident_ratio": round(ground_conf_ratio, 4),
            "z_ground_in_ego_median_m": round(z_ground_median, 5),
            "z_ground_in_ego_std_m": round(z_ground_std, 5),
            "z_ground_in_ego_min_m": round(float(np.nanmin(z_ground_per_frame)), 5),
            "z_ground_in_ego_max_m": round(float(np.nanmax(z_ground_per_frame)), 5),
            "rmse_median_m": round(float(np.nanmedian(rmse_per_frame)), 5),
            "rmse_max_m": round(float(np.nanmax(rmse_per_frame)), 5),
            "tilt_median_deg": round(float(np.nanmedian(tilt_per_frame)), 4),
            "tilt_max_deg": round(float(np.nanmax(tilt_per_frame)), 4),
            "lidar_z_in_ego_m": round(lidar_z_ego, 4),
            "lidar_height_above_estimated_ground_m": round(lidar_height_above_ground_m, 4),
            "note": (
                "Positive/negative z_ground_in_ego_m confirms whether Ego origin lies below/above "
                "the local road surface. Chase-camera heights are strictly offset from this estimated plane."
            ),
        },
        "chase_cameras": chase_summary,
        "legacy_comparison": legacy_audit,
    }

    # --- Write all 8 required output artifacts ---
    (out_dir / "calibration_report.json").write_text(
        json.dumps(_to_jsonable(calibration_report), indent=2), encoding="utf-8"
    )
    (out_dir / "camera_parameters.json").write_text(
        json.dumps(_to_jsonable(camera_parameters_doc), indent=2), encoding="utf-8"
    )

    with (out_dir / "pose_audit.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "frame_idx",
                "sample_token",
                "timestamp_us",
                "rel_time_s",
                "ego_x_m",
                "ego_y_m",
                "ego_z_m",
                "ego_yaw_deg",
                "speed_mps",
                "sensor_spread_ms",
                "z_ground_ego_m",
                "z_ground_used_m",
                "lidar_h_above_ground_m",
                "ground_roi_pts",
                "ground_inliers",
                "ground_inlier_ratio",
                "ground_rmse_m",
                "ground_tilt_deg",
                "ground_confident",
                "ground_reason",
                "max_roundtrip_err",
            ]
        )
        for i in range(num_frames):
            gp = gp_estimates[i]
            writer.writerow(
                [
                    i,
                    sample_tokens_list[i],
                    int(timestamps_us[i]),
                    f"{timestamps_s[i]:.6f}",
                    f"{ego_xyz[i, 0]:.6f}",
                    f"{ego_xyz[i, 1]:.6f}",
                    f"{ego_xyz[i, 2]:.6f}",
                    f"{ego_yaws_deg[i]:.4f}",
                    f"{speeds_mps[i]:.4f}",
                    f"{max_sensor_spread_ms_list[i]:.3f}",
                    f"{gp.z_ground_ego_m:.5f}",
                    f"{z_ground_used[i]:.5f}",
                    f"{lidar_z_ego - gp.z_ground_ego_m:.5f}",
                    gp.roi_points,
                    gp.inlier_count,
                    f"{gp.inlier_ratio:.4f}",
                    f"{gp.rmse_m:.5f}",
                    f"{gp.tilt_deg:.4f}",
                    int(gp.confident),
                    gp.reason,
                    f"{frame_roundtrip_errs[i]:.3e}",
                ]
            )

    np.savez(out_dir / "chase_camera_poses.npz", **npz_payload)

    plot_trajectory(
        out_path=out_dir / "trajectory.png",
        scene_name=scene.name,
        ego_xyz=ego_xyz,
        ego_yaws_deg=ego_yaws_deg,
        timestamps_s=timestamps_s,
        speeds_mps=speeds_mps,
    )
    plot_sensor_layout(
        out_path=out_dir / "sensor_layout.png",
        scene_name=scene.name,
        calib_by_channel=calib_by_channel,
        z_ground_ego_m=z_ground_median,
        chase_poses_ego=chase_poses_ego,
        lookahead_dist_m=float(cc_cfg["lookahead_dist_m"]),
        target_height_above_ground_m=float(cc_cfg["target_height_above_ground_m"]),
    )
    plot_height_audit(
        out_path=out_dir / "height_audit.png",
        scene_name=scene.name,
        frame_indices=np.arange(num_frames),
        z_ground_per_frame=z_ground_per_frame,
        z_ground_median=z_ground_median,
        confident_mask=confident_mask,
        lidar_z_ego=lidar_z_ego,
        rmse_per_frame=rmse_per_frame,
        inlier_ratio_per_frame=inlier_ratio_per_frame,
        heights_m=heights_m,
    )

    # 9. Human-readable summary.txt for Gemini / ChatGPT / Project Lead review
    lines = [
        "======================================================================",
        "OPEN REALITY VIEW — PHASE 1.5 / GATE A: CALIBRATION & GEOMETRY AUDIT",
        "======================================================================",
        f"Overall Status      : {'PASS' if overall_pass else 'WARN / FAIL (inspect details)'}",
        f"Dataset             : {loader.version} @ {loader.dataroot}",
        f"Scene               : {scene.name} (token={scene.token})",
        f"Description         : {scene.description}",
        f"Keyframes (2 Hz)    : {num_frames} frames | Duration: {timestamps_s[-1]:.2f}s | Distance: {calibration_report['dataset']['trajectory_length_m']:.2f}m",
        f"Speed (m/s)         : mean={np.mean(speeds_mps):.2f}, max={np.max(speeds_mps):.2f}",
        "",
        "--- 1. Native Sensor Sweep Counts (no hardcoded 191 frames) ---",
    ]
    for ch in AUDIT_CHANNELS:
        st = sweep_stats[ch]
        lines.append(
            f"  {ch:<16}: {st['total_sweeps']:>4} sweeps ({st['keyframes']:>2} kf) | "
            f"est={st['estimated_hz']:>5.2f} Hz | dt med={st['median_dt_ms']:>5.1f}ms (max={st['max_dt_ms']:>5.1f}ms)"
        )

    lines += [
        "",
        "--- 2. SE(3), Quaternion & Round-Trip Integrity ---",
        f"  Max quaternion norm error : {max_quat_norm_err:.3e}",
        f"  Max SO(3) ortho error     : {max_se3_ortho_err:.3e}",
        f"  Max SO(3) det error       : {max_se3_det_err:.3e}",
        f"  Max round-trip error      : {max_roundtrip_mat_err:.3e} (tol={roundtrip_tol:.1e})",
        f"  LIDAR_TOP->Ego rot angle  : {lidar_ego_rot_angle_deg:.2f} deg (z_ego={lidar_z_ego:.3f}m)",
        "",
        "--- 3. Cross-Sensor Timestamp Sync & LiDAR->Camera Projection Sanity ---",
        f"  Inter-sensor spread (ms)  : median={timestamp_sync_summary['median_inter_sensor_spread_ms']:.2f}ms, max={timestamp_sync_summary['max_inter_sensor_spread_ms']:.2f}ms",
    ]
    for ch in CAMERA_CHANNELS:
        dt_info = timestamp_sync_summary["per_channel_dt_vs_lidar_ms"][ch]
        cam_info = real_cameras_info[ch]
        lines.append(
            f"  {ch:<16}: dt_vs_lidar max|dt|={dt_info['max_abs_ms']:>5.2f}ms | "
            f"FOV={cam_info['hfov_deg']:>5.1f}x{cam_info['vfov_deg']:>4.1f} deg | "
            f"z_ground={cam_info['height_above_estimated_ground_m']:.2f}m | "
            f"LiDAR pts in-view={cam_info['lidar_points_projected_in_bounds_mean']:>6.1f} (min={cam_info['lidar_points_projected_in_bounds_min']})"
        )

    lines += [
        "",
        "--- 4. Local Road Ground Plane Audit (LiDAR RANSAC in Ego Frame) ---",
        f"  Confident frames          : {int(np.count_nonzero(confident_mask))}/{num_frames} ({100.0 * ground_conf_ratio:.1f}%)",
        f"  z_ground in Ego (median)  : {z_ground_median:+.4f} m (std={z_ground_std:.4f} m, range=[{np.nanmin(z_ground_per_frame):+.4f}, {np.nanmax(z_ground_per_frame):+.4f}])",
        f"  Plane fit RMSE (median)   : {np.nanmedian(rmse_per_frame)*100.0:.2f} cm (max={np.nanmax(rmse_per_frame)*100.0:.2f} cm)",
        f"  Plane tilt (median)       : {np.nanmedian(tilt_per_frame):.2f} deg (max={np.nanmax(tilt_per_frame):.2f} deg)",
        f"  LIDAR_TOP above road      : {lidar_height_above_ground_m:.3f} m",
        "",
        "--- 5. Virtual Chase-Camera Configurations (anchored to estimated road) ---",
    ]
    for h in heights_m:
        tag = f"h_{h:.1f}".replace(".", "p")
        cs = chase_summary[tag]
        lines.append(
            f"  h={h:.1f}m above road -> z_ego={cs['z_in_ego_frame_m']:+.3f}m | "
            f"pitch={cs['pitch_deg']:+.2f} deg | target_depth={cs['target_depth_m']:.2f}m | "
            f"principal_err={cs['target_principal_point_err_px']:.2e} px"
        )

    lines += [
        f"  [Ref] Legacy lidar_pose + 3.8m would be: {lidar_height_above_ground_m + 3.8:.2f} m above road",
        "",
        "--- 6. Optional Legacy lidar_pose Comparison ---",
        f"  Status                    : {legacy_audit['status']}",
    ]
    if legacy_audit.get("enabled"):
        lines.append(
            f"  Legacy poses={legacy_audit['legacy_pose_count']} (arc={legacy_audit['legacy_trajectory_arc_length_m']}m) "
            f"vs Raw keyframes={legacy_audit['raw_keyframe_count']} (arc={legacy_audit['raw_lidar_trajectory_arc_length_m']}m)"
        )

    lines += [
        "",
        "--- 7. Exported Artifacts ---",
        f"  Output directory          : {out_dir}",
        "  Files                     : calibration_report.json, pose_audit.csv, camera_parameters.json,",
        "                              trajectory.png, sensor_layout.png, height_audit.png,",
        "                              chase_camera_poses.npz, summary.txt",
        "======================================================================",
    ]

    summary_text = "\n".join(lines) + "\n"
    (out_dir / "summary.txt").write_text(summary_text, encoding="utf-8")
    print(summary_text)
    return out_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gate A: Raw nuScenes Coordinate & Calibration Audit.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--dataroot", type=str, default=None, help="Override dataset.dataroot path")
    parser.add_argument("--scene", type=str, default=None, help="Override scene_name or scene_token")
    parser.add_argument("--legacy_lidar_pose_dir", type=str, default=None, help="Optional legacy lidar_pose dir")
    parser.add_argument("--out_dir", type=str, default=None, help="Override output directory")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    run_gate_a(
        cfg=cfg,
        dataroot_override=args.dataroot,
        scene_override=args.scene,
        legacy_dir_override=args.legacy_lidar_pose_dir,
        out_dir_override=args.out_dir,
    )


if __name__ == "__main__":
    main()