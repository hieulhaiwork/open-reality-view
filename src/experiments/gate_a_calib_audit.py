from __future__ import annotations

import argparse
import csv
import json
import os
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
from src.geometry.ground_plane import (
    CausalGroundPlaneTracker,
    GroundPlaneEstimate,
    GroundPlaneState,
    compute_offline_scene_median,
    estimate_local_ground_plane,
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


def audit_legacy_lidar_poses(
    legacy_dir: Path | None,
    raw_lidar_global_seq: np.ndarray,
    lidar_height_above_ground_m: float,
    legacy_chase_up_dist_m: float = 3.8,
) -> dict[str, Any]:
    if legacy_dir is None:
        return {"enabled": False, "status": "not_provided"}

    legacy_dir = Path(legacy_dir).expanduser().resolve()
    if not legacy_dir.exists():
        return {"enabled": False, "status": f"path_not_found: {legacy_dir}"}

    files = sorted(legacy_dir.glob("*.txt"))
    if not files:
        return {"enabled": False, "status": f"no_txt_files_in: {legacy_dir}"}

    mats = np.stack([np.loadtxt(p, dtype=np.float64).reshape(4, 4) for p in files], axis=0)
    valid_count = sum(1 for m in mats if validate_se3(m, atol=1e-4)["is_valid"])

    legacy_xyz = mats[:, :3, 3]
    legacy_arc_m = (
        float(np.sum(np.linalg.norm(np.diff(legacy_xyz, axis=0), axis=1)))
        if len(mats) > 1
        else 0.0
    )
    raw_xyz = raw_lidar_global_seq[:, :3, 3]
    raw_arc_m = (
        float(np.sum(np.linalg.norm(np.diff(raw_xyz, axis=0), axis=1)))
        if len(raw_xyz) > 1
        else 0.0
    )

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
        "implied_legacy_chase_height_above_ground_m": round(
            float(lidar_height_above_ground_m + legacy_chase_up_dist_m), 3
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

    ax = axes[1]
    ax.plot(timestamps_s, ego_xyz[:, 2], "-o", markersize=3, color="#9467bd")
    ax.set_title("Global Ego Z Elevation")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Global Z (m)")
    ax.grid(True, alpha=0.3)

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
    z_ground_ref_m: float,
    chase_poses_ego: dict[float, np.ndarray],
    lookahead_dist_m: float,
    target_height_above_ground_m: float,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=150)

    ax = axes[0]
    ego_x = [-0.9, 3.18, 3.18, -0.9, -0.9]
    ego_y = [-0.865, -0.865, 0.865, 0.865, -0.865]
    ax.plot(ego_x, ego_y, "-", color="#444444", linewidth=2.0, label="Approx Ego body")
    ax.scatter([0.0], [0.0], color="black", marker="+", s=90, label="Ego origin (0,0)")

    T_lidar = calib_by_channel[LIDAR_CHANNEL].T_ego_from_sensor
    ax.scatter(T_lidar[0, 3], T_lidar[1, 3], color="#d62728", marker="^", s=90, label="LIDAR_TOP")

    cam_colors = plt.cm.tab10(np.linspace(0, 0.7, len(CAMERA_CHANNELS)))
    for color, ch in zip(cam_colors, CAMERA_CHANNELS):
        T_cam = calib_by_channel[ch].T_ego_from_sensor
        pos = T_cam[:3, 3]
        fwd = T_cam[:3, 2] * 2.2
        ax.scatter(pos[0], pos[1], color=color, s=55)
        ax.arrow(pos[0], pos[1], fwd[0], fwd[1], head_width=0.18, color=color, length_includes_head=True)
        ax.text(pos[0] + fwd[0] * 0.55, pos[1] + fwd[1] * 0.55, ch.replace("CAM_", ""), fontsize=7.5, color=color)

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

    ax = axes[1]
    ax.axhline(z_ground_ref_m, color="#8c564b", linewidth=2.2, label=f"Causal ground ref (z={z_ground_ref_m:+.3f}m)")
    ax.axhline(0.0, color="#999999", linewidth=1.0, linestyle=":", label="Ego Z = 0.0m")
    ax.scatter([0.0], [0.0], color="black", marker="+", s=90)
    ax.scatter(T_lidar[0, 3], T_lidar[2, 3], color="#d62728", marker="^", s=90, label=f"LIDAR_TOP (z={T_lidar[2,3]:.2f}m)")
    for ch in CAMERA_CHANNELS:
        T_cam = calib_by_channel[ch].T_ego_from_sensor
        ax.scatter(T_cam[0, 3], T_cam[2, 3], color="#1f77b4", s=45)
    ax.scatter([], [], color="#1f77b4", s=45, label="6 nuScenes Cameras")

    target_z = z_ground_ref_m + target_height_above_ground_m
    chase_colors = ["#2ca02c", "#ff7f0e", "#9467bd"]
    for color, h in zip(chase_colors, sorted(chase_poses_ego.keys())):
        pos = chase_poses_ego[h][:3, 3]
        ax.scatter(pos[0], pos[2], color=color, marker="s", s=80, label=f"Chase h={h:.1f}m (z_ego={pos[2]:.2f}m)")
        ax.plot([pos[0], lookahead_dist_m], [pos[2], target_z], "--", color=color, alpha=0.8)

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
    z_ground_raw: np.ndarray,
    z_ground_causal: np.ndarray,
    z_ground_offline_median: float,
    causal_accepted_mask: np.ndarray,
    lidar_z_ego: float,
    rmse_per_frame: np.ndarray,
    inlier_ratio_per_frame: np.ndarray,
    heights_m: list[float],
) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(12, 9.8), dpi=150, sharex=True)

    ax = axes[0]
    ax.plot(frame_indices, z_ground_raw, "-", color="#b0a098", alpha=0.7, label="Raw per-frame RANSAC z_ground")
    ax.scatter(
        frame_indices[causal_accepted_mask],
        z_ground_raw[causal_accepted_mask],
        color="#2ca02c",
        s=26,
        label="Causal accepted",
    )
    if np.any(~causal_accepted_mask):
        ax.scatter(
            frame_indices[~causal_accepted_mask],
            z_ground_raw[~causal_accepted_mask],
            color="#d62728",
            marker="x",
            s=42,
            label="Causal rejected (held last reliable)",
        )
    ax.plot(
        frame_indices,
        z_ground_causal,
        "-",
        color="#1f77b4",
        linewidth=2.0,
        label="Causal running median z_ground (no future data)",
    )
    ax.axhline(
        z_ground_offline_median,
        color="#9467bd",
        linestyle=":",
        linewidth=1.4,
        label=f"Offline scene median ref ({z_ground_offline_median:+.4f}m, audit only)",
    )
    ax.set_ylabel("z_ground in Ego (m)")
    ax.set_title(f"{scene_name}: Causal vs. Offline Local Road Plane Audit")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="best")

    ax = axes[1]
    lidar_h_causal = lidar_z_ego - z_ground_causal
    ax.plot(
        frame_indices,
        lidar_h_causal,
        "-o",
        markersize=3,
        color="#d62728",
        label=f"LIDAR_TOP above causal road (med={float(np.median(lidar_h_causal)):.2f}m)",
    )
    h_colors = ["#2ca02c", "#ff7f0e", "#9467bd"]
    for col, h in zip(h_colors, heights_m):
        ax.axhline(h, color=col, linestyle="--", linewidth=1.5, label=f"Target chase-cam height = {h:.1f}m")
    ax.axhline(
        float(np.median(lidar_h_causal)) + 3.8,
        color="#d62728",
        linestyle="-.",
        alpha=0.5,
        label=f"Legacy lidar_pose + 3.8m ({float(np.median(lidar_h_causal)) + 3.8:.2f}m)",
    )
    ax.set_ylabel("Height above road (m)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="best", ncol=2)

    ax = axes[2]
    ax.plot(frame_indices, rmse_per_frame * 100.0, "-o", markersize=3, color="#ff7f0e", label="Plane fit RMSE (cm)")
    ax.set_ylabel("RMSE (cm)", color="#ff7f0e")
    ax.set_xlabel("Keyframe Index (2 Hz raw nuScenes keyframes)")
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

    dataroot = dataroot_override or os.environ.get("ORV_NUSCENES_ROOT") or ds_cfg["dataroot"]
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

    # Explicit separated timestamp tables (P1 Timestamp patch)
    sample_timestamps_us = np.zeros(num_frames, dtype=np.int64)
    lidar_timestamps_us = np.zeros(num_frames, dtype=np.int64)
    render_target_timestamps_us = np.zeros(num_frames, dtype=np.int64)
    sensor_timestamps_us = np.zeros((num_frames, len(AUDIT_CHANNELS)), dtype=np.int64)
    causal_sensor_timestamps_us = np.full((num_frames, len(AUDIT_CHANNELS)), -1, dtype=np.int64)
    causal_sensor_step_deltas = np.zeros((num_frames, len(AUDIT_CHANNELS)), dtype=np.int32)

    T_global_from_ego_list: list[np.ndarray] = []
    T_global_from_lidar_list: list[np.ndarray] = []
    sample_tokens_list: list[str] = []
    ego_xyz_list: list[np.ndarray] = []
    ego_yaws_list: list[float] = []

    raw_gp_list: list[GroundPlaneEstimate] = []
    causal_gp_list: list[GroundPlaneState] = []
    causal_tracker = CausalGroundPlaneTracker(gp_cfg)

    frame_roundtrip_errs: list[float] = []
    sensor_dt_ms_by_ch: dict[str, list[float]] = {ch: [] for ch in AUDIT_CHANNELS}
    causal_dt_ms_by_ch: dict[str, list[float]] = {ch: [] for ch in AUDIT_CHANNELS}
    causal_stepback_counts: dict[str, int] = {ch: 0 for ch in AUDIT_CHANNELS}
    max_sensor_spread_ms_list: list[float] = []
    cam_proj_counts: dict[str, list[int]] = {ch: [] for ch in CAMERA_CHANNELS}
    cam_motion_comp_shift_m: dict[str, list[float]] = {ch: [] for ch in CAMERA_CHANNELS}

    for i, kf in enumerate(keyframes):
        lidar_sd = kf.sensors[LIDAR_CHANNEL]
        # Render target timestamp = LiDAR timestamp (ego_pose is anchored to lidar_sd.ego_pose)
        target_ts = lidar_sd.timestamp_us
        sample_timestamps_us[i] = kf.sample_timestamp_us
        lidar_timestamps_us[i] = lidar_sd.timestamp_us
        render_target_timestamps_us[i] = target_ts

        T_g_e = lidar_sd.ego_pose.T_global_from_ego
        T_g_l = lidar_sd.T_global_from_sensor

        q_norm_err = abs(float(np.linalg.norm(lidar_sd.ego_pose.rotation_wxyz)) - 1.0)
        max_quat_norm_err = max(max_quat_norm_err, q_norm_err)
        val_ep = validate_se3(T_g_e, atol=1e-6)
        max_se3_ortho_err = max(max_se3_ortho_err, float(val_ep["orthogonality_err"]))
        max_se3_det_err = max(max_se3_det_err, float(val_ep["det_err"]))

        rt_chain = se3_roundtrip_error(T_g_l)
        frame_rt_max = max(rt_chain["matrix_max_err"], rt_chain["point_max_err_m"])

        T_global_from_ego_list.append(T_g_e)
        T_global_from_lidar_list.append(T_g_l)
        sample_tokens_list.append(kf.sample_token)
        ego_xyz_list.append(T_g_e[:3, 3])
        ego_yaws_list.append(yaw_deg_from_rotmat(T_g_e[:3, :3]))

        # Record raw keyframe sensor timestamps AND strictly causal sensor timestamps (<= target_ts)
        ts_all = [kf.sensors[ch].timestamp_us for ch in AUDIT_CHANNELS]
        max_sensor_spread_ms_list.append(float(max(ts_all) - min(ts_all)) / 1000.0)
        for ch_idx, ch in enumerate(AUDIT_CHANNELS):
            sd_raw = kf.sensors[ch]
            sensor_timestamps_us[i, ch_idx] = sd_raw.timestamp_us
            sensor_dt_ms_by_ch[ch].append(float(sd_raw.timestamp_us - target_ts) / 1000.0)

            sd_causal, step_delta = loader.resolve_causal_sensor_observation(sd_raw, target_ts)
            causal_sensor_step_deltas[i, ch_idx] = step_delta
            if step_delta < 0:
                causal_stepback_counts[ch] += 1
            if sd_causal is not None:
                causal_sensor_timestamps_us[i, ch_idx] = sd_causal.timestamp_us
                causal_dt_ms_by_ch[ch].append(float(sd_causal.timestamp_us - target_ts) / 1000.0)

        # LiDAR -> Ego -> Raw ground plane -> Strictly causal tracker
        pts_lidar = loader.load_lidar_xyz(lidar_sd)
        pts_ego = transform_points(lidar_sd.calibrated_sensor.T_ego_from_sensor, pts_lidar)
        raw_gp = estimate_local_ground_plane(pts_ego, gp_cfg, rng)
        causal_state = causal_tracker.update(target_ts, raw_gp)
        raw_gp_list.append(raw_gp)
        causal_gp_list.append(causal_state)

        # Cross-sensor projection sanity using per-sensor motion-compensated ego_pose
        for ch in CAMERA_CHANNELS:
            cam_sd = kf.sensors[ch]
            T_cam_from_global = invert_se3(cam_sd.T_global_from_sensor)
            T_cam_from_lidar_exact = T_cam_from_global @ T_g_l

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
    timestamps_s = (render_target_timestamps_us - render_target_timestamps_us[0]) / 1e6
    ego_xyz = np.stack(ego_xyz_list, axis=0)
    ego_yaws_deg = np.asarray(ego_yaws_list, dtype=np.float64)

    speeds_mps = np.zeros(num_frames, dtype=np.float64)
    if num_frames > 1:
        dt_s = np.diff(timestamps_s)
        disp_xy = np.linalg.norm(np.diff(ego_xyz[:, :2], axis=0), axis=1)
        seg_speed = np.where(dt_s > 1e-6, disp_xy / dt_s, 0.0)
        speeds_mps[:-1] = seg_speed
        speeds_mps[-1] = seg_speed[-1]

    # Ground plane arrays (causal vs offline reference strictly separated)
    z_ground_raw = np.asarray([g.z_ground_ego_m for g in raw_gp_list], dtype=np.float64)
    ground_normal_raw = np.stack([g.normal for g in raw_gp_list], axis=0)
    ground_d_raw = np.asarray([g.d for g in raw_gp_list], dtype=np.float64)
    raw_confident_mask = np.asarray([g.raw_confident for g in raw_gp_list], dtype=bool)
    rmse_per_frame = np.asarray([g.rmse_m for g in raw_gp_list], dtype=np.float64)
    inlier_ratio_per_frame = np.asarray([g.inlier_ratio for g in raw_gp_list], dtype=np.float64)
    tilt_per_frame = np.asarray([g.tilt_deg for g in raw_gp_list], dtype=np.float64)

    z_ground_causal = np.asarray([s.z_ground_ego_m for s in causal_gp_list], dtype=np.float64)
    ground_normal_causal = np.stack([s.normal for s in causal_gp_list], axis=0)
    ground_d_causal = np.asarray([s.d for s in causal_gp_list], dtype=np.float64)
    causal_accepted_mask = np.asarray([s.accepted_current for s in causal_gp_list], dtype=bool)
    causal_available_mask = np.asarray([s.available for s in causal_gp_list], dtype=bool)
    causal_sources = [s.source for s in causal_gp_list]

    offline_ref = compute_offline_scene_median(raw_gp_list)
    z_ground_offline_med = float(offline_ref["z_ground_ego_median_m"])
    z_ground_causal_med = float(np.nanmedian(z_ground_causal))

    lidar_z_ego = float(calib_by_channel[LIDAR_CHANNEL].T_ego_from_sensor[2, 3])
    lidar_height_above_ground_m = float(lidar_z_ego - z_ground_causal_med)

    # Chase-camera poses anchored to CAUSAL ground estimate (no future data leakage)
    chase_intr = build_intrinsics_from_hfov(
        width=int(cc_cfg["width"]),
        height=int(cc_cfg["height"]),
        hfov_deg=float(cc_cfg["hfov_deg"]),
    )
    heights_m = [float(h) for h in cc_cfg["heights_above_ground_m"]]
    chase_poses_ego_preview: dict[float, np.ndarray] = {}

    npz_payload: dict[str, Any] = {
        "scene_name": np.array(scene.name),
        "scene_token": np.array(scene.token),
        "sample_tokens": np.array(sample_tokens_list),
        # Separated timestamps (P1)
        "timestamps_us": render_target_timestamps_us,
        "sample_timestamps_us": sample_timestamps_us,
        "lidar_timestamps_us": lidar_timestamps_us,
        "render_target_timestamps_us": render_target_timestamps_us,
        "sensor_channel_names": np.array(AUDIT_CHANNELS),
        "sensor_timestamps_us": sensor_timestamps_us,
        "causal_sensor_timestamps_us": causal_sensor_timestamps_us,
        "causal_sensor_step_deltas": causal_sensor_step_deltas,
        # Poses
        "T_global_from_ego": T_global_from_ego_seq,
        "T_global_from_lidar": T_global_from_lidar_seq,
        "T_ego_from_lidar": calib_by_channel[LIDAR_CHANNEL].T_ego_from_sensor,
        # Ground plane (causal + offline audit ref separated)
        "ground_mode_default": np.array(str(gp_cfg.get("mode", "causal_running_median"))),
        "z_ground_ego_raw": z_ground_raw,
        "ground_normal_raw": ground_normal_raw,
        "ground_d_raw": ground_d_raw,
        "ground_raw_confident_mask": raw_confident_mask,
        "z_ground_ego_causal": z_ground_causal,
        "ground_normal_causal": ground_normal_causal,
        "ground_d_causal": ground_d_causal,
        "ground_causal_accepted_mask": causal_accepted_mask,
        "ground_causal_available_mask": causal_available_mask,
        "ground_causal_source": np.array(causal_sources),
        "z_ground_ego_offline_median_ref_only": np.array(z_ground_offline_med, dtype=np.float64),
        "heights_above_ground_m": np.asarray(heights_m, dtype=np.float64),
        "K_chase": chase_intr.K,
        "image_size_hw": np.array([chase_intr.height, chase_intr.width], dtype=np.int32),
    }

    chase_summary: dict[str, Any] = {}
    for h in heights_m:
        tag = f"h_{h:.1f}".replace(".", "p")
        T_e_c_causal_list: list[np.ndarray] = []
        max_principal_err_px = 0.0
        target_depths: list[float] = []

        for i in range(num_frames):
            z_g_i = float(z_ground_causal[i]) if np.isfinite(z_ground_causal[i]) else 0.0
            T_e_c = build_chase_camera_ego_pose(
                height_above_ground_m=h,
                z_ground_ego_m=z_g_i,
                back_dist_m=float(cc_cfg["back_dist_m"]),
                lookahead_dist_m=float(cc_cfg["lookahead_dist_m"]),
                target_height_above_ground_m=float(cc_cfg["target_height_above_ground_m"]),
                lateral_offset_m=float(cc_cfg.get("lateral_offset_m", 0.0)),
            )
            T_e_c_causal_list.append(T_e_c)
            target_ego = np.array(
                [
                    float(cc_cfg["lookahead_dist_m"]),
                    0.0,
                    z_g_i + float(cc_cfg["target_height_above_ground_m"]),
                ],
                dtype=np.float64,
            )
            uv_t, depth_t, valid_t = project_points_opencv(
                chase_intr.K, invert_se3(T_e_c), target_ego[None, :], chase_intr.width, chase_intr.height
            )
            assert bool(valid_t[0])
            err_px = float(np.linalg.norm(uv_t[0] - np.array([chase_intr.cx, chase_intr.cy])))
            max_principal_err_px = max(max_principal_err_px, err_px)
            target_depths.append(float(depth_t[0]))

        T_e_c_seq = np.stack(T_e_c_causal_list, axis=0)
        T_g_c_seq = T_global_from_ego_seq @ T_e_c_seq
        T_c_g_seq = np.stack([invert_se3(T) for T in T_g_c_seq], axis=0)

        # Also store offline reference poses clearly tagged as offline_ref_only
        T_e_c_offline = build_chase_camera_ego_pose(
            height_above_ground_m=h,
            z_ground_ego_m=z_ground_offline_med,
            back_dist_m=float(cc_cfg["back_dist_m"]),
            lookahead_dist_m=float(cc_cfg["lookahead_dist_m"]),
            target_height_above_ground_m=float(cc_cfg["target_height_above_ground_m"]),
            lateral_offset_m=float(cc_cfg.get("lateral_offset_m", 0.0)),
        )
        T_g_c_off, T_c_g_off = compute_chase_camera_trajectory(T_global_from_ego_seq, T_e_c_offline)

        npz_payload[f"T_ego_from_cam_{tag}"] = T_e_c_seq
        npz_payload[f"T_global_from_cam_{tag}"] = T_g_c_seq
        npz_payload[f"T_cam_from_global_{tag}"] = T_c_g_seq
        npz_payload[f"T_global_from_cam_offline_ref_{tag}"] = T_g_c_off
        npz_payload[f"T_cam_from_global_offline_ref_{tag}"] = T_c_g_off

        chase_poses_ego_preview[h] = T_e_c_seq[0]
        z_axis_ego = T_e_c_seq[0, :3, 2]
        pitch_deg = float(np.degrees(np.arcsin(np.clip(z_axis_ego[2], -1.0, 1.0))))
        chase_summary[tag] = {
            "height_above_ground_m": h,
            "ground_reference_mode": "causal_running_median",
            "z_in_ego_frame_min_m": round(float(np.min(T_e_c_seq[:, 2, 3])), 4),
            "z_in_ego_frame_max_m": round(float(np.max(T_e_c_seq[:, 2, 3])), 4),
            "pitch_deg": round(pitch_deg, 3),
            "target_depth_m": round(float(np.mean(target_depths)), 4),
            "max_target_principal_point_err_px": max_principal_err_px,
            "target_in_bounds": True,
        }

    legacy_dir = legacy_dir_override or au_cfg.get("legacy_lidar_pose_dir")
    legacy_audit = audit_legacy_lidar_poses(
        legacy_dir=Path(legacy_dir) if legacy_dir else None,
        raw_lidar_global_seq=T_global_from_lidar_seq,
        lidar_height_above_ground_m=lidar_height_above_ground_m,
    )

    real_cameras_info: dict[str, Any] = {}
    for ch in CAMERA_CHANNELS:
        sd0 = ref_kf0.sensors[ch]
        calib = sd0.calibrated_sensor
        assert calib.camera_intrinsic is not None
        hfov, vfov = fov_from_intrinsics(calib.camera_intrinsic, sd0.width, sd0.height)
        T_e_c = calib.T_ego_from_sensor
        real_cameras_info[ch] = {
            "width": sd0.width,
            "height": sd0.height,
            "hfov_deg": round(hfov, 3),
            "vfov_deg": round(vfov, 3),
            "K": calib.camera_intrinsic.tolist(),
            "translation_in_ego_m": calib.translation.tolist(),
            "height_above_estimated_ground_m": round(float(calib.translation[2] - z_ground_causal_med), 4),
            "rotation_wxyz": calib.rotation_wxyz.tolist(),
            "optical_axis_in_ego": T_e_c[:3, 2].tolist(),
            "T_ego_from_cam": T_e_c.tolist(),
            "T_cam_from_ego": invert_se3(T_e_c).tolist(),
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
        "causal_ground_z_median_m": round(z_ground_causal_med, 5),
        "offline_ground_z_median_ref_only_m": round(z_ground_offline_med, 5),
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

    timestamp_sync_summary: dict[str, Any] = {
        "render_target_anchor": "LIDAR_TOP sample_data timestamp",
        "keyframe_rate_note": "39 keyframes represent 2 Hz nuScenes keyframe smoke test, NOT 10 Hz geometry update rate.",
        "max_inter_sensor_spread_ms": round(float(np.max(max_sensor_spread_ms_list)), 3),
        "median_inter_sensor_spread_ms": round(float(np.median(max_sensor_spread_ms_list)), 3),
        "warn_threshold_ms": float(au_cfg["max_sensor_dt_warn_ms"]),
        "per_channel_raw_keyframe_dt_vs_target_ms": {},
        "per_channel_strict_causal_dt_vs_target_ms": {},
    }
    for ch in AUDIT_CHANNELS:
        arr_raw = np.asarray(sensor_dt_ms_by_ch[ch], dtype=np.float64)
        timestamp_sync_summary["per_channel_raw_keyframe_dt_vs_target_ms"][ch] = {
            "mean_ms": round(float(np.mean(arr_raw)), 3),
            "min_ms": round(float(np.min(arr_raw)), 3),
            "max_ms": round(float(np.max(arr_raw)), 3),
            "future_count_gt_target": int(np.count_nonzero(arr_raw > 0.0)),
        }
        arr_c = np.asarray(causal_dt_ms_by_ch[ch], dtype=np.float64)
        timestamp_sync_summary["per_channel_strict_causal_dt_vs_target_ms"][ch] = {
            "available_frames": int(arr_c.size),
            "stepback_count": int(causal_stepback_counts[ch]),
            "mean_ms": round(float(np.mean(arr_c)), 3) if arr_c.size else None,
            "min_ms": round(float(np.min(arr_c)), 3) if arr_c.size else None,
            "max_ms": round(float(np.max(arr_c)), 3) if arr_c.size else None,
        }

    all_cams_see_lidar = all(int(np.min(cam_proj_counts[ch])) > 50 for ch in CAMERA_CHANNELS)
    se3_ok = (max_se3_ortho_err < 1e-6) and (max_se3_det_err < 1e-6) and (max_quat_norm_err < 1e-5)
    roundtrip_ok = (max_roundtrip_mat_err < roundtrip_tol) and (max_roundtrip_pt_err < roundtrip_tol)
    causal_avail_ok = bool(np.all(causal_available_mask))
    chase_ok = all(c["max_target_principal_point_err_px"] < 1e-6 for c in chase_summary.values())
    overall_pass = bool(se3_ok and roundtrip_ok and all_cams_see_lidar and causal_avail_ok and chase_ok)

    lidar_ego_rot_angle_deg = rotation_angle_deg(
        calib_by_channel[LIDAR_CHANNEL].T_ego_from_sensor[:3, :3], np.eye(3)
    )

    source_counts: dict[str, int] = {}
    for src in causal_sources:
        source_counts[src] = source_counts.get(src, 0) + 1

    calibration_report = {
        "gate": "Gate A — Coordinate & Calibration Audit (P1 Patched: Causal Ground & Timestamps)",
        "overall_status": "PASS" if overall_pass else "WARN_OR_FAIL",
        "checks": {
            "se3_and_quaternion_valid": se3_ok,
            "roundtrip_within_tol": roundtrip_ok,
            "all_6_cameras_lidar_projection_sanity": all_cams_see_lidar,
            "causal_ground_available_all_frames": causal_avail_ok,
            "chase_camera_lookat_exact": chase_ok,
        },
        "dataset": {
            "dataroot": str(loader.dataroot),
            "version": loader.version,
            "scene_name": scene.name,
            "scene_token": scene.token,
            "scene_description": scene.description,
            "keyframe_count": num_frames,
            "keyframe_rate_hz_nominal": 2.0,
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
            "causal_mode": "causal_running_median",
            "causal_accepted_frames": int(np.count_nonzero(causal_accepted_mask)),
            "causal_rejected_frames": int(np.count_nonzero(~causal_accepted_mask)),
            "causal_source_counts": source_counts,
            "z_ground_causal_min_m": round(float(np.nanmin(z_ground_causal)), 5),
            "z_ground_causal_median_m": round(z_ground_causal_med, 5),
            "z_ground_causal_max_m": round(float(np.nanmax(z_ground_causal)), 5),
            "z_ground_raw_min_m": round(float(np.nanmin(z_ground_raw)), 5),
            "z_ground_raw_max_m": round(float(np.nanmax(z_ground_raw)), 5),
            "rmse_median_m": round(float(np.nanmedian(rmse_per_frame)), 5),
            "rmse_max_m": round(float(np.nanmax(rmse_per_frame)), 5),
            "tilt_median_deg": round(float(np.nanmedian(tilt_per_frame)), 4),
            "tilt_max_deg": round(float(np.nanmax(tilt_per_frame)), 4),
            "lidar_z_in_ego_m": round(lidar_z_ego, 4),
            "lidar_height_above_causal_ground_m": round(lidar_height_above_ground_m, 4),
            "offline_scene_median_reference_only": offline_ref,
        },
        "chase_cameras": chase_summary,
        "legacy_comparison": legacy_audit,
    }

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
                "sample_timestamp_us",
                "lidar_timestamp_us",
                "render_target_timestamp_us",
                "rel_time_s",
                "ego_x_m",
                "ego_y_m",
                "ego_z_m",
                "ego_yaw_deg",
                "speed_mps",
                "sensor_spread_ms",
                "z_ground_raw_m",
                "ground_raw_nx",
                "ground_raw_ny",
                "ground_raw_nz",
                "ground_raw_d",
                "ground_roi_pts",
                "ground_inliers",
                "ground_inlier_ratio",
                "ground_rmse_m",
                "ground_tilt_deg",
                "ground_raw_confident",
                "z_ground_causal_m",
                "ground_causal_nx",
                "ground_causal_ny",
                "ground_causal_nz",
                "ground_causal_d",
                "ground_causal_accepted",
                "ground_causal_source",
                "ground_reject_reason",
                "lidar_h_above_causal_ground_m",
                "max_roundtrip_err",
            ]
        )
        for i in range(num_frames):
            gp = raw_gp_list[i]
            cs = causal_gp_list[i]
            writer.writerow(
                [
                    i,
                    sample_tokens_list[i],
                    int(sample_timestamps_us[i]),
                    int(lidar_timestamps_us[i]),
                    int(render_target_timestamps_us[i]),
                    f"{timestamps_s[i]:.6f}",
                    f"{ego_xyz[i, 0]:.6f}",
                    f"{ego_xyz[i, 1]:.6f}",
                    f"{ego_xyz[i, 2]:.6f}",
                    f"{ego_yaws_deg[i]:.4f}",
                    f"{speeds_mps[i]:.4f}",
                    f"{max_sensor_spread_ms_list[i]:.3f}",
                    f"{gp.z_ground_ego_m:.5f}",
                    f"{gp.normal[0]:.6f}",
                    f"{gp.normal[1]:.6f}",
                    f"{gp.normal[2]:.6f}",
                    f"{gp.d:.6f}",
                    gp.roi_points,
                    gp.inlier_count,
                    f"{gp.inlier_ratio:.4f}",
                    f"{gp.rmse_m:.5f}",
                    f"{gp.tilt_deg:.4f}",
                    int(gp.raw_confident),
                    f"{cs.z_ground_ego_m:.5f}",
                    f"{cs.normal[0]:.6f}",
                    f"{cs.normal[1]:.6f}",
                    f"{cs.normal[2]:.6f}",
                    f"{cs.d:.6f}",
                    int(cs.accepted_current),
                    cs.source,
                    cs.reject_reason,
                    f"{lidar_z_ego - cs.z_ground_ego_m:.5f}",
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
        z_ground_ref_m=z_ground_causal_med,
        chase_poses_ego=chase_poses_ego_preview,
        lookahead_dist_m=float(cc_cfg["lookahead_dist_m"]),
        target_height_above_ground_m=float(cc_cfg["target_height_above_ground_m"]),
    )
    plot_height_audit(
        out_path=out_dir / "height_audit.png",
        scene_name=scene.name,
        frame_indices=np.arange(num_frames),
        z_ground_raw=z_ground_raw,
        z_ground_causal=z_ground_causal,
        z_ground_offline_median=z_ground_offline_med,
        causal_accepted_mask=causal_accepted_mask,
        lidar_z_ego=lidar_z_ego,
        rmse_per_frame=rmse_per_frame,
        inlier_ratio_per_frame=inlier_ratio_per_frame,
        heights_m=heights_m,
    )

    lines = [
        "======================================================================",
        "OPEN REALITY VIEW — PHASE 1.5 / GATE A (P1 PATCHED CAUSAL AUDIT)",
        "======================================================================",
        f"Overall Status      : {'PASS' if overall_pass else 'WARN / FAIL'}",
        f"Dataset             : {loader.version} @ {loader.dataroot}",
        f"Scene               : {scene.name} (token={scene.token})",
        f"Keyframes (2 Hz)    : {num_frames} frames (2 Hz smoke test, NOT 10 Hz update rate)",
        f"Duration / Distance : {timestamps_s[-1]:.2f}s | {calibration_report['dataset']['trajectory_length_m']:.2f}m | speed mean={np.mean(speeds_mps):.2f} m/s",
        "",
        "--- 1. SE(3), Quaternion & Round-Trip Integrity ---",
        f"  Max quaternion norm error : {max_quat_norm_err:.3e}",
        f"  Max SO(3) ortho error     : {max_se3_ortho_err:.3e}",
        f"  Max SO(3) det error       : {max_se3_det_err:.3e}",
        f"  Max round-trip error      : {max_roundtrip_mat_err:.3e} (tol={roundtrip_tol:.1e})",
        "",
        "--- 2. Strict Causal Sensor Timestamp Audit (<= render_target_ts = lidar_ts) ---",
    ]
    for ch in CAMERA_CHANNELS:
        raw_dt = timestamp_sync_summary["per_channel_raw_keyframe_dt_vs_target_ms"][ch]
        cau_dt = timestamp_sync_summary["per_channel_strict_causal_dt_vs_target_ms"][ch]
        lines.append(
            f"  {ch:<16}: raw_kf max={raw_dt['max_ms']:+6.2f}ms (future={raw_dt['future_count_gt_target']:>2}) | "
            f"causal stepbacks={cau_dt['stepback_count']:>2} | causal range=[{cau_dt['min_ms']:+6.2f}, {cau_dt['max_ms']:+6.2f}]ms"
        )

    lines += [
        "",
        "--- 3. Causal Ground Plane Tracker vs. Offline Reference ---",
        f"  Causal accepted / total   : {int(np.count_nonzero(causal_accepted_mask))}/{num_frames} | source_counts={source_counts}",
        f"  Causal z_ground range     : [{float(np.nanmin(z_ground_causal)):+.5f}, {float(np.nanmax(z_ground_causal)):+.5f}] m (median={z_ground_causal_med:+.5f} m)",
        f"  Raw RANSAC z_ground range : [{float(np.nanmin(z_ground_raw)):+.5f}, {float(np.nanmax(z_ground_raw)):+.5f}] m",
        f"  Offline median (ref only) : {z_ground_offline_med:+.5f} m (NEVER used in causal benchmark)",
        f"  LIDAR_TOP above road      : {lidar_height_above_ground_m:.3f} m",
        "",
        "--- 4. Causal Chase-Camera Configurations ---",
    ]
    for h in heights_m:
        tag = f"h_{h:.1f}".replace(".", "p")
        cs = chase_summary[tag]
        lines.append(
            f"  h={h:.1f}m -> z_ego in [{cs['z_in_ego_frame_min_m']:+.4f}, {cs['z_in_ego_frame_max_m']:+.4f}]m | "
            f"pitch={cs['pitch_deg']:+.2f} deg | max_principal_err={cs['max_target_principal_point_err_px']:.2e} px"
        )
    lines.append("======================================================================")

    summary_text = "\n".join(lines) + "\n"
    (out_dir / "summary.txt").write_text(summary_text, encoding="utf-8")
    print(summary_text)
    return out_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gate A (P1 Patched): Raw nuScenes Coordinate & Calibration Audit.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--dataroot", type=str, default=None)
    parser.add_argument("--scene", type=str, default=None)
    parser.add_argument("--legacy_lidar_pose_dir", type=str, default=None)
    parser.add_argument("--out_dir", type=str, default=None)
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