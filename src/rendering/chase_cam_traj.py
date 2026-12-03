import argparse
from pathlib import Path

import numpy as np
import yaml

from src.adapters.nuscenes_meta import SceneMeta, load_drivestudio_scene_meta, make_dummy_scene_meta


def _normalize(v: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    if norm < 1e-8:
        raise ValueError("Cannot normalize near-zero vector.")
    return v / norm


def _snap_to_canonical_axis(vec: np.ndarray) -> np.ndarray:
    """Snap a nearly-axis-aligned direction vector to the closest signed basis axis."""
    idx = int(np.argmax(np.abs(vec)))
    axis = np.zeros(3, dtype=np.float64)
    axis[idx] = 1.0 if vec[idx] >= 0.0 else -1.0
    return axis


def infer_ego_basis(cam_front_c2e: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Infer canonical (forward, left, up) unit vectors in ego frame from OpenCV CAM_FRONT.
    OpenCV camera axes: +X right, +Y down, +Z forward.
    """
    fwd = _snap_to_canonical_axis(cam_front_c2e[:3, 2])
    up = _snap_to_canonical_axis(-cam_front_c2e[:3, 1])
    left = _normalize(np.cross(up, fwd))
    up = _normalize(np.cross(fwd, left))
    return fwd, left, up


def build_intrinsics(width: int, height: int, fov_x_deg: float) -> np.ndarray:
    fx = (width * 0.5) / np.tan(np.deg2rad(fov_x_deg) * 0.5)
    fy = fx
    cx = width * 0.5
    cy = height * 0.5
    return np.array(
        [
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def build_chase_c2e(
    ego_basis: tuple[np.ndarray, np.ndarray, np.ndarray],
    anchor_forward: float,
    back_dist: float,
    up_dist: float,
    look_ahead: float,
    target_z: float,
    yaw_deg: float = 0.0,
) -> np.ndarray:
    """Build 4x4 OpenCV camera-to-ego matrix for a 3rd-person chase camera."""
    fwd, left, up = ego_basis
    yaw = np.deg2rad(yaw_deg)

    anchor = anchor_forward * fwd
    cam_pos = anchor - (back_dist * np.cos(yaw)) * fwd + (back_dist * np.sin(yaw)) * left + up_dist * up
    target = look_ahead * fwd + target_z * up

    # OpenCV camera axes: +Z toward target, +X right, +Y down
    z_cam = _normalize(target - cam_pos)
    x_cam = _normalize(np.cross(z_cam, up))
    y_cam = _normalize(np.cross(z_cam, x_cam))

    c2e = np.eye(4, dtype=np.float64)
    c2e[:3, 0] = x_cam
    c2e[:3, 1] = y_cam
    c2e[:3, 2] = z_cam
    c2e[:3, 3] = cam_pos
    return c2e


def generate_chase_trajectory(
    meta: SceneMeta,
    cfg: dict,
    mode: str = "follow",
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """
    Generate per-frame chase-cam poses in world coordinates.
    Returns dict with keys: c2w (N,4,4), K (3,3), frame_indices (N,), timestamps (N,), yaw_degs (N,).
    """
    cam_cfg = cfg["camera"]
    off_cfg = cfg["chase_offset"]
    traj_cfg = cfg["trajectories"]

    K = build_intrinsics(cam_cfg["width"], cam_cfg["height"], cam_cfg["fov_x_deg"])
    ego_basis = infer_ego_basis(meta.cam_front_c2e)

    c2w_list, frame_idx_list, time_list, yaw_list = [], [], [], []
    T = meta.num_frames

    if mode == "follow":
        yaw_deg = float(traj_cfg["follow"]["yaw_deg"])
        c2e = build_chase_c2e(ego_basis, **off_cfg, yaw_deg=yaw_deg)
        for t in range(T):
            c2w_list.append(meta.ego_poses[t] @ c2e)
            frame_idx_list.append(t)
            time_list.append(meta.timestamps[t])
            yaw_list.append(yaw_deg)

    elif mode == "orbit":
        max_yaw = float(traj_cfg["orbit"]["max_yaw_deg"])
        cycles = float(traj_cfg["orbit"]["cycles"])
        for t in range(T):
            phase = 2.0 * np.pi * cycles * (t / max(T - 1, 1))
            yaw_deg = max_yaw * np.sin(phase)
            c2e = build_chase_c2e(ego_basis, **off_cfg, yaw_deg=yaw_deg)
            c2w_list.append(meta.ego_poses[t] @ c2e)
            frame_idx_list.append(t)
            time_list.append(meta.timestamps[t])
            yaw_list.append(yaw_deg)

    elif mode == "multi_aug":
        rng = np.random.default_rng(seed)
        aug_cfg = traj_cfg["multi_aug"]
        for yaw_deg in aug_cfg["yaw_list_deg"]:
            for t in range(T):
                h_jit = float(rng.uniform(-aug_cfg["height_jitter_m"], aug_cfg["height_jitter_m"]))
                d_jit = float(rng.uniform(-aug_cfg["dist_jitter_m"], aug_cfg["dist_jitter_m"]))
                c2e = build_chase_c2e(
                    ego_basis,
                    anchor_forward=off_cfg["anchor_forward"],
                    back_dist=off_cfg["back_dist"] + d_jit,
                    up_dist=off_cfg["up_dist"] + h_jit,
                    look_ahead=off_cfg["look_ahead"],
                    target_z=off_cfg["target_z"],
                    yaw_deg=float(yaw_deg),
                )
                c2w_list.append(meta.ego_poses[t] @ c2e)
                frame_idx_list.append(t)
                time_list.append(meta.timestamps[t])
                yaw_list.append(float(yaw_deg))
    else:
        raise ValueError(f"Unsupported trajectory mode: {mode}")

    return {
        "c2w": np.stack(c2w_list, axis=0).astype(np.float32),
        "K": K.astype(np.float32),
        "width": np.int32(cam_cfg["width"]),
        "height": np.int32(cam_cfg["height"]),
        "frame_indices": np.asarray(frame_idx_list, dtype=np.int32),
        "timestamps": np.asarray(time_list, dtype=np.float32),
        "yaw_degs": np.asarray(yaw_list, dtype=np.float32),
    }


def verify_trajectory(traj: dict[str, np.ndarray], meta: SceneMeta) -> None:
    """Strict geometric sanity checks before spending GPU compute."""
    c2w = traj["c2w"]
    for i in range(c2w.shape[0]):
        R = c2w[i, :3, :3]
        err = np.max(np.abs(R.T @ R - np.eye(3)))
        det = float(np.linalg.det(R))
        assert err < 1e-4, f"Non-orthonormal rotation at step {i}: max err={err}"
        assert abs(det - 1.0) < 1e-4, f"Invalid determinant at step {i}: det={det}"

    # Verify frame 0 camera is behind ego and looking roughly forward
    ego0 = meta.ego_poses[traj["frame_indices"][0]]
    fwd, _, up = infer_ego_basis(meta.cam_front_c2e)
    world_fwd = ego0[:3, :3] @ fwd
    world_up = ego0[:3, :3] @ up
    cam0_pos = c2w[0, :3, 3]
    cam0_z = c2w[0, :3, 2]
    cam0_y = c2w[0, :3, 1]

    rel_pos = cam0_pos - ego0[:3, 3]
    assert np.dot(rel_pos, world_fwd) < 0.0, "Chase camera is NOT behind ego!"
    assert np.dot(rel_pos, world_up) > 0.0, "Chase camera is NOT above ego!"
    assert np.dot(cam0_z, world_fwd) > 0.5, "Chase camera is NOT looking forward!"
    assert np.dot(cam0_y, world_up) < -0.5, "Chase camera is upside-down!"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/chase_cam.yaml"))
    parser.add_argument("--scene_dir", type=Path, default=None)
    parser.add_argument("--mode", choices=["follow", "orbit", "multi_aug"], default="orbit")
    parser.add_argument("--smoke_test", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.smoke_test or args.scene_dir is None:
        meta = make_dummy_scene_meta()
    else:
        meta = load_drivestudio_scene_meta(args.scene_dir)

    for mode in (["follow", "orbit", "multi_aug"] if args.smoke_test else [args.mode]):
        traj = generate_chase_trajectory(meta, cfg, mode=mode)
        verify_trajectory(traj, meta)
        print(
            f"[OK] mode={mode:9s} | frames={len(traj['c2w']):3d} | "
            f"res={traj['width']}x{traj['height']} | fx={traj['K'][0, 0]:.1f}"
        )


if __name__ == "__main__":
    main()