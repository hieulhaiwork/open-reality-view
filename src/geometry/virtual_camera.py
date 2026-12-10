from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.geometry.transforms import invert_se3, make_se3, transform_points, validate_se3


@dataclass(frozen=True)
class CameraIntrinsics:
    width: int
    height: int
    K: np.ndarray        # (3, 3) float64
    fx: float
    fy: float
    cx: float
    cy: float
    hfov_deg: float
    vfov_deg: float


def build_intrinsics_from_hfov(width: int, height: int, hfov_deg: float) -> CameraIntrinsics:
    """Build pinhole intrinsics with square pixels (fx == fy) from horizontal FOV."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions: {width}x{height}")
    if not (1.0 < hfov_deg < 179.0):
        raise ValueError(f"Invalid hfov_deg: {hfov_deg}")

    hfov_rad = np.radians(hfov_deg)
    fx = float((width * 0.5) / np.tan(hfov_rad * 0.5))
    fy = fx
    cx = float(width * 0.5)
    cy = float(height * 0.5)
    vfov_deg = float(np.degrees(2.0 * np.arctan((height * 0.5) / fy)))

    K = np.array(
        [
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return CameraIntrinsics(
        width=int(width),
        height=int(height),
        K=K,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        hfov_deg=float(hfov_deg),
        vfov_deg=vfov_deg,
    )


def fov_from_intrinsics(K: np.ndarray, width: int, height: int) -> tuple[float, float]:
    """Compute (hfov_deg, vfov_deg) from a 3x3 intrinsic matrix and image size."""
    fx = float(K[0, 0])
    fy = float(K[1, 1])
    hfov = float(np.degrees(2.0 * np.arctan((width * 0.5) / fx)))
    vfov = float(np.degrees(2.0 * np.arctan((height * 0.5) / fy)))
    return hfov, vfov


def build_chase_camera_ego_pose(
    height_above_ground_m: float,
    z_ground_ego_m: float,
    back_dist_m: float = 4.0,
    lookahead_dist_m: float = 12.0,
    target_height_above_ground_m: float = 1.0,
    lateral_offset_m: float = 0.0,
) -> np.ndarray:
    """
    Build a right-handed OpenCV camera-to-ego SE(3) matrix (T_ego_from_cam) in nuScenes Ego frame
    (FLU: +X forward, +Y left, +Z up).

    OpenCV camera convention:
      +X_cam = right
      +Y_cam = down
      +Z_cam = forward (optical axis toward target)

    Camera Z in Ego frame is explicitly anchored to the estimated local road plane:
      z_cam_ego = z_ground_ego_m + height_above_ground_m
    """
    pos_ego = np.array(
        [
            -float(back_dist_m),
            float(lateral_offset_m),
            float(z_ground_ego_m) + float(height_above_ground_m),
        ],
        dtype=np.float64,
    )
    target_ego = np.array(
        [
            float(lookahead_dist_m),
            0.0,
            float(z_ground_ego_m) + float(target_height_above_ground_m),
        ],
        dtype=np.float64,
    )

    forward = target_ego - pos_ego
    fwd_norm = float(np.linalg.norm(forward))
    if fwd_norm < 1e-6:
        raise ValueError("Chase camera position and look-at target coincide.")
    z_cam = forward / fwd_norm

    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    x_cam_raw = np.cross(z_cam, world_up)
    x_norm = float(np.linalg.norm(x_cam_raw))
    if x_norm < 1e-6:
        raise ValueError("Chase camera optical axis is parallel to Ego +Z axis.")
    x_cam = x_cam_raw / x_norm
    y_cam = np.cross(z_cam, x_cam)
    y_cam /= float(np.linalg.norm(y_cam))

    # Columns of R_ego_from_cam are the camera axes expressed in Ego coordinates
    R_ego_from_cam = np.column_stack([x_cam, y_cam, z_cam])
    T_ego_from_cam = make_se3(R_ego_from_cam, pos_ego)

    check = validate_se3(T_ego_from_cam, atol=1e-9)
    if not check["is_valid"]:
        raise RuntimeError(f"Generated invalid chase-camera SE(3): {check}")
    return T_ego_from_cam


def project_points_opencv(
    K: np.ndarray,
    T_cam_from_src: np.ndarray,
    points_src: np.ndarray,
    width: int,
    height: int,
    min_depth: float = 0.1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Project (N, 3) 3D points from source frame into an OpenCV pinhole camera.

    Returns:
      uv: (N, 2) pixel coordinates (u, v); invalid depth entries are NaN
      depths: (N,) camera-frame Z depth
      in_bounds_mask: (N,) bool mask where depth > min_depth and 0 <= u < width and 0 <= v < height
    """
    pts_cam = transform_points(T_cam_from_src, points_src)
    depths = pts_cam[:, 2]
    front_mask = depths > float(min_depth)

    uv = np.full((pts_cam.shape[0], 2), np.nan, dtype=np.float64)
    if np.any(front_mask):
        pts_front = pts_cam[front_mask]
        proj = pts_front @ K.T
        uv_front = proj[:, :2] / proj[:, 2:3]
        uv[front_mask] = uv_front

    in_bounds = (
        front_mask
        & (uv[:, 0] >= 0.0)
        & (uv[:, 0] < float(width))
        & (uv[:, 1] >= 0.0)
        & (uv[:, 1] < float(height))
    )
    return uv, depths, in_bounds


def compute_chase_camera_trajectory(
    T_global_from_ego_seq: np.ndarray,
    T_ego_from_chase: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Given (T, 4, 4) ego-to-global poses and a fixed (4, 4) chase-camera-to-ego pose,
    return (T_global_from_cam_seq, T_cam_from_global_seq).
    """
    T_global_from_cam = T_global_from_ego_seq @ T_ego_from_chase[None, :, :]
    T_cam_from_global = np.stack([invert_se3(T) for T in T_global_from_cam], axis=0)
    return T_global_from_cam, T_cam_from_global