from __future__ import annotations

from typing import Iterable

import numpy as np


def normalize_quaternion_wxyz(q: np.ndarray | Iterable[float]) -> np.ndarray:
    """Normalize a scalar-first Hamilton quaternion [w, x, y, z]."""
    arr = np.asarray(q, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(arr))
    if norm < 1e-12:
        raise ValueError(f"Zero-norm quaternion encountered: {arr}")
    return arr / norm


def quat_wxyz_to_rotmat(q_wxyz: np.ndarray | Iterable[float]) -> np.ndarray:
    """
    Convert scalar-first Hamilton unit quaternion [w, x, y, z] (nuScenes / pyquaternion convention)
    to a 3x3 right-handed rotation matrix R in SO(3).
    """
    w, x, y, z = normalize_quaternion_wxyz(q_wxyz)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def rotmat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """
    Convert a 3x3 rotation matrix R in SO(3) to canonical scalar-first quaternion [w, x, y, z]
    with w >= 0 (Shepperd's method).
    """
    R = np.asarray(R, dtype=np.float64)
    if R.shape != (3, 3):
        raise ValueError(f"Expected 3x3 rotation matrix, got {R.shape}")

    trace = float(np.trace(R))
    if trace > 0.0:
        s = 2.0 * np.sqrt(trace + 1.0)
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s

    q = normalize_quaternion_wxyz(np.array([w, x, y, z], dtype=np.float64))
    if q[0] < 0.0:
        q = -q
    return q


def make_se3(R: np.ndarray, t: np.ndarray | Iterable[float]) -> np.ndarray:
    """Construct a 4x4 SE(3) homogeneous transform matrix."""
    R = np.asarray(R, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64).reshape(3)
    if R.shape != (3, 3):
        raise ValueError(f"Expected 3x3 rotation matrix, got {R.shape}")
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def se3_from_quat_t(
    q_wxyz: np.ndarray | Iterable[float],
    t: np.ndarray | Iterable[float],
) -> np.ndarray:
    """
    Construct T_dst_from_src in SE(3) from nuScenes [w, x, y, z] quaternion and translation [x, y, z]:
        p_dst = R @ p_src + t
    """
    return make_se3(quat_wxyz_to_rotmat(q_wxyz), t)


def invert_se3(T: np.ndarray) -> np.ndarray:
    """Analytically invert a rigid 4x4 SE(3) matrix."""
    T = np.asarray(T, dtype=np.float64)
    if T.shape != (4, 4):
        raise ValueError(f"Expected 4x4 matrix, got {T.shape}")
    R = T[:3, :3]
    t = T[:3, 3]
    T_inv = np.eye(4, dtype=np.float64)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -(R.T @ t)
    return T_inv


def transform_points(T_dst_from_src: np.ndarray, points_src: np.ndarray) -> np.ndarray:
    """Transform (N, 3) 3D points using a 4x4 SE(3) matrix."""
    pts = np.asarray(points_src, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"Expected (N, 3) points, got shape {pts.shape}")
    R = T_dst_from_src[:3, :3]
    t = T_dst_from_src[:3, 3]
    return pts @ R.T + t


def validate_se3(T: np.ndarray, atol: float = 1e-6) -> dict[str, float | bool]:
    """Check orthogonality, right-handedness (det == +1), and bottom row of a 4x4 SE(3) matrix."""
    T = np.asarray(T, dtype=np.float64)
    if T.shape != (4, 4):
        raise ValueError(f"Expected 4x4 matrix, got {T.shape}")
    R = T[:3, :3]
    ortho_err = float(np.max(np.abs(R.T @ R - np.eye(3, dtype=np.float64))))
    det = float(np.linalg.det(R))
    det_err = abs(det - 1.0)
    bottom_err = float(np.max(np.abs(T[3, :] - np.array([0.0, 0.0, 0.0, 1.0]))))
    finite_ok = bool(np.all(np.isfinite(T)))
    is_valid = bool(finite_ok and ortho_err <= atol and det_err <= atol and bottom_err <= atol)
    return {
        "is_valid": is_valid,
        "orthogonality_err": ortho_err,
        "det": det,
        "det_err": det_err,
        "bottom_row_err": bottom_err,
    }


def rotation_angle_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    """Compute geodesic angle in degrees between two SO(3) rotation matrices."""
    R_rel = np.asarray(R1, dtype=np.float64).T @ np.asarray(R2, dtype=np.float64)
    cos_val = float(np.clip((np.trace(R_rel) - 1.0) * 0.5, -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_val)))


def yaw_deg_from_rotmat(R: np.ndarray) -> float:
    """Extract yaw angle (rotation around +Z) in degrees from an Ego-to-Global rotation matrix."""
    return float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))


def se3_roundtrip_error(
    T_forward: np.ndarray,
    test_points: np.ndarray | None = None,
) -> dict[str, float]:
    """
    Measure matrix and 3D-point round-trip error for T_inv @ T and T @ T_inv.
    """
    T_inv = invert_se3(T_forward)
    eye = np.eye(4, dtype=np.float64)
    mat_err_left = float(np.max(np.abs(T_inv @ T_forward - eye)))
    mat_err_right = float(np.max(np.abs(T_forward @ T_inv - eye)))

    if test_points is None:
        test_points = np.array(
            [
                [0.0, 0.0, 0.0],
                [10.0, -3.5, 1.2],
                [-5.0, 8.2, -0.4],
                [45.0, 12.0, 3.0],
            ],
            dtype=np.float64,
        )
    pts_back = transform_points(T_inv, transform_points(T_forward, test_points))
    point_err = float(np.max(np.linalg.norm(pts_back - test_points, axis=1)))
    return {
        "matrix_max_err": max(mat_err_left, mat_err_right),
        "point_max_err_m": point_err,
    }