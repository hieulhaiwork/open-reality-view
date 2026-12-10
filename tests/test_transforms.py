from __future__ import annotations

import numpy as np
import pytest

from src.geometry.transforms import (
    invert_se3,
    normalize_quaternion_wxyz,
    quat_wxyz_to_rotmat,
    rotmat_to_quat_wxyz,
    se3_from_quat_t,
    se3_roundtrip_error,
    transform_points,
    validate_se3,
    yaw_deg_from_rotmat,
)
from src.geometry.virtual_camera import (
    build_chase_camera_ego_pose,
    build_intrinsics_from_hfov,
    project_points_opencv,
)


def test_hamilton_quaternion_90deg_axes() -> None:
    c = np.sqrt(0.5)
    # +90 deg around +Z maps +X -> +Y
    Rz = quat_wxyz_to_rotmat([c, 0.0, 0.0, c])
    np.testing.assert_allclose(Rz @ np.array([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0], atol=1e-12)
    assert yaw_deg_from_rotmat(Rz) == pytest.approx(90.0, abs=1e-9)

    # +90 deg around +X maps +Y -> +Z
    Rx = quat_wxyz_to_rotmat([c, c, 0.0, 0.0])
    np.testing.assert_allclose(Rx @ np.array([0.0, 1.0, 0.0]), [0.0, 0.0, 1.0], atol=1e-12)

    # +90 deg around +Y maps +Z -> +X
    Ry = quat_wxyz_to_rotmat([c, 0.0, c, 0.0])
    np.testing.assert_allclose(Ry @ np.array([0.0, 0.0, 1.0]), [1.0, 0.0, 0.0], atol=1e-12)


def test_quat_rotmat_roundtrip_random() -> None:
    rng = np.random.default_rng(123)
    for _ in range(50):
        q = normalize_quaternion_wxyz(rng.normal(size=4))
        R = quat_wxyz_to_rotmat(q)
        assert validate_se3(se3_from_quat_t(q, [1.0, -2.0, 3.0]), atol=1e-12)["is_valid"]
        q_back = rotmat_to_quat_wxyz(R)
        # q and -q represent the same SO(3) rotation
        assert abs(float(np.dot(q, q_back))) == pytest.approx(1.0, abs=1e-12)
        np.testing.assert_allclose(quat_wxyz_to_rotmat(q_back), R, atol=1e-12)


def test_se3_chain_roundtrip_precision() -> None:
    rng = np.random.default_rng(7)
    T_global_ego = se3_from_quat_t(rng.normal(size=4), [1024.5, -512.3, 12.7])
    T_ego_sensor = se3_from_quat_t(rng.normal(size=4), [1.72, 0.01, 1.54])
    T_global_sensor = T_global_ego @ T_ego_sensor

    pts = rng.uniform(-50.0, 50.0, size=(200, 3))
    rt = se3_roundtrip_error(T_global_sensor, test_points=pts)
    assert rt["matrix_max_err"] < 1e-12
    assert rt["point_max_err_m"] < 1e-11

    pts_global = transform_points(T_global_ego, transform_points(T_ego_sensor, pts))
    pts_global_direct = transform_points(T_global_sensor, pts)
    np.testing.assert_allclose(pts_global, pts_global_direct, atol=1e-11)


def test_validate_se3_rejects_reflection_and_shear() -> None:
    T_reflect = np.eye(4, dtype=np.float64)
    T_reflect[0, 0] = -1.0  # det = -1
    assert not validate_se3(T_reflect)["is_valid"]

    T_shear = np.eye(4, dtype=np.float64)
    T_shear[0, 1] = 0.05
    assert not validate_se3(T_shear)["is_valid"]


@pytest.mark.parametrize("z_ground", [-0.35, 0.0, 0.12])
@pytest.mark.parametrize("height_m", [2.2, 2.6, 3.2])
def test_chase_camera_geometry_and_projection_conventions(z_ground: float, height_m: float) -> None:
    back_dist = 4.0
    lookahead = 12.0
    target_h = 1.0

    intr = build_intrinsics_from_hfov(1024, 576, 75.0)
    T_ego_from_cam = build_chase_camera_ego_pose(
        height_above_ground_m=height_m,
        z_ground_ego_m=z_ground,
        back_dist_m=back_dist,
        lookahead_dist_m=lookahead,
        target_height_above_ground_m=target_h,
    )
    assert validate_se3(T_ego_from_cam, atol=1e-10)["is_valid"]

    # Height must be anchored strictly to z_ground, not assuming z_ego == 0
    assert T_ego_from_cam[2, 3] - z_ground == pytest.approx(height_m, abs=1e-12)
    assert T_ego_from_cam[0, 3] == pytest.approx(-back_dist, abs=1e-12)

    T_cam_from_ego = invert_se3(T_ego_from_cam)
    target = np.array([lookahead, 0.0, z_ground + target_h])
    pt_left = target + np.array([0.0, 2.0, 0.0])   # +Y_ego is LEFT -> u < cx
    pt_right = target + np.array([0.0, -2.0, 0.0]) # -Y_ego is RIGHT -> u > cx
    pt_up = target + np.array([0.0, 0.0, 2.0])     # +Z_ego is UP -> v < cy
    pt_down = target + np.array([0.0, 0.0, -1.0])  # -Z_ego is DOWN -> v > cy
    pt_behind = np.array([-10.0, 0.0, z_ground + height_m])

    pts = np.stack([target, pt_left, pt_right, pt_up, pt_down, pt_behind], axis=0)
    uv, depths, in_bounds = project_points_opencv(intr.K, T_cam_from_ego, pts, intr.width, intr.height)

    # Target projects exactly to principal point
    np.testing.assert_allclose(uv[0], [intr.cx, intr.cy], atol=1e-9)
    assert depths[0] > 0.0 and in_bounds[0]

    # OpenCV image-axis polarity checks
    assert uv[1, 0] < intr.cx and in_bounds[1]  # left
    assert uv[2, 0] > intr.cx and in_bounds[2]  # right
    assert uv[3, 1] < intr.cy and in_bounds[3]  # up
    assert uv[4, 1] > intr.cy and in_bounds[4]  # down
    assert depths[5] < 0.0 and not in_bounds[5]  # behind camera