from __future__ import annotations

import numpy as np
import pytest

from src.datasets.nuscenes_loader import CalibratedSensorRecord, EgoPoseRecord, SensorSampleData
from src.experiments.gate_d1a_joint_validation import compute_visibility_aware_eligible_holes
from src.geometry.reprojection import PointCloudBundle
from src.geometry.surfel_map import LocalSurfelCache, SurfelCacheConfig
from src.geometry.virtual_camera import build_chase_camera_ego_pose, build_intrinsics_from_hfov


def test_visibility_aware_eligible_holes_separates_frustum_from_occluded() -> None:
    intr = build_intrinsics_from_hfov(160, 90, 70.0)
    T_ego_cam = build_chase_camera_ego_pose(
        height_above_ground_m=1.5, z_ground_ego_m=0.0, back_dist_m=0.0, lookahead_dist_m=20.0, target_height_above_ground_m=1.5
    )
    sd = SensorSampleData(
        token="sd", sample_token="s", channel="CAM_FRONT", modality="camera",
        timestamp_us=0, filename="x.jpg", is_key_frame=True, width=160, height=90,
        next_token="", prev_token="",
        calibrated_sensor=CalibratedSensorRecord(
            token="c", sensor_token="st", channel="CAM_FRONT", modality="camera",
            translation=T_ego_cam[:3, 3], rotation_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
            T_ego_from_sensor=T_ego_cam, camera_intrinsic=intr.K,
        ),
        ego_pose=EgoPoseRecord(
            token="e", timestamp_us=0, translation=np.zeros(3),
            rotation_wxyz=np.array([1.0, 0.0, 0.0, 0.0]), T_global_from_ego=np.eye(4),
        ),
    )

    # Past depth map shows a wall at 10.0m everywhere
    past_depth = np.full((90, 160), 10.0, dtype=np.float32)
    # Point 0 at x=9.8m (visible on wall), Point 1 at x=16.0m (in frustum, but OCCLUDED behind wall at 10.0m!)
    pts = np.array([[9.8, 0.0, 1.5], [16.0, 0.0, 1.5]], dtype=np.float64)

    fru, vis = compute_visibility_aware_eligible_holes(
        pts, [{"CAM_FRONT": sd}], [{"CAM_FRONT": past_depth}], ("CAM_FRONT",),
        vis_abs_tol_m=0.50, vis_rel_tol=0.10,
    )
    assert list(fru) == [True, True]
    assert list(vis) == [True, False]


def test_surfel_cache_equal_footprint_vs_voxel_radius_export() -> None:
    cfg = SurfelCacheConfig(voxel_size_m=0.20, spatial_radius_m=30.0, max_static_insert_depth_m=30.0)
    cache = LocalSurfelCache(cfg, origin_global=np.zeros(3))
    b = PointCloudBundle(
        variant="t",
        points_global=np.array([[5.0, 0.0, 0.0]], dtype=np.float64),
        rgb_bgr=np.array([[10, 20, 30]], dtype=np.uint8),
        source_cam_id=np.array([0], dtype=np.int8),
        confidence=np.array([0.9], dtype=np.float32),
        physical_radius_m=np.array([0.005], dtype=np.float32),
        allow_splat=np.array([True], dtype=bool),
        is_sky_proxy=np.array([False], dtype=bool),
        ego_self_points_excluded=0,
        total_raw_points_before_filter=1,
        per_cam_point_counts={"CAM_FRONT": 1},
        extra_stats={},
    )
    cache.insert(b, frame_idx=0, timestamp_us=0, ego_xyz_global=np.zeros(3))
    b_eq, _ = cache.export_window_bundle(1, 500_000, 1, use_voxel_radius=False)
    b_vr, _ = cache.export_window_bundle(1, 500_000, 1, use_voxel_radius=True)
    assert b_eq.physical_radius_m[0] == pytest.approx(0.005, abs=1e-6)
    assert b_vr.physical_radius_m[0] == pytest.approx(0.10, abs=1e-6)