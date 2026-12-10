from __future__ import annotations

import numpy as np
import pytest

from src.experiments.gate_c5_depth_benchmark import compute_binned_metrics, sample_depth_at_anchors
from src.geometry.depth import compute_depth_error_metrics, z_depth_to_euclidean_range
from src.geometry.projection import EgoBBox
from src.geometry.reprojection import PointCloudBundle
from src.geometry.virtual_camera import build_chase_camera_ego_pose, build_intrinsics_from_hfov
from src.models.metric3d import (
    compute_metric3d_preprocess_plan,
    preprocess_metric3d_image,
    unpad_and_scale_metric3d_depth,
)
from src.rendering.point_renderer import PointCloudRenderer


def test_metric3d_canonical_to_real_conversion_heterogeneous_cameras() -> None:
    # nuScenes CAM_FRONT (fx=1266.4) vs CAM_BACK (fx=809.2) on 1600x900
    K_front = np.array([[1266.4, 0.0, 816.0], [0.0, 1266.4, 491.0], [0.0, 0.0, 1.0]])
    K_back = np.array([[809.2, 0.0, 829.0], [0.0, 809.2, 481.0], [0.0, 0.0, 1.0]])

    plan_f = compute_metric3d_preprocess_plan(900, 1600, 616, 1064, K_front, canonical_focal=1000.0)
    plan_b = compute_metric3d_preprocess_plan(900, 1600, 616, 1064, K_back, canonical_focal=1000.0)

    # Same 1600x900 image -> identical resize/pad geometry, DIFFERENT canonical_to_real_scale
    assert plan_f["resized_hw"] == plan_b["resized_hw"] == (598, 1064)
    assert plan_f["pad_tblr"] == (9, 9, 0, 0)
    expected_ratio = 1266.4 / 809.2
    assert (plan_f["canonical_to_real_scale"] / plan_b["canonical_to_real_scale"]) == pytest.approx(
        expected_ratio, rel=1e-4
    )

    # Preprocess + unpad roundtrip with constant canonical depth 10.0m
    dummy_bgr = np.full((900, 1600, 3), 120, dtype=np.uint8)
    chw, plan = preprocess_metric3d_image(dummy_bgr, K_front, input_height=616, input_width=1064)
    assert chw.shape == (3, 616, 1064)
    pred_can = np.full((616, 1064), 10.0, dtype=np.float32)
    metric_z = unpad_and_scale_metric3d_depth(pred_can, plan, work_height=288, work_width=512)
    assert metric_z.shape == (288, 512)
    np.testing.assert_allclose(metric_z, 10.0 * plan["canonical_to_real_scale"], rtol=1e-5)


def test_common_validity_mask_and_depth_bins_and_z_vs_range() -> None:
    d_cand1 = np.full((64, 64), 15.0, dtype=np.float32)
    d_cand2 = np.full((64, 64), 15.0, dtype=np.float32)
    d_cand1[10, 10] = np.nan  # Invalid only in cand1
    d_cand2[20, 20] = -1.0    # Invalid only in cand2

    uv = np.array([[10.0, 10.0], [20.0, 20.0], [30.0, 30.0], [40.0, 40.0]])
    p1, v1 = sample_depth_at_anchors(d_cand1, uv)
    p2, v2 = sample_depth_at_anchors(d_cand2, uv)
    common = v1 & v2
    assert list(common) == [False, False, True, True]

    # Verify depth bins partition strictly
    z_gt = np.array([2.5, 7.0, 15.0, 30.0, 55.0])
    z_pr = np.array([2.5, 7.7, 13.5, 33.0, 60.5])
    bins = [[1.5, 5.0], [5.0, 10.0], [10.0, 20.0], [20.0, 40.0], [40.0, 70.0]]
    res = compute_binned_metrics(z_pr, z_gt, bins)
    assert sum(v["count"] for v in res.values()) == 5
    assert res["1.5-5.0m"]["abs_rel"] == pytest.approx(0.0, abs=1e-6)
    assert res["5.0-10.0m"]["abs_rel"] == pytest.approx(0.10, abs=1e-5)

    # Disambiguate optical Z-depth vs Euclidean range for off-axis wide-FOV points
    K = np.array([[250.0, 0.0, 256.0], [0.0, 250.0, 144.0], [0.0, 0.0, 1.0]])
    u_off = np.array([50.0, 460.0])
    v_off = np.array([40.0, 240.0])
    z_true = np.array([10.0, 20.0])
    r_true = z_depth_to_euclidean_range(z_true, K, u_off, v_off)
    assert compute_depth_error_metrics(z_true, z_true)["abs_rel"] == 0.0
    assert compute_depth_error_metrics(z_true, r_true)["abs_rel"] > 0.20


def test_deterministic_nearest_depth_zbuffer_collisions() -> None:
    """Required Technical Check #6: verify deterministic nearest-depth selection on pixel collisions."""
    intr = build_intrinsics_from_hfov(160, 90, 75.0)
    T_ego_chase = build_chase_camera_ego_pose(height_above_ground_m=2.6, z_ground_ego_m=0.0)
    renderer = PointCloudRenderer(intr=intr, ego_bbox=EgoBBox())

    orig = T_ego_chase[:3, 3]
    # Aim at exact pixel center (80.5, 45.5) so all 3 points collide inside pixel (80, 45)
    # with exact optical-axis Z-depths 10.0m and 18.0m (avoiding integer-boundary float jitter).
    dir_cam = np.array(
        [(80.5 - intr.cx) / intr.fx, (45.5 - intr.cy) / intr.fy, 1.0],
        dtype=np.float64,
    )
    ray = T_ego_chase[:3, :3] @ dir_cam

    # 3 colliding points on the exact same pixel: two equal nearest (10.0m) and one farther (18.0m)
    p_far = orig + 18.0 * ray
    p_near_a = orig + 10.0 * ray
    p_near_b = orig + 10.0 * ray

    # Order 1: [far, near_a (RED), near_b (GREEN)] -> near_a (lower index) must win
    b1 = PointCloudBundle(
        variant="test",
        points_global=np.stack([p_far, p_near_a, p_near_b], axis=0),
        rgb_bgr=np.array([[255, 0, 0], [0, 0, 255], [0, 255, 0]], dtype=np.uint8),
        source_cam_id=np.array([0, 1, 2], dtype=np.int8),
        confidence=np.array([0.5, 0.9, 0.8], dtype=np.float32),
        physical_radius_m=np.array([0.05, 0.05, 0.05], dtype=np.float32),
        allow_splat=np.array([False, False, False], dtype=bool),
        is_sky_proxy=np.array([False, False, False], dtype=bool),
        ego_self_points_excluded=0,
        total_raw_points_before_filter=3,
        per_cam_point_counts={"CAM_FRONT": 3},
        extra_stats={},
    )
    # Order 2: [near_a (RED), far] -> near_a must still win regardless of input order
    b2 = PointCloudBundle(
        variant="test",
        points_global=np.stack([p_near_a, p_far], axis=0),
        rgb_bgr=np.array([[0, 0, 255], [255, 0, 0]], dtype=np.uint8),
        source_cam_id=np.array([1, 0], dtype=np.int8),
        confidence=np.array([0.9, 0.5], dtype=np.float32),
        physical_radius_m=np.array([0.05, 0.05], dtype=np.float32),
        allow_splat=np.array([False, False], dtype=bool),
        is_sky_proxy=np.array([False, False], dtype=bool),
        ego_self_points_excluded=0,
        total_raw_points_before_filter=2,
        per_cam_point_counts={"CAM_FRONT": 2},
        extra_stats={},
    )

    r1 = renderer.render(b1, np.eye(4), T_ego_chase, np.array([0.0, 0.0, 1.0]), 0.0, max_splat_radius_px=0)
    r2 = renderer.render(b2, np.eye(4), T_ego_chase, np.array([0.0, 0.0, 1.0]), 0.0, max_splat_radius_px=0)

    ys, xs = np.nonzero(r1.raw_point_mask)
    assert ys.size == 1
    np.testing.assert_array_equal(r1.rgb_bgr[ys[0], xs[0]], np.array([0, 0, 255], dtype=np.uint8))
    np.testing.assert_array_equal(r2.rgb_bgr[ys[0], xs[0]], np.array([0, 0, 255], dtype=np.uint8))
    assert r1.depth_z_m[ys[0], xs[0]] == pytest.approx(10.0, abs=1e-4)