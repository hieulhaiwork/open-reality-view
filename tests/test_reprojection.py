from __future__ import annotations

import numpy as np
import pytest

from src.geometry.depth import (
    compute_depth_error_metrics,
    detect_depth_discontinuities,
    euclidean_range_to_z_depth,
    fit_robust_metric_alignment,
    scale_intrinsics,
    source_view_lidar_occlusion_filter,
    spatial_disjoint_anchor_split,
    validate_depth_map,
    z_depth_to_euclidean_range,
)
from src.geometry.projection import EgoBBox
from src.geometry.reprojection import PointCloudBundle, filter_ego_self_points
from src.geometry.virtual_camera import build_chase_camera_ego_pose, build_intrinsics_from_hfov
from src.rendering.point_renderer import PointCloudRenderer


def test_scale_intrinsics_and_z_vs_euclidean_range() -> None:
    K_src = np.array([[1200.0, 0.0, 800.0], [0.0, 1200.0, 450.0], [0.0, 0.0, 1.0]])
    K_dst = scale_intrinsics(K_src, 1600, 900, 512, 288)
    assert K_dst[0, 0] == pytest.approx(1200.0 * 512.0 / 1600.0, abs=1e-9)
    assert K_dst[0, 2] == pytest.approx(800.0 * 512.0 / 1600.0, abs=1e-9)
    assert K_dst[1, 2] == pytest.approx(450.0 * 288.0 / 900.0, abs=1e-9)

    # Point off the optical axis: Euclidean range must be strictly > optical-axis Z-depth
    u = np.array([K_dst[0, 2], K_dst[0, 2] + K_dst[0, 0]])  # center & 45 deg right
    v = np.array([K_dst[1, 2], K_dst[1, 2]])
    z = np.array([10.0, 10.0])
    rng = z_depth_to_euclidean_range(z, K_dst, u, v)
    assert rng[0] == pytest.approx(10.0, abs=1e-12)
    assert rng[1] == pytest.approx(10.0 * np.sqrt(2.0), abs=1e-12)
    z_back = euclidean_range_to_z_depth(rng, K_dst, u, v)
    np.testing.assert_allclose(z_back, z, atol=1e-12)


def test_validate_depth_and_discontinuity_detection() -> None:
    d = np.full((32, 32), 10.0, dtype=np.float32)
    d[:, 16:] = 25.0  # 150% step jump at column 15/16
    d[0, 0] = np.nan
    d[0, 1] = -2.0
    d[0, 2] = np.inf
    d[0, 3] = 120.0

    valid = validate_depth_map(d, min_depth_m=0.5, max_depth_m=80.0)
    assert not valid[0, 0] and not valid[0, 1] and not valid[0, 2] and not valid[0, 3]
    assert valid[10, 10] and valid[10, 20]

    disc = detect_depth_discontinuities(d, valid, no_splat_rel_thresh=0.06, drop_rel_thresh=0.15)
    assert disc["drop_mask"][10, 15] and disc["drop_mask"][10, 16]
    assert not disc["no_splat_mask"][10, 5] and not disc["no_splat_mask"][10, 25]


def test_source_view_lidar_occlusion_filter() -> None:
    # Foreground cluster at z=8m and occluded background point at same pixel with z=25m
    uv = np.array([[100.0, 100.0], [102.0, 101.0], [101.0, 100.0], [300.0, 150.0]])
    z = np.array([8.0, 8.2, 25.0, 30.0])
    vis = source_view_lidar_occlusion_filter(uv, z, width=512, height=288, cell_px=8, abs_margin_m=1.0, rel_margin=0.15)
    assert vis[0] and vis[1] and vis[3]
    assert not vis[2]  # Background point occluded by 8m foreground must be rejected


def test_spatial_disjoint_split_and_robust_alignment() -> None:
    rng = np.random.default_rng(7)
    uv = np.column_stack([rng.uniform(0, 512, 2000), rng.uniform(0, 288, 2000)])
    fit_m, eval_m, guard_m = spatial_disjoint_anchor_split(uv, block_size_px=64, guard_band_px=6)

    # Strictly disjoint partition
    assert not np.any(fit_m & eval_m)
    assert not np.any(fit_m & guard_m)
    assert not np.any(eval_m & guard_m)
    assert np.all(fit_m | eval_m | guard_m)
    assert np.count_nonzero(fit_m) > 400 and np.count_nonzero(eval_m) > 400

    # Synthetic metric scale/shift mismatch + 15% gross outliers
    z_pred = rng.uniform(3.0, 45.0, 2000)
    z_gt = 1.65 * z_pred - 0.80 + rng.normal(0.0, 0.15, 2000)
    z_gt_noisy = z_gt.copy()
    outlier_idx = rng.choice(2000, size=300, replace=False)
    z_gt_noisy[outlier_idx] += rng.uniform(10.0, 25.0, 300)

    al = fit_robust_metric_alignment(z_pred[fit_m], z_gt_noisy[fit_m], seed=42)
    assert not al.fallback_used
    assert al.scale == pytest.approx(1.65, abs=0.05)
    assert al.shift_m == pytest.approx(-0.80, abs=0.40)

    raw_err = compute_depth_error_metrics(z_pred[eval_m], z_gt[eval_m])
    aln_err = compute_depth_error_metrics(al.scale * z_pred[eval_m] + al.shift_m, z_gt[eval_m])
    assert aln_err["abs_rel"] < raw_err["abs_rel"] * 0.2


def test_zbuffer_nearest_wins_ego_exclusion_and_discontinuity_splat() -> None:
    intr = build_intrinsics_from_hfov(160, 90, 75.0)
    T_ego_chase = build_chase_camera_ego_pose(height_above_ground_m=2.6, z_ground_ego_m=0.0)
    ego_bbox = EgoBBox()

    # Verify ego self-point filter catches a point inside ego roof and keeps a point ahead
    pts_test_ego = np.array([[1.0, 0.0, 1.0], [12.0, 0.0, 1.0]])
    is_ego = filter_ego_self_points(pts_test_ego, np.array([0.0, 0.0, 1.0]), 0.0, ego_bbox, margin_m=0.1)
    assert is_ego[0] and not is_ego[1]

    # Two collinear points along chase optical axis:
    # Near point at x=8m (RED BGR=[0,0,255], allow_splat=False), Far point at x=20m (BLUE BGR=[255,0,0], allow_splat=True)
    # Near point must win at center pixel AND far point's splat must NOT overwrite near point!
    target_near = np.array([8.0, 0.0, 1.4], dtype=np.float64)
    # Put far point directly behind near point along the ray from (-4, 0, 2.6)
    ray = target_near - np.array([-4.0, 0.0, 2.6])
    target_far = np.array([-4.0, 0.0, 2.6]) + 2.0 * ray

    bundle = PointCloudBundle(
        variant="C2a",
        points_global=np.stack([target_far, target_near], axis=0),
        rgb_bgr=np.array([[255, 0, 0], [0, 0, 255]], dtype=np.uint8),
        source_cam_id=np.array([0, 0], dtype=np.int8),
        confidence=np.array([0.9, 0.9], dtype=np.float32),
        physical_radius_m=np.array([0.30, 0.30], dtype=np.float32),
        allow_splat=np.array([True, False], dtype=bool),
        is_sky_proxy=np.array([False, False], dtype=bool),
        ego_self_points_excluded=1,
        total_raw_points_before_filter=3,
        per_cam_point_counts={"CAM_FRONT": 2},
        extra_stats={},
    )

    renderer = PointCloudRenderer(intr=intr, ego_bbox=ego_bbox)
    res = renderer.render(
        bundle=bundle,
        T_global_from_ego_target=np.eye(4),
        T_ego_from_chase=T_ego_chase,
        ground_normal_ego=np.array([0.0, 0.0, 1.0]),
        ground_d_ego=0.0,
        max_splat_radius_px=2,
    )

    # Center raw hit must be RED (near point) and must not have splatted to neighbors as RED
    ys_raw, xs_raw = np.nonzero(res.raw_point_mask)
    assert ys_raw.size == 1
    np.testing.assert_array_equal(res.rgb_bgr[ys_raw[0], xs_raw[0]], np.array([0, 0, 255], dtype=np.uint8))

    # Coverage partition over non-ego pixels must hold strictly
    m = res.metrics
    assert m["raw_point_support_ratio_non_ego"] <= m["splat_coverage_ratio_non_ego"]
    assert m["splat_coverage_ratio_non_ego"] + m["unknown_ratio_non_ego"] == pytest.approx(1.0, abs=1e-6)
    assert not np.any(res.ego_mask & res.splat_coverage_mask)
    assert not np.any(res.ego_mask & res.unknown_mask)