from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from src.datasets.nuscenes_loader import CalibratedSensorRecord, EgoPoseRecord, SensorSampleData
from src.geometry.ground_plane import CausalGroundPlaneTracker, GroundPlaneEstimate
from src.geometry.projection import EgoBBox
from src.geometry.reprojection import PointCloudBundle
from src.geometry.surfel_map import (
    LocalSurfelCache,
    SurfelCacheConfig,
    fuse_current_and_history_renders,
)
from src.geometry.virtual_camera import build_chase_camera_ego_pose, build_intrinsics_from_hfov
from src.models.unidepth import _patch_unidepth_batch_camera
from src.rendering.point_renderer import PointCloudRenderer


def _make_bundle(
    pts: np.ndarray,
    rgb: np.ndarray,
    conf: np.ndarray | None = None,
    sky: np.ndarray | None = None,
) -> PointCloudBundle:
    n = int(pts.shape[0])
    return PointCloudBundle(
        variant="test",
        points_global=pts.astype(np.float64),
        rgb_bgr=rgb.astype(np.uint8),
        source_cam_id=np.zeros(n, dtype=np.int8),
        confidence=np.ones(n, dtype=np.float32) if conf is None else conf.astype(np.float32),
        physical_radius_m=np.full(n, 0.05, dtype=np.float32),
        allow_splat=np.ones(n, dtype=bool),
        is_sky_proxy=np.zeros(n, dtype=bool) if sky is None else sky.astype(bool),
        ego_self_points_excluded=0,
        total_raw_points_before_filter=n,
        per_cam_point_counts={"CAM_FRONT": n},
        extra_stats={},
    )


def test_surfel_cache_bounds_sky_exclusion_and_causality() -> None:
    cfg = SurfelCacheConfig(
        voxel_size_m=0.2,
        spatial_radius_m=20.0,
        max_points=3,
        max_age_frames=2,
        max_age_s=10.0,
        max_static_insert_depth_m=20.0,
    )
    cache = LocalSurfelCache(cfg, origin_global=np.zeros(3))

    # Frame 0: 2 valid static points + 1 sky point (must NOT be stored) + 1 out-of-radius point
    pts0 = np.array([[5.0, 0.0, 0.0], [6.0, 0.0, 0.0], [10.0, 0.0, 5.0], [35.0, 0.0, 0.0]])
    rgb0 = np.array([[10, 20, 30], [40, 50, 60], [200, 200, 250], [1, 2, 3]], dtype=np.uint8)
    sky0 = np.array([False, False, True, False])
    cache.insert(_make_bundle(pts0, rgb0, sky=sky0), frame_idx=0, timestamp_us=0, ego_xyz_global=np.zeros(3))
    assert len(cache) == 2

    # Frame 1: 2 more points -> total 4 exceeds max_points=3 -> oldest evicted to cap=3
    pts1 = np.array([[7.0, 0.0, 0.0], [8.0, 0.0, 0.0]])
    rgb1 = np.array([[70, 80, 90], [100, 110, 120]], dtype=np.uint8)
    cache.insert(_make_bundle(pts1, rgb1), frame_idx=1, timestamp_us=500_000, ego_xyz_global=np.zeros(3))
    assert len(cache) == 3
    assert int(np.count_nonzero(cache.frame_idx == 1)) == 2

    # Out-of-order causal insert must raise
    with pytest.raises(ValueError):
        cache.insert(_make_bundle(pts1, rgb1), frame_idx=0, timestamp_us=100_000, ego_xyz_global=np.zeros(3))

    # Window export at frame 3 with window=1 must only include frame 2 (none -> 0), window=2 includes frame 1
    b_w1, _ = cache.export_window_bundle(current_frame_idx=3, current_timestamp_us=1_500_000, window_frames=1)
    b_w2, _ = cache.export_window_bundle(current_frame_idx=3, current_timestamp_us=1_500_000, window_frames=2)
    assert b_w1.points_global.shape[0] == 0
    assert b_w2.points_global.shape[0] == 2


def test_freespace_ghost_rejection_and_current_priority_fusion() -> None:
    # Camera at origin looking along +X_ego (OpenCV +Z = +X_ego)
    intr_src = build_intrinsics_from_hfov(160, 90, 70.0)
    T_ego_cam = build_chase_camera_ego_pose(
        height_above_ground_m=1.5, z_ground_ego_m=0.0, back_dist_m=0.0, lookahead_dist_m=20.0, target_height_above_ground_m=1.5
    )
    cam_sd = SensorSampleData(
        token="sd",
        sample_token="s",
        channel="CAM_FRONT",
        modality="camera",
        timestamp_us=500_000,
        filename="x.jpg",
        is_key_frame=True,
        width=160,
        height=90,
        next_token="",
        prev_token="",
        calibrated_sensor=CalibratedSensorRecord(
            token="c", sensor_token="st", channel="CAM_FRONT", modality="camera",
            translation=T_ego_cam[:3, 3], rotation_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
            T_ego_from_sensor=T_ego_cam, camera_intrinsic=intr_src.K,
        ),
        ego_pose=EgoPoseRecord(
            token="e", timestamp_us=500_000, translation=np.zeros(3),
            rotation_wxyz=np.array([1.0, 0.0, 0.0, 0.0]), T_global_from_ego=np.eye(4),
        ),
    )

    cfg = SurfelCacheConfig(freespace_reject_abs_m=0.75, freespace_reject_rel=0.12)
    cache = LocalSurfelCache(cfg, origin_global=np.zeros(3))

    # Historical ghost at x=8m and static wall at x=20m along optical axis
    pts_hist = np.array([[8.0, 0.0, 1.5], [20.0, 0.0, 1.5]])
    rgb_hist = np.array([[0, 0, 255], [0, 255, 0]], dtype=np.uint8)
    cache.insert(_make_bundle(pts_hist, rgb_hist), frame_idx=0, timestamp_us=0, ego_xyz_global=np.zeros(3))

    # Current camera sees flat wall at 20.0m -> historical ghost at 8.0m MUST be rejected as free-space conflict!
    curr_depth = np.full((90, 160), 20.0, dtype=np.float32)
    keep_m, stats = cache.reject_incompatible_historical_surfels(
        {"CAM_FRONT": curr_depth}, {"CAM_FRONT": cam_sd}, current_frame_idx=1
    )
    assert stats["freespace_rejected"] == 1
    kept_x = cache.points_global[keep_m, 0]
    assert kept_x.size == 1 and kept_x[0] == pytest.approx(20.0, abs=1e-6)

    # Test current-frame priority in target chase render:
    # Current has BLUE at pixel A (depth 18m); History has RED at pixel A (depth 10m -> conflict!) and GREEN at pixel B (hole fill)
    intr_ch = build_intrinsics_from_hfov(160, 90, 75.0)
    T_e_ch = build_chase_camera_ego_pose(height_above_ground_m=2.6, z_ground_ego_m=0.0)
    renderer = PointCloudRenderer(intr=intr_ch, ego_bbox=EgoBBox())
    orig = T_e_ch[:3, 3]
    ray_a = T_e_ch[:3, :3] @ np.array([(80.5 - intr_ch.cx) / intr_ch.fx, (45.5 - intr_ch.cy) / intr_ch.fy, 1.0])
    ray_b = T_e_ch[:3, :3] @ np.array([(60.5 - intr_ch.cx) / intr_ch.fx, (55.5 - intr_ch.cy) / intr_ch.fy, 1.0])

    b_curr = _make_bundle(np.array([orig + 18.0 * ray_a]), np.array([[255, 0, 0]]))
    b_hist = _make_bundle(np.array([orig + 10.0 * ray_a, orig + 12.0 * ray_b]), np.array([[0, 0, 255], [0, 255, 0]]))
    r_curr = renderer.render(b_curr, np.eye(4), T_e_ch, np.array([0.0, 0.0, 1.0]), 0.0, max_splat_radius_px=0)
    r_hist = renderer.render(b_hist, np.eye(4), T_e_ch, np.array([0.0, 0.0, 1.0]), 0.0, max_splat_radius_px=0)

    nf = np.ones((90, 160), dtype=bool)
    fused = fuse_current_and_history_renders(
        "D0-1", r_curr, r_hist, near_field_mask=nf, above_horizon_mask=np.zeros_like(nf),
        eligible_near_field_holes=r_hist.raw_point_mask & (~r_curr.raw_point_mask), cfg=cfg,
    )
    # Pixel A (80, 45) MUST stay BLUE (current priority) and be logged as conflict
    np.testing.assert_array_equal(fused.rgb_bgr[45, 80], np.array([255, 0, 0], dtype=np.uint8))
    assert fused.metrics["target_conflict_pixels"] == 1
    # Pixel B (60, 55) MUST be filled GREEN from history
    np.testing.assert_array_equal(fused.rgb_bgr[55, 60], np.array([0, 255, 0], dtype=np.uint8))
    assert fused.metrics["near_field_eligible_recovered_raw_ratio"] == pytest.approx(1.0, abs=1e-6)


def test_ground_tracker_bounded_window_and_staleness_logging() -> None:
    tracker = CausalGroundPlaneTracker({"max_z_jump_m": 0.08, "max_normal_jump_deg": 3.0, "causal_window_size": 3})
    def _gp(z: float, ok: bool = True) -> GroundPlaneEstimate:
        return GroundPlaneEstimate(
            normal=np.array([0.0, 0.0, 1.0]), d=-z, z_ground_ego_m=z, tilt_deg=0.0,
            roi_points=1000, inlier_count=800 if ok else 200, inlier_ratio=0.8 if ok else 0.2,
            rmse_m=0.01, raw_confident=ok, raw_reason="ok" if ok else "low_inlier",
        )
    s0 = tracker.update(0, _gp(0.01, True))
    s1 = tracker.update(500_000, _gp(0.25, False))
    s2 = tracker.update(1_000_000, _gp(0.25, False))
    assert s0.staleness_frames == 0 and s0.staleness_s == 0.0
    assert s1.staleness_frames == 1 and s1.staleness_s == pytest.approx(0.5, abs=1e-6)
    assert s2.staleness_frames == 2 and s2.staleness_s == pytest.approx(1.0, abs=1e-6)


def test_unidepth_batch_camera_patch_heterogeneous_intrinsics_regression() -> None:
    """
    Regression test for `_patch_unidepth_batch_camera`:
    Verifies patched Pinhole.unproject and BatchCamera.unproject on B=3 heterogeneous cameras
    (e.g. CAM_FRONT fx=1266, CAM_BACK fx=809, CAM_SIDE fx=1256) match B=1 outputs bit-for-bit.
    """
    torch = pytest.importorskip("torch")

    # Build a self-contained mock of unidepth.utils.camera reproducing the exact upstream bug
    class _UpstreamBuggyPinhole:
        def __init__(self, K: torch.Tensor) -> None:
            self.K = K

        def unproject(self, uv: torch.Tensor) -> torch.Tensor:
            b, _, h, w = uv.shape
            uv_flat = uv.reshape(b, 2, -1)
            uv_hom = torch.cat([uv_flat, torch.ones(b, 1, h * w, device=uv.device)], dim=1)
            xyz = torch.inverse(self.K.float()) @ uv_hom
            xyz = xyz / xyz[:, -1:].clip(min=1e-4)
            return xyz.reshape(b, 3, h, w)  # Upstream bug when K has B=3 and uv has b=1!

    class _UpstreamBuggyBatchCamera:
        def __init__(self, cameras: list[_UpstreamBuggyPinhole]) -> None:
            self.cameras = cameras

        def unproject(self, points_2d: torch.Tensor) -> torch.Tensor:
            return torch.cat([c.unproject(points_2d) for c in self.cameras])  # Upstream bug: unsliced!

    fake_pkg = types.ModuleType("unidepth")
    fake_utils = types.ModuleType("unidepth.utils")
    fake_cam = types.ModuleType("unidepth.utils.camera")
    fake_cam.Pinhole = _UpstreamBuggyPinhole
    fake_cam.BatchCamera = _UpstreamBuggyBatchCamera
    fake_utils.camera = fake_cam
    fake_pkg.utils = fake_utils

    saved = {k: sys.modules.get(k) for k in ("unidepth", "unidepth.utils", "unidepth.utils.camera")}
    try:
        sys.modules["unidepth"] = fake_pkg
        sys.modules["unidepth.utils"] = fake_utils
        sys.modules["unidepth.utils.camera"] = fake_cam

        K3 = torch.tensor(
            [
                [[1266.0, 0.0, 816.0], [0.0, 1266.0, 491.0], [0.0, 0.0, 1.0]],
                [[809.0, 0.0, 829.0], [0.0, 809.0, 481.0], [0.0, 0.0, 1.0]],
                [[1256.0, 0.0, 792.0], [0.0, 1256.0, 492.0], [0.0, 0.0, 1.0]],
            ],
            dtype=torch.float32,
        )
        uv1 = torch.rand(1, 2, 12, 16, dtype=torch.float32) * 500.0

        # Confirm upstream bug triggers before patch
        with pytest.raises(RuntimeError):
            _UpstreamBuggyPinhole(K3).unproject(uv1)

        # Apply patch & verify B=3 matches 3 independent B=1 calls
        _patch_unidepth_batch_camera(torch)
        out_batched = _UpstreamBuggyPinhole(K3).unproject(uv1)
        assert tuple(out_batched.shape) == (3, 3, 12, 16)
        out_single = torch.cat([_UpstreamBuggyPinhole(K3[i : i + 1]).unproject(uv1) for i in range(3)], dim=0)
        torch.testing.assert_close(out_batched, out_single, atol=1e-6, rtol=1e-6)

        # Also verify BatchCamera.unproject with batched uv (B=3)
        uv3 = torch.rand(3, 2, 12, 16, dtype=torch.float32) * 500.0
        bc = _UpstreamBuggyBatchCamera([_UpstreamBuggyPinhole(K3[i : i + 1]) for i in range(3)])
        bc_out = bc.unproject(uv3)
        bc_ref = torch.cat([_UpstreamBuggyPinhole(K3[i : i + 1]).unproject(uv3[i : i + 1]) for i in range(3)], dim=0)
        torch.testing.assert_close(bc_out, bc_ref, atol=1e-6, rtol=1e-6)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v