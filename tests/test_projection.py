from __future__ import annotations

import numpy as np
import pytest

from src.datasets.nuscenes_loader import CalibratedSensorRecord, EgoPoseRecord, SensorSampleData
from src.geometry.ground_plane import (
    CausalGroundPlaneTracker,
    GroundPlaneEstimate,
    build_ground_aligned_frame,
)
from src.geometry.projection import (
    REGION_ASSUMED_BOWL,
    REGION_EGO_VEHICLE,
    REGION_GROUND_SUPPORTED,
    BowlConfig,
    EgoBBox,
    ProjectionConfig,
    generate_chase_camera_rays,
    intersect_rays_flat_ground,
    intersect_rays_ground_and_bowl,
)
from src.geometry.transforms import se3_from_quat_t
from src.geometry.virtual_camera import build_chase_camera_ego_pose, build_intrinsics_from_hfov
from src.rendering.bowl_renderer import BowlRenderer


def _make_raw_gp(z: float, inlier_ratio: float = 0.80, rmse: float = 0.01, tilt: float = 0.3) -> GroundPlaneEstimate:
    n = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return GroundPlaneEstimate(
        normal=n,
        d=-z,
        z_ground_ego_m=z,
        tilt_deg=tilt,
        roi_points=5000,
        inlier_count=int(5000 * inlier_ratio),
        inlier_ratio=inlier_ratio,
        rmse_m=rmse,
        raw_confident=(inlier_ratio >= 0.50 and rmse <= 0.03 and tilt <= 3.0),
        raw_reason="ok" if inlier_ratio >= 0.50 else "low_inlier_ratio",
    )


def test_causal_ground_tracker_zero_future_leakage_and_outlier_rejection() -> None:
    cfg = {
        "max_z_jump_m": 0.08,
        "max_normal_jump_deg": 3.0,
        "causal_window_size": None,
        "initial_prior_z_ego_m": 0.0,
    }
    seq_a = [_make_raw_gp(0.01), _make_raw_gp(0.02), _make_raw_gp(0.21, inlier_ratio=0.42), _make_raw_gp(0.015)]
    seq_b = [_make_raw_gp(0.01), _make_raw_gp(0.02), _make_raw_gp(0.50, inlier_ratio=0.90), _make_raw_gp(-0.90)]

    t_a = CausalGroundPlaneTracker(cfg)
    t_b = CausalGroundPlaneTracker(cfg)
    out_a = [t_a.update(i * 500_000, g) for i, g in enumerate(seq_a)]
    out_b = [t_b.update(i * 500_000, g) for i, g in enumerate(seq_b)]

    # Prefix frames 0 and 1 must be bit-identical regardless of future observations
    assert out_a[0].z_ground_ego_m == pytest.approx(out_b[0].z_ground_ego_m, abs=1e-12)
    assert out_a[1].z_ground_ego_m == pytest.approx(out_b[1].z_ground_ego_m, abs=1e-12)

    # Frame 2 in seq_a (low inlier + +20cm spike) must be rejected and hold frame 1 median (0.015)
    assert not out_a[2].accepted_current
    assert out_a[2].source == "held_last_reliable"
    assert out_a[2].z_ground_ego_m == pytest.approx(0.015, abs=1e-12)

    # Frame 2 in seq_b has high inliers but +48.5cm temporal jump -> still rejected!
    assert not out_b[2].accepted_current
    assert "temporal_z_jump" in out_b[2].reject_reason
    assert out_b[2].source == "held_last_reliable"


def test_causal_ground_tracker_initial_unavailable_without_prior() -> None:
    cfg = {"max_z_jump_m": 0.08, "max_normal_jump_deg": 3.0, "initial_prior_z_ego_m": None}
    tracker = CausalGroundPlaneTracker(cfg)
    st = tracker.update(0, _make_raw_gp(0.20, inlier_ratio=0.20))
    assert not st.available
    assert st.source == "unavailable"


def test_flat_ground_and_bowl_exact_geometry() -> None:
    intr = build_intrinsics_from_hfov(160, 90, 75.0)
    T_ego_cam = build_chase_camera_ego_pose(height_above_ground_m=2.6, z_ground_ego_m=0.02)
    origin_ego, dirs_ego = generate_chase_camera_rays(intr, T_ego_cam)

    n_g = np.array([0.0, 0.0, 1.0])
    d_g = -0.02

    reg0, pts0, nrm0, _ = intersect_rays_flat_ground(origin_ego, dirs_ego, n_g, d_g, max_ground_range_m=60.0)
    hit0 = reg0 == REGION_GROUND_SUPPORTED
    assert np.any(hit0)
    np.testing.assert_allclose(pts0[hit0, 2], 0.02, atol=1e-10)
    np.testing.assert_allclose(nrm0[hit0], np.broadcast_to([0.0, 0.0, 1.0], nrm0[hit0].shape), atol=1e-10)

    bowl_cfg = BowlConfig(center_x_ego_m=1.0, center_y_ego_m=0.0, flat_radius_m=14.0, max_radius_m=45.0, max_height_m=15.0)
    reg1, pts1, nrm1, _ = intersect_rays_ground_and_bowl(origin_ego, dirs_ego, n_g, d_g, bowl_cfg)
    hit_g = reg1 == REGION_GROUND_SUPPORTED
    hit_b = reg1 == REGION_ASSUMED_BOWL
    assert np.any(hit_g) and np.any(hit_b)

    # Verify exact paraboloid surface equation z - 0.02 == a * (r^2 - R_flat^2)
    r_b = np.hypot(pts1[hit_b, 0] - bowl_cfg.center_x_ego_m, pts1[hit_b, 1] - bowl_cfg.center_y_ego_m)
    z_expected = 0.02 + bowl_cfg.paraboloid_coeff * (r_b**2 - bowl_cfg.flat_radius_m**2)
    np.testing.assert_allclose(pts1[hit_b, 2], z_expected, atol=1e-10)

    # Normals on bowl must point upward (nz > 0) and have unit length
    np.testing.assert_allclose(np.linalg.norm(nrm1[hit_b], axis=-1), 1.0, atol=1e-10)
    assert np.all(nrm1[hit_b, 2] > 0.0)


def test_bowl_renderer_synthetic_projection_and_ego_exclusion() -> None:
    intr_chase = build_intrinsics_from_hfov(160, 90, 75.0)
    intr_src = build_intrinsics_from_hfov(320, 180, 70.0)

    # Place a single synthetic front camera at (1.7, 0, 1.5) looking straight along +X_ego
    T_ego_src = build_chase_camera_ego_pose(
        height_above_ground_m=1.5,
        z_ground_ego_m=0.0,
        back_dist_m=-1.7,
        lookahead_dist_m=20.0,
        target_height_above_ground_m=1.5,
    )
    calib = CalibratedSensorRecord(
        token="c0",
        sensor_token="s0",
        channel="CAM_FRONT",
        modality="camera",
        translation=T_ego_src[:3, 3],
        rotation_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
        T_ego_from_sensor=T_ego_src,
        camera_intrinsic=intr_src.K,
    )
    ego_pose = EgoPoseRecord(
        token="e0",
        timestamp_us=1_000_000,
        translation=np.zeros(3),
        rotation_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
        T_global_from_ego=np.eye(4),
    )
    cam_sd = SensorSampleData(
        token="sd0",
        sample_token="smp0",
        channel="CAM_FRONT",
        modality="camera",
        timestamp_us=1_000_000,
        filename="dummy.jpg",
        is_key_frame=True,
        width=intr_src.width,
        height=intr_src.height,
        next_token="",
        prev_token="",
        calibrated_sensor=calib,
        ego_pose=ego_pose,
    )

    # Constant teal image so any accurately sampled pixel must match (40, 180, 200)
    src_img = np.full((intr_src.height, intr_src.width, 3), (40, 180, 200), dtype=np.uint8)

    renderer = BowlRenderer(
        intr=intr_chase,
        ego_bbox=EgoBBox(),
        bowl_cfg=BowlConfig(),
        proj_cfg=ProjectionConfig(border_feather_px=4.0),
        camera_channels=("CAM_FRONT",),
    )
    T_ego_chase = build_chase_camera_ego_pose(height_above_ground_m=2.6, z_ground_ego_m=0.0)
    res = renderer.render(
        baseline="B1",
        T_global_from_ego_target=np.eye(4),
        T_ego_from_chase=T_ego_chase,
        ground_normal_ego=np.array([0.0, 0.0, 1.0]),
        ground_d_ego=0.0,
        source_cameras={"CAM_FRONT": cam_sd},
        source_images_bgr={"CAM_FRONT": src_img},
    )

    # Ego proxy box must appear in chase-cam view and be strictly excluded from texture_mask
    assert np.any(res.ego_mask)
    assert not np.any(res.texture_mask & res.ego_mask)
    assert not np.any(res.unknown_mask & res.ego_mask)
    assert res.metrics["ego_pixel_ratio"] > 0.0

    # Ground + Bowl + Unknown must partition 100% of non-ego pixels
    m = res.metrics
    assert m["ground_supported_textured_ratio_non_ego"] + m["assumed_bowl_textured_ratio_non_ego"] == pytest.approx(
        m["texture_available_ratio_non_ego"], abs=1e-6
    )
    assert m["texture_available_ratio_non_ego"] + m["unknown_ratio_non_ego"] == pytest.approx(1.0, abs=1e-6)

    # Textured pixels must recover exact synthetic RGB color
    assert np.any(res.texture_mask)
    np.testing.assert_allclose(res.rgb_bgr[res.texture_mask], np.broadcast_to([40, 180, 200], res.rgb_bgr[res.texture_mask].shape), atol=1)

    # Verify ground-aligned frame orthogonality on tilted plane
    T_eg, T_ge = build_ground_aligned_frame(np.array([0.02, -0.01, 0.99975]), -0.05)
    np.testing.assert_allclose(T_eg @ T_ge, np.eye(4), atol=1e-12)