from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.datasets.nuscenes_loader import (
    CAMERA_CHANNELS,
    CalibratedSensorRecord,
    EgoPoseRecord,
    SensorSampleData,
)
from src.experiments.gate_d1a_joint_validation import (
    _aggregate_subset,
    compute_historical_visibility_masks,
    evaluate_recovered_ground_geometry,
    load_frozen_da2_scales,
    verify_current_frame_fidelity,
)
from src.geometry.projection import EgoBBox
from src.geometry.reprojection import PointCloudBundle
from src.geometry.surfel_map import LocalSurfelCache, SurfelCacheConfig, fuse_current_and_history_renders
from src.geometry.virtual_camera import build_chase_camera_ego_pose, build_intrinsics_from_hfov
from src.rendering.point_renderer import PointCloudRenderer


def test_load_frozen_da2_scales_validation(tmp_path: Path) -> None:
    good = {
        "da2_518x294_fp16_fixed_scale": {
            "fitted_on_scene_only": "scene-0061",
            "per_camera_fixed_scale": {ch: 0.65 for ch in CAMERA_CHANNELS},
        }
    }
    p_good = tmp_path / "good.json"
    p_good.write_text(json.dumps(good), encoding="utf-8")
    scales, meta = load_frozen_da2_scales(p_good)
    assert len(scales) == 6 and scales["CAM_FRONT"] == pytest.approx(0.65)
    assert meta["fitted_on_scene_only"] == "scene-0061"

    # Missing camera must raise (no silent fallback to 1.0)
    bad_missing = {"da2_518x294_fp16_fixed_scale": {"per_camera_fixed_scale": {"CAM_FRONT": 0.65}}}
    p_bad1 = tmp_path / "bad1.json"
    p_bad1.write_text(json.dumps(bad_missing), encoding="utf-8")
    with pytest.raises(ValueError):
        load_frozen_da2_scales(p_bad1)

    # Non-positive scale must raise
    bad_neg = {"da2_518x294_fp16_fixed_scale": {"per_camera_fixed_scale": {ch: -0.5 for ch in CAMERA_CHANNELS}}}
    p_bad2 = tmp_path / "bad2.json"
    p_bad2.write_text(json.dumps(bad_neg), encoding="utf-8")
    with pytest.raises(ValueError):
        load_frozen_da2_scales(p_bad2)


def test_historical_visibility_four_cases() -> None:
    """P1.2: Test near observed surface, behind occluder, free-space in front, and invalid depth."""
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

    past_depth = np.full((90, 160), 10.0, dtype=np.float32)
    # Mark right half invalid (NaN) to test case 4
    past_depth[:, 100:] = np.nan

    # Case 0: x=9.8m (near 10.0m surface) -> frustum=T, non_occ=T, surf_sup=T
    # Case 1: x=16.0m (behind 10.0m occluder) -> frustum=T, non_occ=F, surf_sup=F
    # Case 2: x=5.0m (free-space in front of 10.0m surface) -> frustum=T, non_occ=T, surf_sup=F
    # Case 3: x=9.8m, y=-4.0m (projects to right half where depth=NaN) -> frustum=T, non_occ=F, surf_sup=F
    pts = np.array(
        [[9.8, 0.0, 1.5], [16.0, 0.0, 1.5], [5.0, 0.0, 1.5], [9.8, -4.0, 1.5]],
        dtype=np.float64,
    )
    fru, noc, sup = compute_historical_visibility_masks(
        pts, [{"CAM_FRONT": sd}], [{"CAM_FRONT": past_depth}], ("CAM_FRONT",),
        vis_abs_tol_m=0.50, vis_rel_tol=0.10,
    )
    assert list(fru) == [True, True, True, True]
    assert list(noc) == [True, False, True, False]
    assert list(sup) == [True, False, False, False]


def test_current_frame_fidelity_and_ground_recovery_and_zero_overlap_na() -> None:
    """P1.3, P1.4, P1.5: Verify ground-depth recovery, zero-overlap N/A conflict, and zero fidelity violations."""
    intr_ch = build_intrinsics_from_hfov(160, 90, 75.0)
    T_e_ch = build_chase_camera_ego_pose(height_above_ground_m=2.6, z_ground_ego_m=0.0)
    renderer = PointCloudRenderer(intr=intr_ch, ego_bbox=EgoBBox())
    orig = T_e_ch[:3, 3]
    ray_a = T_e_ch[:3, :3] @ np.array([(80.5 - intr_ch.cx) / intr_ch.fx, (45.5 - intr_ch.cy) / intr_ch.fy, 1.0])
    ray_b = T_e_ch[:3, :3] @ np.array([(60.5 - intr_ch.cx) / intr_ch.fx, (55.5 - intr_ch.cy) / intr_ch.fy, 1.0])

    def _b(pts: np.ndarray, rgb: np.ndarray) -> PointCloudBundle:
        n = pts.shape[0]
        return PointCloudBundle(
            variant="t", points_global=pts, rgb_bgr=rgb.astype(np.uint8),
            source_cam_id=np.zeros(n, dtype=np.int8), confidence=np.ones(n, dtype=np.float32),
            physical_radius_m=np.full(n, 0.005, dtype=np.float32), allow_splat=np.zeros(n, dtype=bool),
            is_sky_proxy=np.zeros(n, dtype=bool), ego_self_points_excluded=0,
            total_raw_points_before_filter=n, per_cam_point_counts={"CAM_FRONT": n}, extra_stats={},
        )

    b_curr = _b(np.array([orig + 12.0 * ray_a]), np.array([[255, 0, 0]]))
    b_hist = _b(np.array([orig + 15.0 * ray_b]), np.array([[0, 255, 0]]))
    r_curr = renderer.render(b_curr, np.eye(4), T_e_ch, np.array([0.0, 0.0, 1.0]), 0.0, max_splat_radius_px=0)
    r_hist = renderer.render(b_hist, np.eye(4), T_e_ch, np.array([0.0, 0.0, 1.0]), 0.0, max_splat_radius_px=0)

    cfg = SurfelCacheConfig(max_points=100)
    cache = LocalSurfelCache(cfg, origin_global=np.zeros(3))
    cache.insert(b_hist, frame_idx=0, timestamp_us=0, ego_xyz_global=np.zeros(3))

    elig = r_hist.raw_point_mask & (~r_curr.raw_point_mask)
    fused = fuse_current_and_history_renders("D1A", r_curr, r_hist, np.ones((90, 160), bool), np.zeros((90, 160), bool), elig, cfg)

    # P1.5 zero violations
    viol = verify_current_frame_fidelity(r_curr, fused, cache, current_frame_idx=1, max_points_cap=100)
    assert all(v == 0 for v in viol.values())

    # P1.3: Expected ground Z at pixel B is 10.0m, but history recovered 15.0m -> texture filled=1, ground-consistent=0!
    exp_g = np.full((90, 160), 10.0, dtype=np.float32)
    g_stats = evaluate_recovered_ground_geometry(elig, fused, exp_g, None, abs_tol_m=0.50, rel_tol=0.10)
    assert g_stats["tex_rec_splat_num"] == 1
    assert g_stats["ground_consistent_splat_num"] == 0

    # P1.4: Zero overlap must produce None (N/A), NEVER 0.0
    agg = _aggregate_subset(
        [{"overlap_raw_pixels": 0, "target_conflict_pixels": 0, "target_conflict_pct": None, "raw_support_ratio": 0.1,
          "eq_splat_cov_ratio": 0.2, "vr_splat_cov_ratio": 0.2, "curr_cov_ratio": 0.1, "eq_hist_rec_splat_ratio": 0.1}],
        {"abs_rel": 0.1, "delta1": 0.9, "count": 10}, {"abs_rel": 0.1, "delta1": 0.9, "count": 10}, 0.0,
    )
    assert agg["macro_conflict_pct"] is None and agg["pw_conflict_pct"] is None