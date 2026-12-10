from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from src.datasets.nuscenes_loader import CAMERA_CHANNELS, SensorSampleData
from src.geometry.depth import (
    detect_depth_discontinuities,
    scale_intrinsics,
    source_view_lidar_occlusion_filter,
    validate_depth_map,
)
from src.geometry.ground_plane import build_ground_aligned_frame
from src.geometry.projection import EgoBBox
from src.geometry.transforms import invert_se3, transform_points


@dataclass
class PointCloudBundle:
    """Unified 3D point cloud in Global coordinates ready for target chase-camera rasterization."""

    variant: str                   # "C1" | "C2a" | "C2b"
    points_global: np.ndarray      # (N, 3) float64
    rgb_bgr: np.ndarray            # (N, 3) uint8
    source_cam_id: np.ndarray      # (N,) int8 (0..5)
    confidence: np.ndarray         # (N,) float32 in [0, 1]
    physical_radius_m: np.ndarray  # (N,) float32 physical footprint radius in meters for depth-aware splat
    allow_splat: np.ndarray        # (N,) bool (False on depth discontinuity boundaries)
    is_sky_proxy: np.ndarray       # (N,) bool (far sky proxy points, reported separately)
    ego_self_points_excluded: int
    total_raw_points_before_filter: int
    per_cam_point_counts: dict[str, int]
    extra_stats: dict[str, Any]


def filter_ego_self_points(
    points_ego: np.ndarray,
    ground_normal_ego: np.ndarray,
    ground_d_ego: float,
    ego_bbox: EgoBBox,
    margin_m: float = 0.10,
) -> np.ndarray:
    """
    Return boolean mask where True indicates the 3D point falls INSIDE the Ego vehicle
    bounding box (in ground-aligned Ego coordinates) and should be labeled/excluded as ego self-point.
    """
    if points_ego.shape[0] == 0:
        return np.zeros(0, dtype=bool)
    _, T_g_from_ego = build_ground_aligned_frame(ground_normal_ego, ground_d_ego)
    pts_g = transform_points(T_g_from_ego, points_ego)
    m = float(margin_m)
    return (
        (pts_g[:, 0] >= ego_bbox.x_min_m - m)
        & (pts_g[:, 0] <= ego_bbox.x_max_m + m)
        & (pts_g[:, 1] >= ego_bbox.y_min_m - m)
        & (pts_g[:, 1] <= ego_bbox.y_max_m + m)
        & (pts_g[:, 2] >= ego_bbox.z_min_above_ground_m - m)
        & (pts_g[:, 2] <= ego_bbox.z_max_above_ground_m + m)
    )


def associate_lidar_with_rgb(
    points_lidar: np.ndarray,
    lidar_sample: SensorSampleData,
    cam_samples: dict[str, SensorSampleData | None],
    cam_images_bgr: dict[str, np.ndarray | None],
    ground_normal_ego: np.ndarray,
    ground_d_ego: float,
    ego_bbox: EgoBBox,
    ego_self_margin_m: float = 0.10,
    occ_cell_px: int = 8,
    occ_abs_margin_m: float = 1.0,
    occ_rel_margin: float = 0.15,
    min_depth_m: float = 1.0,
    max_depth_m: float = 80.0,
    c1_physical_radius_m: float = 0.08,
    camera_channels: tuple[str, ...] = CAMERA_CHANNELS,
) -> PointCloudBundle:
    """
    Variant C1: Sparse LiDAR + RGB color association with:
      1. Ego self-point exclusion in ground-aligned Ego coordinates.
      2. Exact per-sensor motion-compensated LiDAR -> Global -> Camera projection.
      3. Source-view visibility/occlusion check rejecting occluded background LiDAR points.
      4. Best-camera selection (center-weighted) when a LiDAR point falls into overlap.
    """
    n_raw = int(points_lidar.shape[0])
    pts_ego = transform_points(lidar_sample.calibrated_sensor.T_ego_from_sensor, points_lidar)
    is_ego = filter_ego_self_points(pts_ego, ground_normal_ego, ground_d_ego, ego_bbox, ego_self_margin_m)
    ego_excluded = int(np.count_nonzero(is_ego))

    keep_non_ego = ~is_ego
    pts_lidar_scene = points_lidar[keep_non_ego]
    pts_global_scene = transform_points(lidar_sample.T_global_from_sensor, pts_lidar_scene)
    n_scene = int(pts_global_scene.shape[0])

    best_score = np.full(n_scene, -1.0, dtype=np.float32)
    best_cam_id = np.full(n_scene, -1, dtype=np.int8)
    best_rgb = np.zeros((n_scene, 3), dtype=np.uint8)
    best_conf = np.zeros(n_scene, dtype=np.float32)

    per_cam_in_bounds: dict[str, int] = {}
    per_cam_occluded_rejected: dict[str, int] = {}
    per_cam_visible_valid: dict[str, int] = {}

    for cam_idx, ch in enumerate(camera_channels):
        cam_sd = cam_samples.get(ch)
        img_bgr = cam_images_bgr.get(ch)
        if cam_sd is None or img_bgr is None or n_scene == 0:
            per_cam_in_bounds[ch] = 0
            per_cam_occluded_rejected[ch] = 0
            per_cam_visible_valid[ch] = 0
            continue

        K = cam_sd.calibrated_sensor.camera_intrinsic
        assert K is not None
        T_cam_from_global = invert_se3(cam_sd.T_global_from_sensor)
        pts_cam = transform_points(T_cam_from_global, pts_global_scene)
        z_cam = pts_cam[:, 2]  # Optical-axis Z-depth (NOT Euclidean range)

        depth_ok = np.isfinite(z_cam) & (z_cam > float(min_depth_m)) & (z_cam <= float(max_depth_m))
        cand_idx = np.nonzero(depth_ok)[0]
        if cand_idx.size == 0:
            per_cam_in_bounds[ch] = 0
            per_cam_occluded_rejected[ch] = 0
            per_cam_visible_valid[ch] = 0
            continue

        pc = pts_cam[cand_idx]
        zc = pc[:, 2]
        u = pc[:, 0] * K[0, 0] / zc + K[0, 2]
        v = pc[:, 1] * K[1, 1] / zc + K[1, 2]
        W_src, H_src = cam_sd.width, cam_sd.height
        inb = (u >= 0.0) & (u <= W_src - 1.001) & (v >= 0.0) & (v <= H_src - 1.001)

        inb_global_idx = cand_idx[inb]
        uv_inb = np.column_stack([u[inb], v[inb]])
        z_inb = zc[inb]
        per_cam_in_bounds[ch] = int(inb_global_idx.size)

        if inb_global_idx.size == 0:
            per_cam_occluded_rejected[ch] = 0
            per_cam_visible_valid[ch] = 0
            continue

        vis_ok = source_view_lidar_occlusion_filter(
            uv=uv_inb,
            z_cam=z_inb,
            width=W_src,
            height=H_src,
            cell_px=occ_cell_px,
            abs_margin_m=occ_abs_margin_m,
            rel_margin=occ_rel_margin,
        )
        per_cam_occluded_rejected[ch] = int(np.count_nonzero(~vis_ok))
        per_cam_visible_valid[ch] = int(np.count_nonzero(vis_ok))

        vis_idx = inb_global_idx[vis_ok]
        if vis_idx.size == 0:
            continue

        uv_vis = uv_inb[vis_ok]
        # Prefer camera where projected point is farther from image border (less edge distortion)
        du = np.minimum(uv_vis[:, 0], (W_src - 1.0) - uv_vis[:, 0]) / (0.5 * W_src)
        dv = np.minimum(uv_vis[:, 1], (H_src - 1.0) - uv_vis[:, 1]) / (0.5 * H_src)
        score = np.clip(np.minimum(du, dv), 0.01, 1.0).astype(np.float32)

        better = score > best_score[vis_idx]
        if not np.any(better):
            continue

        win_idx = vis_idx[better]
        win_uv = uv_vis[better]
        win_score = score[better]

        # Bilinear sample RGB from source image
        map_x = win_uv[:, 0].astype(np.float32).reshape(-1, 1)
        map_y = win_uv[:, 1].astype(np.float32).reshape(-1, 1)
        sampled_bgr = cv2.remap(
            img_bgr,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        ).reshape(-1, 3)

        best_score[win_idx] = win_score
        best_cam_id[win_idx] = np.int8(cam_idx)
        best_rgb[win_idx] = sampled_bgr
        best_conf[win_idx] = win_score

    associated = best_cam_id >= 0
    per_cam_assigned = {
        ch: int(np.count_nonzero(best_cam_id == idx)) for idx, ch in enumerate(camera_channels)
    }

    n_assoc = int(np.count_nonzero(associated))
    return PointCloudBundle(
        variant="C1",
        points_global=pts_global_scene[associated],
        rgb_bgr=best_rgb[associated],
        source_cam_id=best_cam_id[associated],
        confidence=best_conf[associated],
        physical_radius_m=np.full(n_assoc, float(c1_physical_radius_m), dtype=np.float32),
        allow_splat=np.ones(n_assoc, dtype=bool),
        is_sky_proxy=np.zeros(n_assoc, dtype=bool),
        ego_self_points_excluded=ego_excluded,
        total_raw_points_before_filter=n_raw,
        per_cam_point_counts=per_cam_assigned,
        extra_stats={
            "lidar_scene_points_after_ego_filter": n_scene,
            "lidar_associated_with_rgb": n_assoc,
            "per_cam_in_bounds_before_occlusion": per_cam_in_bounds,
            "per_cam_occluded_rejected": per_cam_occluded_rejected,
            "per_cam_visible_valid": per_cam_visible_valid,
        },
    )


def unproject_dense_depth_to_global(
    variant: str,
    depth_maps_by_cam: dict[str, np.ndarray],
    cam_samples: dict[str, SensorSampleData | None],
    cam_images_bgr: dict[str, np.ndarray | None],
    T_global_from_ego_target: np.ndarray,
    ground_normal_ego: np.ndarray,
    ground_d_ego: float,
    ego_bbox: EgoBBox,
    min_depth_m: float = 0.5,
    max_depth_m: float = 80.0,
    sky_proxy_depth_m: float = 70.0,
    no_splat_rel_thresh: float = 0.06,
    drop_rel_thresh: float = 0.15,
    ego_self_margin_m: float = 0.10,
    camera_channels: tuple[str, ...] = CAMERA_CHANNELS,
) -> tuple[PointCloudBundle, dict[str, dict[str, Any]]]:
    """
    Variants C2a / C2b: Unproject 6 causal camera dense optical-axis Z-depth maps into Global frame:
      - Exact resized camera intrinsics K_work matching working depth resolution (W_work, H_work).
      - Reject invalid, negative, non-finite, and extreme depth-discontinuity pixels.
      - Mark moderate depth-discontinuity pixels with allow_splat=False (never splat across edges).
      - Exclude Ego self-points inside ground-aligned EgoBBox.
      - Tag far upper-hemisphere pixels as sky proxy (reported separately).
    Returns (PointCloudBundle, discontinuity_diagnostics_by_cam).
    """
    T_ego_from_global_target = invert_se3(T_global_from_ego_target)

    pts_list: list[np.ndarray] = []
    rgb_list: list[np.ndarray] = []
    cam_id_list: list[np.ndarray] = []
    conf_list: list[np.ndarray] = []
    phys_rad_list: list[np.ndarray] = []
    allow_splat_list: list[np.ndarray] = []
    sky_list: list[np.ndarray] = []

    ego_excluded_total = 0
    total_raw_pixels = 0
    per_cam_counts: dict[str, int] = {}
    disc_diagnostics: dict[str, dict[str, Any]] = {}

    for cam_idx, ch in enumerate(camera_channels):
        cam_sd = cam_samples.get(ch)
        img_bgr = cam_images_bgr.get(ch)
        depth_z = depth_maps_by_cam.get(ch)

        if cam_sd is None or img_bgr is None or depth_z is None:
            per_cam_counts[ch] = 0
            disc_diagnostics[ch] = {"available": False}
            continue

        H_w, W_w = depth_z.shape
        total_raw_pixels += int(H_w * W_w)
        K_orig = cam_sd.calibrated_sensor.camera_intrinsic
        assert K_orig is not None
        K_work = scale_intrinsics(K_orig, cam_sd.width, cam_sd.height, W_w, H_w)

        img_work = cv2.resize(img_bgr, (W_w, H_w), interpolation=cv2.INTER_AREA)
        valid_depth = validate_depth_map(depth_z, min_depth_m=min_depth_m, max_depth_m=max_depth_m)

        disc = detect_depth_discontinuities(
            depth_z=depth_z,
            valid_mask=valid_depth,
            no_splat_rel_thresh=no_splat_rel_thresh,
            drop_rel_thresh=drop_rel_thresh,
        )
        no_splat_mask = disc["no_splat_mask"]
        drop_mask = disc["drop_mask"]
        rel_jump = disc["rel_jump"]

        keep_2d = valid_depth & (~drop_mask)
        ys, xs = np.nonzero(keep_2d)

        disc_diagnostics[ch] = {
            "available": True,
            "work_size_hw": [int(H_w), int(W_w)],
            "valid_depth_ratio": round(float(np.mean(valid_depth)), 5),
            "no_splat_discontinuity_ratio": round(float(disc["no_splat_ratio"]), 5),
            "dropped_discontinuity_ratio": round(float(disc["drop_ratio"]), 5),
            "rel_jump_map": rel_jump,
            "no_splat_mask": no_splat_mask,
            "drop_mask": drop_mask,
        }

        if ys.size == 0:
            per_cam_counts[ch] = 0
            continue

        z_vals = depth_z[ys, xs].astype(np.float64)
        u_vals = xs.astype(np.float64) + 0.5
        v_vals = ys.astype(np.float64) + 0.5

        x_cam = (u_vals - K_work[0, 2]) * z_vals / K_work[0, 0]
        y_cam = (v_vals - K_work[1, 2]) * z_vals / K_work[1, 1]
        pts_cam = np.column_stack([x_cam, y_cam, z_vals])

        # Transform via exact per-camera motion-compensated T_global_from_sensor
        pts_global = transform_points(cam_sd.T_global_from_sensor, pts_cam)

        # Exclude Ego self-points in target frame's ground-aligned Ego coordinates
        pts_ego_target = transform_points(T_ego_from_global_target, pts_global)
        is_ego = filter_ego_self_points(
            pts_ego_target, ground_normal_ego, ground_d_ego, ego_bbox, ego_self_margin_m
        )
        ego_excluded_total += int(np.count_nonzero(is_ego))

        keep = ~is_ego
        if not np.any(keep):
            per_cam_counts[ch] = 0
            continue

        ys_k, xs_k = ys[keep], xs[keep]
        pts_g_k = pts_global[keep]
        pts_e_k = pts_ego_target[keep]
        z_k = z_vals[keep]

        # Physical pixel footprint radius at depth z_k: 0.5 * z / f_work
        f_work = 0.5 * (K_work[0, 0] + K_work[1, 1])
        phys_rad = (0.55 * z_k / f_work).astype(np.float32)

        # Confidence combines border distance & smoothness (penalize depth discontinuities)
        du = np.minimum(xs_k.astype(np.float32), (W_w - 1.0) - xs_k.astype(np.float32)) / (0.5 * W_w)
        dv = np.minimum(ys_k.astype(np.float32), (H_w - 1.0) - ys_k.astype(np.float32)) / (0.5 * H_w)
        border_c = np.clip(np.minimum(du, dv) * 2.5, 0.1, 1.0)
        smooth_c = np.clip(1.0 - rel_jump[ys_k, xs_k] / max(float(drop_rel_thresh), 1e-3), 0.1, 1.0)
        conf = (border_c * smooth_c).astype(np.float32)

        # Sky proxy: far depth near model ceiling AND elevated above camera horizon
        cam_z_ego = float(cam_sd.calibrated_sensor.translation[2])
        sky_proxy = (z_k >= float(sky_proxy_depth_m)) & (pts_e_k[:, 2] > cam_z_ego + 0.5)

        pts_list.append(pts_g_k)
        rgb_list.append(img_work[ys_k, xs_k])
        cam_id_list.append(np.full(pts_g_k.shape[0], cam_idx, dtype=np.int8))
        conf_list.append(conf)
        phys_rad_list.append(phys_rad)
        allow_splat_list.append(~no_splat_mask[ys_k, xs_k])
        sky_list.append(sky_proxy)
        per_cam_counts[ch] = int(pts_g_k.shape[0])

    if pts_list:
        pts_all = np.concatenate(pts_list, axis=0)
        rgb_all = np.concatenate(rgb_list, axis=0)
        cid_all = np.concatenate(cam_id_list, axis=0)
        conf_all = np.concatenate(conf_list, axis=0)
        rad_all = np.concatenate(phys_rad_list, axis=0)
        splat_all = np.concatenate(allow_splat_list, axis=0)
        sky_all = np.concatenate(sky_list, axis=0)
    else:
        pts_all = np.zeros((0, 3), dtype=np.float64)
        rgb_all = np.zeros((0, 3), dtype=np.uint8)
        cid_all = np.zeros(0, dtype=np.int8)
        conf_all = np.zeros(0, dtype=np.float32)
        rad_all = np.zeros(0, dtype=np.float32)
        splat_all = np.zeros(0, dtype=bool)
        sky_all = np.zeros(0, dtype=bool)

    bundle = PointCloudBundle(
        variant=variant,
        points_global=pts_all,
        rgb_bgr=rgb_all,
        source_cam_id=cid_all,
        confidence=conf_all,
        physical_radius_m=rad_all,
        allow_splat=splat_all,
        is_sky_proxy=sky_all,
        ego_self_points_excluded=ego_excluded_total,
        total_raw_points_before_filter=total_raw_pixels,
        per_cam_point_counts=per_cam_counts,
        extra_stats={
            "source_sky_proxy_points": int(np.count_nonzero(sky_all)),
            "no_splat_boundary_points_kept": int(np.count_nonzero(~splat_all)),
        },
    )
    return bundle, disc_diagnostics