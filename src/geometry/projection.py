from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.datasets.nuscenes_loader import SensorSampleData
from src.geometry.ground_plane import build_ground_aligned_frame
from src.geometry.transforms import invert_se3
from src.geometry.virtual_camera import CameraIntrinsics

# Explicit semantic surface region IDs (Scientific Controls #1, #2, #3)
REGION_UNKNOWN = 0           # No surface intersection / sky / beyond range
REGION_GROUND_SUPPORTED = 1  # Hit flat local ground plane (estimated from LiDAR)
REGION_ASSUMED_BOWL = 2      # Hit curved Bowl wall (structural prior, NOT reconstructed GT)
REGION_EGO_VEHICLE = 3       # Hit Ego 3D bounding box (excluded from valid coverage)


@dataclass(frozen=True)
class EgoBBox:
    x_min_m: float = -0.90
    x_max_m: float = 3.18
    y_min_m: float = -0.865
    y_max_m: float = 0.865
    z_min_above_ground_m: float = 0.0
    z_max_above_ground_m: float = 1.56

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> EgoBBox:
        return cls(
            x_min_m=float(d["x_min_m"]),
            x_max_m=float(d["x_max_m"]),
            y_min_m=float(d["y_min_m"]),
            y_max_m=float(d["y_max_m"]),
            z_min_above_ground_m=float(d["z_min_above_ground_m"]),
            z_max_above_ground_m=float(d["z_max_above_ground_m"]),
        )


@dataclass(frozen=True)
class BowlConfig:
    center_x_ego_m: float = 1.0
    center_y_ego_m: float = 0.0
    flat_radius_m: float = 14.0
    max_radius_m: float = 45.0
    max_height_m: float = 15.0

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> BowlConfig:
        cfg = cls(
            center_x_ego_m=float(d["center_x_ego_m"]),
            center_y_ego_m=float(d["center_y_ego_m"]),
            flat_radius_m=float(d["flat_radius_m"]),
            max_radius_m=float(d["max_radius_m"]),
            max_height_m=float(d["max_height_m"]),
        )
        if not (0.0 < cfg.flat_radius_m < cfg.max_radius_m):
            raise ValueError(f"Require 0 < flat_radius_m < max_radius_m, got {cfg}")
        if cfg.max_height_m <= 0.0:
            raise ValueError(f"Require max_height_m > 0, got {cfg}")
        return cfg

    @property
    def paraboloid_coeff(self) -> float:
        """Coefficient a in z(r) = a * (r^2 - R_flat^2) such that z(R_max) = H_max."""
        return self.max_height_m / (self.max_radius_m**2 - self.flat_radius_m**2)


@dataclass(frozen=True)
class ProjectionConfig:
    max_ground_range_m: float = 60.0
    min_cam_depth_m: float = 0.5
    max_cam_depth_m: float = 80.0
    min_grazing_cos: float = 0.03
    border_feather_px: float = 48.0
    grazing_weight_power: float = 1.5

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ProjectionConfig:
        return cls(
            max_ground_range_m=float(d["max_ground_range_m"]),
            min_cam_depth_m=float(d["min_cam_depth_m"]),
            max_cam_depth_m=float(d["max_cam_depth_m"]),
            min_grazing_cos=float(d["min_grazing_cos"]),
            border_feather_px=float(d["border_feather_px"]),
            grazing_weight_power=float(d["grazing_weight_power"]),
        )


def generate_chase_camera_rays(
    intr: CameraIntrinsics,
    T_ego_from_cam: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate unit ray directions in Ego frame for every pixel center (u+0.5, v+0.5).
    Returns:
      origin_ego: (3,) float64
      dirs_ego:   (H, W, 3) float64 unit vectors
    """
    u = np.arange(intr.width, dtype=np.float64) + 0.5
    v = np.arange(intr.height, dtype=np.float64) + 0.5
    uu, vv = np.meshgrid(u, v)

    x_cam = (uu - intr.cx) / intr.fx
    y_cam = (vv - intr.cy) / intr.fy
    z_cam = np.ones_like(x_cam)
    dirs_cam = np.stack([x_cam, y_cam, z_cam], axis=-1)
    dirs_cam /= np.linalg.norm(dirs_cam, axis=-1, keepdims=True)

    R = T_ego_from_cam[:3, :3]
    origin_ego = T_ego_from_cam[:3, 3].copy()
    dirs_ego = dirs_cam @ R.T
    return origin_ego, dirs_ego


def intersect_rays_aabb(
    origin: np.ndarray,
    dirs: np.ndarray,
    box_min: np.ndarray,
    box_max: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Slab-method ray-AABB intersection in ground-aligned Ego coordinates.
    Returns:
      hit_mask: (H, W) bool
      t_hit:    (H, W) float64 (positive entry distance, inf on miss)
      normals:  (H, W, 3) float64 approximate outward face normals for Ego visualization
    """
    H, W, _ = dirs.shape
    inv_d = np.where(np.abs(dirs) > 1e-12, 1.0 / np.where(np.abs(dirs) > 1e-12, dirs, 1.0), np.inf)

    t0 = (box_min[None, None, :] - origin[None, None, :]) * inv_d
    t1 = (box_max[None, None, :] - origin[None, None, :]) * inv_d

    tmin_axis = np.minimum(t0, t1)
    tmax_axis = np.maximum(t0, t1)

    t_enter = np.max(tmin_axis, axis=-1)
    t_exit = np.min(tmax_axis, axis=-1)

    hit_mask = (t_exit >= np.maximum(t_enter, 0.0)) & (t_exit > 1e-6)
    t_hit = np.where(hit_mask, np.maximum(t_enter, 0.0), np.inf)

    # Identify hit face normal for clean shaded Ego proxy rendering
    axis_idx = np.argmax(tmin_axis, axis=-1)
    normals = np.zeros((H, W, 3), dtype=np.float64)
    for ax in range(3):
        sel = hit_mask & (axis_idx == ax)
        normals[sel, ax] = -np.sign(dirs[sel, ax])
    return hit_mask, t_hit, normals


def intersect_rays_flat_ground(
    origin_ego: np.ndarray,
    dirs_ego: np.ndarray,
    ground_normal_ego: np.ndarray,
    ground_d_ego: float,
    max_ground_range_m: float = 60.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    B0 baseline surface: intersect rays with the estimated flat ground plane
    n . p + d = 0 within horizontal range <= max_ground_range_m.
    Returns (region_type, points_ego, normals_ego, t_hit).
    """
    T_ego_from_g, T_g_from_ego = build_ground_aligned_frame(ground_normal_ego, ground_d_ego)
    R_ge = T_g_from_ego[:3, :3]
    origin_g = R_ge @ origin_ego + T_g_from_ego[:3, 3]
    dirs_g = dirs_ego @ R_ge.T

    H, W, _ = dirs_ego.shape
    dz = dirs_g[..., 2]
    oz = origin_g[2]

    down = dz < -1e-7
    t_g = np.where(down, -oz / np.where(down, dz, -1.0), np.inf)
    px = origin_g[0] + t_g * dirs_g[..., 0]
    py = origin_g[1] + t_g * dirs_g[..., 1]
    r = np.hypot(px, py)

    hit = down & (t_g > 0.0) & (r <= float(max_ground_range_m))

    region_type = np.where(hit, REGION_GROUND_SUPPORTED, REGION_UNKNOWN).astype(np.uint8)
    t_hit = np.where(hit, t_g, np.inf)

    pts_g = np.zeros((H, W, 3), dtype=np.float64)
    pts_g[hit, 0] = px[hit]
    pts_g[hit, 1] = py[hit]
    pts_g[hit, 2] = 0.0

    R_eg = T_ego_from_g[:3, :3]
    t_eg = T_ego_from_g[:3, 3]
    points_ego = np.zeros((H, W, 3), dtype=np.float64)
    points_ego[hit] = pts_g[hit] @ R_eg.T + t_eg

    n_unit = R_eg[:, 2]
    normals_ego = np.zeros((H, W, 3), dtype=np.float64)
    normals_ego[hit] = n_unit
    return region_type, points_ego, normals_ego, t_hit


def intersect_rays_ground_and_bowl(
    origin_ego: np.ndarray,
    dirs_ego: np.ndarray,
    ground_normal_ego: np.ndarray,
    ground_d_ego: float,
    bowl_cfg: BowlConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    B1 baseline surface: piecewise exact flat ground + smooth closed-form paraboloid Bowl wall:
      - Flat ground: z = 0                           for r <= R_flat   (REGION_GROUND_SUPPORTED)
      - Bowl wall:   z = a * (r^2 - R_flat^2)        for R_flat < r <= R_max, z <= H_max
                                                                       (REGION_ASSUMED_BOWL)
    where r = hypot(x - bowl_cx, y - bowl_cy) in the ground-aligned frame.
    Returns (region_type, points_ego, normals_ego, t_hit).
    """
    T_ego_from_g, T_g_from_ego = build_ground_aligned_frame(ground_normal_ego, ground_d_ego)
    R_ge = T_g_from_ego[:3, :3]
    origin_g = R_ge @ origin_ego + T_g_from_ego[:3, 3]
    dirs_g = dirs_ego @ R_ge.T

    H, W, _ = dirs_ego.shape
    cx, cy = bowl_cfg.center_x_ego_m, bowl_cfg.center_y_ego_m
    R_flat = bowl_cfg.flat_radius_m
    R_max = bowl_cfg.max_radius_m
    H_max = bowl_cfg.max_height_m
    a = bowl_cfg.paraboloid_coeff

    ox = origin_g[0] - cx
    oy = origin_g[1] - cy
    oz = origin_g[2]
    dx = dirs_g[..., 0]
    dy = dirs_g[..., 1]
    dz = dirs_g[..., 2]

    # 1. Flat ground intersection inside r <= R_flat
    down = dz < -1e-7
    t_flat = np.where(down, -oz / np.where(down, dz, -1.0), np.inf)
    fx_pt = ox + t_flat * dx
    fy_pt = oy + t_flat * dy
    fr = np.hypot(fx_pt, fy_pt)
    hit_flat = down & (t_flat > 0.0) & (fr <= R_flat)
    t_flat = np.where(hit_flat, t_flat, np.inf)

    # 2. Exact closed-form paraboloid Bowl intersection:
    #    a * ((ox + t dx)^2 + (oy + t dy)^2 - R_flat^2) - (oz + t dz) = 0
    A = a * (dx * dx + dy * dy)
    B = 2.0 * a * (ox * dx + oy * dy) - dz
    C = a * (ox * ox + oy * oy - R_flat * R_flat) - oz
    disc = B * B - 4.0 * A * C

    valid_q = (A > 1e-12) & (disc >= 0.0)
    sqrt_d = np.sqrt(np.maximum(disc, 0.0))
    denom = np.where(valid_q, 2.0 * A, 1.0)
    t_r1 = np.where(valid_q, (-B - sqrt_d) / denom, np.inf)
    t_r2 = np.where(valid_q, (-B + sqrt_d) / denom, np.inf)

    def _valid_bowl_root(t_cand: np.ndarray) -> np.ndarray:
        px = ox + t_cand * dx
        py = oy + t_cand * dy
        pz = oz + t_cand * dz
        rr = np.hypot(px, py)
        return (
            valid_q
            & (t_cand > 1e-6)
            & (rr >= R_flat - 1e-6)
            & (rr <= R_max + 1e-6)
            & (pz >= -1e-6)
            & (pz <= H_max + 1e-6)
        )

    ok1 = _valid_bowl_root(t_r1)
    ok2 = _valid_bowl_root(t_r2)
    t_bowl = np.where(ok1, t_r1, np.where(ok2, t_r2, np.inf))
    hit_bowl = ok1 | ok2

    # Choose nearest positive intersection between flat ground and bowl wall
    use_flat = hit_flat & (t_flat <= t_bowl)
    use_bowl = hit_bowl & (~use_flat)
    any_hit = use_flat | use_bowl

    region_type = np.full((H, W), REGION_UNKNOWN, dtype=np.uint8)
    region_type[use_flat] = REGION_GROUND_SUPPORTED
    region_type[use_bowl] = REGION_ASSUMED_BOWL

    t_hit = np.where(use_flat, t_flat, np.where(use_bowl, t_bowl, np.inf))

    # Build 3D points and exact inward/upward analytical surface normals in ground frame
    pts_g = np.zeros((H, W, 3), dtype=np.float64)
    normals_g = np.zeros((H, W, 3), dtype=np.float64)

    if np.any(use_flat):
        pts_g[use_flat, 0] = origin_g[0] + t_hit[use_flat] * dx[use_flat]
        pts_g[use_flat, 1] = origin_g[1] + t_hit[use_flat] * dy[use_flat]
        pts_g[use_flat, 2] = 0.0
        normals_g[use_flat, 2] = 1.0

    if np.any(use_bowl):
        bx_rel = ox + t_hit[use_bowl] * dx[use_bowl]
        by_rel = oy + t_hit[use_bowl] * dy[use_bowl]
        bz = oz + t_hit[use_bowl] * dz[use_bowl]
        pts_g[use_bowl, 0] = bx_rel + cx
        pts_g[use_bowl, 1] = by_rel + cy
        pts_g[use_bowl, 2] = bz

        # F(x,y,z) = z - a * ((x-cx)^2 + (y-cy)^2 - R_flat^2) = 0 -> grad F points inward/upward
        nx = -2.0 * a * bx_rel
        ny = -2.0 * a * by_rel
        nz = np.ones_like(nx)
        n_len = np.sqrt(nx * nx + ny * ny + nz * nz)
        normals_g[use_bowl, 0] = nx / n_len
        normals_g[use_bowl, 1] = ny / n_len
        normals_g[use_bowl, 2] = nz / n_len

    R_eg = T_ego_from_g[:3, :3]
    t_eg = T_ego_from_g[:3, 3]
    points_ego = np.zeros((H, W, 3), dtype=np.float64)
    normals_ego = np.zeros((H, W, 3), dtype=np.float64)
    if np.any(any_hit):
        points_ego[any_hit] = pts_g[any_hit] @ R_eg.T + t_eg
        normals_ego[any_hit] = normals_g[any_hit] @ R_eg.T

    return region_type, points_ego, normals_ego, t_hit


def project_surface_to_source_camera(
    points_global_valid: np.ndarray,
    normals_global_valid: np.ndarray,
    cam_sample: SensorSampleData,
    proj_cfg: ProjectionConfig,
) -> dict[str, np.ndarray]:
    """
    Inverse projective mapping from active 3D surface points (N, 3) in Global frame
    into one causal source camera using its exact motion-compensated pose T_cam_from_global.

    Checks:
      1. Positive camera depth (min_cam_depth_m < Z < max_cam_depth_m)
      2. Source image bounds (0 <= u < W - 1 and 0 <= v < H - 1)
      3. Grazing angle (cos_theta = normal . dir_to_cam >= min_grazing_cos)
    Computes smooth blending weight combining grazing confidence and border feathering.
    """
    K = cam_sample.calibrated_sensor.camera_intrinsic
    if K is None:
        raise ValueError(f"Channel {cam_sample.channel} has no camera intrinsics.")

    T_global_from_cam = cam_sample.T_global_from_sensor
    T_cam_from_global = invert_se3(T_global_from_cam)

    R_cg = T_cam_from_global[:3, :3].astype(np.float32)
    t_cg = T_cam_from_global[:3, 3].astype(np.float32)
    cam_origin_global = T_global_from_cam[:3, 3].astype(np.float32)

    pts = points_global_valid.astype(np.float32, copy=False)
    nrm = normals_global_valid.astype(np.float32, copy=False)

    pts_cam = pts @ R_cg.T + t_cg
    z = pts_cam[:, 2]
    depth_ok = (z > float(proj_cfg.min_cam_depth_m)) & (z < float(proj_cfg.max_cam_depth_m))

    inv_z = np.where(depth_ok, 1.0 / np.where(depth_ok, z, 1.0), 0.0).astype(np.float32)
    u = pts_cam[:, 0] * np.float32(K[0, 0]) * inv_z + np.float32(K[0, 2])
    v = pts_cam[:, 1] * np.float32(K[1, 1]) * inv_z + np.float32(K[1, 2])

    W_src = float(cam_sample.width)
    H_src = float(cam_sample.height)
    in_bounds = depth_ok & (u >= 0.0) & (u <= W_src - 1.001) & (v >= 0.0) & (v <= H_src - 1.001)

    # Grazing angle cos(theta) = dot(surface_normal, unit_vec_to_camera)
    vec_to_cam = cam_origin_global[None, :] - pts
    dist = np.linalg.norm(vec_to_cam, axis=1)
    inv_dist = np.where(dist > 1e-6, 1.0 / np.where(dist > 1e-6, dist, 1.0), 0.0).astype(np.float32)
    grazing_cos = np.sum(nrm * vec_to_cam, axis=1) * inv_dist
    grazing_ok = grazing_cos >= float(proj_cfg.min_grazing_cos)

    valid = in_bounds & grazing_ok

    # Smooth blend weight: border feathering x grazing confidence^p x optical-axis preference
    feather = max(float(proj_cfg.border_feather_px), 1.0)
    dist_border = np.minimum(
        np.minimum(u, (W_src - 1.0) - u),
        np.minimum(v, (H_src - 1.0) - v),
    )
    w_border = np.clip(dist_border / feather, 0.0, 1.0).astype(np.float32)
    # Slight smoothstep on border weight
    w_border = w_border * w_border * (3.0 - 2.0 * w_border)

    # Prefer cameras where the point is closer to optical center (less lens/perspective stretch)
    cos_fov = np.clip(z * inv_dist, 0.0, 1.0).astype(np.float32)
    w_grazing = np.power(np.clip(grazing_cos, 0.0, 1.0), float(proj_cfg.grazing_weight_power)).astype(
        np.float32
    )
    weight = np.where(valid, np.maximum(w_border * w_grazing * (cos_fov * cos_fov), 1e-6), 0.0).astype(
        np.float32
    )

    return {
        "u": u,
        "v": v,
        "valid": valid,
        "grazing_cos": np.where(valid, grazing_cos, 0.0).astype(np.float32),
        "weight": weight,
    }


def compute_coverage_metrics(
    surface_region: np.ndarray,
    texture_mask: np.ndarray,
    grazing_conf: np.ndarray,
    overlap_count: np.ndarray,
    source_cam_id: np.ndarray,
    camera_channels: tuple[str, ...],
) -> dict[str, float]:
    """
    Compute scientifically separated coverage metrics (Controls #1, #2, #3):
      - Ego vehicle pixels are strictly EXCLUDED from the valid-coverage denominator.
      - Texture availability is separated into:
          (a) ground_supported_textured_ratio (flat LiDAR-estimated road plane)
          (b) assumed_bowl_textured_ratio     (structural prior Bowl wall)
      - Unknown region = non-ego pixels with no valid camera texture.
    """
    total_px = float(surface_region.size)
    ego_mask = surface_region == REGION_EGO_VEHICLE
    non_ego_mask = ~ego_mask
    non_ego_px = float(np.count_nonzero(non_ego_mask))
    denom = max(non_ego_px, 1.0)

    ground_hit = surface_region == REGION_GROUND_SUPPORTED
    bowl_hit = surface_region == REGION_ASSUMED_BOWL
    tex_non_ego = texture_mask & non_ego_mask
    ground_tex = ground_hit & tex_non_ego
    bowl_tex = bowl_hit & tex_non_ego
    unknown_non_ego = non_ego_mask & (~tex_non_ego)
    overlap_non_ego = non_ego_mask & (overlap_count >= 2)

    if np.any(tex_non_ego):
        mean_grazing = float(np.mean(grazing_conf[tex_non_ego]))
        median_grazing = float(np.median(grazing_conf[tex_non_ego]))
        p10_grazing = float(np.percentile(grazing_conf[tex_non_ego], 10))
    else:
        mean_grazing = median_grazing = p10_grazing = 0.0

    metrics: dict[str, float] = {
        "ego_pixel_ratio": float(np.count_nonzero(ego_mask)) / total_px,
        "surface_hit_ratio_non_ego": float(np.count_nonzero(ground_hit | bowl_hit)) / denom,
        "ground_surface_ratio_non_ego": float(np.count_nonzero(ground_hit)) / denom,
        "bowl_surface_ratio_non_ego": float(np.count_nonzero(bowl_hit)) / denom,
        "texture_available_ratio_non_ego": float(np.count_nonzero(tex_non_ego)) / denom,
        "ground_supported_textured_ratio_non_ego": float(np.count_nonzero(ground_tex)) / denom,
        "assumed_bowl_textured_ratio_non_ego": float(np.count_nonzero(bowl_tex)) / denom,
        "unknown_ratio_non_ego": float(np.count_nonzero(unknown_non_ego)) / denom,
        "multi_cam_overlap_ratio_non_ego": float(np.count_nonzero(overlap_non_ego)) / denom,
        "mean_grazing_cos": mean_grazing,
        "median_grazing_cos": median_grazing,
        "p10_grazing_cos": p10_grazing,
    }

    for cam_idx, ch in enumerate(camera_channels):
        metrics[f"share_{ch}"] = float(np.count_nonzero((source_cam_id == cam_idx) & tex_non_ego)) / denom

    return metrics