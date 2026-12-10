from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

from src.datasets.nuscenes_loader import CAMERA_CHANNELS, SensorSampleData
from src.geometry.ground_plane import build_ground_aligned_frame
from src.geometry.projection import (
    REGION_ASSUMED_BOWL,
    REGION_EGO_VEHICLE,
    REGION_GROUND_SUPPORTED,
    REGION_UNKNOWN,
    BowlConfig,
    EgoBBox,
    ProjectionConfig,
    compute_coverage_metrics,
    generate_chase_camera_rays,
    intersect_rays_aabb,
    intersect_rays_flat_ground,
    intersect_rays_ground_and_bowl,
    project_surface_to_source_camera,
)
from src.geometry.virtual_camera import CameraIntrinsics

# Distinct BGR palette for Source-Camera ID map
CAM_COLORS_BGR: list[tuple[int, int, int]] = [
    (220, 120, 40),   # 0: CAM_FRONT       (blue-ish)
    (40, 180, 240),   # 1: CAM_FRONT_LEFT  (orange-gold)
    (70, 200, 70),    # 2: CAM_FRONT_RIGHT (green)
    (60, 60, 220),    # 3: CAM_BACK        (red)
    (200, 90, 200),   # 4: CAM_BACK_LEFT   (purple)
    (210, 210, 60),   # 5: CAM_BACK_RIGHT  (cyan)
]
EGO_COLOR_BGR = (90, 90, 90)
UNKNOWN_COLOR_BGR = (20, 20, 20)


@dataclass
class RenderResult:
    baseline: str                # "B0" or "B1"
    rgb_bgr: np.ndarray          # (H, W, 3) uint8 BGR
    source_cam_id: np.ndarray    # (H, W) int8 (-1 unknown, 0..5 cam idx, 6 ego)
    texture_mask: np.ndarray     # (H, W) bool (true where valid camera texture sampled)
    grazing_conf: np.ndarray     # (H, W) float32 in [0, 1]
    surface_region: np.ndarray   # (H, W) uint8 (0 unknown, 1 ground, 2 bowl, 3 ego)
    unknown_mask: np.ndarray     # (H, W) bool ((~ego) & (~texture))
    ego_mask: np.ndarray         # (H, W) bool
    overlap_count: np.ndarray    # (H, W) uint8
    metrics: dict[str, float]
    timings_ms: dict[str, float]


class BowlRenderer:
    """
    Zero-training NumPy + OpenCV Inverse Projective Mapping renderer for:
      - B0: Flat Ground Plane Projection
      - B1: Ground + Paraboloid Bowl Projection
    No inpainting, no dynamic masking, no future data, no custom CUDA/ModernGL.
    """

    def __init__(
        self,
        intr: CameraIntrinsics,
        ego_bbox: EgoBBox,
        bowl_cfg: BowlConfig,
        proj_cfg: ProjectionConfig,
        camera_channels: tuple[str, ...] = CAMERA_CHANNELS,
    ) -> None:
        self.intr = intr
        self.ego_bbox = ego_bbox
        self.bowl_cfg = bowl_cfg
        self.proj_cfg = proj_cfg
        self.camera_channels = camera_channels

    def render(
        self,
        baseline: str,
        T_global_from_ego_target: np.ndarray,
        T_ego_from_chase: np.ndarray,
        ground_normal_ego: np.ndarray,
        ground_d_ego: float,
        source_cameras: dict[str, SensorSampleData | None],
        source_images_bgr: dict[str, np.ndarray | None],
    ) -> RenderResult:
        if baseline not in ("B0", "B1"):
            raise ValueError(f"Unsupported baseline '{baseline}'. Expected 'B0' or 'B1'.")

        H, W = self.intr.height, self.intr.width
        t_proj_start = time.perf_counter()

        # 1. Generate chase-camera rays in Ego frame
        origin_ego, dirs_ego = generate_chase_camera_rays(self.intr, T_ego_from_chase)

        # 2. Ray-surface intersection (B0 flat ground vs B1 ground + bowl)
        if baseline == "B0":
            surface_region, points_ego, normals_ego, t_surf = intersect_rays_flat_ground(
                origin_ego=origin_ego,
                dirs_ego=dirs_ego,
                ground_normal_ego=ground_normal_ego,
                ground_d_ego=ground_d_ego,
                max_ground_range_m=self.proj_cfg.max_ground_range_m,
            )
        else:
            surface_region, points_ego, normals_ego, t_surf = intersect_rays_ground_and_bowl(
                origin_ego=origin_ego,
                dirs_ego=dirs_ego,
                ground_normal_ego=ground_normal_ego,
                ground_d_ego=ground_d_ego,
                bowl_cfg=self.bowl_cfg,
            )

        # 3. Intersect Ego 3D proxy AABB in ground-aligned frame so Ego occludes behind-car rays
        #    and is strictly excluded from valid coverage metrics.
        _, T_g_from_ego = build_ground_aligned_frame(ground_normal_ego, ground_d_ego)
        R_ge = T_g_from_ego[:3, :3]
        origin_g = R_ge @ origin_ego + T_g_from_ego[:3, 3]
        dirs_g = dirs_ego @ R_ge.T
        bmin = np.array(
            [self.ego_bbox.x_min_m, self.ego_bbox.y_min_m, self.ego_bbox.z_min_above_ground_m],
            dtype=np.float64,
        )
        bmax = np.array(
            [self.ego_bbox.x_max_m, self.ego_bbox.y_max_m, self.ego_bbox.z_max_above_ground_m],
            dtype=np.float64,
        )
        ego_hit, t_ego, ego_normals_g = intersect_rays_aabb(origin_g, dirs_g, bmin, bmax)
        ego_mask = ego_hit & (t_ego <= t_surf)
        surface_region[ego_mask] = REGION_EGO_VEHICLE

        # Active non-ego surface pixels to project into the 6 causal cameras
        active_mask = (surface_region == REGION_GROUND_SUPPORTED) | (
            surface_region == REGION_ASSUMED_BOWL
        )
        active_ys, active_xs = np.nonzero(active_mask)

        R_ge_global = T_global_from_ego_target[:3, :3]
        t_ge_global = T_global_from_ego_target[:3, 3]
        if active_ys.size > 0:
            pts_active_global = points_ego[active_ys, active_xs] @ R_ge_global.T + t_ge_global
            nrm_active_global = normals_ego[active_ys, active_xs] @ R_ge_global.T
        else:
            pts_active_global = np.zeros((0, 3), dtype=np.float64)
            nrm_active_global = np.zeros((0, 3), dtype=np.float64)

        # 4. Inverse projective mapping for all 6 causal source cameras
        per_cam_proj: list[dict[str, np.ndarray] | None] = []
        for ch in self.camera_channels:
            cam_sd = source_cameras.get(ch)
            cam_img = source_images_bgr.get(ch)
            if cam_sd is None or cam_img is None or active_ys.size == 0:
                per_cam_proj.append(None)
                continue
            per_cam_proj.append(
                project_surface_to_source_camera(
                    points_global_valid=pts_active_global,
                    normals_global_valid=nrm_active_global,
                    cam_sample=cam_sd,
                    proj_cfg=self.proj_cfg,
                )
            )
        t_proj_end = time.perf_counter()

        # 5. ROI-cropped OpenCV bilinear sampling (cv2.remap) & weighted multi-camera blending
        t_blend_start = time.perf_counter()
        rgb_acc = np.zeros((H, W, 3), dtype=np.float32)
        w_acc = np.zeros((H, W), dtype=np.float32)
        grazing_acc = np.zeros((H, W), dtype=np.float32)
        best_w = np.zeros((H, W), dtype=np.float32)
        source_cam_id = np.full((H, W), -1, dtype=np.int8)
        overlap_count = np.zeros((H, W), dtype=np.uint8)

        for cam_idx, ch in enumerate(self.camera_channels):
            pdata = per_cam_proj[cam_idx]
            cam_img = source_images_bgr.get(ch)
            if pdata is None or cam_img is None:
                continue

            valid_local = pdata["valid"]
            if not np.any(valid_local):
                continue

            vy = active_ys[valid_local]
            vx = active_xs[valid_local]
            y0, y1 = int(vy.min()), int(vy.max()) + 1
            x0, x1 = int(vx.min()), int(vx.max()) + 1
            roi_h, roi_w = y1 - y0, x1 - x0

            ly = vy - y0
            lx = vx - x0
            map_x = np.full((roi_h, roi_w), -1.0, dtype=np.float32)
            map_y = np.full((roi_h, roi_w), -1.0, dtype=np.float32)
            w_sub = np.zeros((roi_h, roi_w), dtype=np.float32)
            g_sub = np.zeros((roi_h, roi_w), dtype=np.float32)

            map_x[ly, lx] = pdata["u"][valid_local]
            map_y[ly, lx] = pdata["v"][valid_local]
            w_sub[ly, lx] = pdata["weight"][valid_local]
            g_sub[ly, lx] = pdata["grazing_cos"][valid_local]

            sampled = cv2.remap(
                cam_img,
                map_x,
                map_y,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0),
            )

            rgb_acc[y0:y1, x0:x1] += sampled.astype(np.float32) * w_sub[..., None]
            w_acc[y0:y1, x0:x1] += w_sub
            grazing_acc[y0:y1, x0:x1] += g_sub * w_sub

            sub_valid = w_sub > 0.0
            overlap_count[y0:y1, x0:x1] += sub_valid.astype(np.uint8)

            better = w_sub > best_w[y0:y1, x0:x1]
            best_w[y0:y1, x0:x1] = np.where(better, w_sub, best_w[y0:y1, x0:x1])
            source_cam_id[y0:y1, x0:x1] = np.where(
                better, np.int8(cam_idx), source_cam_id[y0:y1, x0:x1]
            )

        texture_mask = (w_acc > 0.0) & (~ego_mask)
        unknown_mask = (~ego_mask) & (~texture_mask)

        rgb_out = np.zeros((H, W, 3), dtype=np.uint8)
        rgb_out[unknown_mask] = UNKNOWN_COLOR_BGR
        if np.any(texture_mask):
            inv_w = 1.0 / w_acc[texture_mask]
            rgb_out[texture_mask] = np.clip(
                np.rint(rgb_acc[texture_mask] * inv_w[:, None]), 0.0, 255.0
            ).astype(np.uint8)

        grazing_conf = np.zeros((H, W), dtype=np.float32)
        if np.any(texture_mask):
            grazing_conf[texture_mask] = np.clip(
                grazing_acc[texture_mask] / w_acc[texture_mask], 0.0, 1.0
            )

        # Render neutral directional-shaded Ego proxy box (strictly excluded from coverage!)
        if np.any(ego_mask):
            light_dir = np.array([-0.4, 0.3, 0.86], dtype=np.float64)
            light_dir /= np.linalg.norm(light_dir)
            shade = np.clip(0.35 + 0.55 * np.maximum(ego_normals_g[ego_mask] @ light_dir, 0.0), 0.25, 0.95)
            ego_bgr = np.stack([shade * 150.0, shade * 145.0, shade * 140.0], axis=-1).astype(np.uint8)
            rgb_out[ego_mask] = ego_bgr
            source_cam_id[ego_mask] = np.int8(len(self.camera_channels))

        t_blend_end = time.perf_counter()

        metrics = compute_coverage_metrics(
            surface_region=surface_region,
            texture_mask=texture_mask,
            grazing_conf=grazing_conf,
            overlap_count=overlap_count,
            source_cam_id=source_cam_id,
            camera_channels=self.camera_channels,
        )

        proj_ms = (t_proj_end - t_proj_start) * 1000.0
        blend_ms = (t_blend_end - t_blend_start) * 1000.0
        timings_ms = {
            "projection_ms": proj_ms,
            "blending_ms": blend_ms,
            "render_total_ms": proj_ms + blend_ms,
        }

        return RenderResult(
            baseline=baseline,
            rgb_bgr=rgb_out,
            source_cam_id=source_cam_id,
            texture_mask=texture_mask,
            grazing_conf=grazing_conf,
            surface_region=surface_region,
            unknown_mask=unknown_mask,
            ego_mask=ego_mask,
            overlap_count=overlap_count,
            metrics=metrics,
            timings_ms=timings_ms,
        )


def _stamp_label(img_bgr: np.ndarray, text: str) -> np.ndarray:
    out = img_bgr.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 32), (18, 18, 18), -1)
    cv2.putText(out, text, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (245, 245, 245), 1, cv2.LINE_AA)
    return out


def colorize_source_cam_id(
    source_cam_id: np.ndarray,
    camera_channels: tuple[str, ...] = CAMERA_CHANNELS,
) -> np.ndarray:
    H, W = source_cam_id.shape
    vis = np.full((H, W, 3), UNKNOWN_COLOR_BGR, dtype=np.uint8)
    for idx, color in enumerate(CAM_COLORS_BGR[: len(camera_channels)]):
        vis[source_cam_id == idx] = color
    vis[source_cam_id == len(camera_channels)] = EGO_COLOR_BGR

    # Compact legend in bottom-left
    x0, y0 = 10, H - 155
    cv2.rectangle(vis, (x0 - 4, y0 - 6), (x0 + 175, H - 8), (15, 15, 15), -1)
    for idx, ch in enumerate(camera_channels):
        yy = y0 + idx * 19
        cv2.rectangle(vis, (x0, yy), (x0 + 14, yy + 13), CAM_COLORS_BGR[idx], -1)
        cv2.putText(
            vis, ch.replace("CAM_", ""), (x0 + 20, yy + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 235, 235), 1
        )
    yy = y0 + len(camera_channels) * 19
    cv2.rectangle(vis, (x0, yy), (x0 + 14, yy + 13), EGO_COLOR_BGR, -1)
    cv2.putText(vis, "EGO (excluded)", (x0 + 20, yy + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 235, 235), 1)
    return vis


def colorize_grazing_conf(grazing_conf: np.ndarray, texture_mask: np.ndarray, ego_mask: np.ndarray) -> np.ndarray:
    # Scale cos(theta) in [0, 0.5] to full colormap dynamic range for road/bowl readability
    scaled = np.clip(grazing_conf / 0.5, 0.0, 1.0)
    u8 = (scaled * 255.0).round().astype(np.uint8)
    vis = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
    vis[~texture_mask] = UNKNOWN_COLOR_BGR
    vis[ego_mask] = EGO_COLOR_BGR
    return vis


def colorize_surface_region(surface_region: np.ndarray, texture_mask: np.ndarray) -> np.ndarray:
    """
    Colorize explicit epistemic categories:
      - Bright green : Ground-supported + textured
      - Dark green   : Ground-supported surface but no camera texture (blind spot)
      - Orange/amber : Assumed Bowl wall (structural prior) + textured
      - Dark brown   : Assumed Bowl wall without camera texture
      - Gray         : Ego vehicle proxy (excluded from coverage)
      - Dark black   : Unknown / sky / out of surface
    """
    H, W = surface_region.shape
    vis = np.full((H, W, 3), UNKNOWN_COLOR_BGR, dtype=np.uint8)
    vis[(surface_region == REGION_GROUND_SUPPORTED) & texture_mask] = (65, 200, 75)
    vis[(surface_region == REGION_GROUND_SUPPORTED) & (~texture_mask)] = (25, 80, 30)
    vis[(surface_region == REGION_ASSUMED_BOWL) & texture_mask] = (35, 165, 245)
    vis[(surface_region == REGION_ASSUMED_BOWL) & (~texture_mask)] = (25, 65, 105)
    vis[surface_region == REGION_EGO_VEHICLE] = EGO_COLOR_BGR

    x0, y0 = 10, H - 122
    cv2.rectangle(vis, (x0 - 4, y0 - 6), (x0 + 255, H - 8), (15, 15, 15), -1)
    entries = [
        ((65, 200, 75), "Ground-supported + Texture"),
        ((25, 80, 30), "Ground-supported (No Tex)"),
        ((35, 165, 245), "Assumed Bowl Prior + Tex"),
        ((90, 90, 90), "Ego Proxy (Excluded)"),
        ((20, 20, 20), "Unknown / Sky"),
    ]
    for i, (col, lbl) in enumerate(entries):
        yy = y0 + i * 21
        cv2.rectangle(vis, (x0, yy), (x0 + 14, yy + 13), col, -1)
        cv2.putText(vis, lbl, (x0 + 20, yy + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (235, 235, 235), 1)
    return vis


def colorize_binary_mask(mask: np.ndarray, ego_mask: np.ndarray, fg_bgr: tuple[int, int, int]) -> np.ndarray:
    H, W = mask.shape
    vis = np.full((H, W, 3), (25, 25, 25), dtype=np.uint8)
    vis[mask] = fg_bgr
    vis[ego_mask] = EGO_COLOR_BGR
    return vis


def build_diagnostic_grid(
    res_b0: RenderResult,
    res_b1: RenderResult,
    frame_idx: int,
    height_m: float,
    ground_source: str,
) -> np.ndarray:
    """2x4 diagnostic comparison grid for ChatGPT / Gemini / Project Lead review."""
    tile_w, tile_h = 512, 288

    def _tile(img: np.ndarray, title: str) -> np.ndarray:
        return _stamp_label(cv2.resize(img, (tile_w, tile_h), interpolation=cv2.INTER_AREA), title)

    m0 = res_b0.metrics
    m1 = res_b1.metrics

    row1 = [
        _tile(
            res_b0.rgb_bgr,
            f"KF{frame_idx:03d} h={height_m:.1f}m | B0 Flat Ground (Tex {100*m0['texture_available_ratio_non_ego']:.1f}%)",
        ),
        _tile(
            res_b1.rgb_bgr,
            f"B1 Ground+Bowl (Tex {100*m1['texture_available_ratio_non_ego']:.1f}% | {ground_source})",
        ),
        _tile(colorize_source_cam_id(res_b1.source_cam_id), "B1 Source-Camera ID Map"),
        _tile(
            colorize_surface_region(res_b1.surface_region, res_b1.texture_mask),
            f"B1 Ground ({100*m1['ground_supported_textured_ratio_non_ego']:.1f}%) vs Bowl ({100*m1['assumed_bowl_textured_ratio_non_ego']:.1f}%)",
        ),
    ]
    row2 = [
        _tile(
            colorize_binary_mask(res_b1.texture_mask, res_b1.ego_mask, (240, 240, 240)),
            f"B1 Texture Coverage Mask ({100*m1['texture_available_ratio_non_ego']:.1f}%)",
        ),
        _tile(
            colorize_grazing_conf(res_b1.grazing_conf, res_b1.texture_mask, res_b1.ego_mask),
            f"B1 Grazing cos(theta) (med={m1['median_grazing_cos']:.3f})",
        ),
        _tile(
            colorize_binary_mask(res_b1.unknown_mask, res_b1.ego_mask, (50, 60, 235)),
            f"B1 Unknown Region ({100*m1['unknown_ratio_non_ego']:.1f}%)",
        ),
        _tile(
            colorize_binary_mask(res_b0.unknown_mask, res_b0.ego_mask, (50, 60, 235)),
            f"B0 Unknown Region ({100*m0['unknown_ratio_non_ego']:.1f}%)",
        ),
    ]
    return np.vstack([np.hstack(row1), np.hstack(row2)])


def build_height_comparison_grid(
    results_by_height: dict[float, tuple[RenderResult, RenderResult]],
    frame_idx: int,
) -> np.ndarray:
    """3-row x 2-col RGB comparison grid: rows = heights (2.2, 2.6, 3.2m), cols = B0 vs B1."""
    tile_w, tile_h = 640, 360
    rows = []
    for h in sorted(results_by_height.keys()):
        res_b0, res_b1 = results_by_height[h]
        m0, m1 = res_b0.metrics, res_b1.metrics
        t0 = _stamp_label(
            cv2.resize(res_b0.rgb_bgr, (tile_w, tile_h), interpolation=cv2.INTER_AREA),
            f"KF{frame_idx:03d} | h={h:.1f}m | B0 Flat Ground (GroundTex={100*m0['ground_supported_textured_ratio_non_ego']:.1f}%, Unk={100*m0['unknown_ratio_non_ego']:.1f}%)",
        )
        t1 = _stamp_label(
            cv2.resize(res_b1.rgb_bgr, (tile_w, tile_h), interpolation=cv2.INTER_AREA),
            f"KF{frame_idx:03d} | h={h:.1f}m | B1 Ground+Bowl (Gnd={100*m1['ground_supported_textured_ratio_non_ego']:.1f}%, Bowl={100*m1['assumed_bowl_textured_ratio_non_ego']:.1f}%, Unk={100*m1['unknown_ratio_non_ego']:.1f}%)",
        )
        rows.append(np.hstack([t0, t1]))
    return np.vstack(rows)