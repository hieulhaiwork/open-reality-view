from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

from src.datasets.nuscenes_loader import CAMERA_CHANNELS
from src.geometry.ground_plane import build_ground_aligned_frame
from src.geometry.projection import (
    EgoBBox,
    generate_chase_camera_rays,
    intersect_rays_aabb,
)
from src.geometry.reprojection import PointCloudBundle
from src.geometry.transforms import invert_se3
from src.geometry.virtual_camera import CameraIntrinsics
from src.rendering.bowl_renderer import (
    EGO_COLOR_BGR,
    UNKNOWN_COLOR_BGR,
    RenderResult,
    _stamp_label,
    colorize_binary_mask,
    colorize_source_cam_id,
)

# Disk pixel offsets by integer radius (strictly bounded, never oversized)
_OFFSETS_R1: tuple[tuple[int, int], ...] = (
    (-1, 0), (1, 0), (0, -1), (0, 1),
    (-1, -1), (-1, 1), (1, -1), (1, 1),
)
_OFFSETS_R2: tuple[tuple[int, int], ...] = (
    (-2, 0), (2, 0), (0, -2), (0, 2),
    (-2, -1), (-2, 1), (2, -1), (2, 1),
    (-1, -2), (1, -2), (-1, 2), (1, 2),
)
_OFFSETS_R3: tuple[tuple[int, int], ...] = (
    (-3, 0), (3, 0), (0, -3), (0, 3),
    (-3, -1), (-3, 1), (3, -1), (3, 1),
    (-1, -3), (1, -3), (-1, 3), (1, 3),
    (-2, -2), (-2, 2), (2, -2), (2, 2),
)


@dataclass
class PointRenderResult:
    variant: str                      # "C1" | "C2a" | "C2b"
    rgb_bgr: np.ndarray               # (H, W, 3) uint8 splatted final render
    raw_rgb_bgr: np.ndarray           # (H, W, 3) uint8 strict 1-pixel Z-buffer render
    depth_z_m: np.ndarray             # (H, W) float32 optical-axis Z-depth (NaN on unknown/ego)
    raw_depth_z_m: np.ndarray         # (H, W) float32 strict 1-pixel Z-depth
    raw_point_mask: np.ndarray        # (H, W) bool non-ego pixels hit by >=1 raw point
    splat_coverage_mask: np.ndarray   # (H, W) bool non-ego pixels covered after bounded splat
    unknown_mask: np.ndarray          # (H, W) bool (~ego) & (~splat_coverage_mask)
    ego_mask: np.ndarray              # (H, W) bool Ego proxy box (excluded from denominator)
    sky_proxy_mask: np.ndarray        # (H, W) bool upper-hemisphere sky proxy (reported separately)
    source_cam_id: np.ndarray         # (H, W) int8 (-1 unknown, 0..5 cam, 6 ego)
    confidence_map: np.ndarray        # (H, W) float32 in [0, 1]
    metrics: dict[str, float]
    timings_ms: dict[str, float]


class PointCloudRenderer:
    """
    Pure NumPy nearest-depth Z-buffer and bounded depth-aware splat renderer for Gate C.
    - Separately outputs raw 1-pixel point support and splat-expanded coverage.
    - Enforces zero splatting across source depth discontinuities.
    - Uses identical non-ego denominator to Gate B (Ego proxy box strictly excluded).
    - Reports sky proxy separately WITHOUT silently removing sky from the Gate B denominator.
    """

    def __init__(
        self,
        intr: CameraIntrinsics,
        ego_bbox: EgoBBox,
        camera_channels: tuple[str, ...] = CAMERA_CHANNELS,
        min_target_depth_m: float = 0.5,
        max_target_depth_m: float = 85.0,
        z_visibility_tol_m: float = 0.30,
        target_discontinuity_rel: float = 0.10,
    ) -> None:
        self.intr = intr
        self.ego_bbox = ego_bbox
        self.camera_channels = camera_channels
        self.min_target_depth_m = float(min_target_depth_m)
        self.max_target_depth_m = float(max_target_depth_m)
        self.z_visibility_tol_m = float(z_visibility_tol_m)
        self.target_discontinuity_rel = float(target_discontinuity_rel)

    def render(
        self,
        bundle: PointCloudBundle,
        T_global_from_ego_target: np.ndarray,
        T_ego_from_chase: np.ndarray,
        ground_normal_ego: np.ndarray,
        ground_d_ego: float,
        max_splat_radius_px: int = 2,
    ) -> PointRenderResult:
        H, W = self.intr.height, self.intr.width
        K = self.intr.K
        t0 = time.perf_counter()

        # 1. Exact Ego proxy silhouette (identical non-ego denominator to Gate B)
        origin_ego, dirs_ego = generate_chase_camera_rays(self.intr, T_ego_from_chase)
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
        ego_mask, _, ego_normals_g = intersect_rays_aabb(origin_g, dirs_g, bmin, bmax)

        # Upper-hemisphere mask for transparent sky-proxy reporting (does NOT alter primary denominator)
        above_horizon = dirs_ego[..., 2] > 0.0

        # 2. Project 3D points from Global -> Target Chase Camera (optical-axis Z-depth)
        T_global_from_chase = T_global_from_ego_target @ T_ego_from_chase
        T_chase_from_global = invert_se3(T_global_from_chase)

        pts_g = bundle.points_global
        n_pts = int(pts_g.shape[0])

        zbuf_raw = np.full((H, W), np.inf, dtype=np.float32)
        rgb_raw = np.full((H, W, 3), UNKNOWN_COLOR_BGR, dtype=np.uint8)
        cam_raw = np.full((H, W), -1, dtype=np.int8)
        conf_raw = np.zeros((H, W), dtype=np.float32)
        sky_raw = np.zeros((H, W), dtype=bool)

        per_cam_in_chase_counts = {ch: 0 for ch in self.camera_channels}

        t_proj_done = t0
        t_splat_start = t0

        if n_pts > 0:
            R_cg = T_chase_from_global[:3, :3].astype(np.float64)
            t_cg = T_chase_from_global[:3, 3].astype(np.float64)
            pts_c = pts_g @ R_cg.T + t_cg
            z_c = pts_c[:, 2]

            ok_z = np.isfinite(z_c) & (z_c > self.min_target_depth_m) & (z_c <= self.max_target_depth_m)
            idx_z = np.nonzero(ok_z)[0]
            if idx_z.size > 0:
                pc = pts_c[idx_z]
                zc = pc[:, 2]
                u = pc[:, 0] * K[0, 0] / zc + K[0, 2]
                v = pc[:, 1] * K[1, 1] / zc + K[1, 2]
                ui = np.floor(u).astype(np.int32)
                vi = np.floor(v).astype(np.int32)
                inb = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
                idx_inb = idx_z[inb]
                ui = ui[inb]
                vi = vi[inb]
                zc_f = zc[inb].astype(np.float32)

                # Exclude pixels falling on Ego proxy mask
                not_ego = ~ego_mask[vi, ui]
                idx_inb = idx_inb[not_ego]
                ui = ui[not_ego]
                vi = vi[not_ego]
                zc_f = zc_f[not_ego]
            else:
                idx_inb = np.zeros(0, dtype=np.int64)
                ui = np.zeros(0, dtype=np.int32)
                vi = np.zeros(0, dtype=np.int32)
                zc_f = np.zeros(0, dtype=np.float32)

            t_proj_done = time.perf_counter()

            if idx_inb.size > 0:
                rgbi = bundle.rgb_bgr[idx_inb]
                cidi = bundle.source_cam_id[idx_inb]
                confi = bundle.confidence[idx_inb]
                pradi = bundle.physical_radius_m[idx_inb]
                asplat = bundle.allow_splat[idx_inb]
                skyi = bundle.is_sky_proxy[idx_inb]

                for cam_idx, ch in enumerate(self.camera_channels):
                    per_cam_in_chase_counts[ch] = int(np.count_nonzero(cidi == cam_idx))

                # 3. Deterministic nearest-depth 1-pixel Z-buffer (no repeated-index overwrites)
                flat_idx = vi * W + ui
                orig_idx = np.arange(flat_idx.size, dtype=np.int64)
                # Primary key: flat_idx asc, Secondary: zc_f asc (nearest first), Tertiary: orig_idx asc
                lex_order = np.lexsort((orig_idx, zc_f, flat_idx))
                f_sorted = flat_idx[lex_order]
                # Keep strictly the first (nearest) entry for each unique target pixel
                first_mask = np.empty(f_sorted.size, dtype=bool)
                first_mask[0] = True
                if f_sorted.size > 1:
                    first_mask[1:] = f_sorted[1:] != f_sorted[:-1]
                winners = lex_order[first_mask]
                win_flat = flat_idx[winners]

                zbuf_flat = zbuf_raw.ravel()
                rgb_flat = rgb_raw.reshape(-1, 3)
                cam_flat = cam_raw.ravel()
                conf_flat = conf_raw.ravel()
                sky_flat = sky_raw.ravel()

                zbuf_flat[win_flat] = zc_f[winners]
                rgb_flat[win_flat] = rgbi[winners]
                cam_flat[win_flat] = cidi[winners]
                conf_flat[win_flat] = confi[winners]
                sky_flat[win_flat] = skyi[winners]

                t_splat_start = time.perf_counter()

                # 4. Bounded depth-aware splatting (only visible foreground points, never across discontinuities)
                zbuf_splat = zbuf_raw.copy()
                rgb_splat = rgb_raw.copy()
                cam_splat = cam_raw.copy()
                conf_splat = conf_raw.copy()
                sky_splat = sky_raw.copy()

                max_r = int(np.clip(max_splat_radius_px, 0, 3))
                if max_r > 0:
                    # Only points close to the raw Z-buffer front surface may splat
                    vis_front = asplat & (zc_f <= (zbuf_flat[flat_idx] + float(self.z_visibility_tol_m)))
                    if np.any(vis_front):
                        u_v = ui[vis_front]
                        v_v = vi[vis_front]
                        z_v = zc_f[vis_front]
                        c_v = rgbi[vis_front]
                        id_v = cidi[vis_front]
                        cf_v = confi[vis_front]
                        pr_v = pradi[vis_front]
                        sk_v = skyi[vis_front]

                        # Depth-aware target pixel radius from physical footprint radius & chase focal length
                        r_px_f = (pr_v * float(K[0, 0])) / np.maximum(z_v, 0.5)
                        r_int = np.clip(np.rint(r_px_f).astype(np.int32), 0, max_r)
                        has_splat = r_int >= 1

                        if np.any(has_splat):
                            u_v = u_v[has_splat]
                            v_v = v_v[has_splat]
                            z_v = z_v[has_splat]
                            c_v = c_v[has_splat]
                            id_v = id_v[has_splat]
                            cf_v = cf_v[has_splat]
                            r_int = r_int[has_splat]
                            sk_v = sk_v[has_splat]

                            # Far-to-near sort ensures nearest splat wins on any collision
                            ord_v = np.argsort(-z_v, kind="quicksort")
                            u_v, v_v, z_v = u_v[ord_v], v_v[ord_v], z_v[ord_v]
                            c_v, id_v, cf_v = c_v[ord_v], id_v[ord_v], cf_v[ord_v]
                            r_int, sk_v = r_int[ord_v], sk_v[ord_v]

                            ring_specs = [(1, _OFFSETS_R1), (2, _OFFSETS_R2), (3, _OFFSETS_R3)]
                            for r_level, offsets in ring_specs:
                                if r_level > max_r:
                                    break
                                sel = r_int >= r_level
                                if not np.any(sel):
                                    continue
                                ur, vr, zr = u_v[sel], v_v[sel], z_v[sel]
                                cr, idr, cfr, skr = c_v[sel], id_v[sel], cf_v[sel], sk_v[sel]
                                # Slightly lower confidence on splatted neighbors than direct raw hits
                                cfr_splat = cfr * np.float32(0.85 if r_level == 1 else 0.70)

                                for dy, dx in offsets:
                                    ny = vr + dy
                                    nx = ur + dx
                                    ok = (ny >= 0) & (ny < H) & (nx >= 0) & (nx < W)
                                    if not np.any(ok):
                                        continue
                                    ny, nx = ny[ok], nx[ok]
                                    zc_cand = zr[ok]

                                    # Never overwrite Ego pixels; enforce nearest-depth Z-buffer;
                                    # guard against overwriting a much closer raw surface.
                                    cur_z = zbuf_splat[ny, nx]
                                    not_ego_n = ~ego_mask[ny, nx]
                                    # Allow filling empty pixel OR replacing a farther surface
                                    # (do not overwrite an existing pixel with a farther splat)
                                    better = not_ego_n & (zc_cand < cur_z)
                                    if not np.any(better):
                                        continue
                                    ny_b = ny[better]
                                    nx_b = nx[better]
                                    zc_b = zc_cand[better]
                                    pix_b = ny_b * W + nx_b
                                    ord_b = np.lexsort((np.arange(pix_b.size, dtype=np.int64), zc_b, pix_b))
                                    p_sorted = pix_b[ord_b]
                                    uniq_m = np.empty(p_sorted.size, dtype=bool)
                                    uniq_m[0] = True
                                    if p_sorted.size > 1:
                                        uniq_m[1:] = p_sorted[1:] != p_sorted[:-1]
                                    win_b = ord_b[uniq_m]
                                    ny_w, nx_w = ny_b[win_b], nx_b[win_b]
                                    zbuf_splat[ny_w, nx_w] = zc_b[win_b]
                                    rgb_splat[ny_w, nx_w] = cr[ok][better][win_b]
                                    cam_splat[ny_w, nx_w] = idr[ok][better][win_b]
                                    conf_splat[ny_w, nx_w] = cfr_splat[ok][better][win_b]
                                    sky_splat[ny_w, nx_w] = skr[ok][better][win_b]
            else:
                zbuf_splat = zbuf_raw.copy()
                rgb_splat = rgb_raw.copy()
                cam_splat = cam_raw.copy()
                conf_splat = conf_raw.copy()
                sky_splat = sky_raw.copy()
                t_splat_start = t_proj_done
        else:
            zbuf_splat = zbuf_raw.copy()
            rgb_splat = rgb_raw.copy()
            cam_splat = cam_raw.copy()
            conf_splat = conf_raw.copy()
            sky_splat = sky_raw.copy()
            t_proj_done = time.perf_counter()
            t_splat_start = t_proj_done

        # 5. Shade Ego proxy box consistently with Gate B (excluded from valid coverage)
        if np.any(ego_mask):
            light_dir = np.array([-0.4, 0.3, 0.86], dtype=np.float64)
            light_dir /= np.linalg.norm(light_dir)
            shade = np.clip(0.35 + 0.55 * np.maximum(ego_normals_g[ego_mask] @ light_dir, 0.0), 0.25, 0.95)
            ego_bgr = np.stack([shade * 150.0, shade * 145.0, shade * 140.0], axis=-1).astype(np.uint8)
            rgb_raw[ego_mask] = ego_bgr
            rgb_splat[ego_mask] = ego_bgr
            cam_splat[ego_mask] = np.int8(len(self.camera_channels))
            zbuf_raw[ego_mask] = np.inf
            zbuf_splat[ego_mask] = np.inf
            conf_splat[ego_mask] = 0.0
            sky_splat[ego_mask] = False

        t_end = time.perf_counter()

        raw_point_mask = np.isfinite(zbuf_raw) & (~ego_mask)
        splat_coverage_mask = np.isfinite(zbuf_splat) & (~ego_mask)
        unknown_mask = (~ego_mask) & (~splat_coverage_mask)

        # Sky proxy mask on target view: either explicitly tagged far sky points OR empty pixels above horizon
        sky_proxy_observed = splat_coverage_mask & sky_splat
        sky_proxy_unobserved_above_horizon = unknown_mask & above_horizon
        sky_proxy_mask = sky_proxy_observed | sky_proxy_unobserved_above_horizon

        # Convert inf -> NaN for clean metric depth array export
        depth_out = np.where(splat_coverage_mask, zbuf_splat, np.nan).astype(np.float32)
        raw_depth_out = np.where(raw_point_mask, zbuf_raw, np.nan).astype(np.float32)

        # Metrics using IDENTICAL non-ego denominator to Gate B
        total_px = float(H * W)
        non_ego_mask = ~ego_mask
        non_ego_px = max(float(np.count_nonzero(non_ego_mask)), 1.0)

        raw_ratio = float(np.count_nonzero(raw_point_mask)) / non_ego_px
        splat_ratio = float(np.count_nonzero(splat_coverage_mask)) / non_ego_px
        unk_ratio = float(np.count_nonzero(unknown_mask)) / non_ego_px
        sky_obs_ratio = float(np.count_nonzero(sky_proxy_observed)) / non_ego_px
        sky_unk_above_h_ratio = float(np.count_nonzero(sky_proxy_unobserved_above_horizon)) / non_ego_px

        non_sky_non_ego = non_ego_mask & (~sky_proxy_mask)
        non_sky_denom = max(float(np.count_nonzero(non_sky_non_ego)), 1.0)
        non_sky_splat_ratio = float(np.count_nonzero(splat_coverage_mask & non_sky_non_ego)) / non_sky_denom
        non_sky_raw_ratio = float(np.count_nonzero(raw_point_mask & non_sky_non_ego)) / non_sky_denom

        # Auxiliary: fraction of below-horizon non-ego pixels covered (road + lower vehicles/structures)
        below_horizon_non_ego = non_ego_mask & (~above_horizon)
        bh_denom = max(float(np.count_nonzero(below_horizon_non_ego)), 1.0)
        below_horizon_splat_ratio = float(np.count_nonzero(splat_coverage_mask & below_horizon_non_ego)) / bh_denom
        below_horizon_raw_ratio = float(np.count_nonzero(raw_point_mask & below_horizon_non_ego)) / bh_denom

        metrics: dict[str, float] = {
            "ego_pixel_ratio": float(np.count_nonzero(ego_mask)) / total_px,
            "raw_point_support_ratio_non_ego": raw_ratio,
            "splat_coverage_ratio_non_ego": splat_ratio,
            "splat_expansion_delta_non_ego": splat_ratio - raw_ratio,
            "unknown_ratio_non_ego": unk_ratio,
            "sky_proxy_observed_ratio_non_ego": sky_obs_ratio,
            "sky_proxy_unknown_above_horizon_ratio_non_ego": sky_unk_above_h_ratio,
            "non_sky_proxy_splat_coverage_ratio": non_sky_splat_ratio,
            "non_sky_proxy_raw_support_ratio": non_sky_raw_ratio,
            "below_horizon_splat_coverage_ratio": below_horizon_splat_ratio,
            "below_horizon_raw_support_ratio": below_horizon_raw_ratio,
            "mean_confidence": float(np.mean(conf_splat[splat_coverage_mask])) if np.any(splat_coverage_mask) else 0.0,
            "ego_self_points_excluded": float(bundle.ego_self_points_excluded),
            "points_projected_in_chase_view": float(sum(per_cam_in_chase_counts.values())),
        }
        for cam_idx, ch in enumerate(self.camera_channels):
            metrics[f"share_{ch}"] = float(np.count_nonzero((cam_splat == cam_idx) & splat_coverage_mask)) / non_ego_px
            metrics[f"in_view_pts_{ch}"] = float(per_cam_in_chase_counts[ch])

        proj_ms = (t_proj_done - t0) * 1000.0
        zbuf_ms = (t_splat_start - t_proj_done) * 1000.0
        splat_ms = (t_end - t_splat_start) * 1000.0
        timings_ms = {
            "projection_ms": proj_ms,
            "raw_zbuffer_ms": zbuf_ms,
            "splat_ms": splat_ms,
            "render_total_ms": proj_ms + zbuf_ms + splat_ms,
        }

        return PointRenderResult(
            variant=bundle.variant,
            rgb_bgr=rgb_splat,
            raw_rgb_bgr=rgb_raw,
            depth_z_m=depth_out,
            raw_depth_z_m=raw_depth_out,
            raw_point_mask=raw_point_mask,
            splat_coverage_mask=splat_coverage_mask,
            unknown_mask=unknown_mask,
            ego_mask=ego_mask,
            sky_proxy_mask=sky_proxy_mask,
            source_cam_id=cam_splat,
            confidence_map=conf_splat,
            metrics=metrics,
            timings_ms=timings_ms,
        )


def colorize_depth_map(
    depth_z_m: np.ndarray,
    ego_mask: np.ndarray,
    min_depth_m: float = 1.0,
    max_depth_m: float = 60.0,
) -> np.ndarray:
    valid = np.isfinite(depth_z_m) & (~ego_mask)
    norm = np.clip((np.where(valid, depth_z_m, max_depth_m) - min_depth_m) / max(max_depth_m - min_depth_m, 1e-3), 0.0, 1.0)
    u8 = ((1.0 - norm) * 255.0).round().astype(np.uint8)
    vis = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
    vis[~valid] = UNKNOWN_COLOR_BGR
    vis[ego_mask] = EGO_COLOR_BGR
    return vis


def colorize_point_support_vs_splat(res: PointRenderResult) -> np.ndarray:
    """
    Visualize raw 1-pixel point support vs. splat-expanded fill vs. unknown:
      - Bright green : Raw 1-pixel point hit
      - Cyan/amber   : Filled ONLY by bounded splat expansion
      - Gray         : Ego proxy (excluded)
      - Dark black   : Unknown
    """
    H, W = res.ego_mask.shape
    vis = np.full((H, W, 3), UNKNOWN_COLOR_BGR, dtype=np.uint8)
    splat_only = res.splat_coverage_mask & (~res.raw_point_mask)
    vis[splat_only] = (40, 185, 245)
    vis[res.raw_point_mask] = (65, 210, 75)
    vis[res.ego_mask] = EGO_COLOR_BGR
    return vis


def colorize_confidence_map(res: PointRenderResult) -> np.ndarray:
    u8 = (np.clip(res.confidence_map, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    vis = cv2.applyColorMap(u8, cv2.COLORMAP_VIRIDIS)
    vis[~res.splat_coverage_mask] = UNKNOWN_COLOR_BGR
    vis[res.ego_mask] = EGO_COLOR_BGR
    return vis


def colorize_discontinuity_grid(
    disc_by_cam: dict[str, dict[str, object]],
    grid_order: tuple[str, ...] = (
        "CAM_FRONT_LEFT",
        "CAM_FRONT",
        "CAM_FRONT_RIGHT",
        "CAM_BACK_LEFT",
        "CAM_BACK",
        "CAM_BACK_RIGHT",
    ),
) -> np.ndarray:
    """2x3 diagnostic montage of source-camera depth discontinuities (no-splat & dropped edges)."""
    tile_w, tile_h = 420, 236
    tiles: list[np.ndarray] = []
    for ch in grid_order:
        info = disc_by_cam.get(ch, {})
        if not info.get("available", False):
            tiles.append(_stamp_label(np.zeros((tile_h, tile_w, 3), dtype=np.uint8), f"{ch}: N/A"))
            continue
        rel_jump = info["rel_jump_map"]
        no_splat = info["no_splat_mask"]
        drop = info["drop_mask"]
        assert isinstance(rel_jump, np.ndarray) and isinstance(no_splat, np.ndarray) and isinstance(drop, np.ndarray)

        u8 = (np.clip(rel_jump / 0.20, 0.0, 1.0) * 255.0).round().astype(np.uint8)
        vis = cv2.applyColorMap(u8, cv2.COLORMAP_MAGMA)
        vis[no_splat] = (0, 220, 255)   # yellow: no-splat boundary
        vis[drop] = (40, 40, 255)       # red: dropped flying-pixel discontinuity
        tile = cv2.resize(vis, (tile_w, tile_h), interpolation=cv2.INTER_NEAREST)
        lbl = (
            f"{ch.replace('CAM_', '')} | no-splat={100.0 * float(info['no_splat_discontinuity_ratio']):.1f}% "
            f"| drop={100.0 * float(info['dropped_discontinuity_ratio']):.1f}%"
        )
        tiles.append(_stamp_label(tile, lbl))
    return np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])


def build_gate_c_comparison_grid(
    res_b1: RenderResult,
    res_c1: PointRenderResult,
    res_c2a: PointRenderResult,
    res_c2b: PointRenderResult,
    frame_idx: int,
    height_m: float,
) -> np.ndarray:
    """
    2x4 comparison grid:
      Row 1 (RGB):  B1 (Ground+Bowl) | C1 (Sparse LiDAR+RGB) | C2a (Metric Depth Raw) | C2b (LiDAR-Aligned, Privileged)
      Row 2 (Diag): B1 Region Map    | C1 Raw vs Splat       | C2a Metric Depth       | C2b Metric Depth
    """
    tile_w, tile_h = 512, 288

    def _tile(img: np.ndarray, title: str) -> np.ndarray:
        return _stamp_label(cv2.resize(img, (tile_w, tile_h), interpolation=cv2.INTER_AREA), title)

    mb1 = res_b1.metrics
    mc1 = res_c1.metrics
    mc2a = res_c2a.metrics
    mc2b = res_c2b.metrics

    row1 = [
        _tile(
            res_b1.rgb_bgr,
            f"KF{frame_idx:03d} h={height_m:.1f}m | B1 Bowl (Tex {100*mb1['texture_available_ratio_non_ego']:.1f}%, Bowl {100*mb1['assumed_bowl_textured_ratio_non_ego']:.1f}%)",
        ),
        _tile(
            res_c1.rgb_bgr,
            f"C1 Sparse LiDAR (Raw {100*mc1['raw_point_support_ratio_non_ego']:.1f}%, Splat {100*mc1['splat_coverage_ratio_non_ego']:.1f}%)",
        ),
        _tile(
            res_c2a.rgb_bgr,
            f"C2a Metric Raw (Raw {100*mc2a['raw_point_support_ratio_non_ego']:.1f}%, Splat {100*mc2a['splat_coverage_ratio_non_ego']:.1f}%)",
        ),
        _tile(
            res_c2b.rgb_bgr,
            f"C2b LiDAR-Aligned [Priv] (Raw {100*mc2b['raw_point_support_ratio_non_ego']:.1f}%, Splat {100*mc2b['splat_coverage_ratio_non_ego']:.1f}%)",
        ),
    ]
    row2 = [
        _tile(colorize_source_cam_id(res_c2b.source_cam_id), "C2b Source-Camera ID Map"),
        _tile(colorize_point_support_vs_splat(res_c1), "C1 Raw (Green) vs Splat (Cyan)"),
        _tile(colorize_depth_map(res_c2a.depth_z_m, res_c2a.ego_mask), "C2a Optical Z-Depth (1-60m)"),
        _tile(colorize_depth_map(res_c2b.depth_z_m, res_c2b.ego_mask), "C2b Optical Z-Depth (1-60m)"),
    ]
    return np.vstack([np.hstack(row1), np.hstack(row2)])


def build_gate_c_height_grid(
    results_by_height: dict[float, tuple[RenderResult, PointRenderResult, PointRenderResult, PointRenderResult]],
    frame_idx: int,
) -> np.ndarray:
    """3-row x 4-col grid across heights (2.2m, 2.6m, 3.2m) comparing B1 | C1 | C2a | C2b."""
    tile_w, tile_h = 448, 252
    rows = []
    for h in sorted(results_by_height.keys()):
        b1, c1, c2a, c2b = results_by_height[h]
        t_b1 = _stamp_label(
            cv2.resize(b1.rgb_bgr, (tile_w, tile_h), interpolation=cv2.INTER_AREA),
            f"KF{frame_idx:03d} h={h:.1f}m | B1 (Tex={100*b1.metrics['texture_available_ratio_non_ego']:.1f}%)",
        )
        t_c1 = _stamp_label(
            cv2.resize(c1.rgb_bgr, (tile_w, tile_h), interpolation=cv2.INTER_AREA),
            f"C1 LiDAR (Raw={100*c1.metrics['raw_point_support_ratio_non_ego']:.1f}%, Spl={100*c1.metrics['splat_coverage_ratio_non_ego']:.1f}%)",
        )
        t_c2a = _stamp_label(
            cv2.resize(c2a.rgb_bgr, (tile_w, tile_h), interpolation=cv2.INTER_AREA),
            f"C2a Raw (Raw={100*c2a.metrics['raw_point_support_ratio_non_ego']:.1f}%, Spl={100*c2a.metrics['splat_coverage_ratio_non_ego']:.1f}%)",
        )
        t_c2b = _stamp_label(
            cv2.resize(c2b.rgb_bgr, (tile_w, tile_h), interpolation=cv2.INTER_AREA),
            f"C2b Aligned [Priv] (Raw={100*c2b.metrics['raw_point_support_ratio_non_ego']:.1f}%, Spl={100*c2b.metrics['splat_coverage_ratio_non_ego']:.1f}%)",
        )
        rows.append(np.hstack([t_b1, t_c1, t_c2a, t_c2b]))
    return np.vstack(rows)


def save_point_render_maps(
    res: PointRenderResult,
    out_dir: Path,
    frame_idx: int,
    save_depth_npy: bool = True,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / f"kf_{frame_idx:03d}_rgb.png"), res.rgb_bgr)
    cv2.imwrite(str(out_dir / f"kf_{frame_idx:03d}_raw_rgb.png"), res.raw_rgb_bgr)
    cv2.imwrite(
        str(out_dir / f"kf_{frame_idx:03d}_depth_vis.png"),
        colorize_depth_map(res.depth_z_m, res.ego_mask),
    )
    cv2.imwrite(
        str(out_dir / f"kf_{frame_idx:03d}_raw_point_mask.png"),
        colorize_binary_mask(res.raw_point_mask, res.ego_mask, (75, 220, 75)),
    )
    cv2.imwrite(
        str(out_dir / f"kf_{frame_idx:03d}_splat_coverage_mask.png"),
        colorize_binary_mask(res.splat_coverage_mask, res.ego_mask, (240, 240, 240)),
    )
    cv2.imwrite(
        str(out_dir / f"kf_{frame_idx:03d}_raw_vs_splat.png"),
        colorize_point_support_vs_splat(res),
    )
    cv2.imwrite(
        str(out_dir / f"kf_{frame_idx:03d}_unknown_mask.png"),
        colorize_binary_mask(res.unknown_mask, res.ego_mask, (50, 60, 235)),
    )
    cv2.imwrite(
        str(out_dir / f"kf_{frame_idx:03d}_source_cam_id.png"),
        colorize_source_cam_id(res.source_cam_id),
    )
    cv2.imwrite(
        str(out_dir / f"kf_{frame_idx:03d}_confidence.png"),
        colorize_confidence_map(res),
    )
    if save_depth_npy:
        np.save(out_dir / f"kf_{frame_idx:03d}_depth_z_m.npy", res.depth_z_m)