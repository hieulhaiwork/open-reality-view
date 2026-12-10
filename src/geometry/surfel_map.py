from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from src.datasets.nuscenes_loader import CAMERA_CHANNELS, SensorSampleData
from src.geometry.depth import compute_depth_error_metrics, scale_intrinsics, source_view_lidar_occlusion_filter
from src.geometry.reprojection import PointCloudBundle
from src.geometry.transforms import invert_se3, transform_points
from src.geometry.virtual_camera import CameraIntrinsics
from src.rendering.bowl_renderer import EGO_COLOR_BGR, UNKNOWN_COLOR_BGR
from src.rendering.point_renderer import PointRenderResult


@dataclass(frozen=True)
class SurfelCacheConfig:
    voxel_size_m: float = 0.12
    spatial_radius_m: float = 45.0
    max_points: int = 350_000
    max_age_frames: int = 20
    max_age_s: float = 12.0
    max_static_insert_depth_m: float = 45.0
    sky_exclude_depth_m: float = 60.0
    insert_stride_px: int = 2
    freespace_reject_abs_m: float = 0.75
    freespace_reject_rel: float = 0.12
    freespace_max_curr_depth_m: float = 55.0
    target_conflict_abs_m: float = 0.50
    target_conflict_rel: float = 0.15
    static_consistency_rel: float = 0.10

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SurfelCacheConfig:
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


def quantize_voxel_keys(
    points_global: np.ndarray,
    origin_global: np.ndarray,
    voxel_size_m: float,
) -> np.ndarray:
    """
    Deterministic int64 bit-packed voxel hash centered on `origin_global`.
    21 bits per axis -> supports +/- 1,048,575 voxels (~125 km at 0.12m) without overflow.
    """
    if points_global.shape[0] == 0:
        return np.zeros(0, dtype=np.int64)
    rel = (points_global - origin_global[None, :]) / float(voxel_size_m)
    q = np.floor(rel).astype(np.int64)
    off = np.int64(1 << 20)
    max_v = np.int64((1 << 21) - 1)
    qx = np.clip(q[:, 0] + off, 0, max_v)
    qy = np.clip(q[:, 1] + off, 0, max_v)
    qz = np.clip(q[:, 2] + off, 0, max_v)
    return (qx << np.int64(42)) | (qy << np.int64(21)) | qz


class LocalSurfelCache:
    """
    Minimal bounded, strictly causal local voxel/surfel cache in Global coordinates.
    - Stores: position, RGB, confidence, timestamp_us, frame_idx, source_cam_id,
              physical_radius_m, allow_splat, observation_count.
    - Bounded by: spatial radius around current Ego, max age (frames & seconds), and max point count.
    - Never stores sky / infinite-depth points into finite static geometry.
    - On voxel collision, newer observations win (recency + confidence tie-break, deterministic).
    - On capacity overflow, oldest surfels are evicted first.
    """

    def __init__(self, cfg: SurfelCacheConfig, origin_global: np.ndarray | None = None) -> None:
        self.cfg = cfg
        self._origin: np.ndarray | None = (
            np.asarray(origin_global, dtype=np.float64).reshape(3) if origin_global is not None else None
        )
        self._last_inserted_frame: int = -1
        self._last_inserted_ts_us: int = -1

        self.keys = np.zeros(0, dtype=np.int64)
        self.points_global = np.zeros((0, 3), dtype=np.float64)
        self.rgb_bgr = np.zeros((0, 3), dtype=np.uint8)
        self.confidence = np.zeros(0, dtype=np.float32)
        self.timestamp_us = np.zeros(0, dtype=np.int64)
        self.frame_idx = np.zeros(0, dtype=np.int32)
        self.source_cam_id = np.zeros(0, dtype=np.int8)
        self.physical_radius_m = np.zeros(0, dtype=np.float32)
        self.orig_physical_radius_m = np.zeros(0, dtype=np.float32)
        self.allow_splat = np.zeros(0, dtype=bool)
        self.obs_count = np.zeros(0, dtype=np.int32)

    def __len__(self) -> int:
        return int(self.points_global.shape[0])

    def _slice(self, mask_or_idx: np.ndarray) -> None:
        self.keys = self.keys[mask_or_idx]
        self.points_global = self.points_global[mask_or_idx]
        self.rgb_bgr = self.rgb_bgr[mask_or_idx]
        self.confidence = self.confidence[mask_or_idx]
        self.timestamp_us = self.timestamp_us[mask_or_idx]
        self.frame_idx = self.frame_idx[mask_or_idx]
        self.source_cam_id = self.source_cam_id[mask_or_idx]
        self.physical_radius_m = self.physical_radius_m[mask_or_idx]
        self.orig_physical_radius_m = self.orig_physical_radius_m[mask_or_idx]
        self.allow_splat = self.allow_splat[mask_or_idx]
        self.obs_count = self.obs_count[mask_or_idx]

    def prune(
        self,
        ego_xyz_global: np.ndarray,
        current_frame_idx: int,
        current_timestamp_us: int,
    ) -> dict[str, int]:
        """Enforce spatial radius, observation age (frames & seconds), and point-count bounds."""
        n_before = len(self)
        if n_before == 0:
            return {"before": 0, "pruned_radius": 0, "pruned_age": 0, "pruned_cap": 0, "after": 0}

        # Causality invariant: cache must never contain future frames
        assert int(np.max(self.frame_idx)) <= int(current_frame_idx), "Causality violation in LocalSurfelCache"

        dx = self.points_global[:, 0] - float(ego_xyz_global[0])
        dy = self.points_global[:, 1] - float(ego_xyz_global[1])
        in_radius = (dx * dx + dy * dy) <= (float(self.cfg.spatial_radius_m) ** 2)

        age_frames = int(current_frame_idx) - self.frame_idx
        age_s = (int(current_timestamp_us) - self.timestamp_us) / 1e6
        in_age = (age_frames <= int(self.cfg.max_age_frames)) & (age_s <= float(self.cfg.max_age_s))

        pruned_radius = int(np.count_nonzero(~in_radius))
        pruned_age = int(np.count_nonzero(in_radius & (~in_age)))
        keep = in_radius & in_age
        self._slice(keep)

        pruned_cap = 0
        if len(self) > int(self.cfg.max_points):
            # Evict oldest surfels first, then lowest confidence
            keep_n = int(self.cfg.max_points)
            ord_keep = np.lexsort((-self.confidence, -self.frame_idx))[:keep_n]
            pruned_cap = len(self) - keep_n
            self._slice(ord_keep)

        return {
            "before": n_before,
            "pruned_radius": pruned_radius,
            "pruned_age": pruned_age,
            "pruned_cap": pruned_cap,
            "after": len(self),
        }

    def insert(
        self,
        bundle: PointCloudBundle,
        frame_idx: int,
        timestamp_us: int,
        ego_xyz_global: np.ndarray,
        exclude_mask: np.ndarray | None = None,
    ) -> dict[str, int]:
        """
        Insert non-sky finite-depth points from `frame_idx` into the local voxel cache.
        Must be called strictly in increasing causal frame order AFTER querying frame_idx.
        """
        if frame_idx < self._last_inserted_frame or timestamp_us < self._last_inserted_ts_us:
            raise ValueError(
                f"Out-of-order insert into LocalSurfelCache: frame {frame_idx} < {self._last_inserted_frame}"
            )
        self._last_inserted_frame = int(frame_idx)
        self._last_inserted_ts_us = int(timestamp_us)

        if self._origin is None:
            self._origin = np.asarray(ego_xyz_global, dtype=np.float64).reshape(3).copy()

        n_in = int(bundle.points_global.shape[0])
        if n_in == 0:
            prune_stats = self.prune(ego_xyz_global, frame_idx, timestamp_us)
            return {"inserted_candidates": 0, "unique_new_voxels": 0, **prune_stats}

        # Filter: non-sky, within local spatial radius, and not in optional oracle dynamic exclude_mask
        dx = bundle.points_global[:, 0] - float(ego_xyz_global[0])
        dy = bundle.points_global[:, 1] - float(ego_xyz_global[1])
        dist2 = dx * dx + dy * dy
        max_r = min(float(self.cfg.spatial_radius_m), float(self.cfg.max_static_insert_depth_m))
        keep = (~bundle.is_sky_proxy) & (dist2 <= (max_r * max_r))
        if exclude_mask is not None:
            keep &= ~np.asarray(exclude_mask, dtype=bool)

        if not np.any(keep):
            prune_stats = self.prune(ego_xyz_global, frame_idx, timestamp_us)
            return {"inserted_candidates": 0, "unique_new_voxels": 0, **prune_stats}

        pts_new = bundle.points_global[keep]
        rgb_new = bundle.rgb_bgr[keep]
        conf_new = bundle.confidence[keep]
        cid_new = bundle.source_cam_id[keep]
        orig_rad_new = bundle.physical_radius_m[keep].astype(np.float32)
        rad_new = np.maximum(orig_rad_new, np.float32(0.5 * self.cfg.voxel_size_m))
        splat_new = bundle.allow_splat[keep]

        # Intra-frame deterministic voxel deduplication (highest confidence wins)
        keys_new = quantize_voxel_keys(pts_new, self._origin, self.cfg.voxel_size_m)
        orig_i = np.arange(keys_new.size, dtype=np.int64)
        ord_new = np.lexsort((orig_i, -conf_new, keys_new))
        k_s = keys_new[ord_new]
        first_new = np.empty(k_s.size, dtype=bool)
        first_new[0] = True
        if k_s.size > 1:
            first_new[1:] = k_s[1:] != k_s[:-1]
        win_new = ord_new[first_new]

        keys_new = keys_new[win_new]
        pts_new = pts_new[win_new]
        rgb_new = rgb_new[win_new]
        conf_new = conf_new[win_new]
        cid_new = cid_new[win_new]
        rad_new = rad_new[win_new]
        orig_rad_new = orig_rad_new[win_new]
        splat_new = splat_new[win_new]
        ts_new = np.full(keys_new.size, int(timestamp_us), dtype=np.int64)
        fidx_new = np.full(keys_new.size, int(frame_idx), dtype=np.int32)
        cnt_new = np.ones(keys_new.size, dtype=np.int32)

        if len(self) == 0:
            self.keys = keys_new
            self.points_global = pts_new
            self.rgb_bgr = rgb_new
            self.confidence = conf_new
            self.timestamp_us = ts_new
            self.frame_idx = fidx_new
            self.source_cam_id = cid_new
            self.physical_radius_m = rad_new
            self.orig_physical_radius_m = orig_rad_new
            self.allow_splat = splat_new
            self.obs_count = cnt_new
        else:
            # Merge new voxels with existing cache: newer frame_idx wins on collision,
            # while incrementing observation_count for persistent static voxels.
            all_keys = np.concatenate([keys_new, self.keys])
            all_pts = np.concatenate([pts_new, self.points_global], axis=0)
            all_rgb = np.concatenate([rgb_new, self.rgb_bgr], axis=0)
            all_conf = np.concatenate([conf_new, self.confidence])
            all_ts = np.concatenate([ts_new, self.timestamp_us])
            all_fidx = np.concatenate([fidx_new, self.frame_idx])
            all_cid = np.concatenate([cid_new, self.source_cam_id])
            all_rad = np.concatenate([rad_new, self.physical_radius_m])
            all_orig_rad = np.concatenate([orig_rad_new, self.orig_physical_radius_m])
            all_splat = np.concatenate([splat_new, self.allow_splat])
            all_cnt = np.concatenate([cnt_new, self.obs_count])

            ord_m = np.lexsort((-all_conf, -all_fidx, all_keys))
            ks = all_keys[ord_m]
            first_m = np.empty(ks.size, dtype=bool)
            first_m[0] = True
            if ks.size > 1:
                first_m[1:] = ks[1:] != ks[:-1]

            # Accumulate observation count across colliding voxels
            win_pos = np.nonzero(first_m)[0]
            group_counts = np.add.reduceat(all_cnt[ord_m], win_pos)
            winners = ord_m[first_m]

            self.keys = all_keys[winners]
            self.points_global = all_pts[winners]
            self.rgb_bgr = all_rgb[winners]
            self.confidence = all_conf[winners]
            self.timestamp_us = all_ts[winners]
            self.frame_idx = all_fidx[winners]
            self.source_cam_id = all_cid[winners]
            self.physical_radius_m = all_rad[winners]
            self.orig_physical_radius_m = all_orig_rad[winners]
            self.allow_splat = all_splat[winners]
            self.obs_count = group_counts.astype(np.int32)

        prune_stats = self.prune(ego_xyz_global, frame_idx, timestamp_us)
        return {
            "inserted_candidates": int(np.count_nonzero(keep)),
            "unique_new_voxels": int(keys_new.size),
            **prune_stats,
        }

    def reject_incompatible_historical_surfels(
        self,
        current_depth_maps: dict[str, np.ndarray],
        current_cam_samples: dict[str, SensorSampleData | None],
        current_frame_idx: int,
    ) -> tuple[np.ndarray, dict[str, int]]:
        """
        Free-space visibility check against current frame's causal camera depth maps:
        If a strictly historical surfel (frame_idx < current_frame_idx) projects into any
        current camera at optical Z-depth `z_hist` significantly IN FRONT OF a valid current
        depth measurement `z_curr` (`z_hist < z_curr - tol`), that historical surfel violates
        free-space (e.g., moved dynamic vehicle / ghost) and is flagged for rejection.

        Returns (keep_mask, stats_dict). Does NOT mutate the cache directly so window ablations
        D0-1/5/10/20 stay clean and comparable.
        """
        n = len(self)
        if n == 0 or not current_depth_maps:
            return np.ones(n, dtype=bool), {"checked_surfels": n, "freespace_rejected": 0}

        assert int(np.max(self.frame_idx)) < int(current_frame_idx), (
            "reject_incompatible_historical_surfels must be called BEFORE inserting current frame."
        )

        rejected = np.zeros(n, dtype=bool)
        abs_tol = float(self.cfg.freespace_reject_abs_m)
        rel_tol = float(self.cfg.freespace_reject_rel)
        max_curr_d = float(self.cfg.freespace_max_curr_depth_m)

        for ch, dmap in current_depth_maps.items():
            cam_sd = current_cam_samples.get(ch)
            if cam_sd is None or dmap is None:
                continue
            K_orig = cam_sd.calibrated_sensor.camera_intrinsic
            assert K_orig is not None
            H_w, W_w = dmap.shape
            K_work = scale_intrinsics(K_orig, cam_sd.width, cam_sd.height, W_w, H_w)

            T_cam_from_global = invert_se3(cam_sd.T_global_from_sensor)
            pts_c = transform_points(T_cam_from_global, self.points_global)
            z_h = pts_c[:, 2]
            ok_z = (z_h > 0.5) & (z_h < max_curr_d)
            idx_z = np.nonzero(ok_z & (~rejected))[0]
            if idx_z.size == 0:
                continue

            pc = pts_c[idx_z]
            zc = pc[:, 2]
            u = pc[:, 0] * K_work[0, 0] / zc + K_work[0, 2]
            v = pc[:, 1] * K_work[1, 1] / zc + K_work[1, 2]
            ui = np.floor(u).astype(np.int32)
            vi = np.floor(v).astype(np.int32)
            inb = (ui >= 0) & (ui < W_w) & (vi >= 0) & (vi < H_w)
            if not np.any(inb):
                continue

            idx_inb = idx_z[inb]
            zc_inb = zc[inb]
            z_curr_at_px = dmap[vi[inb], ui[inb]].astype(np.float64)
            valid_curr = np.isfinite(z_curr_at_px) & (z_curr_at_px > 0.5) & (z_curr_at_px <= max_curr_d)
            if not np.any(valid_curr):
                continue

            tol = np.maximum(abs_tol, rel_tol * z_curr_at_px[valid_curr])
            is_ghost = zc_inb[valid_curr] < (z_curr_at_px[valid_curr] - tol)
            if np.any(is_ghost):
                rejected[idx_inb[valid_curr][is_ghost]] = True

        keep_mask = ~rejected
        return keep_mask, {
            "checked_surfels": n,
            "freespace_rejected": int(np.count_nonzero(rejected)),
        }

    def export_window_bundle(
        self,
        current_frame_idx: int,
        current_timestamp_us: int,
        window_frames: int,
        valid_mask: np.ndarray | None = None,
        variant_name: str = "history",
        use_voxel_radius: bool = True,
    ) -> tuple[PointCloudBundle, dict[str, float | int]]:
        """
        Export strictly historical surfels with `1 <= (current_frame_idx - frame_idx) <= window_frames`.
        """
        n = len(self)
        if n == 0 or window_frames <= 0:
            empty = PointCloudBundle(
                variant=variant_name,
                points_global=np.zeros((0, 3), dtype=np.float64),
                rgb_bgr=np.zeros((0, 3), dtype=np.uint8),
                source_cam_id=np.zeros(0, dtype=np.int8),
                confidence=np.zeros(0, dtype=np.float32),
                physical_radius_m=np.zeros(0, dtype=np.float32),
                allow_splat=np.zeros(0, dtype=bool),
                is_sky_proxy=np.zeros(0, dtype=bool),
                ego_self_points_excluded=0,
                total_raw_points_before_filter=0,
                per_cam_point_counts={ch: 0 for ch in CAMERA_CHANNELS},
                extra_stats={},
            )
            return empty, {
                "cache_total_surfels": n,
                "window_surfels_before_reject": 0,
                "window_surfels_exported": 0,
                "mean_age_frames": 0.0,
                "max_age_frames": 0,
                "mean_age_s": 0.0,
            }

        age_f = int(current_frame_idx) - self.frame_idx
        in_win = (age_f >= 1) & (age_f <= int(window_frames))
        n_before = int(np.count_nonzero(in_win))
        sel = in_win & valid_mask if valid_mask is not None else in_win
        n_exp = int(np.count_nonzero(sel))

        if n_exp > 0:
            age_f_sel = age_f[sel]
            age_s_sel = (int(current_timestamp_us) - self.timestamp_us[sel]) / 1e6
            mean_af = float(np.mean(age_f_sel))
            max_af = int(np.max(age_f_sel))
            mean_as = float(np.mean(age_s_sel))
        else:
            mean_af = mean_as = 0.0
            max_af = 0

        cid_sel = self.source_cam_id[sel]
        bundle = PointCloudBundle(
            variant=variant_name,
            points_global=self.points_global[sel],
            rgb_bgr=self.rgb_bgr[sel],
            source_cam_id=cid_sel,
            confidence=self.confidence[sel],
            physical_radius_m=(self.physical_radius_m[sel] if use_voxel_radius else self.orig_physical_radius_m[sel]),
            allow_splat=self.allow_splat[sel],
            is_sky_proxy=np.zeros(n_exp, dtype=bool),
            ego_self_points_excluded=0,
            total_raw_points_before_filter=n_before,
            per_cam_point_counts={
                ch: int(np.count_nonzero(cid_sel == i)) for i, ch in enumerate(CAMERA_CHANNELS)
            },
            extra_stats={"window_frames": int(window_frames)},
        )
        stats = {
            "cache_total_surfels": n,
            "window_surfels_before_reject": n_before,
            "window_surfels_exported": n_exp,
            "mean_age_frames": round(mean_af, 3),
            "max_age_frames": max_af,
            "mean_age_s": round(mean_as, 3),
        }
        return bundle, stats


# Provenance pixel tags for D0 visual diagnostics
PROV_UNKNOWN = 0
PROV_CURRENT_RAW = 1
PROV_CURRENT_SPLAT = 2
PROV_HISTORY_RAW = 3
PROV_HISTORY_SPLAT = 4
PROV_EGO = 5


@dataclass
class FusedRenderResult:
    variant: str
    rgb_bgr: np.ndarray               # (H, W, 3) uint8
    depth_z_m: np.ndarray             # (H, W) float32 (NaN on unknown/ego)
    raw_point_mask: np.ndarray        # (H, W) bool (current raw | historical raw)
    splat_coverage_mask: np.ndarray   # (H, W) bool (current splat | historical splat)
    current_mask: np.ndarray          # (H, W) bool pixels sourced from current frame
    history_recovered_mask: np.ndarray  # (H, W) bool pixels recovered strictly from history
    history_raw_recovered_mask: np.ndarray  # (H, W) bool pixels recovered by raw historical point
    unknown_mask: np.ndarray          # (H, W) bool
    ego_mask: np.ndarray              # (H, W) bool
    conflict_mask: np.ndarray         # (H, W) bool target-view depth conflicts (history in front of current)
    provenance_map: np.ndarray        # (H, W) uint8 (PROV_*)
    metrics: dict[str, float | int | None]
    fusion_ms: float


def fuse_current_and_history_renders(
    variant: str,
    res_curr: PointRenderResult,
    res_hist: PointRenderResult | None,
    near_field_mask: np.ndarray,
    above_horizon_mask: np.ndarray,
    eligible_near_field_holes: np.ndarray,
    cfg: SurfelCacheConfig,
    chase_lidar_gt: tuple[np.ndarray, np.ndarray] | None = None,
) -> FusedRenderResult:
    """
    Fuse current-frame render with strictly historical render using Current-Frame Priority:
      1. Current reliable observations ALWAYS take precedence (never deteriorated by history).
      2. Historical surfels fill ONLY pixels left unknown by current observations.
      3. On overlapping raw pixels, measure static surface temporal consistency and count
         target-view depth conflicts (history closer than current -> potential ghost).
      4. Optionally evaluate fused Z-depth against independent current-frame LiDAR projected
         into the chase camera, separated by current vs. historically recovered pixels.
    """
    t0 = time.perf_counter()
    H, W = res_curr.ego_mask.shape
    ego_mask = res_curr.ego_mask
    non_ego = ~ego_mask
    non_ego_px = max(float(np.count_nonzero(non_ego)), 1.0)

    rgb_out = res_curr.rgb_bgr.copy()
    depth_out = res_curr.depth_z_m.copy()
    curr_splat = res_curr.splat_coverage_mask
    curr_raw = res_curr.raw_point_mask

    prov = np.full((H, W), PROV_UNKNOWN, dtype=np.uint8)
    prov[curr_splat & (~curr_raw)] = PROV_CURRENT_SPLAT
    prov[curr_raw] = PROV_CURRENT_RAW
    prov[ego_mask] = PROV_EGO

    if res_hist is not None:
        hist_splat = res_hist.splat_coverage_mask
        hist_raw = res_hist.raw_point_mask

        # Fill ONLY empty non-ego pixels with historical observations (current-frame priority)
        hist_rec = non_ego & (~curr_splat) & hist_splat
        hist_rec_raw = hist_rec & hist_raw
        hist_rec_splat_only = hist_rec & (~hist_raw)

        rgb_out[hist_rec] = res_hist.rgb_bgr[hist_rec]
        depth_out[hist_rec] = res_hist.depth_z_m[hist_rec]
        prov[hist_rec_splat_only] = PROV_HISTORY_SPLAT
        prov[hist_rec_raw] = PROV_HISTORY_RAW

        fused_splat = curr_splat | hist_rec
        fused_raw = curr_raw | (non_ego & (~curr_splat) & hist_raw)

        # Overlap diagnostics on pixels where BOTH current raw and historical raw exist
        overlap_raw = curr_raw & hist_raw & np.isfinite(res_curr.raw_depth_z_m) & np.isfinite(res_hist.raw_depth_z_m)
        if np.any(overlap_raw):
            zc = res_curr.raw_depth_z_m[overlap_raw].astype(np.float64)
            zh = res_hist.raw_depth_z_m[overlap_raw].astype(np.float64)
            tol_c = np.maximum(float(cfg.target_conflict_abs_m), float(cfg.target_conflict_rel) * zc)
            # Conflict: history claims a surface strictly closer than current observation (potential ghost)
            conf_local = zh < (zc - tol_c)
            conflict_mask = np.zeros((H, W), dtype=bool)
            conflict_mask[overlap_raw] = conf_local

            abs_diff = np.abs(zh - zc)
            rel_diff = abs_diff / np.maximum(0.5 * (zh + zc), 0.1)
            overlap_cnt = int(zc.size)
            conflict_cnt = int(np.count_nonzero(conf_local))
            conflict_pct_of_overlap = 100.0 * float(conflict_cnt) / float(overlap_cnt)
            static_med_abs_m = float(np.median(abs_diff))
            static_abs_rel = float(np.mean(rel_diff))
            static_pct_within_10 = 100.0 * float(np.mean(rel_diff <= float(cfg.static_consistency_rel)))
        else:
            conflict_mask = np.zeros((H, W), dtype=bool)
            overlap_cnt = 0
            conflict_cnt = 0
            conflict_pct_of_overlap = 0.0
            static_med_abs_m = None
            static_abs_rel = None
            static_pct_within_10 = None
    else:
        hist_rec = np.zeros((H, W), dtype=bool)
        hist_rec_raw = np.zeros((H, W), dtype=bool)
        fused_splat = curr_splat.copy()
        fused_raw = curr_raw.copy()
        conflict_mask = np.zeros((H, W), dtype=bool)
        overlap_cnt = 0
        conflict_cnt = 0
        conflict_pct_of_overlap = 0.0
        static_med_abs_m = None
        static_abs_rel = None
        static_pct_within_10 = None

    unknown_mask = non_ego & (~fused_splat)

    # Region breakdown (near-field <=15m ground, mid/far below horizon, above-horizon/sky)
    nf_mask = near_field_mask & non_ego
    far_bh_mask = (~nf_mask) & (~above_horizon_mask) & non_ego
    sky_band_mask = above_horizon_mask & non_ego

    nf_px = max(float(np.count_nonzero(nf_mask)), 1.0)
    far_bh_px = max(float(np.count_nonzero(far_bh_mask)), 1.0)
    sky_px = max(float(np.count_nonzero(sky_band_mask)), 1.0)

    elig_cnt = int(np.count_nonzero(eligible_near_field_holes))
    elig_rec_splat = int(np.count_nonzero(eligible_near_field_holes & fused_splat))
    elig_rec_raw = int(np.count_nonzero(eligible_near_field_holes & fused_raw))

    # Independent chase-view LiDAR depth evaluation (geometric fidelity check)
    lidar_curr_m = compute_depth_error_metrics(np.array([]), np.array([]))
    lidar_hist_raw_m = compute_depth_error_metrics(np.array([]), np.array([]))
    lidar_hist_splat_m = compute_depth_error_metrics(np.array([]), np.array([]))
    lidar_all_m = compute_depth_error_metrics(np.array([]), np.array([]))

    if chase_lidar_gt is not None:
        lidar_valid_2d, lidar_z_2d = chase_lidar_gt
        ev_all = lidar_valid_2d & fused_splat & np.isfinite(depth_out)
        ev_curr = lidar_valid_2d & curr_splat & np.isfinite(depth_out)
        ev_hist_raw = lidar_valid_2d & hist_rec_raw & np.isfinite(depth_out)
        ev_hist_splat = lidar_valid_2d & hist_rec & np.isfinite(depth_out)

        if np.any(ev_all):
            lidar_all_m = compute_depth_error_metrics(depth_out[ev_all], lidar_z_2d[ev_all])
        if np.any(ev_curr):
            lidar_curr_m = compute_depth_error_metrics(depth_out[ev_curr], lidar_z_2d[ev_curr])
        if np.any(ev_hist_raw):
            lidar_hist_raw_m = compute_depth_error_metrics(depth_out[ev_hist_raw], lidar_z_2d[ev_hist_raw])
        if np.any(ev_hist_splat):
            lidar_hist_splat_m = compute_depth_error_metrics(depth_out[ev_hist_splat], lidar_z_2d[ev_hist_splat])

    fusion_ms = (time.perf_counter() - t0) * 1000.0

    metrics: dict[str, float | int | None] = {
        "ego_pixel_ratio": float(np.count_nonzero(ego_mask)) / float(H * W),
        "raw_point_support_ratio": float(np.count_nonzero(fused_raw)) / non_ego_px,
        "splat_coverage_ratio": float(np.count_nonzero(fused_splat)) / non_ego_px,
        "current_coverage_ratio": float(np.count_nonzero(curr_splat)) / non_ego_px,
        "historical_recovered_splat_ratio": float(np.count_nonzero(hist_rec)) / non_ego_px,
        "historical_recovered_raw_ratio": float(np.count_nonzero(hist_rec_raw)) / non_ego_px,
        "unknown_ratio": float(np.count_nonzero(unknown_mask)) / non_ego_px,
        # Per-region coverage
        "near_field_splat_ratio": float(np.count_nonzero(fused_splat & nf_mask)) / nf_px,
        "near_field_raw_ratio": float(np.count_nonzero(fused_raw & nf_mask)) / nf_px,
        "near_field_hist_recovered_ratio": float(np.count_nonzero(hist_rec & nf_mask)) / nf_px,
        "far_below_horizon_splat_ratio": float(np.count_nonzero(fused_splat & far_bh_mask)) / far_bh_px,
        "above_horizon_sky_band_splat_ratio": float(np.count_nonzero(fused_splat & sky_band_mask)) / sky_px,
        # Eligible previously observed near-field holes
        "near_field_eligible_holes_px": elig_cnt,
        "near_field_eligible_recovered_splat_ratio": (float(elig_rec_splat) / float(elig_cnt)) if elig_cnt > 0 else None,
        "near_field_eligible_recovered_raw_ratio": (float(elig_rec_raw) / float(elig_cnt)) if elig_cnt > 0 else None,
        # Depth conflict / ghosting & static temporal consistency
        "overlap_raw_pixels": overlap_cnt,
        "target_conflict_pixels": conflict_cnt,
        "target_conflict_pct_of_overlap": round(conflict_pct_of_overlap, 3),
        "static_med_abs_diff_m": round(static_med_abs_m, 4) if static_med_abs_m is not None else None,
        "static_abs_rel_diff": round(static_abs_rel, 5) if static_abs_rel is not None else None,
        "static_pct_within_10pct": round(static_pct_within_10, 2) if static_pct_within_10 is not None else None,
        # Independent chase-view LiDAR depth fidelity
        "chase_lidar_all_n": lidar_all_m["count"],
        "chase_lidar_all_abs_rel": lidar_all_m["abs_rel"],
        "chase_lidar_all_mae_m": lidar_all_m["mae_m"],
        "chase_lidar_curr_n": lidar_curr_m["count"],
        "chase_lidar_curr_abs_rel": lidar_curr_m["abs_rel"],
        "chase_lidar_hist_raw_n": lidar_hist_raw_m["count"],
        "chase_lidar_hist_raw_abs_rel": lidar_hist_raw_m["abs_rel"],
        "chase_lidar_hist_raw_mae_m": lidar_hist_raw_m["mae_m"],
        "chase_lidar_hist_splat_n": lidar_hist_splat_m["count"],
        "chase_lidar_hist_splat_abs_rel": lidar_hist_splat_m["abs_rel"],
        "chase_lidar_hist_splat_mae_m": lidar_hist_splat_m["mae_m"],
    }

    return FusedRenderResult(
        variant=variant,
        rgb_bgr=rgb_out,
        depth_z_m=depth_out,
        raw_point_mask=fused_raw,
        splat_coverage_mask=fused_splat,
        current_mask=curr_splat,
        history_recovered_mask=hist_rec,
        history_raw_recovered_mask=hist_rec_raw,
        unknown_mask=unknown_mask,
        ego_mask=ego_mask,
        conflict_mask=conflict_mask,
        provenance_map=prov,
        metrics=metrics,
        fusion_ms=fusion_ms,
    )


def project_lidar_gt_to_chase_camera(
    points_lidar_global: np.ndarray,
    T_global_from_chase: np.ndarray,
    intr: CameraIntrinsics,
    ego_mask: np.ndarray,
    min_depth_m: float = 1.5,
    max_depth_m: float = 70.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Project current-frame LiDAR points into target chase camera with occlusion filtering
    to provide independent sparse ground-truth optical Z-depth on target pixels.
    """
    H, W = intr.height, intr.width
    valid_2d = np.zeros((H, W), dtype=bool)
    z_2d = np.full((H, W), np.nan, dtype=np.float32)
    if points_lidar_global.shape[0] == 0:
        return valid_2d, z_2d

    T_chase_from_global = invert_se3(T_global_from_chase)
    pts_c = transform_points(T_chase_from_global, points_lidar_global)
    z_c = pts_c[:, 2]
    ok_z = np.isfinite(z_c) & (z_c >= float(min_depth_m)) & (z_c <= float(max_depth_m))
    if not np.any(ok_z):
        return valid_2d, z_2d

    pc = pts_c[ok_z]
    zc = pc[:, 2]
    u = pc[:, 0] * intr.fx / zc + intr.cx
    v = pc[:, 1] * intr.fy / zc + intr.cy
    ui = np.floor(u).astype(np.int32)
    vi = np.floor(v).astype(np.int32)
    inb = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    if not np.any(inb):
        return valid_2d, z_2d

    ui, vi, zc = ui[inb], vi[inb], zc[inb]
    not_ego = ~ego_mask[vi, ui]
    ui, vi, zc = ui[not_ego], vi[not_ego], zc[not_ego]
    if zc.size == 0:
        return valid_2d, z_2d

    vis = source_view_lidar_occlusion_filter(
        uv=np.column_stack([ui.astype(np.float64), vi.astype(np.float64)]),
        z_cam=zc,
        width=W,
        height=H,
        cell_px=8,
        abs_margin_m=1.0,
        rel_margin=0.15,
    )
    ui, vi, zc = ui[vis], vi[vis], zc[vis]
    if zc.size == 0:
        return valid_2d, z_2d

    # Deterministic nearest-depth assignment per pixel
    flat = vi * W + ui
    order = np.lexsort((zc, flat))
    f_s = flat[order]
    first = np.empty(f_s.size, dtype=bool)
    first[0] = True
    if f_s.size > 1:
        first[1:] = f_s[1:] != f_s[:-1]
    win = order[first]
    valid_2d[vi[win], ui[win]] = True
    z_2d[vi[win], ui[win]] = zc[win].astype(np.float32)
    return valid_2d, z_2d


def colorize_provenance_map(prov: np.ndarray, conflict_mask: np.ndarray | None = None) -> np.ndarray:
    """
    Visualize D0 pixel provenance:
      - Bright green : Current frame raw 1-px hit
      - Soft green   : Current frame splat
      - Bright amber : Historical raw 1-px recovered
      - Soft orange  : Historical splat recovered
      - Magenta      : Target depth conflict (history in front of current, blocked)
      - Gray         : Ego proxy (excluded)
      - Dark black   : Unknown
    """
    H, W = prov.shape
    vis = np.full((H, W, 3), UNKNOWN_COLOR_BGR, dtype=np.uint8)
    vis[prov == PROV_CURRENT_SPLAT] = (50, 140, 60)
    vis[prov == PROV_CURRENT_RAW] = (75, 225, 85)
    vis[prov == PROV_HISTORY_SPLAT] = (30, 125, 195)
    vis[prov == PROV_HISTORY_RAW] = (45, 200, 255)
    vis[prov == PROV_EGO] = EGO_COLOR_BGR
    if conflict_mask is not None and np.any(conflict_mask):
        vis[conflict_mask] = (230, 40, 230)
    return vis