from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from src.datasets.nuscenes_loader import (
    AUDIT_CHANNELS,
    CAMERA_CHANNELS,
    LIDAR_CHANNEL,
    NuScenesRawLoader,
    SensorSampleData,
)
from src.experiments.gate_c5_depth_benchmark import DynamicBoxLabeler
from src.geometry.ground_plane import CausalGroundPlaneTracker, estimate_local_ground_plane
from src.geometry.projection import (
    REGION_GROUND_SUPPORTED,
    EgoBBox,
    generate_chase_camera_rays,
    intersect_rays_flat_ground,
)
from src.geometry.reprojection import (
    PointCloudBundle,
    associate_lidar_with_rgb,
    unproject_dense_depth_to_global,
)
from src.geometry.surfel_map import (
    FusedRenderResult,
    LocalSurfelCache,
    SurfelCacheConfig,
    colorize_provenance_map,
    fuse_current_and_history_renders,
    project_lidar_gt_to_chase_camera,
)
from src.geometry.transforms import invert_se3, transform_points
from src.geometry.virtual_camera import build_chase_camera_ego_pose, build_intrinsics_from_hfov
from src.models.unidepth import UniDepthV2Estimator
from src.rendering.bowl_renderer import _stamp_label
from src.rendering.point_renderer import PointCloudRenderer, colorize_depth_map


def _compute_eligible_near_field_holes(
    hole_ground_pts_global: np.ndarray,
    past_cam_records: list[dict[str, SensorSampleData | None]],
    min_depth_m: float,
    max_depth_m: float,
) -> np.ndarray:
    """
    Geometrically non-circular definition of 'eligible previously observed near-field holes':
    Given 3D ground points (M, 3) corresponding to D0-0 near-field holes at current frame t,
    return bool mask (M,) True iff the 3D point fell inside the frustum (in-bounds & valid depth)
    of at least one causal camera in `past_cam_records` (frames [t-K, t-1]).
    """
    m = int(hole_ground_pts_global.shape[0])
    if m == 0 or not past_cam_records:
        return np.zeros(m, dtype=bool)

    seen = np.zeros(m, dtype=bool)
    for cam_map in past_cam_records:
        rem_idx = np.nonzero(~seen)[0]
        if rem_idx.size == 0:
            break
        pts_rem = hole_ground_pts_global[rem_idx]
        for sd in cam_map.values():
            if sd is None:
                continue
            K = sd.calibrated_sensor.camera_intrinsic
            assert K is not None
            T_c_g = invert_se3(sd.T_global_from_sensor)
            pc = transform_points(T_c_g, pts_rem)
            zc = pc[:, 2]
            ok_z = (zc >= float(min_depth_m)) & (zc <= float(max_depth_m))
            if not np.any(ok_z):
                continue
            u = pc[ok_z, 0] * K[0, 0] / zc[ok_z] + K[0, 2]
            v = pc[ok_z, 1] * K[1, 1] / zc[ok_z] + K[1, 2]
            inb = (u >= 0.0) & (u <= sd.width - 1.0) & (v >= 0.0) & (v <= sd.height - 1.0)
            if np.any(inb):
                seen[rem_idx[np.nonzero(ok_z)[0][inb]]] = True
    return seen


def _build_d0_progression_grid(
    scene_name: str,
    frame_idx: int,
    track_label: str,
    fused_by_k: dict[int, FusedRenderResult],
    windows: list[int],
) -> np.ndarray:
    """2-row x len(windows)-col progression grid: Row 1 RGB, Row 2 Provenance (Current vs History vs Conflict)."""
    tw, th = 420, 236
    row1, row2 = [], []
    for k in windows:
        fr = fused_by_k[k]
        m = fr.metrics
        rec_nf = m["near_field_eligible_recovered_splat_ratio"]
        nf_str = f"{100.0 * float(rec_nf):.1f}%" if rec_nf is not None else "N/A"
        t1 = _stamp_label(
            cv2.resize(fr.rgb_bgr, (tw, th), interpolation=cv2.INTER_AREA),
            f"D0-{k} | Cov={100*m['splat_coverage_ratio']:.1f}% (Raw {100*m['raw_point_support_ratio']:.1f}%)",
        )
        t2 = _stamp_label(
            cv2.resize(colorize_provenance_map(fr.provenance_map, fr.conflict_mask), (tw, th), interpolation=cv2.INTER_NEAREST),
            f"Hist=+{100*m['historical_recovered_splat_ratio']:.1f}% | EligNF={nf_str} | Conf={m['target_conflict_pct_of_overlap']:.1f}%",
        )
        row1.append(t1)
        row2.append(t2)
    grid = np.vstack([np.hstack(row1), np.hstack(row2)])
    return _stamp_label(
        grid,
        f"{scene_name} KF{frame_idx:03d} | {track_label} | Green=Current, Amber=History, Magenta=BlockedConflict",
    )


def _stride_bundle(bundle: PointCloudBundle, stride: int) -> PointCloudBundle:
    """Deterministic subsampling for static cache insertion without altering current-frame full render."""
    if stride <= 1 or bundle.points_global.shape[0] == 0:
        return bundle
    idx = np.arange(0, bundle.points_global.shape[0], int(stride), dtype=np.int64)
    return PointCloudBundle(
        variant=bundle.variant,
        points_global=bundle.points_global[idx],
        rgb_bgr=bundle.rgb_bgr[idx],
        source_cam_id=bundle.source_cam_id[idx],
        confidence=bundle.confidence[idx],
        physical_radius_m=bundle.physical_radius_m[idx],
        allow_splat=bundle.allow_splat[idx],
        is_sky_proxy=bundle.is_sky_proxy[idx],
        ego_self_points_excluded=bundle.ego_self_points_excluded,
        total_raw_points_before_filter=bundle.total_raw_points_before_filter,
        per_cam_point_counts=bundle.per_cam_point_counts,
        extra_stats=bundle.extra_stats,
    )


def _load_or_predict_unidepth_scene(
    scene_name: str,
    keyframes: list[Any],
    loader: NuScenesRawLoader,
    causal_sensors: bool,
    estimator: UniDepthV2Estimator,
    cache_dir: Path | None,
    use_cache: bool,
) -> tuple[dict[int, dict[str, np.ndarray]], int, int]:
    """
    Obtain UniDepthV2 optical Z-depth maps for all keyframes of a scene.
    Cache is explicitly permitted for Gate D0 QUALITY diagnostics ONLY (never reported as online FPS).
    """
    depths_by_kf: dict[int, dict[str, np.ndarray]] = {}
    hits = 0
    misses = 0
    if cache_dir is not None and use_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)

    for i, kf in enumerate(keyframes):
        target_ts = kf.sensors[LIDAR_CHANNEL].timestamp_us
        if causal_sensors:
            cam_map, _ = loader.resolve_causal_sensors_for_keyframe(kf, target_ts, CAMERA_CHANNELS)
        else:
            cam_map = {ch: kf.sensors[ch] for ch in CAMERA_CHANNELS}

        d_frame: dict[str, np.ndarray] = {}
        for ch in CAMERA_CHANNELS:
            sd = cam_map[ch]
            if sd is None:
                continue
            cpath = (
                cache_dir / f"{scene_name}_kf{i:03d}_{ch}_{sd.token[:12]}_res{estimator.resolution_level}.npy"
                if (cache_dir is not None and use_cache)
                else None
            )
            if cpath is not None and cpath.exists():
                d_frame[ch] = np.load(cpath).astype(np.float32)
                hits += 1
            else:
                img = loader.load_camera_image_bgr(sd)
                K = sd.calibrated_sensor.camera_intrinsic
                assert K is not None
                out = estimator.predict_batch([img], [K])
                dmap = out.depths_z_m[0]
                d_frame[ch] = dmap
                misses += 1
                if cpath is not None:
                    np.save(cpath, dmap.astype(np.float32))
        depths_by_kf[i] = d_frame
    return depths_by_kf, hits, misses


def run_gate_d0(
    cfg: dict[str, Any],
    mode: str = "smoke",
    scenes_override: list[str] | None = None,
    dataroot_override: str | None = None,
    out_dir_override: str | None = None,
) -> Path:
    ds_cfg = cfg["dataset"]
    gp_cfg = dict(cfg["ground_plane"])
    cc_cfg = cfg["chase_camera"]
    gb_cfg = cfg["gate_b"]
    gc_cfg = cfg["gate_c"]
    d0_cfg = cfg["gate_d0"]

    # Bounded causal ground window (F2 improvement)
    gp_cfg["causal_window_size"] = d0_cfg.get("ground_causal_window_size", 15)

    dataroot = dataroot_override or os.environ.get("ORV_NUSCENES_ROOT") or ds_cfg["dataroot"]
    out_dir = Path(out_dir_override or d0_cfg["output_dir"]).resolve()
    grids_dir = out_dir / "grids"
    renders_dir = out_dir / "renders"
    for d in (out_dir, grids_dir, renders_dir):
        d.mkdir(parents=True, exist_ok=True)

    loader = NuScenesRawLoader(dataroot=dataroot, version=ds_cfg["version"])
    dyn_labeler = DynamicBoxLabeler(loader.meta_dir)

    eval_scenes = list(scenes_override or d0_cfg["eval_scenes"])
    if mode == "smoke" and scenes_override is None:
        eval_scenes = [eval_scenes[0]]  # Fast smoke on scene-0061 first

    windows = sorted(int(w) for w in d0_cfg["history_windows"])
    visual_kfs = set(int(k) for k in d0_cfg["visual_keyframes"])
    h_primary = float(d0_cfg.get("primary_height_m", 2.6))
    causal_sensors = bool(d0_cfg.get("causal_sensors", True))
    cache_cfg = SurfelCacheConfig.from_dict(d0_cfg["surfel_cache"])
    nf_cfg = d0_cfg["near_field"]

    intr = build_intrinsics_from_hfov(
        width=int(cc_cfg["width"]),
        height=int(cc_cfg["height"]),
        hfov_deg=float(cc_cfg["hfov_deg"]),
    )
    ego_bbox = EgoBBox.from_dict(gb_cfg["ego_bbox"])
    point_renderer = PointCloudRenderer(
        intr=intr,
        ego_bbox=ego_bbox,
        camera_channels=CAMERA_CHANNELS,
        min_target_depth_m=float(gc_cfg["depth_filtering"]["min_depth_m"]),
        max_target_depth_m=float(gc_cfg["depth_filtering"]["max_depth_m"]) + 5.0,
        z_visibility_tol_m=float(gc_cfg["splatting"]["z_visibility_tol_m"]),
    )

    ud_cfg = cfg["gate_c5"]["unidepth"]
    estimator = UniDepthV2Estimator(
        hf_model_id=str(ud_cfg["hf_model_id"]),
        hub_repo=str(ud_cfg["hub_repo"]),
        version=str(ud_cfg["version"]),
        backbone=str(ud_cfg["backbone"]),
        device=str(gc_cfg["depth_model"]["device"]),
        use_fp16=bool(ud_cfg["use_fp16"]),
        work_height=int(cfg["gate_c5"]["work_height"]),
        work_width=int(cfg["gate_c5"]["work_width"]),
        resolution_level=d0_cfg.get("unidepth_resolution_level", None),
    )

    use_d_cache = bool(d0_cfg.get("use_depth_cache_for_quality_only", True))
    d_cache_dir = Path(d0_cfg["depth_cache_dir"]).resolve() if use_d_cache else None

    # 4 experimental tracks:
    #   unidepth_no_mask     : Camera-only primary diagnostic (measures real dynamic ghosting)
    #   unidepth_oracle_mask : Explicitly labeled oracle diagnostic (GT 3D-box static/dynamic split)
    #   c1_lidar_no_mask     : Privileged sparse LiDAR control (no dynamic masking)
    #   c1_lidar_oracle_mask : Privileged sparse LiDAR oracle diagnostic
    tracks: list[tuple[str, str, bool]] = [
        ("unidepth_no_mask", "unidepth", False),
        ("unidepth_oracle_mask", "unidepth", True),
        ("c1_lidar_no_mask", "c1_lidar", False),
        ("c1_lidar_oracle_mask", "c1_lidar", True),
    ]

    all_rows: list[dict[str, Any]] = []
    staleness_rows: list[dict[str, Any]] = []
    cache_hit_total = 0
    cache_miss_total = 0

    for sname in eval_scenes:
        scene = loader.resolve_scene(scene_name=sname)
        keyframes = loader.load_scene_keyframes(scene, channels=AUDIT_CHANNELS)
        num_frames = len(keyframes)
        # In smoke mode, still ingest EVERY frame causally into the surfel cache so D0-20 at KF21/38 is genuine;
        # only evaluate/render full windows on visual_kfs in smoke mode, or all frames in full mode!
        eval_kf_set = set(k for k in visual_kfs if k < num_frames) if mode == "smoke" else set(range(num_frames))

        print(f"\n[Gate D0] Preparing UniDepthV2 maps for {sname} ({num_frames} keyframes)...")
        unidepth_by_kf, h_cnt, m_cnt = _load_or_predict_unidepth_scene(
            sname, keyframes, loader, causal_sensors, estimator, d_cache_dir, use_d_cache
        )
        cache_hit_total += h_cnt
        cache_miss_total += m_cnt
        print(f"[Gate D0] {sname} UniDepth ready (cache hits={h_cnt}, fresh={m_cnt}).")

        # Precompute per-frame causal ground states, sensor maps, LiDAR, images
        rng = np.random.default_rng(int(gp_cfg["seed"]))
        tracker = CausalGroundPlaneTracker(gp_cfg)
        frame_records: list[dict[str, Any]] = []

        for i, kf in enumerate(keyframes):
            lidar_sd = kf.sensors[LIDAR_CHANNEL]
            target_ts = lidar_sd.timestamp_us
            pts_lidar = loader.load_lidar_xyz(lidar_sd)
            pts_ego = transform_points(lidar_sd.calibrated_sensor.T_ego_from_sensor, pts_lidar)
            gp_state = tracker.update(target_ts, estimate_local_ground_plane(pts_ego, gp_cfg, rng))

            if causal_sensors:
                cam_map, cam_meta = loader.resolve_causal_sensors_for_keyframe(kf, target_ts, CAMERA_CHANNELS)
            else:
                cam_map = {ch: kf.sensors[ch] for ch in CAMERA_CHANNELS}
                cam_meta = {
                    ch: {"dt_vs_target_ms": round(float(kf.sensors[ch].timestamp_us - target_ts) / 1000.0, 3), "step_delta": 0}
                    for ch in CAMERA_CHANNELS
                }
            cam_imgs = {ch: (loader.load_camera_image_bgr(sd) if sd is not None else None) for ch, sd in cam_map.items()}
            cam_dts = [abs(float(cam_meta[ch]["dt_vs_target_ms"])) for ch in CAMERA_CHANNELS if cam_meta[ch]["dt_vs_target_ms"] is not None]
            staleness_rows.append(
                {
                    "scene": sname,
                    "frame_idx": i,
                    "ground_source": gp_state.source,
                    "ground_staleness_frames": gp_state.staleness_frames,
                    "ground_staleness_s": round(gp_state.staleness_s, 3) if np.isfinite(gp_state.staleness_s) else None,
                    "sensor_max_abs_dt_ms": round(max(cam_dts), 3) if cam_dts else None,
                    "sensor_median_abs_dt_ms": round(float(np.median(cam_dts)), 3) if cam_dts else None,
                }
            )
            frame_records.append(
                {
                    "frame_idx": i,
                    "kf": kf,
                    "lidar_sd": lidar_sd,
                    "target_ts": target_ts,
                    "pts_lidar": pts_lidar,
                    "pts_lidar_global": transform_points(lidar_sd.T_global_from_sensor, pts_lidar),
                    "gp_state": gp_state,
                    "cam_map": cam_map,
                    "cam_imgs": cam_imgs,
                }
            )

        origin_global = frame_records[0]["lidar_sd"].ego_pose.T_global_from_ego[:3, 3].copy()

        # Run each of the 4 tracks strictly causally from frame 0 -> num_frames-1
        for track_name, src_type, use_oracle_mask in tracks:
            print(f"[Gate D0 | {sname}] Running track: {track_name} (oracle_mask={use_oracle_mask})")
            surfel_cache = LocalSurfelCache(cache_cfg, origin_global=origin_global)
            max_r_splat = int(
                d0_cfg["splatting"]["unidepth_max_radius_px"]
                if src_type == "unidepth"
                else d0_cfg["splatting"]["c1_max_radius_px"]
            )

            for i, fr in enumerate(frame_records):
                gp_state = fr["gp_state"]
                T_g_e = fr["lidar_sd"].ego_pose.T_global_from_ego
                ego_xyz = T_g_e[:3, 3]
                target_ts = fr["target_ts"]

                # 1. Build current-frame 3D point bundle (dynamic objects ALWAYS kept in current frame)
                if src_type == "unidepth":
                    curr_bundle, _ = unproject_dense_depth_to_global(
                        variant="unidepth",
                        depth_maps_by_cam=unidepth_by_kf[i],
                        cam_samples=fr["cam_map"],
                        cam_images_bgr=fr["cam_imgs"],
                        T_global_from_ego_target=T_g_e,
                        ground_normal_ego=gp_state.normal,
                        ground_d_ego=gp_state.d,
                        ego_bbox=ego_bbox,
                        min_depth_m=float(gc_cfg["depth_filtering"]["min_depth_m"]),
                        max_depth_m=float(gc_cfg["depth_filtering"]["max_depth_m"]),
                        sky_proxy_depth_m=float(cache_cfg.sky_exclude_depth_m),
                        no_splat_rel_thresh=float(gc_cfg["depth_filtering"]["discontinuity_no_splat_rel"]),
                        drop_rel_thresh=float(gc_cfg["depth_filtering"]["discontinuity_drop_rel"]),
                        ego_self_margin_m=float(gc_cfg["depth_filtering"]["ego_self_margin_m"]),
                        camera_channels=CAMERA_CHANNELS,
                    )
                else:
                    curr_bundle = associate_lidar_with_rgb(
                        points_lidar=fr["pts_lidar"],
                        lidar_sample=fr["lidar_sd"],
                        cam_samples=fr["cam_map"],
                        cam_images_bgr=fr["cam_imgs"],
                        ground_normal_ego=gp_state.normal,
                        ground_d_ego=gp_state.d,
                        ego_bbox=ego_bbox,
                        ego_self_margin_m=float(gc_cfg["depth_filtering"]["ego_self_margin_m"]),
                        camera_channels=CAMERA_CHANNELS,
                    )

                # 2. Evaluate D0-0, D0-1, D0-5, D0-10, D0-20 strictly BEFORE inserting frame i into cache
                if i in eval_kf_set:
                    surfel_cache.prune(ego_xyz, i, target_ts)
                    t_fs0 = time.perf_counter()
                    if src_type == "unidepth":
                        hist_valid_mask, fs_stats = surfel_cache.reject_incompatible_historical_surfels(
                            current_depth_maps=unidepth_by_kf[i],
                            current_cam_samples=fr["cam_map"],
                            current_frame_idx=i,
                        )
                    else:
                        hist_valid_mask = np.ones(len(surfel_cache), dtype=bool)
                        fs_stats = {"checked_surfels": len(surfel_cache), "freespace_rejected": 0}
                    freespace_ms = (time.perf_counter() - t_fs0) * 1000.0

                    T_e_c = build_chase_camera_ego_pose(
                        height_above_ground_m=h_primary,
                        z_ground_ego_m=gp_state.z_ground_ego_m,
                        back_dist_m=float(cc_cfg["back_dist_m"]),
                        lookahead_dist_m=float(cc_cfg["lookahead_dist_m"]),
                        target_height_above_ground_m=float(cc_cfg["target_height_above_ground_m"]),
                    )
                    T_g_c = T_g_e @ T_e_c

                    # Render current frame once (D0-0)
                    res_curr = point_renderer.render(
                        bundle=curr_bundle,
                        T_global_from_ego_target=T_g_e,
                        T_ego_from_chase=T_e_c,
                        ground_normal_ego=gp_state.normal,
                        ground_d_ego=gp_state.d,
                        max_splat_radius_px=max_r_splat,
                    )

                    # Candidate-independent Near-Field ROI (ground plane r <= 15m) & above-horizon mask
                    orig_e, dirs_e = generate_chase_camera_rays(intr, T_e_c)
                    reg_nf, pts_nf_ego, _, _ = intersect_rays_flat_ground(
                        orig_e,
                        dirs_e,
                        gp_state.normal,
                        gp_state.d,
                        max_ground_range_m=float(nf_cfg["max_ground_radius_m"]),
                    )
                    near_field_mask = (reg_nf == REGION_GROUND_SUPPORTED) & (~res_curr.ego_mask)
                    above_horizon_mask = (dirs_e[..., 2] > 0.0) & (~res_curr.ego_mask)

                    # D0-0 near-field hole pixels & their 3D ground points in Global coordinates
                    nf_holes_d0 = near_field_mask & (~res_curr.splat_coverage_mask)
                    hy, hx = np.nonzero(nf_holes_d0)
                    hole_pts_global = (
                        transform_points(T_g_e, pts_nf_ego[hy, hx])
                        if hy.size > 0
                        else np.zeros((0, 3), dtype=np.float64)
                    )

                    # Independent sparse LiDAR ground-truth optical Z-depth on chase view
                    chase_lidar_gt = project_lidar_gt_to_chase_camera(
                        points_lidar_global=fr["pts_lidar_global"],
                        T_global_from_chase=T_g_c,
                        intr=intr,
                        ego_mask=res_curr.ego_mask,
                    )

                    fused_by_k: dict[int, FusedRenderResult] = {}
                    for k in windows:
                        if k == 0:
                            elig_mask_2d = np.zeros_like(nf_holes_d0)
                            res_hist = None
                            export_ms = 0.0
                            hist_render_ms = 0.0
                            cache_stats = {
                                "cache_total_surfels": len(surfel_cache),
                                "window_surfels_before_reject": 0,
                                "window_surfels_exported": 0,
                                "mean_age_frames": 0.0,
                                "max_age_frames": 0,
                                "mean_age_s": 0.0,
                            }
                        else:
                            # Eligible previously observed near-field holes in [max(0, i-k), i-1]
                            past_cams = [frame_records[j]["cam_map"] for j in range(max(0, i - k), i)]
                            elig_1d = _compute_eligible_near_field_holes(
                                hole_ground_pts_global=hole_pts_global,
                                past_cam_records=past_cams,
                                min_depth_m=float(nf_cfg["eligible_min_cam_depth_m"]),
                                max_depth_m=float(nf_cfg["eligible_max_cam_depth_m"]),
                            )
                            elig_mask_2d = np.zeros_like(nf_holes_d0)
                            if hy.size > 0:
                                elig_mask_2d[hy, hx] = elig_1d

                            t_ex0 = time.perf_counter()
                            hist_bundle, cache_stats = surfel_cache.export_window_bundle(
                                current_frame_idx=i,
                                current_timestamp_us=target_ts,
                                window_frames=k,
                                valid_mask=hist_valid_mask,
                                variant_name=f"D0-{k}",
                            )
                            export_ms = (time.perf_counter() - t_ex0) * 1000.0
                            res_hist = point_renderer.render(
                                bundle=hist_bundle,
                                T_global_from_ego_target=T_g_e,
                                T_ego_from_chase=T_e_c,
                                ground_normal_ego=gp_state.normal,
                                ground_d_ego=gp_state.d,
                                max_splat_radius_px=max_r_splat,
                            )
                            hist_render_ms = res_hist.timings_ms["render_total_ms"]

                        fused = fuse_current_and_history_renders(
                            variant=f"D0-{k}",
                            res_curr=res_curr,
                            res_hist=res_hist,
                            near_field_mask=near_field_mask,
                            above_horizon_mask=above_horizon_mask,
                            eligible_near_field_holes=elig_mask_2d,
                            cfg=cache_cfg,
                            chase_lidar_gt=chase_lidar_gt,
                        )
                        fused_by_k[k] = fused

                        row: dict[str, Any] = {
                            "scene": sname,
                            "track": track_name,
                            "source_type": src_type,
                            "oracle_dynamic_mask": use_oracle_mask,
                            "frame_idx": i,
                            "history_window_k": k,
                            "ground_source": gp_state.source,
                            "ground_staleness_frames": gp_state.staleness_frames,
                            "cache_total_surfels": cache_stats["cache_total_surfels"],
                            "window_surfels_exported": cache_stats["window_surfels_exported"],
                            "freespace_rejected_surfels": fs_stats["freespace_rejected"],
                            "mean_surfel_age_frames": cache_stats["mean_age_frames"],
                            "max_surfel_age_frames": cache_stats["max_age_frames"],
                            "mean_surfel_age_s": cache_stats["mean_age_s"],
                            "freespace_check_ms": round(freespace_ms if k > 0 else 0.0, 3),
                            "cache_export_ms": round(export_ms, 3),
                            "fusion_ms": round(fused.fusion_ms, 3),
                            "curr_render_ms": round(res_curr.timings_ms["render_total_ms"], 3),
                            "hist_render_ms": round(hist_render_ms, 3),
                        }
                        for mk, mv in fused.metrics.items():
                            row[mk] = round(mv, 6) if isinstance(mv, float) else mv
                        all_rows.append(row)

                    if i in visual_kfs:
                        grid = _build_d0_progression_grid(sname, i, track_name, fused_by_k, windows)
                        cv2.imwrite(
                            str(grids_dir / f"{sname}_kf_{i:03d}_{track_name}_d0_progression.jpg"),
                            grid,
                            [cv2.IMWRITE_JPEG_QUALITY, 92],
                        )
                        # Export full-res RGB & provenance for D0-0 and D0-20 on keyframe
                        for k_vis in (0, windows[-1]):
                            fv = fused_by_k[k_vis]
                            cv2.imwrite(
                                str(renders_dir / f"{sname}_kf_{i:03d}_{track_name}_d0_{k_vis}_rgb.png"),
                                fv.rgb_bgr,
                            )
                            cv2.imwrite(
                                str(renders_dir / f"{sname}_kf_{i:03d}_{track_name}_d0_{k_vis}_prov.png"),
                                colorize_provenance_map(fv.provenance_map, fv.conflict_mask),
                            )

                # 3. Insert current frame's static/non-sky observations into cache AFTER frame i eval
                ins_bundle = (
                    _stride_bundle(curr_bundle, cache_cfg.insert_stride_px)
                    if src_type == "unidepth"
                    else curr_bundle
                )
                if use_oracle_mask and dyn_labeler.available and ins_bundle.points_global.shape[0] > 0:
                    dyn_excl = dyn_labeler.tag_points_global(
                        fr["kf"].sample_token,
                        ins_bundle.points_global,
                        margin_m=float(cfg["gate_c5"]["eval"].get("dynamic_box_margin_m", 0.20)),
                    )
                else:
                    dyn_excl = None

                surfel_cache.insert(
                    bundle=ins_bundle,
                    frame_idx=i,
                    timestamp_us=target_ts,
                    ego_xyz_global=ego_xyz,
                    exclude_mask=dyn_excl,
                )

    estimator.unload()
    gc.collect()

    # Write CSV outputs
    with (out_dir / "d0_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    with (out_dir / "staleness_audit.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(staleness_rows[0].keys()))
        w.writeheader()
        w.writerows(staleness_rows)

    # Aggregate summary per (scene, track, K) — note: for K>0 average over frames where i >= 1 (have history)
    # and report ALL evaluated frames clearly!
    def _mean_valid(rows: list[dict[str, Any]], key: str) -> float | None:
        vals = [float(r[key]) for r in rows if r.get(key) is not None and np.isfinite(float(r[key]))]
        return round(float(np.mean(vals)), 5) if vals else None

    agg_summary: list[dict[str, Any]] = []
    for sname in eval_scenes:
        for track_name, src_type, use_oracle_mask in tracks:
            for k in windows:
                sub = [
                    r for r in all_rows
                    if r["scene"] == sname and r["track"] == track_name and int(r["history_window_k"]) == k
                ]
                # For fair temporal gain on frames that actually have history (frame_idx >= max(1, min(k, 5)))
                sub_hist_avail = [r for r in sub if int(r["frame_idx"]) >= 1]
                sub_stat = sub_hist_avail if sub_hist_avail else sub
                if not sub:
                    continue
                agg_summary.append(
                    {
                        "scene": sname,
                        "track": track_name,
                        "oracle_dynamic_mask": use_oracle_mask,
                        "history_window_k": k,
                        "eval_frames": len(sub_stat),
                        "raw_support_pct": round(100.0 * (_mean_valid(sub_stat, "raw_point_support_ratio") or 0.0), 2),
                        "splat_coverage_pct": round(100.0 * (_mean_valid(sub_stat, "splat_coverage_ratio") or 0.0), 2),
                        "current_cov_pct": round(100.0 * (_mean_valid(sub_stat, "current_coverage_ratio") or 0.0), 2),
                        "hist_rec_splat_pct": round(100.0 * (_mean_valid(sub_stat, "historical_recovered_splat_ratio") or 0.0), 2),
                        "hist_rec_raw_pct": round(100.0 * (_mean_valid(sub_stat, "historical_recovered_raw_ratio") or 0.0), 2),
                        "unknown_pct": round(100.0 * (_mean_valid(sub_stat, "unknown_ratio") or 0.0), 2),
                        "near_field_splat_pct": round(100.0 * (_mean_valid(sub_stat, "near_field_splat_ratio") or 0.0), 2),
                        "elig_nf_rec_splat_pct": (
                            round(100.0 * _mean_valid(sub_hist_avail, "near_field_eligible_recovered_splat_ratio"), 2)
                            if _mean_valid(sub_hist_avail, "near_field_eligible_recovered_splat_ratio") is not None
                            else None
                        ),
                        "elig_nf_rec_raw_pct": (
                            round(100.0 * _mean_valid(sub_hist_avail, "near_field_eligible_recovered_raw_ratio"), 2)
                            if _mean_valid(sub_hist_avail, "near_field_eligible_recovered_raw_ratio") is not None
                            else None
                        ),
                        "target_conflict_pct": _mean_valid(sub_hist_avail, "target_conflict_pct_of_overlap"),
                        "static_med_diff_m": _mean_valid(sub_hist_avail, "static_med_abs_diff_m"),
                        "static_within_10pct": _mean_valid(sub_hist_avail, "static_pct_within_10pct"),
                        "lidar_curr_abs_rel": _mean_valid(sub, "chase_lidar_curr_abs_rel"),
                        "lidar_hist_raw_abs_rel": _mean_valid(sub_hist_avail, "chase_lidar_hist_raw_abs_rel"),
                        "lidar_hist_splat_abs_rel": _mean_valid(sub_hist_avail, "chase_lidar_hist_splat_abs_rel"),
                        "mean_cache_surfels": round(_mean_valid(sub, "cache_total_surfels") or 0.0, 1),
                        "mean_freespace_rej": round(_mean_valid(sub_hist_avail, "freespace_rejected_surfels") or 0.0, 1),
                        "mean_fusion_plus_export_ms": round(
                            (_mean_valid(sub, "freespace_check_ms") or 0.0)
                            + (_mean_valid(sub, "cache_export_ms") or 0.0)
                            + (_mean_valid(sub, "fusion_ms") or 0.0),
                            2,
                        ),
                        "mean_render_total_ms": round(
                            (_mean_valid(sub, "curr_render_ms") or 0.0)
                            + (_mean_valid(sub, "hist_render_ms") or 0.0),
                            2,
                        ),
                    }
                )

    summary_doc = {
        "gate": "Gate D0 — Minimal Causal Temporal Geometry Diagnostic",
        "mode": mode,
        "eval_scenes": eval_scenes,
        "history_windows": windows,
        "scientific_controls": {
            "strictly_causal": True,
            "current_frame_priority": True,
            "sky_excluded_from_static_cache": True,
            "oracle_dynamic_mask_explicitly_separated": True,
            "depth_cache_used_for_quality_only": use_d_cache,
            "depth_cache_hits": cache_hit_total,
            "depth_cache_misses": cache_miss_total,
            "cached_playback_is_not_online_fps": True,
            "near_field_roi_definition": f"Chase rays hitting causal ground plane within r <= {nf_cfg['max_ground_radius_m']}m (non-ego)",
            "eligible_hole_definition": "D0-0 near-field hole whose 3D ground point projected in-bounds into >=1 causal camera in [t-K, t-1]",
        },
        "pilot_criteria_proposed": d0_cfg["pilot_criteria"],
        "aggregated_results": agg_summary,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary_doc, indent=2), encoding="utf-8")

    lines = [
        "======================================================================================================================",
        f"OPEN REALITY VIEW — GATE D0: CAUSAL TEMPORAL GEOMETRY DIAGNOSTIC ({mode.upper()})",
        "======================================================================================================================",
        f"Scenes       : {eval_scenes} | Windows K={windows} | Height={h_primary}m | Ground window={gp_cfg['causal_window_size']}",
        f"Depth Cache  : used_for_quality_only={use_d_cache} (hits={cache_hit_total}, fresh={cache_miss_total}) -> DO NOT report as online FPS",
        "Controls     : Strictly causal | Current-frame priority | Sky excluded from static cache | Oracle GT mask separated",
        "",
        f"  {'Scene':<10} | {'Track':<20} | {'K':>2} | {'Raw%':>5} | {'Spl%':>5} | {'Hist+':>5} | {'NF%':>5} | {'EligNF%':>7} | {'EligRaw':>7} | {'Conf%':>5} | {'StDiff':>6} | {'LiCurr':>6} | {'LiHistR':>7} | {'Surfels':>7} | {'FusMs':>6}",
        "  " + "-" * 124,
    ]
    for r in agg_summary:
        lines.append(
            f"  {r['scene']:<10} | {r['track']:<20} | {r['history_window_k']:2d} | "
            f"{r['raw_support_pct']:5.1f} | {r['splat_coverage_pct']:5.1f} | {r['hist_rec_splat_pct']:5.1f} | "
            f"{r['near_field_splat_pct']:5.1f} | {str(r['elig_nf_rec_splat_pct']):>7} | {str(r['elig_nf_rec_raw_pct']):>7} | "
            f"{str(r['target_conflict_pct']):>5} | {str(r['static_med_diff_m']):>6} | "
            f"{str(r['lidar_curr_abs_rel']):>6} | {str(r['lidar_hist_raw_abs_rel']):>7} | "
            f"{r['mean_cache_surfels']:7.0f} | {r['mean_fusion_plus_export_ms']:6.1f}"
        )
    lines += [
        "",
        f"Outputs saved to: {out_dir}",
        "======================================================================================================================",
    ]
    txt = "\n".join(lines) + "\n"
    (out_dir / "summary.txt").write_text(txt, encoding="utf-8")
    print(txt)
    return out_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gate D0: Minimal Causal Temporal Geometry Diagnostic.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--scenes", nargs="+", default=None)
    parser.add_argument("--dataroot", type=str, default=None)
    parser.add_argument("--out_dir", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    run_gate_d0(
        cfg=cfg,
        mode=args.mode,
        scenes_override=args.scenes,
        dataroot_override=args.dataroot,
        out_dir_override=args.out_dir,
    )


if __name__ == "__main__":
    main()