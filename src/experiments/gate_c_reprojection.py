from __future__ import annotations

import argparse
import csv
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
from src.geometry.depth import (
    compute_depth_error_metrics,
    compute_multicam_depth_consistency,
    detect_depth_discontinuities,
    fit_robust_metric_alignment,
    scale_intrinsics,
    source_view_lidar_occlusion_filter,
    spatial_disjoint_anchor_split,
    validate_depth_map,
)
from src.geometry.ground_plane import CausalGroundPlaneTracker, estimate_local_ground_plane
from src.geometry.projection import BowlConfig, EgoBBox, ProjectionConfig
from src.geometry.reprojection import associate_lidar_with_rgb, unproject_dense_depth_to_global
from src.geometry.transforms import invert_se3, transform_points
from src.geometry.virtual_camera import build_chase_camera_ego_pose, build_intrinsics_from_hfov
from src.models.depth_anything import MetricDepthEstimator
from src.rendering.bowl_renderer import BowlRenderer
from src.rendering.point_renderer import (
    PointCloudRenderer,
    build_gate_c_comparison_grid,
    build_gate_c_height_grid,
    colorize_discontinuity_grid,
    save_point_render_maps,
)


def _stats(vals: list[float]) -> dict[str, float | None]:
    if not vals:
        return {"mean_ms": None, "median_ms": None, "p95_ms": None, "min_ms": None, "max_ms": None}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean_ms": round(float(np.mean(arr)), 3),
        "median_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "min_ms": round(float(np.min(arr)), 3),
        "max_ms": round(float(np.max(arr)), 3),
    }


def _align_and_evaluate_camera_depth(
    depth_raw: np.ndarray,
    K_work: np.ndarray,
    cam_sd: SensorSampleData,
    pts_lidar_global: np.ndarray,
    df_cfg: dict[str, Any],
    la_cfg: dict[str, Any],
    al_cfg: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any], dict[str, Any]]:
    """
    Privileged-input C2b diagnostic:
      1. Project LiDAR points into camera (exact motion-compensated pose) -> optical-axis Z-depth.
      2. Apply source-view occlusion filter.
      3. Separate interior anchors from depth-discontinuity/asynchronous boundary anchors.
      4. Split interior anchors via strictly spatially disjoint checkerboard + guard band:
           - fit_anchors         -> fit robust alignment (scale, shift) ONLY
           - eval_heldout_anchors -> independent held-out AbsRel/MAE/RMSE/delta1 evaluation ONLY
      5. Report both C2a (raw) and C2b (aligned) on held-out interior AND boundary anchors separately.
    """
    H_w, W_w = depth_raw.shape
    min_d = float(df_cfg["min_depth_m"])
    max_d = float(df_cfg["max_depth_m"])
    min_eval_d = float(al_cfg["min_eval_depth_m"])
    max_eval_d = float(al_cfg["max_eval_depth_m"])

    valid_d = validate_depth_map(depth_raw, min_depth_m=min_d, max_depth_m=max_d)
    disc = detect_depth_discontinuities(
        depth_z=depth_raw,
        valid_mask=valid_d,
        no_splat_rel_thresh=float(df_cfg["discontinuity_no_splat_rel"]),
        drop_rel_thresh=float(df_cfg["discontinuity_drop_rel"]),
    )
    boundary_2d = disc["no_splat_mask"]

    T_cam_from_global = invert_se3(cam_sd.T_global_from_sensor)
    pts_cam = transform_points(T_cam_from_global, pts_lidar_global)
    z_lidar = pts_cam[:, 2]  # Optical-axis Z-depth (matches Depth Anything V2 Metric)

    ok_z = np.isfinite(z_lidar) & (z_lidar >= min_eval_d) & (z_lidar <= max_eval_d)
    pc = pts_cam[ok_z]
    zl = z_lidar[ok_z]

    u = pc[:, 0] * K_work[0, 0] / zl + K_work[0, 2]
    v = pc[:, 1] * K_work[1, 1] / zl + K_work[1, 2]
    inb = (u >= 0.0) & (u <= W_w - 1.001) & (v >= 0.0) & (v <= H_w - 1.001)
    uv_inb = np.column_stack([u[inb], v[inb]])
    zl_inb = zl[inb]

    # Source-view occlusion filter (scaled cell_px proportionally from full image width)
    cell_work = max(2, int(round(float(la_cfg["occ_cell_px"]) * (float(W_w) / float(cam_sd.width)))))
    vis_ok = source_view_lidar_occlusion_filter(
        uv=uv_inb,
        z_cam=zl_inb,
        width=W_w,
        height=H_w,
        cell_px=cell_work,
        abs_margin_m=float(la_cfg["occ_abs_margin_m"]),
        rel_margin=float(la_cfg["occ_rel_margin"]),
    )
    uv_vis = uv_inb[vis_ok]
    zl_vis = zl_inb[vis_ok]
    n_occ_rej = int(np.count_nonzero(~vis_ok))

    if uv_vis.shape[0] == 0:
        empty_eval = compute_depth_error_metrics(np.array([]), np.array([]))
        return (
            depth_raw.copy(),
            {"scale": 1.0, "shift_m": 0.0, "method": "identity_no_anchors", "fallback_used": True},
            {
                "occluded_lidar_rejected": n_occ_rej,
                "fit_anchors": 0,
                "heldout_interior_anchors": 0,
                "guard_excluded_anchors": 0,
                "boundary_anchors": 0,
                "c2a_raw_heldout_interior": empty_eval,
                "c2b_aligned_heldout_interior": empty_eval,
                "c2a_raw_boundary": empty_eval,
                "c2b_aligned_boundary": empty_eval,
            },
        )

    ui = np.clip(np.floor(uv_vis[:, 0]).astype(np.int32), 0, W_w - 1)
    vi = np.clip(np.floor(uv_vis[:, 1]).astype(np.int32), 0, H_w - 1)
    has_valid_pred = valid_d[vi, ui]

    uv_val = uv_vis[has_valid_pred]
    zl_val = zl_vis[has_valid_pred]
    ui_val = ui[has_valid_pred]
    vi_val = vi[has_valid_pred]

    # Sample predicted depth bilinearly for sub-pixel accuracy
    map_x = uv_val[:, 0].astype(np.float32).reshape(-1, 1)
    map_y = uv_val[:, 1].astype(np.float32).reshape(-1, 1)
    zp_val = cv2.remap(
        depth_raw.astype(np.float32),
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ).reshape(-1).astype(np.float64)

    on_boundary = boundary_2d[vi_val, ui_val]
    interior = ~on_boundary

    # Strictly disjoint spatial split ONLY on interior anchors
    uv_int = uv_val[interior]
    zl_int = zl_val[interior]
    zp_int = zp_val[interior]
    fit_mask, eval_mask, guard_mask = spatial_disjoint_anchor_split(
        uv=uv_int,
        block_size_px=int(al_cfg["block_size_px"]),
        guard_band_px=int(al_cfg["guard_band_px"]),
    )

    al_res = fit_robust_metric_alignment(
        z_pred_fit=zp_int[fit_mask],
        z_lidar_fit=zl_int[fit_mask],
        ransac_iterations=int(al_cfg["ransac_iterations"]),
        ransac_rel_thresh=float(al_cfg["ransac_rel_thresh"]),
        min_fit_anchors=int(al_cfg["min_fit_anchors"]),
        scale_min=float(al_cfg["scale_min"]),
        scale_max=float(al_cfg["scale_max"]),
        shift_abs_max_m=float(al_cfg["shift_abs_max_m"]),
        seed=int(al_cfg["seed"]),
    )

    depth_aligned = np.where(
        valid_d,
        np.clip(al_res.scale * depth_raw.astype(np.float64) + al_res.shift_m, min_d, max_d),
        np.nan,
    ).astype(np.float32)

    zp_eval_raw = zp_int[eval_mask]
    zl_eval = zl_int[eval_mask]
    zp_eval_aligned = np.clip(al_res.scale * zp_eval_raw + al_res.shift_m, min_d, max_d)

    zp_bnd_raw = zp_val[on_boundary]
    zl_bnd = zl_val[on_boundary]
    zp_bnd_aligned = np.clip(al_res.scale * zp_bnd_raw + al_res.shift_m, min_d, max_d)

    align_params = {
        "scale": round(al_res.scale, 5),
        "shift_m": round(al_res.shift_m, 5),
        "method": al_res.method,
        "fit_anchor_count": al_res.fit_anchor_count,
        "fit_inlier_count": al_res.inlier_count,
        "fit_inlier_ratio": round(al_res.inlier_ratio, 4),
        "median_scale_only": round(al_res.median_scale_only, 5),
        "fallback_used": al_res.fallback_used,
    }
    eval_report = {
        "occluded_lidar_rejected": n_occ_rej,
        "fit_anchors": int(np.count_nonzero(fit_mask)),
        "heldout_interior_anchors": int(np.count_nonzero(eval_mask)),
        "guard_excluded_anchors": int(np.count_nonzero(guard_mask)),
        "boundary_anchors": int(np.count_nonzero(on_boundary)),
        "c2a_raw_heldout_interior": compute_depth_error_metrics(zp_eval_raw, zl_eval),
        "c2b_aligned_heldout_interior": compute_depth_error_metrics(zp_eval_aligned, zl_eval),
        "c2a_raw_boundary": compute_depth_error_metrics(zp_bnd_raw, zl_bnd),
        "c2b_aligned_boundary": compute_depth_error_metrics(zp_bnd_aligned, zl_bnd),
        "_raw_eval_arrays": (zp_eval_raw, zp_eval_aligned, zl_eval, zp_bnd_raw, zp_bnd_aligned, zl_bnd),
    }
    return depth_aligned, align_params, eval_report


def run_gate_c(
    cfg: dict[str, Any],
    mode: str = "smoke",
    dataroot_override: str | None = None,
    scene_override: str | None = None,
    out_dir_override: str | None = None,
    use_cache_override: bool | None = None,
    save_cache_override: bool | None = None,
) -> Path:
    ds_cfg = cfg["dataset"]
    gp_cfg = cfg["ground_plane"]
    cc_cfg = cfg["chase_camera"]
    gb_cfg = cfg["gate_b"]
    gc_cfg = cfg["gate_c"]

    if str(gp_cfg.get("mode", "causal_running_median")) != "causal_running_median":
        raise ValueError("Gate C strictly requires ground_plane.mode == 'causal_running_median'.")

    dataroot = dataroot_override or os.environ.get("ORV_NUSCENES_ROOT") or ds_cfg["dataroot"]
    out_dir = Path(out_dir_override or gc_cfg["output_dir"]).resolve()
    comp_dir = out_dir / "comparisons"
    renders_dir = out_dir / "renders"
    maps_dir = out_dir / "maps"
    disc_dir = out_dir / "discontinuities"
    for d in (out_dir, comp_dir, renders_dir, maps_dir, disc_dir):
        d.mkdir(parents=True, exist_ok=True)

    loader = NuScenesRawLoader(dataroot=dataroot, version=ds_cfg["version"])
    scene = loader.resolve_scene(
        scene_token=ds_cfg.get("scene_token"),
        scene_name=scene_override or ds_cfg.get("scene_name"),
        scene_index=int(ds_cfg.get("scene_index", 0)),
    )
    keyframes = loader.load_scene_keyframes(scene, channels=AUDIT_CHANNELS)
    num_frames = len(keyframes)

    smoke_kfs = [int(k) for k in gc_cfg["smoke_keyframes"] if 0 <= int(k) < num_frames]
    eval_kf_set = set(smoke_kfs) if mode == "smoke" else set(range(num_frames))
    export_visual_kfs = set(smoke_kfs)

    heights_m = [float(h) for h in cc_cfg["heights_above_ground_m"]]
    primary_h = float(gc_cfg.get("primary_height_m", 2.6))
    causal_sensors = bool(gc_cfg.get("causal_sensors", True))

    dm_cfg = gc_cfg["depth_model"]
    df_cfg = gc_cfg["depth_filtering"]
    la_cfg = gc_cfg["lidar_association"]
    al_cfg = gc_cfg["alignment_c2b"]
    sp_cfg = gc_cfg["splatting"]
    mc_cfg = gc_cfg["multicam_consistency"]

    use_cache = bool(dm_cfg["use_cache"]) if use_cache_override is None else bool(use_cache_override)
    save_cache = bool(dm_cfg["save_cache"]) if save_cache_override is None else bool(save_cache_override)

    depth_estimator = MetricDepthEstimator(
        model_id=str(dm_cfg["model_id"]),
        device=str(dm_cfg["device"]),
        use_fp16=bool(dm_cfg["use_fp16"]),
        input_width=int(dm_cfg["input_width"]),
        input_height=int(dm_cfg["input_height"]),
        work_width=int(dm_cfg["work_width"]),
        work_height=int(dm_cfg["work_height"]),
        use_cache=use_cache,
        save_cache=save_cache,
        cache_dir=dm_cfg.get("cache_dir"),
    )

    intr = build_intrinsics_from_hfov(
        width=int(cc_cfg["width"]),
        height=int(cc_cfg["height"]),
        hfov_deg=float(cc_cfg["hfov_deg"]),
    )
    ego_bbox = EgoBBox.from_dict(gb_cfg["ego_bbox"])
    bowl_renderer = BowlRenderer(
        intr=intr,
        ego_bbox=ego_bbox,
        bowl_cfg=BowlConfig.from_dict(gb_cfg["bowl"]),
        proj_cfg=ProjectionConfig.from_dict(gb_cfg["projection"]),
        camera_channels=CAMERA_CHANNELS,
    )
    point_renderer = PointCloudRenderer(
        intr=intr,
        ego_bbox=ego_bbox,
        camera_channels=CAMERA_CHANNELS,
        min_target_depth_m=float(df_cfg["min_depth_m"]),
        max_target_depth_m=float(df_cfg["max_depth_m"]) + 5.0,
        z_visibility_tol_m=float(sp_cfg["z_visibility_tol_m"]),
        target_discontinuity_rel=float(sp_cfg["target_discontinuity_rel"]),
    )

    # IMPORTANT: Always advance the causal ground plane tracker sequentially from frame 0..N-1
    # so smoke-test frames (0, 15, 21, 38) receive the EXACT same causal ground history as a full run!
    rng = np.random.default_rng(int(gp_cfg["seed"]))
    tracker = CausalGroundPlaneTracker(gp_cfg)

    coverage_rows: list[dict[str, Any]] = []
    heldout_csv_rows: list[dict[str, Any]] = []
    alignment_params_all: dict[str, Any] = {}
    heldout_eval_all: dict[str, Any] = {}
    multicam_consistency_all: dict[str, Any] = {}
    sensor_provenance_all: list[dict[str, Any]] = []

    # Global held-out accumulators across all evaluated frames and cameras
    agg_raw_int: list[np.ndarray] = []
    agg_aln_int: list[np.ndarray] = []
    agg_gt_int: list[np.ndarray] = []
    agg_raw_bnd: list[np.ndarray] = []
    agg_aln_bnd: list[np.ndarray] = []
    agg_gt_bnd: list[np.ndarray] = []

    # Timing accumulators
    t_io_list: list[float] = []
    t_gp_list: list[float] = []
    t_depth_6cam_online: list[float] = []
    t_depth_6cam_cached: list[float] = []
    t_c1_assoc_list: list[float] = []
    t_c2a_unproj_list: list[float] = []
    t_c2b_align_list: list[float] = []
    t_c2b_unproj_list: list[float] = []
    t_render_by_variant: dict[str, list[float]] = {"B1": [], "C1": [], "C2a": [], "C2b": []}

    processed_count = 0
    for i, kf in enumerate(keyframes):
        lidar_sd = kf.sensors[LIDAR_CHANNEL]
        target_ts = lidar_sd.timestamp_us

        # Always run causal ground plane update in order for zero future leakage
        pts_lidar = loader.load_lidar_xyz(lidar_sd)
        t_gp0 = time.perf_counter()
        pts_ego_lidar = transform_points(lidar_sd.calibrated_sensor.T_ego_from_sensor, pts_lidar)
        raw_gp = estimate_local_ground_plane(pts_ego_lidar, gp_cfg, rng)
        gp_state = tracker.update(target_ts, raw_gp)
        t_gp1 = time.perf_counter()
        gp_ms = (t_gp1 - t_gp0) * 1000.0

        if i not in eval_kf_set:
            continue

        t_gp_list.append(gp_ms)
        t_io0 = time.perf_counter()
        if causal_sensors:
            cam_map, cam_meta = loader.resolve_causal_sensors_for_keyframe(
                kf, render_target_timestamp_us=target_ts, channels=CAMERA_CHANNELS
            )
        else:
            cam_map = {ch: kf.sensors[ch] for ch in CAMERA_CHANNELS}
            cam_meta = {
                ch: {
                    "available": True,
                    "timestamp_us": kf.sensors[ch].timestamp_us,
                    "dt_vs_target_ms": round(
                        float(kf.sensors[ch].timestamp_us - target_ts) / 1000.0, 3
                    ),
                    "step_delta": 0,
                }
                for ch in CAMERA_CHANNELS
            }
        cam_imgs = {
            ch: (loader.load_camera_image_bgr(sd) if sd is not None else None)
            for ch, sd in cam_map.items()
        }
        t_io1 = time.perf_counter()
        io_ms = (t_io1 - t_io0) * 1000.0
        t_io_list.append(io_ms)

        sensor_provenance_all.append(
            {
                "frame_idx": i,
                "sample_token": kf.sample_token,
                "sample_timestamp_us": kf.sample_timestamp_us,
                "lidar_timestamp_us": lidar_sd.timestamp_us,
                "render_target_timestamp_us": target_ts,
                "ground_source": gp_state.source,
                "z_ground_causal_m": round(gp_state.z_ground_ego_m, 5),
                "cameras": cam_meta,
            }
        )

        # 1. C1: Sparse LiDAR + RGB color association (with source-view occlusion check)
        t_c1_0 = time.perf_counter()
        bundle_c1 = associate_lidar_with_rgb(
            points_lidar=pts_lidar,
            lidar_sample=lidar_sd,
            cam_samples=cam_map,
            cam_images_bgr=cam_imgs,
            ground_normal_ego=gp_state.normal,
            ground_d_ego=gp_state.d,
            ego_bbox=ego_bbox,
            ego_self_margin_m=float(df_cfg["ego_self_margin_m"]),
            occ_cell_px=int(la_cfg["occ_cell_px"]),
            occ_abs_margin_m=float(la_cfg["occ_abs_margin_m"]),
            occ_rel_margin=float(la_cfg["occ_rel_margin"]),
            min_depth_m=float(la_cfg["min_depth_m"]),
            max_depth_m=float(la_cfg["max_depth_m"]),
            c1_physical_radius_m=float(sp_cfg["c1_physical_radius_m"]),
            camera_channels=CAMERA_CHANNELS,
        )
        t_c1_1 = time.perf_counter()
        c1_assoc_ms = (t_c1_1 - t_c1_0) * 1000.0
        t_c1_assoc_list.append(c1_assoc_ms)

        # 2. Sequential 6-camera Depth Anything V2 Metric Outdoor Small inference (4GB VRAM safe)
        depth_raw_by_cam: dict[str, np.ndarray] = {}
        K_work_by_cam: dict[str, np.ndarray] = {}
        frame_depth_ms = 0.0
        frame_any_cache = False
        frame_has_cold = False

        for ch in CAMERA_CHANNELS:
            cam_sd = cam_map[ch]
            img_bgr = cam_imgs[ch]
            if cam_sd is None or img_bgr is None:
                continue
            cache_key = f"{scene.name}_kf{i:03d}_{ch}_{cam_sd.token[:12]}"
            d_out = depth_estimator.predict(img_bgr, cache_key=cache_key)
            depth_raw_by_cam[ch] = d_out.depth_z_m
            assert cam_sd.calibrated_sensor.camera_intrinsic is not None
            K_work_by_cam[ch] = scale_intrinsics(
                cam_sd.calibrated_sensor.camera_intrinsic,
                cam_sd.width,
                cam_sd.height,
                d_out.work_size_hw[1],
                d_out.work_size_hw[0],
            )
            frame_depth_ms += d_out.inference_ms
            frame_any_cache = frame_any_cache or d_out.from_cache
            frame_has_cold = frame_has_cold or d_out.is_cold_start

        if frame_any_cache:
            t_depth_6cam_cached.append(frame_depth_ms)
        elif not frame_has_cold:
            t_depth_6cam_online.append(frame_depth_ms)

        # 3. C2b (Privileged diagnostic): Per-camera LiDAR alignment on disjoint fit anchors + held-out eval
        t_al0 = time.perf_counter()
        pts_lidar_global_all = transform_points(lidar_sd.T_global_from_sensor, pts_lidar)
        depth_aligned_by_cam: dict[str, np.ndarray] = {}
        kf_align_params: dict[str, Any] = {}
        kf_eval: dict[str, Any] = {}

        for ch in CAMERA_CHANNELS:
            cam_sd = cam_map[ch]
            if cam_sd is None or ch not in depth_raw_by_cam:
                continue
            d_aln, al_p, ev_r = _align_and_evaluate_camera_depth(
                depth_raw=depth_raw_by_cam[ch],
                K_work=K_work_by_cam[ch],
                cam_sd=cam_sd,
                pts_lidar_global=pts_lidar_global_all,
                df_cfg=df_cfg,
                la_cfg=la_cfg,
                al_cfg=al_cfg,
            )
            depth_aligned_by_cam[ch] = d_aln
            kf_align_params[ch] = al_p

            zp_er, zp_ea, zl_e, zp_br, zp_ba, zl_b = ev_r.pop("_raw_eval_arrays")
            if zl_e.size > 0:
                agg_raw_int.append(zp_er)
                agg_aln_int.append(zp_ea)
                agg_gt_int.append(zl_e)
            if zl_b.size > 0:
                agg_raw_bnd.append(zp_br)
                agg_aln_bnd.append(zp_ba)
                agg_gt_bnd.append(zl_b)
            kf_eval[ch] = ev_r

            heldout_csv_rows.append(
                {
                    "frame_idx": i,
                    "channel": ch,
                    "dt_rgb_lidar_ms": cam_meta[ch]["dt_vs_target_ms"],
                    "align_method": al_p["method"],
                    "scale": al_p["scale"],
                    "shift_m": al_p["shift_m"],
                    "fit_anchors": ev_r["fit_anchors"],
                    "heldout_interior_anchors": ev_r["heldout_interior_anchors"],
                    "boundary_anchors": ev_r["boundary_anchors"],
                    "c2a_abs_rel": ev_r["c2a_raw_heldout_interior"]["abs_rel"],
                    "c2a_mae_m": ev_r["c2a_raw_heldout_interior"]["mae_m"],
                    "c2a_rmse_m": ev_r["c2a_raw_heldout_interior"]["rmse_m"],
                    "c2a_delta1": ev_r["c2a_raw_heldout_interior"]["delta1"],
                    "c2b_abs_rel": ev_r["c2b_aligned_heldout_interior"]["abs_rel"],
                    "c2b_mae_m": ev_r["c2b_aligned_heldout_interior"]["mae_m"],
                    "c2b_rmse_m": ev_r["c2b_aligned_heldout_interior"]["rmse_m"],
                    "c2b_delta1": ev_r["c2b_aligned_heldout_interior"]["delta1"],
                    "c2a_bnd_abs_rel": ev_r["c2a_raw_boundary"]["abs_rel"],
                    "c2b_bnd_abs_rel": ev_r["c2b_aligned_boundary"]["abs_rel"],
                }
            )
        t_al1 = time.perf_counter()
        c2b_align_ms = (t_al1 - t_al0) * 1000.0
        t_c2b_align_list.append(c2b_align_ms)

        alignment_params_all[f"kf_{i:03d}"] = kf_align_params
        heldout_eval_all[f"kf_{i:03d}"] = kf_eval

        # 4. Unproject C2a (raw) and C2b (aligned) to Global
        T_global_from_ego = lidar_sd.ego_pose.T_global_from_ego
        t_u0 = time.perf_counter()
        bundle_c2a, disc_c2a = unproject_dense_depth_to_global(
            variant="C2a",
            depth_maps_by_cam=depth_raw_by_cam,
            cam_samples=cam_map,
            cam_images_bgr=cam_imgs,
            T_global_from_ego_target=T_global_from_ego,
            ground_normal_ego=gp_state.normal,
            ground_d_ego=gp_state.d,
            ego_bbox=ego_bbox,
            min_depth_m=float(df_cfg["min_depth_m"]),
            max_depth_m=float(df_cfg["max_depth_m"]),
            sky_proxy_depth_m=float(df_cfg["sky_proxy_depth_m"]),
            no_splat_rel_thresh=float(df_cfg["discontinuity_no_splat_rel"]),
            drop_rel_thresh=float(df_cfg["discontinuity_drop_rel"]),
            ego_self_margin_m=float(df_cfg["ego_self_margin_m"]),
            camera_channels=CAMERA_CHANNELS,
        )
        t_u1 = time.perf_counter()
        c2a_unproj_ms = (t_u1 - t_u0) * 1000.0
        t_c2a_unproj_list.append(c2a_unproj_ms)

        t_u2 = time.perf_counter()
        bundle_c2b, disc_c2b = unproject_dense_depth_to_global(
            variant="C2b",
            depth_maps_by_cam=depth_aligned_by_cam,
            cam_samples=cam_map,
            cam_images_bgr=cam_imgs,
            T_global_from_ego_target=T_global_from_ego,
            ground_normal_ego=gp_state.normal,
            ground_d_ego=gp_state.d,
            ego_bbox=ego_bbox,
            min_depth_m=float(df_cfg["min_depth_m"]),
            max_depth_m=float(df_cfg["max_depth_m"]),
            sky_proxy_depth_m=float(df_cfg["sky_proxy_depth_m"]),
            no_splat_rel_thresh=float(df_cfg["discontinuity_no_splat_rel"]),
            drop_rel_thresh=float(df_cfg["discontinuity_drop_rel"]),
            ego_self_margin_m=float(df_cfg["ego_self_margin_m"]),
            camera_channels=CAMERA_CHANNELS,
        )
        t_u3 = time.perf_counter()
        c2b_unproj_ms = (t_u3 - t_u2) * 1000.0
        t_c2b_unproj_list.append(c2b_unproj_ms)

        # 5. Multi-camera overlap depth consistency (C2a vs C2b)
        valid_int_c2a = {
            ch: validate_depth_map(depth_raw_by_cam[ch], float(df_cfg["min_depth_m"]), float(mc_cfg["max_depth_m"]))
            & (~disc_c2a[ch]["no_splat_mask"])
            for ch in depth_raw_by_cam
        }
        valid_int_c2b = {
            ch: validate_depth_map(depth_aligned_by_cam[ch], float(df_cfg["min_depth_m"]), float(mc_cfg["max_depth_m"]))
            & (~disc_c2b[ch]["no_splat_mask"])
            for ch in depth_aligned_by_cam
        }
        multicam_consistency_all[f"kf_{i:03d}"] = {
            "C2a_raw": compute_multicam_depth_consistency(
                depth_raw_by_cam, valid_int_c2a, K_work_by_cam, cam_map,
                stride_px=int(mc_cfg["stride_px"]),
                max_depth_m=float(mc_cfg["max_depth_m"]),
                consistent_rel_thresh=float(mc_cfg["consistent_rel_thresh"]),
            ),
            "C2b_aligned": compute_multicam_depth_consistency(
                depth_aligned_by_cam, valid_int_c2b, K_work_by_cam, cam_map,
                stride_px=int(mc_cfg["stride_px"]),
                max_depth_m=float(mc_cfg["max_depth_m"]),
                consistent_rel_thresh=float(mc_cfg["consistent_rel_thresh"]),
            ),
        }

        if i in export_visual_kfs:
            cv2.imwrite(
                str(disc_dir / f"kf_{i:03d}_c2a_discontinuities.jpg"),
                colorize_discontinuity_grid(disc_c2a),
                [cv2.IMWRITE_JPEG_QUALITY, 92],
            )
            cv2.imwrite(
                str(disc_dir / f"kf_{i:03d}_c2b_discontinuities.jpg"),
                colorize_discontinuity_grid(disc_c2b),
                [cv2.IMWRITE_JPEG_QUALITY, 92],
            )

        # 6. Render B1, C1, C2a, C2b at 2.2m, 2.6m, 3.2m
        frame_by_height: dict[float, tuple[Any, Any, Any, Any]] = {}
        for h in heights_m:
            T_ego_from_chase = build_chase_camera_ego_pose(
                height_above_ground_m=h,
                z_ground_ego_m=gp_state.z_ground_ego_m,
                back_dist_m=float(cc_cfg["back_dist_m"]),
                lookahead_dist_m=float(cc_cfg["lookahead_dist_m"]),
                target_height_above_ground_m=float(cc_cfg["target_height_above_ground_m"]),
                lateral_offset_m=float(cc_cfg.get("lateral_offset_m", 0.0)),
            )

            res_b1 = bowl_renderer.render(
                baseline="B1",
                T_global_from_ego_target=T_global_from_ego,
                T_ego_from_chase=T_ego_from_chase,
                ground_normal_ego=gp_state.normal,
                ground_d_ego=gp_state.d,
                source_cameras=cam_map,
                source_images_bgr=cam_imgs,
            )
            res_c1 = point_renderer.render(
                bundle=bundle_c1,
                T_global_from_ego_target=T_global_from_ego,
                T_ego_from_chase=T_ego_from_chase,
                ground_normal_ego=gp_state.normal,
                ground_d_ego=gp_state.d,
                max_splat_radius_px=int(sp_cfg["c1_max_radius_px"]),
            )
            res_c2a = point_renderer.render(
                bundle=bundle_c2a,
                T_global_from_ego_target=T_global_from_ego,
                T_ego_from_chase=T_ego_from_chase,
                ground_normal_ego=gp_state.normal,
                ground_d_ego=gp_state.d,
                max_splat_radius_px=int(sp_cfg["c2_max_radius_px"]),
            )
            res_c2b = point_renderer.render(
                bundle=bundle_c2b,
                T_global_from_ego_target=T_global_from_ego,
                T_ego_from_chase=T_ego_from_chase,
                ground_normal_ego=gp_state.normal,
                ground_d_ego=gp_state.d,
                max_splat_radius_px=int(sp_cfg["c2_max_radius_px"]),
            )
            frame_by_height[h] = (res_b1, res_c1, res_c2a, res_c2b)

            t_render_by_variant["B1"].append(res_b1.timings_ms["render_total_ms"])
            t_render_by_variant["C1"].append(res_c1.timings_ms["render_total_ms"])
            t_render_by_variant["C2a"].append(res_c2a.timings_ms["render_total_ms"])
            t_render_by_variant["C2b"].append(res_c2b.timings_ms["render_total_ms"])

            # Record comparable coverage rows for B1, C1, C2a, C2b
            coverage_rows.append(
                {
                    "frame_idx": i,
                    "variant": "B1",
                    "privileged_input": "lidar_ground_only",
                    "height_m": h,
                    "ground_source": gp_state.source,
                    "ego_pixel_ratio": round(res_b1.metrics["ego_pixel_ratio"], 6),
                    "raw_point_support_ratio_non_ego": round(res_b1.metrics["ground_supported_textured_ratio_non_ego"], 6),
                    "splat_coverage_ratio_non_ego": round(res_b1.metrics["texture_available_ratio_non_ego"], 6),
                    "splat_expansion_delta_non_ego": round(res_b1.metrics["assumed_bowl_textured_ratio_non_ego"], 6),
                    "unknown_ratio_non_ego": round(res_b1.metrics["unknown_ratio_non_ego"], 6),
                    "sky_proxy_observed_ratio_non_ego": 0.0,
                    "sky_proxy_unknown_above_horizon_ratio_non_ego": 0.0,
                    "non_sky_proxy_splat_coverage_ratio": round(res_b1.metrics["texture_available_ratio_non_ego"], 6),
                    "below_horizon_splat_coverage_ratio": 0.0,
                    "render_ms": round(res_b1.timings_ms["render_total_ms"], 3),
                }
            )
            for vname, priv_lbl, r_pt in (
                ("C1", "lidar_sparse_32beam", res_c1),
                ("C2a", "lidar_ground_only", res_c2a),
                ("C2b", "lidar_depth_alignment", res_c2b),
            ):
                m = r_pt.metrics
                coverage_rows.append(
                    {
                        "frame_idx": i,
                        "variant": vname,
                        "privileged_input": priv_lbl,
                        "height_m": h,
                        "ground_source": gp_state.source,
                        "ego_pixel_ratio": round(m["ego_pixel_ratio"], 6),
                        "raw_point_support_ratio_non_ego": round(m["raw_point_support_ratio_non_ego"], 6),
                        "splat_coverage_ratio_non_ego": round(m["splat_coverage_ratio_non_ego"], 6),
                        "splat_expansion_delta_non_ego": round(m["splat_expansion_delta_non_ego"], 6),
                        "unknown_ratio_non_ego": round(m["unknown_ratio_non_ego"], 6),
                        "sky_proxy_observed_ratio_non_ego": round(m["sky_proxy_observed_ratio_non_ego"], 6),
                        "sky_proxy_unknown_above_horizon_ratio_non_ego": round(m["sky_proxy_unknown_above_horizon_ratio_non_ego"], 6),
                        "non_sky_proxy_splat_coverage_ratio": round(m["non_sky_proxy_splat_coverage_ratio"], 6),
                        "below_horizon_splat_coverage_ratio": round(m["below_horizon_splat_coverage_ratio"], 6),
                        "render_ms": round(r_pt.timings_ms["render_total_ms"], 3),
                    }
                )

            if i in export_visual_kfs and abs(h - primary_h) < 1e-6:
                htag = f"h_{h:.1f}".replace(".", "p")
                comp_img = build_gate_c_comparison_grid(res_b1, res_c1, res_c2a, res_c2b, i, h)
                cv2.imwrite(
                    str(comp_dir / f"kf_{i:03d}_{htag}_b1_c1_c2a_c2b.jpg"),
                    comp_img,
                    [cv2.IMWRITE_JPEG_QUALITY, 92],
                )
                for vname, r_pt in (("c1", res_c1), ("c2a", res_c2a), ("c2b", res_c2b)):
                    save_point_render_maps(r_pt, maps_dir / vname / htag, i, save_depth_npy=True)
                    cv2.imwrite(str(renders_dir / f"kf_{i:03d}_{vname}_{htag}_rgb.png"), r_pt.rgb_bgr)
                    np.save(renders_dir / f"kf_{i:03d}_{vname}_{htag}_depth_z_m.npy", r_pt.depth_z_m)

        if i in export_visual_kfs:
            hgrid = build_gate_c_height_grid(frame_by_height, i)
            cv2.imwrite(
                str(comp_dir / f"kf_{i:03d}_all_heights_b1_c1_c2a_c2b.jpg"),
                hgrid,
                [cv2.IMWRITE_JPEG_QUALITY, 92],
            )

        processed_count += 1
        print(
            f"[Gate C | {mode}] Done KF{i:03d} ({processed_count}/{len(eval_kf_set)}) | "
            f"depth_6cam={frame_depth_ms:.1f}ms ({'CACHED' if frame_any_cache else 'ONLINE'})"
        )

    # --- Aggregate independent held-out LiDAR depth metrics ---
    overall_heldout_c2a = compute_depth_error_metrics(
        np.concatenate(agg_raw_int) if agg_raw_int else np.array([]),
        np.concatenate(agg_gt_int) if agg_gt_int else np.array([]),
    )
    overall_heldout_c2b = compute_depth_error_metrics(
        np.concatenate(agg_aln_int) if agg_aln_int else np.array([]),
        np.concatenate(agg_gt_int) if agg_gt_int else np.array([]),
    )
    overall_bnd_c2a = compute_depth_error_metrics(
        np.concatenate(agg_raw_bnd) if agg_raw_bnd else np.array([]),
        np.concatenate(agg_gt_bnd) if agg_gt_bnd else np.array([]),
    )
    overall_bnd_c2b = compute_depth_error_metrics(
        np.concatenate(agg_aln_bnd) if agg_aln_bnd else np.array([]),
        np.concatenate(agg_gt_bnd) if agg_gt_bnd else np.array([]),
    )

    # Aggregate multi-camera depth consistency across frames
    def _agg_mc(key: str) -> dict[str, float | int | None]:
        abs_m = [v[key]["overall"]["median_abs_diff_m"] for v in multicam_consistency_all.values() if v[key]["overall"]["median_abs_diff_m"] is not None]
        rel_m = [v[key]["overall"]["abs_rel_diff"] for v in multicam_consistency_all.values() if v[key]["overall"]["abs_rel_diff"] is not None]
        pct_m = [v[key]["overall"]["pct_within_10pct"] for v in multicam_consistency_all.values() if v[key]["overall"]["pct_within_10pct"] is not None]
        tot_px = sum(int(v[key]["overall"]["total_overlap_pixels"]) for v in multicam_consistency_all.values())
        return {
            "total_overlap_pixels": tot_px,
            "mean_median_abs_diff_m": round(float(np.mean(abs_m)), 4) if abs_m else None,
            "mean_abs_rel_diff": round(float(np.mean(rel_m)), 5) if rel_m else None,
            "mean_pct_within_10pct": round(float(np.mean(pct_m)), 2) if pct_m else None,
        }

    mc_summary = {
        "C2a_raw": _agg_mc("C2a_raw"),
        "C2b_aligned": _agg_mc("C2b_aligned"),
    }

    # --- Write CSV & JSON artifacts ---
    with (out_dir / "coverage_stats.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(coverage_rows[0].keys()))
        w.writeheader()
        w.writerows(coverage_rows)

    with (out_dir / "heldout_depth_eval.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(heldout_csv_rows[0].keys()))
        w.writeheader()
        w.writerows(heldout_csv_rows)

    (out_dir / "depth_alignment_params.json").write_text(json.dumps(alignment_params_all, indent=2), encoding="utf-8")
    (out_dir / "heldout_depth_eval.json").write_text(
        json.dumps(
            {
                "evaluation_protocol": (
                    "Disjoint spatially separated checkerboard split with guard band on interior non-occluded LiDAR anchors. "
                    "Alignment (C2b) fitted ONLY on fit_anchors; metrics reported ONLY on untouched held-out anchors."
                ),
                "overall_heldout_interior": {"C2a_raw": overall_heldout_c2a, "C2b_aligned": overall_heldout_c2b},
                "overall_discontinuity_boundary": {"C2a_raw": overall_bnd_c2a, "C2b_aligned": overall_bnd_c2b},
                "per_keyframe": heldout_eval_all,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (out_dir / "multicam_consistency.json").write_text(
        json.dumps({"summary": mc_summary, "per_keyframe": multicam_consistency_all}, indent=2), encoding="utf-8"
    )
    (out_dir / "sensor_provenance.json").write_text(json.dumps(sensor_provenance_all, indent=2), encoding="utf-8")

    telemetry = depth_estimator.get_telemetry()
    (out_dir / "gpu_memory_report.json").write_text(json.dumps(telemetry, indent=2), encoding="utf-8")

    mean_io = float(np.mean(t_io_list)) if t_io_list else 0.0
    mean_gp = float(np.mean(t_gp_list)) if t_gp_list else 0.0
    mean_d6_online = float(np.mean(t_depth_6cam_online)) if t_depth_6cam_online else None
    mean_c1_a = float(np.mean(t_c1_assoc_list)) if t_c1_assoc_list else 0.0
    mean_c2a_u = float(np.mean(t_c2a_unproj_list)) if t_c2a_unproj_list else 0.0
    mean_c2b_al = float(np.mean(t_c2b_align_list)) if t_c2b_align_list else 0.0
    mean_c2b_u = float(np.mean(t_c2b_unproj_list)) if t_c2b_unproj_list else 0.0

    def _e2e_ms(extra_ms: float | None, render_mean: float) -> float | None:
        if extra_ms is None:
            return None
        return round(mean_io + mean_gp + extra_ms + render_mean, 3)

    mean_r = {k: float(np.mean(v)) if v else 0.0 for k, v in t_render_by_variant.items()}
    c2a_online_e2e = _e2e_ms((mean_d6_online + mean_c2a_u) if mean_d6_online is not None else None, mean_r["C2a"])
    c2b_online_e2e = _e2e_ms((mean_d6_online + mean_c2b_al + mean_c2b_u) if mean_d6_online is not None else None, mean_r["C2b"])
    c1_e2e = _e2e_ms(mean_c1_a, mean_r["C1"])

    timing_report = {
        "mode": mode,
        "evaluated_keyframes": len(eval_kf_set),
        "cache_warning": (
            "DIAGNOSTIC CACHE ENABLED: cached rendering FPS must NOT be reported as online reconstruction FPS."
            if use_cache
            else "Online depth inference measured (no depth cache used)."
        ),
        "cold_start": telemetry["cold_start"],
        "warm_single_camera_depth_inference": telemetry["warm_single_camera_inference"],
        "warm_6cam_depth_inference_online": _stats(t_depth_6cam_online),
        "shared_stages": {
            "io_ms": _stats(t_io_list),
            "causal_ground_ransac_ms": _stats(t_gp_list),
        },
        "geometry_stages": {
            "c1_lidar_rgb_association_ms": _stats(t_c1_assoc_list),
            "c2a_unproject_6cam_ms": _stats(t_c2a_unproj_list),
            "c2b_lidar_alignment_6cam_ms": _stats(t_c2b_align_list),
            "c2b_unproject_6cam_ms": _stats(t_c2b_unproj_list),
        },
        "render_only_per_view": {k: _stats(v) for k, v in t_render_by_variant.items()},
        "end_to_end_online_single_view_ms": {
            "C1_privileged_lidar": c1_e2e,
            "C2a_warm_online": c2a_online_e2e,
            "C2b_warm_online_privileged": c2b_online_e2e,
        },
        "implied_warm_online_fps": {
            "C1_privileged_lidar": round(1000.0 / c1_e2e, 2) if c1_e2e else None,
            "C2a_warm_online": round(1000.0 / c2a_online_e2e, 2) if c2a_online_e2e else None,
            "C2b_warm_online_privileged": round(1000.0 / c2b_online_e2e, 2) if c2b_online_e2e else None,
        },
    }
    (out_dir / "timing_report.json").write_text(json.dumps(timing_report, indent=2), encoding="utf-8")

    # Aggregate coverage table
    agg_cov: dict[str, dict[str, float]] = {}
    for vname in ("B1", "C1", "C2a", "C2b"):
        for h in heights_m:
            sub = [r for r in coverage_rows if r["variant"] == vname and abs(float(r["height_m"]) - h) < 1e-6]
            k = f"{vname}_h_{h:.1f}"
            agg_cov[k] = {
                "ego_pct": round(100.0 * float(np.mean([r["ego_pixel_ratio"] for r in sub])), 2),
                "raw_support_pct": round(100.0 * float(np.mean([r["raw_point_support_ratio_non_ego"] for r in sub])), 2),
                "splat_coverage_pct": round(100.0 * float(np.mean([r["splat_coverage_ratio_non_ego"] for r in sub])), 2),
                "unknown_pct": round(100.0 * float(np.mean([r["unknown_ratio_non_ego"] for r in sub])), 2),
                "sky_proxy_obs_pct": round(100.0 * float(np.mean([r["sky_proxy_observed_ratio_non_ego"] for r in sub])), 2),
                "non_sky_splat_pct": round(100.0 * float(np.mean([r["non_sky_proxy_splat_coverage_ratio"] for r in sub])), 2),
                "below_horizon_splat_pct": round(100.0 * float(np.mean([r["below_horizon_splat_coverage_ratio"] for r in sub])), 2),
            }

    summary_doc = {
        "gate": "Gate C — Single-Frame Depth Reprojection (C1 Sparse LiDAR, C2a Metric Depth, C2b LiDAR-Aligned)",
        "mode": mode,
        "scene_name": scene.name,
        "evaluated_keyframes": sorted(eval_kf_set),
        "primary_height_m": primary_h,
        "scientific_controls": {
            "depth_model_id": dm_cfg["model_id"],
            "metric_optical_axis_z_depth": True,
            "causal_ground_plane": True,
            "causal_sensor_selection": causal_sensors,
            "c2b_is_privileged_diagnostic_not_camera_only": True,
            "disjoint_spatially_separated_heldout_anchors": True,
            "ego_excluded_identical_to_gate_b": True,
            "sky_reported_separately_without_altering_denominator": True,
            "inpainting_used": False,
            "temporal_fusion_used": False,
        },
        "coverage_summary_non_ego_pct": agg_cov,
        "heldout_depth_accuracy": {
            "interior": {"C2a_raw": overall_heldout_c2a, "C2b_aligned": overall_heldout_c2b},
            "discontinuity_boundary": {"C2a_raw": overall_bnd_c2a, "C2b_aligned": overall_bnd_c2b},
        },
        "multicam_depth_consistency": mc_summary,
        "timing_summary": timing_report["end_to_end_online_single_view_ms"],
        "gpu_memory": telemetry,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary_doc, indent=2), encoding="utf-8")

    lines = [
        "======================================================================================",
        f"OPEN REALITY VIEW — PHASE 1.5 / GATE C: SINGLE-FRAME DEPTH REPROJECTION ({mode.upper()})",
        "======================================================================================",
        f"Scene               : {scene.name} | Evaluated KFs: {len(eval_kf_set)} ({sorted(eval_kf_set)[:6]}{'...' if len(eval_kf_set)>6 else ''})",
        f"Depth Model         : {dm_cfg['model_id']} | device={telemetry['device']} (fp16={telemetry['fp16_active']})",
        f"GPU / VRAM          : {telemetry['gpu_name']} | peak_alloc={telemetry['peak_vram_allocated_mb']:.1f}MB / peak_res={telemetry['peak_vram_reserved_mb']:.1f}MB (total={telemetry['gpu_total_vram_mb']:.0f}MB)",
        "Controls            : Causal sensors & ground | Ego excluded (same denom as Gate B) | C2b=PRIVILEGED diagnostic | No inpainting/temporal fusion",
        "",
        "--- 1. Coverage Summary (Primary denominator = ALL non-ego pixels, identical to Gate B) ---",
        f"  {'Config':<11} | {'Ego%':>5} | {'Raw1px%':>7} | {'Splat%':>7} | {'Unk%':>6} | {'SkyObs%':>7} | {'NonSkySpl%':>10} | {'BelowHor%':>9}",
        "  " + "-" * 80,
    ]
    for h in heights_m:
        for vname in ("B1", "C1", "C2a", "C2b"):
            k = f"{vname}_h_{h:.1f}"
            c = agg_cov[k]
            lines.append(
                f"  {k:<11} | {c['ego_pct']:5.1f} | {c['raw_support_pct']:7.2f} | {c['splat_coverage_pct']:7.2f} | "
                f"{c['unknown_pct']:6.2f} | {c['sky_proxy_obs_pct']:7.2f} | {c['non_sky_splat_pct']:10.2f} | {c['below_horizon_splat_pct']:9.2f}"
            )
        lines.append("  " + "-" * 80)

    lines += [
        "",
        "--- 2. Independent Held-Out LiDAR Optical Z-Depth Accuracy (Disjoint Spatial Split) ---",
        f"  Interior Held-Out (n={overall_heldout_c2a['count']}):",
        f"    C2a (Raw Metric)     : AbsRel={overall_heldout_c2a['abs_rel']} | MAE={overall_heldout_c2a['mae_m']}m | RMSE={overall_heldout_c2a['rmse_m']}m | delta1={overall_heldout_c2a['delta1']} | med(pred/gt)={overall_heldout_c2a['median_pred_over_gt']}",
        f"    C2b (LiDAR-Aligned)  : AbsRel={overall_heldout_c2b['abs_rel']} | MAE={overall_heldout_c2b['mae_m']}m | RMSE={overall_heldout_c2b['rmse_m']}m | delta1={overall_heldout_c2b['delta1']} | med(pred/gt)={overall_heldout_c2b['median_pred_over_gt']}",
        f"  Discontinuity/Async Boundary Anchors (n={overall_bnd_c2a['count']}, reported separately):",
        f"    C2a (Raw Metric)     : AbsRel={overall_bnd_c2a['abs_rel']} | MAE={overall_bnd_c2a['mae_m']}m | RMSE={overall_bnd_c2a['rmse_m']}m",
        f"    C2b (LiDAR-Aligned)  : AbsRel={overall_bnd_c2b['abs_rel']} | MAE={overall_bnd_c2b['mae_m']}m | RMSE={overall_bnd_c2b['rmse_m']}m",
        "",
        "--- 3. Multi-Camera Overlap Depth Consistency (6 Adjacent Camera Pairs) ---",
        f"  C2a (Raw Metric)       : overlap_px={mc_summary['C2a_raw']['total_overlap_pixels']} | med_abs={mc_summary['C2a_raw']['mean_median_abs_diff_m']}m | AbsRel={mc_summary['C2a_raw']['mean_abs_rel_diff']} | <=10%={mc_summary['C2a_raw']['mean_pct_within_10pct']}%",
        f"  C2b (LiDAR-Aligned)    : overlap_px={mc_summary['C2b_aligned']['total_overlap_pixels']} | med_abs={mc_summary['C2b_aligned']['mean_median_abs_diff_m']}m | AbsRel={mc_summary['C2b_aligned']['mean_abs_rel_diff']} | <=10%={mc_summary['C2b_aligned']['mean_pct_within_10pct']}%",
        "",
        "--- 4. Timing Report (Cold Start vs. Warm Online Inference) ---",
        f"  Cold start             : load={telemetry['cold_start']['model_load_ms']}ms + first_cam={telemetry['cold_start']['first_camera_inference_ms']}ms",
        f"  Warm depth (1 cam)     : mean={telemetry['warm_single_camera_inference']['mean_ms']}ms | Warm 6-cam online mean={timing_report['warm_6cam_depth_inference_online']['mean_ms']}ms",
        f"  Shared I/O={mean_io:.1f}ms | Ground RANSAC={mean_gp:.1f}ms | C1 assoc={mean_c1_a:.1f}ms | C2a unproj={mean_c2a_u:.1f}ms | C2b align={mean_c2b_al:.1f}ms",
        f"  Render-only (1 view)   : B1={mean_r['B1']:.1f}ms | C1={mean_r['C1']:.1f}ms | C2a={mean_r['C2a']:.1f}ms | C2b={mean_r['C2b']:.1f}ms",
        f"  End-to-end warm online : C1={c1_e2e}ms ({timing_report['implied_warm_online_fps']['C1_privileged_lidar']} FPS) | C2a={c2a_online_e2e}ms ({timing_report['implied_warm_online_fps']['C2a_warm_online']} FPS) | C2b={c2b_online_e2e}ms ({timing_report['implied_warm_online_fps']['C2b_warm_online_privileged']} FPS)",
        f"  Outputs saved to       : {out_dir}",
        "======================================================================================",
    ]
    summary_txt = "\n".join(lines) + "\n"
    (out_dir / "summary.txt").write_text(summary_txt, encoding="utf-8")
    print(summary_txt)
    return out_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gate C: Single-frame Depth Reprojection (C1, C2a, C2b vs B1).")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--dataroot", type=str, default=None)
    parser.add_argument("--scene", type=str, default=None)
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--use_depth_cache", action="store_true", help="Diagnostic only: load cached depth maps if present")
    parser.add_argument("--save_depth_cache", action="store_true", help="Diagnostic only: save predicted depth maps to cache")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    run_gate_c(
        cfg=cfg,
        mode=args.mode,
        dataroot_override=args.dataroot,
        scene_override=args.scene,
        out_dir_override=args.out_dir,
        use_cache_override=True if args.use_depth_cache else None,
        save_cache_override=True if args.save_depth_cache else None,
    )


if __name__ == "__main__":
    main()