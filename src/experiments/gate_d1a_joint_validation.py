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
from src.experiments.gate_c5_depth_benchmark import (
    DynamicBoxLabeler,
    build_shared_lidar_anchors,
    sample_depth_at_anchors,
)
from src.experiments.gate_d0_temporal_fusion import _build_d0_progression_grid, _stride_bundle
from src.geometry.depth import compute_depth_error_metrics, scale_intrinsics
from src.geometry.ground_plane import CausalGroundPlaneTracker, estimate_local_ground_plane
from src.geometry.projection import (
    REGION_GROUND_SUPPORTED,
    EgoBBox,
    generate_chase_camera_rays,
    intersect_rays_flat_ground,
)
from src.geometry.reprojection import unproject_dense_depth_to_global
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
from src.models.depth_anything import MetricDepthEstimator
from src.models.unidepth import UniDepthV2Estimator
from src.rendering.point_renderer import PointCloudRenderer


def compute_visibility_aware_eligible_holes(
    hole_ground_pts_global: np.ndarray,
    past_cam_records: list[dict[str, SensorSampleData | None]],
    past_depth_maps: list[dict[str, np.ndarray]],
    cam_channels: tuple[str, ...],
    min_depth_m: float = 0.5,
    max_depth_m: float = 45.0,
    vis_abs_tol_m: float = 0.50,
    vis_rel_tol: float = 0.10,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Separate past frustum intersection from actual depth-verified past visibility:
      - frustum_seen[m]: True iff 3D ground hole point fell inside >=1 past camera frustum in [t-K, t-1].
      - vis_seen[m]    : True iff frustum_seen AND at the projected pixel (u, v) in that past depth map,
                         the point was NOT occluded by a closer surface:
                         `z_pt <= z_past_depth[v, u] + max(vis_abs_tol_m, vis_rel_tol * z_pt)`.
    """
    m = int(hole_ground_pts_global.shape[0])
    if m == 0 or not past_cam_records:
        z = np.zeros(m, dtype=bool)
        return z, z.copy()

    frustum_seen = np.zeros(m, dtype=bool)
    vis_seen = np.zeros(m, dtype=bool)

    for cam_map, d_map in zip(past_cam_records, past_depth_maps):
        rem_vis = np.nonzero(~vis_seen)[0]
        if rem_vis.size == 0:
            break
        pts_rem = hole_ground_pts_global[rem_vis]

        for ch in cam_channels:
            sd = cam_map.get(ch)
            d_past = d_map.get(ch)
            if sd is None or d_past is None:
                continue
            K_orig = sd.calibrated_sensor.camera_intrinsic
            assert K_orig is not None
            H_w, W_w = d_past.shape
            K_w = scale_intrinsics(K_orig, sd.width, sd.height, W_w, H_w)

            T_c_g = invert_se3(sd.T_global_from_sensor)
            pc = transform_points(T_c_g, pts_rem)
            zc = pc[:, 2]
            ok_z = (zc >= float(min_depth_m)) & (zc <= float(max_depth_m))
            if not np.any(ok_z):
                continue

            idx_z = np.nonzero(ok_z)[0]
            u = pc[idx_z, 0] * K_w[0, 0] / zc[idx_z] + K_w[0, 2]
            v = pc[idx_z, 1] * K_w[1, 1] / zc[idx_z] + K_w[1, 2]
            ui = np.floor(u).astype(np.int32)
            vi = np.floor(v).astype(np.int32)
            inb = (ui >= 0) & (ui < W_w) & (vi >= 0) & (vi < H_w)
            if not np.any(inb):
                continue

            hit_local = idx_z[inb]
            hit_global = rem_vis[hit_local]
            frustum_seen[hit_global] = True

            z_pt = zc[hit_local]
            z_obs = d_past[vi[inb], ui[inb]].astype(np.float64)
            valid_obs = np.isfinite(z_obs) & (z_obs >= float(min_depth_m))
            tol = np.maximum(float(vis_abs_tol_m), float(vis_rel_tol) * z_pt)
            is_visible = valid_obs & (z_pt <= (z_obs + tol))
            if np.any(is_visible):
                vis_seen[hit_global[is_visible]] = True

    return frustum_seen, vis_seen


def _get_or_predict_depths(
    model_tag: str,
    scene_name: str,
    frame_records: list[dict[str, Any]],
    cam_channels: tuple[str, ...],
    estimator: Any,
    cache_dir: Path | None,
    use_cache: bool,
) -> tuple[dict[int, dict[str, np.ndarray]], int, int]:
    depths: dict[int, dict[str, np.ndarray]] = {}
    hits = misses = 0
    if cache_dir is not None and use_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)

    for fr in frame_records:
        i = fr["frame_idx"]
        d_f: dict[str, np.ndarray] = {}
        for ch in cam_channels:
            sd = fr["cam_map"][ch]
            if sd is None:
                continue
            cpath = (
                cache_dir / f"{model_tag}_{scene_name}_kf{i:03d}_{ch}_{sd.token[:12]}.npy"
                if (cache_dir is not None and use_cache)
                else None
            )
            if cpath is not None and cpath.exists():
                d_f[ch] = np.load(cpath).astype(np.float32)
                hits += 1
            else:
                img = fr["cam_imgs"][ch]
                K = sd.calibrated_sensor.camera_intrinsic
                assert K is not None
                out = estimator.predict_batch([img], [K])
                dmap = out.depths_z_m[0]
                d_f[ch] = dmap
                misses += 1
                if cpath is not None:
                    np.save(cpath, dmap.astype(np.float32))
        depths[i] = d_f
    return depths, hits, misses


def run_gate_d1a(
    cfg: dict[str, Any],
    mode: str = "smoke",
    scenes_override: list[str] | None = None,
    candidates_override: list[str] | None = None,
    dataroot_override: str | None = None,
    out_dir_override: str | None = None,
) -> Path:
    ds_cfg = cfg["dataset"]
    gp_cfg = dict(cfg["ground_plane"])
    cc_cfg = cfg["chase_camera"]
    gb_cfg = cfg["gate_b"]
    gc_cfg = cfg["gate_c"]
    c5_cfg = cfg["gate_c5"]
    d0_cfg = cfg["gate_d0"]
    d1_cfg = cfg["gate_d1a"]

    gp_cfg["causal_window_size"] = d1_cfg.get("ground_causal_window_size", 15)
    dataroot = dataroot_override or os.environ.get("ORV_NUSCENES_ROOT") or ds_cfg["dataroot"]
    out_dir = Path(out_dir_override or d1_cfg["output_dir"]).resolve()
    grids_dir = out_dir / "grids"
    for d in (out_dir, grids_dir):
        d.mkdir(parents=True, exist_ok=True)

    loader = NuScenesRawLoader(dataroot=dataroot, version=ds_cfg["version"])
    dyn_labeler = DynamicBoxLabeler(loader.meta_dir)

    calib_scene = str(d1_cfg["calibration_scene"])
    eval_scenes = list(scenes_override or d1_cfg["eval_scenes"])
    all_scenes = list(dict.fromkeys([calib_scene] + eval_scenes))
    cand_list = list(candidates_override or d1_cfg["candidates"])
    windows = sorted(int(w) for w in d1_cfg["history_windows"])
    vis_kfs = set(int(k) for k in d1_cfg["visual_keyframes"])
    fwd_cams = tuple(d1_cfg["forward_cameras"])
    h_primary = float(d1_cfg.get("primary_height_m", 2.6))
    causal_sensors = bool(d1_cfg.get("causal_sensors", True))
    work_w = int(c5_cfg["work_width"])
    work_h = int(c5_cfg["work_height"])

    cache_cfg = SurfelCacheConfig.from_dict(d0_cfg["surfel_cache"])
    nf_cfg = d0_cfg["near_field"]
    vc_cfg = d1_cfg["visibility_check"]
    locked = d1_cfg["locked_criteria"]

    intr = build_intrinsics_from_hfov(int(cc_cfg["width"]), int(cc_cfg["height"]), float(cc_cfg["hfov_deg"]))
    ego_bbox = EgoBBox.from_dict(gb_cfg["ego_bbox"])
    point_renderer = PointCloudRenderer(
        intr=intr,
        ego_bbox=ego_bbox,
        camera_channels=CAMERA_CHANNELS,
        min_target_depth_m=float(gc_cfg["depth_filtering"]["min_depth_m"]),
        max_target_depth_m=float(gc_cfg["depth_filtering"]["max_depth_m"]) + 5.0,
        z_visibility_tol_m=float(gc_cfg["splatting"]["z_visibility_tol_m"]),
    )

    # 1. Prepare all scenes (causal sensors, bounded causal ground, shared held-out LiDAR anchors)
    scene_records: dict[str, list[dict[str, Any]]] = {}
    staleness_summary: dict[str, dict[str, Any]] = {}

    for sname in all_scenes:
        scene = loader.resolve_scene(scene_name=sname)
        keyframes = loader.load_scene_keyframes(scene, channels=AUDIT_CHANNELS)
        rng = np.random.default_rng(int(gp_cfg["seed"]))
        tracker = CausalGroundPlaneTracker(gp_cfg)
        flist: list[dict[str, Any]] = []
        held_frames = 0
        max_stale_f = 0
        max_stale_s = 0.0
        max_dt_ms = 0.0

        for i, kf in enumerate(keyframes):
            lidar_sd = kf.sensors[LIDAR_CHANNEL]
            target_ts = lidar_sd.timestamp_us
            pts_lidar = loader.load_lidar_xyz(lidar_sd)
            pts_ego = transform_points(lidar_sd.calibrated_sensor.T_ego_from_sensor, pts_lidar)
            gp_state = tracker.update(target_ts, estimate_local_ground_plane(pts_ego, gp_cfg, rng))
            if gp_state.source != "causal_running_median":
                held_frames += 1
            max_stale_f = max(max_stale_f, int(gp_state.staleness_frames))
            if np.isfinite(gp_state.staleness_s):
                max_stale_s = max(max_stale_s, float(gp_state.staleness_s))

            if causal_sensors:
                cam_map, cam_meta = loader.resolve_causal_sensors_for_keyframe(kf, target_ts, CAMERA_CHANNELS)
            else:
                cam_map = {ch: kf.sensors[ch] for ch in CAMERA_CHANNELS}
                cam_meta = {
                    ch: {"dt_vs_target_ms": round(float(kf.sensors[ch].timestamp_us - target_ts) / 1000.0, 3), "step_delta": 0}
                    for ch in CAMERA_CHANNELS
                }
            for ch in CAMERA_CHANNELS:
                if cam_meta[ch]["dt_vs_target_ms"] is not None:
                    max_dt_ms = max(max_dt_ms, abs(float(cam_meta[ch]["dt_vs_target_ms"])))

            cam_imgs = {ch: (loader.load_camera_image_bgr(sd) if sd is not None else None) for ch, sd in cam_map.items()}
            pts_g = transform_points(lidar_sd.T_global_from_sensor, pts_lidar)
            dyn_flags = dyn_labeler.tag_points_global(kf.sample_token, pts_g)

            anchors_by_cam = {}
            for ch in CAMERA_CHANNELS:
                sd = cam_map[ch]
                if sd is None:
                    continue
                anchors_by_cam[ch] = build_shared_lidar_anchors(
                    sname, i, kf.sample_token, sd, float(cam_meta[ch]["dt_vs_target_ms"]),
                    pts_g, dyn_flags, work_w, work_h,
                    gc_cfg["lidar_association"], gc_cfg["alignment_c2b"], c5_cfg["eval"],
                )

            flist.append(
                {
                    "frame_idx": i,
                    "kf": kf,
                    "lidar_sd": lidar_sd,
                    "target_ts": target_ts,
                    "pts_lidar_global": pts_g,
                    "gp_state": gp_state,
                    "cam_map": cam_map,
                    "cam_imgs": cam_imgs,
                    "anchors_by_cam": anchors_by_cam,
                }
            )
        scene_records[sname] = flist
        staleness_summary[sname] = {
            "num_frames": len(flist),
            "ground_held_frames": held_frames,
            "max_ground_staleness_frames": max_stale_f,
            "max_ground_staleness_s": round(max_stale_s, 3),
            "max_sensor_abs_dt_ms": round(max_dt_ms, 3),
        }
        print(f"[Gate D1-A] Prepared {sname}: {len(flist)} KFs | ground_held={held_frames}, max_stale={max_stale_s:.2f}s")

    # 2. Obtain depth maps per required backbone (quality-only cache allowed)
    use_d_cache = bool(d1_cfg.get("use_depth_cache_for_quality_only", True))
    d_cache_dir = Path(d1_cfg["depth_cache_dir"]).resolve() if use_d_cache else None
    dm_cfg = gc_cfg["depth_model"]
    ud_cfg = c5_cfg["unidepth"]

    need_da2 = any(c.startswith("da2_518") for c in cand_list)
    need_ud_def = "unidepth_default_6cam" in cand_list
    need_ud_r0 = "unidepth_res0_3cam" in cand_list

    depths_store: dict[str, dict[str, dict[int, dict[str, np.ndarray]]]] = {}
    da2_fixed_scales: dict[str, float] = {}

    if need_da2:
        est_da2 = MetricDepthEstimator(
            model_id=str(dm_cfg["model_id"]),
            device=str(dm_cfg["device"]),
            use_fp16=True,
            input_width=int(dm_cfg["input_width"]),
            input_height=int(dm_cfg["input_height"]),
            work_width=work_w,
            work_height=work_h,
            preprocess_mode="fixed_518x294",
        )
        depths_store["da2_518_raw"] = {}
        for sname in all_scenes:
            d_s, h_c, m_c = _get_or_predict_depths(
                "da2_518", sname, scene_records[sname], CAMERA_CHANNELS, est_da2, d_cache_dir, use_d_cache
            )
            depths_store["da2_518_raw"][sname] = d_s
            print(f"[Gate D1-A] DA2 518x294 {sname}: hits={h_c}, fresh={m_c}")
        est_da2.unload()
        gc.collect()

        # Fit fixed per-camera scales STRICTLY on calibration_scene (scene-0061) fit_split non-dynamic anchors
        for ch in CAMERA_CHANNELS:
            ratios = []
            for fr in scene_records[calib_scene]:
                i = fr["frame_idx"]
                anc = fr["anchors_by_cam"][ch]
                pv, vm = sample_depth_at_anchors(depths_store["da2_518_raw"][calib_scene][i][ch], anc.uv_work)
                use = anc.is_fit_split & vm & (~anc.is_dynamic_gt)
                if np.any(use):
                    ratios.append(anc.z_lidar_m[use] / np.maximum(pv[use], 0.1))
            da2_fixed_scales[ch] = float(np.median(np.concatenate(ratios))) if ratios else 1.0

        # Apply frozen scene-0061 scales to ALL scenes (zero recalibration on scene-0103 / scene-0655)
        depths_store["da2_518_fixed"] = {
            sname: {
                i: {ch: (d * np.float32(da2_fixed_scales[ch])) for ch, d in d_f.items()}
                for i, d_f in d_s.items()
            }
            for sname, d_s in depths_store["da2_518_raw"].items()
        }
        del depths_store["da2_518_raw"]
        print(f"[Gate D1-A] Frozen DA2 518x294 scales (fitted ONLY on {calib_scene}): { {k: round(v, 5) for k, v in da2_fixed_scales.items()} }")

    if need_ud_def:
        est_ud = UniDepthV2Estimator(
            hf_model_id=str(ud_cfg["hf_model_id"]),
            hub_repo=str(ud_cfg["hub_repo"]),
            version=str(ud_cfg["version"]),
            backbone=str(ud_cfg["backbone"]),
            device=str(dm_cfg["device"]),
            use_fp16=bool(ud_cfg["use_fp16"]),
            work_height=work_h,
            work_width=work_w,
            resolution_level=None,
        )
        depths_store["unidepth_default"] = {}
        for sname in eval_scenes:
            d_s, h_c, m_c = _get_or_predict_depths(
                "unidepth_def", sname, scene_records[sname], CAMERA_CHANNELS, est_ud, d_cache_dir, use_d_cache
            )
            depths_store["unidepth_default"][sname] = d_s
            print(f"[Gate D1-A] UniDepth default {sname}: hits={h_c}, fresh={m_c}")
        est_ud.unload()
        gc.collect()

    if need_ud_r0:
        est_r0 = UniDepthV2Estimator(
            hf_model_id=str(ud_cfg["hf_model_id"]),
            hub_repo=str(ud_cfg["hub_repo"]),
            version=str(ud_cfg["version"]),
            backbone=str(ud_cfg["backbone"]),
            device=str(dm_cfg["device"]),
            use_fp16=bool(ud_cfg["use_fp16"]),
            work_height=work_h,
            work_width=work_w,
            resolution_level=0,
        )
        depths_store["unidepth_res0"] = {}
        for sname in eval_scenes:
            d_s, h_c, m_c = _get_or_predict_depths(
                "unidepth_res0", sname, scene_records[sname], fwd_cams, est_r0, d_cache_dir, use_d_cache
            )
            depths_store["unidepth_res0"][sname] = d_s
            print(f"[Gate D1-A] UniDepth res0 (3-fwd) {sname}: hits={h_c}, fresh={m_c}")
        est_r0.unload()
        gc.collect()

    cand_spec: dict[str, tuple[str, tuple[str, ...]]] = {
        "da2_518_fixed_6cam": ("da2_518_fixed", CAMERA_CHANNELS),
        "da2_518_fixed_3cam": ("da2_518_fixed", fwd_cams),
        "unidepth_default_6cam": ("unidepth_default", CAMERA_CHANNELS),
        "unidepth_res0_3cam": ("unidepth_res0", fwd_cams),
    }

    # 3. Run Joint Quality Validation (Depth Accuracy + Causal D0 Temporal Fusion + Equal-Footprint Ablation)
    frame_rows: list[dict[str, Any]] = []
    depth_acc_table: dict[tuple[str, str], dict[str, Any]] = {}

    for cname in cand_list:
        d_key, cam_set = cand_spec[cname]
        for sname in eval_scenes:
            flist = scene_records[sname]
            num_f = len(flist)
            eval_kf_set = set(k for k in vis_kfs if k < num_f) if mode == "smoke" else set(range(num_f))

            # 3a. Independent held-out LiDAR depth accuracy on active camera set
            p_all, z_all = [], []
            for fr in flist:
                i = fr["frame_idx"]
                for ch in cam_set:
                    anc = fr["anchors_by_cam"][ch]
                    pv, vm = sample_depth_at_anchors(depths_store[d_key][sname][i][ch], anc.uv_work)
                    use = anc.is_heldout_split & vm
                    if np.any(use):
                        p_all.append(pv[use])
                        z_all.append(anc.z_lidar_m[use])
            dm = compute_depth_error_metrics(np.concatenate(p_all), np.concatenate(z_all))
            depth_acc_table[(sname, cname)] = dm

            # 3b. Strictly causal temporal fusion from frame 0 -> num_f - 1
            print(f"[Gate D1-A] Running {cname} on {sname} (eval_kfs={len(eval_kf_set)}, cams={len(cam_set)})...")
            origin_global = flist[0]["lidar_sd"].ego_pose.T_global_from_ego[:3, 3].copy()
            surfel_cache = LocalSurfelCache(cache_cfg, origin_global=origin_global)

            for i, fr in enumerate(flist):
                gp_state = fr["gp_state"]
                T_g_e = fr["lidar_sd"].ego_pose.T_global_from_ego
                ego_xyz = T_g_e[:3, 3]
                target_ts = fr["target_ts"]

                d_curr_sub = {ch: depths_store[d_key][sname][i][ch] for ch in cam_set}
                cam_map_sub = {ch: fr["cam_map"][ch] for ch in cam_set}
                cam_imgs_sub = {ch: fr["cam_imgs"][ch] for ch in cam_set}

                curr_bundle, _ = unproject_dense_depth_to_global(
                    variant=cname,
                    depth_maps_by_cam=d_curr_sub,
                    cam_samples=cam_map_sub,
                    cam_images_bgr=cam_imgs_sub,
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
                    camera_channels=cam_set,
                )

                if i in eval_kf_set:
                    surfel_cache.prune(ego_xyz, i, target_ts)
                    hist_valid_mask, fs_stats = surfel_cache.reject_incompatible_historical_surfels(
                        current_depth_maps=d_curr_sub,
                        current_cam_samples=cam_map_sub,
                        current_frame_idx=i,
                    )

                    T_e_c = build_chase_camera_ego_pose(
                        height_above_ground_m=h_primary,
                        z_ground_ego_m=gp_state.z_ground_ego_m,
                        back_dist_m=float(cc_cfg["back_dist_m"]),
                        lookahead_dist_m=float(cc_cfg["lookahead_dist_m"]),
                        target_height_above_ground_m=float(cc_cfg["target_height_above_ground_m"]),
                    )
                    T_g_c = T_g_e @ T_e_c
                    res_curr = point_renderer.render(curr_bundle, T_g_e, T_e_c, gp_state.normal, gp_state.d, max_splat_radius_px=2)

                    orig_e, dirs_e = generate_chase_camera_rays(intr, T_e_c)
                    reg_nf, pts_nf_ego, _, _ = intersect_rays_flat_ground(
                        orig_e, dirs_e, gp_state.normal, gp_state.d, max_ground_range_m=float(nf_cfg["max_ground_radius_m"])
                    )
                    near_field_mask = (reg_nf == REGION_GROUND_SUPPORTED) & (~res_curr.ego_mask)
                    above_horizon_mask = (dirs_e[..., 2] > 0.0) & (~res_curr.ego_mask)

                    nf_holes_d0 = near_field_mask & (~res_curr.splat_coverage_mask)
                    hy, hx = np.nonzero(nf_holes_d0)
                    hole_pts_global = transform_points(T_g_e, pts_nf_ego[hy, hx]) if hy.size > 0 else np.zeros((0, 3))

                    chase_lidar_gt = project_lidar_gt_to_chase_camera(
                        fr["pts_lidar_global"], T_g_c, intr, res_curr.ego_mask
                    )

                    fused_vis_by_k: dict[int, FusedRenderResult] = {}
                    for k in windows:
                        if k == 0:
                            elig_vis_2d = np.zeros_like(nf_holes_d0)
                            elig_fru_cnt = 0
                            res_hist_eq = res_hist_vr = None
                            c_stats = {"cache_total_surfels": len(surfel_cache), "window_surfels_exported": 0, "max_age_frames": 0}
                        else:
                            past_cams = [flist[j]["cam_map"] for j in range(max(0, i - k), i)]
                            past_ds = [depths_store[d_key][sname][j] for j in range(max(0, i - k), i)]
                            fru_1d, vis_1d = compute_visibility_aware_eligible_holes(
                                hole_pts_global, past_cams, past_ds, cam_set,
                                min_depth_m=float(nf_cfg["eligible_min_cam_depth_m"]),
                                max_depth_m=float(nf_cfg["eligible_max_cam_depth_m"]),
                                vis_abs_tol_m=float(vc_cfg["abs_tol_m"]),
                                vis_rel_tol=float(vc_cfg["rel_tol"]),
                            )
                            elig_vis_2d = np.zeros_like(nf_holes_d0)
                            if hy.size > 0:
                                elig_vis_2d[hy, hx] = vis_1d
                            elig_fru_cnt = int(np.count_nonzero(fru_1d))

                            # 1) Equal-footprint export (NO voxel-radius enlargement)
                            hb_eq, c_stats = surfel_cache.export_window_bundle(
                                i, target_ts, k, valid_mask=hist_valid_mask, variant_name=f"D1A-eq-K{k}", use_voxel_radius=False
                            )
                            res_hist_eq = point_renderer.render(hb_eq, T_g_e, T_e_c, gp_state.normal, gp_state.d, max_splat_radius_px=2)

                            # 2) Voxel-radius export (enlarged to 0.5*voxel_size, capped at 2px) for explicit ablation
                            hb_vr, _ = surfel_cache.export_window_bundle(
                                i, target_ts, k, valid_mask=hist_valid_mask, variant_name=f"D1A-vr-K{k}", use_voxel_radius=True
                            )
                            res_hist_vr = point_renderer.render(hb_vr, T_g_e, T_e_c, gp_state.normal, gp_state.d, max_splat_radius_px=2)

                        fused_eq = fuse_current_and_history_renders(
                            f"D1A-eq-K{k}", res_curr, res_hist_eq, near_field_mask, above_horizon_mask,
                            elig_vis_2d, cache_cfg, chase_lidar_gt
                        )
                        fused_vr = (
                            fuse_current_and_history_renders(
                                f"D1A-vr-K{k}", res_curr, res_hist_vr, near_field_mask, above_horizon_mask,
                                elig_vis_2d, cache_cfg, chase_lidar_gt
                            )
                            if res_hist_vr is not None
                            else fused_eq
                        )
                        fused_vis_by_k[k] = fused_eq

                        m_eq = fused_eq.metrics
                        m_vr = fused_vr.metrics
                        frame_rows.append(
                            {
                                "scene": sname,
                                "candidate": cname,
                                "frame_idx": i,
                                "history_window_k": k,
                                "ground_staleness_s": round(gp_state.staleness_s, 3) if np.isfinite(gp_state.staleness_s) else None,
                                "cache_total_surfels": c_stats["cache_total_surfels"],
                                "freespace_rejected": fs_stats["freespace_rejected"],
                                "raw_support_ratio": round(float(m_eq["raw_point_support_ratio"]), 6),
                                "eq_splat_cov_ratio": round(float(m_eq["splat_coverage_ratio"]), 6),
                                "vr_splat_cov_ratio": round(float(m_vr["splat_coverage_ratio"]), 6),
                                "radius_induced_cov_delta_pp": round(
                                    100.0 * (float(m_vr["splat_coverage_ratio"]) - float(m_eq["splat_coverage_ratio"])), 3
                                ),
                                "curr_cov_ratio": round(float(m_eq["current_coverage_ratio"]), 6),
                                "eq_hist_rec_splat_ratio": round(float(m_eq["historical_recovered_splat_ratio"]), 6),
                                "eq_hist_rec_raw_ratio": round(float(m_eq["historical_recovered_raw_ratio"]), 6),
                                "frustum_eligible_nf_px": elig_fru_cnt,
                                "vis_eligible_nf_px": int(m_eq["near_field_eligible_holes_px"]),
                                "eq_vis_elig_nf_rec_splat": m_eq["near_field_eligible_recovered_splat_ratio"],
                                "vr_vis_elig_nf_rec_splat": m_vr["near_field_eligible_recovered_splat_ratio"],
                                "vis_elig_nf_rec_raw": m_eq["near_field_eligible_recovered_raw_ratio"],
                                "target_conflict_pct": m_eq["target_conflict_pct_of_overlap"],
                                "static_med_diff_m": m_eq["static_med_abs_diff_m"],
                                "static_within_10pct": m_eq["static_pct_within_10pct"],
                                "lidar_curr_abs_rel": m_eq["chase_lidar_curr_abs_rel"],
                                "lidar_hist_raw_abs_rel": m_eq["chase_lidar_hist_raw_abs_rel"],
                                "lidar_hist_splat_eq_abs_rel": m_eq["chase_lidar_hist_splat_abs_rel"],
                            }
                        )

                    if i in vis_kfs:
                        grid = _build_d0_progression_grid(sname, i, f"{cname}_equal_footprint", fused_vis_by_k, windows)
                        cv2.imwrite(
                            str(grids_dir / f"{sname}_kf_{i:03d}_{cname}_d1a_eq.jpg"),
                            grid,
                            [cv2.IMWRITE_JPEG_QUALITY, 92],
                        )

                ins_bundle = _stride_bundle(curr_bundle, cache_cfg.insert_stride_px)
                surfel_cache.insert(ins_bundle, frame_idx=i, timestamp_us=target_ts, ego_xyz_global=ego_xyz)

    # 4. Aggregate & evaluate LOCKED D1-A PASS/FAIL criteria
    with (out_dir / "d1a_frame_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(frame_rows[0].keys()))
        w.writeheader()
        w.writerows(frame_rows)

    def _mean(rows: list[dict[str, Any]], key: str) -> float | None:
        vals = [float(r[key]) for r in rows if r.get(key) is not None and np.isfinite(float(r[key]))]
        return round(float(np.mean(vals)), 5) if vals else None

    summary_rows: list[dict[str, Any]] = []
    verdict_by_cand: dict[str, dict[str, Any]] = {}

    for cname in cand_list:
        cand_all_scenes_pass = True
        scene_checks: dict[str, dict[str, Any]] = {}
        for sname in eval_scenes:
            dm = depth_acc_table[(sname, cname)]
            for k in windows:
                sub = [r for r in frame_rows if r["scene"] == sname and r["candidate"] == cname and int(r["history_window_k"]) == k]
                sub_stat = [r for r in sub if int(r["frame_idx"]) >= 1] or sub
                n_gt5 = sum(1 for r in sub_stat if r["target_conflict_pct"] is not None and float(r["target_conflict_pct"]) > 5.0)
                rec = {
                    "scene": sname,
                    "candidate": cname,
                    "k": k,
                    "eval_frames": len(sub_stat),
                    "depth_abs_rel": dm["abs_rel"],
                    "depth_delta1": dm["delta1"],
                    "raw_pct": round(100.0 * (_mean(sub_stat, "raw_support_ratio") or 0.0), 2),
                    "eq_splat_pct": round(100.0 * (_mean(sub_stat, "eq_splat_cov_ratio") or 0.0), 2),
                    "vr_splat_pct": round(100.0 * (_mean(sub_stat, "vr_splat_cov_ratio") or 0.0), 2),
                    "eq_gain_pp": round(100.0 * (_mean(sub_stat, "eq_hist_rec_splat_ratio") or 0.0), 2),
                    "vr_gain_pp": round(
                        100.0 * ((_mean(sub_stat, "vr_splat_cov_ratio") or 0.0) - (_mean(sub_stat, "curr_cov_ratio") or 0.0)), 2
                    ),
                    "eq_vis_nf_pct": round(100.0 * _mean(sub_stat, "eq_vis_elig_nf_rec_splat"), 2)
                    if _mean(sub_stat, "eq_vis_elig_nf_rec_splat") is not None else None,
                    "vr_vis_nf_pct": round(100.0 * _mean(sub_stat, "vr_vis_elig_nf_rec_splat"), 2)
                    if _mean(sub_stat, "vr_vis_elig_nf_rec_splat") is not None else None,
                    "vis_nf_raw_pct": round(100.0 * _mean(sub_stat, "vis_elig_nf_rec_raw"), 2)
                    if _mean(sub_stat, "vis_elig_nf_rec_raw") is not None else None,
                    "conflict_pct": round(_mean(sub_stat, "target_conflict_pct") or 0.0, 2),
                    "frames_gt5_conflict": f"{n_gt5}/{len(sub_stat)}",
                    "lidar_curr_ar": _mean(sub_stat, "lidar_curr_abs_rel"),
                    "lidar_hist_raw_ar": _mean(sub_stat, "lidar_hist_raw_abs_rel"),
                }
                summary_rows.append(rec)

                # Evaluate LOCKED criteria at K=10 (primary temporal window)
                if k == max(windows):
                    ok_depth = (dm["abs_rel"] <= locked["max_abs_rel"]) and (dm["delta1"] >= locked["min_delta1"])
                    ok_gain_eq = rec["eq_gain_pp"] >= locked["min_coverage_gain_pp"]
                    ok_nf_eq = (rec["eq_vis_nf_pct"] is not None) and (rec["eq_vis_nf_pct"] >= locked["min_vis_eligible_nf_recovery_pct"])
                    ok_conf = rec["conflict_pct"] <= locked["max_target_conflict_pct_every_scene"]
                    scene_pass = bool(ok_depth and ok_gain_eq and ok_nf_eq and ok_conf)
                    if not scene_pass:
                        cand_all_scenes_pass = False
                    scene_checks[sname] = {
                        "depth_pass": ok_depth,
                        "eq_cov_gain_pass": ok_gain_eq,
                        "eq_vis_nf_pass": ok_nf_eq,
                        "conflict_pass": ok_conf,
                        "scene_pass": scene_pass,
                    }
        verdict_by_cand[cname] = {"all_scenes_pass_d1a": cand_all_scenes_pass, "per_scene": scene_checks}

    with (out_dir / "d1a_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    summary_doc = {
        "gate": "Gate D1-A — Joint Quality Validation (3 Scenes, Equal-Footprint + Visibility-Aware Recovery)",
        "mode": mode,
        "eval_scenes": eval_scenes,
        "frozen_da2_518_scales_from_scene_0061": {k: round(v, 5) for k, v in da2_fixed_scales.items()},
        "ground_and_sensor_staleness": staleness_summary,
        "locked_criteria": locked,
        "verdict_by_candidate": verdict_by_cand,
        "summary_rows": summary_rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary_doc, indent=2), encoding="utf-8")

    lines = [
        "==================================================================================================================================",
        f"OPEN REALITY VIEW — GATE D1-A: JOINT QUALITY VALIDATION ({mode.upper()})",
        "==================================================================================================================================",
        f"Eval Scenes : {eval_scenes} (scene-0655 = untouched 3rd scene; DA2 scales frozen from {calib_scene})",
        f"Locked Gate : AbsRel<={locked['max_abs_rel']} & d1>={locked['min_delta1']} | Gain>={locked['min_coverage_gain_pp']}pp | VisNF>={locked['min_vis_eligible_nf_recovery_pct']}% | Conflict<={locked['max_target_conflict_pct_every_scene']}% EVERY scene",
        "",
        f"  {'Scene':<10} | {'Candidate':<22} | {'K':>2} | {'AbsRel':>6} | {'d1':>5} | {'Raw%':>5} | {'EqSpl%':>6} | {'VrSpl%':>6} | {'EqGain':>6} | {'EqVisNF':>7} | {'VrVisNF':>7} | {'Conf%':>5} | {'F>5%':>6} | {'LiHR':>6}",
        "  " + "-" * 130,
    ]
    for r in summary_rows:
        lines.append(
            f"  {r['scene']:<10} | {r['candidate']:<22} | {r['k']:2d} | {r['depth_abs_rel']:6.4f} | {r['depth_delta1']:5.3f} | "
            f"{r['raw_pct']:5.1f} | {r['eq_splat_pct']:6.1f} | {r['vr_splat_pct']:6.1f} | {r['eq_gain_pp']:+6.1f} | "
            f"{str(r['eq_vis_nf_pct']):>7} | {str(r['vr_vis_nf_pct']):>7} | {r['conflict_pct']:5.2f} | "
            f"{r['frames_gt5_conflict']:>6} | {str(r['lidar_hist_raw_ar']):>6}"
        )

    lines += ["", "--- Locked D1-A Verdict per Candidate (at K=10, Equal-Footprint, ALL 3 Scenes) ---"]
    for cname, v in verdict_by_cand.items():
        status = "PASS -> ELIGIBLE FOR D1-B" if v["all_scenes_pass_d1a"] else "FAIL -> HOLD/STOP"
        lines.append(f"  {cname:<22}: {status} | {json.dumps(v['per_scene'])}")

    lines += ["", "--- Ground & Sensor Staleness ---"]
    for sname, st in staleness_summary.items():
        lines.append(f"  {sname:<10}: {json.dumps(st)}")

    lines += ["", f"Outputs saved to: {out_dir}", "=================================================================================================================================="]
    txt = "\n".join(lines) + "\n"
    (out_dir / "summary.txt").write_text(txt, encoding="utf-8")
    print(txt)
    return out_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gate D1-A: Joint Quality Validation on 3 Scenes.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--scenes", nargs="+", default=None)
    parser.add_argument("--candidates", nargs="+", default=None)
    parser.add_argument("--dataroot", type=str, default=None)
    parser.add_argument("--out_dir", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    run_gate_d1a(
        cfg=cfg,
        mode=args.mode,
        scenes_override=args.scenes,
        candidates_override=args.candidates,
        dataroot_override=args.dataroot,
        out_dir_override=args.out_dir,
    )


if __name__ == "__main__":
    main()