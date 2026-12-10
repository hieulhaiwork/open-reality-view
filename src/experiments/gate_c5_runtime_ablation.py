from __future__ import annotations

import argparse
import csv
import gc
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.datasets.nuscenes_loader import (
    AUDIT_CHANNELS,
    CAMERA_CHANNELS,
    LIDAR_CHANNEL,
    NuScenesRawLoader,
)
from src.experiments.gate_c5_depth_benchmark import (
    AnchorBundle,
    DynamicBoxLabeler,
    build_shared_lidar_anchors,
    compute_binned_metrics,
    sample_depth_at_anchors,
)
from src.geometry.depth import compute_depth_error_metrics
from src.geometry.ground_plane import CausalGroundPlaneTracker, estimate_local_ground_plane
from src.geometry.projection import EgoBBox
from src.geometry.reprojection import unproject_dense_depth_to_global
from src.geometry.transforms import transform_points
from src.geometry.virtual_camera import build_chase_camera_ego_pose, build_intrinsics_from_hfov
from src.models.depth_anything import MetricDepthEstimator
from src.models.unidepth import UniDepthV2Estimator
from src.rendering.point_renderer import PointCloudRenderer


def verify_batch_prediction_equivalence(
    estimator: Any,
    images_list: list[np.ndarray],
    Ks_list: list[np.ndarray],
    batch_sizes: list[int],
) -> dict[str, Any]:
    """
    Compare depth maps predicted with BS > 1 against sequential BS = 1 on identical inputs.
    Must be verified BEFORE reporting BS=3 or BS=6 throughput numbers.
    """
    import torch

    is_cuda = torch.cuda.is_available() and getattr(estimator, "_device_str", "") == "cuda"
    ref_depths: list[np.ndarray] = []
    for img, K in zip(images_list, Ks_list):
        ref_depths.append(estimator.predict_batch([img], [K]).depths_z_m[0])

    equiv: dict[str, Any] = {}
    for bs in batch_sizes:
        if bs == 1:
            continue
        key = f"bs_{bs}_vs_bs_1"
        try:
            if is_cuda:
                torch.cuda.empty_cache()
            batched_depths: list[np.ndarray] = []
            for s in range(0, len(images_list), bs):
                out = estimator.predict_batch(images_list[s : s + bs], Ks_list[s : s + bs])
                batched_depths.extend(out.depths_z_m)

            diffs = []
            rels = []
            for d_ref, d_bat in zip(ref_depths, batched_depths):
                val = np.isfinite(d_ref) & np.isfinite(d_bat) & (d_ref > 0.1)
                if np.any(val):
                    ad = np.abs(d_bat[val].astype(np.float64) - d_ref[val].astype(np.float64))
                    diffs.append(ad)
                    rels.append(ad / d_ref[val].astype(np.float64))
            cat_d = np.concatenate(diffs) if diffs else np.array([0.0])
            cat_r = np.concatenate(rels) if rels else np.array([0.0])
            equiv[key] = {
                "status": "ok",
                "max_abs_diff_m": round(float(np.max(cat_d)), 6),
                "mean_abs_diff_m": round(float(np.mean(cat_d)), 6),
                "p99_abs_diff_m": round(float(np.percentile(cat_d, 99)), 6),
                "mean_abs_rel_diff": round(float(np.mean(cat_r)), 6),
            }
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and is_cuda:
                torch.cuda.empty_cache()
                equiv[key] = {"status": "OOM", "error": str(exc)[:180]}
            else:
                equiv[key] = {"status": "ERROR", "error": str(exc)[:180]}
    return equiv


def sustained_multiframe_benchmark(
    estimator: Any,
    frames_images: list[list[np.ndarray]],
    frames_Ks: list[list[np.ndarray]],
    batch_sizes: list[int],
    warmup_frames: int = 2,
    timed_frames: int = 15,
) -> dict[str, Any]:
    """
    Sustained online latency & memory benchmark across multiple distinct frames (NO depth cache).
    Reports median, P95, mean, min, max, peak allocated/reserved VRAM and device memory.
    """
    import torch

    is_cuda = torch.cuda.is_available() and getattr(estimator, "_device_str", "") == "cuda"
    n_avail = len(frames_images)
    n_warm = min(int(warmup_frames), max(1, n_avail - 1))
    n_timed = min(int(timed_frames), n_avail)
    n_cams = len(frames_images[0])
    out: dict[str, Any] = {}

    for bs in batch_sizes:
        if bs > n_cams:
            continue
        bkey = f"bs_{bs}"
        try:
            if is_cuda:
                torch.cuda.empty_cache()
                estimator.reset_peak_memory()

            # Distinct-frame warmup
            for wi in range(n_warm):
                imgs = frames_images[wi % n_avail]
                Ks = frames_Ks[wi % n_avail]
                for s in range(0, n_cams, bs):
                    estimator.predict_batch(imgs[s : s + bs], Ks[s : s + bs])

            if is_cuda:
                estimator.reset_peak_memory()

            pre_l, h2d_l, fwd_l, post_l, d2h_l, tot_l = [], [], [], [], [], []
            for ti in range(n_timed):
                idx = (n_warm + ti) % n_avail
                imgs = frames_images[idx]
                Ks = frames_Ks[idx]
                c_pre = c_h2d = c_fwd = c_post = c_d2h = c_tot = 0.0
                for s in range(0, n_cams, bs):
                    res = estimator.predict_batch(imgs[s : s + bs], Ks[s : s + bs])
                    c_pre += res.preprocess_ms
                    c_h2d += res.h2d_ms
                    c_fwd += res.forward_ms
                    c_post += res.postprocess_ms
                    c_d2h += res.d2h_ms
                    c_tot += res.total_ms
                pre_l.append(c_pre)
                h2d_l.append(c_h2d)
                fwd_l.append(c_fwd)
                post_l.append(c_post)
                d2h_l.append(c_d2h)
                tot_l.append(c_tot)

            telem = estimator.get_telemetry()
            tot_arr = np.asarray(tot_l, dtype=np.float64)
            med_tot = float(np.median(tot_arr))
            dev_used = float(telem.get("device_used_vram_mb", 0.0))
            dev_tot = float(telem.get("gpu_total_vram_mb", 0.0))

            out[bkey] = {
                "status": "ok",
                "num_cameras": n_cams,
                "batch_size": bs,
                "distinct_timed_frames": n_timed,
                "internal_input_resolution_wh": telem.get("internal_input_resolution_wh")
                or telem.get("input_resolution_wh"),
                "latency_ms": {
                    "median_total_ms": round(med_tot, 2),
                    "p95_total_ms": round(float(np.percentile(tot_arr, 95)), 2),
                    "mean_total_ms": round(float(np.mean(tot_arr)), 2),
                    "min_total_ms": round(float(np.min(tot_arr)), 2),
                    "max_total_ms": round(float(np.max(tot_arr)), 2),
                    "median_preprocess_ms": round(float(np.median(pre_l)), 2),
                    "median_h2d_ms": round(float(np.median(h2d_l)), 2),
                    "median_forward_ms": round(float(np.median(fwd_l)), 2),
                    "median_postprocess_ms": round(float(np.median(post_l)), 2),
                    "median_d2h_ms": round(float(np.median(d2h_l)), 2),
                    "implied_median_hz": round(1000.0 / med_tot, 2) if med_tot > 0 else 0.0,
                },
                "memory_mb": {
                    "peak_allocated_mb": telem.get("peak_vram_allocated_mb", 0.0),
                    "peak_reserved_mb": telem.get("peak_vram_reserved_mb", 0.0),
                    "device_used_mb": dev_used,
                    "device_total_mb": dev_tot,
                    "observed_vram_saturation": bool(dev_tot > 0 and dev_used >= 0.98 * dev_tot),
                },
            }
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and is_cuda:
                torch.cuda.empty_cache()
                out[bkey] = {"status": "OOM", "batch_size": bs, "error": str(exc)[:200]}
            else:
                out[bkey] = {"status": "ERROR", "batch_size": bs, "error": str(exc)[:200]}
    return out


def run_runtime_ablation(
    cfg: dict[str, Any],
    mode: str = "smoke",
    dataroot_override: str | None = None,
    out_dir_override: str | None = None,
) -> Path:
    ds_cfg = cfg["dataset"]
    gp_cfg = cfg["ground_plane"]
    cc_cfg = cfg["chase_camera"]
    gb_cfg = cfg["gate_b"]
    gc_cfg = cfg["gate_c"]
    c5_cfg = cfg["gate_c5"]
    rt_cfg = cfg["gate_c5_runtime"]

    dataroot = dataroot_override or os.environ.get("ORV_NUSCENES_ROOT") or ds_cfg["dataroot"]
    out_dir = Path(out_dir_override or rt_cfg["output_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    loader = NuScenesRawLoader(dataroot=dataroot, version=ds_cfg["version"])
    dyn_labeler = DynamicBoxLabeler(loader.meta_dir)

    work_w = int(rt_cfg["work_width"])
    work_h = int(rt_cfg["work_height"])
    calib_scene = str(rt_cfg["calibration_scene"])
    eval_scenes = list(rt_cfg["eval_scenes"])
    vis_kfs = [int(k) for k in rt_cfg["visual_keyframes"]]
    fwd_cams = tuple(rt_cfg["forward_cameras"])
    bins_m = list(c5_cfg["eval"]["depth_bins_m"])
    sb_cfg = rt_cfg["sustained_benchmark"]
    n_warm = int(sb_cfg["warmup_frames"])
    n_timed = int(sb_cfg["timed_frames"]) if mode == "full" else min(6, int(sb_cfg["timed_frames"]))

    # 1. Load scenes & shared held-out LiDAR anchors (plus distinct frames for sustained benchmark)
    scene_frames: dict[str, list[dict[str, Any]]] = {}
    bench_pool_6_imgs: list[list[np.ndarray]] = []
    bench_pool_6_Ks: list[list[np.ndarray]] = []
    bench_pool_3_imgs: list[list[np.ndarray]] = []
    bench_pool_3_Ks: list[list[np.ndarray]] = []

    for sname in list(dict.fromkeys([calib_scene] + eval_scenes)):
        scene = loader.resolve_scene(scene_name=sname)
        keyframes = loader.load_scene_keyframes(scene, channels=AUDIT_CHANNELS)
        # In smoke mode, load enough distinct frames for sustained benchmark + smoke KFs
        if mode == "smoke":
            need_kfs = set(vis_kfs) | set(range(min(n_warm + n_timed, len(keyframes))))
        else:
            need_kfs = set(range(len(keyframes)))

        rng = np.random.default_rng(int(gp_cfg["seed"]))
        tracker = CausalGroundPlaneTracker(gp_cfg)
        flist: list[dict[str, Any]] = []

        for i, kf in enumerate(keyframes):
            lidar_sd = kf.sensors[LIDAR_CHANNEL]
            target_ts = lidar_sd.timestamp_us
            pts_lidar = loader.load_lidar_xyz(lidar_sd)
            pts_ego = transform_points(lidar_sd.calibrated_sensor.T_ego_from_sensor, pts_lidar)
            gp_state = tracker.update(target_ts, estimate_local_ground_plane(pts_ego, gp_cfg, rng))
            if i not in need_kfs:
                continue

            cam_map, cam_meta = loader.resolve_causal_sensors_for_keyframe(kf, target_ts, CAMERA_CHANNELS)
            cam_imgs = {ch: loader.load_camera_image_bgr(cam_map[ch]) for ch in CAMERA_CHANNELS if cam_map[ch] is not None}
            pts_g = transform_points(lidar_sd.T_global_from_sensor, pts_lidar)
            dyn_flags = dyn_labeler.tag_points_global(kf.sample_token, pts_g)

            anc_by_cam: dict[str, AnchorBundle] = {}
            for ch in CAMERA_CHANNELS:
                sd = cam_map[ch]
                if sd is None:
                    continue
                anc_by_cam[ch] = build_shared_lidar_anchors(
                    sname, i, kf.sample_token, sd, float(cam_meta[ch]["dt_vs_target_ms"]),
                    pts_g, dyn_flags, work_w, work_h,
                    gc_cfg["lidar_association"], gc_cfg["alignment_c2b"], c5_cfg["eval"],
                )

            fd = {
                "scene_name": sname,
                "frame_idx": i,
                "kf": kf,
                "lidar_sd": lidar_sd,
                "gp_state": gp_state,
                "cam_map": cam_map,
                "cam_imgs": cam_imgs,
                "anchors_by_cam": anc_by_cam,
            }
            flist.append(fd)

            if sname == eval_scenes[-1] and len(bench_pool_6_imgs) < (n_warm + n_timed):
                bench_pool_6_imgs.append([cam_imgs[ch] for ch in CAMERA_CHANNELS])
                bench_pool_6_Ks.append([cam_map[ch].calibrated_sensor.camera_intrinsic for ch in CAMERA_CHANNELS])
                bench_pool_3_imgs.append([cam_imgs[ch] for ch in fwd_cams])
                bench_pool_3_Ks.append([cam_map[ch].calibrated_sensor.camera_intrinsic for ch in fwd_cams])

        scene_frames[sname] = flist
        print(f"[RuntimeAblation] Prepared {sname}: {len(flist)} keyframes")

    # Helper to evaluate accuracy & 3-cam vs 6-cam chase render coverage for an estimator
    intr = build_intrinsics_from_hfov(int(cc_cfg["width"]), int(cc_cfg["height"]), float(cc_cfg["hfov_deg"]))
    ego_bbox = EgoBBox.from_dict(gb_cfg["ego_bbox"])
    point_renderer = PointCloudRenderer(intr=intr, ego_bbox=ego_bbox, camera_channels=CAMERA_CHANNELS)

    def _eval_render_3cam_vs_6cam(
        label: str,
        depth_maps_vis: dict[tuple[str, int], dict[str, np.ndarray]],
    ) -> list[dict[str, Any]]:
        rows = []
        for sname in eval_scenes:
            for fd in scene_frames[sname]:
                i = fd["frame_idx"]
                if (sname, i) not in depth_maps_vis:
                    continue
                d_all6 = depth_maps_vis[(sname, i)]
                d_fwd3 = {ch: d_all6[ch] for ch in fwd_cams if ch in d_all6}
                gp = fd["gp_state"]
                T_g_e = fd["lidar_sd"].ego_pose.T_global_from_ego
                T_e_c = build_chase_camera_ego_pose(
                    height_above_ground_m=2.6,
                    z_ground_ego_m=gp.z_ground_ego_m,
                    back_dist_m=float(cc_cfg["back_dist_m"]),
                    lookahead_dist_m=float(cc_cfg["lookahead_dist_m"]),
                    target_height_above_ground_m=float(cc_cfg["target_height_above_ground_m"]),
                )
                b6, _ = unproject_dense_depth_to_global(
                    f"{label}_6cam", d_all6, fd["cam_map"], fd["cam_imgs"], T_g_e, gp.normal, gp.d, ego_bbox,
                    camera_channels=CAMERA_CHANNELS,
                )
                r6 = point_renderer.render(b6, T_g_e, T_e_c, gp.normal, gp.d, max_splat_radius_px=2)

                b3, _ = unproject_dense_depth_to_global(
                    f"{label}_3cam", d_fwd3, {ch: fd["cam_map"][ch] for ch in fwd_cams},
                    {ch: fd["cam_imgs"][ch] for ch in fwd_cams}, T_g_e, gp.normal, gp.d, ego_bbox,
                    camera_channels=fwd_cams,
                )
                r3 = point_renderer.render(b3, T_g_e, T_e_c, gp.normal, gp.d, max_splat_radius_px=2)

                rows.append(
                    {
                        "config": label,
                        "scene": sname,
                        "frame_idx": i,
                        "cov6_raw_pct": round(100.0 * r6.metrics["raw_point_support_ratio_non_ego"], 2),
                        "cov6_splat_pct": round(100.0 * r6.metrics["splat_coverage_ratio_non_ego"], 2),
                        "cov3_raw_pct": round(100.0 * r3.metrics["raw_point_support_ratio_non_ego"], 2),
                        "cov3_splat_pct": round(100.0 * r3.metrics["splat_coverage_ratio_non_ego"], 2),
                        "delta_splat_3_minus_6_pp": round(
                            100.0 * (r3.metrics["splat_coverage_ratio_non_ego"] - r6.metrics["splat_coverage_ratio_non_ego"]),
                            3,
                        ),
                        "delta_raw_3_minus_6_pp": round(
                            100.0 * (r3.metrics["raw_point_support_ratio_non_ego"] - r6.metrics["raw_point_support_ratio_non_ego"]),
                            3,
                        ),
                    }
                )
        return rows

    ablation_rows: list[dict[str, Any]] = []
    bin_rows: list[dict[str, Any]] = []
    follow_rows: list[dict[str, Any]] = []
    runtime_details: dict[str, Any] = {}

    # =========================================================================
    # TRACK 2.1: DA V2 ORIGINAL 518x294 FP16 + Fixed Per-Camera Scale (fit on scene-0061 ONLY)
    # =========================================================================
    print("\n[Track 2.1] Running DA V2 518x294 FP16 + Cross-Scene Fixed Scale...")
    dm_cfg = gc_cfg["depth_model"]
    da2_fast = MetricDepthEstimator(
        model_id=str(dm_cfg["model_id"]),
        device=str(dm_cfg["device"]),
        use_fp16=True,
        input_width=int(dm_cfg["input_width"]),
        input_height=int(dm_cfg["input_height"]),
        work_width=work_w,
        work_height=work_h,
        preprocess_mode="fixed_518x294",
    )

    da2_preds: dict[tuple[str, int, str], tuple[np.ndarray, np.ndarray]] = {}
    da2_vis_depths: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    for sname in list(dict.fromkeys([calib_scene] + eval_scenes)):
        for fd in scene_frames[sname]:
            i = fd["frame_idx"]
            d_frame: dict[str, np.ndarray] = {}
            for ch in CAMERA_CHANNELS:
                out = da2_fast.predict_batch([fd["cam_imgs"][ch]], [fd["cam_map"][ch].calibrated_sensor.camera_intrinsic])
                dmap = out.depths_z_m[0]
                d_frame[ch] = dmap
                pv, vm = sample_depth_at_anchors(dmap, fd["anchors_by_cam"][ch].uv_work)
                da2_preds[(sname, i, ch)] = (pv, vm)
            if i in vis_kfs:
                da2_vis_depths[(sname, i)] = d_frame

    # Fit fixed scales ONLY on calibration_scene fit_split non-dynamic anchors
    da2_518_scales: dict[str, float] = {}
    for ch in CAMERA_CHANNELS:
        ratios = []
        for fd in scene_frames[calib_scene]:
            i = fd["frame_idx"]
            anc = fd["anchors_by_cam"][ch]
            pv, vm = da2_preds[(calib_scene, i, ch)]
            use = anc.is_fit_split & vm & (~anc.is_dynamic_gt)
            if np.any(use):
                ratios.append(anc.z_lidar_m[use] / np.maximum(pv[use], 0.1))
        da2_518_scales[ch] = float(np.median(np.concatenate(ratios))) if ratios else 1.0

    # Batch equivalence & sustained latency (6-cam & 3-cam) on EXACT 518x294 config
    da2_equiv_6 = verify_batch_prediction_equivalence(da2_fast, bench_pool_6_imgs[0], bench_pool_6_Ks[0], [1, 3, 6])
    da2_sust_6 = sustained_multiframe_benchmark(
        da2_fast, bench_pool_6_imgs, bench_pool_6_Ks, [int(b) for b in sb_cfg["batch_sizes_6cam"]], n_warm, n_timed
    )
    da2_sust_3 = sustained_multiframe_benchmark(
        da2_fast, bench_pool_3_imgs, bench_pool_3_Ks, [int(b) for b in sb_cfg["batch_sizes_3cam"]], n_warm, n_timed
    )
    runtime_details["da2_518x294_fp16_fixed_scale"] = {
        "fitted_on_scene_only": calib_scene,
        "per_camera_fixed_scale": {ch: round(s, 5) for ch, s in da2_518_scales.items()},
        "internal_input_resolution_wh": [int(dm_cfg["input_width"]), int(dm_cfg["input_height"])],
        "batch_equivalence_6cam": da2_equiv_6,
        "sustained_6cam": da2_sust_6,
        "sustained_3cam_forward": da2_sust_3,
    }
    da2_fast.unload()
    gc.collect()

    # Evaluate accuracy (all 6 cams AND 3 forward cams) + 3-vs-6 follow coverage
    da2_cal_vis = {
        key: {ch: d * np.float32(da2_518_scales[ch]) for ch, d in dm.items()}
        for key, dm in da2_vis_depths.items()
    }
    follow_rows.extend(_eval_render_3cam_vs_6cam("da2_518x294_fixed_scale", da2_cal_vis))

    for sname in eval_scenes:
        for cam_subset_name, cam_list, sust_dict in (
            ("6cam", CAMERA_CHANNELS, da2_sust_6),
            ("3cam_fwd", fwd_cams, da2_sust_3),
        ):
            p_all, z_all = [], []
            for fd in scene_frames[sname]:
                i = fd["frame_idx"]
                for ch in cam_list:
                    anc = fd["anchors_by_cam"][ch]
                    pv, vm = da2_preds[(sname, i, ch)]
                    use = anc.is_heldout_split & vm
                    if np.any(use):
                        p_all.append(pv[use] * da2_518_scales[ch])
                        z_all.append(anc.z_lidar_m[use])
            pc, zc = np.concatenate(p_all), np.concatenate(z_all)
            m = compute_depth_error_metrics(pc, zc)
            best_bs = min(
                (v for v in sust_dict.values() if v.get("status") == "ok"),
                key=lambda v: v["latency_ms"]["median_total_ms"],
            )
            ablation_rows.append(
                {
                    "scene": sname,
                    "config": f"da2_518x294_fixed_scale_{cam_subset_name}",
                    "camera_set": cam_subset_name,
                    "internal_input_wh": f"{dm_cfg['input_width']}x{dm_cfg['input_height']}",
                    "heldout_anchors": m["count"],
                    "abs_rel": m["abs_rel"],
                    "mae_m": m["mae_m"],
                    "rmse_m": m["rmse_m"],
                    "delta1": m["delta1"],
                    "med_pred_over_gt": m["median_pred_over_gt"],
                    "best_bs": best_bs["batch_size"],
                    "median_ms": best_bs["latency_ms"]["median_total_ms"],
                    "p95_ms": best_bs["latency_ms"]["p95_total_ms"],
                    "implied_hz": best_bs["latency_ms"]["implied_median_hz"],
                    "peak_alloc_mb": best_bs["memory_mb"]["peak_allocated_mb"],
                    "device_used_mb": best_bs["memory_mb"]["device_used_mb"],
                }
            )
            if cam_subset_name == "6cam":
                for bl, bm in compute_binned_metrics(pc, zc, bins_m).items():
                    bin_rows.append({"scene": sname, "config": "da2_518x294_fixed_scale", "depth_bin": bl, **bm})

    # =========================================================================
    # TRACK 2.2 & 2.3: UniDepthV2 across supported resolution_levels + 3-Forward-Cam FOLLOW Mode
    # =========================================================================
    ud_cfg = c5_cfg["unidepth"]
    res_levels = list(rt_cfg["unidepth_resolution_levels"])

    for rlvl in res_levels:
        rtag = "default" if rlvl is None else f"res{int(rlvl)}"
        cfg_name = f"unidepth_v2_vits_{rtag}"
        print(f"\n[Track 2.2] Running {cfg_name} (resolution_level={rlvl})...")
        est = UniDepthV2Estimator(
            hf_model_id=str(ud_cfg["hf_model_id"]),
            hub_repo=str(ud_cfg["hub_repo"]),
            version=str(ud_cfg["version"]),
            backbone=str(ud_cfg["backbone"]),
            device=str(dm_cfg["device"]),
            use_fp16=bool(ud_cfg["use_fp16"]),
            work_height=work_h,
            work_width=work_w,
            resolution_level=rlvl,
        )

        ud_preds: dict[tuple[str, int, str], tuple[np.ndarray, np.ndarray]] = {}
        ud_vis_depths: dict[tuple[str, int], dict[str, np.ndarray]] = {}
        for sname in eval_scenes:
            for fd in scene_frames[sname]:
                i = fd["frame_idx"]
                d_frame: dict[str, np.ndarray] = {}
                for ch in CAMERA_CHANNELS:
                    out = est.predict_batch([fd["cam_imgs"][ch]], [fd["cam_map"][ch].calibrated_sensor.camera_intrinsic])
                    dmap = out.depths_z_m[0]
                    d_frame[ch] = dmap
                    pv, vm = sample_depth_at_anchors(dmap, fd["anchors_by_cam"][ch].uv_work)
                    ud_preds[(sname, i, ch)] = (pv, vm)
                if i in vis_kfs:
                    ud_vis_depths[(sname, i)] = d_frame

        telem_now = est.get_telemetry()
        in_wh = telem_now.get("internal_input_resolution_wh")
        in_wh_str = f"{in_wh[0]}x{in_wh[1]}" if in_wh else "unknown"

        # Verify BS=3 (& BS=6 where VRAM permits) equivalence against BS=1 BEFORE reporting batch timings
        eq_6 = verify_batch_prediction_equivalence(est, bench_pool_6_imgs[0], bench_pool_6_Ks[0], [1, 3, 6])
        sust_6 = sustained_multiframe_benchmark(
            est, bench_pool_6_imgs, bench_pool_6_Ks, [int(b) for b in sb_cfg["batch_sizes_6cam"]], n_warm, n_timed
        )
        sust_3 = sustained_multiframe_benchmark(
            est, bench_pool_3_imgs, bench_pool_3_Ks, [int(b) for b in sb_cfg["batch_sizes_3cam"]], n_warm, n_timed
        )

        runtime_details[cfg_name] = {
            "resolution_level": rlvl,
            "internal_input_resolution_wh": in_wh,
            "runtime_convention_check": telem_now.get("runtime_convention_check"),
            "batch_equivalence_6cam": eq_6,
            "sustained_6cam": sust_6,
            "sustained_3cam_forward": sust_3,
        }
        est.unload()
        gc.collect()

        follow_rows.extend(_eval_render_3cam_vs_6cam(cfg_name, ud_vis_depths))

        for sname in eval_scenes:
            for cam_subset_name, cam_list, sust_dict in (
                ("6cam", CAMERA_CHANNELS, sust_6),
                ("3cam_fwd", fwd_cams, sust_3),
            ):
                p_all, z_all = [], []
                for fd in scene_frames[sname]:
                    i = fd["frame_idx"]
                    for ch in cam_list:
                        anc = fd["anchors_by_cam"][ch]
                        pv, vm = ud_preds[(sname, i, ch)]
                        use = anc.is_heldout_split & vm
                        if np.any(use):
                            p_all.append(pv[use])
                            z_all.append(anc.z_lidar_m[use])
                pc, zc = np.concatenate(p_all), np.concatenate(z_all)
                m = compute_depth_error_metrics(pc, zc)
                ok_bs = [v for v in sust_dict.values() if v.get("status") == "ok"]
                best_bs = min(ok_bs, key=lambda v: v["latency_ms"]["median_total_ms"])
                ablation_rows.append(
                    {
                        "scene": sname,
                        "config": f"{cfg_name}_{cam_subset_name}",
                        "camera_set": cam_subset_name,
                        "internal_input_wh": in_wh_str,
                        "heldout_anchors": m["count"],
                        "abs_rel": m["abs_rel"],
                        "mae_m": m["mae_m"],
                        "rmse_m": m["rmse_m"],
                        "delta1": m["delta1"],
                        "med_pred_over_gt": m["median_pred_over_gt"],
                        "best_bs": best_bs["batch_size"],
                        "median_ms": best_bs["latency_ms"]["median_total_ms"],
                        "p95_ms": best_bs["latency_ms"]["p95_total_ms"],
                        "implied_hz": best_bs["latency_ms"]["implied_median_hz"],
                        "peak_alloc_mb": best_bs["memory_mb"]["peak_allocated_mb"],
                        "device_used_mb": best_bs["memory_mb"]["device_used_mb"],
                    }
                )
                if cam_subset_name == "6cam":
                    for bl, bm in compute_binned_metrics(pc, zc, bins_m).items():
                        bin_rows.append({"scene": sname, "config": cfg_name, "depth_bin": bl, **bm})

    # Write CSV / JSON / TXT artifacts
    for fname, rows in (
        ("runtime_ablation_metrics.csv", ablation_rows),
        ("runtime_depth_bins.csv", bin_rows),
        ("follow_3cam_vs_6cam_coverage.csv", follow_rows),
    ):
        if rows:
            with (out_dir / fname).open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

    (out_dir / "sustained_runtime_details.json").write_text(json.dumps(runtime_details, indent=2), encoding="utf-8")

    lines = [
        "======================================================================================================================",
        f"OPEN REALITY VIEW — TRACK 2: BOUNDED RUNTIME & ACCURACY ABLATION ({mode.upper()})",
        "======================================================================================================================",
        f"Eval Scenes : {eval_scenes} (DA2 518x294 fixed scale fitted ONLY on {calib_scene}) | Sustained frames: {n_warm} warm + {n_timed} timed",
        "Controls    : Matched accuracy & sustained latency per config | Batch equivalence verified vs BS=1 | NO depth cache",
        "",
        "--- 1. Matched Accuracy & Sustained Latency (6-Cam & 3-Forward-Cam FOLLOW Mode) ---",
        f"  {'Scene':<10} | {'Config':<35} | {'InRes':<9} | {'AbsRel':>6} | {'MAE_m':>6} | {'d1':>6} | {'BS':>2} | {'MedMs':>6} | {'P95Ms':>6} | {'Hz':>5} | {'PkMB':>6} | {'DevMB':>6}",
        "  " + "-" * 124,
    ]
    for r in ablation_rows:
        lines.append(
            f"  {r['scene']:<10} | {r['config']:<35} | {r['internal_input_wh']:<9} | "
            f"{r['abs_rel']:6.4f} | {r['mae_m']:6.3f} | {r['delta1']:6.4f} | {r['best_bs']:2d} | "
            f"{r['median_ms']:6.1f} | {r['p95_ms']:6.1f} | {r['implied_hz']:5.2f} | "
            f"{r['peak_alloc_mb']:6.1f} | {r['device_used_mb']:6.1f}"
        )

    lines += ["", "--- 2. Batch Equivalence Verification (BS=3/6 vs BS=1 on Identical Inputs) ---"]
    for cname, det in runtime_details.items():
        eq = det.get("batch_equivalence_6cam", {})
        lines.append(f"  {cname:<30}: {json.dumps(eq)}")

    lines += ["", "--- 3. FOLLOW Mode Coverage Comparison (3 Forward Cams vs 6 Cams, h=2.6m) ---"]
    if follow_rows:
        seen_cfgs = list(dict.fromkeys(r["config"] for r in follow_rows))
        for cfg_l in seen_cfgs:
            sub = [r for r in follow_rows if r["config"] == cfg_l]
            c6 = float(np.mean([r["cov6_splat_pct"] for r in sub]))
            c3 = float(np.mean([r["cov3_splat_pct"] for r in sub]))
            d_pp = float(np.mean([r["delta_splat_3_minus_6_pp"] for r in sub]))
            lines.append(f"  {cfg_l:<30}: 6-cam splat={c6:.2f}% | 3-fwd-cam splat={c3:.2f}% | delta(3-6)={d_pp:+.3f} pp")

    lines += ["", f"Outputs saved to: {out_dir}", "======================================================================================================================"]
    txt = "\n".join(lines) + "\n"
    (out_dir / "summary.txt").write_text(txt, encoding="utf-8")
    print(txt)
    return out_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Track 2: Bounded Runtime & Resolution Ablation.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--dataroot", type=str, default=None)
    parser.add_argument("--out_dir", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    run_runtime_ablation(
        cfg=cfg,
        mode=args.mode,
        dataroot_override=args.dataroot,
        out_dir_override=args.out_dir,
    )


if __name__ == "__main__":
    main()