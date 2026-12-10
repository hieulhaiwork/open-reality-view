from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import time
from dataclasses import dataclass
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
    scale_intrinsics,
    source_view_lidar_occlusion_filter,
    spatial_disjoint_anchor_split,
    validate_depth_map,
    z_depth_to_euclidean_range,
)
from src.geometry.ground_plane import CausalGroundPlaneTracker, estimate_local_ground_plane
from src.geometry.projection import BowlConfig, EgoBBox, ProjectionConfig
from src.geometry.reprojection import associate_lidar_with_rgb, unproject_dense_depth_to_global
from src.geometry.transforms import invert_se3, quat_wxyz_to_rotmat, transform_points
from src.geometry.virtual_camera import build_chase_camera_ego_pose, build_intrinsics_from_hfov
from src.models.depth_anything import MetricDepthEstimator
from src.models.metric3d import Metric3DV2Estimator
from src.models.unidepth import UniDepthV2Estimator
from src.rendering.bowl_renderer import BowlRenderer, _stamp_label
from src.rendering.point_renderer import (
    PointCloudRenderer,
    colorize_depth_map,
)


@dataclass
class AnchorBundle:
    """Identical held-out LiDAR anchor set shared across ALL Gate C.5 candidates."""

    scene_name: str
    frame_idx: int
    channel: str
    anchor_ids: np.ndarray        # (M,) int64 deterministic unique anchor indices
    uv_work: np.ndarray           # (M, 2) float64 pixel coords in work resolution
    z_lidar_m: np.ndarray         # (M,) float64 optical-axis Z-depth in meters
    range_lidar_m: np.ndarray     # (M,) float64 Euclidean ray range ||p_cam|| in meters
    is_fit_split: np.ndarray      # (M,) bool (for cross-scene calibration fitting on calib scene ONLY)
    is_heldout_split: np.ndarray  # (M,) bool (independent evaluation split)
    is_dynamic_gt: np.ndarray     # (M,) bool privileged nuScenes 3D box label (vehicles/pedestrians/cycles)
    is_upper_region: np.ndarray   # (M,) bool upper image band proxy
    dt_rgb_lidar_ms: float


class DynamicBoxLabeler:
    """
    Lightweight optional reader for nuScenes sample_annotation.json + instance.json + category.json.
    Strictly used as PRIVILEGED EVALUATION LABELS to separate dynamic object anchors from static
    scene anchors during Gate C.5 reporting — NEVER used as inference input.
    """

    DYNAMIC_PREFIXES = ("vehicle.", "human.pedestrian.", "movable_object.")

    def __init__(self, meta_dir: Path) -> None:
        self.available = False
        self._boxes_by_sample: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
        req = ["sample_annotation.json", "instance.json", "category.json"]
        if not all((meta_dir / f).exists() for f in req):
            return

        with (meta_dir / "category.json").open("r", encoding="utf-8") as f:
            cats = {c["token"]: str(c["name"]) for c in json.load(f)}
        with (meta_dir / "instance.json").open("r", encoding="utf-8") as f:
            inst_cat = {i["token"]: cats.get(i["category_token"], "") for i in json.load(f)}
        with (meta_dir / "sample_annotation.json").open("r", encoding="utf-8") as f:
            anns = json.load(f)

        for a in anns:
            cname = inst_cat.get(a["instance_token"], "")
            if not cname.startswith(self.DYNAMIC_PREFIXES):
                continue
            center = np.asarray(a["translation"], dtype=np.float64)
            # nuScenes annotation size is [width(y), length(x), height(z)] -> convert to half-extents [lx/2, wy/2, hz/2]
            w_y, l_x, h_z = [float(v) for v in a["size"]]
            half_ext = np.array([0.5 * l_x, 0.5 * w_y, 0.5 * h_z], dtype=np.float64)
            R = quat_wxyz_to_rotmat(a["rotation"])
            self._boxes_by_sample.setdefault(a["sample_token"], []).append((center, half_ext, R))
        self.available = True

    def tag_points_global(
        self,
        sample_token: str,
        points_global: np.ndarray,
        margin_m: float = 0.20,
    ) -> np.ndarray:
        n = int(points_global.shape[0])
        if not self.available or n == 0:
            return np.zeros(n, dtype=bool)
        boxes = self._boxes_by_sample.get(sample_token, [])
        if not boxes:
            return np.zeros(n, dtype=bool)
        is_dyn = np.zeros(n, dtype=bool)
        m = float(margin_m)
        for center, half_ext, R in boxes:
            rel = (points_global - center[None, :]) @ R  # R^T @ (p - c)
            inside = (
                (np.abs(rel[:, 0]) <= half_ext[0] + m)
                & (np.abs(rel[:, 1]) <= half_ext[1] + m)
                & (np.abs(rel[:, 2]) <= half_ext[2] + m)
            )
            is_dyn |= inside
        return is_dyn


def build_shared_lidar_anchors(
    scene_name: str,
    frame_idx: int,
    sample_token: str,
    cam_sd: SensorSampleData,
    dt_rgb_lidar_ms: float,
    pts_lidar_global: np.ndarray,
    dyn_flags_global: np.ndarray,
    work_width: int,
    work_height: int,
    la_cfg: dict[str, Any],
    al_cfg: dict[str, Any],
    ev_cfg: dict[str, Any],
) -> AnchorBundle:
    """
    Construct the deterministic, candidate-independent LiDAR anchor set for one (scene, kf, cam).
    Every candidate is evaluated on these EXACT same anchor IDs and their common validity mask.
    """
    K_orig = cam_sd.calibrated_sensor.camera_intrinsic
    assert K_orig is not None
    K_work = scale_intrinsics(K_orig, cam_sd.width, cam_sd.height, work_width, work_height)

    T_cam_from_global = invert_se3(cam_sd.T_global_from_sensor)
    pts_cam = transform_points(T_cam_from_global, pts_lidar_global)
    z_lidar = pts_cam[:, 2]
    r_lidar = np.linalg.norm(pts_cam, axis=1)

    min_d = float(ev_cfg["min_eval_depth_m"])
    max_d = float(ev_cfg["max_eval_depth_m"])
    ok_z = np.isfinite(z_lidar) & (z_lidar >= min_d) & (z_lidar <= max_d)
    raw_idx = np.nonzero(ok_z)[0]

    pc = pts_cam[raw_idx]
    zl = z_lidar[raw_idx]
    rl = r_lidar[raw_idx]
    u = pc[:, 0] * K_work[0, 0] / zl + K_work[0, 2]
    v = pc[:, 1] * K_work[1, 1] / zl + K_work[1, 2]
    inb = (u >= 0.0) & (u <= work_width - 1.001) & (v >= 0.0) & (v <= work_height - 1.001)

    inb_idx = raw_idx[inb]
    uv_inb = np.column_stack([u[inb], v[inb]])
    zl_inb = zl[inb]
    rl_inb = rl[inb]

    cell_work = max(2, int(round(float(la_cfg["occ_cell_px"]) * (float(work_width) / float(cam_sd.width)))))
    vis_ok = source_view_lidar_occlusion_filter(
        uv=uv_inb,
        z_cam=zl_inb,
        width=work_width,
        height=work_height,
        cell_px=cell_work,
        abs_margin_m=float(la_cfg["occ_abs_margin_m"]),
        rel_margin=float(la_cfg["occ_rel_margin"]),
    )

    anchor_ids = inb_idx[vis_ok].astype(np.int64)
    uv_vis = uv_inb[vis_ok]
    zl_vis = zl_inb[vis_ok]
    rl_vis = rl_inb[vis_ok]
    dyn_vis = dyn_flags_global[anchor_ids]

    fit_m, heldout_m, _ = spatial_disjoint_anchor_split(
        uv=uv_vis,
        block_size_px=int(al_cfg["block_size_px"]),
        guard_band_px=int(al_cfg["guard_band_px"]),
    )
    upper_m = uv_vis[:, 1] < (float(ev_cfg.get("sky_upper_image_fraction", 0.35)) * float(work_height))

    return AnchorBundle(
        scene_name=scene_name,
        frame_idx=frame_idx,
        channel=cam_sd.channel,
        anchor_ids=anchor_ids,
        uv_work=uv_vis,
        z_lidar_m=zl_vis,
        range_lidar_m=rl_vis,
        is_fit_split=fit_m,
        is_heldout_split=heldout_m,
        is_dynamic_gt=dyn_vis,
        is_upper_region=upper_m,
        dt_rgb_lidar_ms=dt_rgb_lidar_ms,
    )


def sample_depth_at_anchors(
    depth_map: np.ndarray,
    uv_work: np.ndarray,
    min_valid_m: float = 0.5,
    max_valid_m: float = 120.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Bilinearly sample predicted depth at anchor coordinates and return (values, valid_mask)."""
    if uv_work.shape[0] == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=bool)
    map_x = uv_work[:, 0].astype(np.float32).reshape(-1, 1)
    map_y = uv_work[:, 1].astype(np.float32).reshape(-1, 1)
    vals = cv2.remap(
        depth_map.astype(np.float32),
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ).reshape(-1).astype(np.float64)
    valid = np.isfinite(vals) & (vals >= float(min_valid_m)) & (vals <= float(max_valid_m))
    return vals, valid


def compute_binned_metrics(
    z_pred: np.ndarray,
    z_gt: np.ndarray,
    bins_m: list[list[float]],
) -> dict[str, dict[str, float | int | None]]:
    out: dict[str, dict[str, float | int | None]] = {}
    for lo, hi in bins_m:
        sel = (z_gt >= float(lo)) & (z_gt < float(hi))
        label = f"{lo:.1f}-{hi:.1f}m"
        out[label] = compute_depth_error_metrics(z_pred[sel], z_gt[sel])
    return out


def instantiate_candidate(name: str, cfg: dict[str, Any]) -> Any:
    gc_cfg = cfg["gate_c"]
    c5_cfg = cfg["gate_c5"]
    dm_cfg = gc_cfg["depth_model"]
    work_w = int(c5_cfg["work_width"])
    work_h = int(c5_cfg["work_height"])

    if name == "c5_0_da2_fixed_fp16":
        return MetricDepthEstimator(
            model_id=str(dm_cfg["model_id"]),
            device=str(dm_cfg["device"]),
            use_fp16=True,
            input_width=int(dm_cfg["input_width"]),
            input_height=int(dm_cfg["input_height"]),
            work_width=work_w,
            work_height=work_h,
            preprocess_mode="fixed_518x294",
        )
    if name == "c5_1_da2_official_fp32":
        return MetricDepthEstimator(
            model_id=str(dm_cfg["model_id"]),
            device=str(dm_cfg["device"]),
            use_fp16=False,
            work_width=work_w,
            work_height=work_h,
            preprocess_mode="official",
        )
    if name == "c5_1_da2_official_fp16":
        return MetricDepthEstimator(
            model_id=str(dm_cfg["model_id"]),
            device=str(dm_cfg["device"]),
            use_fp16=True,
            work_width=work_w,
            work_height=work_h,
            preprocess_mode="official",
        )
    if name == "c5_2_metric3d_vits":
        m3_cfg = c5_cfg["metric3d"]
        return Metric3DV2Estimator(
            hub_repo=str(m3_cfg["hub_repo"]),
            model_name=str(m3_cfg["model_name"]),
            device=str(dm_cfg["device"]),
            use_fp16=bool(m3_cfg["use_fp16"]),
            input_height=int(m3_cfg["input_height"]),
            input_width=int(m3_cfg["input_width"]),
            work_height=work_h,
            work_width=work_w,
            canonical_focal=float(m3_cfg["canonical_focal"]),
        )
    if name == "c5_3_unidepth_v2_vits":
        ud_cfg = c5_cfg["unidepth"]
        return UniDepthV2Estimator(
            hf_model_id=str(ud_cfg["hf_model_id"]),
            hub_repo=str(ud_cfg["hub_repo"]),
            version=str(ud_cfg["version"]),
            backbone=str(ud_cfg["backbone"]),
            device=str(dm_cfg["device"]),
            use_fp16=bool(ud_cfg["use_fp16"]),
            work_height=work_h,
            work_width=work_w,
            resolution_level=ud_cfg.get("resolution_level"),
        )
    raise ValueError(f"Unknown Gate C.5 candidate: {name}")


def benchmark_batch_sizes(
    estimator: Any,
    sample_images_6: list[np.ndarray],
    sample_intrinsics_6: list[np.ndarray],
    batch_sizes: list[int],
    warmup_runs: int = 1,
    timed_runs: int = 3,
) -> dict[str, Any]:
    """
    Benchmark online inference latency (preprocess, H2D, forward, postprocess, D2H, total 6-cam)
    and actual GPU memory across batch sizes 1, 3, and 6. Gracefully logs OOM on 4GB VRAM.
    """
    import torch

    is_cuda = torch.cuda.is_available() and getattr(estimator, "_device_str", "") == "cuda"
    results: dict[str, Any] = {}

    for bs in batch_sizes:
        bs_key = f"bs_{bs}"
        n_chunks = int(np.ceil(len(sample_images_6) / float(bs)))
        try:
            if is_cuda:
                torch.cuda.empty_cache()
                estimator.reset_peak_memory()

            # Warmup (excluded from warm timing)
            for _ in range(int(warmup_runs)):
                for s in range(0, len(sample_images_6), bs):
                    estimator.predict_batch(
                        sample_images_6[s : s + bs],
                        sample_intrinsics_6[s : s + bs],
                    )

            if is_cuda:
                estimator.reset_peak_memory()

            pre_l, h2d_l, fwd_l, post_l, d2h_l, tot_l = [], [], [], [], [], []
            for _ in range(int(timed_runs)):
                c_pre = c_h2d = c_fwd = c_post = c_d2h = c_tot = 0.0
                for s in range(0, len(sample_images_6), bs):
                    out = estimator.predict_batch(
                        sample_images_6[s : s + bs],
                        sample_intrinsics_6[s : s + bs],
                    )
                    c_pre += out.preprocess_ms
                    c_h2d += out.h2d_ms
                    c_fwd += out.forward_ms
                    c_post += out.postprocess_ms
                    c_d2h += out.d2h_ms
                    c_tot += out.total_ms
                pre_l.append(c_pre)
                h2d_l.append(c_h2d)
                fwd_l.append(c_fwd)
                post_l.append(c_post)
                d2h_l.append(c_d2h)
                tot_l.append(c_tot)

            telem = estimator.get_telemetry()
            mean_tot = float(np.mean(tot_l))
            results[bs_key] = {
                "status": "ok",
                "batch_size": bs,
                "chunks_per_6cam_frame": n_chunks,
                "six_cam_mean_ms": {
                    "preprocess_ms": round(float(np.mean(pre_l)), 3),
                    "h2d_ms": round(float(np.mean(h2d_l)), 3),
                    "forward_ms": round(float(np.mean(fwd_l)), 3),
                    "postprocess_ms": round(float(np.mean(post_l)), 3),
                    "d2h_ms": round(float(np.mean(d2h_l)), 3),
                    "total_6cam_ms": round(mean_tot, 3),
                    "per_cam_ms": round(mean_tot / 6.0, 3),
                    "implied_6cam_hz": round(1000.0 / mean_tot, 2) if mean_tot > 0 else 0.0,
                },
                "memory_mb": {
                    "peak_allocated_mb": telem.get("peak_vram_allocated_mb", 0.0),
                    "peak_reserved_mb": telem.get("peak_vram_reserved_mb", 0.0),
                    "device_used_mb": telem.get("device_used_vram_mb", 0.0),
                    "device_total_mb": telem.get("gpu_total_vram_mb", 0.0),
                },
            }
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                if is_cuda:
                    torch.cuda.empty_cache()
                results[bs_key] = {"status": "OOM", "batch_size": bs, "error": str(exc)[:200]}
            else:
                results[bs_key] = {"status": "ERROR", "batch_size": bs, "error": str(exc)[:200]}

    return results


def save_depth_error_overlay_montage(
    out_path: Path,
    scene_name: str,
    frame_idx: int,
    cand_name: str,
    cam_imgs_bgr: dict[str, np.ndarray],
    depth_by_cam: dict[str, np.ndarray],
    anchors_by_cam: dict[str, AnchorBundle],
) -> None:
    """Save 2x3 montage showing RGB + LiDAR anchor AbsRel-colored overlay + depth preview."""
    order = [
        "CAM_FRONT_LEFT",
        "CAM_FRONT",
        "CAM_FRONT_RIGHT",
        "CAM_BACK_LEFT",
        "CAM_BACK",
        "CAM_BACK_RIGHT",
    ]
    tile_w, tile_h = 480, 270
    tiles: list[np.ndarray] = []

    for ch in order:
        img = cam_imgs_bgr[ch]
        dmap = depth_by_cam[ch]
        anc = anchors_by_cam[ch]
        H_w, W_w = dmap.shape

        # Half-blend RGB with Turbo depth visualization and draw held-out LiDAR anchor errors
        img_w = cv2.resize(img, (W_w, H_w), interpolation=cv2.INTER_AREA)
        d_vis = colorize_depth_map(dmap, np.zeros_like(dmap, dtype=bool), min_depth_m=1.5, max_depth_m=60.0)
        blend = cv2.addWeighted(img_w, 0.55, d_vis, 0.45, 0.0)

        preds, val_m = sample_depth_at_anchors(dmap, anc.uv_work)
        ho = anc.is_heldout_split & val_m
        rel_err = np.abs(preds[ho] - anc.z_lidar_m[ho]) / np.maximum(anc.z_lidar_m[ho], 0.1)
        uv_ho = anc.uv_work[ho]

        # Color each held-out anchor: green <=10%, yellow 10-20%, red >20%
        for (ux, vy), re in zip(uv_ho, rel_err):
            col = (40, 220, 40) if re <= 0.10 else ((0, 220, 255) if re <= 0.20 else (30, 30, 240))
            cv2.circle(blend, (int(round(ux)), int(round(vy))), 2, col, -1)

        m = compute_depth_error_metrics(preds[ho], anc.z_lidar_m[ho])
        tile = cv2.resize(blend, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        lbl = f"{ch.replace('CAM_', '')} | AbsRel={m['abs_rel']} d1={m['delta1']} medR={m['median_pred_over_gt']}"
        tiles.append(_stamp_label(tile, lbl))

    grid = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
    grid = _stamp_label(grid, f"{scene_name} KF{frame_idx:03d} | {cand_name} | Anchors: green<=10%, yellow<=20%, red>20%")
    cv2.imwrite(str(out_path), grid, [cv2.IMWRITE_JPEG_QUALITY, 90])


def run_gate_c5(
    cfg: dict[str, Any],
    mode: str = "smoke",
    candidates_override: list[str] | None = None,
    scenes_override: list[str] | None = None,
    dataroot_override: str | None = None,
    out_dir_override: str | None = None,
) -> Path:
    ds_cfg = cfg["dataset"]
    gp_cfg = cfg["ground_plane"]
    cc_cfg = cfg["chase_camera"]
    gb_cfg = cfg["gate_b"]
    gc_cfg = cfg["gate_c"]
    c5_cfg = cfg["gate_c5"]

    dataroot = dataroot_override or os.environ.get("ORV_NUSCENES_ROOT") or ds_cfg["dataroot"]
    out_dir = Path(out_dir_override or c5_cfg["output_dir"]).resolve()
    raw_depth_dir = out_dir / "raw_depths"
    overlay_dir = out_dir / "overlays"
    render_dir = out_dir / "best_candidate_render"
    for d in (out_dir, raw_depth_dir, overlay_dir):
        d.mkdir(parents=True, exist_ok=True)

    loader = NuScenesRawLoader(dataroot=dataroot, version=ds_cfg["version"])
    dyn_labeler = DynamicBoxLabeler(loader.meta_dir)

    work_w = int(c5_cfg["work_width"])
    work_h = int(c5_cfg["work_height"])
    smoke_kfs = [int(k) for k in c5_cfg["smoke_keyframes"]]
    causal_sensors = bool(c5_cfg.get("causal_sensors", True))

    calib_scene = str(c5_cfg["calibration_scene"])
    eval_scenes = list(scenes_override or c5_cfg["eval_scenes"])
    cand_names = list(candidates_override or c5_cfg["candidates"])
    bins_m = list(c5_cfg["eval"]["depth_bins_m"])

    # 1. Pre-load scene metadata, causal sensors, images, and SHARED LiDAR anchor bundles once
    scene_frames_data: dict[str, list[dict[str, Any]]] = {}
    all_scene_names_needed = list(dict.fromkeys([calib_scene] + eval_scenes))

    for sname in all_scene_names_needed:
        scene = loader.resolve_scene(scene_name=sname)
        keyframes = loader.load_scene_keyframes(scene, channels=AUDIT_CHANNELS)
        target_kfs = [k for k in smoke_kfs if k < len(keyframes)] if mode == "smoke" else list(range(len(keyframes)))
        target_set = set(target_kfs)

        rng = np.random.default_rng(int(gp_cfg["seed"]))
        tracker = CausalGroundPlaneTracker(gp_cfg)
        frames_list: list[dict[str, Any]] = []

        for i, kf in enumerate(keyframes):
            lidar_sd = kf.sensors[LIDAR_CHANNEL]
            target_ts = lidar_sd.timestamp_us
            pts_lidar = loader.load_lidar_xyz(lidar_sd)
            pts_ego = transform_points(lidar_sd.calibrated_sensor.T_ego_from_sensor, pts_lidar)
            gp_state = tracker.update(target_ts, estimate_local_ground_plane(pts_ego, gp_cfg, rng))
            if i not in target_set:
                continue

            if causal_sensors:
                cam_map, cam_meta = loader.resolve_causal_sensors_for_keyframe(
                    kf, render_target_timestamp_us=target_ts, channels=CAMERA_CHANNELS
                )
            else:
                cam_map = {ch: kf.sensors[ch] for ch in CAMERA_CHANNELS}
                cam_meta = {
                    ch: {"dt_vs_target_ms": round(float(kf.sensors[ch].timestamp_us - target_ts) / 1000.0, 3), "step_delta": 0}
                    for ch in CAMERA_CHANNELS
                }

            cam_imgs = {ch: loader.load_camera_image_bgr(cam_map[ch]) for ch in CAMERA_CHANNELS if cam_map[ch] is not None}
            pts_lidar_global = transform_points(lidar_sd.T_global_from_sensor, pts_lidar)
            dyn_flags = dyn_labeler.tag_points_global(
                kf.sample_token,
                pts_lidar_global,
                margin_m=float(c5_cfg["eval"].get("dynamic_box_margin_m", 0.20)),
            )

            anchors_by_cam: dict[str, AnchorBundle] = {}
            for ch in CAMERA_CHANNELS:
                sd = cam_map[ch]
                if sd is None:
                    continue
                anchors_by_cam[ch] = build_shared_lidar_anchors(
                    scene_name=sname,
                    frame_idx=i,
                    sample_token=kf.sample_token,
                    cam_sd=sd,
                    dt_rgb_lidar_ms=float(cam_meta[ch]["dt_vs_target_ms"]),
                    pts_lidar_global=pts_lidar_global,
                    dyn_flags_global=dyn_flags,
                    work_width=work_w,
                    work_height=work_h,
                    la_cfg=gc_cfg["lidar_association"],
                    al_cfg=gc_cfg["alignment_c2b"],
                    ev_cfg=c5_cfg["eval"],
                )

            frames_list.append(
                {
                    "scene_name": sname,
                    "frame_idx": i,
                    "kf": kf,
                    "lidar_sd": lidar_sd,
                    "pts_lidar": pts_lidar,
                    "gp_state": gp_state,
                    "cam_map": cam_map,
                    "cam_meta": cam_meta,
                    "cam_imgs": cam_imgs,
                    "anchors_by_cam": anchors_by_cam,
                }
            )
        scene_frames_data[sname] = frames_list
        print(f"[Gate C.5] Prepared scene {sname}: {len(frames_list)} keyframes (dynamic_gt_labels={dyn_labeler.available})")

    # 2. Run each candidate sequentially (load -> evaluate -> batch timing -> unload to keep 4GB VRAM clean)
    # Store sampled predictions per (cand, scene, frame_idx, cam) so we can compute exact COMMON validity masks
    preds_by_cand: dict[str, dict[tuple[str, int, str], tuple[np.ndarray, np.ndarray]]] = {}
    depth_maps_saved_ref: dict[str, dict[tuple[str, int], dict[str, np.ndarray]]] = {}
    candidate_status: dict[str, dict[str, Any]] = {}
    batch_timings_all: dict[str, Any] = {}
    bb_cfg = c5_cfg["batch_benchmark"]

    # Sample 6-camera batch from first frame of first eval scene for controlled BS=1/3/6 benchmark
    bench_f0 = scene_frames_data[eval_scenes[0]][0]
    bench_imgs_6 = [bench_f0["cam_imgs"][ch] for ch in CAMERA_CHANNELS]
    bench_Ks_6 = [bench_f0["cam_map"][ch].calibrated_sensor.camera_intrinsic for ch in CAMERA_CHANNELS]

    for cname in cand_names:
        print(f"\n[Gate C.5] === Running candidate: {cname} ===")
        try:
            est = instantiate_candidate(cname, cfg)
            preds_by_cand[cname] = {}
            depth_maps_saved_ref[cname] = {}

            for sname in all_scene_names_needed:
                for fd in scene_frames_data[sname]:
                    i = fd["frame_idx"]
                    d_by_cam: dict[str, np.ndarray] = {}
                    for ch in CAMERA_CHANNELS:
                        sd = fd["cam_map"][ch]
                        if sd is None:
                            continue
                        K = sd.calibrated_sensor.camera_intrinsic
                        assert K is not None
                        out = est.predict_batch([fd["cam_imgs"][ch]], [K])
                        dmap = out.depths_z_m[0]
                        d_by_cam[ch] = dmap

                        anc = fd["anchors_by_cam"][ch]
                        p_vals, p_val_mask = sample_depth_at_anchors(dmap, anc.uv_work)
                        preds_by_cand[cname][(sname, i, ch)] = (p_vals, p_val_mask)

                        # Save raw per-camera depth maps on smoke keyframes
                        if i in smoke_kfs:
                            sdir = raw_depth_dir / cname / sname
                            sdir.mkdir(parents=True, exist_ok=True)
                            np.save(sdir / f"kf_{i:03d}_{ch}_depth_z_m.npy", dmap.astype(np.float32))

                    if i in smoke_kfs:
                        depth_maps_saved_ref[cname][(sname, i)] = d_by_cam
                        ov_dir = overlay_dir / cname
                        ov_dir.mkdir(parents=True, exist_ok=True)
                        save_depth_error_overlay_montage(
                            out_path=ov_dir / f"{sname}_kf_{i:03d}_overlay.jpg",
                            scene_name=sname,
                            frame_idx=i,
                            cand_name=cname,
                            cam_imgs_bgr=fd["cam_imgs"],
                            depth_by_cam=d_by_cam,
                            anchors_by_cam=fd["anchors_by_cam"],
                        )

            # Online batch size 1 / 3 / 6 benchmark (never uses cached predictions)
            bt = benchmark_batch_sizes(
                estimator=est,
                sample_images_6=bench_imgs_6,
                sample_intrinsics_6=bench_Ks_6,
                batch_sizes=[int(b) for b in bb_cfg["batch_sizes"]],
                warmup_runs=int(bb_cfg["warmup_runs"]),
                timed_runs=int(bb_cfg["timed_runs"]),
            )
            telem = est.get_telemetry()
            batch_timings_all[cname] = {
                "telemetry": telem,
                "batch_benchmark": bt,
            }
            candidate_status[cname] = {"status": "ok", "telemetry": telem}
            est.unload()
            gc.collect()
        except Exception as exc:
            print(f"[Gate C.5] [SKIP/FAIL] Candidate {cname} failed: {exc}")
            candidate_status[cname] = {"status": "failed", "error": str(exc)}
            preds_by_cand.pop(cname, None)
            depth_maps_saved_ref.pop(cname, None)

    active_cands = [c for c in cand_names if c in preds_by_cand]
    if not active_cands:
        raise RuntimeError("No Gate C.5 candidate succeeded. Inspect candidate_status errors.")

    # 3. Optional cheap baseline C5-cal: fixed per-camera median scale fitted ONLY on calibration_scene
    #    fit_split anchors (from C5-1 official FP16 or C5-0), applied ZERO-LiDAR to held-out scenes!
    fixed_scale_info: dict[str, Any] = {"enabled": False}
    base_for_cal = "c5_1_da2_official_fp16" if "c5_1_da2_official_fp16" in preds_by_cand else (
        "c5_0_da2_fixed_fp16" if "c5_0_da2_fixed_fp16" in preds_by_cand else None
    )
    if bool(c5_cfg.get("include_cross_scene_fixed_scale_baseline", True)) and base_for_cal is not None:
        cal_name = "c5_cal_da2_fixed_scale"
        per_cam_scales: dict[str, float] = {}
        for ch in CAMERA_CHANNELS:
            ratios = []
            for fd in scene_frames_data[calib_scene]:
                i = fd["frame_idx"]
                anc = fd["anchors_by_cam"][ch]
                pv, vm = preds_by_cand[base_for_cal][(calib_scene, i, ch)]
                use = anc.is_fit_split & vm & (~anc.is_dynamic_gt)
                if np.any(use):
                    ratios.append(anc.z_lidar_m[use] / np.maximum(pv[use], 0.1))
            per_cam_scales[ch] = float(np.median(np.concatenate(ratios))) if ratios else 1.0

        preds_by_cand[cal_name] = {}
        for key, (pv, vm) in preds_by_cand[base_for_cal].items():
            _, _, ch = key
            s = per_cam_scales[ch]
            preds_by_cand[cal_name][key] = (pv * s, vm.copy())

        depth_maps_saved_ref[cal_name] = {}
        for (sname, i), d_by_cam in depth_maps_saved_ref[base_for_cal].items():
            depth_maps_saved_ref[cal_name][(sname, i)] = {
                ch: (dmap * np.float32(per_cam_scales[ch])) for ch, dmap in d_by_cam.items()
            }

        active_cands.append(cal_name)
        fixed_scale_info = {
            "enabled": True,
            "base_candidate": base_for_cal,
            "fitted_on_scene_only": calib_scene,
            "fitted_on_fit_split_only": True,
            "per_camera_fixed_scale": {ch: round(v, 5) for ch, v in per_cam_scales.items()},
            "note": "Evaluated WITHOUT same-frame LiDAR. Only held-out scene metrics (e.g. scene-0103) measure cross-scene generalization.",
        }
        batch_timings_all[cal_name] = batch_timings_all[base_for_cal]

    # 4. Compute EXACT COMMON validity mask across all active candidates on held-out anchors
    summary_rows: list[dict[str, Any]] = []
    per_cam_rows: list[dict[str, Any]] = []
    bin_rows: list[dict[str, Any]] = []
    z_vs_range_audit: dict[str, Any] = {}

    for sname in eval_scenes:
        # Build common validity mask per (frame_idx, ch) across ALL active candidates
        common_masks: dict[tuple[int, str], np.ndarray] = {}
        for fd in scene_frames_data[sname]:
            i = fd["frame_idx"]
            for ch in CAMERA_CHANNELS:
                anc = fd["anchors_by_cam"][ch]
                cm = anc.is_heldout_split.copy()
                for cname in active_cands:
                    _, vm = preds_by_cand[cname][(sname, i, ch)]
                    cm &= vm
                common_masks[(i, ch)] = cm

        for cname in active_cands:
            all_pred_common: list[np.ndarray] = []
            all_z_gt_common: list[np.ndarray] = []
            all_r_gt_common: list[np.ndarray] = []
            all_dyn_common: list[np.ndarray] = []
            all_upper_common: list[np.ndarray] = []

            total_heldout_raw = 0
            total_invalid_self = 0

            cam_pred: dict[str, list[np.ndarray]] = {ch: [] for ch in CAMERA_CHANNELS}
            cam_gt: dict[str, list[np.ndarray]] = {ch: [] for ch in CAMERA_CHANNELS}
            cam_inv_cnt: dict[str, int] = {ch: 0 for ch in CAMERA_CHANNELS}
            cam_tot_cnt: dict[str, int] = {ch: 0 for ch in CAMERA_CHANNELS}

            for fd in scene_frames_data[sname]:
                i = fd["frame_idx"]
                for ch in CAMERA_CHANNELS:
                    anc = fd["anchors_by_cam"][ch]
                    pv, vm = preds_by_cand[cname][(sname, i, ch)]
                    ho = anc.is_heldout_split
                    n_ho = int(np.count_nonzero(ho))
                    n_inv = int(np.count_nonzero(ho & (~vm)))
                    total_heldout_raw += n_ho
                    total_invalid_self += n_inv
                    cam_tot_cnt[ch] += n_ho
                    cam_inv_cnt[ch] += n_inv

                    cm = common_masks[(i, ch)]
                    if np.any(cm):
                        all_pred_common.append(pv[cm])
                        all_z_gt_common.append(anc.z_lidar_m[cm])
                        all_r_gt_common.append(anc.range_lidar_m[cm])
                        all_dyn_common.append(anc.is_dynamic_gt[cm])
                        all_upper_common.append(anc.is_upper_region[cm])
                        cam_pred[ch].append(pv[cm])
                        cam_gt[ch].append(anc.z_lidar_m[cm])

            p_cat = np.concatenate(all_pred_common) if all_pred_common else np.array([])
            z_cat = np.concatenate(all_z_gt_common) if all_z_gt_common else np.array([])
            r_cat = np.concatenate(all_r_gt_common) if all_r_gt_common else np.array([])
            d_cat = np.concatenate(all_dyn_common) if all_dyn_common else np.zeros(0, dtype=bool)
            u_cat = np.concatenate(all_upper_common) if all_upper_common else np.zeros(0, dtype=bool)

            m_all = compute_depth_error_metrics(p_cat, z_cat)
            m_range = compute_depth_error_metrics(p_cat, r_cat)
            m_static = compute_depth_error_metrics(p_cat[~d_cat], z_cat[~d_cat]) if p_cat.size else compute_depth_error_metrics(np.array([]), np.array([]))
            m_dyn = compute_depth_error_metrics(p_cat[d_cat], z_cat[d_cat]) if np.any(d_cat) else compute_depth_error_metrics(np.array([]), np.array([]))
            m_upper = compute_depth_error_metrics(p_cat[u_cat], z_cat[u_cat]) if np.any(u_cat) else compute_depth_error_metrics(np.array([]), np.array([]))

            inv_rate = float(total_invalid_self) / max(float(total_heldout_raw), 1.0)
            summary_rows.append(
                {
                    "scene": sname,
                    "candidate": cname,
                    "is_heldout_scene": sname != calib_scene,
                    "common_heldout_anchors": int(p_cat.size),
                    "self_invalid_rate_pct": round(100.0 * inv_rate, 3),
                    "abs_rel": m_all["abs_rel"],
                    "mae_m": m_all["mae_m"],
                    "rmse_m": m_all["rmse_m"],
                    "delta1": m_all["delta1"],
                    "med_pred_over_gt": m_all["median_pred_over_gt"],
                    "static_abs_rel": m_static["abs_rel"],
                    "static_delta1": m_static["delta1"],
                    "dynamic_gt_count": m_dyn["count"],
                    "dynamic_gt_abs_rel": m_dyn["abs_rel"],
                    "dynamic_gt_delta1": m_dyn["delta1"],
                    "upper_region_abs_rel": m_upper["abs_rel"],
                    "abs_rel_vs_euclid_range": m_range["abs_rel"],
                }
            )

            z_vs_range_audit[f"{sname}__{cname}"] = {
                "vs_optical_z_depth": m_all,
                "vs_euclidean_range": m_range,
                "closer_match": (
                    "optical_z_depth"
                    if (m_all["abs_rel"] is not None and m_range["abs_rel"] is not None and m_all["abs_rel"] <= m_range["abs_rel"])
                    else "euclidean_range"
                ),
            }

            # Per-camera metrics on identical common held-out anchors
            for ch in CAMERA_CHANNELS:
                cp = np.concatenate(cam_pred[ch]) if cam_pred[ch] else np.array([])
                cg = np.concatenate(cam_gt[ch]) if cam_gt[ch] else np.array([])
                mc = compute_depth_error_metrics(cp, cg)
                per_cam_rows.append(
                    {
                        "scene": sname,
                        "candidate": cname,
                        "channel": ch,
                        "common_anchors": mc["count"],
                        "self_invalid_rate_pct": round(100.0 * float(cam_inv_cnt[ch]) / max(float(cam_tot_cnt[ch]), 1.0), 3),
                        "abs_rel": mc["abs_rel"],
                        "mae_m": mc["mae_m"],
                        "rmse_m": mc["rmse_m"],
                        "delta1": mc["delta1"],
                        "med_pred_over_gt": mc["median_pred_over_gt"],
                    }
                )

            # Depth bins: 1.5-5, 5-10, 10-20, 20-40, 40-70m
            binned = compute_binned_metrics(p_cat, z_cat, bins_m)
            for blabel, bm in binned.items():
                bin_rows.append(
                    {
                        "scene": sname,
                        "candidate": cname,
                        "depth_bin": blabel,
                        "count": bm["count"],
                        "abs_rel": bm["abs_rel"],
                        "mae_m": bm["mae_m"],
                        "rmse_m": bm["rmse_m"],
                        "delta1": bm["delta1"],
                    }
                )

    # 5. Identify best camera-only candidate (prioritize held-out scene AbsRel if available)
    heldout_scenes = [s for s in eval_scenes if s != calib_scene]
    rank_scene = heldout_scenes[0] if heldout_scenes else eval_scenes[0]
    rank_rows = [
        r for r in summary_rows
        if r["scene"] == rank_scene and r["abs_rel"] is not None
    ]
    rank_rows.sort(key=lambda r: float(r["abs_rel"]))
    best_cand = rank_rows[0]["candidate"] if rank_rows else active_cands[0]

    # Render ONLY the best candidate using Gate C's existing rasterizer (no new architecture)
    render_report: dict[str, Any] = {"enabled": False, "best_candidate": best_cand}
    if bool(c5_cfg.get("render_best_candidate", True)) and best_cand in depth_maps_saved_ref:
        render_dir.mkdir(parents=True, exist_ok=True)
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
            min_target_depth_m=float(gc_cfg["depth_filtering"]["min_depth_m"]),
            max_target_depth_m=float(gc_cfg["depth_filtering"]["max_depth_m"]) + 5.0,
            z_visibility_tol_m=float(gc_cfg["splatting"]["z_visibility_tol_m"]),
        )
        h_primary = float(c5_cfg.get("primary_height_m", 2.6))
        rendered_summary: list[dict[str, Any]] = []

        for sname in eval_scenes:
            for fd in scene_frames_data[sname]:
                i = fd["frame_idx"]
                if (sname, i) not in depth_maps_saved_ref[best_cand]:
                    continue
                d_by_cam = depth_maps_saved_ref[best_cand][(sname, i)]
                gp_state = fd["gp_state"]
                T_g_e = fd["lidar_sd"].ego_pose.T_global_from_ego
                T_e_c = build_chase_camera_ego_pose(
                    height_above_ground_m=h_primary,
                    z_ground_ego_m=gp_state.z_ground_ego_m,
                    back_dist_m=float(cc_cfg["back_dist_m"]),
                    lookahead_dist_m=float(cc_cfg["lookahead_dist_m"]),
                    target_height_above_ground_m=float(cc_cfg["target_height_above_ground_m"]),
                )
                res_b1 = bowl_renderer.render(
                    baseline="B1",
                    T_global_from_ego_target=T_g_e,
                    T_ego_from_chase=T_e_c,
                    ground_normal_ego=gp_state.normal,
                    ground_d_ego=gp_state.d,
                    source_cameras=fd["cam_map"],
                    source_images_bgr=fd["cam_imgs"],
                )
                bundle_c1 = associate_lidar_with_rgb(
                    points_lidar=fd["pts_lidar"],
                    lidar_sample=fd["lidar_sd"],
                    cam_samples=fd["cam_map"],
                    cam_images_bgr=fd["cam_imgs"],
                    ground_normal_ego=gp_state.normal,
                    ground_d_ego=gp_state.d,
                    ego_bbox=ego_bbox,
                    ego_self_margin_m=float(gc_cfg["depth_filtering"]["ego_self_margin_m"]),
                    camera_channels=CAMERA_CHANNELS,
                )
                res_c1 = point_renderer.render(bundle_c1, T_g_e, T_e_c, gp_state.normal, gp_state.d, max_splat_radius_px=2)

                bundle_best, _ = unproject_dense_depth_to_global(
                    variant=best_cand,
                    depth_maps_by_cam=d_by_cam,
                    cam_samples=fd["cam_map"],
                    cam_images_bgr=fd["cam_imgs"],
                    T_global_from_ego_target=T_g_e,
                    ground_normal_ego=gp_state.normal,
                    ground_d_ego=gp_state.d,
                    ego_bbox=ego_bbox,
                    min_depth_m=float(gc_cfg["depth_filtering"]["min_depth_m"]),
                    max_depth_m=float(gc_cfg["depth_filtering"]["max_depth_m"]),
                    sky_proxy_depth_m=float(gc_cfg["depth_filtering"]["sky_proxy_depth_m"]),
                    no_splat_rel_thresh=float(gc_cfg["depth_filtering"]["discontinuity_no_splat_rel"]),
                    drop_rel_thresh=float(gc_cfg["depth_filtering"]["discontinuity_drop_rel"]),
                    ego_self_margin_m=float(gc_cfg["depth_filtering"]["ego_self_margin_m"]),
                    camera_channels=CAMERA_CHANNELS,
                )
                res_best = point_renderer.render(bundle_best, T_g_e, T_e_c, gp_state.normal, gp_state.d, max_splat_radius_px=2)

                tw, th = 512, 288
                t_b1 = _stamp_label(cv2.resize(res_b1.rgb_bgr, (tw, th)), f"{sname} KF{i:03d} B1 Bowl")
                t_c1 = _stamp_label(cv2.resize(res_c1.rgb_bgr, (tw, th)), f"C1 LiDAR (Spl {100*res_c1.metrics['splat_coverage_ratio_non_ego']:.1f}%)")
                t_rgb = _stamp_label(
                    cv2.resize(res_best.rgb_bgr, (tw, th)),
                    f"BEST {best_cand} (Raw {100*res_best.metrics['raw_point_support_ratio_non_ego']:.1f}%, Spl {100*res_best.metrics['splat_coverage_ratio_non_ego']:.1f}%)",
                )
                t_dep = _stamp_label(
                    cv2.resize(colorize_depth_map(res_best.depth_z_m, res_best.ego_mask), (tw, th)),
                    f"{best_cand} Target Optical Z-Depth (1-60m)",
                )
                montage = np.vstack([np.hstack([t_b1, t_c1]), np.hstack([t_rgb, t_dep])])
                out_jpg = render_dir / f"{sname}_kf_{i:03d}_{best_cand}_h_{h_primary:.1f}.jpg".replace(".", "p", 1)
                cv2.imwrite(str(out_jpg), montage, [cv2.IMWRITE_JPEG_QUALITY, 92])

                rendered_summary.append(
                    {
                        "scene": sname,
                        "frame_idx": i,
                        "raw_support_pct": round(100.0 * res_best.metrics["raw_point_support_ratio_non_ego"], 2),
                        "splat_coverage_pct": round(100.0 * res_best.metrics["splat_coverage_ratio_non_ego"], 2),
                        "unknown_pct": round(100.0 * res_best.metrics["unknown_ratio_non_ego"], 2),
                    }
                )
        render_report = {
            "enabled": True,
            "best_candidate": best_cand,
            "ranked_on_scene": rank_scene,
            "height_m": h_primary,
            "frames": rendered_summary,
        }

    # 6. Write CSV / JSON / TXT artifacts
    for fname, rows in (
        ("benchmark_metrics.csv", summary_rows),
        ("per_camera_metrics.csv", per_cam_rows),
        ("depth_bins.csv", bin_rows),
    ):
        if rows:
            with (out_dir / fname).open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

    (out_dir / "batch_timing_vram.json").write_text(json.dumps(batch_timings_all, indent=2), encoding="utf-8")
    (out_dir / "z_vs_range_audit.json").write_text(json.dumps(z_vs_range_audit, indent=2), encoding="utf-8")

    targets = c5_cfg["decision_targets"]
    summary_doc = {
        "gate": "Gate C.5 — Targeted Camera-Only Metric Depth Validation",
        "mode": mode,
        "calibration_scene": calib_scene,
        "eval_scenes": eval_scenes,
        "active_candidates": active_cands,
        "candidate_status": candidate_status,
        "cross_scene_fixed_scale_baseline": fixed_scale_info,
        "decision_targets": targets,
        "best_candidate_on_heldout": best_cand,
        "summary_metrics": summary_rows,
        "best_candidate_render": render_report,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary_doc, indent=2), encoding="utf-8")

    lines = [
        "==================================================================================================",
        f"OPEN REALITY VIEW — GATE C.5: TARGETED METRIC DEPTH BENCHMARK ({mode.upper()})",
        "==================================================================================================",
        f"Eval Scenes      : {eval_scenes} (calib_scene={calib_scene}; held-out={heldout_scenes})",
        f"Active Candidates: {active_cands}",
        f"Targets (prelim) : AbsRel <= {targets['max_abs_rel']} | delta1 >= {targets['min_delta1']} | 6-cam <= {targets['target_6cam_ms']} ms (optimization objective)",
        f"Best Candidate   : {best_cand} (ranked on {rank_scene}, identical common held-out LiDAR anchors)",
        "",
        "--- 1. Common Held-Out Anchor Metrics (NO same-frame LiDAR correction) ---",
        f"  {'Scene':<10} | {'Candidate':<24} | {'N_com':>6} | {'Inv%':>5} | {'AbsRel':>6} | {'MAE_m':>6} | {'RMSE_m':>6} | {'d1':>6} | {'medR':>5} | {'StatAR':>6} | {'DynAR':>6} | {'RngAR':>6}",
        "  " + "-" * 114,
    ]
    for r in summary_rows:
        lines.append(
            f"  {r['scene']:<10} | {r['candidate']:<24} | {r['common_heldout_anchors']:6d} | {r['self_invalid_rate_pct']:5.2f} | "
            f"{str(r['abs_rel']):>6} | {str(r['mae_m']):>6} | {str(r['rmse_m']):>6} | {str(r['delta1']):>6} | "
            f"{str(r['med_pred_over_gt']):>5} | {str(r['static_abs_rel']):>6} | {str(r['dynamic_gt_abs_rel']):>6} | {str(r['abs_rel_vs_euclid_range']):>6}"
        )

    lines += [
        "",
        "--- 2. Online 6-Camera Latency & VRAM Benchmark (BS=1 / 3 / 6, NO depth cache) ---",
        f"  {'Candidate':<24} | {'BS':>2} | {'Status':<6} | {'Pre':>6} | {'H2D':>5} | {'Fwd':>7} | {'Post':>6} | {'D2H':>5} | {'Tot6c':>7} | {'Hz':>5} | {'PkAlloc':>7} | {'DevUsed':>7}",
        "  " + "-" * 108,
    ]
    for cname in active_cands:
        if cname == "c5_cal_da2_fixed_scale":
            continue
        bt = batch_timings_all.get(cname, {}).get("batch_benchmark", {})
        for bs in bb_cfg["batch_sizes"]:
            rec = bt.get(f"bs_{bs}", {})
            if rec.get("status") != "ok":
                lines.append(f"  {cname:<24} | {bs:2d} | {rec.get('status', 'N/A'):<6} | (see batch_timing_vram.json)")
                continue
            tm = rec["six_cam_mean_ms"]
            mm = rec["memory_mb"]
            lines.append(
                f"  {cname:<24} | {bs:2d} | {'OK':<6} | {tm['preprocess_ms']:6.1f} | {tm['h2d_ms']:5.1f} | "
                f"{tm['forward_ms']:7.1f} | {tm['postprocess_ms']:6.1f} | {tm['d2h_ms']:5.1f} | "
                f"{tm['total_6cam_ms']:7.1f} | {tm['implied_6cam_hz']:5.2f} | {mm['peak_allocated_mb']:7.1f} | {mm['device_used_mb']:7.1f}"
            )

    if fixed_scale_info.get("enabled"):
        lines += [
            "",
            f"--- 3. Optional Cross-Scene Fixed Scale ({fixed_scale_info['base_candidate']} fitted ONLY on {calib_scene}) ---",
            f"  Scales: {fixed_scale_info['per_camera_fixed_scale']}",
        ]

    lines += [
        "",
        f"Outputs saved to : {out_dir}",
        "==================================================================================================",
    ]
    txt = "\n".join(lines) + "\n"
    (out_dir / "summary.txt").write_text(txt, encoding="utf-8")
    print(txt)
    return out_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gate C.5: Targeted Camera-Only Metric Depth Benchmark.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--candidates", nargs="+", default=None, help="Subset of candidates to run")
    parser.add_argument("--scenes", nargs="+", default=None, help="Override eval scenes (e.g. scene-0061 scene-0103)")
    parser.add_argument("--dataroot", type=str, default=None)
    parser.add_argument("--out_dir", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    run_gate_c5(
        cfg=cfg,
        mode=args.mode,
        candidates_override=args.candidates,
        scenes_override=args.scenes,
        dataroot_override=args.dataroot,
        out_dir_override=args.out_dir,
    )


if __name__ == "__main__":
    main()