from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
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
from src.rendering.point_renderer import PointCloudRenderer, PointRenderResult


def load_frozen_da2_scales(
    artifact_path: Path | str,
    required_cameras: tuple[str, ...] = CAMERA_CHANNELS,
) -> tuple[dict[str, float], dict[str, Any]]:
    """
    P1.1: Strictly load the previously benchmarked DA V2 518x294 per-camera fixed scales from
    `sustained_runtime_details.json` at path `da2_518x294_fp16_fixed_scale.per_camera_fixed_scale`.
    Validates all six camera names and finite positive values. No silent fallback to 1.0, no refitting.
    """
    p = Path(artifact_path)
    if not p.exists():
        raise FileNotFoundError(f"Frozen DA2 scale artifact not found: {p}")

    doc = json.loads(p.read_text(encoding="utf-8"))
    if "da2_518x294_fp16_fixed_scale" not in doc:
        raise ValueError(f"Missing 'da2_518x294_fp16_fixed_scale' in {p}")
    entry = doc["da2_518x294_fp16_fixed_scale"]
    raw_scales = entry.get("per_camera_fixed_scale")
    if not isinstance(raw_scales, dict):
        raise ValueError(f"Missing 'per_camera_fixed_scale' dict in {p}")

    missing = [ch for ch in required_cameras if ch not in raw_scales]
    if missing:
        raise ValueError(f"Missing required camera scales in {p}: {missing}")

    scales: dict[str, float] = {}
    for ch in required_cameras:
        val = raw_scales[ch]
        if not isinstance(val, (int, float)) or not np.isfinite(float(val)) or float(val) <= 0.0:
            raise ValueError(f"Invalid non-positive or non-finite scale for {ch}: {val}")
        scales[ch] = float(val)

    meta = {
        "artifact_path": str(p.resolve()),
        "fitted_on_scene_only": entry.get("fitted_on_scene_only"),
        "batch_equivalence_6cam": entry.get("batch_equivalence_6cam"),
    }
    return scales, meta


def compute_historical_visibility_masks(
    hole_ground_pts_global: np.ndarray,
    past_cam_records: list[dict[str, SensorSampleData | None]],
    past_depth_maps: list[dict[str, np.ndarray]],
    cam_channels: tuple[str, ...],
    min_depth_m: float = 0.5,
    max_depth_m: float = 45.0,
    vis_abs_tol_m: float = 0.50,
    vis_rel_tol: float = 0.10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    P1.2: Report three distinct historical eligibility masks for D0-0 near-field holes:
      1. frustum_eligible         : projected in-bounds & valid depth range in >=1 past camera in [t-K, t-1].
      2. non_occluded_eligible    : frustum_eligible AND valid past depth AND z_pt <= z_obs + tol.
      3. surface_supported_eligible: frustum_eligible AND valid past depth AND abs(z_pt - z_obs) <= tol.
    Note: Predicted surface support uses past predicted depth maps and is NOT independently verified GT.
    """
    m = int(hole_ground_pts_global.shape[0])
    if m == 0 or not past_cam_records:
        z = np.zeros(m, dtype=bool)
        return z, z.copy(), z.copy()

    frustum_m = np.zeros(m, dtype=bool)
    non_occ_m = np.zeros(m, dtype=bool)
    surf_sup_m = np.zeros(m, dtype=bool)

    for cam_map, d_map in zip(past_cam_records, past_depth_maps):
        rem = np.nonzero(~surf_sup_m)[0]
        if rem.size == 0:
            break
        pts_rem = hole_ground_pts_global[rem]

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
            ok_z = np.isfinite(zc) & (zc >= float(min_depth_m)) & (zc <= float(max_depth_m))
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
            hit_global = rem[hit_local]
            frustum_m[hit_global] = True

            z_pt = zc[hit_local]
            z_obs = d_past[vi[inb], ui[inb]].astype(np.float64)
            valid_obs = np.isfinite(z_obs) & (z_obs >= float(min_depth_m)) & (z_obs <= float(max_depth_m) + 25.0)
            tol = np.maximum(float(vis_abs_tol_m), float(vis_rel_tol) * z_pt)

            is_non_occ = valid_obs & (z_pt <= (z_obs + tol))
            is_surf_sup = valid_obs & (np.abs(z_pt - z_obs) <= tol)
            if np.any(is_non_occ):
                non_occ_m[hit_global[is_non_occ]] = True
            if np.any(is_surf_sup):
                surf_sup_m[hit_global[is_surf_sup]] = True

    return frustum_m, non_occ_m, surf_sup_m


def evaluate_recovered_ground_geometry(
    eligible_mask_2d: np.ndarray,
    fused: FusedRenderResult,
    expected_ground_z_chase: np.ndarray,
    chase_lidar_gt: tuple[np.ndarray, np.ndarray] | None,
    abs_tol_m: float = 0.50,
    rel_tol: float = 0.10,
) -> dict[str, int]:
    """
    P1.3: Separate texture-filled recovery from ground-depth-consistent recovery and
    independent LiDAR-supported recovery on an eligible near-field hole mask.
    Returns exact integer numerators and denominators for pixel-weighted aggregation.
    """
    elig = eligible_mask_2d.astype(bool)
    den = int(np.count_nonzero(elig))
    if den == 0:
        return {
            "elig_den": 0,
            "tex_rec_splat_num": 0,
            "tex_rec_raw_num": 0,
            "ground_consistent_splat_num": 0,
            "ground_consistent_raw_num": 0,
            "lidar_elig_den": 0,
            "lidar_consistent_splat_num": 0,
        }

    filled_splat = elig & fused.splat_coverage_mask & np.isfinite(fused.depth_z_m)
    filled_raw = elig & fused.raw_point_mask & np.isfinite(fused.depth_z_m)

    z_exp = expected_ground_z_chase.astype(np.float64)
    z_rec = fused.depth_z_m.astype(np.float64)
    tol_g = np.maximum(float(abs_tol_m), float(rel_tol) * np.maximum(z_exp, 0.1))
    g_consistent = np.isfinite(z_exp) & np.isfinite(z_rec) & (np.abs(z_rec - z_exp) <= tol_g)

    lidar_den = 0
    lidar_ok = 0
    if chase_lidar_gt is not None:
        l_val, l_z = chase_lidar_gt
        l_elig = elig & l_val & np.isfinite(l_z)
        lidar_den = int(np.count_nonzero(l_elig))
        if lidar_den > 0:
            lz = l_z.astype(np.float64)
            tol_l = np.maximum(float(abs_tol_m), float(rel_tol) * np.maximum(lz, 0.1))
            lidar_ok = int(np.count_nonzero(l_elig & filled_splat & (np.abs(z_rec - lz) <= tol_l)))

    return {
        "elig_den": den,
        "tex_rec_splat_num": int(np.count_nonzero(filled_splat)),
        "tex_rec_raw_num": int(np.count_nonzero(filled_raw)),
        "ground_consistent_splat_num": int(np.count_nonzero(filled_splat & g_consistent)),
        "ground_consistent_raw_num": int(np.count_nonzero(filled_raw & g_consistent)),
        "lidar_elig_den": lidar_den,
        "lidar_consistent_splat_num": lidar_ok,
    }


def verify_current_frame_fidelity(
    res_curr: PointRenderResult,
    fused: FusedRenderResult,
    surfel_cache: LocalSurfelCache,
    current_frame_idx: int,
    max_points_cap: int,
) -> dict[str, int]:
    """
    P1.5: Explicitly verify current-frame priority and causal/memory invariants on every frame.
    """
    curr_m = res_curr.splat_coverage_mask
    rgb_viol = int(np.count_nonzero(np.any(fused.rgb_bgr[curr_m] != res_curr.rgb_bgr[curr_m], axis=-1))) if np.any(curr_m) else 0

    curr_d_m = curr_m & np.isfinite(res_curr.depth_z_m)
    if np.any(curr_d_m):
        depth_viol = int(
            np.count_nonzero(
                (~np.isfinite(fused.depth_z_m[curr_d_m]))
                | (np.abs(fused.depth_z_m[curr_d_m] - res_curr.depth_z_m[curr_d_m]) > 1e-5)
            )
        )
    else:
        depth_viol = 0

    ego_viol = int(np.count_nonzero(fused.history_recovered_mask & res_curr.ego_mask))
    future_viol = int(np.count_nonzero(surfel_cache.frame_idx >= int(current_frame_idx))) if len(surfel_cache) > 0 else 0
    cap_viol = 1 if len(surfel_cache) > int(max_points_cap) else 0

    return {
        "curr_rgb_violations": rgb_viol,
        "curr_depth_violations": depth_viol,
        "ego_overwrite_violations": ego_viol,
        "future_obs_violations": future_viol,
        "cache_bound_violations": cap_viol,
    }


def _cache_fingerprint(meta: dict[str, Any]) -> str:
    raw = json.dumps(meta, sort_keys=True).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:10]


def _get_or_predict_depths_fingerprinted(
    model_tag: str,
    cache_meta: dict[str, Any],
    scene_name: str,
    frame_records: list[dict[str, Any]],
    cam_channels: tuple[str, ...],
    estimator: Any,
    cache_dir: Path | None,
    use_cache: bool,
) -> tuple[dict[int, dict[str, np.ndarray]], int, int, str]:
    fp = _cache_fingerprint(cache_meta)
    depths: dict[int, dict[str, np.ndarray]] = {}
    hits = misses = 0
    if cache_dir is not None and use_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)
        meta_path = cache_dir / f"{model_tag}_{fp}_meta.json"
        if not meta_path.exists():
            meta_path.write_text(json.dumps({"fingerprint": fp, **cache_meta}, indent=2), encoding="utf-8")

    for fr in frame_records:
        i = fr["frame_idx"]
        d_f: dict[str, np.ndarray] = {}
        for ch in cam_channels:
            sd = fr["cam_map"][ch]
            if sd is None:
                continue
            cpath = (
                cache_dir / f"{model_tag}_{fp}_{scene_name}_kf{i:03d}_{ch}_{sd.token[:12]}.npy"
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
    return depths, hits, misses, fp


def _aggregate_subset(
    rows: list[dict[str, Any]],
    dm_valid: dict[str, Any],
    dm_common: dict[str, Any],
    invalid_rate_pct: float,
) -> dict[str, Any]:
    """
    P1.4: Compute raw unrounded float64 metrics (macro + pixel-weighted) and integer counts.
    Zero overlap frames are excluded from conflict average; if no frame has overlap > 0,
    conflict metrics are None (unavailable/N/A), NEVER 0.0.
    """
    n_f = len(rows)
    if n_f == 0:
        return {"eval_frames": 0}

    def _mean_raw(key: str) -> float | None:
        vals = [float(r[key]) for r in rows if r.get(key) is not None and np.isfinite(float(r[key]))]
        return float(np.mean(vals)) if vals else None

    def _sum_int(key: str) -> int:
        return int(sum(int(r.get(key, 0) or 0) for r in rows))

    # Pixel-weighted ratios from exact integer numerators and denominators
    def _pw_ratio(num_key: str, den_key: str) -> float | None:
        num = _sum_int(num_key)
        den = _sum_int(den_key)
        return (float(num) / float(den)) if den > 0 else None

    # Conflict stats: strictly over frames with overlap_raw_pixels > 0
    ov_rows = [r for r in rows if int(r.get("overlap_raw_pixels", 0)) > 0 and r.get("target_conflict_pct") is not None]
    ov_sum = _sum_int("overlap_raw_pixels")
    conf_sum = _sum_int("target_conflict_pixels")
    if ov_rows and ov_sum > 0:
        conf_vals = np.asarray([float(r["target_conflict_pct"]) for r in ov_rows], dtype=np.float64)
        macro_conf = float(np.mean(conf_vals))
        pw_conf = 100.0 * float(conf_sum) / float(ov_sum)
        p95_conf = float(np.percentile(conf_vals, 95))
        n_gt5 = int(np.count_nonzero(conf_vals > 5.0))
        n_ov_frames = len(ov_rows)
    else:
        macro_conf = pw_conf = p95_conf = None
        n_gt5 = 0
        n_ov_frames = 0

    return {
        "eval_frames": n_f,
        "depth_valid_abs_rel": dm_valid["abs_rel"],
        "depth_valid_delta1": dm_valid["delta1"],
        "depth_common_abs_rel": dm_common["abs_rel"],
        "depth_common_delta1": dm_common["delta1"],
        "depth_common_anchors": dm_common["count"],
        "depth_invalid_rate_pct": invalid_rate_pct,
        "raw_support_pct": 100.0 * (_mean_raw("raw_support_ratio") or 0.0),
        "eq_splat_pct": 100.0 * (_mean_raw("eq_splat_cov_ratio") or 0.0),
        "vr_splat_pct": 100.0 * (_mean_raw("vr_splat_cov_ratio") or 0.0),
        "eq_gain_pp": 100.0 * (_mean_raw("eq_hist_rec_splat_ratio") or 0.0),
        "vr_gain_pp": 100.0 * ((_mean_raw("vr_splat_cov_ratio") or 0.0) - (_mean_raw("curr_cov_ratio") or 0.0)),
        # Pixel-weighted & macro recovery on predicted surface-supported eligible holes (ground-depth-consistent & texture)
        "surf_elig_den_sum": _sum_int("surf_elig_den"),
        "eq_surf_gcons_num_sum": _sum_int("eq_surf_gcons_splat_num"),
        "eq_surf_tex_num_sum": _sum_int("eq_surf_tex_splat_num"),
        "eq_surf_gcons_pw_pct": (100.0 * _pw_ratio("eq_surf_gcons_splat_num", "surf_elig_den"))
        if _pw_ratio("eq_surf_gcons_splat_num", "surf_elig_den") is not None else None,
        "eq_surf_gcons_macro_pct": (100.0 * _mean_raw("eq_surf_gcons_splat_ratio"))
        if _mean_raw("eq_surf_gcons_splat_ratio") is not None else None,
        "eq_surf_tex_pw_pct": (100.0 * _pw_ratio("eq_surf_tex_splat_num", "surf_elig_den"))
        if _pw_ratio("eq_surf_tex_splat_num", "surf_elig_den") is not None else None,
        "vr_surf_gcons_pw_pct": (100.0 * _pw_ratio("vr_surf_gcons_splat_num", "surf_elig_den"))
        if _pw_ratio("vr_surf_gcons_splat_num", "surf_elig_den") is not None else None,
        "non_occ_elig_den_sum": _sum_int("non_occ_elig_den"),
        "eq_non_occ_gcons_pw_pct": (100.0 * _pw_ratio("eq_non_occ_gcons_splat_num", "non_occ_elig_den"))
        if _pw_ratio("eq_non_occ_gcons_splat_num", "non_occ_elig_den") is not None else None,
        "frustum_elig_den_sum": _sum_int("frustum_elig_den"),
        "lidar_elig_den_sum": _sum_int("surf_lidar_elig_den"),
        "eq_lidar_consistent_pw_pct": (100.0 * _pw_ratio("eq_surf_lidar_consistent_num", "surf_lidar_elig_den"))
        if _pw_ratio("eq_surf_lidar_consistent_num", "surf_lidar_elig_den") is not None else None,
        # Conflict diagnostics
        "overlap_px_sum": ov_sum,
        "conflict_px_sum": conf_sum,
        "valid_overlap_frames": n_ov_frames,
        "macro_conflict_pct": macro_conf,
        "pw_conflict_pct": pw_conf,
        "p95_conflict_pct": p95_conf,
        "frames_gt5_conflict": f"{n_gt5}/{n_ov_frames}",
        # Fidelity & violation sums
        "lidar_curr_ar": _mean_raw("lidar_curr_abs_rel"),
        "lidar_hist_raw_ar": _mean_raw("lidar_hist_raw_abs_rel"),
        "curr_rgb_violations_sum": _sum_int("curr_rgb_violations"),
        "curr_depth_violations_sum": _sum_int("curr_depth_violations"),
        "ego_overwrite_violations_sum": _sum_int("ego_overwrite_violations"),
        "future_obs_violations_sum": _sum_int("future_obs_violations"),
        "cache_bound_violations_sum": _sum_int("cache_bound_violations"),
    }


def run_gate_d1a(
    cfg: dict[str, Any],
    mode: str = "smoke",
    scenes_override: list[str] | None = None,
    candidates_override: list[str] | None = None,
    scale_artifact_override: str | None = None,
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
    default_out = d1_cfg["smoke_output_dir"] if mode == "smoke" else d1_cfg["full_output_dir"]
    out_dir = Path(out_dir_override or default_out).resolve()
    grids_dir = out_dir / "grids"
    masks_dir = out_dir / "masks"
    for d in (out_dir, grids_dir, masks_dir):
        d.mkdir(parents=True, exist_ok=True)

    loader = NuScenesRawLoader(dataroot=dataroot, version=ds_cfg["version"])
    dyn_labeler = DynamicBoxLabeler(loader.meta_dir)

    eval_scenes = list(scenes_override or d1_cfg["eval_scenes"])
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

    # P1.1: Load frozen DA2 518x294 scales (NO refitting during D1-A)
    need_da2 = any(c.startswith("da2_518") for c in cand_list)
    da2_fixed_scales: dict[str, float] = {}
    da2_scale_meta: dict[str, Any] = {}
    if need_da2:
        scale_path = scale_artifact_override or d1_cfg["da2_scale_artifact_path"]
        da2_fixed_scales, da2_scale_meta = load_frozen_da2_scales(scale_path, CAMERA_CHANNELS)
        print(f"[Gate D1-A] Loaded FROZEN DA2 518x294 scales from {da2_scale_meta['artifact_path']}")

    # Load batch equivalence metadata from runtime artifact if present (P2)
    batch_equiv_meta: dict[str, Any] = {}
    rt_art = Path(scale_artifact_override or d1_cfg["da2_scale_artifact_path"])
    if rt_art.exists():
        rt_doc = json.loads(rt_art.read_text(encoding="utf-8"))
        for k_rt in ("da2_518x294_fp16_fixed_scale", "unidepth_v2_vits_default", "unidepth_v2_vits_res0"):
            if k_rt in rt_doc:
                batch_equiv_meta[k_rt] = rt_doc[k_rt].get("batch_equivalence_6cam")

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

    # 1. Prepare scenes with sensor provenance, signed dt, missing sensors/anchors, and ground staleness
    scene_records: dict[str, list[dict[str, Any]]] = {}
    staleness_summary: dict[str, dict[str, Any]] = {}
    sensor_provenance_rows: list[dict[str, Any]] = []

    for sname in eval_scenes:
        scene = loader.resolve_scene(scene_name=sname)
        keyframes = loader.load_scene_keyframes(scene, channels=AUDIT_CHANNELS)
        rng = np.random.default_rng(int(gp_cfg["seed"]))
        tracker = CausalGroundPlaneTracker(gp_cfg)
        flist: list[dict[str, Any]] = []
        held_frames = 0
        max_stale_f = 0
        max_stale_s = 0.0
        signed_dts: list[float] = []
        missing_sensors = 0
        missing_anchor_cams = 0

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

            cam_imgs = {ch: (loader.load_camera_image_bgr(sd) if sd is not None else None) for ch, sd in cam_map.items()}
            pts_g = transform_points(lidar_sd.T_global_from_sensor, pts_lidar)
            dyn_flags = dyn_labeler.tag_points_global(kf.sample_token, pts_g)

            anchors_by_cam = {}
            for ch in CAMERA_CHANNELS:
                sd = cam_map[ch]
                dt_ms = cam_meta[ch]["dt_vs_target_ms"]
                if sd is None:
                    missing_sensors += 1
                    sensor_provenance_rows.append(
                        {"scene": sname, "frame_idx": i, "channel": ch, "present": False, "signed_dt_ms": None, "step_delta": None, "heldout_anchors": 0}
                    )
                    continue
                if dt_ms is not None:
                    signed_dts.append(float(dt_ms))
                anc = build_shared_lidar_anchors(
                    sname, i, kf.sample_token, sd, float(dt_ms),
                    pts_g, dyn_flags, work_w, work_h,
                    gc_cfg["lidar_association"], gc_cfg["alignment_c2b"], c5_cfg["eval"],
                )
                anchors_by_cam[ch] = anc
                n_ho = int(np.count_nonzero(anc.is_heldout_split))
                if n_ho == 0:
                    missing_anchor_cams += 1
                sensor_provenance_rows.append(
                    {"scene": sname, "frame_idx": i, "channel": ch, "present": True, "signed_dt_ms": dt_ms, "step_delta": cam_meta[ch]["step_delta"], "heldout_anchors": n_ho}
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
            "signed_sensor_dt_min_ms": round(min(signed_dts), 3) if signed_dts else None,
            "signed_sensor_dt_max_ms": round(max(signed_dts), 3) if signed_dts else None,
            "any_future_sensor": bool(any(d > 0.0 for d in signed_dts)),
            "missing_sensor_records": missing_sensors,
            "missing_anchor_camera_frames": missing_anchor_cams,
        }
        print(f"[Gate D1-A] Prepared {sname}: {len(flist)} KFs | ground_held={held_frames}, max_stale={max_stale_s:.2f}s, future_sensor={staleness_summary[sname]['any_future_sensor']}")

    # 2. Obtain fingerprinted quality-only depth maps
    use_d_cache = bool(d1_cfg.get("use_depth_cache_for_quality_only", True))
    d_cache_dir = Path(d1_cfg["depth_cache_dir"]).resolve() if use_d_cache else None
    dm_cfg = gc_cfg["depth_model"]
    ud_cfg = c5_cfg["unidepth"]

    need_ud_def = "unidepth_default_6cam" in cand_list
    need_ud_r0 = "unidepth_res0_3cam" in cand_list

    depths_store: dict[str, dict[str, dict[int, dict[str, np.ndarray]]]] = {}
    cache_fingerprints: dict[str, dict[str, Any]] = {}

    if need_da2:
        da2_meta = {
            "model_id": str(dm_cfg["model_id"]),
            "preprocess_mode": "fixed_518x294",
            "input_wh": [int(dm_cfg["input_width"]), int(dm_cfg["input_height"])],
            "output_wh": [work_w, work_h],
            "precision": "fp16",
        }
        est_da2 = MetricDepthEstimator(
            model_id=da2_meta["model_id"], device=str(dm_cfg["device"]), use_fp16=True,
            input_width=da2_meta["input_wh"][0], input_height=da2_meta["input_wh"][1],
            work_width=work_w, work_height=work_h, preprocess_mode="fixed_518x294",
        )
        depths_store["da2_518_fixed"] = {}
        for sname in eval_scenes:
            d_raw, h_c, m_c, fp = _get_or_predict_depths_fingerprinted(
                "da2_518", da2_meta, sname, scene_records[sname], CAMERA_CHANNELS, est_da2, d_cache_dir, use_d_cache
            )
            depths_store["da2_518_fixed"][sname] = {
                i: {ch: (d * np.float32(da2_fixed_scales[ch])) for ch, d in d_f.items()}
                for i, d_f in d_raw.items()
            }
            cache_fingerprints["da2_518"] = {"fingerprint": fp, **da2_meta}
            print(f"[Gate D1-A] DA2 518x294 {sname}: hits={h_c}, fresh={m_c}")
        est_da2.unload()
        gc.collect()

    if need_ud_def:
        ud_meta = {
            "model_id": str(ud_cfg["hf_model_id"]),
            "resolution_level": None,
            "internal_input_wh": [1036, 588],
            "output_wh": [work_w, work_h],
            "precision": "fp16" if bool(ud_cfg["use_fp16"]) else "fp32",
        }
        est_ud = UniDepthV2Estimator(
            hf_model_id=ud_meta["model_id"], hub_repo=str(ud_cfg["hub_repo"]),
            version=str(ud_cfg["version"]), backbone=str(ud_cfg["backbone"]),
            device=str(dm_cfg["device"]), use_fp16=bool(ud_cfg["use_fp16"]),
            work_height=work_h, work_width=work_w, resolution_level=None,
        )
        depths_store["unidepth_default"] = {}
        for sname in eval_scenes:
            d_s, h_c, m_c, fp = _get_or_predict_depths_fingerprinted(
                "unidepth_def", ud_meta, sname, scene_records[sname], CAMERA_CHANNELS, est_ud, d_cache_dir, use_d_cache
            )
            depths_store["unidepth_default"][sname] = d_s
            cache_fingerprints["unidepth_def"] = {"fingerprint": fp, **ud_meta}
            print(f"[Gate D1-A] UniDepth default {sname}: hits={h_c}, fresh={m_c}")
        est_ud.unload()
        gc.collect()

    if need_ud_r0:
        r0_meta = {
            "model_id": str(ud_cfg["hf_model_id"]),
            "resolution_level": 0,
            "internal_input_wh": [658, 378],
            "output_wh": [work_w, work_h],
            "precision": "fp16" if bool(ud_cfg["use_fp16"]) else "fp32",
        }
        est_r0 = UniDepthV2Estimator(
            hf_model_id=r0_meta["model_id"], hub_repo=str(ud_cfg["hub_repo"]),
            version=str(ud_cfg["version"]), backbone=str(ud_cfg["backbone"]),
            device=str(dm_cfg["device"]), use_fp16=bool(ud_cfg["use_fp16"]),
            work_height=work_h, work_width=work_w, resolution_level=0,
        )
        depths_store["unidepth_res0"] = {}
        for sname in eval_scenes:
            d_s, h_c, m_c, fp = _get_or_predict_depths_fingerprinted(
                "unidepth_res0", r0_meta, sname, scene_records[sname], fwd_cams, est_r0, d_cache_dir, use_d_cache
            )
            depths_store["unidepth_res0"][sname] = d_s
            cache_fingerprints["unidepth_res0"] = {"fingerprint": fp, **r0_meta}
            print(f"[Gate D1-A] UniDepth res0 (3-fwd) {sname}: hits={h_c}, fresh={m_c}")
        est_r0.unload()
        gc.collect()

    cand_spec: dict[str, tuple[str, tuple[str, ...]]] = {
        "da2_518_fixed_6cam": ("da2_518_fixed", CAMERA_CHANNELS),
        "da2_518_fixed_3cam": ("da2_518_fixed", fwd_cams),
        "unidepth_default_6cam": ("unidepth_default", CAMERA_CHANNELS),
        "unidepth_res0_3cam": ("unidepth_res0", fwd_cams),
    }

    # P2: Pre-sample depth at shared held-out LiDAR anchors to report BOTH per-candidate valid AND common-anchor accuracy
    sampled_preds: dict[tuple[str, str, int, str], tuple[np.ndarray, np.ndarray]] = {}
    for cname in cand_list:
        d_key, cam_set = cand_spec[cname]
        for sname in eval_scenes:
            for fr in scene_records[sname]:
                i = fr["frame_idx"]
                for ch in cam_set:
                    anc = fr["anchors_by_cam"].get(ch)
                    if anc is None:
                        continue
                    sampled_preds[(cname, sname, i, ch)] = sample_depth_at_anchors(
                        depths_store[d_key][sname][i][ch], anc.uv_work
                    )

    depth_valid_table: dict[tuple[str, str], dict[str, Any]] = {}
    depth_common_table: dict[tuple[str, str], dict[str, Any]] = {}
    depth_invalid_pct_table: dict[tuple[str, str], float] = {}

    for sname in eval_scenes:
        # Build common validity mask per (frame_idx, ch) across all candidates that include ch
        common_vm: dict[tuple[int, str], np.ndarray] = {}
        for fr in scene_records[sname]:
            i = fr["frame_idx"]
            for ch in CAMERA_CHANNELS:
                anc = fr["anchors_by_cam"].get(ch)
                if anc is None:
                    continue
                cm = anc.is_heldout_split.copy()
                for cname in cand_list:
                    if ch in cand_spec[cname][1]:
                        _, vm = sampled_preds[(cname, sname, i, ch)]
                        cm &= vm
                common_vm[(i, ch)] = cm

        for cname in cand_list:
            cam_set = cand_spec[cname][1]
            pv_l, zv_l, pc_l, zc_l = [], [], [], []
            tot_ho = inv_ho = 0
            for fr in scene_records[sname]:
                i = fr["frame_idx"]
                for ch in cam_set:
                    anc = fr["anchors_by_cam"].get(ch)
                    if anc is None:
                        continue
                    pv, vm = sampled_preds[(cname, sname, i, ch)]
                    ho = anc.is_heldout_split
                    tot_ho += int(np.count_nonzero(ho))
                    inv_ho += int(np.count_nonzero(ho & (~vm)))
                    use_v = ho & vm
                    use_c = common_vm[(i, ch)]
                    if np.any(use_v):
                        pv_l.append(pv[use_v])
                        zv_l.append(anc.z_lidar_m[use_v])
                    if np.any(use_c):
                        pc_l.append(pv[use_c])
                        zc_l.append(anc.z_lidar_m[use_c])
            depth_valid_table[(sname, cname)] = compute_depth_error_metrics(
                np.concatenate(pv_l) if pv_l else np.array([]), np.concatenate(zv_l) if zv_l else np.array([])
            )
            depth_common_table[(sname, cname)] = compute_depth_error_metrics(
                np.concatenate(pc_l) if pc_l else np.array([]), np.concatenate(zc_l) if zc_l else np.array([])
            )
            depth_invalid_pct_table[(sname, cname)] = 100.0 * float(inv_ho) / max(float(tot_ho), 1.0)

    # 3. Run strictly causal temporal fusion (K0/K5/K10) with equal-footprint & visibility/ground checks
    frame_rows: list[dict[str, Any]] = []
    for cname in cand_list:
        d_key, cam_set = cand_spec[cname]
        for sname in eval_scenes:
            flist = scene_records[sname]
            num_f = len(flist)
            eval_kf_set = set(k for k in vis_kfs if k < num_f) if mode == "smoke" else set(range(num_f))

            print(f"[Gate D1-A] Evaluating {cname} on {sname} (eval_kfs={len(eval_kf_set)}, cams={len(cam_set)})...")
            origin_global = flist[0]["lidar_sd"].ego_pose.T_global_from_ego[:3, 3].copy()
            surfel_cache = LocalSurfelCache(cache_cfg, origin_global=origin_global)

            for i, fr in enumerate(flist):
                gp_state = fr["gp_state"]
                T_g_e = fr["lidar_sd"].ego_pose.T_global_from_ego
                ego_xyz = T_g_e[:3, 3]
                target_ts = fr["target_ts"]

                d_curr_sub = {ch: depths_store[d_key][sname][i][ch] for ch in cam_set if ch in depths_store[d_key][sname][i]}
                cam_map_sub = {ch: fr["cam_map"][ch] for ch in cam_set}
                cam_imgs_sub = {ch: fr["cam_imgs"][ch] for ch in cam_set}

                curr_bundle, _ = unproject_dense_depth_to_global(
                    variant=cname, depth_maps_by_cam=d_curr_sub, cam_samples=cam_map_sub, cam_images_bgr=cam_imgs_sub,
                    T_global_from_ego_target=T_g_e, ground_normal_ego=gp_state.normal, ground_d_ego=gp_state.d,
                    ego_bbox=ego_bbox, min_depth_m=float(gc_cfg["depth_filtering"]["min_depth_m"]),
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
                        current_depth_maps=d_curr_sub, current_cam_samples=cam_map_sub, current_frame_idx=i
                    )

                    T_e_c = build_chase_camera_ego_pose(
                        height_above_ground_m=h_primary, z_ground_ego_m=gp_state.z_ground_ego_m,
                        back_dist_m=float(cc_cfg["back_dist_m"]), lookahead_dist_m=float(cc_cfg["lookahead_dist_m"]),
                        target_height_above_ground_m=float(cc_cfg["target_height_above_ground_m"]),
                    )
                    T_g_c = T_g_e @ T_e_c
                    T_c_e = invert_se3(T_e_c)
                    res_curr = point_renderer.render(curr_bundle, T_g_e, T_e_c, gp_state.normal, gp_state.d, max_splat_radius_px=2)

                    orig_e, dirs_e = generate_chase_camera_rays(intr, T_e_c)
                    reg_nf, pts_nf_ego, _, _ = intersect_rays_flat_ground(
                        orig_e, dirs_e, gp_state.normal, gp_state.d, max_ground_range_m=float(nf_cfg["max_ground_radius_m"])
                    )
                    near_field_mask = (reg_nf == REGION_GROUND_SUPPORTED) & (~res_curr.ego_mask)
                    above_horizon_mask = (dirs_e[..., 2] > 0.0) & (~res_curr.ego_mask)

                    # Expected optical Z-depth of ground plane in target chase camera (P1.3)
                    H_c, W_c = res_curr.ego_mask.shape
                    expected_ground_z_chase = np.full((H_c, W_c), np.nan, dtype=np.float32)
                    nf_y, nf_x = np.nonzero(near_field_mask)
                    if nf_y.size > 0:
                        pts_nf_chase = transform_points(T_c_e, pts_nf_ego[nf_y, nf_x])
                        expected_ground_z_chase[nf_y, nf_x] = pts_nf_chase[:, 2].astype(np.float32)

                    nf_holes_d0 = near_field_mask & (~res_curr.splat_coverage_mask)
                    hy, hx = np.nonzero(nf_holes_d0)
                    hole_pts_global = transform_points(T_g_e, pts_nf_ego[hy, hx]) if hy.size > 0 else np.zeros((0, 3))

                    chase_lidar_gt = project_lidar_gt_to_chase_camera(
                        fr["pts_lidar_global"], T_g_c, intr, res_curr.ego_mask
                    )

                    fused_vis_by_k: dict[int, FusedRenderResult] = {}
                    for k in windows:
                        if k == 0:
                            fru_2d = np.zeros_like(nf_holes_d0)
                            noc_2d = np.zeros_like(nf_holes_d0)
                            sup_2d = np.zeros_like(nf_holes_d0)
                            res_hist_eq = res_hist_vr = None
                            c_stats = {"cache_total_surfels": len(surfel_cache), "window_surfels_exported": 0}
                        else:
                            past_cams = [flist[j]["cam_map"] for j in range(max(0, i - k), i)]
                            past_ds = [depths_store[d_key][sname][j] for j in range(max(0, i - k), i)]
                            fru_1d, noc_1d, sup_1d = compute_historical_visibility_masks(
                                hole_pts_global, past_cams, past_ds, cam_set,
                                min_depth_m=float(nf_cfg["eligible_min_cam_depth_m"]),
                                max_depth_m=float(nf_cfg["eligible_max_cam_depth_m"]),
                                vis_abs_tol_m=float(vc_cfg["abs_tol_m"]),
                                vis_rel_tol=float(vc_cfg["rel_tol"]),
                            )
                            fru_2d = np.zeros_like(nf_holes_d0)
                            noc_2d = np.zeros_like(nf_holes_d0)
                            sup_2d = np.zeros_like(nf_holes_d0)
                            if hy.size > 0:
                                fru_2d[hy, hx] = fru_1d
                                noc_2d[hy, hx] = noc_1d
                                sup_2d[hy, hx] = sup_1d

                            hb_eq, c_stats = surfel_cache.export_window_bundle(
                                i, target_ts, k, valid_mask=hist_valid_mask, variant_name=f"D1A-eq-K{k}", use_voxel_radius=False
                            )
                            res_hist_eq = point_renderer.render(hb_eq, T_g_e, T_e_c, gp_state.normal, gp_state.d, max_splat_radius_px=2)

                            hb_vr, _ = surfel_cache.export_window_bundle(
                                i, target_ts, k, valid_mask=hist_valid_mask, variant_name=f"D1A-vr-K{k}", use_voxel_radius=True
                            )
                            res_hist_vr = point_renderer.render(hb_vr, T_g_e, T_e_c, gp_state.normal, gp_state.d, max_splat_radius_px=2)

                        fused_eq = fuse_current_and_history_renders(
                            f"D1A-eq-K{k}", res_curr, res_hist_eq, near_field_mask, above_horizon_mask,
                            sup_2d, cache_cfg, chase_lidar_gt
                        )
                        fused_vr = (
                            fuse_current_and_history_renders(
                                f"D1A-vr-K{k}", res_curr, res_hist_vr, near_field_mask, above_horizon_mask,
                                sup_2d, cache_cfg, chase_lidar_gt
                            )
                            if res_hist_vr is not None else fused_eq
                        )
                        fused_vis_by_k[k] = fused_eq

                        # P1.3: Ground-depth-consistent & LiDAR-supported recovery counts
                        g_eq_sup = evaluate_recovered_ground_geometry(
                            sup_2d, fused_eq, expected_ground_z_chase, chase_lidar_gt,
                            abs_tol_m=float(vc_cfg["abs_tol_m"]), rel_tol=float(vc_cfg["rel_tol"]),
                        )
                        g_vr_sup = evaluate_recovered_ground_geometry(
                            sup_2d, fused_vr, expected_ground_z_chase, chase_lidar_gt,
                            abs_tol_m=float(vc_cfg["abs_tol_m"]), rel_tol=float(vc_cfg["rel_tol"]),
                        )
                        g_eq_noc = evaluate_recovered_ground_geometry(
                            noc_2d, fused_eq, expected_ground_z_chase, None,
                            abs_tol_m=float(vc_cfg["abs_tol_m"]), rel_tol=float(vc_cfg["rel_tol"]),
                        )

                        # P1.5: Current-frame fidelity & invariant verification
                        viol = verify_current_frame_fidelity(res_curr, fused_eq, surfel_cache, i, cache_cfg.max_points)

                        m_eq = fused_eq.metrics
                        m_vr = fused_vr.metrics
                        ov_px = int(m_eq["overlap_raw_pixels"])
                        conf_pct_val = float(m_eq["target_conflict_pct_of_overlap"]) if ov_px > 0 else None

                        frame_rows.append(
                            {
                                "scene": sname,
                                "candidate": cname,
                                "frame_idx": i,
                                "history_window_k": k,
                                "ground_staleness_s": gp_state.staleness_s if np.isfinite(gp_state.staleness_s) else None,
                                "cache_total_surfels": c_stats["cache_total_surfels"],
                                "freespace_rejected": fs_stats["freespace_rejected"],
                                "raw_support_ratio": float(m_eq["raw_point_support_ratio"]),
                                "eq_splat_cov_ratio": float(m_eq["splat_coverage_ratio"]),
                                "vr_splat_cov_ratio": float(m_vr["splat_coverage_ratio"]),
                                "curr_cov_ratio": float(m_eq["current_coverage_ratio"]),
                                "eq_hist_rec_splat_ratio": float(m_eq["historical_recovered_splat_ratio"]),
                                "eq_hist_rec_raw_ratio": float(m_eq["historical_recovered_raw_ratio"]),
                                # P1.2 & P1.3 integer counts & ratios
                                "frustum_elig_den": int(np.count_nonzero(fru_2d)),
                                "non_occ_elig_den": g_eq_noc["elig_den"],
                                "eq_non_occ_gcons_splat_num": g_eq_noc["ground_consistent_splat_num"],
                                "surf_elig_den": g_eq_sup["elig_den"],
                                "eq_surf_tex_splat_num": g_eq_sup["tex_rec_splat_num"],
                                "eq_surf_gcons_splat_num": g_eq_sup["ground_consistent_splat_num"],
                                "eq_surf_gcons_splat_ratio": (
                                    float(g_eq_sup["ground_consistent_splat_num"]) / float(g_eq_sup["elig_den"])
                                    if g_eq_sup["elig_den"] > 0 else None
                                ),
                                "vr_surf_gcons_splat_num": g_vr_sup["ground_consistent_splat_num"],
                                "surf_lidar_elig_den": g_eq_sup["lidar_elig_den"],
                                "eq_surf_lidar_consistent_num": g_eq_sup["lidar_consistent_splat_num"],
                                # P1.4 conflict (None when overlap_raw_pixels == 0)
                                "overlap_raw_pixels": ov_px,
                                "target_conflict_pixels": int(m_eq["target_conflict_pixels"]),
                                "target_conflict_pct": conf_pct_val,
                                "static_med_diff_m": m_eq["static_med_abs_diff_m"],
                                "static_within_10pct": m_eq["static_pct_within_10pct"],
                                "lidar_curr_abs_rel": m_eq["chase_lidar_curr_abs_rel"],
                                "lidar_hist_raw_abs_rel": m_eq["chase_lidar_hist_raw_abs_rel"],
                                **viol,
                            }
                        )

                    if i in vis_kfs:
                        grid = _build_d0_progression_grid(sname, i, f"{cname}_equal_footprint", fused_vis_by_k, windows)
                        cv2.imwrite(str(grids_dir / f"{sname}_kf_{i:03d}_{cname}_d1a_eq.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 92])
                        # P2: Export raw provenance, raw support, splat and conflict masks for K=max(windows)
                        fk = fused_vis_by_k[max(windows)]
                        pfx = masks_dir / f"{sname}_kf_{i:03d}_{cname}_k{max(windows)}"
                        cv2.imwrite(f"{pfx}_prov.png", colorize_provenance_map(fk.provenance_map, fk.conflict_mask))
                        cv2.imwrite(f"{pfx}_raw_support.png", (fk.raw_point_mask.astype(np.uint8) * 255))
                        cv2.imwrite(f"{pfx}_splat.png", (fk.splat_coverage_mask.astype(np.uint8) * 255))
                        cv2.imwrite(f"{pfx}_conflict.png", (fk.conflict_mask.astype(np.uint8) * 255))

                ins_bundle = _stride_bundle(curr_bundle, cache_cfg.insert_stride_px)
                surfel_cache.insert(ins_bundle, frame_idx=i, timestamp_us=target_ts, ego_xyz_global=ego_xyz)

    # 4. Write per-frame CSVs & aggregate paired subsets (all_paired: frame_idx>=1, kf005_onward: frame_idx>=5)
    with (out_dir / "d1a_frame_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(frame_rows[0].keys()))
        w.writeheader()
        w.writerows(frame_rows)

    with (out_dir / "sensor_provenance.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sensor_provenance_rows[0].keys()))
        w.writeheader()
        w.writerows(sensor_provenance_rows)

    summary_rows: list[dict[str, Any]] = []
    verdict_by_cand: dict[str, dict[str, Any]] = {}
    primary_k = max(windows)

    for cname in cand_list:
        cand_num_pass = True
        scene_checks: dict[str, dict[str, Any]] = {}
        for sname in eval_scenes:
            dm_v = depth_valid_table[(sname, cname)]
            dm_c = depth_common_table[(sname, cname)]
            inv_pct = depth_invalid_pct_table[(sname, cname)]

            for subset_name, min_fi in (("all_paired_f1", 1), ("kf005_onward", 5)):
                for k in windows:
                    sub = [
                        r for r in frame_rows
                        if r["scene"] == sname and r["candidate"] == cname
                        and int(r["history_window_k"]) == k and int(r["frame_idx"]) >= min_fi
                    ]
                    if not sub:
                        continue
                    agg = _aggregate_subset(sub, dm_v, dm_c, inv_pct)
                    rec = {"subset": subset_name, "scene": sname, "candidate": cname, "k": k, **agg}
                    summary_rows.append(rec)

                    # Evaluate LOCKED numerical criteria on unrounded float64 at primary_k on all_paired_f1
                    if subset_name == "all_paired_f1" and k == primary_k:
                        ok_depth = (
                            dm_c["count"] > 0
                            and dm_c["abs_rel"] is not None and dm_c["delta1"] is not None
                            and (float(dm_c["abs_rel"]) <= float(locked["max_abs_rel"]))
                            and (float(dm_c["delta1"]) >= float(locked["min_delta1"]))
                        )
                        ok_gain = agg["eq_gain_pp"] >= float(locked["min_coverage_gain_pp"])
                        ok_nf = (
                            agg["surf_elig_den_sum"] > 0
                            and agg["eq_surf_gcons_pw_pct"] is not None
                            and (agg["eq_surf_gcons_pw_pct"] >= float(locked["min_vis_eligible_nf_recovery_pct"]))
                        )
                        ok_conf = (
                            agg["valid_overlap_frames"] > 0
                            and agg["macro_conflict_pct"] is not None
                            and (agg["macro_conflict_pct"] <= float(locked["max_target_conflict_pct_every_scene"]))
                        )
                        ok_viol = (
                            agg["curr_rgb_violations_sum"] == 0
                            and agg["curr_depth_violations_sum"] == 0
                            and agg["ego_overwrite_violations_sum"] == 0
                            and agg["future_obs_violations_sum"] == 0
                            and agg["cache_bound_violations_sum"] == 0
                        )
                        scene_pass = bool(ok_depth and ok_gain and ok_nf and ok_conf and ok_viol)
                        if not scene_pass:
                            cand_num_pass = False
                        scene_checks[sname] = {
                            "depth_common_pass": ok_depth,
                            "eq_cov_gain_pass": ok_gain,
                            "eq_surf_gcons_pw_nf_pass": ok_nf,
                            "macro_conflict_pass": ok_conf,
                            "zero_fidelity_violations": ok_viol,
                            "scene_numerical_pass": scene_pass,
                        }

        # P1.6: Smoke mode is execution validation ONLY; Full mode separates numerical pass from human visual review
        if mode == "smoke":
            status_label = "SMOKE_EXECUTION_ONLY (DO NOT USE FOR D1-B OR FINAL STOP VERDICT)"
        else:
            status_label = (
                "NUMERICAL_PASS_PENDING_HUMAN_VISUAL_REVIEW" if cand_num_pass else "NUMERICAL_FAIL"
            )
        verdict_by_cand[cname] = {
            "mode": mode,
            "numerical_criteria_pass": None if mode == "smoke" else cand_num_pass,
            "human_visual_review_status": "NOT_APPLICABLE_SMOKE" if mode == "smoke" else "PENDING_HUMAN_INSPECTION",
            "status": status_label,
            "per_scene_numerical": scene_checks,
        }

    with (out_dir / "d1a_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    summary_doc = {
        "gate": "Gate D1-A — Joint Quality Validation (P1/P2 Patched)",
        "mode": mode,
        "privileged_inputs_disclosure": {
            "lidar_ground_plane": "PRIVILEGED (causal RANSAC from nuScenes LiDAR)",
            "dataset_ego_pose": "PRIVILEGED (nuScenes ground-truth ego pose)",
            "predicted_surface_support_note": "Predicted surface-supported eligibility uses past predicted depth maps and is NOT independently verified ground truth.",
        },
        "eval_scenes": eval_scenes,
        "frozen_da2_518_scales": da2_fixed_scales,
        "frozen_da2_scale_meta": da2_scale_meta,
        "batch_equivalence_from_track2": batch_equiv_meta,
        "quality_only_depth_cache_fingerprints": cache_fingerprints,
        "ground_and_sensor_staleness": staleness_summary,
        "locked_criteria": locked,
        "verdict_by_candidate": verdict_by_cand,
        "summary_rows": summary_rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary_doc, indent=2), encoding="utf-8")

    def _fmt(v: Any, spec: str = ".2f") -> str:
        return "N/A" if v is None else format(float(v), spec)

    lines = [
        "==========================================================================================================================================",
        f"OPEN REALITY VIEW — GATE D1-A: JOINT QUALITY VALIDATION ({mode.upper()})",
        "==========================================================================================================================================",
        f"Eval Scenes : {eval_scenes} | Privileged inputs: LiDAR causal ground plane + nuScenes ego pose",
        f"DA2 Scales  : FROZEN from {da2_scale_meta.get('artifact_path', 'N/A')} (NO refitting)",
        f"Locked Gate : Common AbsRel<={locked['max_abs_rel']} & d1>={locked['min_delta1']} | EqGain>={locked['min_coverage_gain_pp']}pp | PW EqSurfGConsNF>={locked['min_vis_eligible_nf_recovery_pct']}% | MacroConf<={locked['max_target_conflict_pct_every_scene']}% EVERY scene",
        "",
        "--- 1. Paired Metrics (subset = all_paired_f1; kf005_onward also exported in d1a_summary.csv) ---",
        f"  {'Scene':<10} | {'Candidate':<21} | {'K':>2} | {'ComAR':>6} | {'ComD1':>5} | {'EqSpl':>5} | {'VrSpl':>5} | {'EqGn':>5} | {'SurfGC':>6} | {'SurfTx':>6} | {'LiGC':>5} | {'MConf':>5} | {'PWConf':>6} | {'F>5%':>6} | {'Viol':>4}",
        "  " + "-" * 134,
    ]
    for r in summary_rows:
        if r["subset"] != "all_paired_f1":
            continue
        viol_tot = (
            r["curr_rgb_violations_sum"] + r["curr_depth_violations_sum"]
            + r["ego_overwrite_violations_sum"] + r["future_obs_violations_sum"] + r["cache_bound_violations_sum"]
        )
        lines.append(
            f"  {r['scene']:<10} | {r['candidate']:<21} | {r['k']:2d} | {_fmt(r['depth_common_abs_rel'], '.4f'):>6} | "
            f"{_fmt(r['depth_common_delta1'], '.3f'):>5} | {_fmt(r['eq_splat_pct'], '.1f'):>5} | {_fmt(r['vr_splat_pct'], '.1f'):>5} | "
            f"{_fmt(r['eq_gain_pp'], '+.1f'):>5} | {_fmt(r['eq_surf_gcons_pw_pct'], '.1f'):>6} | {_fmt(r['eq_surf_tex_pw_pct'], '.1f'):>6} | "
            f"{_fmt(r['eq_lidar_consistent_pw_pct'], '.1f'):>5} | {_fmt(r['macro_conflict_pct'], '.2f'):>5} | "
            f"{_fmt(r['pw_conflict_pct'], '.2f'):>6} | {r['frames_gt5_conflict']:>6} | {viol_tot:4d}"
        )

    lines += ["", "--- 2. Verdict Status (Smoke = Execution Validation ONLY; Full = Numerical + Pending Human Visual Review) ---"]
    for cname, v in verdict_by_cand.items():
        lines.append(f"  {cname:<22}: {v['status']}")

    lines += ["", "--- 3. Ground & Sensor Staleness ---"]
    for sname, st in staleness_summary.items():
        lines.append(f"  {sname:<10}: {json.dumps(st)}")

    lines += ["", f"Outputs saved to: {out_dir}", "=========================================================================================================================================="]
    txt = "\n".join(lines) + "\n"
    (out_dir / "summary.txt").write_text(txt, encoding="utf-8")
    print(txt)
    return out_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gate D1-A: Joint Quality Validation (P1/P2 Patched).")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--scenes", nargs="+", default=None)
    parser.add_argument("--candidates", nargs="+", default=None)
    parser.add_argument("--scale_artifact", type=str, default=None)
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
        scale_artifact_override=args.scale_artifact,
        dataroot_override=args.dataroot,
        out_dir_override=args.out_dir,
    )


if __name__ == "__main__":
    main()