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
)
from src.geometry.ground_plane import CausalGroundPlaneTracker, estimate_local_ground_plane
from src.geometry.projection import BowlConfig, EgoBBox, ProjectionConfig
from src.geometry.transforms import transform_points
from src.geometry.virtual_camera import build_chase_camera_ego_pose, build_intrinsics_from_hfov
from src.rendering.bowl_renderer import (
    BowlRenderer,
    RenderResult,
    build_diagnostic_grid,
    build_height_comparison_grid,
    colorize_binary_mask,
    colorize_grazing_conf,
    colorize_source_cam_id,
    colorize_surface_region,
)


def _timing_stats(values_ms: list[float]) -> dict[str, float]:
    if not values_ms:
        return {"mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}
    arr = np.asarray(values_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(np.mean(arr)), 3),
        "median_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "min_ms": round(float(np.min(arr)), 3),
        "max_ms": round(float(np.max(arr)), 3),
    }


def run_gate_b(
    cfg: dict[str, Any],
    dataroot_override: str | None = None,
    scene_override: str | None = None,
    out_dir_override: str | None = None,
) -> Path:
    ds_cfg = cfg["dataset"]
    gp_cfg = cfg["ground_plane"]
    cc_cfg = cfg["chase_camera"]
    gb_cfg = cfg["gate_b"]

    if str(gp_cfg.get("mode", "causal_running_median")) != "causal_running_median":
        raise ValueError(
            "Gate B enforces strictly causal evaluation (ground_plane.mode must be 'causal_running_median')."
        )

    dataroot = dataroot_override or os.environ.get("ORV_NUSCENES_ROOT") or ds_cfg["dataroot"]
    out_dir = Path(out_dir_override or gb_cfg["output_dir"]).resolve()
    rgb_comp_dir = out_dir / "rgb_comparisons"
    grids_dir = out_dir / "grids"
    maps_dir = out_dir / "maps"
    videos_dir = out_dir / "videos"
    for d in (out_dir, rgb_comp_dir, grids_dir, maps_dir):
        d.mkdir(parents=True, exist_ok=True)

    loader = NuScenesRawLoader(dataroot=dataroot, version=ds_cfg["version"])
    scene = loader.resolve_scene(
        scene_token=ds_cfg.get("scene_token"),
        scene_name=scene_override or ds_cfg.get("scene_name"),
        scene_index=int(ds_cfg.get("scene_index", 0)),
    )
    keyframes = loader.load_scene_keyframes(scene, channels=AUDIT_CHANNELS)
    num_frames = len(keyframes)

    heights_m = [float(h) for h in cc_cfg["heights_above_ground_m"]]
    comp_kfs = {int(k) for k in gb_cfg["comparison_keyframes"] if 0 <= int(k) < num_frames}
    causal_sensors = bool(gb_cfg.get("causal_sensors", True))

    intr = build_intrinsics_from_hfov(
        width=int(cc_cfg["width"]),
        height=int(cc_cfg["height"]),
        hfov_deg=float(cc_cfg["hfov_deg"]),
    )
    renderer = BowlRenderer(
        intr=intr,
        ego_bbox=EgoBBox.from_dict(gb_cfg["ego_bbox"]),
        bowl_cfg=BowlConfig.from_dict(gb_cfg["bowl"]),
        proj_cfg=ProjectionConfig.from_dict(gb_cfg["projection"]),
        camera_channels=CAMERA_CHANNELS,
    )

    rng = np.random.default_rng(int(gp_cfg["seed"]))
    tracker = CausalGroundPlaneTracker(gp_cfg)

    # Native keyframe FPS for preview video (explicitly NOT 30 FPS reconstruction)
    lidar_ts_all = np.asarray([kf.lidar_timestamp_us for kf in keyframes], dtype=np.int64)
    native_fps = (
        float(1e6 / np.median(np.diff(lidar_ts_all))) if num_frames >= 2 else 2.0
    )
    save_video = bool(gb_cfg.get("save_preview_video", True))
    video_h = float(gb_cfg.get("preview_video_height_m", 2.6))
    video_writers: dict[str, cv2.VideoWriter] = {}
    if save_video and video_h in heights_m:
        videos_dir.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vtag = f"h_{video_h:.1f}".replace(".", "p")
        for bname in ("B0", "B1"):
            vpath = videos_dir / f"preview_{bname.lower()}_{vtag}_native_{native_fps:.1f}hz.mp4"
            video_writers[bname] = cv2.VideoWriter(str(vpath), fourcc, native_fps, (intr.width, intr.height))

    csv_rows: list[dict[str, Any]] = []
    io_ms_list: list[float] = []
    ground_ms_list: list[float] = []
    timings_by_cfg: dict[str, dict[str, list[float]]] = {}
    for bname in ("B0", "B1"):
        for h in heights_m:
            key = f"{bname}_h_{h:.1f}"
            timings_by_cfg[key] = {"projection_ms": [], "blending_ms": [], "total_ms": []}

    causal_stepback_total = 0
    causal_unavailable_cams_total = 0
    ground_source_counts: dict[str, int] = {}

    for i, kf in enumerate(keyframes):
        lidar_sd = kf.sensors[LIDAR_CHANNEL]
        target_ts = lidar_sd.timestamp_us

        # 1. Strictly causal sensor lookup + I/O timing
        t_io0 = time.perf_counter()
        pts_lidar = loader.load_lidar_xyz(lidar_sd)
        if causal_sensors:
            cam_map, cam_meta = loader.resolve_causal_sensors_for_keyframe(
                kf, render_target_timestamp_us=target_ts, channels=CAMERA_CHANNELS
            )
            for ch in CAMERA_CHANNELS:
                if cam_meta[ch]["step_delta"] < 0:
                    causal_stepback_total += 1
                if not cam_meta[ch]["available"]:
                    causal_unavailable_cams_total += 1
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
        io_ms_list.append(io_ms)

        # 2. Strictly causal local ground plane estimation
        t_gp0 = time.perf_counter()
        pts_ego = transform_points(lidar_sd.calibrated_sensor.T_ego_from_sensor, pts_lidar)
        raw_gp = estimate_local_ground_plane(pts_ego, gp_cfg, rng)
        gp_state = tracker.update(target_ts, raw_gp)
        t_gp1 = time.perf_counter()
        gp_ms = (t_gp1 - t_gp0) * 1000.0
        ground_ms_list.append(gp_ms)

        ground_source_counts[gp_state.source] = ground_source_counts.get(gp_state.source, 0) + 1
        if not gp_state.available:
            raise RuntimeError(
                f"Ground plane unavailable at frame {i} (source={gp_state.source}). "
                f"Set ground_plane.initial_prior_z_ego_m if initial prior fallback is desired."
            )

        T_global_from_ego = lidar_sd.ego_pose.T_global_from_ego
        frame_results_by_h: dict[float, tuple[RenderResult, RenderResult]] = {}

        # 3. Render B0 and B1 at each target height (2.2m, 2.6m, 3.2m)
        for h in heights_m:
            T_ego_from_chase = build_chase_camera_ego_pose(
                height_above_ground_m=h,
                z_ground_ego_m=gp_state.z_ground_ego_m,
                back_dist_m=float(cc_cfg["back_dist_m"]),
                lookahead_dist_m=float(cc_cfg["lookahead_dist_m"]),
                target_height_above_ground_m=float(cc_cfg["target_height_above_ground_m"]),
                lateral_offset_m=float(cc_cfg.get("lateral_offset_m", 0.0)),
            )

            res_pair: dict[str, RenderResult] = {}
            for bname in ("B0", "B1"):
                res = renderer.render(
                    baseline=bname,
                    T_global_from_ego_target=T_global_from_ego,
                    T_ego_from_chase=T_ego_from_chase,
                    ground_normal_ego=gp_state.normal,
                    ground_d_ego=gp_state.d,
                    source_cameras=cam_map,
                    source_images_bgr=cam_imgs,
                )
                res_pair[bname] = res

                tkey = f"{bname}_h_{h:.1f}"
                proj_ms = res.timings_ms["projection_ms"]
                blend_ms = res.timings_ms["blending_ms"]
                tot_ms = io_ms + gp_ms + proj_ms + blend_ms
                timings_by_cfg[tkey]["projection_ms"].append(proj_ms)
                timings_by_cfg[tkey]["blending_ms"].append(blend_ms)
                timings_by_cfg[tkey]["total_ms"].append(tot_ms)

                row: dict[str, Any] = {
                    "frame_idx": i,
                    "sample_token": kf.sample_token,
                    "sample_timestamp_us": kf.sample_timestamp_us,
                    "lidar_timestamp_us": lidar_sd.timestamp_us,
                    "render_target_timestamp_us": target_ts,
                    "baseline": bname,
                    "height_m": h,
                    "ground_source": gp_state.source,
                    "z_ground_causal_m": round(gp_state.z_ground_ego_m, 5),
                    "io_ms": round(io_ms, 3),
                    "ground_ms": round(gp_ms, 3),
                    "projection_ms": round(proj_ms, 3),
                    "blending_ms": round(blend_ms, 3),
                    "total_ms": round(tot_ms, 3),
                }
                for mk, mv in res.metrics.items():
                    row[mk] = round(mv, 6)
                csv_rows.append(row)

            frame_results_by_h[h] = (res_pair["B0"], res_pair["B1"])

            # Write native-rate preview video frame for selected height
            if video_writers and abs(h - video_h) < 1e-6:
                for bname in ("B0", "B1"):
                    frame_vis = res_pair[bname].rgb_bgr.copy()
                    m = res_pair[bname].metrics
                    cv2.rectangle(frame_vis, (0, 0), (intr.width, 32), (15, 15, 15), -1)
                    cv2.putText(
                        frame_vis,
                        f"{scene.name} KF{i:03d}/{num_frames-1} (native {native_fps:.1f}Hz) | {bname} h={h:.1f}m | "
                        f"GndTex={100*m['ground_supported_textured_ratio_non_ego']:.1f}% | "
                        f"BowlPrior={100*m['assumed_bowl_textured_ratio_non_ego']:.1f}% | "
                        f"Unk={100*m['unknown_ratio_non_ego']:.1f}%",
                        (10, 22),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (245, 245, 245),
                        1,
                        cv2.LINE_AA,
                    )
                    video_writers[bname].write(frame_vis)

            # Export full diagnostic grids & standalone maps on designated keyframes (0, 15, 21, 38)
            if i in comp_kfs:
                htag = f"h_{h:.1f}".replace(".", "p")
                grid_img = build_diagnostic_grid(
                    res_b0=res_pair["B0"],
                    res_b1=res_pair["B1"],
                    frame_idx=i,
                    height_m=h,
                    ground_source=gp_state.source,
                )
                cv2.imwrite(
                    str(grids_dir / f"kf_{i:03d}_{htag}_diagnostics.jpg"),
                    grid_img,
                    [cv2.IMWRITE_JPEG_QUALITY, 92],
                )

                for bname in ("B0", "B1"):
                    res = res_pair[bname]
                    mdir = maps_dir / bname.lower() / htag
                    mdir.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(mdir / f"kf_{i:03d}_rgb.png"), res.rgb_bgr)
                    cv2.imwrite(
                        str(mdir / f"kf_{i:03d}_source_cam_id.png"),
                        colorize_source_cam_id(res.source_cam_id, CAMERA_CHANNELS),
                    )
                    cv2.imwrite(
                        str(mdir / f"kf_{i:03d}_texture_mask.png"),
                        colorize_binary_mask(res.texture_mask, res.ego_mask, (245, 245, 245)),
                    )
                    cv2.imwrite(
                        str(mdir / f"kf_{i:03d}_grazing_conf.png"),
                        colorize_grazing_conf(res.grazing_conf, res.texture_mask, res.ego_mask),
                    )
                    cv2.imwrite(
                        str(mdir / f"kf_{i:03d}_surface_region.png"),
                        colorize_surface_region(res.surface_region, res.texture_mask),
                    )
                    cv2.imwrite(
                        str(mdir / f"kf_{i:03d}_unknown_mask.png"),
                        colorize_binary_mask(res.unknown_mask, res.ego_mask, (50, 60, 235)),
                    )

        if i in comp_kfs:
            hcomp = build_height_comparison_grid(frame_results_by_h, frame_idx=i)
            cv2.imwrite(
                str(rgb_comp_dir / f"kf_{i:03d}_b0_b1_heights.jpg"),
                hcomp,
                [cv2.IMWRITE_JPEG_QUALITY, 92],
            )

        if (i + 1) % 10 == 0 or (i + 1) == num_frames:
            print(f"[Gate B] Processed keyframe {i + 1}/{num_frames}")

    for vw in video_writers.values():
        vw.release()

    # 4. Write coverage_stats.csv
    csv_path = out_dir / "coverage_stats.csv"
    fieldnames = list(csv_rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    # 5. Aggregate coverage & timing summaries
    agg_coverage: dict[str, dict[str, float]] = {}
    metric_keys = [
        "ego_pixel_ratio",
        "surface_hit_ratio_non_ego",
        "texture_available_ratio_non_ego",
        "ground_supported_textured_ratio_non_ego",
        "assumed_bowl_textured_ratio_non_ego",
        "unknown_ratio_non_ego",
        "multi_cam_overlap_ratio_non_ego",
        "mean_grazing_cos",
        "median_grazing_cos",
    ]
    for bname in ("B0", "B1"):
        for h in heights_m:
            subset = [r for r in csv_rows if r["baseline"] == bname and abs(r["height_m"] - h) < 1e-6]
            key = f"{bname}_h_{h:.1f}"
            agg_coverage[key] = {}
            for mk in metric_keys:
                vals = np.asarray([float(r[mk]) for r in subset], dtype=np.float64)
                agg_coverage[key][f"{mk}_mean"] = round(float(np.mean(vals)), 5)
                agg_coverage[key][f"{mk}_min"] = round(float(np.min(vals)), 5)
                agg_coverage[key][f"{mk}_max"] = round(float(np.max(vals)), 5)

    timing_report: dict[str, Any] = {
        "hardware_note": "CPU NumPy + OpenCV baseline; excludes camera-only perception (uses privileged LiDAR for causal ground plane only).",
        "frame_rate_note": f"Evaluated on {num_frames} raw nuScenes 2 Hz keyframes (native playback ~{native_fps:.2f} Hz), NOT 10 Hz or 30 Hz online reconstruction.",
        "shared_per_keyframe": {
            "io_ms": _timing_stats(io_ms_list),
            "ground_plane_ransac_ms": _timing_stats(ground_ms_list),
        },
        "per_configuration": {},
    }
    for key, tdict in timings_by_cfg.items():
        render_only = [p + b for p, b in zip(tdict["projection_ms"], tdict["blending_ms"])]
        mean_render = float(np.mean(render_only)) if render_only else 0.0
        mean_total = float(np.mean(tdict["total_ms"])) if tdict["total_ms"] else 0.0
        timing_report["per_configuration"][key] = {
            "projection_ms": _timing_stats(tdict["projection_ms"]),
            "blending_ms": _timing_stats(tdict["blending_ms"]),
            "render_only_ms": _timing_stats(render_only),
            "total_including_io_ground_ms": _timing_stats(tdict["total_ms"]),
            "implied_render_only_fps": round(1000.0 / mean_render, 2) if mean_render > 0 else 0.0,
            "implied_total_fps": round(1000.0 / mean_total, 2) if mean_total > 0 else 0.0,
        }

    (out_dir / "timing_report.json").write_text(json.dumps(timing_report, indent=2), encoding="utf-8")

    summary_doc = {
        "gate": "Gate B — Ground & Bowl Projection Baseline (B0 vs B1)",
        "dataset": {
            "version": loader.version,
            "scene_name": scene.name,
            "scene_token": scene.token,
            "keyframe_count": num_frames,
            "native_keyframe_hz": round(native_fps, 3),
        },
        "scientific_controls": {
            "causal_ground_plane": True,
            "causal_sensor_selection": causal_sensors,
            "causal_sensor_stepbacks_total": causal_stepback_total,
            "causal_unavailable_camera_instances": causal_unavailable_cams_total,
            "ego_excluded_from_valid_coverage": True,
            "inpainting_used": False,
            "dynamic_masking_used": False,
            "bowl_is_structural_prior_not_gt": True,
            "privileged_input_note": "Uses raw LiDAR solely for causal local ground-plane estimation; excludes camera-only perception.",
        },
        "ground_source_counts": ground_source_counts,
        "coverage_summary": agg_coverage,
        "timing_summary": timing_report["per_configuration"],
        "exported_keyframes": sorted(comp_kfs),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary_doc, indent=2), encoding="utf-8")

    lines = [
        "============================================================================",
        "OPEN REALITY VIEW — PHASE 1.5 / GATE B: GROUND (B0) & BOWL (B1) BASELINES",
        "============================================================================",
        f"Scene               : {scene.name} ({num_frames} raw keyframes, native ~{native_fps:.2f} Hz)",
        f"Causal controls     : ground=causal_running_median | sensors_causal={causal_sensors} (stepbacks={causal_stepback_total})",
        f"Ground sources      : {ground_source_counts}",
        "Limitations         : Privileged LiDAR used ONLY for causal road plane; NO camera-only perception, NO dynamic masking, NO inpainting.",
        "",
        "--- Coverage Summary (all ratios computed over NON-EGO pixels; Ego excluded) ---",
        f"  {'Config':<11} | {'Ego%':>5} | {'TexAvail%':>9} | {'GndSupp%':>8} | {'BowlPrior%':>10} | {'Unknown%':>8} | {'Overlap%':>8} | {'MedCos':>6}",
        "  " + "-" * 82,
    ]
    for bname in ("B0", "B1"):
        for h in heights_m:
            k = f"{bname}_h_{h:.1f}"
            c = agg_coverage[k]
            lines.append(
                f"  {k:<11} | "
                f"{100*c['ego_pixel_ratio_mean']:5.1f} | "
                f"{100*c['texture_available_ratio_non_ego_mean']:9.2f} | "
                f"{100*c['ground_supported_textured_ratio_non_ego_mean']:8.2f} | "
                f"{100*c['assumed_bowl_textured_ratio_non_ego_mean']:10.2f} | "
                f"{100*c['unknown_ratio_non_ego_mean']:8.2f} | "
                f"{100*c['multi_cam_overlap_ratio_non_ego_mean']:8.2f} | "
                f"{c['median_grazing_cos_mean']:6.3f}"
            )

    lines += [
        "",
        "--- Timing Summary (CPU NumPy + OpenCV, ms per frame) ---",
        f"  Shared I/O mean={timing_report['shared_per_keyframe']['io_ms']['mean_ms']:.2f}ms | "
        f"Ground RANSAC mean={timing_report['shared_per_keyframe']['ground_plane_ransac_ms']['mean_ms']:.2f}ms",
        f"  {'Config':<11} | {'Proj ms':>8} | {'Blend ms':>8} | {'Render ms':>9} | {'Total ms':>9} | {'Render FPS':>10}",
        "  " + "-" * 68,
    ]
    for bname in ("B0", "B1"):
        for h in heights_m:
            k = f"{bname}_h_{h:.1f}"
            t = timing_report["per_configuration"][k]
            lines.append(
                f"  {k:<11} | "
                f"{t['projection_ms']['mean_ms']:8.2f} | "
                f"{t['blending_ms']['mean_ms']:8.2f} | "
                f"{t['render_only_ms']['mean_ms']:9.2f} | "
                f"{t['total_including_io_ground_ms']['mean_ms']:9.2f} | "
                f"{t['implied_render_only_fps']:10.2f}"
            )

    lines += [
        "",
        f"Outputs saved to    : {out_dir}",
        f"Diagnostic keyframes: {sorted(comp_kfs)}",
        "============================================================================",
    ]
    summary_txt = "\n".join(lines) + "\n"
    (out_dir / "summary.txt").write_text(summary_txt, encoding="utf-8")
    print(summary_txt)
    return out_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gate B: Flat Ground (B0) & Ground+Bowl (B1) Projection Baselines.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--dataroot", type=str, default=None)
    parser.add_argument("--scene", type=str, default=None)
    parser.add_argument("--out_dir", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    run_gate_b(
        cfg=cfg,
        dataroot_override=args.dataroot,
        scene_override=args.scene,
        out_dir_override=args.out_dir,
    )


if __name__ == "__main__":
    main()