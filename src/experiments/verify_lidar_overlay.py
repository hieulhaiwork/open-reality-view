from __future__ import annotations

import argparse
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
)
from src.geometry.transforms import invert_se3
from src.geometry.virtual_camera import project_points_opencv


def run_lidar_overlay(
    cfg: dict[str, Any],
    dataroot_override: str | None = None,
    scene_override: str | None = None,
) -> Path:
    ds_cfg = cfg["dataset"]
    ov_cfg = cfg["lidar_overlay"]

    dataroot = dataroot_override or os.environ.get("ORV_NUSCENES_ROOT") or ds_cfg["dataroot"]
    out_dir = Path(ov_cfg["output_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    loader = NuScenesRawLoader(dataroot=dataroot, version=ds_cfg["version"])
    scene = loader.resolve_scene(
        scene_token=ds_cfg.get("scene_token"),
        scene_name=scene_override or ds_cfg.get("scene_name"),
        scene_index=int(ds_cfg.get("scene_index", 0)),
    )
    keyframes = loader.load_scene_keyframes(scene, channels=AUDIT_CHANNELS)

    target_kfs = [int(k) for k in ov_cfg["keyframes"] if 0 <= int(k) < len(keyframes)]
    causal_mode = bool(ov_cfg.get("causal_sensors", True))
    min_depth = float(ov_cfg.get("min_depth_m", 1.0))
    max_depth = float(ov_cfg.get("max_depth_m", 60.0))
    radius = int(ov_cfg.get("point_radius_px", 2))

    # Build Turbo LUT for fast depth coloring (near=red/yellow, far=blue)
    lut = cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(256, 1), cv2.COLORMAP_TURBO).reshape(256, 3)

    # Display order: Top row front cameras, bottom row back cameras
    grid_order = [
        "CAM_FRONT_LEFT",
        "CAM_FRONT",
        "CAM_FRONT_RIGHT",
        "CAM_BACK_LEFT",
        "CAM_BACK",
        "CAM_BACK_RIGHT",
    ]
    tile_w, tile_h = 640, 360

    report: dict[str, Any] = {
        "scene_name": scene.name,
        "scene_token": scene.token,
        "causal_sensors": causal_mode,
        "depth_colormap_range_m": [min_depth, max_depth],
        "keyframes": {},
    }

    for kf_idx in target_kfs:
        kf = keyframes[kf_idx]
        lidar_sd = kf.sensors[LIDAR_CHANNEL]
        target_ts = lidar_sd.timestamp_us
        pts_lidar = loader.load_lidar_xyz(lidar_sd)
        T_global_from_lidar = lidar_sd.T_global_from_sensor

        if causal_mode:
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

        tiles: list[np.ndarray] = []
        kf_stats: dict[str, Any] = {"lidar_timestamp_us": target_ts, "cameras": {}}

        for ch in grid_order:
            cam_sd = cam_map[ch]
            if cam_sd is None:
                blank = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
                cv2.putText(blank, f"{ch}: UNAVAILABLE (causal)", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                tiles.append(blank)
                kf_stats["cameras"][ch] = {"available": False}
                continue

            img = loader.load_camera_image_bgr(cam_sd).copy()
            K = cam_sd.calibrated_sensor.camera_intrinsic
            assert K is not None

            # Exact per-sensor motion-compensated transform: LiDAR(t_l) -> Global -> Cam(t_c)
            T_cam_from_lidar = invert_se3(cam_sd.T_global_from_sensor) @ T_global_from_lidar
            uv, depths, in_bounds = project_points_opencv(
                K=K,
                T_cam_from_src=T_cam_from_lidar,
                points_src=pts_lidar,
                width=cam_sd.width,
                height=cam_sd.height,
                min_depth=min_depth,
            )

            valid_uv = uv[in_bounds]
            valid_d = depths[in_bounds]
            # Draw far points first so near objects stay clearly visible on top
            order = np.argsort(-valid_d)
            valid_uv = valid_uv[order]
            valid_d = valid_d[order]

            norm_d = np.clip((valid_d - min_depth) / max(max_depth - min_depth, 1e-3), 0.0, 1.0)
            # Invert so near = warm red/orange, far = cool blue
            color_idx = ((1.0 - norm_d) * 255.0).round().astype(np.int32)
            us = np.rint(valid_uv[:, 0]).astype(np.int32)
            vs = np.rint(valid_uv[:, 1]).astype(np.int32)

            for u_i, v_i, c_i in zip(us, vs, color_idx):
                bgr = (int(lut[c_i, 0]), int(lut[c_i, 1]), int(lut[c_i, 2]))
                cv2.circle(img, (int(u_i), int(v_i)), radius, bgr, -1)

            tile = cv2.resize(img, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
            dt_ms = cam_meta[ch]["dt_vs_target_ms"]
            step_d = cam_meta[ch]["step_delta"]
            label = f"KF{kf_idx:03d} {ch} | pts={len(valid_d)} | dt={dt_ms:+.1f}ms (step={step_d})"
            cv2.rectangle(tile, (0, 0), (tile_w, 30), (15, 15, 15), -1)
            cv2.putText(tile, label, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (245, 245, 245), 1, cv2.LINE_AA)
            tiles.append(tile)

            kf_stats["cameras"][ch] = {
                "available": True,
                "projected_points": int(len(valid_d)),
                "dt_vs_lidar_ms": dt_ms,
                "causal_step_delta": int(step_d),
                "depth_min_m": round(float(valid_d.min()), 2) if len(valid_d) else None,
                "depth_median_m": round(float(np.median(valid_d)), 2) if len(valid_d) else None,
            }

        grid = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
        out_jpg = out_dir / f"kf_{kf_idx:03d}_lidar_overlay.jpg"
        cv2.imwrite(str(out_jpg), grid, [cv2.IMWRITE_JPEG_QUALITY, 92])
        kf_stats["output_file"] = str(out_jpg)
        report["keyframes"][f"kf_{kf_idx:03d}"] = kf_stats
        print(f"[OK] Saved 6-cam LiDAR overlay -> {out_jpg}")

    report_path = out_dir / "overlay_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[OK] Saved overlay report -> {report_path}")
    return out_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="P2 Visual Calibration Validation: 6-cam RGB/LiDAR overlay.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    parser.add_argument("--dataroot", type=str, default=None)
    parser.add_argument("--scene", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    run_lidar_overlay(cfg=cfg, dataroot_override=args.dataroot, scene_override=args.scene)


if __name__ == "__main__":
    main()