import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from omegaconf import OmegaConf
from PIL import Image
from tqdm import tqdm

from src.adapters.nuscenes_meta import SceneMeta, _load_matrix_4x4
from src.rendering.chase_cam_traj import generate_chase_trajectory, verify_trajectory


def _resolve_drivestudio_root(repo_root: Path) -> Path:
    ds_root = repo_root / "third_party" / "drivestudio"
    if not ds_root.exists():
        raise FileNotFoundError(f"DriveStudio submodule not found at {ds_root}")
    if str(ds_root) not in sys.path:
        sys.path.insert(0, str(ds_root))
    return ds_root


def _extract_tensor(outputs: dict, candidate_keys: tuple[str, ...]) -> torch.Tensor | None:
    for key in candidate_keys:
        if key in outputs and outputs[key] is not None:
            return outputs[key]
    return None


def _build_scene_meta_in_ds_frame(dataset, scene_dir: Path, front_cam_id: int = 0) -> SceneMeta:
    """
    Reconstruct ego-to-scene-world poses directly in DriveStudio's normalized world frame:
        ego_to_scene(t) = cam_front_to_scene(t) @ inv(cam_front_to_ego)
    This guarantees zero coordinate mismatch regardless of DriveStudio's origin shift/rotation.
    """
    cam0 = dataset.pixel_source.camera_data[front_cam_id]
    c2w_front_scene = cam0.cam_to_worlds.detach().cpu().numpy().astype(np.float64)
    cam_front_c2e = _load_matrix_4x4(scene_dir / "extrinsics" / f"{front_cam_id}.txt")
    ego_poses_scene = c2w_front_scene @ np.linalg.inv(cam_front_c2e)

    if hasattr(dataset.pixel_source, "normalized_time"):
        timestamps = dataset.pixel_source.normalized_time.detach().cpu().numpy().astype(np.float64)
    else:
        timestamps = np.linspace(0.0, 1.0, ego_poses_scene.shape[0], dtype=np.float64)

    return SceneMeta(
        scene_id=scene_dir.name,
        ego_poses=ego_poses_scene,
        timestamps=timestamps,
        cam_front_c2e=cam_front_c2e,
        fps=10.0,
    )


@torch.inference_mode()
def export_scene_buffers(
    resume_from: Path,
    scene_dir: Path,
    chase_cfg_path: Path,
    out_dir: Path,
    mode: str = "follow",
    save_video: bool = True,
) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    _resolve_drivestudio_root(repo_root)

    from datasets.base.pixel_source import get_rays
    from datasets.driving_dataset import DrivingDataset
    from utils.misc import import_str

    ckpt_dir = resume_from.parent
    cfg_path = ckpt_dir / "config.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Expected training config alongside checkpoint: {cfg_path}")

    cfg = OmegaConf.load(cfg_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = DrivingDataset(data_cfg=cfg.data)
    trainer = import_str(cfg.trainer.type)(
        **cfg.trainer,
        num_timesteps=dataset.num_img_timesteps,
        model_config=cfg.model,
        num_train_images=len(dataset.train_image_set),
        num_full_images=len(dataset.full_image_set),
        test_set_indices=dataset.test_timesteps,
        scene_aabb=dataset.get_aabb().reshape(2, 3),
        device=device,
    )
    trainer.resume_from_checkpoint(ckpt_path=str(resume_from), load_only_model=True)
    trainer.set_eval()

    chase_cfg = yaml.safe_load(chase_cfg_path.read_text(encoding="utf-8"))
    meta = _build_scene_meta_in_ds_frame(dataset, scene_dir)
    traj = generate_chase_trajectory(meta, chase_cfg, mode=mode)
    verify_trajectory(traj, meta)

    H = int(traj["height"])
    W = int(traj["width"])
    K_t = torch.from_numpy(traj["K"]).to(device=device, dtype=torch.float32)

    # Precompute pixel grid & normalized coords matching DriveStudio's pixel_source.py
    x_grid, y_grid = torch.meshgrid(torch.arange(W), torch.arange(H), indexing="xy")
    x_grid = x_grid.to(device)
    y_grid = y_grid.to(device)
    x_flat = x_grid.flatten()
    y_flat = y_grid.flatten()
    pixel_coords = torch.stack([y_grid.float() / H, x_grid.float() / W], dim=-1)  # (H, W, 2)
    h_tensor = torch.tensor([H], dtype=torch.long, device=device)
    w_tensor = torch.tensor([W], dtype=torch.long, device=device)

    rgb_dir = out_dir / mode / "rgb"
    depth_dir = out_dir / mode / "depth"
    opacity_dir = out_dir / mode / "opacity"
    for d in (rgb_dir, depth_dir, opacity_dir):
        d.mkdir(parents=True, exist_ok=True)

    np.savez(
        out_dir / mode / "poses.npz",
        c2w=traj["c2w"],
        K=traj["K"],
        ego_poses=meta.ego_poses.astype(np.float32),
        frame_indices=traj["frame_indices"],
        timestamps=traj["timestamps"],
        yaw_degs=traj["yaw_degs"],
    )

    video_writer = None
    if save_video:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(
            str(out_dir / mode / "preview_rgb_opacity.mp4"),
            fourcc,
            meta.fps,
            (W * 2, H),
        )

    hole_ratios = []
    logged_keys = False
    num_steps = len(traj["c2w"])

    for idx in tqdm(range(num_steps), desc=f"Exporting {meta.scene_id} ({mode})"):
        c2w_t = torch.from_numpy(traj["c2w"][idx]).to(device=device, dtype=torch.float32)
        t_idx = int(traj["frame_indices"][idx])
        normed_time = float(traj["timestamps"][idx])

        origins, viewdirs, direction_norm = get_rays(x_flat, y_flat, c2w_t, K_t)

        cam_infos = {
            "camera_to_world": c2w_t,
            "intrinsics": K_t,
            "height": h_tensor,
            "width": w_tensor,
        }
        image_infos = {
            "origins": origins.reshape(H, W, 3),
            "viewdirs": viewdirs.reshape(H, W, 3),
            "direction_norm": direction_norm.reshape(H, W, 1),
            "img_idx": torch.full((H, W), idx, dtype=torch.long, device=device),
            "frame_idx": torch.full((H, W), t_idx, dtype=torch.long, device=device),
            "normed_time": torch.full((H, W), normed_time, dtype=torch.float32, device=device),
            "pixel_coords": pixel_coords,
        }

        outputs = trainer(
            image_infos=image_infos,
            camera_infos=cam_infos,
            novel_view=True,
        )

        if not logged_keys:
            print(f"[Info] Trainer output keys: {sorted(outputs.keys())}")
            logged_keys = True

        rgb_t = _extract_tensor(outputs, ("rgb", "rgbs"))
        depth_t = _extract_tensor(outputs, ("depth", "depths"))
        opacity_t = _extract_tensor(outputs, ("opacity", "opacities", "alphas", "acc"))

        if rgb_t is None:
            raise KeyError(f"Cannot find RGB key in trainer output: {list(outputs.keys())}")

        rgb_np = (rgb_t.clamp(0.0, 1.0).cpu().numpy() * 255.0).round().astype(np.uint8)
        Image.fromarray(rgb_np).save(rgb_dir / f"{idx:04d}.png")

        if depth_t is not None:
            depth_np = depth_t.squeeze(-1).cpu().numpy().astype(np.float32)
            np.save(depth_dir / f"{idx:04d}.npy", depth_np)

        if opacity_t is not None:
            op_f = opacity_t.squeeze(-1).clamp(0.0, 1.0).cpu().numpy()
            hole_ratios.append(float((op_f < 0.5).mean()))
            op_u8 = (op_f * 255.0).round().astype(np.uint8)
            Image.fromarray(op_u8, mode="L").save(opacity_dir / f"{idx:04d}.png")
        else:
            op_u8 = np.full((H, W), 255, dtype=np.uint8)

        if video_writer is not None:
            rgb_bgr = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2BGR)
            op_vis = cv2.applyColorMap(op_u8, cv2.COLORMAP_INFERNO)
            video_writer.write(np.concatenate([rgb_bgr, op_vis], axis=1))

    if video_writer is not None:
        video_writer.release()

    if hole_ratios:
        print(
            f"[Done] Saved {num_steps} frames to {out_dir / mode} | "
            f"Mean occlusion hole ratio (alpha < 0.5): {100.0 * np.mean(hole_ratios):.2f}%"
        )
    else:
        print(f"[Done] Saved {num_steps} frames to {out_dir / mode}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export Chase-Cam RGB/Depth/Opacity buffers from OmniRe.")
    parser.add_argument("--resume_from", type=Path, required=True, help="Path to checkpoint_xxxxx_final.pth")
    parser.add_argument("--scene_dir", type=Path, required=True, help="Path to processed scene (e.g. .../000)")
    parser.add_argument("--chase_cfg", type=Path, default=Path("configs/chase_cam.yaml"))
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--mode", choices=["follow", "orbit", "multi_aug"], default="follow")
    parser.add_argument("--no_video", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    export_scene_buffers(
        resume_from=args.resume_from,
        scene_dir=args.scene_dir,
        chase_cfg_path=args.chase_cfg,
        out_dir=args.out_dir,
        mode=args.mode,
        save_video=not args.no_video,
    )