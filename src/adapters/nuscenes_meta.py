from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class SceneMeta:
    scene_id: str
    ego_poses: np.ndarray          # (T, 4, 4) ego-to-world matrices
    timestamps: np.ndarray         # (T,) normalized time in [0, 1]
    cam_front_c2e: np.ndarray      # (4, 4) CAM_FRONT camera-to-ego (OpenCV: +X right, +Y down, +Z fwd)
    fps: float = 10.0

    @property
    def num_frames(self) -> int:
        return int(self.ego_poses.shape[0])


def _load_matrix_4x4(path: Path) -> np.ndarray:
    mat = np.loadtxt(path, dtype=np.float64)
    if mat.shape == (4, 4):
        return mat
    if mat.size == 16:
        return mat.reshape(4, 4)
    raise ValueError(f"Expected 4x4 matrix in {path}, got shape {mat.shape}")


def load_drivestudio_scene_meta(
    scene_dir: Path,
    front_cam_id: int = 0,
    fps: float = 10.0,
) -> SceneMeta:
    """Load ego_poses and CAM_FRONT extrinsics from a DriveStudio processed scene."""
    ego_dir = scene_dir / "ego_pose"
    ext_path = scene_dir / "extrinsics" / f"{front_cam_id}.txt"

    pose_files = sorted(ego_dir.glob("*.txt"))
    if not pose_files:
        raise FileNotFoundError(f"No ego_pose/*.txt found in {ego_dir}")
    if not ext_path.exists():
        raise FileNotFoundError(f"Missing front camera extrinsics: {ext_path}")

    ego_poses = np.stack([_load_matrix_4x4(p) for p in pose_files], axis=0)
    cam_front_c2e = _load_matrix_4x4(ext_path)
    num_frames = ego_poses.shape[0]
    timestamps = np.linspace(0.0, 1.0, num_frames, dtype=np.float64)

    return SceneMeta(
        scene_id=scene_dir.name,
        ego_poses=ego_poses,
        timestamps=timestamps,
        cam_front_c2e=cam_front_c2e,
        fps=fps,
    )


def make_dummy_scene_meta(num_frames: int = 50, speed_mps: float = 8.0, fps: float = 10.0) -> SceneMeta:
    """Synthetic straight + slight-turn trajectory (FLU ego) for $0 local testing on Windows."""
    ego_poses = np.zeros((num_frames, 4, 4), dtype=np.float64)
    dt = 1.0 / fps
    x, y, heading = 0.0, 0.0, 0.0
    yaw_rate = 0.04  # rad/s slight left curve

    for t in range(num_frames):
        c, s = np.cos(heading), np.sin(heading)
        pose = np.eye(4, dtype=np.float64)
        pose[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
        pose[:3, 3] = [x, y, 0.0]
        ego_poses[t] = pose

        x += speed_mps * dt * c
        y += speed_mps * dt * s
        heading += yaw_rate * dt

    # OpenCV CAM_FRONT in FLU ego: +X_cam=-Y_ego, +Y_cam=-Z_ego, +Z_cam=+X_ego
    cam_front_c2e = np.array(
        [
            [0.0, 0.0, 1.0, 1.7],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 1.5],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    return SceneMeta(
        scene_id="dummy_scene",
        ego_poses=ego_poses,
        timestamps=np.linspace(0.0, 1.0, num_frames, dtype=np.float64),
        cam_front_c2e=cam_front_c2e,
        fps=fps,
    )