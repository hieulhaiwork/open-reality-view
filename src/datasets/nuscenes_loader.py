from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.geometry.transforms import se3_from_quat_t

CAMERA_CHANNELS: tuple[str, ...] = (
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
)
LIDAR_CHANNEL = "LIDAR_TOP"
AUDIT_CHANNELS: tuple[str, ...] = (LIDAR_CHANNEL,) + CAMERA_CHANNELS


@dataclass(frozen=True)
class CalibratedSensorRecord:
    token: str
    sensor_token: str
    channel: str
    modality: str
    translation: np.ndarray              # (3,) in Ego frame
    rotation_wxyz: np.ndarray            # (4,) Hamilton [w, x, y, z]
    T_ego_from_sensor: np.ndarray        # (4, 4) SE(3)
    camera_intrinsic: np.ndarray | None  # (3, 3) or None for LiDAR/Radar


@dataclass(frozen=True)
class EgoPoseRecord:
    token: str
    timestamp_us: int
    translation: np.ndarray              # (3,) in Global frame
    rotation_wxyz: np.ndarray            # (4,) Hamilton [w, x, y, z]
    T_global_from_ego: np.ndarray        # (4, 4) SE(3)


@dataclass(frozen=True)
class SensorSampleData:
    token: str
    sample_token: str
    channel: str
    modality: str
    timestamp_us: int
    filename: str
    is_key_frame: bool
    width: int
    height: int
    next_token: str
    prev_token: str
    calibrated_sensor: CalibratedSensorRecord
    ego_pose: EgoPoseRecord

    @property
    def T_global_from_sensor(self) -> np.ndarray:
        """Exact motion-aware sensor-to-global transform using this sample_data's own ego_pose."""
        return self.ego_pose.T_global_from_ego @ self.calibrated_sensor.T_ego_from_sensor


@dataclass(frozen=True)
class KeyframeSample:
    frame_idx: int
    sample_token: str
    sample_timestamp_us: int
    sensors: dict[str, SensorSampleData]

    @property
    def timestamp_us(self) -> int:
        """Backward-compatible alias for sample_timestamp_us."""
        return self.sample_timestamp_us

    @property
    def lidar_timestamp_us(self) -> int:
        return self.sensors[LIDAR_CHANNEL].timestamp_us


@dataclass(frozen=True)
class SceneMetadata:
    token: str
    name: str
    description: str
    nbr_samples: int
    first_sample_token: str
    last_sample_token: str


class NuScenesRawLoader:
    """
    Direct reader for raw nuScenes JSON tables:
      - scene.json
      - sample.json
      - sample_data.json
      - sensor.json
      - calibrated_sensor.json
      - ego_pose.json
    Zero dependency on nuscenes-devkit, DriveStudio, or OmniRe.
    """

    REQUIRED_TABLES: tuple[str, ...] = (
        "scene.json",
        "sample.json",
        "sample_data.json",
        "sensor.json",
        "calibrated_sensor.json",
        "ego_pose.json",
    )

    def __init__(self, dataroot: Path | str, version: str = "v1.0-mini") -> None:
        root = Path(dataroot).expanduser().resolve()
        if (root / "scene.json").exists():
            self.meta_dir = root
            self.dataroot = root.parent
            self.version = root.name
        else:
            self.dataroot = root
            self.version = version
            self.meta_dir = root / version

        if not self.meta_dir.exists():
            raise FileNotFoundError(
                f"nuScenes metadata directory not found: {self.meta_dir}. "
                f"Expected raw dataset root containing '{version}/' and 'samples/'."
            )

        for tbl in self.REQUIRED_TABLES:
            if not (self.meta_dir / tbl).exists():
                raise FileNotFoundError(f"Missing required nuScenes table: {self.meta_dir / tbl}")

        self._scenes_list: list[dict[str, Any]] = self._load_json("scene.json")
        self._samples_by_token: dict[str, dict[str, Any]] = self._index_by_token(
            self._load_json("sample.json")
        )
        self._sample_data_raw: list[dict[str, Any]] = self._load_json("sample_data.json")
        self._sample_data_by_token: dict[str, dict[str, Any]] = self._index_by_token(
            self._sample_data_raw
        )
        self._sensors_by_token: dict[str, dict[str, Any]] = self._index_by_token(
            self._load_json("sensor.json")
        )
        self._calibrated_raw_by_token: dict[str, dict[str, Any]] = self._index_by_token(
            self._load_json("calibrated_sensor.json")
        )
        self._ego_pose_raw_by_token: dict[str, dict[str, Any]] = self._index_by_token(
            self._load_json("ego_pose.json")
        )

        self._keyframe_sd_by_sample: dict[str, list[dict[str, Any]]] = {}
        for sd in self._sample_data_raw:
            if sd.get("is_key_frame", False):
                self._keyframe_sd_by_sample.setdefault(sd["sample_token"], []).append(sd)

        self._calib_cache: dict[str, CalibratedSensorRecord] = {}
        self._ego_cache: dict[str, EgoPoseRecord] = {}
        self._sd_cache: dict[str, SensorSampleData] = {}

    def _load_json(self, filename: str) -> list[dict[str, Any]]:
        with (self.meta_dir / filename).open("r", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def _index_by_token(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        return {rec["token"]: rec for rec in records}

    def list_scenes(self) -> list[SceneMetadata]:
        return [
            SceneMetadata(
                token=s["token"],
                name=s["name"],
                description=s.get("description", ""),
                nbr_samples=int(s["nbr_samples"]),
                first_sample_token=s["first_sample_token"],
                last_sample_token=s["last_sample_token"],
            )
            for s in self._scenes_list
        ]

    def resolve_scene(
        self,
        scene_token: str | None = None,
        scene_name: str | None = None,
        scene_index: int = 0,
    ) -> SceneMetadata:
        scenes = self.list_scenes()
        if not scenes:
            raise ValueError(f"No scenes found in {self.meta_dir / 'scene.json'}")

        if scene_token:
            for sc in scenes:
                if sc.token == scene_token:
                    return sc
            raise KeyError(f"scene_token '{scene_token}' not found in {self.version}")

        if scene_name:
            for sc in scenes:
                if sc.name == scene_name:
                    return sc
            available = [sc.name for sc in scenes]
            raise KeyError(
                f"scene_name '{scene_name}' not found in {self.version}. Available: {available}"
            )

        if not (0 <= scene_index < len(scenes)):
            raise IndexError(f"scene_index {scene_index} out of range [0, {len(scenes) - 1}]")
        return scenes[scene_index]

    def get_calibrated_sensor(self, token: str) -> CalibratedSensorRecord:
        if token in self._calib_cache:
            return self._calib_cache[token]

        cs = self._calibrated_raw_by_token[token]
        sensor = self._sensors_by_token[cs["sensor_token"]]
        t = np.asarray(cs["translation"], dtype=np.float64).reshape(3)
        q = np.asarray(cs["rotation"], dtype=np.float64).reshape(4)
        T_ego_from_sensor = se3_from_quat_t(q, t)

        raw_K = cs.get("camera_intrinsic", [])
        K = np.asarray(raw_K, dtype=np.float64).reshape(3, 3) if raw_K else None

        rec = CalibratedSensorRecord(
            token=token,
            sensor_token=cs["sensor_token"],
            channel=str(sensor["channel"]),
            modality=str(sensor["modality"]),
            translation=t,
            rotation_wxyz=q,
            T_ego_from_sensor=T_ego_from_sensor,
            camera_intrinsic=K,
        )
        self._calib_cache[token] = rec
        return rec

    def get_ego_pose(self, token: str) -> EgoPoseRecord:
        if token in self._ego_cache:
            return self._ego_cache[token]

        ep = self._ego_pose_raw_by_token[token]
        t = np.asarray(ep["translation"], dtype=np.float64).reshape(3)
        q = np.asarray(ep["rotation"], dtype=np.float64).reshape(4)
        T_global_from_ego = se3_from_quat_t(q, t)

        rec = EgoPoseRecord(
            token=token,
            timestamp_us=int(ep["timestamp"]),
            translation=t,
            rotation_wxyz=q,
            T_global_from_ego=T_global_from_ego,
        )
        self._ego_cache[token] = rec
        return rec

    def get_sample_data_by_token(self, token: str) -> SensorSampleData:
        if token in self._sd_cache:
            return self._sd_cache[token]
        sd = self._sample_data_by_token[token]
        rec = self._build_sensor_sample_data(sd)
        self._sd_cache[token] = rec
        return rec

    def _build_sensor_sample_data(self, sd: dict[str, Any]) -> SensorSampleData:
        calib = self.get_calibrated_sensor(sd["calibrated_sensor_token"])
        ego_pose = self.get_ego_pose(sd["ego_pose_token"])
        return SensorSampleData(
            token=sd["token"],
            sample_token=sd["sample_token"],
            channel=calib.channel,
            modality=calib.modality,
            timestamp_us=int(sd["timestamp"]),
            filename=str(sd["filename"]),
            is_key_frame=bool(sd.get("is_key_frame", False)),
            width=int(sd.get("width", 0)),
            height=int(sd.get("height", 0)),
            next_token=str(sd.get("next", "")),
            prev_token=str(sd.get("prev", "")),
            calibrated_sensor=calib,
            ego_pose=ego_pose,
        )

    def resolve_causal_sensor_observation(
        self,
        anchor_sd: SensorSampleData,
        target_timestamp_us: int,
    ) -> tuple[SensorSampleData | None, int]:
        """
        Strictly causal sensor selection:
        Return the latest available observation for anchor_sd's channel with
        timestamp_us <= target_timestamp_us. NEVER returns a future observation.
        Returns (resolved_sd_or_None, step_delta), where step_delta < 0 means stepped back
        via prev_token and step_delta > 0 means advanced to a newer-but-still-causal sweep.
        """
        curr = anchor_sd
        step_delta = 0
        visited: set[str] = {curr.token}

        if curr.timestamp_us > target_timestamp_us:
            while curr.timestamp_us > target_timestamp_us:
                if not curr.prev_token:
                    return None, step_delta
                if curr.prev_token in visited:
                    raise RuntimeError(f"Cycle detected walking prev_token for {curr.channel}")
                visited.add(curr.prev_token)
                curr = self.get_sample_data_by_token(curr.prev_token)
                step_delta -= 1
            return curr, step_delta

        # curr.timestamp_us <= target_timestamp_us: advance only if next sweep is still <= target
        while curr.next_token:
            if curr.next_token in visited:
                break
            next_raw = self._sample_data_by_token[curr.next_token]
            if int(next_raw["timestamp"]) <= target_timestamp_us:
                visited.add(curr.next_token)
                curr = self.get_sample_data_by_token(curr.next_token)
                step_delta += 1
            else:
                break

        return curr, step_delta

    def resolve_causal_sensors_for_keyframe(
        self,
        kf: KeyframeSample,
        render_target_timestamp_us: int,
        channels: tuple[str, ...] = CAMERA_CHANNELS,
    ) -> tuple[dict[str, SensorSampleData | None], dict[str, dict[str, Any]]]:
        """
        Resolve strictly causal observations (timestamp <= render_target_timestamp_us)
        for all requested channels at a keyframe.
        """
        resolved: dict[str, SensorSampleData | None] = {}
        meta: dict[str, dict[str, Any]] = {}
        for ch in channels:
            anchor = kf.sensors[ch]
            obs, step_delta = self.resolve_causal_sensor_observation(anchor, render_target_timestamp_us)
            resolved[ch] = obs
            if obs is None:
                meta[ch] = {
                    "available": False,
                    "timestamp_us": -1,
                    "dt_vs_target_ms": None,
                    "step_delta": step_delta,
                    "anchor_timestamp_us": anchor.timestamp_us,
                }
            else:
                assert obs.timestamp_us <= render_target_timestamp_us, (
                    f"Causality violation on {ch}: {obs.timestamp_us} > {render_target_timestamp_us}"
                )
                meta[ch] = {
                    "available": True,
                    "timestamp_us": obs.timestamp_us,
                    "dt_vs_target_ms": round(
                        float(obs.timestamp_us - render_target_timestamp_us) / 1000.0, 3
                    ),
                    "step_delta": step_delta,
                    "anchor_timestamp_us": anchor.timestamp_us,
                }
        return resolved, meta

    def load_scene_keyframes(
        self,
        scene: SceneMetadata,
        channels: tuple[str, ...] = AUDIT_CHANNELS,
    ) -> list[KeyframeSample]:
        """Traverse the scene's linked sample chain without hardcoding frame counts."""
        channel_set = set(channels)
        keyframes: list[KeyframeSample] = []

        curr_token = scene.first_sample_token
        visited: set[str] = set()
        idx = 0
        while curr_token:
            if curr_token in visited:
                raise RuntimeError(f"Cycle detected in sample linked list at {curr_token}")
            visited.add(curr_token)

            sample = self._samples_by_token[curr_token]
            sd_list = self._keyframe_sd_by_sample.get(curr_token, [])
            sensors: dict[str, SensorSampleData] = {}
            for sd in sd_list:
                rec = self.get_sample_data_by_token(sd["token"])
                if rec.channel in channel_set:
                    sensors[rec.channel] = rec

            missing = [ch for ch in channels if ch not in sensors]
            if missing:
                raise KeyError(
                    f"Sample {curr_token} (idx={idx}) missing required channels: {missing}"
                )

            keyframes.append(
                KeyframeSample(
                    frame_idx=idx,
                    sample_token=curr_token,
                    sample_timestamp_us=int(sample["timestamp"]),
                    sensors=sensors,
                )
            )
            idx += 1
            curr_token = str(sample.get("next", ""))

        if len(keyframes) != scene.nbr_samples:
            raise ValueError(
                f"Scene {scene.name} declared nbr_samples={scene.nbr_samples}, "
                f"but linked list traversal yielded {len(keyframes)} keyframes."
            )
        return keyframes

    def audit_channel_sweeps(
        self,
        first_keyframe: KeyframeSample,
        channels: tuple[str, ...] = AUDIT_CHANNELS,
    ) -> dict[str, dict[str, float | int]]:
        stats: dict[str, dict[str, float | int]] = {}
        for ch in channels:
            curr_sd_token = first_keyframe.sensors[ch].token
            timestamps: list[int] = []
            kf_count = 0
            visited: set[str] = set()

            while curr_sd_token:
                if curr_sd_token in visited:
                    raise RuntimeError(f"Cycle detected in sample_data chain for {ch}")
                visited.add(curr_sd_token)
                sd = self._sample_data_by_token[curr_sd_token]
                timestamps.append(int(sd["timestamp"]))
                if sd.get("is_key_frame", False):
                    kf_count += 1
                curr_sd_token = str(sd.get("next", ""))

            ts_arr = np.asarray(timestamps, dtype=np.int64)
            if ts_arr.size >= 2:
                dts_ms = np.diff(ts_arr) / 1000.0
                duration_s = float((ts_arr[-1] - ts_arr[0]) / 1e6)
                mean_dt_ms = float(np.mean(dts_ms))
                median_dt_ms = float(np.median(dts_ms))
                min_dt_ms = float(np.min(dts_ms))
                max_dt_ms = float(np.max(dts_ms))
                est_hz = float(1000.0 / mean_dt_ms) if mean_dt_ms > 0 else 0.0
            else:
                duration_s = mean_dt_ms = median_dt_ms = min_dt_ms = max_dt_ms = est_hz = 0.0

            stats[ch] = {
                "total_sweeps": int(ts_arr.size),
                "keyframes": int(kf_count),
                "duration_s": round(duration_s, 4),
                "mean_dt_ms": round(mean_dt_ms, 3),
                "median_dt_ms": round(median_dt_ms, 3),
                "min_dt_ms": round(min_dt_ms, 3),
                "max_dt_ms": round(max_dt_ms, 3),
                "estimated_hz": round(est_hz, 3),
            }
        return stats

    def load_lidar_xyz(self, lidar_sample: SensorSampleData) -> np.ndarray:
        lidar_path = self.dataroot / lidar_sample.filename
        if not lidar_path.exists():
            raise FileNotFoundError(
                f"LiDAR point cloud not found: {lidar_path}. "
                f"Check dataset.dataroot in configs/experiment.yaml."
            )
        raw = np.fromfile(str(lidar_path), dtype=np.float32)
        if raw.size == 0 or raw.size % 5 != 0:
            raise ValueError(
                f"Unexpected nuScenes .pcd.bin size ({raw.size} float32 values) in {lidar_path}"
            )
        pts = raw.reshape(-1, 5)[:, :3].astype(np.float64)
        finite_mask = np.all(np.isfinite(pts), axis=1)
        return pts[finite_mask]

    def load_camera_image_bgr(self, cam_sample: SensorSampleData) -> np.ndarray:
        """Load camera RGB image as uint8 BGR array (H, W, 3) using OpenCV."""
        img_path = self.dataroot / cam_sample.filename
        if not img_path.exists():
            raise FileNotFoundError(
                f"Camera image not found: {img_path}. Check dataset.dataroot in configs/experiment.yaml."
            )
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            raise IOError(f"OpenCV failed to decode image: {img_path}")
        if cam_sample.height > 0 and cam_sample.width > 0:
            if img.shape[0] != cam_sample.height or img.shape[1] != cam_sample.width:
                raise ValueError(
                    f"Image shape mismatch for {img_path}: got {img.shape[:2]}, "
                    f"expected ({cam_sample.height}, {cam_sample.width})"
                )
        return img