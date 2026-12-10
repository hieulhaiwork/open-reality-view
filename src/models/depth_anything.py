from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class DepthInferenceOutput:
    depth_z_m: np.ndarray        # (work_h, work_w) float32 optical-axis Z-depth in meters
    inference_ms: float          # 0.0 if loaded from diagnostic cache
    from_cache: bool
    is_cold_start: bool
    input_size_hw: tuple[int, int]
    work_size_hw: tuple[int, int]


class MetricDepthEstimator:
    """
    Wrapper around HuggingFace Depth Anything V2 Metric Outdoor Small (24.8M params)
    for sequential single-camera inference on 4GB VRAM GPUs (RTX 3050 Ti).

    - Explicitly verifies the loaded checkpoint is a METRIC depth model (never treats
      a relative-depth checkpoint as metric depth).
    - Processes 1 camera at a time to stay safely within 4GB VRAM.
    - Tracks cold-start (model load + first inference) and warm inference separately.
    - Optional disk caching is strictly for diagnostic reruns and clearly flagged.
    """

    def __init__(
        self,
        model_id: str = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf",
        device: str = "auto",
        use_fp16: bool = True,
        input_width: int = 518,
        input_height: int = 294,
        work_width: int = 512,
        work_height: int = 288,
        use_cache: bool = False,
        save_cache: bool = False,
        cache_dir: Path | str | None = None,
    ) -> None:
        if input_width % 14 != 0 or input_height % 14 != 0:
            raise ValueError(
                f"DINOv2 ViT-S requires input dimensions divisible by 14, "
                f"got {input_width}x{input_height}."
            )

        self.model_id = model_id
        self.requested_device = device
        self.requested_fp16 = bool(use_fp16)
        self.input_width = int(input_width)
        self.input_height = int(input_height)
        self.work_width = int(work_width)
        self.work_height = int(work_height)
        self.use_cache = bool(use_cache)
        self.save_cache = bool(save_cache)
        self.cache_dir = Path(cache_dir).resolve() if cache_dir is not None else None
        if self.save_cache and self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        self._torch: Any = None
        self._model: Any = None
        self._processor: Any = None
        self._device_str: str = "uninitialized"
        self._fp16_active: bool = False
        self._loaded: bool = False
        self._has_run_inference: bool = False

        # Cold vs. warm & GPU memory telemetry
        self.model_load_ms: float | None = None
        self.first_inference_ms: float | None = None
        self.warm_inference_ms: list[float] = []
        self.cache_hits: int = 0
        self.cache_misses: int = 0
        self.gpu_name: str = "N/A"
        self.gpu_total_vram_mb: float = 0.0
        self.model_loaded_vram_mb: float = 0.0

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return

        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self._torch = torch
        if self.requested_device == "auto":
            use_cuda = torch.cuda.is_available()
        elif self.requested_device == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA requested for MetricDepthEstimator but torch.cuda.is_available() is False.")
            use_cuda = True
        else:
            use_cuda = False

        self._device_str = "cuda" if use_cuda else "cpu"
        self._fp16_active = bool(use_cuda and self.requested_fp16)

        if use_cuda:
            torch.cuda.reset_peak_memory_stats()
            props = torch.cuda.get_device_properties(0)
            self.gpu_name = str(props.name)
            self.gpu_total_vram_mb = float(props.total_memory) / (1024.0 * 1024.0)
            torch.cuda.synchronize()
        else:
            print(
                "[Warn] MetricDepthEstimator running on CPU (CUDA unavailable). "
                "Install CUDA PyTorch for RTX 3050 Ti GPU acceleration."
            )

        t0 = time.perf_counter()
        self._processor = AutoImageProcessor.from_pretrained(self.model_id)
        self._model = AutoModelForDepthEstimation.from_pretrained(self.model_id)

        # Explicitly reject relative-depth checkpoints masquerading as metric depth
        est_type = getattr(self._model.config, "depth_estimation_type", None)
        max_d = getattr(self._model.config, "max_depth", None)
        if est_type is not None and str(est_type).lower() != "metric":
            raise ValueError(
                f"Checkpoint '{self.model_id}' has depth_estimation_type='{est_type}', "
                f"not 'metric'. Refusing to treat relative depth as metric depth."
            )
        if max_d is None or float(max_d) <= 1.0:
            raise ValueError(
                f"Checkpoint '{self.model_id}' does not advertise metric max_depth > 1.0m (got {max_d})."
            )

        self._model.to(self._device_str).eval()
        if use_cuda:
            torch.cuda.synchronize()
            self.model_loaded_vram_mb = float(torch.cuda.memory_allocated()) / (1024.0 * 1024.0)
        t1 = time.perf_counter()

        self.model_load_ms = (t1 - t0) * 1000.0
        self._loaded = True
        print(
            f"[DepthModel] Loaded {self.model_id} on {self._device_str} "
            f"(fp16={self._fp16_active}, max_depth={max_d}m) in {self.model_load_ms:.1f} ms"
        )

    def _cache_path(self, cache_key: str) -> Path | None:
        if self.cache_dir is None:
            return None
        safe_key = cache_key.replace("/", "_").replace("\\", "_")
        return self.cache_dir / f"{safe_key}_{self.input_width}x{self.input_height}_to_{self.work_width}x{self.work_height}.npy"

    def predict(
        self,
        image_bgr: np.ndarray,
        cache_key: str | None = None,
    ) -> DepthInferenceOutput:
        """
        Predict optical-axis metric Z-depth (in meters) at (work_height, work_width)
        for a single camera BGR image.
        """
        if self.use_cache and cache_key is not None:
            cpath = self._cache_path(cache_key)
            if cpath is not None and cpath.exists():
                depth_cached = np.load(cpath).astype(np.float32)
                if depth_cached.shape == (self.work_height, self.work_width):
                    self.cache_hits += 1
                    return DepthInferenceOutput(
                        depth_z_m=depth_cached,
                        inference_ms=0.0,
                        from_cache=True,
                        is_cold_start=False,
                        input_size_hw=(self.input_height, self.input_width),
                        work_size_hw=(self.work_height, self.work_width),
                    )

        self._ensure_loaded()
        self.cache_misses += 1
        torch = self._torch
        is_cuda = self._device_str == "cuda"

        # Resize explicitly to exact DINOv2 multiple-of-14 resolution, keeping RGB order
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        rgb_in = cv2.resize(rgb, (self.input_width, self.input_height), interpolation=cv2.INTER_AREA)

        if is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        inputs = self._processor(images=rgb_in, do_resize=False, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self._device_str, non_blocking=is_cuda)

        with torch.inference_mode():
            if self._fp16_active:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    outputs = self._model(pixel_values=pixel_values)
            else:
                outputs = self._model(pixel_values=pixel_values)

            pred = outputs.predicted_depth  # (1, H_out, W_out), optical-axis Z-depth in meters
            pred_work = torch.nn.functional.interpolate(
                pred.float().unsqueeze(1),
                size=(self.work_height, self.work_width),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0).squeeze(0)
            depth_np = pred_work.detach().cpu().numpy().astype(np.float32)

        if is_cuda:
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        elapsed_ms = (t1 - t0) * 1000.0

        is_cold = not self._has_run_inference
        if is_cold:
            self.first_inference_ms = elapsed_ms
            self._has_run_inference = True
        else:
            self.warm_inference_ms.append(elapsed_ms)

        if self.save_cache and cache_key is not None:
            cpath = self._cache_path(cache_key)
            if cpath is not None:
                np.save(cpath, depth_np)

        return DepthInferenceOutput(
            depth_z_m=depth_np,
            inference_ms=elapsed_ms,
            from_cache=False,
            is_cold_start=is_cold,
            input_size_hw=(self.input_height, self.input_width),
            work_size_hw=(self.work_height, self.work_width),
        )

    def get_telemetry(self) -> dict[str, Any]:
        peak_alloc_mb = 0.0
        peak_reserved_mb = 0.0
        if self._loaded and self._device_str == "cuda" and self._torch is not None:
            peak_alloc_mb = float(self._torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
            peak_reserved_mb = float(self._torch.cuda.max_memory_reserved()) / (1024.0 * 1024.0)

        warm_arr = np.asarray(self.warm_inference_ms, dtype=np.float64)
        warm_stats = (
            {
                "count": int(warm_arr.size),
                "mean_ms": round(float(np.mean(warm_arr)), 3),
                "median_ms": round(float(np.median(warm_arr)), 3),
                "p95_ms": round(float(np.percentile(warm_arr, 95)), 3),
                "min_ms": round(float(np.min(warm_arr)), 3),
                "max_ms": round(float(np.max(warm_arr)), 3),
            }
            if warm_arr.size > 0
            else {"count": 0, "mean_ms": None, "median_ms": None, "p95_ms": None, "min_ms": None, "max_ms": None}
        )

        return {
            "model_id": self.model_id,
            "device": self._device_str,
            "fp16_active": self._fp16_active,
            "gpu_name": self.gpu_name,
            "gpu_total_vram_mb": round(self.gpu_total_vram_mb, 2),
            "model_loaded_vram_mb": round(self.model_loaded_vram_mb, 2),
            "peak_vram_allocated_mb": round(peak_alloc_mb, 2),
            "peak_vram_reserved_mb": round(peak_reserved_mb, 2),
            "input_resolution_wh": [self.input_width, self.input_height],
            "work_resolution_wh": [self.work_width, self.work_height],
            "cold_start": {
                "model_load_ms": round(self.model_load_ms, 3) if self.model_load_ms is not None else None,
                "first_camera_inference_ms": round(self.first_inference_ms, 3) if self.first_inference_ms is not None else None,
                "total_cold_start_ms": (
                    round(self.model_load_ms + self.first_inference_ms, 3)
                    if (self.model_load_ms is not None and self.first_inference_ms is not None)
                    else None
                ),
            },
            "warm_single_camera_inference": warm_stats,
            "diagnostic_cache": {
                "use_cache": self.use_cache,
                "save_cache": self.save_cache,
                "cache_hits": self.cache_hits,
                "cache_misses": self.cache_misses,
            },
        }