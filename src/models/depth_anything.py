from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class DepthInferenceOutput:
    depth_z_m: np.ndarray          # (work_h, work_w) float32 optical-axis Z-depth in meters
    inference_ms: float            # 0.0 if loaded from diagnostic cache
    from_cache: bool
    is_cold_start: bool
    input_size_hw: tuple[int, int]
    work_size_hw: tuple[int, int]


@dataclass(frozen=True)
class BatchDepthResult:
    depths_z_m: list[np.ndarray]   # list of (work_h, work_w) float32 arrays
    preprocess_ms: float
    h2d_ms: float
    forward_ms: float
    postprocess_ms: float
    d2h_ms: float
    total_ms: float
    is_cold_start: bool
    output_convention: str = "optical_z_depth_m"


def _cuda_sync_if_needed(torch_mod: Any, is_cuda: bool) -> None:
    if is_cuda and torch_mod is not None:
        torch_mod.cuda.synchronize()


def _cuda_memory_snapshot(torch_mod: Any, is_cuda: bool) -> dict[str, float]:
    if not is_cuda or torch_mod is None:
        return {
            "peak_allocated_mb": 0.0,
            "peak_reserved_mb": 0.0,
            "device_used_mb": 0.0,
            "device_total_mb": 0.0,
        }
    free_b, total_b = torch_mod.cuda.mem_get_info()
    return {
        "peak_allocated_mb": round(float(torch_mod.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2),
        "peak_reserved_mb": round(float(torch_mod.cuda.max_memory_reserved()) / (1024.0 * 1024.0), 2),
        "device_used_mb": round(float(total_b - free_b) / (1024.0 * 1024.0), 2),
        "device_total_mb": round(float(total_b) / (1024.0 * 1024.0), 2),
    }


class MetricDepthEstimator:
    """
    Wrapper around HuggingFace Depth Anything V2 Metric Outdoor Small (24.8M params).
    Supports:
      - preprocess_mode="fixed_518x294": Gate C C5-0 custom 518x294 resize with do_resize=False.
      - preprocess_mode="official": Official HF AutoImageProcessor (do_resize=True) +
        post_process_depth_estimation reference for C5-1 (FP32 and FP16).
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
        preprocess_mode: str = "fixed_518x294",
        use_cache: bool = False,
        save_cache: bool = False,
        cache_dir: Path | str | None = None,
    ) -> None:
        if preprocess_mode not in ("fixed_518x294", "official"):
            raise ValueError(f"Unsupported preprocess_mode '{preprocess_mode}'.")
        if preprocess_mode == "fixed_518x294" and (input_width % 14 != 0 or input_height % 14 != 0):
            raise ValueError(
                f"DINOv2 ViT-S requires input dimensions divisible by 14, got {input_width}x{input_height}."
            )

        self.model_id = model_id
        self.requested_device = device
        self.requested_fp16 = bool(use_fp16)
        self.input_width = int(input_width)
        self.input_height = int(input_height)
        self.work_width = int(work_width)
        self.work_height = int(work_height)
        self.preprocess_mode = preprocess_mode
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

        self.model_load_ms: float | None = None
        self.first_inference_ms: float | None = None
        self.warm_inference_ms: list[float] = []
        self.cache_hits: int = 0
        self.cache_misses: int = 0
        self.gpu_name: str = "N/A"
        self.gpu_total_vram_mb: float = 0.0
        self.model_loaded_vram_mb: float = 0.0
        self.last_model_input_hw: tuple[int, int] = (self.input_height, self.input_width)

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
                raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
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

        t0 = time.perf_counter()
        self._processor = AutoImageProcessor.from_pretrained(self.model_id)
        self._model = AutoModelForDepthEstimation.from_pretrained(self.model_id)

        est_type = getattr(self._model.config, "depth_estimation_type", None)
        max_d = getattr(self._model.config, "max_depth", None)
        if est_type is not None and str(est_type).lower() != "metric":
            raise ValueError(
                f"Checkpoint '{self.model_id}' has depth_estimation_type='{est_type}', not 'metric'."
            )
        if max_d is None or float(max_d) <= 1.0:
            raise ValueError(f"Checkpoint '{self.model_id}' missing metric max_depth > 1.0m (got {max_d}).")

        self._model.to(self._device_str).eval()
        if use_cuda:
            torch.cuda.synchronize()
            self.model_loaded_vram_mb = float(torch.cuda.memory_allocated()) / (1024.0 * 1024.0)
        t1 = time.perf_counter()

        self.model_load_ms = (t1 - t0) * 1000.0
        self._loaded = True
        print(
            f"[DA2-Metric] Loaded {self.model_id} ({self.preprocess_mode}, {self._device_str}, "
            f"fp16={self._fp16_active}) in {self.model_load_ms:.1f} ms"
        )

    def predict_batch(
        self,
        images_bgr: list[np.ndarray],
        intrinsics_list: list[np.ndarray] | None = None,
    ) -> BatchDepthResult:
        """
        Run online depth estimation on a batch of BGR images with separated stage timings.
        Note: Depth Anything V2 Metric does not consume camera intrinsics.
        """
        del intrinsics_list  # Explicitly unused by DA2
        self._ensure_loaded()
        torch = self._torch
        is_cuda = self._device_str == "cuda"
        batch_size = len(images_bgr)
        if batch_size == 0:
            raise ValueError("predict_batch requires at least one image.")

        _cuda_sync_if_needed(torch, is_cuda)
        t_all0 = time.perf_counter()

        # 1. Preprocess (CPU)
        t_pre0 = time.perf_counter()
        if self.preprocess_mode == "fixed_518x294":
            rgb_list = [
                cv2.resize(
                    cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
                    (self.input_width, self.input_height),
                    interpolation=cv2.INTER_AREA,
                )
                for img in images_bgr
            ]
            inputs = self._processor(images=rgb_list, do_resize=False, return_tensors="pt")
        else:
            # Official HuggingFace preprocessing: let AutoImageProcessor apply native keep-aspect resize
            rgb_list = [cv2.cvtColor(img, cv2.COLOR_BGR2RGB) for img in images_bgr]
            inputs = self._processor(images=rgb_list, do_resize=True, return_tensors="pt")
        pixel_values_cpu = inputs["pixel_values"]
        self.last_model_input_hw = (int(pixel_values_cpu.shape[-2]), int(pixel_values_cpu.shape[-1]))
        t_pre1 = time.perf_counter()

        # 2. H2D transfer
        t_h2d0 = time.perf_counter()
        pixel_values = pixel_values_cpu.to(self._device_str, non_blocking=False)
        _cuda_sync_if_needed(torch, is_cuda)
        t_h2d1 = time.perf_counter()

        # 3. Forward pass
        t_fwd0 = time.perf_counter()
        with torch.inference_mode():
            if self._fp16_active:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    outputs = self._model(pixel_values=pixel_values)
            else:
                outputs = self._model(pixel_values=pixel_values)
        _cuda_sync_if_needed(torch, is_cuda)
        t_fwd1 = time.perf_counter()

        # 4. Postprocess (resize to work resolution on GPU/official postprocessor)
        t_post0 = time.perf_counter()
        with torch.inference_mode():
            if self.preprocess_mode == "official" and hasattr(self._processor, "post_process_depth_estimation"):
                target_sizes = [(self.work_height, self.work_width)] * batch_size
                post = self._processor.post_process_depth_estimation(outputs, target_sizes=target_sizes)
                pred_work = torch.stack([p["predicted_depth"].float() for p in post], dim=0)
            else:
                pred = outputs.predicted_depth.float()
                pred_work = torch.nn.functional.interpolate(
                    pred.unsqueeze(1),
                    size=(self.work_height, self.work_width),
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(1)
        _cuda_sync_if_needed(torch, is_cuda)
        t_post1 = time.perf_counter()

        # 5. D2H transfer
        t_d2h0 = time.perf_counter()
        depth_np_batch = pred_work.detach().cpu().numpy().astype(np.float32)
        _cuda_sync_if_needed(torch, is_cuda)
        t_d2h1 = time.perf_counter()

        total_ms = (t_d2h1 - t_all0) * 1000.0
        is_cold = not self._has_run_inference
        if is_cold:
            self.first_inference_ms = total_ms
            self._has_run_inference = True
        else:
            self.warm_inference_ms.append(total_ms / float(batch_size))

        return BatchDepthResult(
            depths_z_m=[depth_np_batch[i] for i in range(batch_size)],
            preprocess_ms=(t_pre1 - t_pre0) * 1000.0,
            h2d_ms=(t_h2d1 - t_h2d0) * 1000.0,
            forward_ms=(t_fwd1 - t_fwd0) * 1000.0,
            postprocess_ms=(t_post1 - t_post0) * 1000.0,
            d2h_ms=(t_d2h1 - t_d2h0) * 1000.0,
            total_ms=total_ms,
            is_cold_start=is_cold,
            output_convention="optical_z_depth_m",
        )

    def _cache_path(self, cache_key: str) -> Path | None:
        if self.cache_dir is None:
            return None
        safe_key = cache_key.replace("/", "_").replace("\\", "_")
        return self.cache_dir / f"{safe_key}_{self.preprocess_mode}_{self.work_width}x{self.work_height}.npy"

    def predict(
        self,
        image_bgr: np.ndarray,
        cache_key: str | None = None,
    ) -> DepthInferenceOutput:
        """Backward-compatible single-camera interface used by Gate C."""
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
                        input_size_hw=self.last_model_input_hw,
                        work_size_hw=(self.work_height, self.work_width),
                    )

        self.cache_misses += 1
        res = self.predict_batch([image_bgr])
        depth_np = res.depths_z_m[0]

        if self.save_cache and cache_key is not None:
            cpath = self._cache_path(cache_key)
            if cpath is not None:
                np.save(cpath, depth_np)

        return DepthInferenceOutput(
            depth_z_m=depth_np,
            inference_ms=res.total_ms,
            from_cache=False,
            is_cold_start=res.is_cold_start,
            input_size_hw=self.last_model_input_hw,
            work_size_hw=(self.work_height, self.work_width),
        )

    def reset_peak_memory(self) -> None:
        if self._loaded and self._device_str == "cuda" and self._torch is not None:
            self._torch.cuda.reset_peak_memory_stats()

    def unload(self) -> None:
        if self._loaded:
            self._model = None
            self._processor = None
            self._loaded = False
            if self._device_str == "cuda" and self._torch is not None:
                self._torch.cuda.empty_cache()

    def get_telemetry(self) -> dict[str, Any]:
        is_cuda = self._loaded and self._device_str == "cuda"
        mem = _cuda_memory_snapshot(self._torch, is_cuda)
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
            "preprocess_mode": self.preprocess_mode,
            "device": self._device_str,
            "fp16_active": self._fp16_active,
            "gpu_name": self.gpu_name,
            "gpu_total_vram_mb": round(self.gpu_total_vram_mb, 2),
            "model_loaded_vram_mb": round(self.model_loaded_vram_mb, 2),
            "peak_vram_allocated_mb": mem["peak_allocated_mb"],
            "peak_vram_reserved_mb": mem["peak_reserved_mb"],
            "device_used_vram_mb": mem["device_used_mb"],
            "input_resolution_wh": [self.last_model_input_hw[1], self.last_model_input_hw[0]],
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