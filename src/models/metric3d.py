from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np

from src.models.depth_anything import BatchDepthResult, _cuda_memory_snapshot, _cuda_sync_if_needed

_IMAGENET_MEAN = np.array([123.675, 116.28, 103.535], dtype=np.float32)
_IMAGENET_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)


def compute_metric3d_preprocess_plan(
    src_height: int,
    src_width: int,
    input_height: int,
    input_width: int,
    K_orig: np.ndarray,
    canonical_focal: float = 1000.0,
) -> dict[str, Any]:
    """
    Official Metric3D V2 ViT keep-aspect-ratio resize, symmetric pad, and
    canonical-to-real metric scale factor:
      scale = min(input_height / src_height, input_width / src_width)
      fx_scaled = K_orig[0, 0] * scale
      canonical_to_real_scale = fx_scaled / canonical_focal  (canonical_focal = 1000.0)
    """
    scale = min(float(input_height) / float(src_height), float(input_width) / float(src_width))
    res_h = int(round(src_height * scale))
    res_w = int(round(src_width * scale))
    res_h = min(res_h, input_height)
    res_w = min(res_w, input_width)

    pad_h = input_height - res_h
    pad_w = input_width - res_w
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left

    # Use average focal length scaled to resized image coordinates
    fx_scaled = float(K_orig[0, 0]) * (float(res_w) / float(src_width))
    fy_scaled = float(K_orig[1, 1]) * (float(res_h) / float(src_height))
    focal_scaled = 0.5 * (fx_scaled + fy_scaled)
    canonical_to_real_scale = focal_scaled / float(canonical_focal)

    return {
        "scale": scale,
        "resized_hw": (res_h, res_w),
        "pad_tblr": (pad_top, pad_bottom, pad_left, pad_right),
        "fx_scaled": fx_scaled,
        "fy_scaled": fy_scaled,
        "canonical_to_real_scale": canonical_to_real_scale,
    }


def preprocess_metric3d_image(
    image_bgr: np.ndarray,
    K_orig: np.ndarray,
    input_height: int = 616,
    input_width: int = 1064,
    canonical_focal: float = 1000.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Return normalized CHW float32 array (3, input_height, input_width) and plan dict.
    Follows YvanYin/Metric3D official hubconf.py preprocessing exactly.
    """
    h, w = image_bgr.shape[:2]
    plan = compute_metric3d_preprocess_plan(h, w, input_height, input_width, K_orig, canonical_focal)
    res_h, res_w = plan["resized_hw"]
    pad_top, pad_bottom, pad_left, pad_right = plan["pad_tblr"]

    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    rgb_res = cv2.resize(rgb, (res_w, res_h), interpolation=cv2.INTER_LINEAR)
    rgb_pad = cv2.copyMakeBorder(
        rgb_res,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        borderType=cv2.BORDER_CONSTANT,
        value=(float(_IMAGENET_MEAN[0]), float(_IMAGENET_MEAN[1]), float(_IMAGENET_MEAN[2])),
    )
    rgb_norm = (rgb_pad.astype(np.float32) - _IMAGENET_MEAN[None, None, :]) / _IMAGENET_STD[None, None, :]
    chw = np.transpose(rgb_norm, (2, 0, 1))
    return np.ascontiguousarray(chw, dtype=np.float32), plan


def unpad_and_scale_metric3d_depth(
    pred_canonical: np.ndarray,
    plan: dict[str, Any],
    work_height: int,
    work_width: int,
    clamp_max_m: float = 300.0,
) -> np.ndarray:
    """Unpad Metric3D canonical depth, resize to (work_height, work_width), and scale to metric meters."""
    pad_top, pad_bottom, pad_left, pad_right = plan["pad_tblr"]
    h_in, w_in = pred_canonical.shape[-2], pred_canonical.shape[-1]
    h_end = h_in - pad_bottom if pad_bottom > 0 else h_in
    w_end = w_in - pad_right if pad_right > 0 else w_in
    unpadded = pred_canonical[pad_top:h_end, pad_left:w_end].astype(np.float32)

    resized = cv2.resize(unpadded, (int(work_width), int(work_height)), interpolation=cv2.INTER_LINEAR)
    metric_z = resized * np.float32(plan["canonical_to_real_scale"])
    return np.clip(metric_z, 0.0, float(clamp_max_m)).astype(np.float32)



def _install_mmcv_compat_shim(torch_mod: Any) -> None:
    """Provide lightweight mmcv compatibility backed by mmengine for Windows inference (no CUDA mmcv build)."""
    import functools
    import importlib.util
    import logging
    import sys
    import types

    if "mmcv" in sys.modules or importlib.util.find_spec("mmcv") is not None:
        return

    from mmengine.config import Config, ConfigDict, DictAction
    from mmengine.logging import print_log
    from mmengine.model import (
        BaseModule,
        constant_init,
        kaiming_init,
        normal_init,
        trunc_normal_init,
        xavier_init,
    )
    from mmengine.registry import Registry, build_from_cfg
    from mmengine.runner import load_checkpoint
    from mmengine.utils import is_list_of, is_seq_of, is_str, is_tuple_of, mkdir_or_exist
    from mmengine.utils.dl_utils import collect_env

    def get_logger(name: str, log_file: str | None = None, log_level: int = logging.INFO) -> logging.Logger:
        logger = logging.getLogger(name)
        logger.setLevel(log_level)
        if not logger.handlers:
            logger.addHandler(logging.StreamHandler())
        return logger

    def _to_fp32(obj: Any) -> Any:
        if isinstance(obj, torch_mod.Tensor) and obj.is_floating_point():
            return obj.float()
        if isinstance(obj, list):
            return [_to_fp32(x) for x in obj]
        if isinstance(obj, tuple):
            return tuple(_to_fp32(x) for x in obj)
        if isinstance(obj, dict):
            return {k: _to_fp32(v) for k, v in obj.items()}
        return obj

    def force_fp32(apply_to: Any = None, out_fp16: bool = False) -> Any:
        def _decorator(fn: Any) -> Any:
            @functools.wraps(fn)
            def _wrapper(*args: Any, **kwargs: Any) -> Any:
                dev_type = "cuda" if torch_mod.cuda.is_available() else "cpu"
                with torch_mod.amp.autocast(dev_type, enabled=False):
                    return fn(*_to_fp32(list(args)), **_to_fp32(kwargs))
            return _wrapper
        if callable(apply_to):
            return _decorator(apply_to)
        return _decorator

    def auto_fp16(apply_to: Any = None, out_fp32: bool = False) -> Any:
        def _decorator(fn: Any) -> Any:
            return fn
        if callable(apply_to):
            return _decorator(apply_to)
        return _decorator

    mmcv_mod = types.ModuleType("mmcv")
    mmcv_mod.__path__ = []
    mmcv_mod.__version__ = "1.7.2"
    mmcv_mod.Config = Config
    mmcv_mod.ConfigDict = ConfigDict
    mmcv_mod.DictAction = DictAction
    mmcv_mod.Registry = Registry
    mmcv_mod.build_from_cfg = build_from_cfg
    mmcv_mod.mkdir_or_exist = mkdir_or_exist
    mmcv_mod.is_str = is_str
    mmcv_mod.is_list_of = is_list_of
    mmcv_mod.is_tuple_of = is_tuple_of
    mmcv_mod.is_seq_of = is_seq_of
    mmcv_mod.print_log = print_log

    utils_mod = types.ModuleType("mmcv.utils")
    utils_mod.__path__ = []
    utils_mod.Config = Config
    utils_mod.ConfigDict = ConfigDict
    utils_mod.DictAction = DictAction
    utils_mod.Registry = Registry
    utils_mod.build_from_cfg = build_from_cfg
    utils_mod.collect_env = collect_env
    utils_mod.get_logger = get_logger
    utils_mod.print_log = print_log
    utils_mod.mkdir_or_exist = mkdir_or_exist
    utils_mod.is_str = is_str
    utils_mod.is_list_of = is_list_of
    utils_mod.is_tuple_of = is_tuple_of
    utils_mod.is_seq_of = is_seq_of

    runner_mod = types.ModuleType("mmcv.runner")
    runner_mod.__path__ = []
    runner_mod.force_fp32 = force_fp32
    runner_mod.auto_fp16 = auto_fp16
    runner_mod.load_checkpoint = load_checkpoint
    runner_mod.BaseModule = BaseModule

    cnn_mod = types.ModuleType("mmcv.cnn")
    cnn_mod.__path__ = []
    cnn_mod.constant_init = constant_init
    cnn_mod.kaiming_init = kaiming_init
    cnn_mod.normal_init = normal_init
    cnn_mod.xavier_init = xavier_init
    cnn_mod.trunc_normal_init = trunc_normal_init

    mmcv_mod.utils = utils_mod
    mmcv_mod.runner = runner_mod
    mmcv_mod.cnn = cnn_mod

    sys.modules["mmcv"] = mmcv_mod
    sys.modules["mmcv.utils"] = utils_mod
    sys.modules["mmcv.runner"] = runner_mod
    sys.modules["mmcv.cnn"] = cnn_mod

class Metric3DV2Estimator:
    """
    Camera-intrinsics-aware Metric3D V2 ViT-Small wrapper using official PyTorch Hub loader
    (`yvanyin/metric3d`, `metric3d_vit_small`, pretrain=True).
    Outputs optical-axis Z-depth in meters after exact canonical-to-real conversion per camera.
    """

    def __init__(
        self,
        hub_repo: str = "yvanyin/metric3d",
        model_name: str = "metric3d_vit_small",
        device: str = "auto",
        use_fp16: bool = True,
        input_height: int = 616,
        input_width: int = 1064,
        work_height: int = 288,
        work_width: int = 512,
        canonical_focal: float = 1000.0,
    ) -> None:
        self.hub_repo = hub_repo
        self.model_name = model_name
        self.requested_device = device
        self.requested_fp16 = bool(use_fp16)
        self.input_height = int(input_height)
        self.input_width = int(input_width)
        self.work_height = int(work_height)
        self.work_width = int(work_width)
        self.canonical_focal = float(canonical_focal)

        self._torch: Any = None
        self._model: Any = None
        self._device_str: str = "uninitialized"
        self._fp16_active: bool = False
        self._loaded: bool = False
        self._has_run_inference: bool = False

        self.model_load_ms: float | None = None
        self.first_inference_ms: float | None = None
        self.warm_inference_ms: list[float] = []
        self.gpu_name: str = "N/A"
        self.gpu_total_vram_mb: float = 0.0
        self.model_loaded_vram_mb: float = 0.0

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        import torch

        self._torch = torch
        use_cuda = torch.cuda.is_available() if self.requested_device == "auto" else (self.requested_device == "cuda")
        self._device_str = "cuda" if use_cuda else "cpu"
        self._fp16_active = bool(use_cuda and self.requested_fp16)

        if use_cuda:
            torch.cuda.reset_peak_memory_stats()
            props = torch.cuda.get_device_properties(0)
            self.gpu_name = str(props.name)
            self.gpu_total_vram_mb = float(props.total_memory) / (1024.0 * 1024.0)
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        _install_mmcv_compat_shim(torch)
        repo_ref = self.hub_repo if ":" in self.hub_repo else f"{self.hub_repo}:main"
        self._model = torch.hub.load(
            repo_ref,
            self.model_name,
            pretrain=True,
            trust_repo=True,
            skip_validation=True,
        )
        self._model.to(self._device_str).eval()
        if use_cuda:
            torch.cuda.synchronize()
            self.model_loaded_vram_mb = float(torch.cuda.memory_allocated()) / (1024.0 * 1024.0)
        t1 = time.perf_counter()

        self.model_load_ms = (t1 - t0) * 1000.0
        self._loaded = True
        print(
            f"[Metric3D-V2] Loaded {self.model_name} on {self._device_str} "
            f"(fp16={self._fp16_active}, input={self.input_width}x{self.input_height}) in {self.model_load_ms:.1f} ms"
        )

    def predict_batch(
        self,
        images_bgr: list[np.ndarray],
        intrinsics_list: list[np.ndarray],
    ) -> BatchDepthResult:
        """
        Run Metric3D V2 on a batch of BGR images with their exact original 3x3 K matrices.
        Each item in the batch receives its OWN per-camera canonical_to_real_scale factor.
        """
        if len(images_bgr) != len(intrinsics_list):
            raise ValueError("images_bgr and intrinsics_list must have identical length.")
        self._ensure_loaded()
        torch = self._torch
        is_cuda = self._device_str == "cuda"
        batch_size = len(images_bgr)

        _cuda_sync_if_needed(torch, is_cuda)
        t_all0 = time.perf_counter()

        # 1. Preprocess (CPU)
        t_pre0 = time.perf_counter()
        chw_list: list[np.ndarray] = []
        plans: list[dict[str, Any]] = []
        for img, K in zip(images_bgr, intrinsics_list):
            chw, plan = preprocess_metric3d_image(
                img,
                K,
                input_height=self.input_height,
                input_width=self.input_width,
                canonical_focal=self.canonical_focal,
            )
            chw_list.append(chw)
            plans.append(plan)
        batch_cpu = torch.from_numpy(np.stack(chw_list, axis=0))
        t_pre1 = time.perf_counter()

        # 2. H2D
        t_h2d0 = time.perf_counter()
        batch_dev = batch_cpu.to(self._device_str, non_blocking=False)
        _cuda_sync_if_needed(torch, is_cuda)
        t_h2d1 = time.perf_counter()

        # 3. Forward pass
        t_fwd0 = time.perf_counter()
        with torch.inference_mode():
            if self._fp16_active:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    pred_depth, _, _ = self._model.inference({"input": batch_dev})
            else:
                pred_depth, _, _ = self._model.inference({"input": batch_dev})
        _cuda_sync_if_needed(torch, is_cuda)
        t_fwd1 = time.perf_counter()

        # 4. D2H + 5. Postprocess (unpad, resize to work size, apply per-camera canonical->real scale)
        t_d2h0 = time.perf_counter()
        pred_cpu = pred_depth.float().detach().cpu().numpy()
        _cuda_sync_if_needed(torch, is_cuda)
        t_d2h1 = time.perf_counter()

        t_post0 = time.perf_counter()
        if pred_cpu.ndim == 4:
            pred_cpu = pred_cpu[:, 0, :, :]
        elif pred_cpu.ndim == 2:
            pred_cpu = pred_cpu[None, :, :]

        depths_out: list[np.ndarray] = []
        for b in range(batch_size):
            depths_out.append(
                unpad_and_scale_metric3d_depth(
                    pred_canonical=pred_cpu[b],
                    plan=plans[b],
                    work_height=self.work_height,
                    work_width=self.work_width,
                )
            )
        t_post1 = time.perf_counter()

        total_ms = (t_post1 - t_all0) * 1000.0
        is_cold = not self._has_run_inference
        if is_cold:
            self.first_inference_ms = total_ms
            self._has_run_inference = True
        else:
            self.warm_inference_ms.append(total_ms / float(batch_size))

        return BatchDepthResult(
            depths_z_m=depths_out,
            preprocess_ms=(t_pre1 - t_pre0) * 1000.0,
            h2d_ms=(t_h2d1 - t_h2d0) * 1000.0,
            forward_ms=(t_fwd1 - t_fwd0) * 1000.0,
            postprocess_ms=(t_post1 - t_post0) * 1000.0,
            d2h_ms=(t_d2h1 - t_d2h0) * 1000.0,
            total_ms=total_ms,
            is_cold_start=is_cold,
            output_convention="optical_z_depth_m",
        )

    def reset_peak_memory(self) -> None:
        if self._loaded and self._device_str == "cuda" and self._torch is not None:
            self._torch.cuda.reset_peak_memory_stats()

    def unload(self) -> None:
        if self._loaded:
            self._model = None
            self._loaded = False
            if self._device_str == "cuda" and self._torch is not None:
                self._torch.cuda.empty_cache()

    def get_telemetry(self) -> dict[str, Any]:
        is_cuda = self._loaded and self._device_str == "cuda"
        mem = _cuda_memory_snapshot(self._torch, is_cuda)
        return {
            "model_id": f"{self.hub_repo}:{self.model_name}",
            "device": self._device_str,
            "fp16_active": self._fp16_active,
            "gpu_name": self.gpu_name,
            "gpu_total_vram_mb": round(self.gpu_total_vram_mb, 2),
            "model_loaded_vram_mb": round(self.model_loaded_vram_mb, 2),
            "peak_vram_allocated_mb": mem["peak_allocated_mb"],
            "peak_vram_reserved_mb": mem["peak_reserved_mb"],
            "device_used_vram_mb": mem["device_used_mb"],
            "input_resolution_wh": [self.input_width, self.input_height],
            "work_resolution_wh": [self.work_width, self.work_height],
            "canonical_focal": self.canonical_focal,
            "cold_start": {
                "model_load_ms": round(self.model_load_ms, 3) if self.model_load_ms is not None else None,
                "first_camera_inference_ms": round(self.first_inference_ms, 3) if self.first_inference_ms is not None else None,
            },
        }