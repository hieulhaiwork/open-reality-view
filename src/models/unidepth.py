from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np

from src.models.depth_anything import BatchDepthResult, _cuda_memory_snapshot, _cuda_sync_if_needed


def _install_unidepth_inference_stubs() -> None:
    """Stub unused training-only imports (e.g. wandb) when running UniDepthV2 inference."""
    import importlib.util
    import sys
    import types

    if "wandb" not in sys.modules and importlib.util.find_spec("wandb") is None:
        w = types.ModuleType("wandb")
        w.Image = lambda *args, **kwargs: None
        w.log = lambda *args, **kwargs: None
        w.init = lambda *args, **kwargs: None
        sys.modules["wandb"] = w


def _patch_unidepth_batch_camera(torch_mod: Any) -> None:
    """Fix upstream UniDepth Pinhole.unproject & BatchCamera.unproject for batch_size > 1."""
    try:
        from unidepth.utils import camera as ucam
    except Exception:
        return

    # 1. Fix Pinhole.unproject using b=uv.shape[0] (1 in get_rays) instead of xyz.shape[0] (batch B)
    pinhole_cls = getattr(ucam, "Pinhole", None)
    if pinhole_cls is not None and not getattr(pinhole_cls, "_orv_unproject_patched", False):
        def _fixed_pinhole_unproject(self: Any, uv: Any) -> Any:
            dev_type = "cuda" if uv.is_cuda else "cpu"
            with torch_mod.amp.autocast(dev_type, enabled=False):
                b, _, h, w = uv.shape
                uv_flat = uv.float().reshape(b, 2, -1)
                uv_hom = torch_mod.cat(
                    [uv_flat, torch_mod.ones(b, 1, h * w, device=uv.device, dtype=torch_mod.float32)],
                    dim=1,
                )
                K_inv = torch_mod.inverse(self.K.float())
                xyz = K_inv @ uv_hom
                xyz = xyz / xyz[:, -1:].clip(min=1e-4)
                b_out = int(xyz.shape[0])
                xyz = xyz.reshape(b_out, 3, h, w)
                self.unprojection_mask = xyz[:, -1:] > 1e-4
                return xyz

        pinhole_cls.unproject = _fixed_pinhole_unproject
        pinhole_cls._orv_unproject_patched = True

    # 2. Fix BatchCamera.unproject slicing when multiple sub-cameras receive batched points_2d
    batch_cls = getattr(ucam, "BatchCamera", None)
    if batch_cls is not None and not getattr(batch_cls, "_orv_unproject_patched", False):
        orig_unproject = batch_cls.unproject

        def _fixed_batch_unproject(self: Any, points_2d: Any, *args: Any, **kwargs: Any) -> Any:
            cams = getattr(self, "cameras", None)
            if (
                cams is not None
                and len(cams) > 1
                and isinstance(points_2d, torch_mod.Tensor)
                and points_2d.ndim >= 3
                and points_2d.shape[0] == len(cams)
            ):
                outs = [cam.unproject(points_2d[i : i + 1], *args, **kwargs) for i, cam in enumerate(cams)]
                return torch_mod.cat(outs, dim=0)
            return orig_unproject(self, points_2d, *args, **kwargs)

        batch_cls.unproject = _fixed_batch_unproject
        batch_cls._orv_unproject_patched = True


class UniDepthV2Estimator:
    """
    Camera-intrinsics-aware UniDepthV2 ViT-Small wrapper (`lpiccinelli/unidepth-v2-vits14`).
    Supports configurable `resolution_level` (0..9 or None) and hooks the internal pixel encoder
    to record the EXACT internal model input tensor spatial size (H_in, W_in).
    """

    def __init__(
        self,
        hf_model_id: str = "lpiccinelli/unidepth-v2-vits14",
        hub_repo: str = "lpiccinelli-eth/UniDepth",
        version: str = "v2",
        backbone: str = "vits14",
        device: str = "auto",
        use_fp16: bool = True,
        work_height: int = 288,
        work_width: int = 512,
        resolution_level: int | None = None,
    ) -> None:
        self.hf_model_id = hf_model_id
        self.hub_repo = hub_repo
        self.version = version
        self.backbone = backbone
        self.requested_device = device
        self.requested_fp16 = bool(use_fp16)
        self.work_height = int(work_height)
        self.work_width = int(work_width)
        self.resolution_level: int | None = int(resolution_level) if resolution_level is not None else None

        self._torch: Any = None
        self._model: Any = None
        self._pinhole_cls: Any = None
        self._hook_handle: Any = None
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
        self.verified_convention_check: dict[str, Any] = {}
        self.last_internal_input_hw: tuple[int, int] | None = None

    def _attach_internal_res_hook(self) -> None:
        """Capture exact (H, W) of the 4D image tensor entering UniDepthV2's vision encoder."""
        target = getattr(self._model, "pixel_encoder", None)
        if target is None:
            for mod in self._model.modules():
                if isinstance(mod, self._torch.nn.Conv2d):
                    target = mod
                    break
        if target is None:
            return

        def _pre_hook(_mod: Any, inputs: tuple[Any, ...]) -> None:
            for inp in inputs:
                if isinstance(inp, self._torch.Tensor) and inp.ndim == 4:
                    self.last_internal_input_hw = (int(inp.shape[-2]), int(inp.shape[-1]))
                    break

        self._hook_handle = target.register_forward_pre_hook(_pre_hook)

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

        _install_unidepth_inference_stubs()
        t0 = time.perf_counter()
        try:
            from unidepth.models import UniDepthV2

            self._model = UniDepthV2.from_pretrained(self.hf_model_id)
            try:
                from unidepth.utils.camera import Pinhole

                self._pinhole_cls = Pinhole
            except Exception:
                self._pinhole_cls = None
        except ImportError:
            repo_ref = self.hub_repo if ":" in self.hub_repo else f"{self.hub_repo}:main"
            self._model = torch.hub.load(
                repo_ref,
                "UniDepth",
                version=self.version,
                backbone=self.backbone,
                pretrained=True,
                trust_repo=True,
                skip_validation=True,
            )
            try:
                from unidepth.utils.camera import Pinhole

                self._pinhole_cls = Pinhole
            except Exception:
                self._pinhole_cls = None

        if self.resolution_level is not None:
            self._model.resolution_level = int(self.resolution_level)

        _patch_unidepth_batch_camera(torch)
        self._model.to(self._device_str).eval()
        self._attach_internal_res_hook()
        if use_cuda:
            torch.cuda.synchronize()
            self.model_loaded_vram_mb = float(torch.cuda.memory_allocated()) / (1024.0 * 1024.0)
        t1 = time.perf_counter()

        self.model_load_ms = (t1 - t0) * 1000.0
        self._loaded = True
        print(
            f"[UniDepthV2] Loaded {self.hf_model_id} on {self._device_str} "
            f"(fp16={self._fp16_active}, res_level={self.resolution_level}) in {self.model_load_ms:.1f} ms"
        )

    def _build_camera_arg(self, intrinsics_dev: Any) -> Any:
        if self._pinhole_cls is not None:
            return self._pinhole_cls(K=intrinsics_dev)
        return intrinsics_dev

    def predict_batch(
        self,
        images_bgr: list[np.ndarray],
        intrinsics_list: list[np.ndarray],
    ) -> BatchDepthResult:
        if len(images_bgr) != len(intrinsics_list):
            raise ValueError("images_bgr and intrinsics_list must have identical length.")
        self._ensure_loaded()
        torch = self._torch
        is_cuda = self._device_str == "cuda"
        batch_size = len(images_bgr)

        _cuda_sync_if_needed(torch, is_cuda)
        t_all0 = time.perf_counter()

        # 1. Preprocess (RGB uint8 CHW directly per official UniDepthV2 API)
        t_pre0 = time.perf_counter()
        rgb_chw = [np.transpose(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (2, 0, 1)) for img in images_bgr]
        rgb_cpu = torch.from_numpy(np.ascontiguousarray(np.stack(rgb_chw, axis=0)))
        K_cpu = torch.from_numpy(
            np.ascontiguousarray(np.stack([np.asarray(K, dtype=np.float32) for K in intrinsics_list], axis=0))
        )
        t_pre1 = time.perf_counter()

        # 2. H2D
        t_h2d0 = time.perf_counter()
        rgb_dev = rgb_cpu.to(self._device_str, non_blocking=False)
        K_dev = K_cpu.to(self._device_str, non_blocking=False)
        camera_arg = self._build_camera_arg(K_dev)
        _cuda_sync_if_needed(torch, is_cuda)
        t_h2d1 = time.perf_counter()

        # 3. Forward pass
        t_fwd0 = time.perf_counter()
        with torch.inference_mode():
            if self._fp16_active:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    preds = self._model.infer(rgb_dev, camera_arg)
            else:
                preds = self._model.infer(rgb_dev, camera_arg)
        _cuda_sync_if_needed(torch, is_cuda)
        t_fwd1 = time.perf_counter()

        # 4. Postprocess
        t_post0 = time.perf_counter()
        with torch.inference_mode():
            depth_t = preds["depth"].float()
            if depth_t.ndim == 3:
                depth_t = depth_t.unsqueeze(1)
            elif depth_t.ndim == 2:
                depth_t = depth_t.unsqueeze(0).unsqueeze(0)

            if not self.verified_convention_check and "points" in preds:
                pts_t = preds["points"].float()
                if pts_t.ndim == 4 and pts_t.shape[1] == 3:
                    z_from_pts = pts_t[:, 2:3, :, :]
                    r_from_pts = torch.linalg.norm(pts_t, dim=1, keepdim=True)
                    diff_z = float(torch.mean(torch.abs(depth_t - z_from_pts)).item())
                    diff_r = float(torch.mean(torch.abs(depth_t - r_from_pts)).item())
                    self.verified_convention_check = {
                        "mean_abs_diff_vs_points_z_m": round(diff_z, 6),
                        "mean_abs_diff_vs_points_range_m": round(diff_r, 6),
                        "verified_as": "optical_z_depth_m" if diff_z <= diff_r else "euclidean_range_m",
                    }

            depth_work = torch.nn.functional.interpolate(
                depth_t,
                size=(self.work_height, self.work_width),
                mode="bilinear",
                align_corners=False,
            ).squeeze(1)
        _cuda_sync_if_needed(torch, is_cuda)
        t_post1 = time.perf_counter()

        # 5. D2H
        t_d2h0 = time.perf_counter()
        depth_np = depth_work.detach().cpu().numpy().astype(np.float32)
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
            depths_z_m=[depth_np[b] for b in range(batch_size)],
            preprocess_ms=(t_pre1 - t_pre0) * 1000.0,
            h2d_ms=(t_h2d1 - t_h2d0) * 1000.0,
            forward_ms=(t_fwd1 - t_fwd0) * 1000.0,
            postprocess_ms=(t_post1 - t_post0) * 1000.0,
            d2h_ms=(t_d2h1 - t_d2h0) * 1000.0,
            total_ms=total_ms,
            is_cold_start=is_cold,
            output_convention=self.verified_convention_check.get("verified_as", "optical_z_depth_m"),
        )

    def reset_peak_memory(self) -> None:
        if self._loaded and self._device_str == "cuda" and self._torch is not None:
            self._torch.cuda.reset_peak_memory_stats()

    def unload(self) -> None:
        if self._hook_handle is not None:
            try:
                self._hook_handle.remove()
            except Exception:
                pass
            self._hook_handle = None
        if self._loaded:
            self._model = None
            self._loaded = False
            if self._device_str == "cuda" and self._torch is not None:
                self._torch.cuda.empty_cache()

    def get_telemetry(self) -> dict[str, Any]:
        is_cuda = self._loaded and self._device_str == "cuda"
        mem = _cuda_memory_snapshot(self._torch, is_cuda)
        return {
            "model_id": self.hf_model_id,
            "resolution_level": self.resolution_level,
            "internal_input_resolution_wh": (
                [self.last_internal_input_hw[1], self.last_internal_input_hw[0]]
                if self.last_internal_input_hw is not None
                else None
            ),
            "device": self._device_str,
            "fp16_active": self._fp16_active,
            "gpu_name": self.gpu_name,
            "gpu_total_vram_mb": round(self.gpu_total_vram_mb, 2),
            "model_loaded_vram_mb": round(self.model_loaded_vram_mb, 2),
            "peak_vram_allocated_mb": mem["peak_allocated_mb"],
            "peak_vram_reserved_mb": mem["peak_reserved_mb"],
            "device_used_vram_mb": mem["device_used_mb"],
            "work_resolution_wh": [self.work_width, self.work_height],
            "runtime_convention_check": self.verified_convention_check,
            "cold_start": {
                "model_load_ms": round(self.model_load_ms, 3) if self.model_load_ms is not None else None,
                "first_camera_inference_ms": round(self.first_inference_ms, 3) if self.first_inference_ms is not None else None,
            },
        }