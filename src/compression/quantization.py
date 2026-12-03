"""Precision quantization operators: FP16, INT8 dynamic, and INT8 static."""

from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def select_quantization_backend() -> str:
    """Select and activate the best supported PyTorch quantized CPU engine."""
    supported = list(torch.backends.quantized.supported_engines)
    for preferred in ("x86", "onednn", "fbgemm", "qnnpack"):
        if preferred in supported:
            torch.backends.quantized.engine = preferred
            return preferred
    raise RuntimeError(f"No compatible PyTorch quantized backend found in {supported}")


def apply_fp16_quantization(
    model: nn.Module,
    target_device: torch.device,
) -> tuple[nn.Module, dict[str, Any]]:
    """Convert model weights to FP16, verifying native half execution on target device.

    On CUDA GPUs, runs native FP16 execution (.half()). On CPU, probes whether
    native float16 Conv2d is supported; if not, keeps FP16 storage flag for disk-size
    measurement while running CPU inference under safe autocast/FP32 fallback.
    """
    q_model = copy.deepcopy(model).eval()

    if target_device.type == "cuda":
        q_model = q_model.to(target_device).half()
        with torch.no_grad():
            _ = q_model(torch.randn(1, 3, 32, 32, device=target_device, dtype=torch.float16))
        return q_model, {
            "quantization_type": "fp16",
            "fp16_mode": "native_cuda_fp16",
            "inference_device": str(target_device),
            "force_fp16_storage": False,
        }

    # Probe native CPU float16 Conv2d support
    half_probe = copy.deepcopy(q_model).cpu().half()
    try:
        with torch.no_grad():
            _ = half_probe(torch.randn(1, 3, 32, 32, device="cpu", dtype=torch.float16))
        return half_probe, {
            "quantization_type": "fp16",
            "fp16_mode": "native_cpu_fp16",
            "inference_device": "cpu",
            "force_fp16_storage": False,
        }
    except RuntimeError:
        # CPU lacks native float16 Conv2d kernels in this build; keep FP32 weights for execution
        # with autocast/bfloat16 or float32 fallback and serialize FP16 state_dict for disk metric.
        return q_model.cpu(), {
            "quantization_type": "fp16",
            "fp16_mode": "cpu_autocast_fallback",
            "inference_device": "cpu",
            "force_fp16_storage": True,
        }


def apply_int8_dynamic_quantization(model: nn.Module) -> tuple[nn.Module, dict[str, Any]]:
    """Apply post-training dynamic INT8 quantization to Linear layers (CPU target)."""
    backend = select_quantization_backend()
    model_cpu = copy.deepcopy(model).cpu().eval()
    quantized_model = torch.ao.quantization.quantize_dynamic(
        model_cpu,
        {nn.Linear},
        dtype=torch.qint8,
    )
    return quantized_model, {
        "quantization_type": "int8_dynamic",
        "backend": backend,
        "inference_device": "cpu",
        "quantized_layers": ["Linear"],
    }


def apply_int8_static_quantization(
    model: nn.Module,
    calibration_loader: DataLoader,
    max_calibration_batches: int | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Apply eager-mode post-training static INT8 quantization with calibration (CPU target)."""
    backend = select_quantization_backend()
    model_cpu = copy.deepcopy(model).cpu().eval()

    if hasattr(model_cpu, "fuse_model"):
        model_cpu.fuse_model(is_qat=False)

    model_cpu.qconfig = torch.ao.quantization.get_default_qconfig(backend)
    torch.ao.quantization.prepare(model_cpu, inplace=True)

    batches_run = 0
    with torch.no_grad():
        for batch_idx, (images, _) in enumerate(calibration_loader):
            if max_calibration_batches is not None and batch_idx >= max_calibration_batches:
                break
            _ = model_cpu(images.cpu())
            batches_run += 1

    torch.ao.quantization.convert(model_cpu, inplace=True)

    return model_cpu, {
        "quantization_type": "int8_static",
        "backend": backend,
        "inference_device": "cpu",
        "calibration_batches": batches_run,
    }
