"""Model evaluation, complexity measurement, and energy-instrumented inference."""

from __future__ import annotations

import copy
import io
import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from src.telemetry.energy_monitor import EnergyMonitor


def _forward_with_mode(
    model: nn.Module,
    images: torch.Tensor,
    device: torch.device,
    fp16_mode: str | None = None,
) -> torch.Tensor:
    if fp16_mode == "native_cuda_fp16" or fp16_mode == "native_cpu_fp16":
        return model(images.to(device=device, dtype=torch.float16))
    if fp16_mode == "cpu_autocast_fallback":
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            return model(images.to(device))
    return model(images.to(device))


def count_parameters(model: nn.Module) -> dict[str, Any]:
    """Count total parameters, non-zero active parameters, and sparsity percentage.

    Explicitly handles both dense PyTorch parameters and quantized packed weights
    (torch.ao.nn.quantized / quantized.dynamic) so INT8 models report true counts.
    """
    total_params = 0
    nonzero_params = 0
    seen_data_ptrs: set[int] = set()

    for param in model.parameters():
        ptr = param.data_ptr()
        if ptr in seen_data_ptrs:
            continue
        seen_data_ptrs.add(ptr)
        total_params += int(param.numel())
        nonzero_params += int(torch.count_nonzero(param.detach()).item())

    # Inspect quantized modules whose weights live inside packed_params rather than Parameters
    q_types: list[type] = []
    for mod_path in (
        ("torch.ao.nn.quantized", "Conv2d"),
        ("torch.ao.nn.quantized", "Linear"),
        ("torch.ao.nn.quantized.dynamic", "Linear"),
    ):
        try:
            pkg = __import__(mod_path[0], fromlist=[mod_path[1]])
            q_types.append(getattr(pkg, mod_path[1]))
        except Exception:
            pass

    if q_types:
        q_tuple = tuple(q_types)
        for module in model.modules():
            if isinstance(module, q_tuple):
                try:
                    w = module.weight()
                    w_int = w.int_repr() if hasattr(w, "int_repr") else w
                    total_params += int(w_int.numel())
                    nonzero_params += int(torch.count_nonzero(w_int).item())
                except Exception:
                    pass
                try:
                    b = module.bias()
                    if b is not None:
                        total_params += int(b.numel())
                        nonzero_params += int(torch.count_nonzero(b).item())
                except Exception:
                    pass

    sparsity_pct = (
        100.0 * (1.0 - (nonzero_params / total_params)) if total_params > 0 else 0.0
    )
    return {
        "total_params": total_params,
        "nonzero_params": nonzero_params,
        "sparsity_pct": round(sparsity_pct, 4),
    }


def measure_disk_size_mb(model: nn.Module, force_fp16_storage: bool = False) -> float:
    """Measure serialized state_dict size in megabytes (MiB)."""
    if force_fp16_storage:
        half_copy = copy.deepcopy(model).cpu().half()
        state = half_copy.state_dict()
    else:
        state = model.state_dict()

    buffer = io.BytesIO()
    torch.save(state, buffer)
    return len(buffer.getvalue()) / (1024.0 * 1024.0)


def estimate_model_flops(
    model: nn.Module,
    input_shape: tuple[int, ...] = (1, 3, 32, 32),
    device: torch.device | None = None,
    fp16_mode: str | None = None,
) -> dict[str, float]:
    """Estimate exact MACs and FLOPs via forward hooks across FP32, FP16, and INT8 models."""
    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")

    macs_total = 0
    handles: list[Any] = []

    q_conv_types: tuple[type, ...] = ()
    q_linear_types: tuple[type, ...] = ()
    try:
        import torch.ao.nn.quantized as qnn
        import torch.ao.nn.quantized.dynamic as qdyn

        q_conv_types = (qnn.Conv2d,)
        q_linear_types = (qnn.Linear, qdyn.Linear)
    except Exception:
        pass

    def conv_hook(module: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        nonlocal macs_total
        out_b, out_c, out_h, out_w = output.shape
        in_c = module.in_channels
        kh, kw = module.kernel_size if isinstance(module.kernel_size, tuple) else (
            module.kernel_size,
            module.kernel_size,
        )
        groups = module.groups
        macs_per_out = (in_c // groups) * kh * kw
        macs_total += out_b * out_c * out_h * out_w * macs_per_out

    def linear_hook(
        module: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor
    ) -> None:
        nonlocal macs_total
        batch = int(inputs[0].shape[0])
        macs_total += batch * int(module.in_features) * int(module.out_features)

    for module in model.modules():
        if isinstance(module, (nn.Conv2d, *q_conv_types)):
            handles.append(module.register_forward_hook(conv_hook))
        elif isinstance(module, (nn.Linear, *q_linear_types)):
            handles.append(module.register_forward_hook(linear_hook))

    was_training = model.training
    model.eval()
    try:
        dummy = torch.randn(*input_shape, device=device)
        with torch.no_grad():
            _ = _forward_with_mode(model, dummy, device=device, fp16_mode=fp16_mode)
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)

    flops_total = 2.0 * float(macs_total)
    return {
        "macs": float(macs_total),
        "flops": flops_total,
        "gflops": flops_total / 1e9,
    }


def evaluate_predictive_metrics(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    fp16_mode: str | None = None,
) -> dict[str, float]:
    """Evaluate Top-1 Accuracy (%), Macro-F1 ([0-1]), and Cross-Entropy loss."""
    was_training = model.training
    model.eval()
    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    total_samples = 0
    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    with torch.no_grad():
        for images, targets in loader:
            logits = _forward_with_mode(model, images, device=device, fp16_mode=fp16_mode)
            logits_fp32 = logits.float().cpu()
            loss = criterion(logits_fp32, targets)
            batch_size = int(targets.size(0))
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

            preds = logits_fp32.argmax(dim=1).numpy()
            all_preds.append(preds)
            all_targets.append(targets.numpy())

    model.train(was_training)

    y_pred = np.concatenate(all_preds) if all_preds else np.array([], dtype=np.int64)
    y_true = np.concatenate(all_targets) if all_targets else np.array([], dtype=np.int64)

    accuracy_pct = float(100.0 * np.mean(y_pred == y_true)) if len(y_true) > 0 else 0.0
    macro_f1 = (
        float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        if len(y_true) > 0
        else 0.0
    )
    avg_loss = total_loss / max(1, total_samples)

    return {
        "top1_accuracy": accuracy_pct,
        "macro_f1": macro_f1,
        "test_loss": avg_loss,
    }


def benchmark_inference(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    telemetry_cfg: dict[str, Any],
    warmup_batches: int = 2,
    target_samples: int = 1000,
    fp16_mode: str | None = None,
) -> dict[str, Any]:
    """Run warmed-up, energy-monitored inference and compute latency and J/1000 metrics."""
    was_training = model.training
    model.eval()
    sync_cuda = device.type == "cuda" and torch.cuda.is_available()

    # Warm-up iterations excluded from timing and energy readings
    with torch.no_grad():
        for idx, (images, _) in enumerate(loader):
            if idx >= warmup_batches:
                break
            _ = _forward_with_mode(model, images, device=device, fp16_mode=fp16_mode)
        if sync_cuda:
            torch.cuda.synchronize()

    samples_evaluated = 0
    batch_latencies_ms: list[float] = []

    monitor = EnergyMonitor(
        stage="inference",
        carbon_intensity_g_per_kwh=float(
            telemetry_cfg.get("carbon_intensity_g_per_kwh", 150.0)
        ),
        country_iso_code=str(telemetry_cfg.get("country_iso_code", "ESP")),
        enable_codecarbon=bool(telemetry_cfg.get("enable_codecarbon", True)),
        enable_pyjoules=bool(telemetry_cfg.get("enable_pyjoules", True)),
        enable_nvml=bool(telemetry_cfg.get("enable_nvml", True)),
        nvml_poll_interval_s=float(telemetry_cfg.get("nvml_poll_interval_s", 0.05)),
        sync_cuda=sync_cuda,
    )

    loader_len = len(loader.dataset)  # type: ignore[arg-type]
    cycles_needed = max(1, math.ceil(target_samples / max(1, loader_len)))

    t_start = time.perf_counter()
    with monitor:
        with torch.no_grad():
            for _ in range(cycles_needed):
                for images, _ in loader:
                    if samples_evaluated >= target_samples:
                        break
                    remaining = target_samples - samples_evaluated
                    if images.size(0) > remaining:
                        images = images[:remaining]

                    b_t0 = time.perf_counter()
                    _ = _forward_with_mode(model, images, device=device, fp16_mode=fp16_mode)
                    if sync_cuda:
                        torch.cuda.synchronize()
                    b_t1 = time.perf_counter()

                    batch_latencies_ms.append((b_t1 - b_t0) * 1000.0)
                    samples_evaluated += int(images.size(0))
                if samples_evaluated >= target_samples:
                    break
    total_time_s = max(1e-9, time.perf_counter() - t_start)

    model.train(was_training)
    meas = monitor.measurement
    assert meas is not None

    latency_ms_per_sample = (total_time_s * 1000.0) / max(1, samples_evaluated)
    throughput = samples_evaluated / total_time_s
    p50_ms = float(np.percentile(batch_latencies_ms, 50)) if batch_latencies_ms else 0.0
    p95_ms = float(np.percentile(batch_latencies_ms, 95)) if batch_latencies_ms else 0.0

    energy_per_inf_j = meas.energy_j / max(1, samples_evaluated)
    energy_per_1000_j = energy_per_inf_j * 1000.0
    co2e_per_1000_g = (meas.co2e_g / max(1, samples_evaluated)) * 1000.0

    return {
        "samples_evaluated": samples_evaluated,
        "total_inference_time_s": total_time_s,
        "latency_ms_per_sample": latency_ms_per_sample,
        "batch_latency_p50_ms": p50_ms,
        "batch_latency_p95_ms": p95_ms,
        "throughput_img_per_s": throughput,
        "inference_energy_j": meas.energy_j,
        "inference_energy_wh": meas.energy_wh,
        "energy_per_inference_j": energy_per_inf_j,
        "energy_per_1000_inferences_j": energy_per_1000_j,
        "inference_co2e_g": meas.co2e_g,
        "co2e_per_1000_inferences_g": co2e_per_1000_g,
        "inference_avg_power_w": meas.avg_power_w,
        "inference_cpu_energy_j": meas.cpu_energy_j,
        "inference_gpu_energy_j": meas.gpu_energy_j,
        "inference_nvml_gpu_energy_j": meas.nvml_gpu_energy_j,
        "inference_nvml_max_temp_c": meas.nvml_gpu_max_temp_c,
        "inference_backends": ",".join(meas.backends_used),
    }
