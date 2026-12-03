"""Tests for unstructured L1, physically compacted structured pruning, and quantization."""

from __future__ import annotations

import torch

from src.compression.pruning import (
    apply_structured_filter_pruning,
    apply_unstructured_l1_pruning,
)
from src.compression.quantization import (
    apply_fp16_quantization,
    apply_int8_dynamic_quantization,
    apply_int8_static_quantization,
)
from src.data.cifar10 import build_cifar10_dataloaders
from src.evaluation.metrics import (
    count_parameters,
    estimate_model_flops,
    evaluate_predictive_metrics,
    measure_disk_size_mb,
)
from src.models.resnet_cifar import build_resnet_cifar


def test_unstructured_vs_structured_pruning() -> None:
    base = build_resnet_cifar("resnet18", num_classes=10)
    base_params = count_parameters(base)
    base_flops = estimate_model_flops(base, device=torch.device("cpu"))
    base_mb = measure_disk_size_mb(base)

    # Unstructured L1 reduces active nonzero params but preserves dense tensor total_params
    unstruct, _ = apply_unstructured_l1_pruning(base, amount=0.4, make_permanent=True)
    u_params = count_parameters(unstruct)
    assert u_params["total_params"] == base_params["total_params"]
    assert u_params["nonzero_params"] < base_params["nonzero_params"]
    assert u_params["sparsity_pct"] > 35.0

    # Structured L2 physically compacts layers, shrinking total_params, disk MB, and FLOPs
    struct, _ = apply_structured_filter_pruning(
        base, amount=0.4, min_channels=8, physical_compaction=True
    )
    s_params = count_parameters(struct)
    s_flops = estimate_model_flops(struct, device=torch.device("cpu"))
    s_mb = measure_disk_size_mb(struct)
    assert s_params["total_params"] < base_params["total_params"] * 0.65
    assert s_flops["gflops"] < base_flops["gflops"] * 0.65
    assert s_mb < base_mb * 0.65


def test_quantization_and_hybrid_pruning_int8_static() -> None:
    base = build_resnet_cifar("resnet18", num_classes=10)
    base_mb = measure_disk_size_mb(base)
    bundle = build_cifar10_dataloaders(
        {
            "use_synthetic": True,
            "train_subset_size": 32,
            "val_subset_size": 16,
            "test_subset_size": 32,
            "calibration_subset_size": 32,
            "batch_size": 16,
        },
        seed=42,
    )

    # FP16
    fp16_model, fp16_meta = apply_fp16_quantization(base, target_device=torch.device("cpu"))
    fp16_mb = measure_disk_size_mb(
        fp16_model, force_fp16_storage=bool(fp16_meta["force_fp16_storage"])
    )
    assert fp16_mb < base_mb * 0.6
    pred_fp16 = evaluate_predictive_metrics(
        fp16_model, bundle.test_loader, device=torch.device("cpu"), fp16_mode=fp16_meta["fp16_mode"]
    )
    assert 0.0 <= pred_fp16["top1_accuracy"] <= 100.0

    # INT8 Dynamic
    dyn_model, _ = apply_int8_dynamic_quantization(base)
    dyn_params = count_parameters(dyn_model)
    assert dyn_params["total_params"] > 10_000_000
    assert dyn_model(torch.randn(2, 3, 32, 32)).shape == (2, 10)

    # INT8 Static
    stat_model, _ = apply_int8_static_quantization(base, bundle.calibration_loader)
    stat_mb = measure_disk_size_mb(stat_model)
    stat_params = count_parameters(stat_model)
    stat_flops = estimate_model_flops(stat_model, device=torch.device("cpu"))
    assert stat_mb < base_mb * 0.35
    assert stat_params["total_params"] > 10_000_000
    assert stat_flops["gflops"] > 0.2
    assert stat_model(torch.randn(2, 3, 32, 32)).shape == (2, 10)

    # Hybrid: Structured Pruning + Static INT8
    pruned, _ = apply_structured_filter_pruning(base, amount=0.3, min_channels=8)
    hybrid_model, _ = apply_int8_static_quantization(pruned, bundle.calibration_loader)
    hybrid_mb = measure_disk_size_mb(hybrid_model)
    assert hybrid_mb < stat_mb * 0.75
    assert hybrid_model(torch.randn(2, 3, 32, 32)).shape == (2, 10)
