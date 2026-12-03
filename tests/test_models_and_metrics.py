"""Tests for ResNet-18/50 CIFAR adaptation and complexity/predictive metrics."""

from __future__ import annotations

import torch

from src.data.cifar10 import build_cifar10_dataloaders
from src.evaluation.metrics import (
    count_parameters,
    estimate_model_flops,
    evaluate_predictive_metrics,
    measure_disk_size_mb,
)
from src.models.resnet_cifar import build_resnet_cifar


def test_resnet18_and_resnet50_cifar_forward() -> None:
    x = torch.randn(2, 3, 32, 32)
    r18 = build_resnet_cifar("resnet18", num_classes=10)
    r50 = build_resnet_cifar("resnet50", num_classes=10)
    assert r18(x).shape == (2, 10)
    assert r50(x).shape == (2, 10)

    params_18 = count_parameters(r18)
    assert 11_000_000 < params_18["total_params"] < 11_500_000
    assert 0.99 * params_18["total_params"] < params_18["nonzero_params"] <= params_18["total_params"]
    assert params_18["sparsity_pct"] < 1.0


def test_metrics_disk_flops_and_predictive() -> None:
    model = build_resnet_cifar("resnet18", num_classes=10)
    disk_mb = measure_disk_size_mb(model)
    assert 40.0 < disk_mb < 46.0

    flops = estimate_model_flops(model, input_shape=(1, 3, 32, 32), device=torch.device("cpu"))
    assert flops["macs"] > 1e8
    assert flops["gflops"] > 0.2

    bundle = build_cifar10_dataloaders(
        {
            "use_synthetic": True,
            "train_subset_size": 32,
            "val_subset_size": 16,
            "test_subset_size": 32,
            "calibration_subset_size": 16,
            "batch_size": 16,
        },
        seed=42,
    )
    pred = evaluate_predictive_metrics(model, bundle.test_loader, device=torch.device("cpu"))
    assert 0.0 <= pred["top1_accuracy"] <= 100.0
    assert 0.0 <= pred["macro_f1"] <= 1.0
    assert pred["test_loss"] > 0.0
