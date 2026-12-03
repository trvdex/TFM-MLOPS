"""Tests for deterministic seeding and CIFAR-10 / synthetic data loaders."""

from __future__ import annotations

import torch

from src.data.cifar10 import build_cifar10_dataloaders
from src.utils.seed import set_deterministic_seed


def test_deterministic_seed_reproducibility() -> None:
    set_deterministic_seed(123)
    a = torch.randn(4, 4)
    set_deterministic_seed(123)
    b = torch.randn(4, 4)
    assert torch.allclose(a, b)


def test_synthetic_dataloaders_shapes_and_balance() -> None:
    cfg = {
        "num_classes": 10,
        "batch_size": 16,
        "eval_batch_size": 16,
        "num_workers": 0,
        "use_synthetic": True,
        "train_subset_size": 60,
        "val_subset_size": 30,
        "test_subset_size": 40,
        "calibration_subset_size": 20,
    }
    bundle = build_cifar10_dataloaders(cfg, seed=42)
    assert bundle.train_size == 60
    assert bundle.val_size == 30
    assert bundle.test_size == 40
    assert bundle.calibration_size == 20

    images, labels = next(iter(bundle.train_loader))
    assert images.shape == (16, 3, 32, 32)
    assert labels.shape == (16,)
    assert int(labels.min()) >= 0 and int(labels.max()) < 10
