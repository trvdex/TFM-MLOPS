"""CIFAR-10 data loading with deterministic splits and Phase 1 subsampling support."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset
from torchvision import datasets, transforms

from src.utils.seed import make_generator, seed_worker

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


@dataclass
class DataBundle:
    """Container holding deterministic train, validation, test, and calibration loaders."""

    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    calibration_loader: DataLoader
    num_classes: int
    train_size: int
    val_size: int
    test_size: int
    calibration_size: int


def _build_transforms(augment_train: bool = True) -> tuple[transforms.Compose, transforms.Compose]:
    eval_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )
    if augment_train:
        train_transform = transforms.Compose(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
            ]
        )
    else:
        train_transform = eval_transform
    return train_transform, eval_transform


def _build_synthetic_dataset(
    num_samples: int,
    num_classes: int,
    seed: int,
) -> TensorDataset:
    generator = make_generator(seed)
    images = torch.randn((num_samples, 3, 32, 32), generator=generator)
    # Deterministic balanced labels across the 10 classes
    labels = torch.arange(num_samples, dtype=torch.long) % num_classes
    perm = torch.randperm(num_samples, generator=generator)
    return TensorDataset(images[perm], labels[perm])


def _slice_subset(dataset: Dataset, subset_size: int | None, seed: int) -> Dataset:
    if subset_size is None or subset_size >= len(dataset):
        return dataset
    if subset_size <= 0:
        raise ValueError(f"subset_size must be positive, got {subset_size}")
    generator = make_generator(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:subset_size].tolist()
    return Subset(dataset, indices)


def _make_loader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
    seed: int,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker if num_workers > 0 else None,
        generator=make_generator(seed) if shuffle else None,
    )


def build_cifar10_dataloaders(
    data_cfg: dict[str, Any],
    seed: int,
    pin_memory: bool = False,
) -> DataBundle:
    """Build deterministic CIFAR-10 (or synthetic smoke-test) DataLoaders."""
    num_classes = int(data_cfg.get("num_classes", 10))
    batch_size = int(data_cfg.get("batch_size", 128))
    eval_batch_size = int(data_cfg.get("eval_batch_size", batch_size))
    num_workers = int(data_cfg.get("num_workers", 0))
    val_fraction = float(data_cfg.get("val_fraction", 0.1))
    use_synthetic = bool(data_cfg.get("use_synthetic", False))
    augment_train = bool(data_cfg.get("augment_train", True))

    train_subset_size = data_cfg.get("train_subset_size")
    val_subset_size = data_cfg.get("val_subset_size")
    test_subset_size = data_cfg.get("test_subset_size")
    calibration_subset_size = data_cfg.get("calibration_subset_size", 256)

    if use_synthetic:
        n_train = int(train_subset_size or 128)
        n_val = int(val_subset_size or 64)
        n_test = int(test_subset_size or 64)
        n_cal = int(calibration_subset_size or min(64, n_train))
        train_ds: Dataset = _build_synthetic_dataset(n_train, num_classes, seed)
        val_ds: Dataset = _build_synthetic_dataset(n_val, num_classes, seed + 1)
        test_ds: Dataset = _build_synthetic_dataset(n_test, num_classes, seed + 2)
        cal_ds: Dataset = _slice_subset(train_ds, min(n_cal, len(train_ds)), seed + 3)
    else:
        data_dir = Path(data_cfg.get("data_dir", "data"))
        data_dir.mkdir(parents=True, exist_ok=True)
        train_tf, eval_tf = _build_transforms(augment_train=augment_train)

        full_train_aug = datasets.CIFAR10(
            root=str(data_dir), train=True, download=True, transform=train_tf
        )
        full_train_eval = datasets.CIFAR10(
            root=str(data_dir), train=True, download=False, transform=eval_tf
        )
        full_test = datasets.CIFAR10(
            root=str(data_dir), train=False, download=True, transform=eval_tf
        )

        total_train = len(full_train_aug)
        val_count = int(round(total_train * val_fraction))
        train_count = total_train - val_count
        perm = torch.randperm(total_train, generator=make_generator(seed)).tolist()
        train_indices = perm[:train_count]
        val_indices = perm[train_count:]

        train_ds = Subset(full_train_aug, train_indices)
        val_ds = Subset(full_train_eval, val_indices)
        train_eval_ds: Dataset = Subset(full_train_eval, train_indices)

        train_ds = _slice_subset(train_ds, train_subset_size, seed + 10)
        val_ds = _slice_subset(val_ds, val_subset_size, seed + 11)
        test_ds = _slice_subset(full_test, test_subset_size, seed + 12)
        cal_ds = _slice_subset(train_eval_ds, calibration_subset_size, seed + 13)

    return DataBundle(
        train_loader=_make_loader(
            train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers,
            pin_memory=pin_memory, seed=seed,
        ),
        val_loader=_make_loader(
            val_ds, batch_size=eval_batch_size, shuffle=False, num_workers=num_workers,
            pin_memory=pin_memory, seed=seed,
        ),
        test_loader=_make_loader(
            test_ds, batch_size=eval_batch_size, shuffle=False, num_workers=num_workers,
            pin_memory=pin_memory, seed=seed,
        ),
        calibration_loader=_make_loader(
            cal_ds, batch_size=eval_batch_size, shuffle=False, num_workers=num_workers,
            pin_memory=pin_memory, seed=seed,
        ),
        num_classes=num_classes,
        train_size=len(train_ds),
        val_size=len(val_ds),
        test_size=len(test_ds),
        calibration_size=len(cal_ds),
    )
