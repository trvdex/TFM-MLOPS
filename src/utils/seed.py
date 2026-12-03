"""Deterministic seeding utilities for reproducible ML experiments."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_deterministic_seed(seed: int, deterministic_algorithms: bool = True) -> None:
    """Fix seeds across Python, NumPy, and PyTorch CPU/CUDA backends."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    if deterministic_algorithms:
        # warn_only=True avoids hard crashes for minor non-deterministic ops on some backends
        torch.use_deterministic_algorithms(True, warn_only=True)


def seed_worker(worker_id: int) -> None:
    """Worker init function for deterministic PyTorch DataLoader workers."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_generator(seed: int) -> torch.Generator:
    """Create a seeded PyTorch random generator for deterministic shuffling/splitting."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator
