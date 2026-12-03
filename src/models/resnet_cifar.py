"""Quantizable ResNet-18 and ResNet-50 model factory adapted to 32x32 CIFAR-10."""

from __future__ import annotations

import torch.nn as nn
from torchvision.models.quantization import resnet18, resnet50


def build_resnet_cifar(arch: str = "resnet18", num_classes: int = 10) -> nn.Module:
    """Build a quantizable ResNet adapted for 32x32 CIFAR-10 inputs.

    Uses torchvision's quantization-ready ResNet variants (with QuantStub,
    DeQuantStub, FloatFunctional skip additions, and fuse_model()) so both
    FP32/FP16 execution and eager-mode static INT8 quantization work seamlessly.
    """
    normalized = arch.strip().lower()
    if normalized == "resnet18":
        model = resnet18(weights=None, quantize=False)
    elif normalized == "resnet50":
        model = resnet50(weights=None, quantize=False)
    else:
        raise ValueError(f"Unsupported ResNet architecture: '{arch}'. Use 'resnet18' or 'resnet50'.")

    # Replace ImageNet 7x7 stride-2 stem and maxpool to preserve 32x32 spatial resolution
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
