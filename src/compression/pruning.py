"""Unstructured L1 and physically-compacted structured filter pruning for ResNet."""

from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune


def _slice_conv2d(
    conv: nn.Conv2d,
    out_indices: torch.Tensor | None = None,
    in_indices: torch.Tensor | None = None,
) -> nn.Conv2d:
    """Create a physically smaller Conv2d layer keeping selected input/output channels."""
    w = conv.weight.data
    if out_indices is not None:
        w = w.index_select(0, out_indices.to(w.device))
    if in_indices is not None:
        w = w.index_select(1, in_indices.to(w.device))

    new_conv = nn.Conv2d(
        in_channels=w.shape[1],
        out_channels=w.shape[0],
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=conv.bias is not None,
        padding_mode=conv.padding_mode,
    ).to(device=w.device, dtype=w.dtype)

    new_conv.weight.data.copy_(w)
    if conv.bias is not None:
        b = conv.bias.data
        if out_indices is not None:
            b = b.index_select(0, out_indices.to(b.device))
        new_conv.bias.data.copy_(b)
    return new_conv


def _slice_batchnorm2d(bn: nn.BatchNorm2d, indices: torch.Tensor) -> nn.BatchNorm2d:
    """Create a physically smaller BatchNorm2d layer keeping selected channels."""
    idx = indices.to(bn.weight.device)
    new_bn = nn.BatchNorm2d(
        num_features=len(idx),
        eps=bn.eps,
        momentum=bn.momentum,
        affine=bn.affine,
        track_running_stats=bn.track_running_stats,
    ).to(device=bn.weight.device, dtype=bn.weight.dtype)

    if bn.affine:
        new_bn.weight.data.copy_(bn.weight.data.index_select(0, idx))
        new_bn.bias.data.copy_(bn.bias.data.index_select(0, idx))
    if bn.track_running_stats and bn.running_mean is not None and bn.running_var is not None:
        new_bn.running_mean.data.copy_(bn.running_mean.data.index_select(0, idx))
        new_bn.running_var.data.copy_(bn.running_var.data.index_select(0, idx))
        if hasattr(bn, "num_batches_tracked") and bn.num_batches_tracked is not None:
            new_bn.num_batches_tracked.data.copy_(bn.num_batches_tracked.data)
    return new_bn


def _slice_linear_in(linear: nn.Linear, in_indices: torch.Tensor) -> nn.Linear:
    """Create a Linear layer with physically fewer input features."""
    idx = in_indices.to(linear.weight.device)
    w = linear.weight.data.index_select(1, idx)
    new_linear = nn.Linear(
        in_features=w.shape[1],
        out_features=linear.out_features,
        bias=linear.bias is not None,
    ).to(device=w.device, dtype=w.dtype)
    new_linear.weight.data.copy_(w)
    if linear.bias is not None:
        new_linear.bias.data.copy_(linear.bias.data)
    return new_linear


def _select_top_l2_channels(
    conv_layers: list[nn.Conv2d],
    amount: float,
    min_channels: int,
) -> torch.Tensor:
    """Compute coupled L2 filter scores across conv layers and pick sorted indices to keep."""
    out_c = conv_layers[0].out_channels
    scores = torch.zeros(out_c, dtype=torch.float32, device=conv_layers[0].weight.device)
    for conv in conv_layers:
        flat = conv.weight.data.detach().float().view(out_c, -1)
        scores += torch.linalg.vector_norm(flat, ord=2, dim=1)

    keep_k = max(min_channels, int(round(out_c * (1.0 - amount))))
    keep_k = min(keep_k, out_c)
    top_indices = torch.topk(scores, k=keep_k, largest=True).indices
    return torch.sort(top_indices).values


def apply_unstructured_l1_pruning(
    model: nn.Module,
    amount: float,
    make_permanent: bool = True,
) -> tuple[nn.Module, dict[str, Any]]:
    """Apply global L1 unstructured weight pruning across Conv2d and Linear layers.

    By default bakes masks permanently into dense weights (preserving tensor shapes)
    so experiments can contrast theoretical parameter sparsity against real GPU/CPU energy.
    """
    if not 0.0 < amount < 1.0:
        raise ValueError(f"Pruning amount must be in (0, 1), got {amount}")

    pruned_model = copy.deepcopy(model)
    parameters_to_prune: list[tuple[nn.Module, str]] = []
    for module in pruned_model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            parameters_to_prune.append((module, "weight"))

    if not parameters_to_prune:
        raise RuntimeError("No Conv2d or Linear layers found for unstructured pruning.")

    prune.global_unstructured(
        parameters_to_prune,
        pruning_method=prune.L1Unstructured,
        amount=amount,
    )

    if make_permanent:
        for module, name in parameters_to_prune:
            prune.remove(module, name)

    return pruned_model, {
        "pruning_type": "unstructured_l1",
        "amount": amount,
        "make_permanent": make_permanent,
        "layers_pruned": len(parameters_to_prune),
    }


def _compact_resnet_structured(
    model: nn.Module,
    amount: float,
    min_channels: int = 8,
) -> nn.Module:
    """Physically compact filters in QuantizableResNet (BasicBlock & Bottleneck)."""
    stage_names = ["layer1", "layer2", "layer3", "layer4"]
    stages = [getattr(model, name) for name in stage_names]
    is_bottleneck = hasattr(stages[0][0], "conv3")

    # 1. Coupled residual streams per stage
    stream_indices: dict[str, torch.Tensor] = {}

    for s_idx, s_name in enumerate(stage_names):
        stage = stages[s_idx]
        coupled_convs: list[nn.Conv2d] = []
        if s_idx == 0 and stage[0].downsample is None:
            coupled_convs.append(model.conv1)
        if stage[0].downsample is not None:
            coupled_convs.append(stage[0].downsample[0])
        for block in stage:
            coupled_convs.append(block.conv3 if is_bottleneck else block.conv2)

        keep_idx = _select_top_l2_channels(coupled_convs, amount=amount, min_channels=min_channels)
        stream_indices[s_name] = keep_idx

    # Stem conv1/bn1 -> layer1
    if stages[0][0].downsample is None:
        stem_idx = stream_indices["layer1"]
        model.conv1 = _slice_conv2d(model.conv1, out_indices=stem_idx)
        model.bn1 = _slice_batchnorm2d(model.bn1, indices=stem_idx)
        prev_stream_idx = stem_idx
    else:
        # Stem is only connected into layer1[0].conv1 and layer1[0].downsample[0]
        stem_idx = _select_top_l2_channels([model.conv1], amount=amount, min_channels=min_channels)
        model.conv1 = _slice_conv2d(model.conv1, out_indices=stem_idx)
        model.bn1 = _slice_batchnorm2d(model.bn1, indices=stem_idx)
        prev_stream_idx = stem_idx

    # Rewrite each stage's producer & consumer layers
    for s_idx, s_name in enumerate(stage_names):
        stage = stages[s_idx]
        cur_stream_idx = stream_indices[s_name]

        for b_idx, block in enumerate(stage):
            in_idx_for_block = prev_stream_idx if b_idx == 0 else cur_stream_idx

            if b_idx == 0 and block.downsample is not None:
                block.downsample[0] = _slice_conv2d(
                    block.downsample[0],
                    out_indices=cur_stream_idx,
                    in_indices=in_idx_for_block,
                )
                block.downsample[1] = _slice_batchnorm2d(
                    block.downsample[1],
                    indices=cur_stream_idx,
                )

            if is_bottleneck:
                mid1_idx = _select_top_l2_channels(
                    [block.conv1], amount=amount, min_channels=min_channels
                )
                mid2_idx = _select_top_l2_channels(
                    [block.conv2], amount=amount, min_channels=min_channels
                )
                block.conv1 = _slice_conv2d(
                    block.conv1, out_indices=mid1_idx, in_indices=in_idx_for_block
                )
                block.bn1 = _slice_batchnorm2d(block.bn1, indices=mid1_idx)
                block.conv2 = _slice_conv2d(
                    block.conv2, out_indices=mid2_idx, in_indices=mid1_idx
                )
                block.bn2 = _slice_batchnorm2d(block.bn2, indices=mid2_idx)
                block.conv3 = _slice_conv2d(
                    block.conv3, out_indices=cur_stream_idx, in_indices=mid2_idx
                )
                block.bn3 = _slice_batchnorm2d(block.bn3, indices=cur_stream_idx)
            else:
                mid_idx = _select_top_l2_channels(
                    [block.conv1], amount=amount, min_channels=min_channels
                )
                block.conv1 = _slice_conv2d(
                    block.conv1, out_indices=mid_idx, in_indices=in_idx_for_block
                )
                block.bn1 = _slice_batchnorm2d(block.bn1, indices=mid_idx)
                block.conv2 = _slice_conv2d(
                    block.conv2, out_indices=cur_stream_idx, in_indices=mid_idx
                )
                block.bn2 = _slice_batchnorm2d(block.bn2, indices=cur_stream_idx)

        prev_stream_idx = cur_stream_idx

    model.fc = _slice_linear_in(model.fc, in_indices=stream_indices["layer4"])
    return model


def apply_structured_filter_pruning(
    model: nn.Module,
    amount: float,
    min_channels: int = 8,
    physical_compaction: bool = True,
) -> tuple[nn.Module, dict[str, Any]]:
    """Apply L2 structured filter pruning (with physical tensor compaction by default).

    When physical_compaction=True, physically shrinks Conv2d/BatchNorm2d/Linear tensors
    across residual skip connections so memory footprint, FLOPs, and GPU/CPU energy decrease.
    """
    if not 0.0 < amount < 1.0:
        raise ValueError(f"Pruning amount must be in (0, 1), got {amount}")

    pruned_model = copy.deepcopy(model)
    if physical_compaction:
        pruned_model = _compact_resnet_structured(
            pruned_model, amount=amount, min_channels=min_channels
        )
        # Sanity check forward shape consistency on current model device
        device = next(pruned_model.parameters()).device
        was_training = pruned_model.training
        pruned_model.eval()
        with torch.no_grad():
            _ = pruned_model(torch.randn(2, 3, 32, 32, device=device))
        pruned_model.train(was_training)
    else:
        for module in pruned_model.modules():
            if isinstance(module, nn.Conv2d) and module is not pruned_model.conv1:
                prune.ln_structured(module, name="weight", amount=amount, n=2, dim=0)
                prune.remove(module, "weight")

    return pruned_model, {
        "pruning_type": "structured_l2_filters",
        "amount": amount,
        "min_channels": min_channels,
        "physical_compaction": physical_compaction,
    }
