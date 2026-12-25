# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""ROCm: vision patch embeddings (kernel == stride) as one matmul, since MIOpen re-searches solvers per input shape."""

import functools
import os

import torch
import torch.nn.functional as F

from ..rocm_build import is_rocm_torch

__all__ = ["install_patch_conv_matmul", "is_tiling_conv", "patch_conv_matmul"]

_ENV = "UNSLOTH_PATCH_EMBED_LINEAR"  # 0: never, 1: on every device; shared with Studio's diffusion text encoders


def is_tiling_conv(module):
    if not isinstance(module, (torch.nn.Conv2d, torch.nn.Conv3d)):
        return False
    stock = torch.nn.Conv3d if isinstance(module, torch.nn.Conv3d) else torch.nn.Conv2d
    padding = module.padding
    return (
        type(module)._conv_forward is stock._conv_forward
        and tuple(module.kernel_size) == tuple(module.stride)
        and any(k != 1 for k in module.kernel_size)
        and (padding == "valid" or (not isinstance(padding, str) and not any(padding)))
        and all(d == 1 for d in module.dilation)
        and module.groups == 1
    )


def _linear(input, weight, bias, dtype):
    """Sum a 16-bit matmul in fp32 and round once: closer to the fp32 model than a bf16 matmul is."""
    if dtype not in (torch.float16, torch.bfloat16):
        return F.linear(input, weight, bias)
    with torch.autocast(device_type = input.device.type, enabled = False):
        bias = None if bias is None else bias.float()
        return F.linear(input.float(), weight.float(), bias).to(dtype)


def patch_conv_matmul(
    input,
    weight,
    bias,
    dtype = None,
):
    dtype = dtype or input.dtype
    kernel = weight.shape[2:]
    n, channels = input.shape[:2]
    grid = [size // k for size, k in zip(input.shape[2:], kernel)]
    if all(size == k for size, k in zip(input.shape[2:], kernel)):
        return _linear(input.flatten(1), weight.flatten(1), bias, dtype).view(
            n, weight.shape[0], *grid
        )
    for dim, (count, k) in enumerate(zip(grid, kernel), 2):
        input = input.narrow(dim, 0, count * k)
    nd = len(grid)
    patches = input.reshape(n, channels, *(v for pair in zip(grid, kernel) for v in pair))
    order = (0, *range(2, 2 + 2 * nd, 2), 1, *range(3, 3 + 2 * nd, 2))
    patches = patches.permute(order).flatten(1 + nd)
    # contiguous: callers may .view() it, as they can the convolution's.
    return _linear(patches, weight.flatten(1), bias, dtype).movedim(-1, 1).contiguous()


def _output_dtype(input, weight):
    device = input.device.type
    if (
        torch.is_autocast_enabled(device)
        and input.dtype != torch.float64
        and weight.dtype != torch.float64
    ):
        return torch.get_autocast_dtype(device)
    return input.dtype if input.dtype == weight.dtype else None


def _conv_forward(conv, every_device, input, weight, bias):
    kernel = weight.shape[2:]
    if (
        (input.is_cuda or (every_device and not input.is_meta))
        and input.dim() == weight.dim()
        and input.shape[1] == weight.shape[1]
        and all(size >= k for size, k in zip(input.shape[2:], kernel))
        and (dtype := _output_dtype(input, weight)) is not None
    ):
        return patch_conv_matmul(input, weight, bias, dtype)
    return conv(input, weight, bias, tuple(kernel))


def install_patch_conv_matmul(model):
    mode = os.environ.get(_ENV, "").strip().lower()
    forced = mode in ("1", "true", "yes", "on", "force")
    if mode in ("0", "false", "no", "off") or not (forced or is_rocm_torch(torch)):
        return 0
    count = 0
    for module in model.modules():
        if "_conv_forward" in module.__dict__ or not is_tiling_conv(module):
            continue
        # ``_conv_forward``, not ``forward``: accelerate's hook onloads first; partial holds no module, so copies work.
        conv = F.conv3d if isinstance(module, torch.nn.Conv3d) else F.conv2d
        module._conv_forward = functools.partial(_conv_forward, conv, forced)
        count += 1
    return count
