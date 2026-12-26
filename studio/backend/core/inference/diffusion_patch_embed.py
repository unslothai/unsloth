# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Run Qwen-VL `patch_embed.proj` as F.linear: avoids slow_conv3d on torch 2.9.x and MIOpen failures on ROCm."""

from __future__ import annotations

import os
import re
import types
from typing import Any, Optional

PATCH_EMBED_LINEAR_ENV = "UNSLOTH_PATCH_EMBED_LINEAR"
_FALSE = ("0", "false", "no", "off")
_TRUE = ("1", "true", "yes", "on", "force")
_CUDNN_REFUSED = (90800, 91500)


def _torch_version(version: str) -> Optional[tuple[int, int, int]]:
    try:
        parts = str(version).split("+", 1)[0].split(".")
        m = re.match(r"\d+", parts[2] if len(parts) > 2 else "0")
        return int(parts[0]), int(parts[1]), int(m.group(0)) if m else 0
    except (IndexError, TypeError, ValueError):
        return None


def conv3d_skips_cudnn(
    torch_version: str,
    cudnn_version: Optional[int],
    compiled_cudnn: Optional[int] = None,
) -> bool:
    """True if half / bf16 Conv3d runs native: 2.9.0 compile-time cuDNN >= 9.8; 2.9.1+ runtime in [9.8, 9.15)."""
    v = _torch_version(torch_version)
    if v is None or v[:2] != (2, 9):
        return False
    lo, hi = _CUDNN_REFUSED
    if v[2] == 0:
        ref = compiled_cudnn if compiled_cudnn is not None else cudnn_version
        return ref is not None and int(ref) >= lo
    return cudnn_version is not None and lo <= int(cudnn_version) < hi


def _compiled_cudnn(torch: Any) -> Optional[int]:
    try:
        major, minor, patch = torch._C._cudnn.getCompileVersion()
        return int(major) * 10000 + int(minor) * 100 + int(patch)
    except Exception:  # noqa: BLE001 - no compile-time cuDNN version: use the runtime one
        return None


def _mode() -> str:
    value = os.environ.get(PATCH_EMBED_LINEAR_ENV, "").strip().lower()
    if value in _FALSE:
        return "off"
    if value in _TRUE:
        return "force"
    return "auto"


def _rocm_build() -> bool:
    import torch

    from .rocm_bf16 import is_rocm_torch
    return is_rocm_torch(torch)


def _runtime_affected() -> bool:
    import torch

    if _rocm_build() or not torch.cuda.is_available():
        return False
    try:
        cudnn = torch.backends.cudnn.version()
    except Exception:  # noqa: BLE001 - no cuDNN: nothing to work around
        return False
    return conv3d_skips_cudnn(torch.__version__, cudnn, _compiled_cudnn(torch))


def is_patchify_conv3d(conv: Any) -> bool:
    import torch

    if not isinstance(conv, torch.nn.Conv3d) or type(conv).forward is not torch.nn.Conv3d.forward:
        return False
    kernel = tuple(conv.kernel_size)
    padding = conv.padding
    return (
        kernel == tuple(conv.stride)
        and any(k != 1 for k in kernel)
        and (padding == "valid" or tuple(padding) == (0, 0, 0))
        and tuple(conv.dilation) == (1, 1, 1)
        and conv.groups == 1
        and conv.padding_mode == "zeros"
        and isinstance(getattr(conv, "weight", None), torch.nn.Parameter)
    )


def patch_conv_as_linear(x: Any, weight: Any, bias: Any) -> Any:
    """x has shape [N, *weight.shape[1:]]; stride equals the kernel."""
    import torch.nn.functional as F

    # flatten(1), not reshape(N, -1): an empty patch batch keeps its width.
    out = F.linear(x.flatten(1), weight.flatten(1), bias)
    return out.view(x.shape[0], weight.shape[0], 1, 1, 1)


def _is_cuda(x: Any) -> bool:
    return bool(x.is_cuda)


def _dtype_ok(x: Any, weight: Any, rocm: bool) -> bool:
    """CUDA: matching half / bf16. ROCm: also fp32, including fp32 pixels on a half / bf16 weight."""
    import torch

    half = (torch.bfloat16, torch.float16)
    if not rocm:
        return x.dtype in half and x.dtype == weight.dtype
    if weight.dtype not in (*half, torch.float32):
        return False
    return x.dtype == weight.dtype or x.dtype == torch.float32


def _linear_patch_conv(module: Any, input: Any) -> Any:  # noqa: A002 - Conv3d.forward's keyword
    import torch

    weight = module.weight
    if (
        input.dim() != 5
        or tuple(input.shape[1:]) != tuple(weight.shape[1:])
        or not _dtype_ok(input, weight, getattr(module, "_unsloth_patch_embed_rocm", False))
        or not _is_cuda(input)
    ):
        return torch.nn.Conv3d.forward(module, input)
    return patch_conv_as_linear(input, weight, module.bias)


def _linear_conv_forward(module: Any, input: Any, weight: Any, bias: Any) -> Any:  # noqa: A002
    import torch
    if (
        input.dim() != 5
        or tuple(input.shape[1:]) != tuple(weight.shape[1:])
        or not _dtype_ok(input, weight, getattr(module, "_unsloth_patch_embed_rocm", False))
        or not _is_cuda(input)
    ):
        return torch.nn.Conv3d._conv_forward(module, input, weight, bias)
    return patch_conv_as_linear(input, weight, bias)


def _hook_wraps_conv3d_forward(conv: Any) -> bool:
    import torch

    fn = conv.__dict__.get("forward")
    for _ in range(32):
        if (
            getattr(fn, "__func__", None) is torch.nn.Conv3d.forward
            and getattr(fn, "__self__", None) is conv
        ):
            return True
        fn = getattr(fn, "__wrapped__", None)
        if fn is None:
            return False
    return False


def install_patch_embed_linear(
    pipe: Any,
    target: Any,
    *,
    logger: Any = None,
    affected: Optional[bool] = None,
    rocm: Optional[bool] = None,
    rocm_only: bool = False,
) -> int:
    mode = _mode()
    if mode == "off" or getattr(target, "device", None) != "cuda":
        return 0
    if rocm is None:
        try:
            rocm = _rocm_build()
        except Exception:  # noqa: BLE001 - treat as CUDA
            rocm = False
    if mode == "auto":
        if affected is None:
            try:
                affected = rocm or (not rocm_only and _runtime_affected())
            except Exception:  # noqa: BLE001 - the stock conv stays
                affected = False
        if not affected:
            return 0
    patched = 0
    for component in getattr(pipe, "components", {}).values() or ():
        modules = getattr(component, "modules", None)
        if not callable(modules):
            continue
        for module in modules():
            if not type(module).__name__.endswith("PatchEmbed"):
                continue
            conv = getattr(module, "proj", None)
            if (
                conv is None
                or getattr(conv, "_unsloth_patch_embed_linear", False)
                or not is_patchify_conv3d(conv)
            ):
                continue
            if "forward" not in conv.__dict__:
                conv.forward = types.MethodType(_linear_patch_conv, conv)
            elif _hook_wraps_conv3d_forward(conv) and "_conv_forward" not in conv.__dict__:
                # An offload hook owns ``forward``: swapping ``_conv_forward`` lets its onload run first.
                conv._conv_forward = types.MethodType(_linear_conv_forward, conv)
            else:
                continue
            conv._unsloth_patch_embed_linear = True
            conv._unsloth_patch_embed_rocm = bool(rocm)
            patched += 1
    if patched and logger is not None:
        logger.info(
            "diffusion.patch_embed_linear: %d vision patch embed(s) run as a matmul (%s)",
            patched,
            "ROCm: MIOpen's cold-cache solver search fails at 16384+ patches"
            if rocm
            else "torch 2.9 skips cuDNN for this Conv3d on cuDNN 9.8-9.14",
        )
    return patched
