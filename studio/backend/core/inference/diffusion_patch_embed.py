# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Qwen-VL ``patch_embed.proj`` (Conv3d, kernel == stride) as one F.linear.

torch 2.9.x refuses cuDNN for bf16 / fp16 Conv3d on cuDNN 9.8-9.14 (``use_cudnn`` in
Convolution.cpp; fixed in 2.10), and the 2.9 wheels ship 9.10.2, so it hits slow_conv3d
(37 s for 4096 patches on an L4 vs under 1 ms as a matmul).
ROCm: a cold MIOpen solver search fails at 16384+ patches; the matmul also avoids the slow first call.
fp32 is allowed on ROCm because MiniMax-H3 runs this tower in float32.
``UNSLOTH_PATCH_EMBED_LINEAR=0`` keeps the stock conv, ``=1`` forces it on any CUDA / ROCm torch.
"""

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
    """True when this torch build runs half / bf16 Conv3d (kernel != 1) on the native kernel.
    2.9.0 checks its compile-time cuDNN with no upper bound; 2.9.1+ checks the runtime one in [9.8, 9.15)."""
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
    """A Conv3d that tiles its input: kernel == stride, no padding / dilation / groups."""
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
    """``F.conv3d(x, weight, bias, stride = kernel)`` for x of shape [N, *weight.shape[1:]], as a matmul."""
    import torch.nn.functional as F

    out = F.linear(x.reshape(x.shape[0], -1), weight.reshape(weight.shape[0], -1), bias)
    return out.view(x.shape[0], weight.shape[0], 1, 1, 1)


def _is_cuda(x: Any) -> bool:
    return bool(x.is_cuda)


def _dtype_ok(x: Any, weight: Any, rocm: bool) -> bool:
    """CUDA: matching half / bf16. ROCm: also fp32, incl. fp32 pixels on a half / bf16 weight (H3 tower)."""
    import torch

    half = (torch.bfloat16, torch.float16)
    if not rocm:
        return x.dtype in half and x.dtype == weight.dtype
    if weight.dtype not in (*half, torch.float32):
        return False
    return x.dtype == weight.dtype or x.dtype == torch.float32


def _linear_patch_conv(module: Any, x: Any) -> Any:
    """One patch per row ([N, C, kt, kh, kw]) on the GPU in a supported dtype: the matmul; anything else: stock."""
    import torch

    weight = module.weight
    if (
        x.dim() != 5
        or tuple(x.shape[1:]) != tuple(weight.shape[1:])
        or not _dtype_ok(x, weight, getattr(module, "_unsloth_patch_embed_rocm", False))
        or not _is_cuda(x)
    ):
        return torch.nn.Conv3d.forward(module, x)
    return patch_conv_as_linear(x, weight, module.bias)


def _linear_conv_forward(module: Any, x: Any, weight: Any, bias: Any) -> Any:
    """``Conv3d._conv_forward`` for a projection whose ``forward`` an offload hook owns: same rules as
    ``_linear_patch_conv``, on the weight the stock forward passes in."""
    import torch

    if (
        x.dim() != 5
        or tuple(x.shape[1:]) != tuple(weight.shape[1:])
        or not _dtype_ok(x, weight, getattr(module, "_unsloth_patch_embed_rocm", False))
        or not _is_cuda(x)
    ):
        return torch.nn.Conv3d._conv_forward(module, x, weight, bias)
    return patch_conv_as_linear(x, weight, bias)


def _hook_wraps_conv3d_forward(conv: Any) -> bool:
    """True when the instance ``forward`` is a hook chain (``__wrapped__`` links, as diffusers and accelerate set)
    ending at the stock ``Conv3d.forward`` bound to this module; any other replaced forward is left alone."""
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
    """Swap every ``*PatchEmbed.proj`` patchify Conv3d in the pipeline for the matmul; returns the count.
    ``rocm_only`` keeps CUDA video loads unchanged."""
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
                # An offload hook (diffusers group / leaf offload, accelerate) owns ``forward`` and calls the
                # stock Conv3d.forward under it, which calls ``self._conv_forward``: swap that, so the hook's
                # onload still runs first and the matmul sees the onloaded weight.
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
