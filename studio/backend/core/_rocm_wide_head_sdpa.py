# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Heads over 256 use SDPA math on Windows ROCm and Linux gfx11 if torch accepts them (pytorch#189849)."""

from __future__ import annotations

import functools
import logging
import os
import sys
import threading
from typing import Any

WIDEST_FUSED_HEAD_DIM = 256
_GUARD_ATTR = "_unsloth_windows_rocm_wide_head_guard"

logger = logging.getLogger(__name__)
_VERDICT: dict = {}


@functools.lru_cache(maxsize = 1)
def _linux_may_have_gfx11() -> bool:
    for name, value in os.environ.items():
        if name.startswith("HSA_OVERRIDE_GFX_VERSION") and value.strip().startswith("11."):
            return True
    if os.path.exists("/dev/dxg"):
        return True  # WSL has no KFD topology
    from utils.hardware.amd import amd_kfd_gpu_gfx_targets

    targets = amd_kfd_gpu_gfx_targets()
    if targets is None:
        return os.path.exists("/dev/kfd")
    return any(not t or t.startswith("gfx11") for t in targets)


def _fused_kernels_on() -> bool:
    import torch
    cuda = torch.backends.cuda
    return cuda.flash_sdp_enabled() and cuda.mem_efficient_sdp_enabled()


def _torch_refuses_wide_heads(device: Any) -> Any:
    import torch

    cuda = torch.backends.cuda

    def settled() -> bool:
        probe = sys.modules.get("core.inference.diffusion_attention")
        off = getattr(probe, "_ROCM_GUARD_DISABLED", ())
        return (cuda.flash_sdp_enabled() or "flash" in off) and (
            cuda.mem_efficient_sdp_enabled() or "mem_efficient" in off
        )

    with _LOCK:
        if _HELD[0] or not settled():
            return None
        q = torch.empty(1, 1, 16, 512, device = device, dtype = torch.float16)
        try:
            params = cuda.SDPAParams(q, q, q, None, 0.0, False, False)
        except TypeError:
            params = cuda.SDPAParams(q, q, q, None, 0.0, False)
        with torch.cuda.device(device):  # these two judge the current card, not the tensor's
            takes = cuda.can_use_flash_attention(params, False)
            takes = takes or cuda.can_use_efficient_attention(params, False)
        if takes:
            return False
        return True if settled() else None


def _card_untrusted(device: Any) -> bool:
    """Judged by architecture: a probe can pass by luck."""
    if sys.platform == "win32" or getattr(device, "type", None) != "cuda":
        return True
    try:
        import torch

        from core.inference.rocm_bf16 import _device_gfx_arch

        index = device.index
        if index not in _VERDICT:
            arch = _device_gfx_arch(torch, index)
            refuses = _torch_refuses_wide_heads(device) if arch.startswith("gfx11") else False
            if not arch or refuses is None:
                return True
            if refuses and not _fused_kernels_on():
                return False
            _VERDICT[index] = arch.startswith("gfx11") and not refuses
            if _VERDICT[index]:
                logger.warning(
                    "PyTorch %s computes attention heads wider than %d wrongly on %s: they run on exact math",
                    torch.__version__,
                    WIDEST_FUSED_HEAD_DIM,
                    arch,
                )
        return _VERDICT[index]
    except Exception:  # noqa: BLE001
        return True


def linux_host_may_have_gfx11() -> bool:
    """Whatever this torch does now: an older one here may have computed wide heads wrongly."""
    try:
        import torch

        from core.inference.rocm_bf16 import is_rocm_torch
        return sys.platform.startswith("linux") and is_rocm_torch(torch) and _linux_may_have_gfx11()
    except Exception:  # noqa: BLE001
        return False


def linux_wide_heads_untrusted(device: Any = None) -> bool:
    if not sys.platform.startswith("linux"):
        return False
    try:
        import torch

        from core.inference.rocm_bf16 import is_rocm_torch

        if not is_rocm_torch(torch) or not _linux_may_have_gfx11():
            return False
        if getattr(device, "type", None) != "cuda":
            device = torch.device("cuda", torch.cuda.current_device())
        return _card_untrusted(device)
    except Exception:  # noqa: BLE001
        return False


# Process-wide flags: first call in saves, last restores.
_HELD = [0, None]
_LOCK = threading.Lock()


def _math_on() -> None:
    from torch.nn.attention import SDPBackend, _cur_sdpa_kernel_backends, _sdpa_kernel
    with _LOCK:
        if _HELD[0] == 0:
            _HELD[1] = _cur_sdpa_kernel_backends()
        # Another thread's sdpa_kernel may have changed flags.
        _sdpa_kernel([SDPBackend.MATH])
        _HELD[0] += 1


def _math_off() -> None:
    from torch.nn.attention import _sdpa_kernel
    with _LOCK:
        _HELD[0] -= 1
        if _HELD[0] == 0:
            _sdpa_kernel(_HELD[1])
            _HELD[1] = None


def _wide_cuda_head(query: Any) -> bool:
    # Strided NestedTensor .shape raises: use size(-1).
    if getattr(getattr(query, "device", None), "type", None) != "cuda":
        return False
    if getattr(query, "is_nested", False):
        try:
            return int(query.size(-1)) > WIDEST_FUSED_HEAD_DIM
        except Exception:  # noqa: BLE001 -- a ragged head dim: no fixed width to judge
            return False
    shape = getattr(query, "shape", None) or ()
    return len(shape) > 0 and int(shape[-1]) > WIDEST_FUSED_HEAD_DIM


_ORIGINALS: dict = {}


def _math_only(token: str, query: Any, key: Any, value: Any, *args: Any, **kwargs: Any) -> Any:
    """allow_in_graph: Dynamo can't enter the lock; restore run-time backends."""
    if not _card_untrusted(getattr(query, "device", None)):
        return _ORIGINALS[token](query, key, value, *args, **kwargs)
    _math_on()
    try:
        return _ORIGINALS[token](query, key, value, *args, **kwargs)
    finally:
        _math_off()


def guard_sdpa(sdpa: Any) -> Any:
    if getattr(sdpa, _GUARD_ATTR, False):
        return sdpa
    try:
        import torch._dynamo
        torch._dynamo.allow_in_graph(_math_only)
    except Exception:  # noqa: BLE001 -- eager calls still take the math backend
        pass
    token = f"sdpa_{len(_ORIGINALS)}"  # str: Dynamo may make an int symbolic
    _ORIGINALS[token] = sdpa

    @functools.wraps(sdpa)
    def guarded(query: Any, key: Any, value: Any, *args: Any, **kwargs: Any) -> Any:
        if _wide_cuda_head(query):
            return _math_only(token, query, key, value, *args, **kwargs)
        return sdpa(query, key, value, *args, **kwargs)

    setattr(guarded, _GUARD_ATTR, True)
    return guarded


def install_rocm_wide_head_sdpa_guard(log: Any = None) -> bool:
    try:
        from core._torchao_stub import _is_windows_rocm, torch_is_rocm

        windows = _is_windows_rocm()
        if not windows and not (
            sys.platform.startswith("linux") and torch_is_rocm() and _linux_may_have_gfx11()
        ):
            return False
        import torch.nn.functional as F

        F.scaled_dot_product_attention = guard_sdpa(F.scaled_dot_product_attention)
        if windows:
            (log or logger).info(
                "Windows ROCm: attention heads wider than %d run on the SDPA math backend",
                WIDEST_FUSED_HEAD_DIM,
            )
        return True
    except Exception:  # noqa: BLE001 -- the stock kernels stay on rather than failing the worker
        logger.debug("ROCm wide-head SDPA guard not installed", exc_info = True)
        return False
