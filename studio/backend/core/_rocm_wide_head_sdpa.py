# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""ROCm on Windows and gfx11 cards on Linux: attention with a head wider than 256 runs on the SDPA math backend.

AMD's kernels for head dim 512 are wrong on gfx11 (pytorch#189849). Windows torch 2.11.0+rocm7.14.0 on gfx1151 accepts
them and is off fp64 math by relative error 1 to 1e20 or non-finite at Gemma 4's global-layer shapes, gradients too;
math is right (0.003). On Linux gfx1151 the same calls write nothing, so the result is whatever memory held (or a HIP
error on some wheels): 2.11+rocm7.14 / 10.0, 2.13+rocm7.2 / 10.0 and 2.14.1+rocm7.2 take such heads (#25195).
2.11+rocm7.13, 2.12+rocm7.2 and wheels with pytorch#194280 refuse them and are left alone. Heads up to 256 keep their
fused kernels (measured correct). A no-op elsewhere."""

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
_VERDICT: dict = {}  # cuda index -> its fused kernels take a wide head and get it wrong


@functools.lru_cache(maxsize = 1)
def _linux_may_have_gfx11() -> bool:
    """From sysfs and the environment, so it opens no GPU context. False only if no card here can be gfx11."""
    for name, value in os.environ.items():
        if name.startswith("HSA_OVERRIDE_GFX_VERSION") and value.strip().startswith("11."):
            return True
    if os.path.exists("/dev/dxg"):
        return True  # WSL has no KFD topology
    from utils.hardware.amd import amd_kfd_gpu_gfx_targets

    targets = amd_kfd_gpu_gfx_targets()
    if targets is None:  # no topology, or a node the container hides
        return os.path.exists("/dev/kfd")
    return any(not t or t.startswith("gfx11") for t in targets)


def _fused_kernels_on() -> bool:
    import torch
    cuda = torch.backends.cuda
    return cuda.flash_sdp_enabled() and cuda.mem_efficient_sdp_enabled()


def _torch_refuses_wide_heads(device: Any) -> Any:
    """Whether this torch turns head dim 512 down by itself: a dispatch query, no kernel runs. None: cannot tell now."""
    import torch

    cuda = torch.backends.cuda

    def settled() -> bool:
        # A kernel is off for a moment (someone's sdpa_kernel), or because diffusion_attention's probe turned it off.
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
        except TypeError:  # torch without the enable_gqa field
            params = cuda.SDPAParams(q, q, q, None, 0.0, False)
        if cuda.can_use_flash_attention(params, False) or cuda.can_use_efficient_attention(
            params, False
        ):
            return False
        return True if settled() else None


def _card_untrusted(device: Any) -> bool:
    """Windows ROCm: always. Linux: a gfx11 card, unless this torch refuses such heads itself. By architecture, not by a
    probe, which can pass by luck. Unknown is True: math is right anywhere."""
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
                return False  # not kept: the probe can turn a kernel back on for another card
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


def linux_wide_heads_untrusted(device: Any = None) -> bool:
    """Linux ROCm whose fused kernels take a head wider than 256 on ``device`` (default: the current card) and compute
    it wrong. Never raises; opens no GPU context on a host without a gfx11 card."""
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


# Backend flags are process-wide: the first wide-head call in flight saves them and pins math, the last restores them,
# so an overlapping call (another thread) never sees the fused kernels back early nor saves the math-only state.
_HELD = [0, None]
_LOCK = threading.Lock()


def _math_on() -> None:
    from torch.nn.attention import SDPBackend, _cur_sdpa_kernel_backends, _sdpa_kernel
    with _LOCK:
        if _HELD[0] == 0:
            _HELD[1] = _cur_sdpa_kernel_backends()
        # Re-pinned on every entry: another thread's sdpa_kernel may have changed the flags since the first.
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
    # Device first; size(-1) for a nested query, since strided NestedTensor .shape raises.
    if getattr(getattr(query, "device", None), "type", None) != "cuda":
        return False
    if getattr(query, "is_nested", False):
        try:
            return int(query.size(-1)) > WIDEST_FUSED_HEAD_DIM
        except Exception:  # noqa: BLE001 -- a ragged head dim: no fixed width to judge
            return False
    shape = getattr(query, "shape", None) or ()
    return len(shape) > 0 and int(shape[-1]) > WIDEST_FUSED_HEAD_DIM


_ORIGINALS: dict = {}  # str token -> wrapped SDPA (a graph constant, unlike a function)


def _math_only(token: str, query: Any, key: Any, value: Any, *args: Any, **kwargs: Any) -> Any:
    """allow_in_graph: Dynamo can't enter the lock; restore run-time, not trace-time, backends. The card is judged in
    here too, so a compiled graph neither breaks nor guards on it."""
    if not _card_untrusted(getattr(query, "device", None)):
        return _ORIGINALS[token](query, key, value, *args, **kwargs)
    _math_on()
    try:
        return _ORIGINALS[token](query, key, value, *args, **kwargs)
    finally:
        _math_off()


def guard_sdpa(sdpa: Any) -> Any:
    """``sdpa`` with every call whose head is wider than 256 pinned to math on a card that computes it wrong."""
    if getattr(sdpa, _GUARD_ATTR, False):
        return sdpa
    try:
        import torch._dynamo
        torch._dynamo.allow_in_graph(_math_only)
    except Exception:  # noqa: BLE001 -- eager calls still take the math backend
        pass
    token = f"sdpa_{len(_ORIGINALS)}"  # a str: Dynamo may make an int symbolic
    _ORIGINALS[token] = sdpa

    @functools.wraps(sdpa)
    def guarded(query: Any, key: Any, value: Any, *args: Any, **kwargs: Any) -> Any:
        if _wide_cuda_head(query):
            return _math_only(token, query, key, value, *args, **kwargs)
        return sdpa(query, key, value, *args, **kwargs)

    setattr(guarded, _GUARD_ATTR, True)
    return guarded


def install_rocm_wide_head_sdpa_guard(log: Any = None) -> bool:
    """Wrap ``torch.nn.functional.scaled_dot_product_attention`` on Windows ROCm, and on Linux ROCm where a gfx11 card
    may be present (each call then asks its own card); idempotent; never raises.
    transformers' sdpa attention looks the function up per call, so models loaded later are covered."""
    try:
        from core._torchao_stub import _is_windows_rocm, torch_is_rocm

        windows = _is_windows_rocm()
        if not windows and not (
            sys.platform.startswith("linux") and torch_is_rocm() and _linux_may_have_gfx11()
        ):
            return False
        import torch.nn.functional as F

        F.scaled_dot_product_attention = guard_sdpa(F.scaled_dot_product_attention)
        if windows:  # Linux says so once a gfx11 card and this torch turn out to need it
            (log or logger).info(
                "Windows ROCm: attention heads wider than %d run on the SDPA math backend",
                WIDEST_FUSED_HEAD_DIM,
            )
        return True
    except Exception:  # noqa: BLE001 -- the stock kernels stay on rather than failing the worker
        logger.debug("ROCm wide-head SDPA guard not installed", exc_info = True)
        return False
