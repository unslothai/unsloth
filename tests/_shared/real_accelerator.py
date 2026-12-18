# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Ask whether a real accelerator exists, answered before any test spoofs torch.cuda.is_available()."""

from __future__ import annotations

import os

HIDDEN_ACCELERATORS = {
    "CUDA_VISIBLE_DEVICES": "",
    "ZE_AFFINITY_MASK": "-1",
}

_REAL_ACCELERATOR: bool | None = None
_REAL_CUDA: bool | None = None
_REAL_XPU: bool | None = None


def _ask(probe) -> bool:
    try:
        return bool(probe())
    except Exception:
        # torch.xpu without XPU support and torch.accelerator on torch < 2.6 raise here.
        return False


def _record() -> None:
    """Fill both caches in one pass, so the pre-spoof call primes CUDA and accelerator answers together."""
    global _REAL_ACCELERATOR, _REAL_CUDA, _REAL_XPU
    try:
        import torch
    except Exception:
        _REAL_ACCELERATOR, _REAL_CUDA, _REAL_XPU = False, False, False
        return
    _REAL_CUDA = _ask(lambda: hasattr(torch, "cuda") and torch.cuda.is_available())
    _REAL_XPU = _ask(lambda: hasattr(torch, "xpu") and torch.xpu.is_available())
    _REAL_ACCELERATOR = (
        _REAL_CUDA
        or _REAL_XPU
        or _ask(lambda: hasattr(torch, "accelerator") and torch.accelerator.is_available())
    )


def has_real_accelerator() -> bool:
    """Whether a real accelerator exists; cached on first call, which conftest makes before any spoof."""
    if _REAL_ACCELERATOR is None:
        _record()
    return _REAL_ACCELERATOR


def has_real_cuda() -> bool:
    """True only for real CUDA; has_real_accelerator() is also true on XPU or NPU hosts without CUDA."""
    if _REAL_CUDA is None:
        _record()
    return _REAL_CUDA


def hide_accelerators(env = None):
    env = os.environ if env is None else env
    env.update(HIDDEN_ACCELERATORS)
    return env


def has_real_xpu() -> bool:
    """True only for a real Intel XPU."""
    if _REAL_XPU is None:
        _record()
    return _REAL_XPU


# Device types Unsloth's GPU paths run on, as unsloth/device_type.py get_device_type() names them
# (ROCm reports "cuda"); test_real_accelerator_helpers keeps the two in step.
UNSLOTH_DEVICE_TYPES = ("cuda", "xpu", "npu")

_REAL_TYPE: str | None = None


def real_accelerator_type() -> str:
    """The real accelerator's torch device type ("cuda" on NVIDIA and ROCm, "xpu", "npu", "mps",
    ...), or "cpu". Read from torch.accelerator, which the CUDA spoof leaves alone."""
    global _REAL_TYPE
    if _REAL_TYPE is None:
        _REAL_TYPE = "cpu"
        if has_real_accelerator():
            import torch
            try:
                current = torch.accelerator.current_accelerator()
            except Exception:  # torch built without accelerator support
                current = None
            _REAL_TYPE = "cuda" if has_real_cuda() else (current.type if current else "cpu")
    return _REAL_TYPE


def has_real_unsloth_accelerator() -> bool:
    """A real accelerator that Unsloth's GPU paths (Triton kernels, device placement) support."""
    return real_accelerator_type() in UNSLOTH_DEVICE_TYPES


def unsloth_device_type() -> str:
    """Where tests put device tensors: the real accelerator if Unsloth supports it, else "cpu"."""
    return real_accelerator_type() if has_real_unsloth_accelerator() else "cpu"


def has_real_nvidia() -> bool:
    """A real NVIDIA GPU. ROCm also answers to torch.cuda but has no PTX, sm_XX tables or TMA."""
    import torch
    return has_real_cuda() and getattr(torch.version, "hip", None) is None


def has_real_rocm() -> bool:
    """A real AMD GPU through ROCm: the torch.cuda API and "cuda" device type, HIP underneath."""
    return has_real_cuda() and not has_real_nvidia()


def has_native_bf16() -> bool:
    """bf16 in hardware on the Unsloth accelerator: on the torch.cuda family sm_80+ (ROCm reports
    its gfx major), elsewhere what the device module says."""
    if not has_real_unsloth_accelerator():
        return False
    import torch

    if has_real_cuda():
        return torch.cuda.get_device_capability()[0] >= 8
    probe = getattr(device_module(), "is_bf16_supported", None)
    return bool(probe()) if probe is not None else True


def has_fp8_e4m3() -> bool:
    """float8_e4m3fn on the Unsloth accelerator: NVIDIA sm_89+ on the torch.cuda family (not ROCm), elsewhere a
    round trip through the dtype on the device."""
    if not has_real_unsloth_accelerator():
        return False
    import torch

    if has_real_cuda():
        return torch.version.hip is None and torch.cuda.get_device_capability() >= (8, 9)
    try:
        x = torch.tensor([1.5, -2.0], device = unsloth_device_type())
        return bool(torch.equal(x.to(torch.float8_e4m3fn).float(), x))
    except Exception:
        return False


def device_module():
    """The torch module for unsloth_device_type() (torch.cuda, torch.xpu, torch.npu, ...)."""
    import torch

    device_type = unsloth_device_type()
    if device_type == "cpu":
        raise RuntimeError("no accelerator that Unsloth supports")
    return getattr(torch, device_type)


# torch.accelerator names that torch.cuda / torch.xpu / torch.npu spell differently.
_DEVICE_MODULE_NAMES = {
    "current_device_index": "current_device",
    "set_device_index": "set_device",
    "device_index": "device",
    "get_memory_info": "mem_get_info",
}


class _Accelerator:
    """torch.accelerator on every torch Unsloth supports. A name resolves to torch.accelerator when
    this torch has it (2.6 or later; the memory calls arrived later), else to device_module()."""

    def __getattr__(self, name):
        import torch

        found = getattr(getattr(torch, "accelerator", None), name, None)
        if found is not None:
            return found
        return getattr(device_module(), _DEVICE_MODULE_NAMES.get(name, name))


# Tests write accel.synchronize(), accel.memory_allocated(), accel.device_index(1), ...
accel = _Accelerator()


def device_graph():
    """A capturable graph for the device (torch.cuda.CUDAGraph, torch.xpu.XPUGraph, ...), or None
    when its torch build has no graph capture."""
    module = device_module()
    graph = getattr(module, f"{unsloth_device_type().upper()}Graph", None)
    return graph() if graph is not None and hasattr(module, "graph") else None


def device_collective_backend() -> str | None:
    """The torch.distributed backend for the device (NCCL on CUDA / ROCm, XCCL on XPU, HCCL on NPU),
    or None when this torch build does not have one."""
    import torch.distributed as dist
    try:
        backend = dist.get_default_backend_for_device(unsloth_device_type())
        return backend if dist.is_backend_available(backend) else None
    except Exception:
        return None
