# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import os
import sys

__all__ = [
    "apply_nccl_default_env",
    "apply_ulysses_graph_register_env",
    "init_default_process_group",
]

# NCCL reads this when a communicator is created, so set it before init_process_group.
_NCCL_DEFAULT_ENV = (("NCCL_COMM_SPLIT_SHARE_RESOURCES", "1"),)


def apply_nccl_default_env(environ = None):
    """No-op once the default process group exists: NCCL already read its configuration."""
    environ = os.environ if environ is None else environ
    dist = sys.modules.get("torch.distributed")
    try:
        if dist is not None and dist.is_available() and dist.is_initialized():
            return []
    except Exception:
        return []
    changed = []
    for name, value in _NCCL_DEFAULT_ENV:
        if name not in environ:
            environ[name] = value
            changed.append(name)
    return changed


# NCCL before 2.32.3 can corrupt all-to-alls that CUDA graphs capture in a compiled decoder block.
_GRAPH_REGISTER = "NCCL_GRAPH_REGISTER"
_GRAPH_REGISTER_FIXED = (2, 32, 3)


def _ulysses_requested(environ):
    try:
        cp = int(str(environ.get("UNSLOTH_CP_SIZE", "1") or "1").strip())
    except ValueError:
        return False
    backend = str(environ.get("UNSLOTH_CP_BACKEND", "") or "auto").strip().lower()
    return cp > 1 and backend in ("auto", "ulysses")


def _nccl_version():
    try:
        import torch
        import torch.distributed as dist

        if not (dist.is_available() and dist.is_nccl_available()):
            return None
        version = torch.cuda.nccl.version()
    except Exception:
        return None
    if isinstance(version, int):  # very old torch: 2.18.3 -> 21803
        version = (version // 10000, version // 100 % 100, version % 100)
    try:
        return tuple(int(x) for x in version[:3])
    except Exception:
        return None


def apply_ulysses_graph_register_env(
    environ = None,
    nccl_version = None,
    ulysses = None,
):
    """Turns off graph registration for Ulysses context parallelism on NCCL < 2.32.3; a user value wins."""
    environ = os.environ if environ is None else environ
    if _GRAPH_REGISTER in environ:
        return False
    if not (_ulysses_requested(environ) if ulysses is None else ulysses):
        return False
    version = _nccl_version() if nccl_version is None else nccl_version
    if version is None or tuple(version) >= _GRAPH_REGISTER_FIXED:
        return False
    environ[_GRAPH_REGISTER] = "0"
    return True


# torch 2.8 to 2.14 split sub-groups from the default group only when it is bound to a device.
_DEVICE_ID_TORCH = ((2, 8), (2, 15))


def _bind_device_id(torch):
    if os.environ.get("UNSLOTH_PG_DEVICE_ID", "1").strip().lower() in ("0", "false", "no", "off"):
        return False
    try:
        version = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
    except ValueError:
        return False
    return _DEVICE_ID_TORCH[0] <= version < _DEVICE_ID_TORCH[1]


def init_default_process_group(
    backend,
    device = None,
    **kwargs,
):
    import torch
    import torch.distributed as dist

    if backend is not None and "nccl" in str(backend):
        apply_ulysses_graph_register_env()
    if backend == "nccl" and "device_id" not in kwargs and _bind_device_id(torch):
        if device is None:
            try:
                device = torch.device("cuda", torch.cuda.current_device())
            except Exception:  # no usable CUDA device: leave the group unbound
                device = None
        if device is not None and device.type == "cuda":
            kwargs["device_id"] = device
    dist.init_process_group(backend = backend, **kwargs)
