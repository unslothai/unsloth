# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""On CUDA/HIP UMA GPUs, read tensors into private CPU memory before moving them to the device."""

import os
import functools
import platform
import sys

import torch


__all__ = [
    "is_integrated_unified_memory_gpu",
    "patch_shared_memory_device_maps",
    "patch_unified_memory_safetensors_load",
]


def _is_rocm_torch(torch):
    # Inlined, not imported: tests load this file standalone.
    if getattr(torch.version, "hip", None):
        return True
    # Never str() a TorchVersion: Dynamo cannot trace it under fullgraph.
    version = getattr(torch, "__version__", None)
    if type(version) is not str:
        version = getattr(getattr(torch, "version", None), "__version__", None)
    if type(version) is not str:
        version = str(version or "")
    return "rocm" in version.lower()


@functools.lru_cache(maxsize = None)
def is_integrated_unified_memory_gpu():
    """True only when every visible CUDA/HIP device is integrated; UNSLOTH_FORCE_UMA=1 / =0 overrides."""
    _force = os.environ.get("UNSLOTH_FORCE_UMA")
    if _force == "1":
        return True
    if _force == "0":
        return False
    try:
        if not (hasattr(torch, "cuda") and torch.cuda.is_available()):
            return False
        count = torch.cuda.device_count()
        if count == 0:
            return False
        for index in range(count):
            props = torch.cuda.get_device_properties(index)
            if not getattr(props, "is_integrated", 0):
                return False
        return True
    except Exception:
        return False


def _driver_counts_cached_files():
    # WSL2: Windows sets the GPU's share of the RAM aside, and /proc/meminfo describes only the VM.
    return (
        sys.platform == "linux"
        and not _is_rocm_torch(torch)
        and is_integrated_unified_memory_gpu()
        and "microsoft" not in platform.release().lower()
    )


def cuda_mem_get_info(device = None):
    """torch.cuda.mem_get_info for what fits on the GPU."""
    free, total = torch.cuda.mem_get_info(device)
    return free_with_cached_files(free, total), total


def free_with_cached_files(free, total):
    """DGX Spark (Linux): the driver counts cached files as used memory, but an allocation takes them back."""
    if not _driver_counts_cached_files():
        return free
    available = None
    try:
        with open("/proc/meminfo", encoding = "utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    available = int(line.split()[1]) * 1024
                    break
        from ._async_checkpoint import _cgroup_headroom
        headroom = _cgroup_headroom()
    except Exception:
        return free
    if available is None:
        return free
    if headroom is not None:
        available = min(available, headroom)
    return max(int(free), min(available, int(total)))


def patch_shared_memory_device_maps():
    """Transformers splits a model by the driver's free memory and would put layers on the disk beside cached files."""
    try:
        import accelerate.utils as utils
        import accelerate.utils.modeling as modeling
        import transformers.integrations.accelerate as integration
        import transformers.modeling_utils as modeling_utils
    except Exception:
        return False

    def wrap(real):
        @functools.wraps(real)
        def get_max_memory(max_memory = None):
            budget = real(max_memory)
            if max_memory is None and _driver_counts_cached_files():
                for index in [key for key in budget if isinstance(key, int)]:
                    try:
                        free, total = torch.cuda.mem_get_info(index)
                        budget[index] += free_with_cached_files(free, total) - free
                    except Exception:
                        break
            return budget

        get_max_memory._unsloth_cached_files = True
        return get_max_memory

    wrapped = {}
    # Transformers 5 has its own function around accelerate's, older ones import it.
    for module in (utils, modeling, integration, modeling_utils):
        real = getattr(module, "get_max_memory", None)
        if real is not None and not getattr(real, "_unsloth_cached_files", False):
            module.get_max_memory = wrapped.get(id(real)) or wrap(real)
            wrapped[id(real)] = module.get_max_memory
    return True


def _is_cuda_target(device):
    if isinstance(device, bool):
        return False
    if isinstance(device, int):
        return True
    if isinstance(device, str):
        return device == "cuda" or device.startswith("cuda:")
    try:
        return isinstance(device, torch.device) and device.type == "cuda"
    except Exception:
        return False


def patch_unified_memory_safetensors_load():
    """The gate runs lazily in the wrapper: probing devices here would init CUDA during `import unsloth`."""
    if os.environ.get("UNSLOTH_DISABLE_UMA_CLONE_LOAD") == "1":
        return False
    try:
        from transformers import modeling_utils as _mu
    except Exception:
        return False
    real_safe_open = getattr(_mu, "safe_open", None)
    if real_safe_open is None:
        return False
    if getattr(real_safe_open, "_unsloth_uma_clone", False):
        return True

    def _clone_move(
        tensor,
        device,
        private = False,
    ):
        # A pread tensor already owns regular CPU memory; an mmap view is cloned to restore fast DMA.
        if private:
            return tensor.to(device, non_blocking = False)
        try:
            return tensor.clone().to(device, non_blocking = False)
        except (MemoryError, RuntimeError):
            return tensor.to(device, non_blocking = False)

    # None = not tried yet; False = this safetensors has no backend keyword (< 0.8.0)
    pread_ok = [None]

    def _open_cpu(args, kwargs):
        pread_off = (os.environ.get("UNSLOTH_SAFETENSORS_PREAD") or "").strip().lower() in (
            "0",
            "off",
            "false",
            "no",
        )
        # ROCm APUs keep the clone (pread not measured there); a caller's keep-mmap request is honoured
        if (
            pread_off
            or pread_ok[0] is False
            or _is_rocm_torch(torch)
            or kwargs.get("_unsloth_keep_mmap")
            or kwargs.get("backend") not in (None, "mmap")
        ):
            return real_safe_open(*args, **kwargs), kwargs.get("backend") == "pread"
        try:
            handle = real_safe_open(*args, **dict(kwargs, backend = "pread"))
        except TypeError as error:
            if "backend" not in str(error):
                raise
            pread_ok[0] = False
            return real_safe_open(*args, **kwargs), False
        pread_ok[0] = True
        return handle, True

    class _ClonedSlice:
        __slots__ = ("_real", "_device", "_private")

        def __init__(self, real, device, private):
            self._real = real
            self._device = device
            self._private = private

        def __getattr__(self, name):
            if name in ("_real", "_device", "_private"):
                raise AttributeError(name)
            return getattr(self._real, name)

        def __getitem__(self, key):
            return _clone_move(self._real[key], self._device, self._private)

    class _ClonedSafeOpen:
        __slots__ = ("_real", "_device", "_private")

        def __init__(self, args, kwargs):
            self._device = kwargs.get("device", args[2] if len(args) > 2 else "cpu")
            if len(args) > 2:
                args = args[:2] + ("cpu",) + tuple(args[3:])
            else:
                kwargs = dict(kwargs)
                kwargs["device"] = "cpu"
            self._real, self._private = _open_cpu(args, kwargs)

        def __enter__(self):
            self._real.__enter__()
            return self

        def __exit__(self, *exc):
            return self._real.__exit__(*exc)

        def __getattr__(self, name):
            if name in ("_real", "_device", "_private"):
                raise AttributeError(name)
            return getattr(self._real, name)

        def get_slice(self, name):
            return _ClonedSlice(self._real.get_slice(name), self._device, self._private)

        def get_tensor(self, name):
            return _clone_move(self._real.get_tensor(name), self._device, self._private)

    @functools.wraps(real_safe_open)
    def _uma_safe_open(*args, **kwargs):
        framework = kwargs.get("framework", args[1] if len(args) > 1 else None)
        device = kwargs.get("device", args[2] if len(args) > 2 else "cpu")
        # Device check first: non-CUDA loads must not trigger the CUDA-init gate.
        if (
            framework in ("pt", "pytorch")
            and _is_cuda_target(device)
            and is_integrated_unified_memory_gpu()
        ):
            return _ClonedSafeOpen(args, kwargs)
        return real_safe_open(*args, **kwargs)

    _uma_safe_open._unsloth_uma_clone = True
    _mu.safe_open = _uma_safe_open
    return True
