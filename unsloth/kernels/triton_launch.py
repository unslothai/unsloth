# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

# Low overhead eager launches: the first call per specialization goes through Triton, later ones
# launch the compiled kernel directly, skipping JITFunction's per-call argument binding. The key
# covers what Triton specializes on: dtypes, 16 byte alignment, ints == 1 / % 16 / > int32, options,
# and on ROCm whether a tensor's storage is below 2 GiB (its kernels then use 32 bit offsets).

import hashlib
import importlib
import os
import sys

import torch
import triton

try:
    from ..rocm_build import is_rocm_torch
except ImportError:
    import importlib.util as _importlib_util

    _spec = _importlib_util.spec_from_file_location(
        "_unsloth_rocm_build",
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "rocm_build.py"),
    )
    _rocm_build = _importlib_util.module_from_spec(_spec)
    _spec.loader.exec_module(_rocm_build)
    is_rocm_torch = _rocm_build.is_rocm_torch

__all__ = [
    "launch",
    "launch_eager",
    "relaunch",
    "tag_compile_cache",
    "sync_compile_cache_tag_to_workers",
]

# CPU-only torch builds have no CUDA stream binding.
_raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)
_HIP = is_rocm_torch(torch)
_INT32 = 1 << 31


def _launcher_known():
    # The ROCm launchers of Triton 3.6 and newer take the arguments used here.
    try:
        return tuple(int(part) for part in triton.__version__.split(".")[:2]) >= (3, 6)
    except Exception:
        return False


_ENABLED = (
    _raw_stream is not None
    and (not _HIP or _launcher_known())
    and os.environ.get("UNSLOTH_TRITON_FAST_LAUNCH", "1") != "0"
)
_CACHE = {}
# id(kernel) -> (kernel, positions of the constexprs among its args). The key holds the id (hashing a JITFunction runs
# Python code), so the kernel is kept alive here.
_KERNELS = {}
_knobs = getattr(triton, "knobs", None)


def _active(hook):
    # Triton 3.5+ always installs a HookChain, empty unless something registered a hook.
    return hook is not None and getattr(hook, "calls", True) != []


def _hooks_set():
    # Profilers (e.g. proton) hook Triton launches; those launches keep Triton's own path.
    if _knobs is not None:
        runtime = _knobs.runtime
        return _active(runtime.launch_enter_hook) or _active(runtime.launch_exit_hook)
    from triton.compiler import CompiledKernel
    return _active(getattr(CompiledKernel, "launch_enter_hook", None)) or _active(
        getattr(CompiledKernel, "launch_exit_hook", None)
    )


def _tensor_key(arg):
    if not _HIP:
        return arg.dtype, arg.data_ptr() & 15
    # Triton up to 3.9 compares the storage with 2**31 - 1, newer ones with 2**31 - 2.
    size = arg.untyped_storage().nbytes()
    return arg.dtype, arg.data_ptr() & 15, (size < _INT32 - 1) + (size < _INT32)


def relaunch(entry, grid, device_index, args):
    """Re-runs the cache entry from launch() on device_index (the current device); args must match
    its dtypes, 16 byte alignment and integer specialization; False means use launch() (always on ROCm,
    where the size of each tensor's storage has to be looked at too)."""
    if not _ENABLED or _HIP or _hooks_set():
        return False
    compiled, tail = entry
    compiled.run(
        grid[0],
        grid[1] if len(grid) > 1 else 1,
        grid[2] if len(grid) > 2 else 1,
        _raw_stream(device_index),
        compiled.function,
        compiled.packed_metadata,
        None,
        None,
        None,
        *args,
        *tail,
    )
    return True


def _number_key(arg):
    return (arg == 1, arg & 15, arg < (1 << 31)) if type(arg) is int else type(arg)


def launch(kernel, grid, args, n_tensors, constexprs, device_index, **options):
    """kernel[grid](*args, **constexprs, **options) on the current stream of device_index, which
    must be the current device. args are the arguments in signature order up to the trailing
    constexprs: n_tensors tensors, then numbers and tensors in any order. Returns the cache entry relaunch() takes, or
    None (always on ROCm, so callers keep no plan, and no tensors with it, that relaunch() would refuse)."""
    global _ENABLED
    if _ENABLED and not _hooks_set():
        known = _KERNELS.get(id(kernel))
        if known is None:
            baked = [i for i in getattr(kernel, "constexprs", ()) if i < len(args)]
            known = _KERNELS[id(kernel)] = (kernel, baked)
        key = (
            id(kernel),
            device_index,
            tuple(constexprs.values()),
            tuple(options.values()),
            tuple([args[i] for i in known[1]]),
            tuple(map(_tensor_key, args[:n_tensors])),
            tuple(
                [
                    _tensor_key(arg) if isinstance(arg, torch.Tensor) else _number_key(arg)
                    for arg in args[n_tensors:]
                ]
            ),
        )
        entry = _CACHE.get(key)
        if entry is not None:
            compiled, tail = entry
            try:
                compiled.run(
                    grid[0],
                    grid[1] if len(grid) > 1 else 1,
                    grid[2] if len(grid) > 2 else 1,
                    _raw_stream(device_index),
                    compiled.function,
                    compiled.packed_metadata,
                    None,
                    None,
                    None,
                    *args,
                    *tail,
                )
                return None if _HIP else entry
            except Exception:
                # A Triton build whose launcher takes other arguments: use its own path from now.
                _ENABLED = False
                _CACHE.clear()
        compiled = kernel[grid](*args, **constexprs, **options)
        if _ENABLED and hasattr(compiled, "packed_metadata"):
            names = kernel.arg_names[len(args) :]
            if len(names) == len(constexprs):
                compiled.run  # loads the module now, so the fast path never does
                entry = _CACHE[key] = (compiled, tuple(constexprs[name] for name in names))
                return None if _HIP else entry
        return None
    kernel[grid](*args, **constexprs, **options)
    return None


def _zoo_torch_config():
    """unsloth_zoo/torch_config.py. Studio's image processes read only that file: importing unsloth_zoo patches
    transformers and takes seconds."""
    import importlib.util

    if "unsloth_zoo" in sys.modules:
        return importlib.import_module("unsloth_zoo.torch_config")
    folder = os.path.dirname(importlib.util.find_spec("unsloth_zoo").origin)
    spec = importlib.util.spec_from_file_location(
        "_unsloth_zoo_torch_config", os.path.join(folder, "torch_config.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def launch_eager(kernel, grid, args, n_tensors, constexprs, device, **options):
    """launch() for a plain call on a GPU, kernel[grid] while compiling and everywhere else."""
    # is_compiling first: Dynamo must not read (and guard on) the mutable _ENABLED.
    if not torch.compiler.is_compiling() and _ENABLED and device.type == "cuda":
        if isinstance(kernel, triton.runtime.jit.JITFunction):
            launch(kernel, grid, args, n_tensors, constexprs, device.index, **options)
            return
    kernel[grid](*args, **constexprs, **options)


try:
    set_torch_config = _zoo_torch_config().set_torch_config
except Exception:  # older unsloth_zoo: current thread only

    def set_torch_config(
        config_module,
        name,
        value,
        force = False,
    ):
        setattr(config_module, name, value)
        return value


# Compile workers read the tag only from the env at start-up, so without it they key autotune
# results under the empty tag and warm runs re-benchmark. _WORKER_TAG invalidates stale entries.
_WORKER_TAG = "unsloth/autotune-tag-v2"
_TAG_ENV = "TORCH_COMPILE_CACHE_KEY_TAG"


def _version_tag():
    # An upgrade must miss the AOT autograd cache even if no tagged kernel file changed.
    try:
        from .._version import __version__
    except Exception:
        return None
    return f"unsloth/version:{__version__}"


def sync_compile_cache_tag_to_workers():
    config = getattr(torch.compiler, "config", None)
    if config is None or not hasattr(config, "cache_key_tag"):
        return None
    try:
        tag = config.cache_key_tag
        if tag:
            os.environ[_TAG_ENV] = tag
        return tag
    except Exception:
        return None


def tag_compile_cache(path):
    """Add a hash of a kernel file to torch.compile's cache key. Inductor's FX graph cache keys a
    torch.library.triton_op call without the Triton source behind it, so after an Unsloth upgrade
    a warm cache would keep serving the previous kernel."""
    config = getattr(torch.compiler, "config", None)
    if config is None or not hasattr(config, "cache_key_tag"):
        return
    with open(path, "rb") as file:
        tag = f"unsloth/{os.path.basename(path)}:{hashlib.sha256(file.read()).hexdigest()[:16]}"
    tags = [t for t in config.cache_key_tag.split(",") if t]
    new_tags = [t for t in (_WORKER_TAG, _version_tag(), tag) if t and t not in tags]
    if new_tags:
        # Every thread: a reentrant checkpoint recompiles its grad graph on autograd's device thread.
        set_torch_config(config, "cache_key_tag", ",".join(tags + new_tags))
    sync_compile_cache_tag_to_workers()
