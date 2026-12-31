# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

# Cache key covers what Triton specializes on: dtypes, alignment, int classes, options, ROCm storage < 2 GiB.

import hashlib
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

try:
    from triton.tools.tensor_descriptor import TensorDescriptor
except Exception:  # Triton before 3.4
    TensorDescriptor = None

__all__ = [
    "launch",
    "launch_eager",
    "relaunch",
    "tma_descriptor",
    "tag_compile_cache",
    "sync_compile_cache_tag_to_workers",
]

_raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)
_HIP = is_rocm_torch(torch)
_INT32 = 1 << 31


def _launcher_known():
    # ROCm launchers of Triton 3.6+ take the arguments used here.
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
# Keeps kernels alive: _CACHE keys hold their id.
_KERNELS = {}
_knobs = getattr(triton, "knobs", None)


def _active(hook):
    # Triton 3.5+ always installs a HookChain, empty if no hook is registered.
    return hook is not None and getattr(hook, "calls", True) != []


def _hooks_set():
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
    """device_index must be current; args must match entry's dtypes, alignment, int classes; False: use launch()."""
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


def _args_key(args, n_tensors):
    """What Triton specializes on, one or two entries per argument. Runs at every launch, hence written without helpers."""
    key = []
    add = key.append
    for arg in args[:n_tensors]:
        if _HIP:
            add(_tensor_key(arg))
        else:
            add(arg.dtype)
            add(arg.data_ptr() & 15)
    for arg in args[n_tensors:]:
        kind = type(arg)
        if kind is int:
            add(arg & 15 if 1 < arg < _INT32 else _number_key(arg))
        elif isinstance(arg, torch.Tensor):
            add(_tensor_key(arg))
        elif kind is TensorDescriptor:
            add((arg.base.dtype, *arg.block_shape))
        else:
            add(kind)
    return tuple(key)


# (dtype, block shape) -> the fields of a TensorDescriptor that belong to no tensor; `base` would keep a tensor alive.
_DESCRIPTOR_FIELDS = {}


def tma_descriptor(tensor, shape, strides, block_shape):
    """A TensorDescriptor without its checks, which run once per dtype and block shape. The caller sees to 16 byte alignment
    of the base and of every pitch, and to a last stride of 1."""
    key = (tensor.dtype, block_shape)
    fields = _DESCRIPTOR_FIELDS.get(key)
    if not fields:
        desc = TensorDescriptor(tensor, shape, strides, list(block_shape))
        _DESCRIPTOR_FIELDS[key] = {
            name: value
            for name, value in getattr(desc, "__dict__", {}).items()
            if name not in ("base", "shape", "strides")
        }
        return desc
    desc = TensorDescriptor.__new__(TensorDescriptor)
    desc.__dict__.update(fields)
    desc.base = tensor
    desc.shape = shape
    desc.strides = strides
    return desc


def launch(kernel, grid, args, n_tensors, constexprs, device_index, **options):
    """device_index must be the current device; returns the entry relaunch() takes, or None (always on ROCm)."""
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
            tuple([args[i] for i in known[1]]) if known[1] else (),
            _args_key(args, n_tensors),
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
                _ENABLED = False
                _CACHE.clear()
        compiled = kernel[grid](*args, **constexprs, **options)
        if _ENABLED and hasattr(compiled, "packed_metadata"):
            names = kernel.arg_names[len(args) :]
            if len(names) == len(constexprs):
                compiled.run  # loads the module now, not in the fast path
                entry = _CACHE[key] = (compiled, tuple(constexprs[name] for name in names))
                return None if _HIP else entry
        return None
    kernel[grid](*args, **constexprs, **options)
    return None


def _zoo_torch_config():
    """Avoids importing unsloth_zoo: that patches transformers and takes seconds."""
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
    # is_compiling first: Dynamo must not read (and guard on) the mutable _ENABLED.
    if not torch.compiler.is_compiling() and _ENABLED and device.type == "cuda":
        if isinstance(kernel, triton.runtime.jit.JITFunction):
            launch(kernel, grid, args, n_tensors, constexprs, device.index, **options)
            return
    kernel[grid](*args, **constexprs, **options)


try:
    set_torch_config = _zoo_torch_config().set_torch_config
except Exception:

    def set_torch_config(
        config_module,
        name,
        value,
        force = False,
    ):
        setattr(config_module, name, value)
        return value


# Compile workers read the cache tag only from the env at start-up; _WORKER_TAG invalidates stale entries.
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
    """Inductor's cache key omits the Triton source: a warm cache would serve the old kernel."""
    config = getattr(torch.compiler, "config", None)
    if config is None or not hasattr(config, "cache_key_tag"):
        return
    with open(path, "rb") as file:
        tag = f"unsloth/{os.path.basename(path)}:{hashlib.sha256(file.read()).hexdigest()[:16]}"
    tags = [t for t in config.cache_key_tag.split(",") if t]
    new_tags = [t for t in (_WORKER_TAG, _version_tag(), tag) if t and t not in tags]
    if new_tags:
        # Every thread: a reentrant checkpoint recompiles on autograd's device thread.
        set_torch_config(config, "cache_key_tag", ",".join(tags + new_tags))
    sync_compile_cache_tag_to_workers()
