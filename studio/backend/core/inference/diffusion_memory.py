# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Measured-budget memory policy for the local diffusion backend.

From the resolved device target, a free-memory snapshot and a coarse model footprint estimate, this
picks a CPU-offload policy and VAE slice/tile settings, then applies them to a built diffusers
pipeline. A model that will not fit resident is kept running by streaming weights through the GPU
one module at a time, which is lossless (offload / VAE slicing change placement and decode chunking,
not numerics).

The choice is coarse (sizes the model, not every activation), so ``auto`` is best-effort and the
explicit ``fast`` / ``balanced`` / ``low_vram`` modes are a hard override. torch / psutil imported
lazily.
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import math
import os
import sys
import threading
import weakref
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterable, Iterator, Optional
from . import card_room_ahead
from .host_pinning import consume_cuda_error, host_pinning_allowed
from .diffusion_te_embed_host import merge_tied_token_tables
from .rocm_bf16 import is_rocm_torch


MEMORY_MODE_AUTO = "auto"
MEMORY_MODE_FAST = "fast"
MEMORY_MODE_BALANCED = "balanced"
MEMORY_MODE_LOW_VRAM = "low_vram"
MEMORY_MODES = (
    MEMORY_MODE_AUTO,
    MEMORY_MODE_FAST,
    MEMORY_MODE_BALANCED,
    MEMORY_MODE_LOW_VRAM,
)

# Offload tiers; sequential is broken for GGUF via diffusers 0.39, kept as an escape hatch.
OFFLOAD_NONE = "none"
OFFLOAD_MODEL = "model"
OFFLOAD_GROUP = "group"
OFFLOAD_STREAMING = "streaming"
OFFLOAD_SEQUENTIAL = "sequential"

# Transformer blocks resident per group under group offloading: fewer = lower VRAM, more host-to-device traffic.
DEFAULT_GROUP_BLOCKS = 1

DEFAULT_IMAGE_WIDTH = 1024
DEFAULT_IMAGE_HEIGHT = 1024
# flat allowance for fixed pipeline costs (scheduler, embeddings, CUDA context, fragmentation)
DEFAULT_BASE_OVERHEAD_MIB = 2048
# Reserve kind for an mps reading bounded by Metal's recommended working set (see snapshot_device_memory).
METAL_WORKING_SET = "metal_working_set"


_host_memory_reclaim_warning_logged = False
_host_memory_reclaim_unsupported_logged = False

# Optional (no _ctypes); a module attribute because the reclaimer tests monkeypatch it.
try:
    import ctypes
except Exception:  # noqa: BLE001
    ctypes = None  # type: ignore[assignment]


@functools.lru_cache(maxsize = 1)
def _resolve_host_memory_reclaimer() -> Optional[Callable[[], None]]:
    """Resolve this process allocator's native pressure API once, if the OS exposes one."""
    if ctypes is None:
        return None
    try:
        if sys.platform.startswith("linux"):
            allocator = ctypes.CDLL(None)
            pressure = allocator.malloc_trim
            pressure.argtypes = [ctypes.c_size_t]
            pressure.restype = ctypes.c_int

            def reclaim() -> None:
                pressure(0)

        elif sys.platform == "darwin":
            allocator = ctypes.CDLL(None)
            pressure = allocator.malloc_zone_pressure_relief
            pressure.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            pressure.restype = ctypes.c_size_t

            def reclaim() -> None:
                pressure(None, 0)

        elif sys.platform == "win32":
            pressure = None
            for library_name in ("ucrtbase.dll", "msvcrt.dll"):
                try:
                    allocator = ctypes.CDLL(library_name)
                    pressure = allocator._heapmin
                    break
                except Exception:
                    continue
            if pressure is None:
                return None
            pressure.argtypes = []
            pressure.restype = ctypes.c_int

            def reclaim() -> None:
                if pressure() == -1:
                    raise OSError("_heapmin failed")

        else:
            return None
    except Exception:
        return None
    return reclaim


OFFLOAD_KEEP_CPU_ENV = "UNSLOTH_DIFFUSION_OFFLOAD_KEEP_CPU"
_KEEP_ATTR = "_unsloth_offload_keep_cpu"
_EVICTS_ATTR = "_unsloth_offload_evicts"
# diffusion_vae_upcast.DTYPE_ONLY_TO_ATTR
_DTYPE_ONLY_TO_ATTR = "_unsloth_dtype_only_to"


def keep_cpu_weights_on_offload(pipe: Any, logger: Any = None) -> int:
    """Offload by re-pointing unmodified weights at their host tensors; enable_model_cpu_offload is wrapped since diffusers rebuilds hooks."""
    if (os.environ.get(OFFLOAD_KEEP_CPU_ENV) or "").strip().lower() in ("0", "off", "false", "no"):
        return 0
    try:
        from accelerate.hooks import CpuOffload
    except Exception:  # noqa: BLE001 - no accelerate, no offload hooks to wrap
        return 0
    enable = getattr(pipe, "enable_model_cpu_offload", None)
    if callable(enable) and not getattr(enable, _KEEP_ATTR, False):

        def _enable(*args: Any, **kwargs: Any) -> Any:
            # The re-enable after every call starts with pipe.to("cpu"), which would copy back the module run last.
            _offload_through_kept_hooks(pipe, CpuOffload, logger)
            with _keep_device_cache(pipe):
                out = enable(*args, **kwargs)
            _wrap_cpu_offload_hooks(pipe, CpuOffload, logger)
            return out

        setattr(_enable, _KEEP_ATTR, True)
        try:
            pipe.enable_model_cpu_offload = _enable
        except Exception:  # noqa: BLE001 - a pipeline refusing the attribute keeps the stock hooks
            return 0
    return _wrap_cpu_offload_hooks(pipe, CpuOffload, logger)


def offload_after_failed_render(
    pipe: Any,
    offload_policy: Any,
    logger: Any = None,
) -> None:
    """An exception skips the end-of-call offload, leaving the last module on the card for the next render."""
    free = getattr(pipe, "maybe_free_model_hooks", None)
    if offload_policy != OFFLOAD_MODEL or not callable(free):
        return
    try:
        free()
    except Exception as exc:  # noqa: BLE001 - the render's own error is the one to report
        if logger is not None:
            logger.warning("diffusion.memory: offloading after a failed render failed (%s)", exc)


def _offload_through_kept_hooks(
    pipe: Any,
    hook_cls: type,
    logger: Any = None,
) -> None:
    components = getattr(pipe, "components", None) or {}
    for module in components.values():
        hook = getattr(module, "_hf_hook", None)
        if not isinstance(hook, hook_cls) or not getattr(hook, _KEEP_ATTR, False):
            continue
        try:
            onloaded = [*module.parameters(), *(b for _, b in _named_buffers(module))]
            if any(t.device.type != "cpu" for t in onloaded):
                hook.init_hook(module)
        except Exception as exc:  # noqa: BLE001 - the stock re-enable still moves it
            if logger is not None:
                logger.debug(
                    "diffusion.memory: kept offload of %s before re-enable failed: %s",
                    type(module).__name__,
                    exc,
                )


def _gguf_parameter_class() -> Optional[type]:
    module = sys.modules.get("diffusers.quantizers.gguf.utils")
    return getattr(module, "GGUFParameter", None) if module is not None else None


def _wrapper_inner(t: Any) -> Optional[list]:
    """``[(attr, tensor), ...]`` of a traceable wrapper subclass (torchao int8 / fp8 weights) whose inner tensors are
    all plain tensors, else None."""
    import torch

    flatten = getattr(type(t), "__tensor_flatten__", None)
    if flatten is None or type(t) in (torch.Tensor, torch.nn.Parameter):
        return None
    try:
        from torch.utils._python_dispatch import is_traceable_wrapper_subclass

        if not is_traceable_wrapper_subclass(t):
            return None
        names, _ctx = t.__tensor_flatten__()
        inner = [(name, getattr(t, name)) for name in names]
    except Exception:  # noqa: BLE001
        return None
    if not inner or any(type(x) is not torch.Tensor for _, x in inner):
        return None
    return inner


def _tensor_ptr(t: Any) -> Any:
    """Storage address of ``t``; for a wrapper subclass, the tuple of its inner tensors' addresses."""
    inner = _wrapper_inner(t)
    if inner is not None:
        return tuple(int(x.data_ptr()) for _, x in inner)
    return t.data_ptr()


def _repoint(param: Any, kept: Any) -> None:
    """Point ``param`` at its kept host tensor without a copy. A wrapper subclass cannot change device through
    ``.data``; it swaps with a parameter over the kept tensors, as ``Module.to`` moves it."""
    if _wrapper_inner(kept) is None:
        param.data = kept
        return
    import torch

    torch.utils.swap_tensors(param, torch.nn.Parameter(kept, requires_grad = param.requires_grad))


def _keepable(param: Any) -> bool:
    import torch

    data = param.data
    if type(data) is torch.Tensor:
        return True
    # torchao weights (int8 / fp8): a wrapper of plain tensors; kept and re-pointed like a dense weight.
    if _wrapper_inner(data) is not None and type(data) is type(param):
        return True
    # GGUF weights are packed bytes; the quant type lives on the Parameter, which the swap never replaces.
    gguf = _gguf_parameter_class()
    return gguf is not None and type(param) is gguf and type(data) is gguf


def _wrap_cpu_offload_hooks(
    pipe: Any,
    hook_cls: type,
    logger: Any = None,
) -> int:
    wrapped = 0
    components = getattr(pipe, "components", None) or {}
    for module in components.values():
        hook = getattr(module, "_hf_hook", None)
        if not isinstance(hook, hook_cls) or getattr(hook, _KEEP_ATTR, False):
            continue
        try:
            _wrap_cpu_offload_hook(hook, module, logger)
            module.__dict__[_KEEP_ATTR]["exact_pin"] = bool(
                getattr(pipe, _FAST_PIN_REQUEST_ATTR, False)
            )
            module.__dict__[_KEEP_ATTR]["exact_pin_device"] = getattr(
                hook, "execution_device", None
            )
            wrapped += 1
        except Exception as exc:  # noqa: BLE001 - that module keeps the stock copy
            if logger is not None:
                logger.debug(
                    "diffusion.memory: keep-cpu offload not applied to %s: %s",
                    type(module).__name__,
                    exc,
                )
    vae = components.get("vae")
    vae_hook = getattr(vae, "_hf_hook", None)
    if getattr(vae_hook, _KEEP_ATTR, False):
        # The stock hook offloads the denoiser only: an edit's encode ran beside the text encoder, which leaves before
        # the denoise anyway.
        others = [
            h
            for h in getattr(pipe, "_all_hooks", None) or ()
            if h.model is not vae and h is not vae_hook.prev_module_hook
        ]
        setattr(vae_hook, _EVICTS_ATTR, others)
    return wrapped


OFFLOAD_PIN_ENV = "UNSLOTH_DIFFUSION_OFFLOAD_PIN"
# The host allocator rounds every block up to a power of two, so weights share chunks instead of one pin each.
_PIN_CHUNK_BYTES = 1 << 30
_PIN_ALIGN = 256
_PIN_RESERVE_MIN_BYTES = 4 << 30
_PIN_RESERVE_FRACTION = 0.15


def _pin_mode() -> str:
    raw = (os.environ.get(OFFLOAD_PIN_ENV) or "").strip().lower()
    if raw in ("0", "off", "false", "no"):
        return "off"
    if raw in ("1", "on", "true", "yes", "force"):
        return "on"
    return "auto"


def _pow2_ceil(n: int) -> int:
    return 1 << max(0, int(n) - 1).bit_length()


def release_pinned_host_memory() -> None:
    _host_empty_cache()


def _host_empty_cache() -> None:
    try:
        import torch
        empty = getattr(torch._C, "_host_emptyCache", None)
        if callable(empty) and torch.cuda.is_available():
            empty()
    except Exception:  # noqa: BLE001
        pass


def _pinnable_layout(data: Any) -> bool:
    if data.is_contiguous():
        return True
    import torch

    fmt = {4: torch.channels_last, 5: torch.channels_last_3d}.get(data.dim())
    return fmt is not None and data.is_contiguous(memory_format = fmt)


def _pin_host_weights(
    module: Any,
    host: dict,
    logger: Any = None,
    buffer_host: Optional[dict] = None,
    layout: Optional[list] = None,
    exact: bool = False,
    device: Any = None,
    stop: Optional[Callable[[], bool]] = None,
) -> int:
    """Pack kept host weights and buffers into page-locked chunks; returns bytes pinned. Each copy keeps its source strides.
    ``stop``: asked between copies; True ends the pin early (an unload while it runs in the background).
    ``layout`` (if given) receives ``(chunk, [(name, start, view), ...])`` per chunk for ``_upload_pinned_chunks``.
    ``exact`` (video loads, see ``_exact_pin_supported``) sizes each chunk to its bytes instead of a power of two."""
    import torch

    mode = _pin_mode()
    if mode == "off" or not torch.cuda.is_available() or not host_pinning_allowed(device):
        return 0
    # (name, owner tensor, inner attribute or None, the tensor to pin)
    params: list = []
    for name, p in module.named_parameters():
        if host.get(name) is None or p.device.type != "cpu" or not _keepable(p):
            continue
        inner = _wrapper_inner(p.data)
        if inner is None:
            if _pinnable_layout(p.data) and not p.data.is_pinned():
                params.append((name, p, None, p.data))
            continue
        for attr, t in inner:
            if t.device.type == "cpu" and _pinnable_layout(t) and not t.is_pinned():
                params.append((name, p, attr, t))
    # Sources live only in params, which _fill_exact_chunks clears per chunk; another list would hold them all.
    params.extend(
        ("\0" + name, b, None, b)
        for name, b in _named_buffers(module)
        if (buffer_host or {}).get(name) is b
        and b.device.type == "cpu"
        and _keepable_buffer(b)
        and b.is_contiguous()
        and not b.is_pinned()
    )
    sizes = [-(-t.nbytes // _PIN_ALIGN) * _PIN_ALIGN for _, _, _, t in params]
    if not sizes or sum(sizes) == 0:
        return 0
    # Lay out chunks first so the RAM gate counts chunk tails and last-chunk rounding, not just weight bytes.
    chunk = max(_PIN_CHUNK_BYTES, _pow2_ceil(max(sizes)))
    chunks: list = []
    slots: list = []
    off, left = 0, sum(sizes)
    for size in sizes:
        if not chunks or off + size > chunks[-1]:
            chunks.append(chunk if left >= chunk else _pow2_ceil(left))
            off = 0
        slots.append((len(chunks) - 1, off))
        off += size
        left -= size
    exact = exact and _exact_pin_supported(device)
    if exact:
        # The same slots, so the device copies are unchanged; only the host side loses the rounding.
        used = [0] * len(chunks)
        for size, (index, start) in zip(sizes, slots):
            used[index] = max(used[index], start + size)
        chunks = [-(-n // _EXACT_PIN_PAGE) * _EXACT_PIN_PAGE for n in used]
    need = sum(chunks)
    if mode == "auto":
        # Pinned pages are charged to an enforcing cgroup: size from the cgroup-capped readings.
        available_mib = _available_system_memory_mib()
        total_mib = _host_ram_capacity_mib()
        if available_mib is None or total_mib is None:
            return 0  # no way to size it, so do not lock memory
        available, total = int(available_mib) << 20, int(total_mib) << 20
        reserve = max(_PIN_RESERVE_MIN_BYTES, int(total * _PIN_RESERVE_FRACTION))
        if available - need < reserve:
            if logger is not None:
                logger.info(
                    "diffusion.memory: not pinning %s (%.1f GiB): %.1f GiB of host RAM available",
                    type(module).__name__,
                    need / 2**30,
                    available / 2**30,
                )
            return 0
    if exact:
        try:
            return _pin_host_weights_exact(
                module, host, logger, buffer_host, layout, params, slots, chunks, device, stop
            )
        except Exception as exc:  # noqa: BLE001 - registration refused before any weight moved: the pinned allocator
            if logger is not None:
                logger.info(
                    "diffusion.memory: exact pin of %s failed (%s); using the pinned allocator",
                    type(module).__name__,
                    exc,
                )
            return _pin_host_weights(
                module,
                host,
                logger,
                buffer_host = buffer_host,
                layout = layout,
                device = device,
                stop = stop,
            )
    bufs: list = []
    placed: list = []
    try:
        for (name, p, attr, src), (index, start) in zip(params, slots):
            if stop is not None and stop():
                raise RuntimeError("stopped")
            if index == len(bufs):
                bufs.append(torch.empty(chunks[index], dtype = torch.uint8, pin_memory = True))
            view = bufs[index][start : start + src.nbytes].view(src.dtype)
            view = (
                view.view(src.shape)
                if src.is_contiguous()
                else view.as_strided(src.shape, src.stride())
            )
            view.copy_(src)
            placed.append((name, p, attr, view, index, start))
    except Exception as exc:  # noqa: BLE001 - e.g. a WSL pinned-memory cap: keep the pageable weights
        bufs.clear()
        placed.clear()
        view = None
        _host_empty_cache()
        if logger is not None:
            logger.info(
                "diffusion.memory: pinning %s failed (%s); weights stay pageable",
                type(module).__name__,
                exc,
            )
        return 0
    members: list = [[] for _ in bufs]
    wrapped: dict = {}
    for name, p, attr, view, index, start in placed:
        # A torchao wrapper weight gets one entry per inner tensor, under the weight's name.
        members[index].append((name, start, view))
        if name.startswith("\0"):
            name = name[1:]
            _set_buffer(module, name, view)
            buffer_host[name] = view
            continue
        if attr is not None:
            setattr(p, attr, view)
            wrapped[name] = p
            continue
        p.data = view
        host[name] = view
    for name, p in wrapped.items():
        host[name] = p.data  # the kept host weight now reads the pinned inner tensors
    if layout is not None:
        layout[:] = [(buf, entries) for buf, entries in zip(bufs, members) if entries]
    return need


# Video loads only. "0" restores the power-of-two pinned chunks of the whole-module offload tier.
EXACT_PIN_ENV = "UNSLOTH_VIDEO_EXACT_PIN"
_EXACT_PIN_PAGE = 4096


def _exact_pin_supported(device: Any = None) -> bool:
    if (os.environ.get(EXACT_PIN_ENV) or "").strip().lower() in ("0", "off", "false", "no"):
        return False
    return _fast_pin_supported(device)


def _pin_host_weights_exact(
    module: Any,
    host: dict,
    logger: Any,
    buffer_host: Optional[dict],
    layout: Optional[list],
    params: list,
    slots: list,
    chunks: list,
    device: Any = None,
    stop: Optional[Callable[[], bool]] = None,
) -> int:
    """``_pin_host_weights`` into page-granular registered chunks (torch's allocator rounds up to a power of two).
    Weights move per chunk so the module is never held twice; a refusal after the first chunk keeps the moved
    weights pinned and leaves the rest pageable (a first-chunk refusal raises)."""
    import torch

    target = torch.device(device) if device is not None else None
    scope = (
        torch.cuda.device(target)
        if target is not None and target.type == "cuda" and target.index is not None
        else contextlib.nullcontext()
    )
    from .pinned_file_read import pinned_file_reader

    reader = pinned_file_reader(src for _name, _p, _attr, src in params)
    try:
        with scope:
            return _fill_exact_chunks(
                module,
                host,
                logger,
                buffer_host,
                layout,
                params,
                slots,
                chunks,
                reader,
                stop,
            )
    finally:
        if reader is not None:
            reader.close()


def _fill_exact_chunks(
    module: Any,
    host: dict,
    logger: Any,
    buffer_host: Optional[dict],
    layout: Optional[list],
    params: list,
    slots: list,
    chunks: list,
    reader: Any = None,
    stop: Optional[Callable[[], bool]] = None,
) -> int:
    import numpy as np
    import torch

    members: list = [[] for _ in chunks]
    for item, (index, start) in zip(range(len(params)), slots):
        members[index].append((item, start))
    done: list = []
    pinned = 0
    for index, size in enumerate(chunks):
        if stop is not None and stop():
            break
        try:
            holder = _RegisteredHostBuffer(size)
            buf = torch.from_numpy(np.asarray(holder))
            placed = []
            for item, start in members[index]:
                name, p, attr, src = params[item]
                view = buf[start : start + src.nbytes].view(src.dtype)
                view = (
                    view.view(src.shape)
                    if src.is_contiguous()
                    else view.as_strided(src.shape, src.stride())
                )
                if reader is None or not reader.fill(view, src):
                    view.copy_(src)
                placed.append((item, start, view))
            holder.register()
        except Exception:
            if not done:
                raise
            if logger is not None:
                logger.info(
                    "diffusion.memory: pinned %d of %d chunks of %s; the rest stays pageable",
                    len(done),
                    len(chunks),
                    type(module).__name__,
                )
            break
        entries = []
        wrapped: dict = {}
        for item, start, view in placed:
            name, p, attr, _src = params[item]
            params[item] = None
            entries.append((name, start, view))
            if name.startswith("\0"):
                name = name[1:]
                _set_buffer(module, name, view)
                buffer_host[name] = view
                continue
            if attr is not None:
                setattr(p, attr, view)
                wrapped[name] = p
                continue
            p.data = view
            host[name] = view
        for name, p in wrapped.items():
            host[name] = p.data  # the kept host weight now reads the pinned inner tensors
        # A chunk can be one large buffer: drop the loop's last references to it.
        p = src = _src = None
        done.append((buf, entries))
        pinned += size
    if layout is not None:
        layout[:] = [(buf, entries) for buf, entries in done if entries]
    return pinned


OFFLOAD_FAST_UPLOAD_ENV = "UNSLOTH_DIFFUSION_OFFLOAD_FAST_UPLOAD"


def _on_device(module: Any) -> bool:
    first = next(iter(module.parameters()), None)
    return first is not None and first.device.type != "cpu"


@contextlib.contextmanager
def _keep_device_cache(pipe: Any):
    """Skip the empty_cache inside diffusers' enable_model_cpu_offload (re-run after every call) once the
    components onload through pinned chunks: the chunks freed by the last offload are reused by the next onload,
    while an emptied cache makes every onload cudaMalloc again and every offload cudaFree."""
    module = sys.modules.get("diffusers.pipelines.pipeline_utils")
    original = getattr(module, "empty_device_cache", None) if module is not None else None
    components = getattr(pipe, "components", None) or {}
    engaged = _fast_upload_enabled() and any(
        bool((getattr(m, "__dict__", {}).get(_KEEP_ATTR) or {}).get("pin_layout"))
        for m in components.values()
    )
    if not engaged or not callable(original):
        yield
        return
    # Process-global patch: overlapping enables share one count, and the last one out restores the real function.
    with _cache_patch_lock:
        if not _cache_patch:
            _cache_patch.update(module = module, original = original, depth = 0)
            module.empty_device_cache = _skip_empty_device_cache
        _cache_patch["depth"] += 1
    try:
        yield
    finally:
        with _cache_patch_lock:
            _cache_patch["depth"] -= 1
            if _cache_patch["depth"] <= 0:
                if _cache_patch["module"].empty_device_cache is _skip_empty_device_cache:
                    _cache_patch["module"].empty_device_cache = _cache_patch["original"]
                _cache_patch.clear()


_cache_patch_lock = threading.Lock()
_cache_patch: dict = {}


def _skip_empty_device_cache(*args: Any, **kwargs: Any) -> None:
    return None


def _fast_upload_enabled() -> bool:
    return (os.environ.get(OFFLOAD_FAST_UPLOAD_ENV) or "").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def _same_view(tensor: Any, view: Any) -> bool:
    return (
        tensor.device.type == "cpu"
        and tensor.data_ptr() == view.data_ptr()
        and tensor.dtype == view.dtype
        and tensor.shape == view.shape
        and tensor.stride() == view.stride()
    )


def _prune_pin_layout(layout: list, host: dict, buffer_host: dict) -> None:
    """Drops stale layout entries and empty chunks in place so pinned chunks are freed."""
    kept = []
    for buf, entries in layout:
        live = []
        for entry in entries:
            name, view = entry[0], entry[2]
            tensor = buffer_host.get(name[1:]) if name.startswith("\0") else host.get(name)
            if tensor is None:
                continue
            # A torchao wrapper weight has one entry per inner tensor (as ``_upload_pinned_chunks`` reads them).
            inner = None if name.startswith("\0") else _wrapper_inner(tensor)
            if inner is not None:
                if any(_same_view(t, view) for _, t in inner):
                    live.append(entry)
            elif _same_view(tensor, view):
                live.append(entry)
        if live:
            kept.append((buf, live))
    layout[:] = kept


def _prune_state_layout(state: dict) -> None:
    layout = state.get("pin_layout")
    if layout:
        _prune_pin_layout(layout, state.get("host") or {}, state.get("buffer_host") or {})
        if not layout:
            state.pop("pin_layout", None)


def _upload_pinned_chunks(
    module: Any, layout: list, host: dict, owner: dict, buffer_host: dict, device: Any
) -> int:
    """Onload a module's pinned weights chunk by chunk: one device allocation and one non_blocking copy per pinned
    chunk, then every weight is re-pointed at its slice. The stock ``module.to`` allocates every tensor on its own,
    and with the device cache emptied between components each of those was a cudaMalloc (and a cudaFree on the way
    out): under host load that ran at 57-120 MiB/s against a 50 GiB/s link. Chunks are near-uniform, so the next
    component reuses the previous one's cached chunks. Same bytes, same strides, so outputs are bit-identical.
    Weights no longer at their pinned host view (replaced, reassigned) are left for the stock copy. A torchao
    wrapper weight (int8 / fp8) is rebuilt over its inner tensors' device slices with ``__tensor_unflatten__`` and
    swapped in, as the stock ``_to_copy`` + ``Module.to`` do. Returns bytes."""
    import torch

    params = dict(module.named_parameters())
    buffers = dict(_named_buffers(module))
    copied = 0
    moved: list = []
    wrapped: dict = {}
    for name, p in params.items():
        kept = host.get(name)
        inner = _wrapper_inner(kept) if kept is not None else None
        if (
            inner is None
            or owner.get(name) is not p
            or p.device.type != "cpu"
            or type(p) is not type(kept)
            or _tensor_ptr(p.data) != _tensor_ptr(kept)
        ):
            continue
        wrapped[name] = dict(inner)
    # (name, inner attr) -> device slice once uploaded
    inner_dev: dict = {}

    def _inner_attr(name: str, view: Any) -> Optional[str]:
        for attr, t in (wrapped.get(name) or {}).items():
            if _same_view(t, view):
                return attr
        return None

    for _buf, entries in layout:
        for name, _start, view in entries:
            attr = _inner_attr(name, view)
            if attr is not None:
                inner_dev[(name, attr)] = None
    # Only a wrapper with every inner tensor in the layout is rebuilt; the rest stay for the stock module.to.
    whole = {
        name for name, inner in wrapped.items() if all((name, attr) in inner_dev for attr in inner)
    }
    try:
        for buf, entries in layout:
            live = []
            for name, start, view in entries:
                # By address, not identity: ``p.data`` and the re-captured host map hand out fresh tensor objects.
                if name.startswith("\0"):
                    leaf = name[1:]
                    b = buffers.get(leaf)
                    if b is not None and buffer_host.get(leaf) is b and _same_view(b, view):
                        live.append((name, start, view))
                    continue
                if name in wrapped:
                    if name in whole and _inner_attr(name, view) is not None:
                        live.append((name, start, view))
                    continue
                p = params.get(name)
                kept = host.get(name)
                if (
                    p is not None
                    and owner.get(name) is p
                    and kept is not None
                    and _wrapper_inner(kept) is None
                    and _same_view(kept, view)
                    and _same_view(p.data, view)
                ):
                    live.append((name, start, view))
            if not live:
                continue
            # Pack live weights so skipped ones leave no allocated holes.
            used, slots = 0, []
            for name, start, view in sorted(live, key = lambda e: e[1]):
                used = -(-used // _PIN_ALIGN) * _PIN_ALIGN
                slots.append((name, start, view, used))
                used += view.nbytes
            dense = all(start == at for _, start, _, at in slots)
            # Same stream as the forward that follows, so no sync: kernels queue behind the copy.
            dev_buf = torch.empty(used, dtype = torch.uint8, device = device)
            if not torch._has_compatible_shallow_copy_type(buf, dev_buf):
                # e.g. meta: the stock move hands back new Parameters there instead of re-pointing them.
                raise TypeError("device tensors cannot back host parameters")
            if dense:
                dev_buf.copy_(buf[:used], non_blocking = True)
            else:
                for _, start, view, at in slots:
                    dev_buf[at : at + view.nbytes].copy_(
                        buf[start : start + view.nbytes], non_blocking = True
                    )
            copied += used
            for name, _, view, at in slots:
                dev = dev_buf[at : at + view.nbytes].view(view.dtype)
                dev = (
                    dev.view(view.shape)
                    if view.is_contiguous()
                    else dev.as_strided(view.shape, view.stride())
                )
                if name.startswith("\0"):
                    _set_buffer(module, name[1:], dev)
                elif name in wrapped:
                    inner_dev[(name, _inner_attr(name, view))] = dev
                    continue
                else:
                    params[name].data = dev
                moved.append((name, view))
        for name in sorted(whole):
            p, kept = params[name], host[name]
            names, ctx = kept.__tensor_flatten__()
            rebuilt = type(kept).__tensor_unflatten__(
                {attr: inner_dev[(name, attr)] for attr in names}, ctx, kept.shape, kept.stride()
            )
            torch.utils.swap_tensors(p, torch.nn.Parameter(rebuilt, requires_grad = p.requires_grad))
            moved.append((name, kept))
    except Exception:
        # Put every weight back on its host view; the stock per-tensor copy then runs (and raises a real OOM itself).
        for name, view in moved:
            try:
                if name.startswith("\0"):
                    _set_buffer(module, name[1:], view)
                elif name in wrapped:
                    _repoint(params[name], view)
                else:
                    params[name].data = view
            except Exception:  # noqa: BLE001
                pass
        return 0
    return copied


def _named_buffers(module: Any) -> list:
    named = getattr(module, "named_buffers", None)
    return list(named()) if callable(named) else []


def _keepable_buffer(buffer: Any) -> bool:
    import torch
    return type(buffer) is torch.Tensor


def _buffer_version(buffer: Any) -> Optional[int]:
    """``_version``, or None for an inference tensor (moved under inference_mode), which has no version counter."""
    try:
        return None if buffer.is_inference() else int(buffer._version)
    except Exception:  # noqa: BLE001 - untracked: the stock copy handles it
        return None


def _set_buffer(module: Any, name: str, tensor: Any) -> None:
    prefix, _, leaf = name.rpartition(".")
    owner = module.get_submodule(prefix) if prefix else module
    owner._buffers[leaf] = tensor


def _pin_kept_module(
    mod: Any,
    state: dict,
    logger: Any = None,
    stop: Optional[Callable[[], bool]] = None,
) -> int:
    """Page-lock a whole-module-offloaded module's kept host weights, once per module; returns bytes pinned."""
    state["pin_tried"] = True
    layout: list = []
    try:
        pinned = _pin_host_weights(
            mod,
            state["host"],
            logger,
            buffer_host = state["buffer_host"],
            layout = layout,
            exact = bool(state.get("exact_pin")),
            device = state.get("exact_pin_device"),
            **({} if stop is None else {"stop": stop}),
        )
    except Exception:  # noqa: BLE001 - pinning is an optimisation, never a failure
        pinned = 0
    if pinned:
        state["pin_layout"] = layout
        if logger is not None:
            logger.info(
                "diffusion.memory: pinned %.1f GiB of %s host weights%s",
                pinned / 2**30,
                type(mod).__name__,
                "" if stop is None else " in the background",
            )
        trim_host_heap_after_pin(pinned, type(mod).__name__, logger)
    return pinned


# "0": whole-module offload page-locks each module on its first onload, inside the first request, as before.
MODULE_BACKGROUND_PIN_ENV = "UNSLOTH_DIFFUSION_MODULE_BACKGROUND_PIN"
_MODULE_PIN_REQUEST_ATTR = "_unsloth_background_module_pins_requested"
# smaller modules pin on their first onload in well under a second
_MODULE_PIN_MIN_BYTES = 1 << 30


def _module_pins_in_background() -> bool:
    # native Windows: 2.3 GB less free RAM at the lowest point on an RTX 5090, cause open
    return sys.platform != "win32"


def request_background_module_pins(pipe: Any, spare_mib: int = 0) -> None:
    """Ask the next whole-module offload apply on ``pipe`` to page-lock off the request path when the weights fit the pin
    budget with ``spare_mib`` left for what the first request still copies into RAM."""
    try:
        setattr(pipe, _MODULE_PIN_REQUEST_ATTR, max(0, int(spare_mib)))
    except Exception:  # noqa: BLE001 - a pipe refusing attributes pins on the first onload, as before
        pass


class _ModulePinner:
    """Pins the modules of a whole-module offload on a worker thread, in the order the request runs them. Same calls as
    ``_GroupPinner``, so the load, the request, Stop and Unload treat both alike. Without room for everything it does
    nothing, and each module pins on its first onload as before."""

    # A clip starts without waiting: the prompt encodes meanwhile, and each module's first onload waits for its own pin.
    late = True

    def __init__(
        self,
        modules: list,
        spare_mib: int,
        logger: Any = None,
    ):
        self.modules = modules
        self.module = modules[0]
        self.label = " + ".join(type(m).__name__ for m in modules)
        self.spare_mib = int(spare_mib)
        self.logger = logger
        self.after: list = []
        self.pinned = self.copied = 0
        self._left = list(modules)
        self._settled = {id(m): threading.Event() for m in modules}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._started = False
        for module in modules:
            # weak: a cycle would keep an unloaded model's host copy until the next full garbage collection
            module.__dict__[_KEEP_ATTR]["pinner"] = weakref.ref(self)

    def outstanding_bytes(self) -> int:
        return sum(_kept_bytes(m) for m in tuple(self._left))

    def start(self) -> None:
        with self._lock:
            if self._started:
                return
            need = self.outstanding_bytes()
            self._started = True
            budget = _pin_budget_mib()
            if budget is None or need + (self.spare_mib << 20) > budget << 20:
                if self.logger is not None:
                    self.logger.info(
                        "diffusion.memory: %s (%.1f GiB) pins on its first use: %s MiB of host RAM to pin, "
                        "%d MiB kept for the first request",
                        self.label,
                        need / 2**30,
                        budget,
                        self.spare_mib,
                    )
                self._left = []
                return
            self._thread = threading.Thread(
                target = self._run, name = "unsloth-module-pin", daemon = True
            )
            self._thread.start()

    def _run(self) -> None:
        try:
            with wsl2_pin_headroom():
                for module in self.modules:
                    if self._stop.is_set():
                        return
                    state = module.__dict__.get(_KEEP_ATTR) or {}
                    if not state.get("pin_tried"):
                        done = _pin_kept_module(module, state, self.logger, stop = self._stop.is_set)
                        if not done:
                            state["pin_tried"] = False  # refused here: its first onload tries again
                        self.pinned += done
                        self.copied += done
                    self._left = self._left[1:]
                    self._settled[id(module)].set()
        finally:
            self._left = []
            for settled in self._settled.values():
                settled.set()

    def wait(self, module: Any) -> None:
        """Block until this thread no longer replaces ``module``'s weights; the modules after it may still be pinning."""
        if self._thread is not None and self._thread is not threading.current_thread():
            self._settled[id(module)].wait()

    def join(self, timeout: Optional[float] = None) -> bool:
        thread = self._thread
        if thread is None or thread is threading.current_thread():
            return True
        thread.join(timeout)
        return not thread.is_alive()

    def stop(self, timeout: Optional[float] = None) -> None:
        self._stop.set()
        with self._lock:
            self._started = True  # a stopped pinner never starts later
            if self._thread is None:
                self._left = []
        self.join(timeout)


def _kept_bytes(module: Any) -> int:
    state = module.__dict__.get(_KEEP_ATTR) or {}
    kept = [*(state.get("host") or {}).values(), *(state.get("buffer_host") or {}).values()]
    return sum(sum(_storage_nbytes(t)) for t in kept)


def _defer_module_pins(
    pipe: Any,
    device: Any = None,
    logger: Any = None,
) -> bool:
    """Queue the requested background pin of ``pipe``'s whole-module-offloaded modules beside the group pinners."""
    spare = getattr(pipe, _MODULE_PIN_REQUEST_ATTR, None)
    if (
        spare is None
        or _env_off(MODULE_BACKGROUND_PIN_ENV)
        or not _module_pins_in_background()
        or _pin_mode() == "off"
        or not _background_pin_enabled(device)
    ):
        return False
    components = getattr(pipe, "components", None) or {}
    order = str(getattr(pipe, "model_cpu_offload_seq", None) or "").split("->")
    names = [n for n in order if n in components] + [n for n in components if n not in order]
    modules: list = []
    for name in names:
        module = components[name]
        state = getattr(module, "__dict__", {}).get(_KEEP_ATTR)
        if (
            isinstance(state, dict)
            and not state.get("pin_tried")
            and _kept_bytes(module) >= _MODULE_PIN_MIN_BYTES
            and all(module is not m for m in modules)
        ):
            modules.append(module)
    if not modules:
        return False
    pending = getattr(pipe, _PENDING_PINS_ATTR, None)
    if pending is None:
        pending = []
        setattr(pipe, _PENDING_PINS_ATTR, pending)
    pending.append(_ModulePinner(modules, spare, logger))
    return True


def _wrap_cpu_offload_hook(
    hook: Any,
    module: Any,
    logger: Any = None,
) -> None:
    # Keyed by name: a move can hand the module new Parameter objects, and a stale key must miss, not alias.
    state = module.__dict__.get(_KEEP_ATTR)
    if state is None:
        state = {"host": {}, "owner": {}, "version": {}}
        module.__dict__[_KEEP_ATTR] = state
    state.setdefault("owner", {})
    host, owner, version = state["host"], state["owner"], state["version"]
    # Plain buffers too: the stock offload re-copied them every call.
    buffer_host = state.setdefault("buffer_host", {})
    buffer_version = state.setdefault("buffer_version", {})

    def _capture(mod: Any) -> None:
        host.clear()
        owner.clear()
        buffer_host.clear()
        for name, p in mod.named_parameters():
            if p.device.type == "cpu" and _keepable(p):
                host[name] = p.data
                owner[name] = p
        for name, b in _named_buffers(mod):
            if b.device.type == "cpu" and _keepable_buffer(b):
                buffer_host[name] = b

    _capture(module)
    version.clear()
    buffer_version.clear()
    init_hook, pre_forward = hook.init_hook, hook.pre_forward

    def _init_hook(mod: Any) -> Any:
        for name, b in _named_buffers(mod):
            kept = buffer_host.get(name)
            seen = buffer_version.get(name)
            if (
                kept is None
                or b.device.type == "cpu"
                or seen is None
                or seen[0] is not b
                or seen[1] != _buffer_version(b)
                or seen[2] != b.data_ptr()
            ):
                continue
            try:
                _set_buffer(mod, name, kept)
            except Exception:  # noqa: BLE001 - the stock copy below handles it
                pass
        for name, p in mod.named_parameters():
            kept = host.get(name)
            seen = version.get(name)
            # Identity and data_ptr too: a replacement can match the version, and `p.data = ...` does not bump it.
            if (
                kept is None
                or p.device.type == "cpu"
                or seen is None
                or seen[0] is not p
                or seen[1] != p._version
                or seen[2] != _tensor_ptr(p)
            ):
                continue
            try:
                _repoint(p, kept)
            except Exception:  # noqa: BLE001 - incompatible tensor types: the stock copy below handles it
                pass
        out = init_hook(mod)
        _capture(mod)
        # a weight cast or replaced on the device comes back as a new host tensor: release its pinned chunk now
        _prune_state_layout(state)
        version.clear()
        buffer_version.clear()
        return out

    def _pre_forward(mod: Any, *args: Any, **kwargs: Any) -> Any:
        evicted = [other for other in getattr(hook, _EVICTS_ATTR, ()) if _on_device(other.model)]
        for other in evicted:
            other.offload()
        if evicted:
            # the VAE and its latents must not settle in the encoder's chunks: the denoiser needs those whole
            from accelerate.utils.memory import clear_device_cache
            clear_device_cache()
        # `host` gate: an all-subclass module (torchao) never fills `version`, so would rescan every forward.
        onload = not version and not buffer_version and bool(host or buffer_host)
        if onload:
            ref = state.pop("pinner", None)
            pinner = ref() if ref is not None else None
            if pinner is not None:
                pinner.wait(mod)  # never read weights a background pin is replacing
            for name, p in mod.named_parameters():
                kept = host.get(name)
                if kept is not None and (
                    owner.get(name) is not p
                    or p.device.type != "cpu"
                    or _tensor_ptr(p.data) != _tensor_ptr(kept)
                ):
                    host.pop(name, None)
                    owner.pop(name, None)
            current = dict(_named_buffers(mod))
            for name in list(buffer_host):
                if current.get(name) is not buffer_host[name]:
                    buffer_host.pop(name, None)
            # changed while offloaded (a dtype cast, a replacement): its pinned chunk is not kept for nothing
            _prune_state_layout(state)
        if onload and not state.get("pin_tried"):
            # Once per module, on its first onload, unless a background pin (``_ModulePinner``) came first.
            _pin_kept_module(mod, state, logger)
        layout = state.get("pin_layout") if onload and _fast_upload_enabled() else None
        prior_to = mod.__dict__.get("to")
        if layout and prior_to is not None and not getattr(prior_to, _DTYPE_ONLY_TO_ATTR, False):
            # An instance-level mover is already installed (stable arena, pinned swap): defer to it. A dtype-only
            # one (diffusion_vae_upcast) passes device moves through, so the pinned chunks still go up first.
            layout = None
        if not layout:
            out = pre_forward(mod, *args, **kwargs)
        else:
            # Offload prev so stock pre_forward skips empty_cache; freed chunks stay cached.
            prev = getattr(hook, "prev_module_hook", None)
            prev_model = getattr(prev, "model", None)
            if (
                prev_model is not None
                and getattr(getattr(prev, "hook", None), _KEEP_ATTR, False)
                and callable(getattr(prev, "offload", None))
                and _on_device(prev_model)
            ):
                prev.offload()

            # Shadow module.to (called by stock pre_forward) so pinned chunks upload first.
            def _put_back_to() -> None:
                if prior_to is None:
                    mod.__dict__.pop("to", None)
                else:
                    mod.__dict__["to"] = prior_to

            def _to(*to_args: Any, **to_kwargs: Any) -> Any:
                _put_back_to()
                import torch

                target = to_args[0] if to_args else to_kwargs.get("device")
                try:
                    target = torch.device(target)
                except Exception:  # noqa: BLE001 - not a plain device move: stock only
                    target = None
                if (
                    target is not None
                    and target.type != "cpu"
                    and len(to_args) + len(to_kwargs) == 1
                ):
                    _upload_pinned_chunks(mod, layout, host, owner, buffer_host, target)
                return mod.to(*to_args, **to_kwargs)

            mod.__dict__["to"] = _to
            try:
                out = pre_forward(mod, *args, **kwargs)
            finally:
                _put_back_to()
        if onload:
            for name, p in mod.named_parameters():
                if name in host and owner.get(name) is p and p.device.type != "cpu":
                    version[name] = (p, p._version, _tensor_ptr(p))
            for name, b in _named_buffers(mod):
                if (
                    name in buffer_host
                    and b.device.type != "cpu"
                    and _buffer_version(b) is not None
                ):
                    buffer_version[name] = (b, _buffer_version(b), b.data_ptr())
        return out

    try:
        import torch

        # Same as accelerate's own pre_forward: a compiled forward must not trace the hook.
        _init_hook, _pre_forward = (
            torch.compiler.disable(_init_hook),
            torch.compiler.disable(_pre_forward),
        )
    except Exception:  # noqa: BLE001 - older torch: the hook runs outside any compiled region anyway
        pass
    hook.init_hook, hook.pre_forward = _init_hook, _pre_forward
    setattr(hook, _KEEP_ATTR, True)


def offload_host_copy(module: Any, name: str, tensor: Any) -> Any:
    """The keep-cpu host tensor for ``name`` while ``tensor`` is on the device unchanged since its onload (``_init_hook``'s
    re-point rule: same object, version and storage), else None."""
    state = getattr(module, "__dict__", {}).get(_KEEP_ATTR)
    if (
        not isinstance(state, dict)
        or getattr(getattr(tensor, "device", None), "type", "cpu") == "cpu"
    ):
        return None
    try:
        kept = (state.get("host") or {}).get(name)
        if kept is not None:
            seen = (state.get("version") or {}).get(name)
            if (
                (state.get("owner") or {}).get(name) is tensor
                and seen is not None
                and seen[0] is tensor
                and seen[1] == tensor._version
                and seen[2] == _tensor_ptr(tensor)
            ):
                return kept
            return None
        kept = (state.get("buffer_host") or {}).get(name)
        seen = (state.get("buffer_version") or {}).get(name)
        if (
            kept is not None
            and seen is not None
            and seen[0] is tensor
            and seen[1] == _buffer_version(tensor)
            and seen[2] == tensor.data_ptr()
        ):
            return kept
    except Exception:  # noqa: BLE001 - a state mid-update: the caller reads the device copy
        return None
    return None


def reclaim_offload_host_memory(offload_policy: str, logger: Any = None) -> bool:
    """Free unused allocator pages after whole-model offload; live tensors, GC, caches intact; non-fatal."""
    if offload_policy != OFFLOAD_MODEL:
        return False
    return reclaim_host_memory(logger = logger)


def reclaim_host_memory(logger: Any = None) -> bool:
    """Return allocator pages to OS for any offload policy; False if unsupported or failed."""
    global _host_memory_reclaim_warning_logged
    global _host_memory_reclaim_unsupported_logged
    try:
        reclaim = _resolve_host_memory_reclaimer()
        if reclaim is None:
            # The call site discards the result, so a permanent no-op is otherwise invisible.
            if logger is not None and not _host_memory_reclaim_unsupported_logged:
                _host_memory_reclaim_unsupported_logged = True
                try:
                    logger.info(
                        "diffusion.memory: no host allocator pressure API on this platform "
                        "(%s); freed host pages will not be returned early",
                        sys.platform,
                    )
                except Exception:  # noqa: BLE001
                    pass
            return False
        reclaim()
        _host_empty_cache()
        return True
    except Exception as exc:  # noqa: BLE001
        if logger is not None and not _host_memory_reclaim_warning_logged:
            _host_memory_reclaim_warning_logged = True
            try:
                logger.warning("diffusion.memory: host allocator reclamation failed: %s", exc)
            except Exception:  # noqa: BLE001
                pass
        return False


LOAD_HEAP_TRIM_ENV = "UNSLOTH_DIFFUSION_LOAD_HEAP_TRIM"
_load_heap_trim_warning_logged = False


def _rss_anon_mib() -> Optional[int]:
    try:
        with open("/proc/self/status", encoding = "utf-8") as status:
            for line in status:
                if line.startswith("RssAnon:"):
                    return int(line.split()[1]) >> 10
    except Exception:  # noqa: BLE001 - not Linux, or no procfs
        return None
    return None


def _is_denoiser_class(name: str) -> bool:
    """A diffusers denoiser class name (``WanTransformer3DModel``, ``UNet2DConditionModel``); encoders and VAEs not."""
    name = str(name or "")
    return name.startswith("UNet") or ("Transformer" in name and name.endswith("Model"))


# "0": the pageable copies a first-onload pin replaced stay in the heap until the render's end trim.
PIN_HEAP_TRIM_ENV = "UNSLOTH_DIFFUSION_PIN_HEAP_TRIM"
# Below this a pin freed too little heap to be worth a trim inside the render.
_PIN_HEAP_TRIM_MIN_BYTES = 256 << 20


def trim_host_heap_after_pin(
    pinned_bytes: int,
    label: str,
    logger: Any = None,
) -> bool:
    """Return the pageable host copies a first-onload pin just replaced to the OS. glibc keeps them (most weights
    are under its mmap threshold) until the render's end trim: Wan 2.2 5B held its 4.6 GiB int8 DiT twice, pageable and
    pinned, beside Inductor's workers through the first render. Tensors untouched; never raises."""
    if _env_off(PIN_HEAP_TRIM_ENV) or int(pinned_bytes or 0) < _PIN_HEAP_TRIM_MIN_BYTES:
        return False
    if _is_denoiser_class(label):
        # Its first onload opens the first step, where the CUDA-graph race times eager against replay; its large
        # weights were mmapped chunks glibc already returned (a trim there freed 4-6 MiB on Wan 2.2 5B).
        return False
    try:
        reclaim = _resolve_host_memory_reclaimer()
        if reclaim is None:
            return False
        import time

        before = _rss_anon_mib()
        began = time.perf_counter()
        reclaim()
        took = time.perf_counter() - began
        after = _rss_anon_mib()
        if logger is not None and before is not None and after is not None:
            logger.info(
                "diffusion.memory: returned %d MiB of heap to the OS after pinning %s (%.0f ms)",
                before - after,
                label,
                took * 1000,
            )
        return True
    except Exception:  # noqa: BLE001 - a trim never fails a render
        return False


def trim_host_heap_after_load(logger: Any = None) -> bool:
    """Return heap freed by a load to OS (glibc keeps it); tensors and pinned caches untouched."""
    if _env_off(LOAD_HEAP_TRIM_ENV):
        return False
    try:
        reclaim = _resolve_host_memory_reclaimer()
        if reclaim is None:
            return False
        import time

        before = _rss_anon_mib()
        began = time.perf_counter()
        reclaim()
        took = time.perf_counter() - began
        after = _rss_anon_mib()
        if logger is not None:
            if before is not None and after is not None:
                logger.info(
                    "diffusion.memory: returned %d MiB of freed heap to the OS after the load (%.0f ms)",
                    before - after,
                    took * 1000,
                )
            else:
                logger.info(
                    "diffusion.memory: returned freed heap to the OS after the load (%.0f ms)",
                    took * 1000,
                )
        return True
    except Exception as exc:  # noqa: BLE001 - a trim never fails a load
        global _load_heap_trim_warning_logged
        if logger is not None and not _load_heap_trim_warning_logged:
            _load_heap_trim_warning_logged = True
            try:
                logger.warning("diffusion.memory: heap trim after the load failed: %s", exc)
            except Exception:  # noqa: BLE001
                pass
        return False


# "=1" re-enables per-request denoiser promotion (video residency, image whole tier) under Low VRAM.
LOW_VRAM_PROMOTE_ENV = "UNSLOTH_DIFFUSION_LOW_VRAM_PROMOTE"


def keeps_denoiser_streamed(memory_mode: Optional[str]) -> bool:
    """True under Low VRAM (no per-request promotion). Never raises: an unreadable mode returns False."""
    try:
        mode = normalize_memory_mode(memory_mode)
    except Exception:  # noqa: BLE001
        return False
    if mode != MEMORY_MODE_LOW_VRAM:
        return False
    return (os.environ.get(LOW_VRAM_PROMOTE_ENV) or "").strip().lower() not in (
        "1",
        "on",
        "true",
        "yes",
    )


def normalize_memory_mode(value: Optional[str]) -> Optional[str]:
    """Lower/strip a requested mode (accepting dashes); None passes through. Raises ValueError
    for an unsupported mode so the route rejects it as a 4xx before any GPU work."""
    if value is None:
        return None
    normalized = str(value).strip().lower().replace("-", "_")
    if not normalized:
        return None
    if normalized not in MEMORY_MODES:
        valid = ", ".join(MEMORY_MODES)
        raise ValueError(f"Unsupported diffusion memory_mode '{value}'. Use one of: {valid}.")
    return normalized


@dataclass(frozen = True)
class DeviceMemory:
    """Point-in-time view of the active device's memory, in MiB.

    ``memory_kind`` distinguishes discrete VRAM (CPU offload helps) from unified / system memory
    (offload moves bytes within the same pool, so it does not)."""

    backend: str
    device: str
    memory_kind: str  # "discrete_vram" | "unified_memory" | "system_memory" | "unknown"
    free_mib: Optional[int] = None
    total_mib: Optional[int] = None
    # Metal's recommended working set when it bounds free / total (mps); None everywhere else.
    metal_working_set_mib: Optional[int] = None
    # Non-driver reading that bounded free / total (WINDOWS_COMMIT_CREDIT), else None.
    credit_basis: Optional[str] = None

    @property
    def is_unified(self) -> bool:
        return self.memory_kind in ("unified_memory", "system_memory")

    def as_public_dict(self) -> dict[str, Any]:
        out = {
            "backend": self.backend,
            "device": self.device,
            "memory_kind": self.memory_kind,
            "free_mib": self.free_mib,
            "total_mib": self.total_mib,
        }
        if self.credit_basis is not None:
            out["credit_basis"] = self.credit_basis
        return out


@dataclass(frozen = True)
class MemoryPlan:
    """The chosen runtime profile for one load."""

    requested_mode: str
    offload_policy: str
    vae_tiling: bool
    vae_slicing: bool
    device_memory: DeviceMemory
    estimates: dict[str, Optional[int]]
    reasons: tuple[str, ...] = ()
    # Off by default; set only when streaming text encoders is what makes group offload fit at all.
    stream_text_encoders: bool = False
    # False only on the tier keeping the transformer resident and streaming just the text encoders.
    stream_transformer: bool = True
    # MiB of the streamed denoiser / encoders kept resident (whole groups); None streams every group.
    resident_transformer_mib: Optional[int] = None
    resident_text_encoder_mib: Optional[int] = None
    secondary_ordinal: Optional[int] = None
    secondary_components: Optional[tuple[str, ...]] = None
    # The single-card plan a split replaced, applied on the primary if the split placement fails (a torchao denoiser
    # cannot take the whole-module offload a blind fallback would choose).
    fallback_plan: Optional["MemoryPlan"] = field(default = None, compare = False, repr = False)
    layer_split: Optional[Any] = None
    # Group offload on the primary with these companions resident on ``parked_ordinal`` (diffusion_multigpu
    # park_beside_stream): set when no split fits and the second card would otherwise sit idle.
    parked_ordinal: Optional[int] = None
    parked_components: Optional[tuple[str, ...]] = None

    @property
    def engages_offload(self) -> bool:
        return self.offload_policy != OFFLOAD_NONE

    def as_public_dict(self) -> dict[str, Any]:
        return {
            "requested_mode": plan_memory_mode(self),
            "offload_policy": self.offload_policy,
            "vae_tiling": self.vae_tiling,
            "vae_slicing": self.vae_slicing,
            "device_memory": self.device_memory.as_public_dict(),
            "estimates": dict(self.estimates),
            "reasons": list(self.reasons),
            "stream_text_encoders": self.stream_text_encoders,
            "stream_transformer": self.stream_transformer,
            "resident_transformer_mib": self.resident_transformer_mib,
            "resident_text_encoder_mib": self.resident_text_encoder_mib,
            "secondary_ordinal": self.secondary_ordinal,
            "secondary_components": (
                list(self.secondary_components) if self.secondary_components is not None else None
            ),
            **(
                {
                    "parked_ordinal": self.parked_ordinal,
                    "parked_components": list(self.parked_components or ()),
                }
                if self.parked_ordinal is not None
                else {}
            ),
            **(
                {"layer_split": self.layer_split.as_public_dict()}
                if self.layer_split is not None
                else {}
            ),
        }


def snapshot_device_memory(target: Any) -> DeviceMemory:
    """Free / total memory for ``target``'s device. Never raises: a probe failure yields None
    counts, which the planner treats as "budget unknown" (stay resident)."""
    device = getattr(target, "device", "cpu")
    backend = getattr(target, "backend", device)

    if device == "cuda":
        free, total, kind, basis = _cuda_memory_reading(backend)
        return DeviceMemory(backend, device, kind, free, total, credit_basis = basis)
    if device == "xpu":
        free, total = _xpu_memory()
        return DeviceMemory(backend, device, "discrete_vram", free, total)
    if device == "mps":
        # One CPU/GPU pool, so offload is pointless. The device is Metal's recommended working set (what the GPU holds
        # with good performance; allocations past it succeed and page), bounded by the RAM available right now.
        total, free = _system_memory_mib()
        return _mac_memory(backend, device, free, total, *_metal_working_set_mib())

    total, free = _system_memory_mib()
    return DeviceMemory(backend, device, "system_memory", free, total)


def _mac_memory(
    backend: str,
    device: str,
    free: Optional[int],
    total: Optional[int],
    working_set: Optional[int],
    in_use: int,
) -> DeviceMemory:
    ram = DeviceMemory(backend, device, "unified_memory", free, total)
    if working_set is None:
        return ram
    ws_free = None if free is None else min(int(free), max(0, working_set - in_use))
    ws_total = working_set if total is None else min(int(total), working_set)
    metal = DeviceMemory(
        backend, device, "unified_memory", ws_free, ws_total, metal_working_set_mib = working_set
    )
    # Working set only widens the RAM reading, so a load that fit RAM must keep fitting.
    if free is not None and total is not None:
        ram_budget = int(free) - _reserve_mib("unified_memory", int(total))
        if ram_budget > int(ws_free) - _reserve_mib(METAL_WORKING_SET, ws_total):
            return ram
    return metal


# The least macOS and Studio hold: a load that fits with more in use than this keeps PyTorch.
OTHER_USE_MIB = 4096


def mac_memory_at_best(target: Any) -> Optional[DeviceMemory]:
    """What a load finds with only ``OTHER_USE_MIB`` in use: fixed per Mac, unlike a live reading."""
    total, _free = _system_memory_mib()
    if total is None:
        return None
    working_set, _in_use = _metal_working_set_mib()
    free = max(0, int(total) - OTHER_USE_MIB)
    return _mac_memory(target.backend, target.device, free, total, working_set, 0)


def apu_memory_at_best(target: Any) -> Optional[tuple[DeviceMemory, int]]:
    """``mac_memory_at_best`` for a Radeon that shares the RAM: (the GPU's pool, the RAM a load finds)."""
    total, _free = _system_memory_mib()
    _pool_free, pool, kind, _basis = _cuda_memory_reading(target.backend)
    if total is None or pool is None or kind != "unified_memory":
        return None
    if sys.platform == "win32":
        # The engine takes Vulkan there, so all of the shared part, not only what HIP can use of it.
        share = windows_apu_share_mib(whole = True)
        if share is None:
            return None
        pool = min(pool, share[1])
    ram = max(0, int(total) - OTHER_USE_MIB)
    return DeviceMemory(
        target.backend, target.device, "unified_memory", min(ram, int(pool)), int(pool)
    ), ram


# What a 16 GB PC keeps for the desktop while a picture is made there.
SHARED_GPU_KEEP_FREE_MIB = 1536
# Under Windows the pages of a mapped file count as used while the engine reads them, so the encoder takes RAM there.
_SMALL_WINDOWS_PC_MIB = 20480


def small_windows_radeon_pc() -> bool:
    """A Windows PC with 16 GB of RAM shared with a Radeon. False before PyTorch is loaded, which polled routes avoid."""
    if sys.platform != "win32" or "torch" not in sys.modules:
        return False
    from core.inference.host_pinning import rocm_is_integrated

    total, _free = _system_memory_mib()
    return total is not None and total <= _SMALL_WINDOWS_PC_MIB and rocm_is_integrated()


def shared_gpu_room_mib(resident_mib: int, encoder_mib: int) -> Optional[int]:
    """MiB the GPU can take now beside ``resident_mib`` of weights, on a Radeon that shares the RAM."""
    free = _cuda_memory_reading("rocm")[0]
    ram = _available_system_memory_mib()
    if free is None or ram is None:
        return None
    ram -= SHARED_GPU_KEEP_FREE_MIB
    if sys.platform == "win32":
        free = min(free, (windows_apu_share_mib(whole = True) or (free, 0))[0])
        ram -= encoder_mib
    return max(0, min(int(free), int(ram)) - resident_mib)


def _metal_working_set_mib() -> tuple[Optional[int], int]:
    """(Metal's recommended working set, what this process already holds in Metal) in MiB, or (None, 0) when torch
    cannot report it (``recommended_max_memory`` arrived in torch 2.5)."""
    try:
        import torch
        working_set = int(torch.mps.recommended_max_memory()) // (1024 * 1024)
        in_use = int(torch.mps.driver_allocated_memory()) // (1024 * 1024)
    except Exception:  # noqa: BLE001 - no reading: size against system RAM as before
        return None, 0
    return (working_set, in_use) if working_set > 0 else (None, 0)


def _graph_held_cache_bytes(device: Optional[int] = None) -> int:
    held = 0
    try:
        from .diffusion_block_graph import pool_bytes as _block_graph_pool_bytes
        held += int(_block_graph_pool_bytes(device))
    except Exception:  # noqa: BLE001
        pass
    try:
        # The whole-step pool reading is per current card, so a named card other than it is made current for the read.
        from .diffusion_cuda_graph import live_pool_free_bytes

        scope = contextlib.nullcontext()
        if device is not None:
            import torch
            try:
                current = int(torch.cuda.current_device())
            except Exception:  # noqa: BLE001 - no current card to compare: switch to the named one
                current = None
            if current != int(device):
                scope = torch.cuda.device(int(device))
        with scope:
            held += int(live_pool_free_bytes())
    except Exception:  # noqa: BLE001 -- no graph layer: nothing held
        pass
    try:
        # The VAE tile decoder's replicas each capture into their own private pool, kept between renders.
        from .diffusion_vae_canvas import tile_graph_pool_free_bytes
        held += int(tile_graph_pool_free_bytes(device))
    except Exception:  # noqa: BLE001
        pass
    return held


def cuda_reclaimable_bytes(device: Optional[int] = None) -> Optional[int]:
    """Bytes this process's caching allocator holds reserved-but-unallocated on CUDA ``device`` (the current card
    when None) that an ordinary allocation can take back, minus the CUDA graph pools that only their graphs may reuse
    (``_graph_held_cache_bytes``). None when the allocator cannot be read. May be negative; callers credit only a
    positive figure."""
    try:
        import torch
        if device is None:
            reclaimable = int(torch.cuda.memory_reserved()) - int(torch.cuda.memory_allocated())
        else:
            reclaimable = int(torch.cuda.memory_reserved(device)) - int(
                torch.cuda.memory_allocated(device)
            )
    except Exception:  # noqa: BLE001
        return None
    pool_device = device
    if pool_device is None:
        try:
            pool_device = torch.cuda.current_device()
        except Exception:  # noqa: BLE001 - no current CUDA device: count every pool
            pool_device = None
    return reclaimable - _graph_held_cache_bytes(pool_device)


def cuda_graph_held_bytes(device: Optional[int] = None) -> int:
    """Unused bytes this process's CUDA graph pools hold on ``device`` (the current card when None): what
    ``cuda_reclaimable_bytes`` leaves uncredited and dropping the graphs hands back. 0 when unreadable."""
    if device is None:
        try:
            import torch
            device = int(torch.cuda.current_device())
        except Exception:  # noqa: BLE001 - no current CUDA device: nothing to credit
            return 0
    return max(0, int(_graph_held_cache_bytes(device)))


# Studio's own idle CUDA graphs may be dropped so a request the guard would otherwise refuse fits; "0" keeps them.
GUARD_RELEASE_GRAPHS_ENV = "UNSLOTH_DIFFUSION_GUARD_RELEASE_GRAPHS"


def guard_release_graphs_enabled() -> bool:
    return not _env_off(GUARD_RELEASE_GRAPHS_ENV)


def graph_release_fits(verdict_kwargs: dict, held: Callable[[], int]) -> int:
    """The idle CUDA graph bytes to release, or 0: nonzero only when the activation guard falls short at
    ``verdict_kwargs`` (refused, or admitted only by 'allow oversized') and crediting ``held()`` (read only then: an
    allocator snapshot) as free makes it fit."""
    card = verdict_kwargs.get("device_memory")
    if card is None or getattr(card, "free_mib", None) is None:
        return 0
    # Both overrides off: the env one must release graphs exactly like the per-request one.
    plain = {**verdict_kwargs, "allow_oversized": False, "env_override": False}
    if image_activation_verdict(**plain).action != ACTIVATION_REFUSE:
        return 0
    held_bytes = int(held() or 0)
    if held_bytes <= 0:
        return 0
    free = int(card.free_mib) + int(held_bytes) // (1024 * 1024)
    if card.total_mib is not None:
        free = min(free, int(card.total_mib))
    credited = replace(card, free_mib = free)
    if image_activation_verdict(**{**plain, "device_memory": credited}).action == ACTIVATION_REFUSE:
        return 0
    return held_bytes


def cuda_reusable_cache_bytes(device: Any = None) -> int:
    """``cuda_reclaimable_bytes`` (excludes CUDA graph pools) floored at 0 for any device form; resolved to an int
    index because ``_graph_held_cache_bytes`` would silently skip the graph-pool count for a torch.device."""
    index = None
    if device is not None:
        try:
            import torch
            if not isinstance(device, int):
                parsed = torch.device(device)
                if parsed.type != "cuda":
                    return 0  # a CPU / other device holds no CUDA cache: index None would read the current card
                index = parsed.index
            else:
                index = device
        except Exception:  # noqa: BLE001 - unparseable: read the current card
            index = None
    return max(0, cuda_reclaimable_bytes(index) or 0)


def reclaimable_snapshot_device_memory(target: Any) -> DeviceMemory:
    """Credits reserved-minus-allocated as free without flushing; cuda only, own allocator only, CUDA graph pool uncredited, plain snapshot on failure."""
    if getattr(target, "device", "cpu") != "cuda":
        return snapshot_device_memory(target)
    snapshot = snapshot_device_memory(target)
    if snapshot.free_mib is None:
        return snapshot
    reclaimable = cuda_reclaimable_bytes()
    if reclaimable is None:  # no allocator reading: the plain snapshot still stands
        return snapshot
    if reclaimable <= 0:
        return snapshot
    free = int(snapshot.free_mib) + reclaimable // (1024 * 1024)
    if snapshot.total_mib is not None:
        free = min(free, int(snapshot.total_mib))
    return DeviceMemory(
        snapshot.backend, snapshot.device, snapshot.memory_kind, free, snapshot.total_mib
    )


def _settle_delay(delay_s: float) -> float:
    """Spacing of memory re-reads so a transient undercount can clear; UNSLOTH_SETTLE_DELAY_S overrides."""
    override = os.environ.get("UNSLOTH_SETTLE_DELAY_S")
    if override is None:
        return delay_s
    try:
        return max(0.0, float(override))
    except (TypeError, ValueError):
        return delay_s  # a typo in the env must not change production behaviour


# Kill switch for the unified-memory stable stop below (default on).
SETTLE_STABLE_ENV = "UNSLOTH_SETTLE_UNIFIED_STABLE_STOP"


def _settle_stable_tolerance_mib(total_mib: int) -> int:
    """Read-to-read drift still counted as stable on a unified pool: OS jitter, far below any plan threshold."""
    return max(256, int(total_mib) // 200)


def _settle_stable(prev: DeviceMemory, nxt: DeviceMemory) -> bool:
    """Unified / system memory only: two consecutive reads agree, so nothing is being released or taken. Discrete
    VRAM keeps its full spacing (a transient tenant on a busy card is what that spacing waits out)."""
    if (os.environ.get(SETTLE_STABLE_ENV) or "").strip().lower() in ("0", "false", "no", "off"):
        return False
    if not (prev.is_unified and nxt.is_unified):
        return False
    if None in (prev.free_mib, nxt.free_mib, nxt.total_mib):
        return False
    return abs(int(nxt.free_mib) - int(prev.free_mib)) <= _settle_stable_tolerance_mib(
        nxt.total_mib
    )


def settled_snapshot_device_memory(
    target: Any,
    attempts: int = 3,
    delay_s: float = 1.0,
    *,
    can_stop: Optional[Callable[[DeviceMemory], bool]] = None,
) -> DeviceMemory:
    """Max free over spaced reads (a transient only shrinks free); on mps, empty_cache first so freed pool is not budgeted as used memory."""
    device = getattr(target, "device", "cpu")
    if device == "mps":
        try:
            import torch
            empty_cache = getattr(getattr(torch, "mps", None), "empty_cache", None)
            if callable(empty_cache):
                empty_cache()
        except Exception:  # noqa: BLE001 - settle is best-effort; the snapshot below still runs
            pass
        return snapshot_device_memory(target)
    if device != "cuda":
        return snapshot_device_memory(target)
    try:
        import torch
        from .diffusion_cuda_graph import sync_other_cards, synchronize_outside_capture

        synchronize_outside_capture()
        sync_other_cards(torch, synchronize_outside_capture)
        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001 - settle is best-effort; the snapshot below still runs
        pass
    best = prev = snapshot_device_memory(target)
    delay_s = _settle_delay(delay_s)
    for attempt in range(max(0, attempts - 1)):
        if best.free_mib is not None and best.total_mib is not None:
            # Free already within the reserve of total: nothing transient to wait out.
            if best.free_mib >= best.total_mib - max(2048, int(best.total_mib * 0.10)):
                break
        if attempt == 0 and can_stop is not None and can_stop(best):
            break
        try:
            import time
            time.sleep(delay_s)
        except Exception:  # noqa: BLE001
            break
        nxt = snapshot_device_memory(target)
        stable = _settle_stable(prev, nxt)
        prev = nxt
        if nxt.free_mib is not None and (best.free_mib is None or nxt.free_mib > best.free_mib):
            best = nxt
        if stable:
            break
    return best


def _cuda_memory(backend: str) -> tuple[Optional[int], Optional[int], str]:
    return _cuda_memory_reading(backend)[:3]


def _cuda_memory_reading(
    backend: str, *, ordinal: Optional[int] = None
) -> tuple[Optional[int], Optional[int], str, Optional[str]]:
    try:
        import torch

        # Not torch.cuda.mem_get_info: ROCm over-reports free memory on Linux and Windows.
        from utils.hardware import rocm_windows_apu_own_memory, trusted_mem_get_info

        free, total = trusted_mem_get_info() if ordinal is None else trusted_mem_get_info(ordinal)
        own = rocm_windows_apu_own_memory(None if ordinal is None else f"cuda:{ordinal}")
        if own is not None:
            free, total = min(free, own[0]), own[1]
        kind = "discrete_vram"
        try:
            # Current device, not 0: mem_get_info reports the current one.
            props = torch.cuda.get_device_properties(
                torch.cuda.current_device() if ordinal is None else ordinal
            )
            if bool(getattr(props, "integrated", False) or getattr(props, "is_integrated", False)):
                kind = "unified_memory"  # e.g. Jetson / integrated SoC
        except Exception:
            pass
        # Taken early for the load that asks: it fills it itself.
        free = min(total, free + card_room_ahead.held_bytes())
        free_mib, total_mib = int(free // (1024 * 1024)), int(total // (1024 * 1024))
        # ROCm APUs over-report free (free == total on Windows HIP): never credit host memory.
        if kind == "unified_memory" and not _torch_is_rocm(torch):
            commit = _windows_integrated_commit_credit_mib(free_mib, total_mib)
            if commit is not None:
                return commit[0], commit[1], kind, WINDOWS_COMMIT_CREDIT
            free_mib, total_mib = _unified_reclaimable_memory_mib(free_mib, total_mib)
        if kind == "unified_memory" and apu_pool_is_card():
            free_mib, total_mib = _windows_apu_share_or_no_room(free_mib, total_mib, ordinal)
            kind = "discrete_vram"
        return free_mib, total_mib, kind, None
    except Exception:
        return None, None, "discrete_vram", None


def windows_apu_share_mib(
    ordinal: Optional[int] = None, whole: bool = False
) -> Optional[tuple[int, int]]:
    """(free, usable size) in MiB of the memory a Radeon that shares the RAM can really use under Windows. The driver
    names more: past this limit it hands memory out, and the first use of it ends the process (#24653). None elsewhere."""
    if sys.platform != "win32":
        return None
    try:
        from core.inference.llama_cpp import _windows_hip_shared_cap_share
        from utils.hardware import rocm_windows_apu_card_bytes, rocm_windows_apu_own_memory

        device = None if ordinal is None else f"cuda:{ordinal}"
        card = rocm_windows_apu_card_bytes(
            1.0 if whole else _windows_hip_shared_cap_share(), device
        )
        own = rocm_windows_apu_own_memory(device)
        if card is not None and own is not None:
            card = (min(card[0], own[0]), min(card[1], own[1]))
    except Exception:  # noqa: BLE001 - an optional reading
        return None
    return None if card is None else (card[0] >> 20, card[1] >> 20)


def _windows_apu_share_or_no_room(
    free_mib: Optional[int],
    total_mib: Optional[int],
    ordinal: Optional[int] = None,
) -> tuple[Optional[int], Optional[int]]:
    """``windows_apu_share_mib`` of a load that relies on it: unreadable means no room, not the driver's larger number."""
    if sys.platform != "win32":
        return free_mib, total_mib
    return windows_apu_share_mib(ordinal) or (0, total_mib)


WINDOWS_COMMIT_CREDIT = "windows_commit"
_WIN_IGPU_COMMIT_CAP_ENV = "UNSLOTH_DIFFUSION_WIN_IGPU_COMMIT_CAP"


def _windows_integrated_commit_credit_mib(
    free_mib: int, total_mib: int
) -> Optional[tuple[int, int]]:
    """Windows iGPU (RTX Spark): mem_get_info counts carve-out plus shared RAM, charged to commit 1:1; no reserve here."""
    if sys.platform != "win32":
        return None
    if os.environ.get(_WIN_IGPU_COMMIT_CAP_ENV, "1").strip().lower() in ("0", "false", "no", "off"):
        return None
    try:
        from utils import host_memory
        reading = host_memory.windows_commit_mib()
    except Exception:  # noqa: BLE001
        return None
    if reading is None:
        return None
    available_mib, limit_mib = reading
    capacity = min(int(total_mib), int(limit_mib))
    return min(int(free_mib), int(available_mib), capacity), capacity


def _torch_is_rocm(torch) -> bool:
    """Delegates to LlamaCppBackend so the two agree; version.hip alone misses some ROCm builds."""
    try:
        from core.inference.llama_cpp import LlamaCppBackend
        return LlamaCppBackend._torch_is_rocm(torch)
    except Exception:  # noqa: BLE001 - the answer still has to be right
        return is_rocm_torch(torch)


def _unified_reclaimable_memory_mib(free_mib: int, total_mib: int) -> tuple[int, int]:
    """Credits page cache via MemAvailable, clamped to driver reading and device total; also returns capacity (cgroup LIMIT, not remainder)."""
    available_mib = _available_system_memory_mib()
    cgroup_mib = _cgroup_available_memory_mib()
    if available_mib is None:
        credited = free_mib
    else:
        credited = max(free_mib, min(int(available_mib), total_mib))
    if cgroup_mib is not None and int(cgroup_mib) <= credited:
        # `<=`: the host reading is already cgroup-capped, so equality is normal in a container.
        credited = int(cgroup_mib)
    # Capacity is the cgroup LIMIT, never the remainder, which shrinks as the container fills.
    limit_mib = _cgroup_memory_limit_mib()
    if limit_mib is None:
        capacity = total_mib
    else:
        capacity = min(total_mib, int(limit_mib))
        # Memory above the limit cannot be charged, so it is not free either.
        credited = min(credited, capacity)
    return credited, capacity


def _available_system_memory_mib() -> Optional[int]:
    """Usable host RAM in MiB: system available capped by any enforcing cgroup's headroom."""
    from utils import host_memory
    try:
        from core.inference.llama_cpp import LlamaCppBackend
        return LlamaCppBackend._available_system_memory_mib()
    except Exception:  # noqa: BLE001 - the shared reader still applies the cgroup cap
        return host_memory.usable_mib(_system_memory_mib()[1], _cgroup_available_memory_mib())


def _cgroup_available_memory_mib() -> Optional[int]:
    """What an enforcing cgroup will still let this process charge, else None."""
    from utils import host_memory
    try:
        from core.inference.llama_cpp import LlamaCppBackend
        return LlamaCppBackend._cgroup_available_memory_mib()
    except Exception:  # noqa: BLE001 - read the cgroup directly rather than drop the cap
        try:
            return host_memory.cgroup_headroom_mib()
        except Exception:  # noqa: BLE001 - no readable limit is the same answer as none
            return None


def _cgroup_memory_limit_mib() -> Optional[int]:
    """The capacity an enforcing cgroup allows, else None. Not the remainder above."""
    from utils import host_memory
    try:
        from core.inference.llama_cpp import LlamaCppBackend
        return LlamaCppBackend._cgroup_memory_limit_mib()
    except Exception:  # noqa: BLE001 - read the cgroup directly rather than drop the cap
        try:
            return host_memory.cgroup_limit_mib()
        except Exception:  # noqa: BLE001 - no readable limit is the same answer as none
            return None


def _host_ram_capacity_mib() -> Optional[int]:
    """Host RAM this process may ever charge, in MiB: system total capped by any cgroup limit."""
    from utils import host_memory
    return host_memory.usable_mib(_system_memory_mib()[0], _cgroup_memory_limit_mib())


def _windows_commit_headroom_mib() -> Optional[int]:
    """(CommitLimit - CommitTotal) in MiB on Windows via ``K32GetPerformanceInfo``; 0 when exhausted, None when
    unreadable or not Windows. The diffusion guards' failure mode is commit exhaustion (#13432), which a
    physical `available` reading does not see."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes

        class _PERFORMANCE_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("CommitTotal", ctypes.c_size_t),
                ("CommitLimit", ctypes.c_size_t),
                ("CommitPeak", ctypes.c_size_t),
                ("PhysicalTotal", ctypes.c_size_t),
                ("PhysicalAvailable", ctypes.c_size_t),
                ("SystemCache", ctypes.c_size_t),
                ("KernelTotal", ctypes.c_size_t),
                ("KernelPaged", ctypes.c_size_t),
                ("KernelNonpaged", ctypes.c_size_t),
                ("PageSize", ctypes.c_size_t),
                ("HandleCount", ctypes.c_ulong),
                ("ProcessCount", ctypes.c_ulong),
                ("ThreadCount", ctypes.c_ulong),
            ]

        info = _PERFORMANCE_INFORMATION()
        info.cb = ctypes.sizeof(_PERFORMANCE_INFORMATION)
        # kernel32 exports the K32-prefixed name only; the unprefixed one lives in psapi
        kernel32 = ctypes.WinDLL("kernel32", use_last_error = True)
        if not kernel32.K32GetPerformanceInfo(ctypes.byref(info), info.cb):
            return None
        headroom = (int(info.CommitLimit) - int(info.CommitTotal)) * int(info.PageSize)
        return max(0, headroom // (1024 * 1024))
    except Exception:  # noqa: BLE001
        return None


def _xpu_memory() -> tuple[Optional[int], Optional[int]]:
    try:
        import torch
        mem_get_info = getattr(getattr(torch, "xpu", None), "mem_get_info", None)
        if callable(mem_get_info):
            free, total = mem_get_info()
            return int(free // (1024 * 1024)), int(total // (1024 * 1024))
    except Exception:
        pass
    return None, None


def _system_memory_mib() -> tuple[Optional[int], Optional[int]]:
    """(total, available) host RAM in MiB, via psutil then POSIX sysconf."""
    try:
        import psutil
        vm = psutil.virtual_memory()
        return int(vm.total // (1024 * 1024)), int(vm.available // (1024 * 1024))
    except Exception:
        pass
    try:
        page = os.sysconf("SC_PAGE_SIZE")
        total = os.sysconf("SC_PHYS_PAGES") * page
        avail = os.sysconf("SC_AVPHYS_PAGES") * page
        return int(total // (1024 * 1024)), int(avail // (1024 * 1024))
    except Exception:
        return None, None


def file_size_mib(path: Any) -> Optional[int]:
    """On-disk size of ``path`` in MiB, or None if it can't be stat'd."""
    try:
        from pathlib import Path
        return max(1, int(Path(path).expanduser().stat().st_size // (1024 * 1024)))
    except Exception:
        return None


def safetensors_prefix_mib(path: Any, prefix: str) -> Optional[int]:
    """MiB of the ``prefix*`` tensors, from the safetensors header alone; None if unreadable or unmatched."""
    from .diffusion_component_sizes import entry_nbytes, read_safetensors_header, tensor_entries

    header = read_safetensors_header(path)
    if header is None:
        return None
    try:
        total = 0
        for name, meta in tensor_entries(header):
            if name.startswith(prefix):
                total += entry_nbytes(meta)
    except Exception:  # noqa: BLE001 - not a readable safetensors header
        return None
    return -(-total // (1024 * 1024)) if total > 0 else None


def estimate_gguf_resident_mib(storage_mib: Optional[int]) -> Optional[int]:
    """GGUF weights stay packed, so resident size is about the on-disk size, not unpacked bf16."""
    if storage_mib is None:
        return None
    return int(storage_mib * 1.05)  # margin for allocator + bf16 norms/biases


def estimate_safetensors_dense_mib(
    storage_mib: Optional[int], *, fp8_upcast: bool = False
) -> Optional[int]:
    """Upcast fp8 checkpoints load as bf16 with no quantization_config, so resident size is about 2x."""
    if storage_mib is None:
        return None
    if fp8_upcast:
        return storage_mib * 2
    return storage_mib


# qwen-image-layered's layer_count / layer_resolution (pinned equal by a test; no families import here).
_QWEN_LAYERED_LAYERS = 2
_QWEN_LAYERED_CANVAS = 640


def estimate_image_runtime_mib(
    *,
    width: Optional[int],
    height: Optional[int],
    batch_size: int = 1,
    family: Optional[str] = None,
    condition_pixels: int = 0,
) -> int:
    """Per-call activation / latent headroom for an image gen, scaled by pixel area and batch.
    Distilled / turbo models (few steps, no CFG) need less. ``condition_pixels`` (already weighted)
    join the target's token sequence once per batch image, so they count like target pixels."""
    w = max(64, int(width or DEFAULT_IMAGE_WIDTH))
    h = max(64, int(height or DEFAULT_IMAGE_HEIGHT))
    batch = max(1, int(batch_size or 1))
    cond = max(0, int(condition_pixels or 0))
    if width is None and height is None and "qwen-image-layered" in (family or "").lower():
        # Planning call: reserve what the generation guard charges a decomposition, not one 1024x1024 frame.
        w = h = _QWEN_LAYERED_CANVAS
        cond = (_QWEN_LAYERED_LAYERS + 1) * w * h
    pixel_scale = ((w * h + cond) * batch) / float(DEFAULT_IMAGE_WIDTH * DEFAULT_IMAGE_HEIGHT)
    return max(1024, int(8192 * max(0.25, pixel_scale) * _family_activation_multiplier(family)))


# Pipelines whose denoiser prefills the reference images' K/V once and keeps them for every later step.
_REFERENCE_KV_PIPELINES = frozenset({"Flux2KleinKVPipeline"})
# Measured over the analytic size: A100-40 bf16, FLUX.2 klein 9B KV at 1024x1024 with 1 / 2 / 4 1024x1024 references
# peaked 1.7 / 4.7 / 9.6 GiB over klein 9B on the same render, a slope of ~2.4 GiB per reference against 2.0 analytic.
_REFERENCE_KV_MARGIN = 1.2
# Flux2KleinKVPipeline brings a reference over 1 MP down to 1 MP before encoding it.
_REFERENCE_KV_MAX_PIXELS = 1024 * 1024


def reference_kv_cache_mib(
    pipe: Any,
    images: Any,
    batch_size: int = 1,
) -> int:
    """MiB of the reference K/V cache a prefix-KV pipeline (FLUX.2 klein 9B KV) holds from step 0 to the end of the
    denoise: every reference token's key and value in every double and single block, in the compute dtype, per
    batch image. About 2 KiB per reference pixel in bf16 (32 blocks x 2 x 4096 x 2 bytes / 256 pixels per token).
    0 for any other pipeline, no images, or an unreadable config (the guard then prices as before)."""
    if type(pipe).__name__ not in _REFERENCE_KV_PIPELINES:
        return 0
    try:
        config = getattr(getattr(pipe, "transformer", None), "config", None)
        layers = int(getattr(config, "num_layers", 0) or 0) + int(
            getattr(config, "num_single_layers", 0) or 0
        )
        inner = int(getattr(config, "num_attention_heads", 0) or 0) * int(
            getattr(config, "attention_head_dim", 0) or 0
        )
        if layers <= 0 or inner <= 0:
            return 0
        side = max(1, int(getattr(pipe, "vae_scale_factor", 8) or 8)) * 2
        tokens = 0
        for image in images or ():
            size = getattr(image, "size", None)
            if not size or len(size) != 2:
                continue
            w, h = int(size[0]), int(size[1])
            area = w * h
            if area > _REFERENCE_KV_MAX_PIXELS:
                scale = (_REFERENCE_KV_MAX_PIXELS / float(area)) ** 0.5
                w, h = int(w * scale), int(h * scale)
            tokens += (w // side) * (h // side)
        if tokens <= 0:
            return 0
        dtype = getattr(getattr(pipe, "transformer", None), "dtype", None)
        itemsize = int(getattr(dtype, "itemsize", 0) or 0)
        # Quantized weights still compute (and cache) K/V in the activation dtype: never price under 2 bytes.
        itemsize = max(2, itemsize) if getattr(dtype, "is_floating_point", True) else 2
        cache_bytes = tokens * layers * 2 * inner * itemsize * max(1, int(batch_size or 1))
        return int(cache_bytes * _REFERENCE_KV_MARGIN / float(1 << 20) + 0.5)
    except Exception:  # noqa: BLE001 - a broken probe prices nothing extra, as before this term existed
        return 0


# A transformer ControlNet's forward peaks at two copies of every block's output, at the output's own sequence length.
# RTX 4060 Ti, FLUX.1 dev (Q4 GGUF and bnb 4-bit) with the 15-block union ControlNet streaming, 1024x1024: the steps
# peak at 2718 MiB against 486 without it, 1944 of them its prefetch window. Two copies are 810 MiB.
_CONTROLNET_COPIES = 2
_CONTROLNET_MARGIN = 1.2
_CONTROLNET_TEXT_TOKENS = 512


def controlnet_denoise_mib(
    pipe: Any,
    width: Optional[int],
    height: Optional[int],
    batch_size: int = 1,
) -> Optional[int]:
    """MiB a transformer ControlNet adds to the denoise, its streamed weights excluded: it joins no second picture to
    the sequence and decodes nothing. None for a U-Net's ControlNet or an unreadable config."""
    try:
        model = pipe.controlnet
        config = model.config
        blocks = int(getattr(config, "num_layers", 0) or 0) + int(
            getattr(config, "num_single_layers", 0) or 0
        )
        inner = int(getattr(config, "num_attention_heads", 0) or 0) * int(
            getattr(config, "attention_head_dim", 0) or 0
        )
        if blocks <= 0 or inner <= 0:
            return None
        w = max(64, int(width or DEFAULT_IMAGE_WIDTH))
        h = max(64, int(height or DEFAULT_IMAGE_HEIGHT))
        tokens = -(-w // 16) * -(-h // 16) + _CONTROLNET_TEXT_TOKENS
        itemsize = max(2, int(getattr(getattr(model, "dtype", None), "itemsize", 0) or 0))
        held = (
            _CONTROLNET_COPIES * blocks * tokens * inner * itemsize * max(1, int(batch_size or 1))
        )
        return int(held * _CONTROLNET_MARGIN / float(1 << 20) + 0.5)
    except Exception:  # noqa: BLE001 - unknown: the guard charges a whole picture, as before
        return None


FLUX3_TOKEN_PRICED_ENV = "UNSLOTH_DIFFUSION_FLUX3_TOKEN_PRICED"
# FLUX.3 Klein conditioned denoise on CUDA 8.x: MiB of allocated peak above baseline per 1024 sequence tokens, worst
# over speed off/default, L4 + A100-40, 2048x2048 with 0/4/6/10 refs. dense (bf16/fp16): 105.6-115.7; quantized (int8
# compiled, the only quantized tier measured): 62.9-75.6. B200 eager reads ~220 per 1k tokens: not covered.
_FLUX3_SM8X_DENOISE_MIB_PER_KTOKEN = {"dense": 116.0, "quantized": 76.0}
_FLUX3_TOKEN_MARGIN = 1.25
# Text tokens always charged; FLUX.3's window grows with the prompt (max_sequence_length 8192), so a longer prompt
# is priced from its UTF-8 length: at most one token per 2 bytes plus 64 for the chat template (L4 runs used 80).
_FLUX3_TEXT_TOKENS = 512

_FLUX3_PATCH_PIXELS = 16
_FLUX3_REFERENCE_TOKENS = (1024 // _FLUX3_PATCH_PIXELS) ** 2


def flux3_prompt_tokens(prompt_bytes: Optional[int]) -> int:
    """Conservative FLUX.3 text-token count for a prompt of ``prompt_bytes`` UTF-8 bytes, never under 512."""
    return max(_FLUX3_TEXT_TOKENS, int(prompt_bytes or 0) // 2 + 64)


def flux3_conditioned_denoise_mib(
    *,
    width: Optional[int],
    height: Optional[int],
    references: int,
    batch_size: int = 1,
    dense: bool,
    capability: Optional[tuple],
    rocm: bool = False,
    text_tokens: Optional[int] = None,
) -> Optional[int]:
    """Token-priced FLUX.3 edit denoise MiB, margin included. None (flat estimate stands) without references, off CUDA
    8.x, on ROCm, or with ``UNSLOTH_DIFFUSION_FLUX3_TOKEN_PRICED=0``: the rate was measured on L4 / A100-40 only."""
    try:
        refs = int(references or 0)
        if refs <= 0 or rocm or _env_off(FLUX3_TOKEN_PRICED_ENV):
            return None
        if not capability or int(capability[0]) != 8:
            return None
        rate = _FLUX3_SM8X_DENOISE_MIB_PER_KTOKEN["dense" if dense else "quantized"]
        if rate <= 0:
            return None
        w = max(64, int(width or DEFAULT_IMAGE_WIDTH))
        h = max(64, int(height or DEFAULT_IMAGE_HEIGHT))
        tokens = (
            (w // _FLUX3_PATCH_PIXELS) * (h // _FLUX3_PATCH_PIXELS)
            + refs * _FLUX3_REFERENCE_TOKENS
            + max(_FLUX3_TEXT_TOKENS, int(text_tokens or 0))
        )
        batch = max(1, int(batch_size or 1))
        return int(math.ceil(tokens / 1024.0 * rate * _FLUX3_TOKEN_MARGIN * batch))
    except Exception:  # noqa: BLE001 - unknown keeps the flat estimate
        return None


def estimate_video_runtime_mib(
    *, width: Optional[int], height: Optional[int], num_frames: Optional[int]
) -> int:
    """VAE decode is the video peak: decoded frames times 3 for intermediates and export."""
    w = max(64, int(width or 768))
    h = max(64, int(height or 512))
    frames = max(1, int(num_frames or 121))
    decoded_mib = (frames * w * h * 3 * 4) / float(1024 * 1024)
    return max(3072, int(4096 + 3.0 * decoded_mib))


@dataclass(frozen = True)
class CalibratedImageActivation:
    """MiB above the resident weights, margin included: each phase at 1024x1024, then the 2048x2048 worst case."""

    text_encoder_mib: int
    denoise_mib: int
    decode_mib: int
    tiled_decode_mib: int
    max_canvas_mib: int
    resident_only: bool = False

    def headroom(self, tiled: bool) -> int:
        return max(
            self.text_encoder_mib,
            self.denoise_mib,
            self.tiled_decode_mib if tiled else self.decode_mib,
        )


# NVIDIA worst case per (off / eager / default, max) tier; U-Nets unlisted (cannot stream encoders).
_ACTIVATION_MARGIN = 1.2
_MEASURED_IMAGE_ACTIVATION_MIB: dict[
    str, tuple[tuple[int, int, int, int, int], tuple[int, int, int, int, int]]
] = {
    # Text encoder, denoise, untiled/tiled decode at 1024x1024; max at 2048x2048; Qwen tiles are 512 px.
    "qwen-image-2.1": ((1_849, 666, 7_648, 1_697, 2_479), (1_849, 2_489, 7_648, 1_697, 9_602)),
    "flux.1": ((288, 892, 2_666, 2_456, 2_674), (288, 892, 2_666, 2_456, 2_674)),
    "flux.2-klein": ((1_516, 1_160, 2_645, 2_456, 3_876), (1_516, 1_205, 2_677, 2_456, 3_924)),
    # FLUX.3 Klein (distilled, no CFG), measured B200 bf16, 1024^2 t2i: TE 301 MiB at a ~560-token window, denoise eager
    # 594 bf16 / 901 int8 / 850 fp8, compiled 543-676 (int8 / fp8, regional dynamic=True), untiled AutoencoderKLFlux2
    # decode 2_437. Tiled decode is unmeasured (flux.2-klein's same VAE reads 2_456): capped at the untiled figure, which
    # a tiled decode cannot exceed. The compiled tier keeps the eager 901 rather than its measured 543-676, since the
    # table's tiers may only grow with speed. The 2048^2 column is max(denoise eager fp8 3_359, tiled decode) since the
    # untiled 2048 decode is 9_738. References are charged through ``condition_pixel_weight``. The base (CFG) is
    # unmeasured and keeps the flat estimate.
    "flux.3-klein": ((301, 901, 2_437, 2_437, 3_359), (301, 901, 2_437, 2_437, 3_359)),
    # FLUX.3 Klein base, B200 bf16: per column the larger of Klein and base (same DiT / VAE, one Flux2 formula in ComfyUI).
    "flux.3-klein-base": ((301, 901, 2_512, 2_512, 3_359), (301, 901, 2_512, 2_512, 3_359)),
    # MOSS-Image SFT, B200 bf16 measurements; both tiers take the eager worst.
    "moss-image": ((1_940, 528, 3_666, 3_662, 3_750), (1_940, 528, 3_666, 3_662, 3_750)),
    "z-image": ((744, 1_199, 2_666, 2_456, 4_327), (744, 1_271, 2_669, 2_456, 4_327)),
    # SDXL base, T4 fp16, 1024 (2048 tiled decode 2_455; untiled 7_706 left to the OOM retry); compiled unmeasured.
    "sdxl": ((9, 327, 2_434, 2_434, 2_455), (9, 327, 2_434, 2_434, 2_455)),
    # Lumina-Image-2.0, worst per column over tiers / A100 / L4; decode = the first compiled-tier decode (cudnn workspace).
    "lumina-2": ((1_130, 486, 4_497, 4_497, 4_497), (1_130, 486, 4_497, 4_497, 4_497)),
}
# U-Nets cannot stream encoders on group tiers: the measurement only decides all-resident vs whole-module offload.
_RESIDENT_ONLY_CALIBRATED = frozenset({"sdxl"})
# A plain bf16 denoiser keeps the whole-module tier the flat plan would take over the measured resident-transformer
# tier: Lumina-2's encoder is as large as its DiT, and streaming it per prompt was 1% slower per render (L4, 16 GiB).
_CALIBRATED_KEEPS_WHOLE_MODULE = frozenset({"lumina-2"})


def _resident_only_hint(family: Optional[str]) -> bool:
    parts = str(family or "").split()
    return bool(parts) and parts[0] in _RESIDENT_ONLY_CALIBRATED


def calibrated_image_activation(
    family: Optional[str],
    *,
    max_speed: bool = True,
    compute_bytes: int = 2,
) -> Optional[CalibratedImageActivation]:
    """``compute_bytes`` 4 (float32 compute) scales every column 2x, only for ``FP32_CALIBRATED_FAMILIES``: the
    tables were measured at 16-bit, and every other fp32-promoted family keeps the flat estimate (None)."""
    measured = _MEASURED_IMAGE_ACTIVATION_MIB.get(str(family or ""))
    if measured is None:
        return None
    widen = 1.0
    if int(compute_bytes or 2) > 2:
        if not fp32_calibrated(family):
            return None
        widen = int(compute_bytes) / 2.0
    return CalibratedImageActivation(
        *(int(v * _ACTIVATION_MARGIN * widen) for v in measured[1 if max_speed else 0]),
        resident_only = str(family or "") in _RESIDENT_ONLY_CALIBRATED,
    )


# fp16-only GPUs: price float32 compute at 2x the 16-bit table (FLUX.3 T4 peaks measured below that); without it the
# flat 8 GiB estimate streams even a 3.5 GiB GGUF denoiser through pageable host memory.
FP32_CALIBRATED_ENV = "UNSLOTH_DIFFUSION_FP32_CALIBRATED"
FP32_CALIBRATED_FAMILIES = frozenset({"flux.3-klein", "flux.3-klein-base"})


def fp32_calibrated(family: Optional[str]) -> bool:
    return str(family or "") in FP32_CALIBRATED_FAMILIES and not _env_off(FP32_CALIBRATED_ENV)


# ComfyUI's minimum_inference_memory() (comfy/model_management.py); activations are priced separately here.
COMFY_MIN_INFERENCE_MIB = 800
COMFY_EXTRA_RESERVED_MIB = 400
COMFY_EXTRA_RESERVED_WINDOWS_MIB = 600
COMFY_EXTRA_RESERVED_WINDOWS_BIG_CARD_MIB = 100
# Placements measured on T4 / 8-16 GB cards are tuned against 2 GiB; ComfyUI's 1.2 GiB alone flips them.
DISCRETE_RESERVE_FLOOR_MIB = 2048


def comfy_min_inference_mib(total_mib: Optional[int] = None) -> int:
    """ComfyUI's ``minimum_inference_memory()`` in MiB: 1200 on Linux, 1400 / 1500 (card above 15 GiB) on Windows."""
    if sys.platform != "win32":
        return COMFY_MIN_INFERENCE_MIB + COMFY_EXTRA_RESERVED_MIB
    extra = COMFY_EXTRA_RESERVED_WINDOWS_MIB
    if int(total_mib or 0) > 15 * 1024:
        extra += COMFY_EXTRA_RESERVED_WINDOWS_BIG_CARD_MIB
    return COMFY_MIN_INFERENCE_MIB + extra


def discrete_reserve_mib(total_mib: Optional[int] = None) -> int:
    """A discrete card's fixed reserve: ComfyUI's, floored at 2 GiB."""
    return max(DISCRETE_RESERVE_FLOOR_MIB, comfy_min_inference_mib(total_mib))


_ROCM_APU_POOL = "rocm_apu_pool"


def _reserve_mib(memory_kind: str, base: int) -> int:
    if memory_kind == METAL_WORKING_SET:
        # Only other apps' growth during the load: the working set already sits below RAM. At least as strict as
        # llama.cpp (_APPLE_UNIFIED_MEMORY_FRACTION), which keeps 15% of the lower of available RAM and working set.
        return int(base * 0.15)
    if memory_kind == "unified_memory":
        return max(2048, int(base * 0.20))  # OS + CPU share this pool
    if memory_kind == "system_memory":
        return max(1024, int(base * 0.10))
    if memory_kind == _ROCM_APU_POOL:
        # APU amdgpu GTT pool, RAM covers the OS: CPU-shared, so it keeps the uncapped 10%.
        return max(2048, int(base * 0.10))
    # Fixed, not a share: a capped 10% kept 2.4-4 GiB idle on 24-40 GiB cards.
    return discrete_reserve_mib(base)


def _rocm_linux_apu_os_room_outside_pool(
    memory: DeviceMemory, available_mib: Optional[int] = None
) -> bool:
    """Linux ROCm APU whose RAM outside the pool covers the OS reserve (amdgpu GTT cap is below RAM,
    so 20% reserves twice); not Windows (HIP over-reports free, #7072); unknown is False.
    ``available_mib``: the RAM to judge by, instead of what is available now."""
    if (
        memory.memory_kind != "unified_memory"
        or str(getattr(memory, "device", None) or "").split(":")[0] != "cuda"
        or not sys.platform.startswith("linux")
        or memory.free_mib is None
    ):
        return False
    torch = sys.modules.get("torch")
    if torch is None or not _torch_is_rocm(torch):
        return False
    available = _available_system_memory_mib() if available_mib is None else available_mib
    if available is None:
        return False
    os_reserve = _reserve_mib("unified_memory", memory.total_mib or memory.free_mib)
    return int(available) - int(memory.free_mib) >= os_reserve


def _budget_reserve_kind(memory: DeviceMemory) -> str:
    if getattr(memory, "metal_working_set_mib", None) is not None:
        return METAL_WORKING_SET
    return _ROCM_APU_POOL if _rocm_linux_apu_os_room_outside_pool(memory) else memory.memory_kind


_LOAD_BUDGET_FRACTIONS: dict[str, float] = {}
_LOAD_BUDGET_LOCK = threading.Lock()
_BUDGET_SCOPE: contextvars.ContextVar[Optional[tuple]] = contextvars.ContextVar(
    "unsloth_vram_budget_scope", default = None
)
_UPCOMING_LOAD_FRACTION: contextvars.ContextVar[Optional[float]] = contextvars.ContextVar(
    "unsloth_vram_budget_upcoming_load", default = None
)


def _live_vram_budget_fraction() -> float:
    from utils.vram_budget_settings import get_vram_budget_fraction
    return float(get_vram_budget_fraction())


def _vram_budget_fraction() -> float:
    """The fraction the reserve readers charge."""
    scope = _BUDGET_SCOPE.get()
    with _LOAD_BUDGET_LOCK:
        if scope is not None and scope[0] == "load" and scope[2] is not None:
            return float(scope[2])
        if scope is not None and scope[1] in _LOAD_BUDGET_FRACTIONS:
            return _LOAD_BUDGET_FRACTIONS[scope[1]]
        if scope is None:
            upcoming = _UPCOMING_LOAD_FRACTION.get()
            if upcoming is not None:
                return float(upcoming)
        pinned = tuple(_LOAD_BUDGET_FRACTIONS.values())
    return min(pinned) if pinned else _live_vram_budget_fraction()


def vram_budget_scope(owner: str, *, load: bool = False) -> Callable:
    """Decorator: run a backend load (snapshots the live Budget) or generation under ``owner``'s budget scope."""

    def wrap(fn: Callable) -> Callable:
        @functools.wraps(fn)
        def scoped(*args: Any, **kwargs: Any) -> Any:
            outer = _BUDGET_SCOPE.get()
            if load and outer is not None and outer[0] == "load" and outer[1] == owner:
                return fn(*args, **kwargs)
            if load:
                fraction: Optional[float] = _UPCOMING_LOAD_FRACTION.get()
                if fraction is None:
                    try:
                        fraction = _live_vram_budget_fraction()
                    except Exception:  # noqa: BLE001 - settings are a convenience; a load must never fail on them
                        fraction = None
                scope = ("load", owner, fraction)
            else:
                scope = ("generate", owner, None)
            token = _BUDGET_SCOPE.set(scope)
            try:
                return fn(*args, **kwargs)
            finally:
                _BUDGET_SCOPE.reset(token)

        return scoped

    return wrap


def snapshot_upcoming_load_budget() -> Optional[float]:
    """Snapshot the live VRAM Budget for the load this request is preparing, before it ranks GPUs, so the ranking, the plan and the load itself agree."""
    fraction = _UPCOMING_LOAD_FRACTION.get()
    if fraction is not None:
        return fraction
    try:
        fraction = _live_vram_budget_fraction()
    except Exception:  # noqa: BLE001
        return None
    _UPCOMING_LOAD_FRACTION.set(fraction)
    return fraction


@contextlib.contextmanager
def upcoming_load_budget() -> Iterator[Optional[float]]:
    """``snapshot_upcoming_load_budget`` for a block only (a ranking helper that runs outside a request's own context)."""
    if _UPCOMING_LOAD_FRACTION.get() is not None:
        yield _UPCOMING_LOAD_FRACTION.get()
        return
    try:
        fraction: Optional[float] = _live_vram_budget_fraction()
    except Exception:  # noqa: BLE001
        fraction = None
    token = _UPCOMING_LOAD_FRACTION.set(fraction)
    try:
        yield fraction
    finally:
        _UPCOMING_LOAD_FRACTION.reset(token)


def carry_load_budget(fn: Callable) -> Callable:
    """Wrap a load's worker-thread target so it inherits the fraction the calling load began with."""
    scope = _BUDGET_SCOPE.get()
    fraction = (
        scope[2] if scope is not None and scope[0] == "load" else _UPCOMING_LOAD_FRACTION.get()
    )
    if fraction is None:
        return fn

    @functools.wraps(fn)
    def carried(*args: Any, **kwargs: Any) -> Any:
        token = _UPCOMING_LOAD_FRACTION.set(float(fraction))
        try:
            return fn(*args, **kwargs)
        finally:
            _UPCOMING_LOAD_FRACTION.reset(token)

    return carried


def commit_load_budget_fraction(owner: str) -> None:
    """Publish the fraction ``owner``'s load planned with, alongside its committed state. Never raises."""
    scope = _BUDGET_SCOPE.get()
    fraction = scope[2] if scope is not None and scope[0] == "load" and scope[1] == owner else None
    if fraction is None:
        try:
            fraction = _live_vram_budget_fraction()
        except Exception:  # noqa: BLE001
            return
    with _LOAD_BUDGET_LOCK:
        _LOAD_BUDGET_FRACTIONS[owner] = float(fraction)


def release_load_budget_fraction(owner: str) -> None:
    """Drop ``owner``'s snapshot when its committed pipeline is torn down."""
    with _LOAD_BUDGET_LOCK:
        _LOAD_BUDGET_FRACTIONS.pop(owner, None)


def _user_budget_reserve_mib(base: Optional[int]) -> int:
    """What the user's VRAM Budget setting keeps free of ``base``."""
    if not base or int(base) <= 0:
        return 0
    try:
        from utils.vram_budget_settings import VRAM_FRACTION_DEFAULT
        fraction = _vram_budget_fraction()
    except Exception:  # noqa: BLE001 - settings are a convenience; a load must never fail on them
        return 0
    if not fraction < VRAM_FRACTION_DEFAULT:
        return 0
    return int(base * (1.0 - fraction))


def user_budget_reserve_share() -> float:
    """The share of each card the user's VRAM Budget keeps free."""
    try:
        from utils.vram_budget_settings import VRAM_FRACTION_DEFAULT
        fraction = _vram_budget_fraction()
    except Exception:  # noqa: BLE001 - settings are a convenience; a load must never fail on them
        return 0.0
    return 1.0 - fraction if fraction < VRAM_FRACTION_DEFAULT else 0.0


def user_budget_reserve_bytes(device: Any, total_bytes: Optional[int]) -> int:
    """What the user's VRAM Budget keeps free on ``device`` (``total_bytes`` total), in bytes."""
    kind = str(getattr(device, "type", device) or "").split(":")[0]
    if kind in ("cpu", "mps") or not total_bytes:
        return 0
    try:
        return _user_budget_reserve_mib(int(total_bytes) >> 20) << 20
    except Exception:  # noqa: BLE001
        return 0


def _device_user_budget_reserve_mib(memory: DeviceMemory, base: Optional[int]) -> int:
    """:func:`_user_budget_reserve_mib` for ``memory``, 0 where the LLM path ignores the setting too."""
    backend = str(getattr(memory, "backend", "") or "").split(":")[0]
    if (
        backend in ("mps", "cpu")
        or getattr(memory, "memory_kind", None) == "system_memory"
        or getattr(memory, "metal_working_set_mib", None) is not None
    ):
        return 0
    return _user_budget_reserve_mib(base)


def _planner_reserve_mib(memory: DeviceMemory, base: int) -> int:
    return max(
        _reserve_mib(_budget_reserve_kind(memory), base),
        _device_user_budget_reserve_mib(memory, base),
    )


def _safe_device_budget_mib(memory: DeviceMemory, *, free_adjustment_mib: int = 0) -> Optional[int]:
    """Free memory minus headroom for fragmentation and other tenants; None if free is unknown."""
    if memory.free_mib is None:
        return None
    base = memory.total_mib or memory.free_mib
    return max(0, int(memory.free_mib) + free_adjustment_mib - _planner_reserve_mib(memory, base))


def _fast_device_budget_mib(memory: DeviceMemory) -> Optional[int]:
    """Free memory minus half the standard reserve (min 2 GiB): an explicit ``fast`` offloads only when resident
    would not fit, not to keep ``auto``'s headroom for other tenants."""
    if memory.free_mib is None:
        return None
    base = memory.total_mib or memory.free_mib
    reserve = max(
        2048,
        _reserve_mib(_budget_reserve_kind(memory), base) // 2,
        _device_user_budget_reserve_mib(memory, base),
    )
    return max(0, int(memory.free_mib) - reserve)


def plan_keeps_transformer_resident(plan: Any) -> bool:
    """Whether ``plan`` never moves the denoiser after placement: torchao survives placement, not per-forward hooks."""
    policy = getattr(plan, "offload_policy", OFFLOAD_NONE)
    if policy == OFFLOAD_NONE:
        return True
    return policy == OFFLOAD_GROUP and not bool(getattr(plan, "stream_transformer", True))


PREQUANT_SEED_ON_HOST_ENV = "UNSLOTH_DIFFUSION_PREQUANT_SEED_ON_HOST"


def prequant_seed_device(
    plan: Any,
    device: str,
    scheme: Optional[str] = None,
) -> str:
    """Where a seeded pre-quantized denoiser is materialised: ``device`` when ``plan`` keeps it resident, else "cpu"
    for the schemes measured under offload. Loading it onto the GPU first adds a whole-denoiser spike that left the
    streaming hooks no room for their first block (Qwen-Image-2.1 int8 on 8 GB)."""
    if str(os.environ.get(PREQUANT_SEED_ON_HOST_ENV, "")).strip().lower() in (
        "0",
        "off",
        "false",
        "no",
    ):
        return device
    if plan is None or plan_keeps_transformer_resident(plan):
        return device
    if str(scheme) not in _TORCHAO_GROUP_OFFLOAD_MIN:
        return device
    return "cpu"


# Oldest torchao measured bit-exact under streamed group offload; 0.17 int8 (v1, no copy stream) ran 14x slower.
_TORCHAO_GROUP_OFFLOAD_MIN = {"int8": (0, 18), "fp8": (0, 17)}
# Without install_torchao_v1_int8_pin_ops, fresh torchao 0.17 installs got fp8 when offloading.
INT8_STREAM_TORCHAO17_ENV = "UNSLOTH_DIFFUSION_INT8_STREAM_TORCHAO17"
_TORCHAO17_INT8_STREAM_MIN = (0, 17)


def _int8_tensor_pinnable() -> bool:
    """Whether the installed torchao's ``Int8Tensor`` implements the pin ops the stream needs (0.17+)."""
    try:
        from torchao.quantization.quantize_.workflows.int8 import int8_tensor
        import torch

        table = getattr(int8_tensor.Int8Tensor, "_ATEN_OP_TABLE", None)
        if isinstance(table, dict):
            ops = set()
            for value in table.values():
                ops.update(value.keys() if isinstance(value, dict) else ())
            if ops:
                return (
                    torch.ops.aten._pin_memory.default in ops
                    and torch.ops.aten.is_pinned.default in ops
                )
        return True  # no readable op table: the class exists, which is what 0.17 added
    except Exception:  # noqa: BLE001 - no Int8Tensor: keep the 0.18 floor
        return False


def _int8_stream_floor() -> tuple:
    if str(os.environ.get(INT8_STREAM_TORCHAO17_ENV, "")).strip().lower() in (
        "0",
        "off",
        "false",
        "no",
    ):
        return _TORCHAO_GROUP_OFFLOAD_MIN["int8"]
    if not _int8_tensor_pinnable():
        return _TORCHAO_GROUP_OFFLOAD_MIN["int8"]
    return _TORCHAO17_INT8_STREAM_MIN


_TORCHAO_STREAM_SAFE_CLASSES = frozenset(("Int8Tensor", "Float8Tensor"))
# Before 0.38 diffusers moved only the torchao wrapper, leaving quantised data on the host.
_DIFFUSERS_TORCHAO_GROUP_OFFLOAD_MIN = (0, 38)
_UNSET: Any = object()


def _installed_version(package: str) -> Optional[tuple[int, int]]:
    try:
        import re
        from importlib.metadata import version

        major, minor = re.match(r"(\d+)\.(\d+)", version(package)).groups()
        return int(major), int(minor)
    except Exception:  # noqa: BLE001 - absent / unreadable metadata
        return None


@functools.lru_cache(maxsize = 1)
def _installed_torchao_version() -> Optional[tuple[int, int]]:
    return _installed_version("torchao")


@functools.lru_cache(maxsize = 1)
def _installed_diffusers_version() -> Optional[tuple[int, int]]:
    return _installed_version("diffusers")


def _model_offload_fits_quantised(plan: Any) -> bool:
    """Quantised denoiser and encoders (SUM stands in for the largest) must each fit the budget whole."""
    try:
        est = plan.estimates
        budget = est.get("safe_device_budget_mib")
        model = est.get("model_dense_mib")
        companions = est.get("companion_dense_mib")
        if budget is None or model is None or companions is None:
            return False
        denoiser = max(0, int(model) - int(companions))
        overhead = int(est.get("runtime_headroom_mib") or 0) + int(
            est.get("base_overhead_mib") or 0
        )
        encoders = est.get("text_encoder_dense_mib")
        if encoders is None:
            encoders = companions
        return denoiser + overhead <= int(budget) and int(encoders) <= int(budget)
    except Exception:  # noqa: BLE001 - malformed plan: keep the resident rule
        return False


def _low_vram_whole_module(
    plan: Any,
    reason: str = "the quantised denoiser cannot stream; whole-module offload of every component",
) -> Optional[Any]:
    """The whole-module form of a streamed low_vram plan, or None for any other plan."""
    if (
        getattr(plan, "offload_policy", None) != OFFLOAD_GROUP
        or (getattr(plan, "estimates", None) or {}).get("low_vram_streamed") is None
    ):
        return None
    try:
        return replace(
            plan,
            offload_policy = OFFLOAD_MODEL,
            stream_text_encoders = False,
            stream_transformer = True,
            vae_tiling = True,
            vae_slicing = True,
            reasons = tuple(plan.reasons) + (reason,),
        )
    except Exception:  # noqa: BLE001 - a duck-typed plan keeps the old refusal
        return None


def torchao_offload_plan(
    plan: Any,
    scheme: Optional[str],
    *,
    torchao_version: Any = _UNSET,
    reclaimable_host_mib: int = 0,
    streamed_mib: Optional[int] = None,
    staged: bool = False,
) -> Optional[Any]:
    """Placement a torchao ``scheme`` denoiser survives under ``plan``, or None (sequential offload: never measured).
    ``reclaimable_host_mib``: host RAM the outgoing pipeline frees before this one pins. ``streamed_mib``: what of the
    denoiser streams (``streamed_denoiser_mib``), so a host too small to pin it whole pins that part only. ``staged``:
    a caller that reads the hosted file also takes a stream with no up-front pin."""
    if plan_keeps_transformer_resident(plan):
        return plan
    policy = getattr(plan, "offload_policy", OFFLOAD_NONE)
    if policy == OFFLOAD_MODEL and _model_offload_fits_quantised(plan):
        return plan
    if policy not in (OFFLOAD_MODEL, OFFLOAD_GROUP, OFFLOAD_STREAMING):
        return None
    streams = torchao_scheme_streams(scheme, torchao_version = torchao_version)
    whole_pin = streams and _torchao_stream_pinnable(plan, reclaimable_host_mib)
    if streams and not whole_pin and _streamed_part_pinnable(streamed_mib, reclaimable_host_mib):
        return _partial_pin_plan(plan if policy != OFFLOAD_MODEL else torchao_streaming_plan(plan))
    if not whole_pin and not (
        streams and staged and _torchao_stream_stageable(plan, reclaimable_host_mib)
    ):
        # low_vram streams by default; a scheme that cannot stream keeps the whole-module tier it had before.
        whole = _low_vram_whole_module(plan)
        if whole is not None and _model_offload_fits_quantised(whole):
            return whole
        if not (streams and staged and _plan_on_discrete_cuda(plan) and torchao_stream_unpinned()):
            return None
        return _partial_pin_plan(plan if policy != OFFLOAD_MODEL else torchao_streaming_plan(plan))
    if policy != OFFLOAD_MODEL:
        return plan
    return torchao_streaming_plan(plan)


# "0": torchao denoisers stream only from pinned blocks; a host that cannot pin them loads the bf16 shards.
STAGED_TORCHAO_STREAM_ENV = "UNSLOTH_DIFFUSION_STAGED_TORCHAO_STREAM"


def torchao_stream_staged() -> bool:
    """Whether torchao denoiser blocks may stream from pageable host memory: the block prefetcher copies each one
    through its bounded pinned window (``GroupPrefetcher._bound_staging``), as it does for the bf16 blocks loaded
    otherwise, which are twice the bytes. Only on WSL2 with an NVIDIA card, for what it does not let Studio pin."""
    if (
        _env_off(STAGED_TORCHAO_STREAM_ENV)
        or _env_off(GROUP_OFFLOAD_PIN_ENV)
        or not _streaming_prefetch_enabled()
        or not host_pinning_allowed()
    ):
        return False
    from .diffusion_offload_prefetch import async_prefetch_enabled

    return async_prefetch_enabled() and _is_wsl2_nvidia()


def torchao_stream_unpinned(device: Any = None) -> bool:
    if (
        _is_wsl2()
        or _env_off(STAGED_TORCHAO_STREAM_ENV)
        or _env_off(PARTIAL_DENOISER_PIN_ENV)
        or (os.environ.get(GROUP_OFFLOAD_PIN_ENV) or "").strip()
        or _pinned_memory_capped()
        or not _streaming_prefetch_enabled()
        or not host_pinning_allowed(device)
    ):
        return False
    from .diffusion_offload_prefetch import async_prefetch_enabled

    torch = sys.modules.get("torch")
    return async_prefetch_enabled() and not (torch is not None and is_rocm_torch(torch))


def _plan_on_discrete_cuda(plan: Any) -> bool:
    memory = getattr(plan, "device_memory", None)
    return getattr(memory, "device", None) == "cuda" and not getattr(memory, "is_unified", False)


def _torchao_stream_pinnable(plan: Any, reclaimable_host_mib: int = 0) -> bool:
    """Lazy pinning refuses torchao and the stream-free fallback ran ~35x slower, so require an up-front pin."""
    forced = str(os.environ.get(GROUP_OFFLOAD_PIN_ENV, "")).strip().lower()
    if forced in ("0", "off", "false", "no"):
        return False
    if forced in ("1", "on", "true", "yes"):
        return True
    if _pinned_memory_capped():
        return False
    try:
        est = plan.estimates
        denoiser = int(est["model_dense_mib"]) - int(est["companion_dense_mib"])
    except Exception:  # noqa: BLE001 - an unsized plan cannot prove the pin fits
        return False
    budget = _pin_budget_after_unload_mib(reclaimable_host_mib)
    return budget is not None and 0 <= denoiser <= budget


def dense_denoiser_exceeds_host_ram(
    plan: Any,
    int8_mib: int,
    reclaimable_host_mib: int = 0,
) -> bool:
    """Whether the 16-bit denoiser of ``plan`` leaves the card and is larger than the free host RAM (parts of it are
    then read from the disk in every step), while its int8 build of ``int8_mib`` can be page-locked. Encoders that also
    leave the card count when they can be locked. RAM that holds the weights unlocked is no reason: 16 bits is as fast
    as int8 there. An unsized plan answers False."""
    if plan is None or plan_keeps_transformer_resident(plan):
        return False
    try:
        if plan.device_memory.is_unified or _model_offload_fits_quantised(plan):
            return False
        est = plan.estimates
        companions = int(est["companion_dense_mib"])
        denoiser = int(est["model_dense_mib"]) - companions
        lockable = _pin_budget_after_unload_mib(reclaimable_host_mib)
        free = _pin_available_mib(int(_available_system_memory_mib())) + int(reclaimable_host_mib)
    except Exception:  # noqa: BLE001 - unsized: nothing shows that the disk is read
        return False
    if denoiser <= 0 or lockable is None or int8_mib > lockable:
        return False
    beside = companions if plan.offload_policy != OFFLOAD_GROUP and companions <= lockable else 0
    return denoiser + beside > free


def _torchao_stream_stageable(plan: Any, reclaimable_host_mib: int = 0) -> bool:
    """``torchao_stream_staged``, and the pageable host copy fits the same share of free host RAM a pin has to fit."""
    if not torchao_stream_staged():
        return False
    try:
        est = plan.estimates
        denoiser = int(est["model_dense_mib"]) - int(est["companion_dense_mib"])
    except Exception:  # noqa: BLE001 - an unsized plan cannot prove the copy fits
        return False
    budget = _pin_budget_after_unload_mib(reclaimable_host_mib, pageable = True)
    return budget is not None and 0 <= denoiser <= budget


# "0": a torchao denoiser streams only when host RAM holds a pinned copy of all of it, resident blocks included.
PARTIAL_DENOISER_PIN_ENV = "UNSLOTH_DIFFUSION_PARTIAL_DENOISER_PIN"
_PARTIAL_PIN_ESTIMATE = "partial_denoiser_pin"
_PARTIAL_PIN_ATTR = "_unsloth_partial_denoiser_pin"
# Prefetch window over the int8 denoiser: 625 of 6922 MiB (Qwen-Image-2.1), 703 of 6144 (FLUX.3 klein); rounded up.
_STREAM_WINDOW_SHARE = 0.12


def streamed_denoiser_mib(
    plan: Any,
    family: Optional[str],
    speed_mode: Optional[str],
    *,
    margin_mib: int = 0,
) -> Optional[int]:
    """MiB of ``plan``'s quantised denoiser that stream every step once ``refine_plan_from_loaded_weights`` keeps what
    the card holds, priced from the same measured peak; None where that placement does not run or nothing measured the
    family. ``margin_mib``: VRAM other programs may take before the load."""
    try:
        memory = plan.device_memory
        policy = plan.offload_policy
        if (
            _env_off(PARTIAL_RESIDENT_ENV)
            or getattr(plan, "requested_mode", None) != MEMORY_MODE_AUTO
            or memory.is_unified
            or getattr(memory, "device", None) != "cuda"
            or memory.free_mib is None
            or not (
                policy in (OFFLOAD_MODEL, OFFLOAD_STREAMING)
                or (policy == OFFLOAD_GROUP and bool(getattr(plan, "stream_text_encoders", False)))
            )
        ):
            return None
        est = plan.estimates
        companions = int(est["companion_dense_mib"])
        denoiser = int(est["model_dense_mib"]) - companions
        other = companions - int(est["text_encoder_dense_mib"])
        headroom = measured_image_runtime_mib(family, speed_mode or "default", phase_seeds = True)
        if headroom is None or denoiser <= 0 or other < 0:
            return None
        memory = replace(memory, free_mib = max(0, int(memory.free_mib) - int(margin_mib)))
        if _resident_dit_fits(memory, denoiser, headroom, other):
            return 0
        window = int(denoiser * _STREAM_WINDOW_SHARE)
        return max(0, denoiser - _streamed_dit_room_mib(memory, headroom, other, window))
    except Exception:  # noqa: BLE001 - an unsized plan keeps the whole-pin rule
        return None


def _partial_denoiser_pin_supported(device: Any = None) -> bool:
    """Linux only (``_fast_pin_supported``): there the resident blocks' host copy is the checkpoint's file mapping,
    which the kernel drops under pressure; elsewhere it would be a second copy in RAM. Not WSL2: what it cannot pin
    streams pageable (``torchao_stream_staged``)."""
    return (
        not _env_off(PARTIAL_DENOISER_PIN_ENV)
        and not _env_off(LATE_DENOISER_PIN_ENV)
        and not _env_off(PARTIAL_ENCODER_PIN_ENV)
        and not (os.environ.get(GROUP_OFFLOAD_PIN_ENV) or "").strip()
        and not _is_wsl2()
        and _fast_pin_supported(device)
    )


def _streamed_part_pinnable(streamed_mib: Optional[int], reclaimable_host_mib: int = 0) -> bool:
    if streamed_mib is None or not _partial_denoiser_pin_supported():
        return False
    budget = _pin_budget_after_unload_mib(reclaimable_host_mib)
    return budget is not None and int(streamed_mib) <= budget


# "0": only a load planned that way pins just the streamed part of a torchao denoiser.
LATE_PARTIAL_PIN_ENV = "UNSLOTH_DIFFUSION_LATE_PARTIAL_DENOISER_PIN"


# What the first pictures take on top of the loaded model (about 2 GiB, Qwen-Image int8).
_FIRST_RENDER_HOST_MIB = 2560
_LATE_PARTIAL_PIN_ATTR = "_unsloth_late_partial_denoiser_pin"


def _late_partial_pin_enabled() -> bool:
    return not _env_off(LATE_PARTIAL_PIN_ENV)


def _first_render_reserve_mib(pipe: Any) -> int:
    """MiB a load that found less RAM than planned leaves unpinned beside the reserve, for its first picture."""
    return _FIRST_RENDER_HOST_MIB if getattr(pipe, _LATE_PARTIAL_PIN_ATTR, False) else 0


def _partial_pin_plan(plan: Any) -> Any:
    return replace(
        plan,
        estimates = {**plan.estimates, _PARTIAL_PIN_ESTIMATE: True},
        reasons = tuple(plan.reasons)
        + (
            "host RAM pins at most the transformer blocks that stream; the others stay file-mapped",
        ),
    )


def plan_pins_streamed_part(plan: Any) -> bool:
    return bool((getattr(plan, "estimates", None) or {}).get(_PARTIAL_PIN_ESTIMATE))


def _mark_partial_denoiser_pins(
    pipe: Any,
    modules: Iterable[Any],
    device: Any,
    resident_mib: Optional[int] = None,
) -> bool:
    """Mark torchao denoisers that host RAM cannot pin whole by now for a late pin of their streamed groups. The plan
    may have promised a whole pin: int8 weights built during the load then hold RAM themselves. RAM must then pin
    the part beyond ``resident_mib``, and there must be one. Decided once per apply: the unstreamed fallback of
    ``_torchao_group_offload_kwargs`` took about twice as long per picture (Qwen-Image, 16 GB card)."""
    modules = list(modules)
    planned = getattr(pipe, _PARTIAL_PIN_ATTR, False)
    # the retry after an out-of-memory error applies again with other sizes
    for module in modules:
        module.__dict__.pop(_PARTIAL_PIN_ATTR, None)
    if getattr(pipe, _LATE_PARTIAL_PIN_ATTR, False):
        setattr(pipe, _LATE_PARTIAL_PIN_ATTR, False)
    if (
        not modules
        or not (_partial_denoiser_pin_supported(device) or torchao_stream_unpinned(device))
        or not (planned or _late_partial_pin_enabled())
    ):
        return False
    if not all(
        (classes := _torchao_weight_classes(m)) and classes <= _TORCHAO_STREAM_SAFE_CLASSES
        for m in modules
    ):
        return False
    budget = _pin_budget_mib()
    if budget is None or sum(_module_pin_mib(m) for m in modules) <= budget:
        return False
    if not planned and (
        _partial_pin_share_mib(modules, resident_mib) > budget
        or int(resident_mib or 0) >= sum(_module_weight_mib(m) for m in modules)
    ):
        return False
    for module in modules:
        module.__dict__[_PARTIAL_PIN_ATTR] = True
    if not planned:
        setattr(pipe, _LATE_PARTIAL_PIN_ATTR, True)
    return True


def _module_weight_mib(module: Any) -> int:
    return sum(n for t in _unique_tensors(module) for n in _storage_nbytes(t)) >> 20


def _partial_pin_share_mib(modules: Iterable[Any], resident_mib: Optional[int]) -> int:
    return max(0, sum(_module_pin_mib(m) for m in modules) - int(resident_mib or 0))


def _idle_pinned_pool_mib() -> int:
    """MiB of page-locked staging blocks torch's host allocator keeps for reuse; an unload empties that pool."""
    try:
        import torch

        if not torch.cuda.is_initialized():
            return 0
        # exact on torch 2.13+; 2.10 to 2.12 leave released blocks in active_bytes (credits less), older has no such key
        stats = torch.cuda.host_memory_stats()
        idle = int(stats["allocated_bytes.current"]) - int(stats["active_bytes.current"])
        return max(0, idle) >> 20
    except Exception:  # noqa: BLE001 - unreadable: credit nothing
        return 0


def pipeline_host_mib(pipe: Any) -> int:
    """Host MiB an unload of ``pipe`` hands back: its components' weights and the staging pool their onloads filled."""
    if pipe is None:
        return 0
    total = 0
    try:
        import torch

        components = dict(getattr(pipe, "components", None) or {})
        if getattr(pipe, "_unsloth_h3_te_fill", None) is not None:
            # off the pipe between prompts; layers without a host copy are file-mapped (undetectable off Linux)
            copied = [
                layer
                for streamer in list(pipe._unsloth_h3_streamers)
                for layer in getattr(streamer, "_unsloth_host_copies", ())
            ]
            components["text_encoder"] = torch.nn.ModuleList(copied)
        for module in components.values():
            if hasattr(module, "parameters"):
                total += _module_host_mib_on_cpu(module)
        # MemAvailable already counts file-mapped weights as free: crediting them again promised RAM twice.
        from .video_load_host_ram import mapped_host_mib

        total = max(0, total - mapped_host_mib(components))
    except Exception:  # noqa: BLE001 - unsizeable: credit nothing
        return 0
    return total + _idle_pinned_pool_mib()


def _module_host_mib_on_cpu(module: Any) -> int:
    try:
        seen: set[int] = set()
        nbytes = 0
        for tensor in (*module.parameters(), *module.buffers()):
            if id(tensor) in seen or getattr(tensor, "device", None) is None:
                continue
            seen.add(id(tensor))
            if tensor.device.type == "cpu":
                nbytes += sum(_storage_nbytes(tensor))
        return nbytes >> 20
    except Exception:  # noqa: BLE001
        return 0


def torchao_survives_plan(
    plan: Any,
    scheme: Optional[str],
    *,
    torchao_version: Any = _UNSET,
    reclaimable_host_mib: int = 0,
    streamed_mib: Optional[int] = None,
    staged: bool = False,
) -> bool:
    return (
        torchao_offload_plan(
            plan,
            scheme,
            torchao_version = torchao_version,
            reclaimable_host_mib = reclaimable_host_mib,
            streamed_mib = streamed_mib,
            staged = staged,
        )
        is not None
    )


def torchao_scheme_streams(scheme: Optional[str], *, torchao_version: Any = _UNSET) -> bool:
    floor = _TORCHAO_GROUP_OFFLOAD_MIN.get(str(scheme))
    if floor is None:
        return False
    if str(scheme) == "int8":
        floor = _int8_stream_floor()
    diffusers_version = _installed_diffusers_version()
    if diffusers_version is None or diffusers_version < _DIFFUSERS_TORCHAO_GROUP_OFFLOAD_MIN:
        return False
    version = _installed_torchao_version() if torchao_version is _UNSET else torchao_version
    return version is not None and tuple(version)[:2] >= floor


def torchao_streaming_plan(plan: Any) -> Any:
    return replace(
        plan,
        offload_policy = OFFLOAD_STREAMING,
        reasons = tuple(plan.reasons)
        + (
            "the quantised transformer or a text encoder does not fit the device budget whole; streaming "
            "transformer blocks and text-encoder layers",
        ),
    )


CARD_OOM_RETRY_ENV = "UNSLOTH_DIFFUSION_CARD_OOM_RETRY"
CARD_OOM_REASON = (
    "the graphics card ran out of memory while the quantised denoiser loaded, so the same file was loaded again with "
    "offloading"
)


def card_oom_retry_enabled() -> bool:
    return not _env_off(CARD_OOM_RETRY_ENV)


def card_oom_offload_plan(plan: Any, target: Any) -> Optional[Any]:
    """``plan`` (priced again on the memory free now) with the denoiser off the card, for the one retry of a quantised
    file that did not fit. None where nothing can be offloaded. A two-card or resident plan becomes the streaming one."""
    if plan is None or not card_oom_retry_enabled():
        return None
    if not bool(getattr(target, "supports_model_cpu_offload", False)):
        return None
    if bool(getattr(getattr(plan, "device_memory", None), "is_unified", False)):
        return None
    reasons = tuple(plan.reasons) + (CARD_OOM_REASON,)
    if not plan_keeps_transformer_resident(plan):
        return replace(plan, reasons = reasons)
    return replace(
        plan,
        offload_policy = OFFLOAD_STREAMING,
        vae_slicing = True,
        reasons = reasons,
        stream_text_encoders = False,
        stream_transformer = True,
        resident_transformer_mib = None,
        resident_text_encoder_mib = None,
        secondary_ordinal = None,
        secondary_components = None,
        fallback_plan = None,
        layer_split = None,
        parked_ordinal = None,
        parked_components = None,
    )


def _torchao_weight_classes(module: Any) -> set[str]:
    classes: set[str] = set()
    try:
        for param in module.parameters():
            for tensor in (param, getattr(param, "data", None)):
                if tensor is not None and type(tensor).__module__.startswith("torchao"):
                    classes.add(type(tensor).__name__)
    except Exception:  # noqa: BLE001 - unreadable: report nothing, the caller keeps its kwargs
        return set()
    return classes


def _torchao_group_offload_kwargs(
    module: Any,
    kwargs: dict[str, Any],
    pinned_mib: Optional[list] = None,
    pin_later: bool = False,
) -> dict[str, Any]:
    """Group-offload kwargs a torchao ``module`` survives. Frozen first (swap_tensors on a requires_grad torchao weight
    hits an unimplemented ``aten.view``); the stream needs an up-front pin within ``pinned_mib``, a shared running total,
    or ``torchao_stream_staged``. ``pin_later``: the caller pins the groups that move once it knows them."""
    classes = _torchao_weight_classes(module)
    if not classes:
        return kwargs
    _freeze_torchao_weights(module)
    install_group_offload_torchao_swap_retry()
    if not kwargs.get("use_stream"):
        return kwargs
    if classes <= _TORCHAO_STREAM_SAFE_CLASSES or (
        classes <= _TORCHAO_V1_INT8_CLASSES and install_torchao_v1_int8_pin_ops()
    ):
        if not kwargs.get("low_cpu_mem_usage") or getattr(module, _PARTIAL_PIN_ATTR, False):
            return kwargs
        # Same override the planner's _torchao_stream_pinnable honoured, so the two cannot disagree.
        forced = str(os.environ.get(GROUP_OFFLOAD_PIN_ENV, "")).strip().lower()
        if forced in ("1", "on", "true", "yes"):
            return {**kwargs, "low_cpu_mem_usage": False}
        if pin_later:
            return kwargs
        budget = (
            None
            if forced in ("0", "off", "false", "no") or _pinned_memory_capped()
            else _pin_budget_mib()
        )
        need = _module_pin_mib(module)
        already = pinned_mib[0] if pinned_mib else 0
        if budget is not None and already + need <= budget:
            if pinned_mib is not None:
                pinned_mib[0] = already + need
            return {**kwargs, "low_cpu_mem_usage": False}
        # Denoiser blocks only: the prefetcher that bounds the staging never drives a leaf-level encoder.
        if (
            kwargs.get("offload_type") == "block_level"
            and not _WSL2_VIDEO_LOAD.is_set()
            and torchao_stream_staged()
        ):
            return kwargs
    safe = {
        k: v
        for k, v in kwargs.items()
        if k not in ("non_blocking", "record_stream", "low_cpu_mem_usage")
    }
    safe["use_stream"] = False
    return safe


# torchao <= 0.17's default int8 weight (LinearActivationQuantizedTensor over an AffineQuantizedTensor).
_TORCHAO_V1_INT8_CLASSES = frozenset(("LinearActivationQuantizedTensor", "AffineQuantizedTensor"))
_V1_INT8_PIN_OPS_INSTALLED = False


def install_torchao_v1_int8_pin_ops() -> bool:
    """Adds is_pinned / pin_memory to torchao v1 int8 classes so group offload streams them (else
    14x slower); re-wraps same int8 data, bit-identical; torchao <= 0.17 only."""
    global _V1_INT8_PIN_OPS_INSTALLED
    if _V1_INT8_PIN_OPS_INSTALLED:
        return True
    if str(os.environ.get(INT8_STREAM_TORCHAO17_ENV, "")).strip().lower() in (
        "0",
        "off",
        "false",
        "no",
    ):
        return False
    try:
        import torch
        from torchao.dtypes.affine_quantized_tensor import AffineQuantizedTensor as AQT
        from torchao.quantization.linear_activation_quantized_tensor import (
            LinearActivationQuantizedTensor as LAQT,
        )

        aten = torch.ops.aten
        pin_ops = [aten._pin_memory.default, aten.pin_memory.default]
        for cls in (LAQT, AQT):
            table = getattr(cls, "_ATEN_OP_TABLE", {}).get(cls, {})
            if aten.is_pinned.default in table or aten._pin_memory.default in table:
                return False  # this torchao implements them itself: never override its dispatch

        def _payload(t: Any) -> list:
            if isinstance(t, LAQT):
                return _payload(t.original_weight_tensor)
            if isinstance(t, AQT):
                impl = t.tensor_impl
                return [
                    x
                    for x in (getattr(impl, n, None) for n in ("int_data", "scale", "zero_point"))
                    if x is not None
                ]
            return [t]

        def _pinned(t: Any) -> Any:
            if isinstance(t, LAQT):
                return t._apply_fn_to_data(_pinned)
            if isinstance(t, AQT):
                return t._apply_fn_to_data(
                    lambda impl: impl._apply_fn_to_data(lambda x: x.pin_memory())
                )
            return t.pin_memory()

        # v1 lacks tensor_data_names, so diffusers could not restore it; payload stayed on GPU after offload.
        # diffusers after #15383 rebuilds wrappers through __tensor_flatten__ (nested v1 included): nothing to patch.
        from diffusers.hooks import group_offloading as go

        from . import diffusion_go_compat as go_compat

        if not go_compat.is_legacy(go) and not go_compat.is_generic(go):
            return False
        restore = go._restore_torchao_tensor if go_compat.is_legacy(go) else None
        if restore is not None and not getattr(restore, "_unsloth_v1_int8", False):

            def _restore_v1(param: Any, source: Any) -> None:
                if isinstance(source, LAQT):
                    param.original_weight_tensor = source.original_weight_tensor
                elif isinstance(source, AQT):
                    param.tensor_impl = source.tensor_impl
                else:
                    restore(param, source)

            _restore_v1._unsloth_v1_int8 = True
            go._restore_torchao_tensor = _restore_v1

        record = go._record_stream_torchao_tensor if go_compat.is_legacy(go) else None
        if record is not None and not getattr(record, "_unsloth_v1_int8", False):

            def _record_v1(param: Any, stream: Any) -> None:
                if isinstance(param, (LAQT, AQT)):
                    for x in _payload(param):
                        x.record_stream(stream)
                else:
                    record(param, stream)

            _record_v1._unsloth_v1_int8 = True
            go._record_stream_torchao_tensor = _record_v1

        for cls in (LAQT, AQT):

            @cls.implements([aten.is_pinned.default])
            def _is_pinned(func: Any, types: Any, args: Any, kwargs: Any) -> bool:
                return all(bool(x.is_pinned()) for x in _payload(args[0]))

            @cls.implements(pin_ops)
            def _pin(func: Any, types: Any, args: Any, kwargs: Any) -> Any:
                return _pinned(args[0])

        _V1_INT8_PIN_OPS_INSTALLED = True
        return True
    except Exception:  # noqa: BLE001 - no v1 classes / no dispatch table: keep the synchronous fallback
        return False


def _freeze_torchao_weights(module: Any) -> None:
    try:
        for param in module.parameters():
            if type(param).__module__.startswith("torchao") and getattr(
                param, "requires_grad", False
            ):
                param.requires_grad_(False)
    except Exception:  # noqa: BLE001 - an inference-only flag: leave the module as it is
        pass


def _holds_torchao_weights(module: Any) -> bool:
    """Whether any parameter of ``module`` is a torchao tensor subclass (GGUF and native int8 are not)."""
    try:
        for param in module.parameters():
            for tensor in (param, getattr(param, "data", None)):
                if tensor is not None and type(tensor).__module__.startswith("torchao"):
                    return True
    except Exception:  # noqa: BLE001 - an unreadable module is treated as movable, today's behaviour
        return False
    return False


def _pipe_denoisers_hold_torchao(pipe: Any) -> bool:
    return any(
        _holds_torchao_weights(getattr(pipe, name, None))
        for name in ("transformer", "transformer_2", "unconditional_transformer")
        if getattr(pipe, name, None) is not None
    )


def _holds_fp8_stored(module: Any) -> bool:
    """Module holds fp8-stored or packed nvfp4/mxfp8 Linears (codes in buffers, not params)."""
    if module is None:
        return False
    try:
        from .diffusion_comfy_quant import fp8_stored_layers
        from .diffusion_grouped_int8 import grouped_packed_layers
        from .diffusion_packed_block import packed_block_layers

        return (
            fp8_stored_layers(module) > 0
            or packed_block_layers(module) > 0
            or grouped_packed_layers(module) > 0
        )
    except Exception:  # noqa: BLE001 - unreadable: today's parameter verdict stands
        return False


def _pipe_denoisers_hold_packed(pipe: Any) -> bool:
    """GGUF / int8 / fp8-stored weights dequantize a whole Linear per forward: unmeasured by the dense eager table."""
    try:
        import torch
        for name in ("transformer", "transformer_2", "unconditional_transformer", "unet"):
            if _holds_fp8_stored(getattr(pipe, name, None)):
                return True
            params = getattr(getattr(pipe, name, None), "parameters", None)
            if callable(params) and any(
                type(p).__name__ == "GGUFParameter" or p.dtype in (torch.int8, torch.uint8)
                for p in params()
            ):
                return True
    except Exception:  # noqa: BLE001
        return True
    return False


def _pipe_denoisers_hold_native_int8(pipe: Any) -> bool:
    """Whether a denoiser holds native int8 ``weight_q`` buffers (not parameters, so the packed check misses them)."""
    try:
        import torch
        for name in ("transformer", "transformer_2", "unconditional_transformer"):
            module = getattr(pipe, name, None)
            buffers = getattr(module, "named_buffers", None)
            if callable(buffers) and any(
                key.rsplit(".", 1)[-1] == "weight_q" and b.dtype == torch.int8
                for key, b in buffers()
            ):
                return True
    except Exception:  # noqa: BLE001
        return False
    return False


def plan_fits_total_capacity(plan: Any) -> bool:
    """Separates a free-memory dip from a too-small device; False on any missing input so unknown sizes keep current behaviour."""
    try:
        required = plan.estimates.get("resident_required_mib")
        budget = total_capacity_budget_mib(plan.device_memory)
    except Exception:  # noqa: BLE001 - malformed plan: no retry
        return False
    if required is None or budget is None:
        return False
    return int(required) <= budget


def mps_plan_tight(plan: Any, share: float = 0.85) -> bool:
    """Whether an Apple MPS plan, which stays resident whatever it needs (unified memory), needs more than ``share``
    of its budget (0.85: where a discrete plan stops staying resident). False on every other device or when a size is unknown."""
    try:
        if plan.device_memory.device != "mps":
            return False
        required = plan.estimates.get("resident_required_mib")
        budget = plan.estimates.get("safe_device_budget_mib")
    except Exception:  # noqa: BLE001 - malformed plan: not tight
        return False
    if required is None or budget is None:
        return False
    return int(required) > int(int(budget) * share)


def total_capacity_budget_mib(memory: DeviceMemory) -> Optional[int]:
    """None if total unknown; else (total - free reserve) x 0.85, shared with prefetch gate."""
    total = memory.total_mib
    if total is None:
        return None
    return int((int(total) - _planner_reserve_mib(memory, int(total))) * 0.85)


# Opt-in escape hatch for the unified-memory refusal below: the shortfall check is an estimate, so an operator who
# believes it is wrong can still attempt the load. Desktop / API callers send ``allow_oversized_load`` per load instead.
UNIFIED_OVERSIZE_ENV = "UNSLOTH_DIFFUSION_ALLOW_OVERSIZED_LOAD"
UNIFIED_OVERSIZE_REQUEST_FIELD = "allow_oversized_load"
# Must match the Settings switch label and location in frontend unified-memory-load-refusal.ts.
UNIFIED_OVERSIZE_SETTING_LABEL = "Allow oversized model loads"
UNIFIED_OVERSIZE_SETTING_LOCATION = "Settings > System > Model loading"
UNIFIED_OVERSIZE_REFUSAL_CODE = "unified-memory-load"

# Per-load flag does not lift the process-wide MPS cap; over-commit then OOMs, not an OS kill.
_UNIFIED_OVERSIZE_REQUESTED: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "unsloth_diffusion_allow_oversized_load", default = False
)


class UnifiedMemoryShortfallError(RuntimeError):
    """A RuntimeError so existing handlers still catch it."""

    code = UNIFIED_OVERSIZE_REFUSAL_CODE


def unified_memory_refusal_code(exc: Optional[BaseException]) -> Optional[str]:
    """``UNIFIED_OVERSIZE_REFUSAL_CODE`` when ``exc`` is, or was raised from, the unified-memory refusal."""
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        if isinstance(exc, UnifiedMemoryShortfallError):
            return UNIFIED_OVERSIZE_REFUSAL_CODE
        seen.add(id(exc))
        exc = exc.__cause__ or exc.__context__
    return None


@contextlib.contextmanager
def unified_oversize_requested(allowed: Any):
    """Per-load ``UNIFIED_OVERSIZE_ENV``; a ContextVar so concurrent loads / plans on other threads are unaffected."""
    token = _UNIFIED_OVERSIZE_REQUESTED.set(bool(allowed))
    try:
        yield
    finally:
        _UNIFIED_OVERSIZE_REQUESTED.reset(token)


def unified_oversize_scoped(allowed: Any, fn: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(fn)
    def _scoped(*args: Any, **kwargs: Any) -> Any:
        with unified_oversize_requested(allowed):
            return fn(*args, **kwargs)

    return _scoped


def scoped_allow_oversized_load(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Kwarg is read, not popped, so ``fn`` keeps it in its signature; nested calls keep an outer True."""

    @functools.wraps(fn)
    def _wrapper(*args: Any, **kwargs: Any) -> Any:
        allowed = (
            bool(kwargs.get(UNIFIED_OVERSIZE_REQUEST_FIELD)) or _UNIFIED_OVERSIZE_REQUESTED.get()
        )
        with unified_oversize_requested(allowed):
            return fn(*args, **kwargs)

    return _wrapper


def _unified_oversize_env() -> bool:
    return os.environ.get(UNIFIED_OVERSIZE_ENV, "").strip().lower() in ("1", "true", "yes", "on")


def _unified_oversize_override() -> bool:
    return _UNIFIED_OVERSIZE_REQUESTED.get() or _unified_oversize_env()


def _unified_oversize_source() -> str:
    if _UNIFIED_OVERSIZE_REQUESTED.get():
        return UNIFIED_OVERSIZE_REQUEST_FIELD
    return f"{UNIFIED_OVERSIZE_ENV}=1"


CGROUP_LIMIT_BASIS = "cgroup_limit"


def _cgroup_capped_capacity(memory: DeviceMemory) -> DeviceMemory:
    """Capacity is the cgroup limit itself, not the limit minus usage."""
    if memory.total_mib is None:
        return memory
    limit_mib = _cgroup_memory_limit_mib()
    if limit_mib is None or int(limit_mib) >= int(memory.total_mib):
        return memory
    return replace(
        memory, total_mib = int(limit_mib), free_mib = int(limit_mib), credit_basis = CGROUP_LIMIT_BASIS
    )


def unified_capacity_memory(memory: DeviceMemory) -> DeviceMemory:
    """Unified memory: free = total; mps RAM is re-read so residents don't shrink the pick."""
    return _cgroup_capped_capacity(_unified_capacity_memory(memory))


def _unified_capacity_memory(memory: DeviceMemory) -> DeviceMemory:
    capacity = replace(memory, free_mib = memory.total_mib)
    if getattr(memory, "device", None) != "mps" or memory.metal_working_set_mib is None:
        return capacity
    try:
        total, _free = _system_memory_mib()
    except Exception:  # noqa: BLE001 - no RAM reading: keep the working-set view
        return capacity
    if total is None:
        return capacity
    ram = DeviceMemory(memory.backend, memory.device, "unified_memory", int(total), int(total))
    ram_budget = _safe_device_budget_mib(ram)
    capacity_budget = _safe_device_budget_mib(capacity)
    if ram_budget is not None and (capacity_budget is None or ram_budget > capacity_budget):
        return ram
    return capacity


def _unified_memory_shortfall_text(plan: Any, family: Optional[str]) -> Optional[str]:
    """Ignores the overrides."""
    try:
        memory = plan.device_memory
        # system_memory excluded: the CPU path has swap and is not Metal-killed.
        if getattr(memory, "memory_kind", None) != "unified_memory":
            return None
        estimates = plan.estimates
        budget = estimates.get("safe_device_budget_mib")
        weights = estimates.get("model_dense_mib")
        overhead = estimates.get("base_overhead_mib")
        companions = estimates.get("companion_dense_mib")
        free = getattr(memory, "free_mib", None)
    except Exception:  # noqa: BLE001 - malformed plan: never block the load
        return None
    if budget is None or weights is None:
        return None
    required = int(weights) + int(overhead or 0)
    if required <= int(budget):
        return None
    what = f"'{family}'" if family else "This model"
    if getattr(memory, "credit_basis", None) == CGROUP_LIMIT_BASIS:
        free_note = (
            f"under this container's {int(memory.total_mib) / 1024:.0f} GB memory limit (cgroup), after "
            "reserving room for the operating system"
        )
    elif free is None:
        free_note = "after reserving room for the operating system"
    elif getattr(memory, "metal_working_set_mib", None) is not None:
        free_note = (
            f"of the {int(free) / 1024:.0f} GB the GPU can use right now, after reserving room "
            "for other applications"
        )
    else:
        free_note = (
            f"of the {int(free) / 1024:.0f} GB currently free, after reserving room for the "
            "operating system"
        )
    # The text encoders and VAE load dense whatever quant the main model is, so past this floor no quant of it fits.
    floor = int(companions or 0) + int(overhead or 0)
    if companions and floor > int(budget):
        advice = (
            f"Its text encoders and VAE alone need about {floor / 1024:.0f} GB, so a lower quant of "
            "the main model will not fit either. Use a smaller model, or free memory by closing "
            "other applications."
        )
    elif companions and int(companions) < int(weights) and int(budget) - floor >= 1024:
        room = int(budget) - floor
        advice = (
            f"Its text encoders and VAE need about {floor / 1024:.0f} GB, which leaves room for a "
            f"main model of up to about {room / 1024:.0f} GB: use a lower GGUF quant (or another "
            "quantized build) of this model at or below that size, or free memory by closing "
            "other applications."
        )
    else:
        advice = (
            "Use a smaller or more quantized model (for example a lower GGUF quant), or free memory "
            "by closing other applications."
        )
    # One decimal when whole GB would print the same number twice ("needs about 14 GB, only about 14 GB usable").
    digits = 1 if f"{required / 1024:.0f}" == f"{int(budget) / 1024:.0f}" else 0
    return (
        f"{what} needs about {required / 1024:.{digits}f} GB of memory for its weights, but only "
        f"about {int(budget) / 1024:.{digits}f} GB is usable on this device ({free_note}). This device "
        "has unified memory, so the CPU and GPU share one pool: offloading weights to the CPU "
        "frees nothing, and the operating system stops an oversized load outright instead of "
        f"reporting an out-of-memory error. {advice} The size is an estimate. To try anyway, "
        f"choose Load anyway, or turn on '{UNIFIED_OVERSIZE_SETTING_LABEL}' in "
        f"{UNIFIED_OVERSIZE_SETTING_LOCATION} (API callers can send {UNIFIED_OVERSIZE_REQUEST_FIELD}; "
        f"server installs can set {UNIFIED_OVERSIZE_ENV}=1). An oversized load can exhaust memory, "
        "swap heavily, stop Unsloth or make the computer unresponsive."
    )


# "0" refuses such a load, as on every other unified-memory device.
APU_POOL_OFFLOAD_ENV = "UNSLOTH_DIFFUSION_APU_POOL_OFFLOAD"
# None outside a load, False in its first run, True in the second one, which plans the GPU's pool as a card ("video"
# for a video model).
_APU_POOL_CARD: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "unsloth_diffusion_apu_pool_card", default = None
)


class ApuPoolReplan(UnifiedMemoryShortfallError):
    """Ends the first run of ``replans_on_apu_pool``; never reaches a caller."""


def apu_pool_is_card() -> bool:
    return bool(_APU_POOL_CARD.get())


def replans_on_apu_pool(fn: Callable[..., Any], as_pool: Any = True) -> Callable[..., Any]:
    """Run a refused load or download plan once more with the GPU's pool as a card, when ``apu_pool_offload_fits``.
    The outermost wrapped call does it; a load that is not refused runs once, as before."""

    @functools.wraps(fn)
    def _wrapper(*args: Any, **kwargs: Any) -> Any:
        if _APU_POOL_CARD.get() is not None:
            return fn(*args, **kwargs)
        for as_card in (False, as_pool):
            token = _APU_POOL_CARD.set(as_card)
            try:
                return fn(*args, **kwargs)
            except ApuPoolReplan:
                pass
            finally:
                _APU_POOL_CARD.reset(token)

    return _wrapper


def replans_on_linux_apu_pool(fn: Callable[..., Any]) -> Callable[..., Any]:
    """``replans_on_apu_pool`` for video loads, measured under Linux only: elsewhere their refusal stands."""
    replanned = replans_on_apu_pool(fn, "video")

    @functools.wraps(fn)
    def _wrapper(*args: Any, **kwargs: Any) -> Any:
        return (replanned if sys.platform.startswith("linux") else fn)(*args, **kwargs)

    return _wrapper


# Set by the planner in the second run: the denoiser streams because it does not fit the GPU's pool in one piece.
_POOL_STREAMS_DENOISER = "apu_pool_streams_denoiser"


def _pool_too_small_for_denoiser(
    model_dense_mib: Optional[int],
    companion_dense_mib: Optional[int],
    base_overhead_mib: int,
    budget_mib: Optional[int],
) -> bool:
    """Whether whole-module offload, which copies the denoiser to the GPU in one piece, leaves no room for the steps.
    FLUX.2 klein 4B in 16-bit (7,393 MiB) on a 32 GB PC under Windows: pictures of 1536 and 2048 px ran out of memory.
    Not for video, where the size given here can be two denoisers that go to the GPU one at a time."""
    if _APU_POOL_CARD.get() is not True or None in (
        model_dense_mib,
        companion_dense_mib,
        budget_mib,
    ):
        return False
    denoiser = int(model_dense_mib) - int(companion_dense_mib)
    return denoiser > 0 and denoiser + int(base_overhead_mib) > int(budget_mib)


def system_ram_reserve_mib(available_mib: int) -> int:
    """RAM that such a load and its pictures leave to the desktop and other programs."""
    return max(4096, int(available_mib * 0.10))


# What a PC may lose while a model downloads (the server's growth, a browser).
_WINDOWS_BEFORE_DOWNLOAD_MARGIN_MIB = 2048


def _windows_ram_for_download_mib() -> Optional[int]:
    """RAM a load can count on after its download: what is free, and everything this server holds now. Not the PC's
    size as on Linux: Windows itself needs more, and Z-Image-Turbo was refused only after its 20 GB were there."""
    available = _available_system_memory_mib()
    if available is None:
        return None
    return int(available) + _process_rss_mib() - _WINDOWS_BEFORE_DOWNLOAD_MARGIN_MIB


def _process_rss_mib() -> int:
    import psutil
    return psutil.Process().memory_info().rss // (1024 * 1024)


def _server_ram_mib() -> int:
    """Ordinary RAM this server holds. Windows counts the GPU memory it uses there too."""
    if sys.platform != "win32":
        return int(_rss_anon_mib() or 0)
    import torch

    return max(0, _process_rss_mib() - torch.cuda.memory_reserved() // (1024 * 1024))


def apu_pool_offload_fits(
    plan: Any,
    family: Optional[str] = None,
    ram_mib: Optional[int] = None,
) -> bool:
    """Whether the RAM of a Ryzen AI PC holds a load that its GPU's pool does not. ``ram_mib``: judge by this much RAM
    (``apu_memory_at_best``) instead of what is free now.

    The GPU may use half of the RAM by default (Linux: ttm.pages_limit; Windows: ``windows_apu_share_mib``). Ordinary
    memory does not count against that pool, so weights kept there free room for the GPU, as on a discrete card."""
    # MiniMax-H3 has its own offload and RAM checks.
    if _env_off(APU_POOL_OFFLOAD_ENV) or family == "minimax-h3":
        return False
    try:
        memory = plan.device_memory
        weights = plan.estimates.get("model_dense_mib")
        if weights is None or memory.total_mib is None:
            return False
        # free unset: the check before a download, which asks what the PC can hold, not what is free now.
        before_download = memory.free_mib is None
        on_windows = windows_apu_share_mib() is not None
        if ram_mib is not None:
            ram = ram_mib
        elif not before_download:
            ram = _available_system_memory_mib()
        elif on_windows:
            ram = _windows_ram_for_download_mib()
        else:
            ram = _host_ram_capacity_mib()
        if ram is None or not (
            _rocm_linux_apu_os_room_outside_pool(
                replace(memory, free_mib = memory.total_mib) if memory.free_mib is None else memory,
                ram,
            )
            or on_windows
        ):
            return False
        # The measured need with a tiled decode where the family has one; the flat estimate starts at 8 GiB.
        measured = calibrated_image_activation(family, max_speed = False)
        working = (
            measured.headroom(True)
            if measured is not None
            else plan.estimates.get("runtime_headroom_mib")
        )
        # What the server itself grows by; after a first model it holds that already, and ``ram`` is lower by it.
        overhead = int(plan.estimates.get("base_overhead_mib") or 0)
        if ram_mib is not None:
            overhead = 0  # OTHER_USE_MIB counts the server
        elif not (before_download and on_windows):  # that reading counts it as free
            overhead -= _server_ram_mib()
        needed = int(weights) + int(working or 0) + max(0, overhead)
        if (
            on_windows and ram_mib is None
        ):  # a page file too small for the weights fails the load, however much RAM is free
            commit = _windows_commit_headroom_mib()
            if commit is None or needed > commit + (_process_rss_mib() if before_download else 0):
                return False
        return needed + system_ram_reserve_mib(ram) <= int(ram)
    except Exception:  # noqa: BLE001 - unreadable: the refusal stands
        return False


def apu_pool_replans(plan: Any, family: Optional[str] = None) -> bool:
    """Whether a refusal of ``plan`` in the first run would start the second one."""
    return (
        _APU_POOL_CARD.get() is False
        and not _unified_oversize_override()
        and apu_pool_offload_fits(plan, family)
    )


def apu_pool_takes(
    plan: Any,
    *,
    family: Optional[str] = None,
    logger: Any = None,
) -> bool:
    """Whether a load that unified memory refuses runs from the RAM beside the pool: asked in the first run, it starts
    the second one; asked there, it judges the files that run picked."""
    as_card = _APU_POOL_CARD.get()
    if as_card is None or _unified_oversize_override() or not apu_pool_offload_fits(plan, family):
        return False
    if as_card:
        return True
    if logger is not None:
        logger.info(
            "diffusion.memory: the weights (%s MiB) do not fit the GPU's share of the RAM (%s MiB usable); they stay in "
            "ordinary RAM and stream from there",
            plan.estimates.get("model_dense_mib"),
            plan.estimates.get("safe_device_budget_mib"),
        )
    raise ApuPoolReplan("planned again with the GPU's pool as a card")


def shared_pool_memory(memory: DeviceMemory) -> DeviceMemory:
    """``memory`` as the unified memory it is, for the checks of the second run."""
    if apu_pool_is_card() and memory.memory_kind == "discrete_vram":
        return replace(memory, memory_kind = "unified_memory")
    return memory


def request_device_memory(memory: DeviceMemory, offload_policy: Optional[str]) -> DeviceMemory:
    """``memory`` as the loaded model was planned: only the second run offloads on unified memory."""
    if memory.memory_kind == "unified_memory" and offload_policy not in (None, OFFLOAD_NONE):
        torch = sys.modules.get("torch")
        if sys.platform == "win32" and torch is not None and _torch_is_rocm(torch):
            free, total = _windows_apu_share_or_no_room(memory.free_mib, memory.total_mib)
            free += max(0, cuda_reclaimable_bytes() or 0) // (1024 * 1024)
            memory = replace(
                memory, free_mib = free if total is None else min(free, total), total_mib = total
            )
        return replace(memory, memory_kind = "discrete_vram")
    return memory


def unified_memory_shortfall(plan: Any) -> bool:
    """Whether ``plan``'s weights are past the unified-memory budget, whatever override would load them anyway."""
    return _unified_memory_shortfall_text(plan, None) is not None


def unified_memory_shortfall_message(plan: Any, *, family: Optional[str] = None) -> Optional[str]:
    """On UNIFIED device memory, a user-facing refusal when the WEIGHTS alone cannot fit the safe
    budget (else None).

    Unified memory is the one placement with no fallback left. On discrete VRAM an oversized model
    still loads, degrading to group / whole-module CPU offload and streaming from host RAM. On Apple
    Silicon (and integrated CUDA) the CPU and GPU share one pool, so offload moves bytes within that
    pool and frees nothing: ``plan_diffusion_memory`` correctly returns ``none`` and the load then
    allocates past physical memory. ``apply_mps_memory_cap`` bounds MPS allocations just below RAM,
    but that only turns the overrun into a late OOM after minutes of loading (and integrated CUDA has
    no such cap), so refusing up front is still the better failure.

    Weights only (``model_dense_mib`` plus the flat base overhead): the per-call runtime headroom is
    a coarse activation / VAE-decode estimate and the mps path already turns on VAE tiling and
    slicing, so counting it would refuse marginal loads that would in fact complete. The weights are
    unavoidable resident bytes, and if they alone do not fit then nothing at generation time can
    rescue the load. Same reasoning as the llama.cpp APU guard.

    None under the env var or a per-load ``allow_oversized_load``, as the loaders' speculative probes also see.

    Fail-open on anything unknown (no budget, no size), matching the planner's own "budget or model
    size unknown; staying resident".
    """
    if _unified_oversize_override():
        return None
    return _unified_memory_shortfall_text(plan, family)


def raise_on_unified_memory_shortfall(
    plan: Any,
    *,
    family: Optional[str] = None,
    logger: Any = None,
) -> None:
    """Refuse a load whose weights cannot fit unified device memory. No-op on every other
    placement, so the discrete-VRAM path is untouched.

    Lives outside ``plan_diffusion_memory`` on purpose: the planner is a pure sizing function
    that both loaders call SPECULATIVELY (the image loader re-plans candidate quantisations, and
    both re-plan against a settled snapshot), and a planner that raised would turn those probes
    into load failures instead of letting a smaller candidate win. Call this once, on the plan
    the loader has committed to, after the previous pipeline has been evicted so the free
    reading is the memory the load actually gets. Under an override the
    load proceeds with a warning."""
    if apu_pool_is_card():  # plan may be a stand-in elsewhere
        plan = replace(plan, device_memory = shared_pool_memory(plan.device_memory))
    message = _unified_memory_shortfall_text(plan, family)
    if message is None or apu_pool_takes(plan, family = family, logger = logger):
        return
    if _unified_oversize_override():
        if logger is not None:
            logger.warning(
                "diffusion.memory: loading past the unified-memory estimate (%s): %s",
                _unified_oversize_source(),
                message,
            )
        return
    if logger is not None:
        logger.error("diffusion.memory: refusing oversized unified-memory load: %s", message)
    raise UnifiedMemoryShortfallError(message)


def _sum_required(*values: Optional[int]) -> Optional[int]:
    total = 0
    for value in values:
        if value is None:
            return None
        total += int(value)
    return total


_UNPRICED_REFERENCE_RESIDENT_REASON = (
    "measured activations fit resident with headroom, and the flat estimate a reference request is sized from "
    "still fits the budget; streaming the text encoders would cost a host transfer on every new prompt"
)


FAST_FELL_BACK_TO_AUTO = "fast_fell_back_to_auto"


def plan_diffusion_memory(
    *,
    target: Any,
    device_memory: DeviceMemory,
    requested_mode: Optional[str] = None,
    **kwargs: Any,
) -> MemoryPlan:
    """A ``fast`` that cannot stay resident on one card takes ``auto``'s plan (marked), so it is never placed slower
    than ``auto``: the auto-only post-load refinement applies to it too."""
    plan = _plan_diffusion_memory_one(
        target = target, device_memory = device_memory, requested_mode = requested_mode, **kwargs
    )
    if plan.requested_mode != MEMORY_MODE_FAST:
        return plan
    single = plan.fallback_plan if plan.offload_policy == OFFLOAD_NONE else plan
    if single is None or single.offload_policy == OFFLOAD_NONE:
        return plan
    auto = _plan_diffusion_memory_one(
        target = target, device_memory = device_memory, requested_mode = MEMORY_MODE_AUTO, **kwargs
    )
    fast_reasons = tuple(
        r.replace("; offloading", "") for r in single.reasons if r.startswith("fast requested")
    )

    def _as_fast(auto_plan: MemoryPlan) -> MemoryPlan:
        return replace(
            auto_plan,
            estimates = {**auto_plan.estimates, FAST_FELL_BACK_TO_AUTO: 1},
            reasons = fast_reasons
            + ("fast falls back to the automatic placement",)
            + auto_plan.reasons,
            fallback_plan = None
            if auto_plan.fallback_plan is None
            else _as_fast(auto_plan.fallback_plan),
        )

    auto_single = auto.fallback_plan if auto.fallback_plan is not None else auto
    if plan.offload_policy == OFFLOAD_NONE:
        return replace(plan, fallback_plan = _as_fast(auto_single))
    return _as_fast(auto)


def plan_memory_mode(plan: Any) -> Optional[str]:
    """The memory mode the user chose for ``plan``."""
    if bool((getattr(plan, "estimates", None) or {}).get(FAST_FELL_BACK_TO_AUTO)):
        return MEMORY_MODE_FAST
    return getattr(plan, "requested_mode", None)


def _plan_diffusion_memory_one(
    *,
    target: Any,
    device_memory: DeviceMemory,
    model_dense_mib: Optional[int],
    runtime_headroom_mib: int,
    companion_dense_mib: Optional[int] = None,
    text_encoder_dense_mib: Optional[int] = None,
    base_overhead_mib: int = DEFAULT_BASE_OVERHEAD_MIB,
    requested_mode: Optional[str] = None,
    explicit_offload: bool = False,
    calibrated_activation: Optional[CalibratedImageActivation] = None,
    unpriced_reference_activation: Optional[CalibratedImageActivation] = None,
) -> MemoryPlan:
    """Encoders run once before step 0, so streaming them adds one transfer pass per call, not per step.
    ``unpriced_reference_activation`` only lifts an auto pick to all-resident while the flat estimate still fits."""
    mode = normalize_memory_mode(requested_mode) or MEMORY_MODE_AUTO
    can_offload = bool(getattr(target, "supports_model_cpu_offload", False))
    budget = _safe_device_budget_mib(device_memory)
    required = _sum_required(model_dense_mib, runtime_headroom_mib, base_overhead_mib)
    # The resident floor under group offload: companions stay, the transformer streams.
    group_floor = _sum_required(companion_dense_mib, runtime_headroom_mib, base_overhead_mib)
    # Second floor with text encoders streamed too; computed only when both terms are known, and clamped at 0 since they can differ in source.
    group_floor_streamed_te = (
        _sum_required(
            max(0, int(companion_dense_mib) - int(text_encoder_dense_mib)),
            runtime_headroom_mib,
            base_overhead_mib,
        )
        if companion_dense_mib is not None and text_encoder_dense_mib is not None
        else None
    )
    # Floor for a resident transformer with streamed text encoders (they run once per call, not per step).
    resident_transformer_floor = (
        _sum_required(
            max(0, int(model_dense_mib) - int(text_encoder_dense_mib)),
            runtime_headroom_mib,
            base_overhead_mib,
        )
        if model_dense_mib is not None
        and text_encoder_dense_mib is not None
        and int(text_encoder_dense_mib) > 0
        else None
    )
    unpriced_reference_measured = (
        _sum_required(
            model_dense_mib, unpriced_reference_activation.headroom(False), base_overhead_mib
        )
        if unpriced_reference_activation is not None
        else None
    )
    reasons: list[str] = []
    stream_text_encoders = False
    stream_transformer = True
    estimates: dict[str, Optional[int]] = {
        "safe_device_budget_mib": budget,
        "model_dense_mib": model_dense_mib,
        "companion_dense_mib": companion_dense_mib,
        "text_encoder_dense_mib": text_encoder_dense_mib,
        "runtime_headroom_mib": runtime_headroom_mib,
        "base_overhead_mib": base_overhead_mib,
        "resident_required_mib": required,
        "group_floor_mib": group_floor,
        "group_floor_streamed_te_mib": group_floor_streamed_te,
        "resident_transformer_floor_mib": resident_transformer_floor,
    }

    def _group_fits() -> bool:
        # Group offload only helps if the resident companions fit; a too-big text encoder needs whole-module offload.
        return group_floor is not None and budget is not None and group_floor <= budget

    def _group_fits_streamed_te() -> bool:
        return (
            group_floor_streamed_te is not None
            and budget is not None
            and group_floor_streamed_te <= budget
        )

    def _resident_transformer_fits() -> bool:
        return (
            resident_transformer_floor is not None
            and budget is not None
            and resident_transformer_floor <= budget
        )

    # Speed order: group, group + streamed encoders, then whole-module offload (per-step paging).
    def _offload_tier() -> tuple[str, bool, bool]:
        if _resident_transformer_fits():
            return OFFLOAD_GROUP, True, False
        if _group_fits():
            return OFFLOAD_GROUP, False, True
        if _group_fits_streamed_te():
            return OFFLOAD_GROUP, True, True
        return OFFLOAD_MODEL, False, True

    _STREAMED_TE_REASON = (
        "companions exceed budget, but they fit with the text encoders streamed too "
        "(they run once, before step 0); streaming them beats paging every component per step"
    )
    _RESIDENT_TRANSFORMER_REASON = (
        "the transformer fits resident once the text encoders are streamed (they run once, "
        "before step 0); every denoise step runs at resident speed"
    )

    if not can_offload or device_memory.is_unified:
        # No separate device to stream to on MPS/CPU; unified memory offload just shuffles bytes in one pool.
        policy = OFFLOAD_NONE
        if device_memory.is_unified:
            reasons.append("unified/system memory: CPU offload frees no device memory")
        else:
            reasons.append(f"{device_memory.backend}: CPU offload unavailable; staying resident")
    elif mode == MEMORY_MODE_FAST:
        policy = OFFLOAD_NONE
        fast_budget = _fast_device_budget_mib(device_memory)
        estimates["resident_budget_mib"] = fast_budget
        fast_required = required
        if calibrated_activation is not None and calibrated_activation.resident_only:
            # the flat 8 GiB guess demoted an explicit fast SDXL on 15-16 GB cards, where it fits with room to spare
            fast_required = _sum_required(
                model_dense_mib, calibrated_activation.headroom(False), base_overhead_mib
            )
            estimates["calibrated_headroom_mib"] = calibrated_activation.headroom(False)
        if fast_budget is not None and fast_required is not None and fast_required > fast_budget:
            policy, stream_text_encoders, stream_transformer = _offload_tier()
            reasons.append(
                f"fast requested but weights do not fit resident ({fast_required} MiB needed, "
                f"{fast_budget} MiB free after the reserve); offloading"
            )
            if not stream_transformer:
                reasons.append(_RESIDENT_TRANSFORMER_REASON)
            elif stream_text_encoders:
                reasons.append(_STREAMED_TE_REASON)
        else:
            reasons.append("fast requested; weights resident on device")
    elif mode == MEMORY_MODE_BALANCED:
        policy = OFFLOAD_GROUP
        reasons.append("balanced requested; streamed block-level transformer offload")
    elif mode == MEMORY_MODE_LOW_VRAM:
        # Streams the denoiser and text encoders (lowest tier): whole-module keeps the denoiser
        # resident, above balanced when it outweighs the encoders; setup failure falls back.
        policy = OFFLOAD_GROUP
        stream_text_encoders = True
        estimates["low_vram_streamed"] = 1
        reasons.append(
            "low_vram requested; denoiser blocks and text-encoder layers streamed (the lowest tier)"
        )
    elif budget is None or required is None:
        policy = OFFLOAD_NONE
        reasons.append("device budget or model size unknown; staying resident")
    elif required <= int(budget * 0.85):
        policy = OFFLOAD_NONE
        reasons.append("weights fit resident with headroom")
    elif (
        unpriced_reference_measured is not None
        # the legacy cpu_offload flag turns a resident pick into whole-module offload, slower than the streamed tier
        and not (explicit_offload and normalize_memory_mode(requested_mode) is None)
        and required <= budget
        and unpriced_reference_measured <= int(budget * 0.85)
    ):
        # reference requests are sized flat, so the flat need must still fit the whole budget
        policy = OFFLOAD_NONE
        estimates["unpriced_reference_measured_mib"] = unpriced_reference_measured
        reasons.append(_UNPRICED_REFERENCE_RESIDENT_REASON)
    elif _resident_transformer_fits():
        policy = OFFLOAD_GROUP
        stream_text_encoders = True
        stream_transformer = False
        reasons.append(_RESIDENT_TRANSFORMER_REASON)
    elif _group_fits():
        policy = OFFLOAD_GROUP
        reasons.append("tight fit; stream the transformer, companions resident")
    elif _group_fits_streamed_te():
        policy = OFFLOAD_GROUP
        stream_text_encoders = True
        reasons.append(_STREAMED_TE_REASON)
    elif _pool_too_small_for_denoiser(
        model_dense_mib, companion_dense_mib, base_overhead_mib, budget
    ):
        policy = OFFLOAD_GROUP
        stream_text_encoders = True
        estimates[_POOL_STREAMS_DENOISER] = 1
        reasons.append(
            "the GPU's pool cannot hold the whole transformer and room to work; it streams, and so do the text encoders"
        )
    else:
        policy = OFFLOAD_MODEL
        # An UNKNOWN companion split fails the group tiers too; don't report it as 'exceeds budget'.
        if group_floor is None:
            reasons.append(
                "companion size unknown, so no streamed tier can be sized; "
                "whole-module offload of every component"
            )
        else:
            reasons.append("companions exceed budget; whole-module offload of every component")

    # The legacy cpu_offload flag applies only when no memory_mode was supplied, so an explicit `fast` stays resident.
    if explicit_offload and normalize_memory_mode(requested_mode) is None:
        estimates["explicit_cpu_offload"] = 1
    if (
        explicit_offload
        and normalize_memory_mode(requested_mode) is None
        and policy == OFFLOAD_NONE
        and can_offload
        and not device_memory.is_unified
    ):
        policy = OFFLOAD_MODEL
        reasons.append("explicit cpu_offload overrides resident placement")

    # VAE slicing is exact on any tier; tiling is bit-identical only for one tile (<= 1 MP).
    any_offload = policy != OFFLOAD_NONE or device_memory.backend in ("mps", "cpu")
    # low_vram keeps the tiled decode it had under whole-module offload: the decode can be the peak of a video call.
    tile = (
        policy in (OFFLOAD_MODEL, OFFLOAD_SEQUENTIAL)
        or "low_vram_streamed" in estimates
        or device_memory.backend in ("mps", "cpu")
    )
    if (
        calibrated_activation is not None
        and mode == MEMORY_MODE_AUTO
        and not (explicit_offload and normalize_memory_mode(requested_mode) is None)
        and can_offload
        and not device_memory.is_unified
    ):
        faster = _calibrated_faster_tier(
            calibrated_activation,
            budget = budget,
            model_dense_mib = model_dense_mib,
            companion_dense_mib = companion_dense_mib,
            text_encoder_dense_mib = text_encoder_dense_mib,
            base_overhead_mib = base_overhead_mib,
            free_mib = (
                None
                if device_memory.free_mib is None
                else int(device_memory.free_mib)
                - _device_user_budget_reserve_mib(
                    device_memory, device_memory.total_mib or device_memory.free_mib
                )
            ),
            policy = policy,
            stream_transformer = stream_transformer,
        )
        if faster is not None:
            flat_streamed = policy == OFFLOAD_GROUP and stream_transformer
            policy, stream_text_encoders, stream_transformer, tile, reason = faster
            if flat_streamed and policy == OFFLOAD_GROUP and not stream_transformer:
                estimates["calibrated_over_streamed_transformer"] = 1
            any_offload = policy != OFFLOAD_NONE
            reasons.append(reason)
            estimates["calibrated_headroom_mib"] = calibrated_activation.headroom(tile)
    if calibrated_activation is not None and "calibrated_headroom_mib" not in estimates:
        from .diffusion_multigpu import current_selection
        if current_selection() is not None:
            # Untiled: a layer split keeps the VAE resident on the primary.
            estimates["calibrated_split_headroom_mib"] = calibrated_activation.headroom(False)
    split = _multigpu_companion_split(
        target = target,
        device_memory = device_memory,
        mode = mode,
        requested_mode = requested_mode,
        explicit_offload = explicit_offload,
        can_offload = can_offload,
        policy = policy,
        budget = budget,
        model_dense_mib = model_dense_mib,
        companion_dense_mib = companion_dense_mib,
        runtime_headroom_mib = runtime_headroom_mib,
        base_overhead_mib = base_overhead_mib,
        text_encoder_dense_mib = text_encoder_dense_mib,
        calibrated_activation = calibrated_activation,
    )
    single_card = MemoryPlan(
        requested_mode = mode,
        offload_policy = policy,
        vae_tiling = tile,
        vae_slicing = any_offload,
        device_memory = device_memory,
        estimates = dict(estimates),
        reasons = tuple(reasons),
        # only ever meaningful under group offload; every other tier already places the encoders
        stream_text_encoders = stream_text_encoders and policy == OFFLOAD_GROUP,
        stream_transformer = stream_transformer or policy != OFFLOAD_GROUP,
    )
    if split is not None:
        estimates["multigpu_primary_required_mib"] = split.primary_required_mib
        estimates["multigpu_secondary_required_mib"] = split.secondary_required_mib
        estimates["multigpu_secondary_headroom_mib"] = split.secondary_headroom_mib
        return MemoryPlan(
            requested_mode = mode,
            offload_policy = OFFLOAD_NONE,
            vae_tiling = False,
            vae_slicing = False,
            device_memory = device_memory,
            estimates = estimates,
            reasons = tuple(reasons) + (split.reason,),
            secondary_ordinal = split.secondary_ordinal,
            secondary_components = split.components,
            fallback_plan = single_card,
        )
    return single_card


def _multigpu_companion_split(
    *,
    target: Any,
    device_memory: DeviceMemory,
    mode: str,
    requested_mode: Optional[str],
    explicit_offload: bool,
    can_offload: bool,
    policy: str,
    budget: Optional[int],
    model_dense_mib: Optional[int],
    companion_dense_mib: Optional[int],
    runtime_headroom_mib: int,
    base_overhead_mib: int,
    text_encoder_dense_mib: Optional[int] = None,
    calibrated_activation: Optional[CalibratedImageActivation] = None,
) -> Any:
    """Companion split for this plan, or None on one card; only for auto / fast on a discrete CUDA
    primary of a multi-card selection; explicit modes and cpu_offload are unchanged."""
    from .diffusion_multigpu import (
        current_selection,
        plan_companion_split,
        secondary_resident_limit_mib,
    )

    selection = current_selection()
    if selection is None or not can_offload or device_memory.is_unified:
        return None
    if getattr(device_memory, "device", None) != "cuda" or budget is None:
        return None
    ordinal = getattr(target, "ordinal", None)
    if ordinal is None and selection.automatic:
        from .diffusion_device import placed_cuda_ordinal
        ordinal = placed_cuda_ordinal(target)
    if ordinal != selection.primary:
        return None
    if mode not in (MEMORY_MODE_AUTO, MEMORY_MODE_FAST):
        return None
    if explicit_offload and normalize_memory_mode(requested_mode) is None:
        return None
    if mode == MEMORY_MODE_FAST:
        limit = _fast_device_budget_mib(device_memory)
    else:
        limit = int(budget * 0.85)
    return plan_companion_split(
        single_card_policy = policy,
        model_dense_mib = model_dense_mib,
        companion_dense_mib = companion_dense_mib,
        runtime_headroom_mib = runtime_headroom_mib,
        base_overhead_mib = base_overhead_mib,
        primary_limit_mib = limit,
        secondary_limit_mib = lambda ordinal: secondary_resident_limit_mib(ordinal, mode),
        selection = selection,
        text_encoder_dense_mib = text_encoder_dense_mib,
        phase_headroom_mib = (
            (
                calibrated_activation.text_encoder_mib,
                calibrated_activation.denoise_mib,
                calibrated_activation.decode_mib,
            )
            if calibrated_activation is not None
            else None
        ),
    )


def _calibrated_faster_tier(
    act: CalibratedImageActivation,
    *,
    budget: Optional[int],
    model_dense_mib: Optional[int],
    companion_dense_mib: Optional[int],
    text_encoder_dense_mib: Optional[int],
    base_overhead_mib: int,
    free_mib: Optional[int],
    policy: str,
    stream_transformer: bool,
) -> Optional[tuple[str, bool, bool, bool, str]]:
    """Strictly faster tier than the flat pick, else None; resident tiers must fit the 2048 denoise (it cannot tile).
    A flat all-resident pick whose measured 2048 denoise does not fit is demoted to the fastest tier that does:
    nothing it holds has offload hooks a request could release. A resident-transformer pick (encoders streamed) is
    never demoted: like ComfyUI, which sizes residency per call, the generation guard handles an oversized request.
    Every check grows with the budget, so more VRAM never picks a slower tier."""
    if budget is None or free_mib is None or model_dense_mib is None or companion_dense_mib is None:
        return None
    te = max(0, int(text_encoder_dense_mib or 0))
    transformer = max(0, int(model_dense_mib) - int(companion_dense_mib))
    others = max(0, int(companion_dense_mib) - te)
    overhead = max(0, int(base_overhead_mib))
    budget = int(budget)
    free = int(free_mib) - overhead
    room = free - act.max_canvas_mib
    if act.resident_only:
        # Larger requests are still checked by the generation guard; an oversized decode is tiled by its OOM retry.
        weights = transformer + te + others
        if (
            policy != OFFLOAD_NONE
            and weights + act.headroom(False) + overhead <= budget
            and weights <= room
        ):
            return (
                OFFLOAD_NONE,
                False,
                True,
                False,
                "measured activations fit resident; the U-Net's only other tier uploads every component per call",
            )
        return None
    if policy == OFFLOAD_NONE:
        flat_rank = 0
    elif policy == OFFLOAD_GROUP and not stream_transformer:
        flat_rank = 1
    elif policy == OFFLOAD_MODEL:
        flat_rank = 4
    elif policy == OFFLOAD_GROUP:
        flat_rank = 5
    else:
        return None
    model_viable = max(transformer, te, others) <= budget and (
        flat_rank < 5
        or (
            transformer <= room
            and te + act.text_encoder_mib <= free
            and others + act.tiled_decode_mib <= free
        )
    )
    resident_streamed_te = te > 0 and transformer + others <= room
    candidates = (
        (
            transformer + te + others + act.headroom(False) + overhead <= int(budget * 0.85)
            and transformer + te + others <= room,
            (OFFLOAD_NONE, False, True, False, "measured activations fit resident with headroom"),
        ),
        (
            resident_streamed_te
            and transformer + others + act.headroom(False) + overhead <= budget,
            (
                OFFLOAD_GROUP,
                True,
                False,
                False,
                "measured activations keep the transformer resident with the text encoders streamed",
            ),
        ),
        (
            resident_streamed_te and transformer + others + act.headroom(True) + overhead <= budget,
            (
                OFFLOAD_GROUP,
                True,
                False,
                True,
                "measured activations keep the transformer resident with the text encoders "
                "streamed and the VAE decode tiled",
            ),
        ),
        (
            model_viable and others + act.decode_mib + overhead <= budget,
            (
                OFFLOAD_MODEL,
                False,
                True,
                False,
                "whole-module offload uploads the transformer once per call, and the measured "
                "VAE decode fits untiled",
            ),
        ),
        (
            model_viable,
            (
                OFFLOAD_MODEL,
                False,
                True,
                True,
                "whole-module offload uploads the transformer once per call instead of every step",
            ),
        ),
    )
    # Only the 2048 denoise is checked here: it cannot tile, while an oversized decode is tiled by the generation guard.
    if flat_rank == 0 and transformer + te + others > room:
        for fits, (tier_policy, stream_te, stream_tr, tile, reason) in candidates[flat_rank + 1 :]:
            if fits:
                return (
                    tier_policy,
                    stream_te,
                    stream_tr,
                    tile,
                    "the measured 2048 denoise does not fit beside the flat resident pick; "
                    + reason,
                )
        return None
    for rank, (fits, tier) in enumerate(candidates):
        if rank >= flat_rank:
            return None
        if fits:
            return tier
    return None


def _streamable_components(pipe: Any, torch: Any) -> dict[str, tuple[Any, str]]:
    """Only denoisers and text encoders can be streamed; the VAE and other components stay resident."""
    streamed: dict[str, tuple[Any, str]] = {}
    for name in ("transformer", "transformer_2", "unconditional_transformer"):
        module = getattr(pipe, name, None)
        if isinstance(module, torch.nn.Module):
            streamed[name] = (module, "block_level")
    for name, module in getattr(pipe, "components", {}).items():
        if str(name).startswith("text_encoder") and isinstance(module, torch.nn.Module):
            streamed[str(name)] = (module, "leaf_level")
    return streamed


# "0" keeps run-once companions resident under streaming offload.
STREAM_RUN_ONCE_COMPANIONS_ENV = "UNSLOTH_VIDEO_STREAM_RUN_ONCE_COMPANIONS"
# Run once per request before step 0 (LTX-2 text connectors).
_RUN_ONCE_COMPANION_CLASSES = ("LTX2TextConnectors",)


def run_once_companions(pipe: Any) -> dict[str, Any]:
    """Run-once companions to stream leaf by leaf with the encoders, keeping them off the card for the denoise."""
    if _env_off(STREAM_RUN_ONCE_COMPANIONS_ENV):
        return {}
    components = getattr(pipe, "components", None)
    if not isinstance(components, dict):
        return {}
    return {
        str(name): module
        for name, module in components.items()
        if type(module).__name__ in _RUN_ONCE_COMPANION_CLASSES
        and callable(getattr(module, "parameters", None))
    }


# "0" keeps run-once companions resident under group offload (the streaming tier keeps its own switch above).
GROUP_RUN_ONCE_COMPANIONS_ENV = "UNSLOTH_VIDEO_GROUP_RUN_ONCE_COMPANIONS"


def group_streams_run_once_companions(*, stream_transformer: bool = True) -> bool:
    """Run-once companions stream only beside a streamed DiT, which takes the room they free."""
    return (
        bool(stream_transformer)
        and not _env_off(GROUP_RUN_ONCE_COMPANIONS_ENV)
        and not _env_off(STREAM_RUN_ONCE_COMPANIONS_ENV)
    )


def group_run_once_companions(
    pipe: Any,
    *,
    stream_transformer: bool = True,
    use_stream: bool = True,
) -> dict[str, Any]:
    """Run-once companions ``_apply_group_offload`` streams leaf by leaf: a copy stream is needed (an integrated GPU
    shares the host RAM, so moving them frees nothing)."""
    if not use_stream or not group_streams_run_once_companions(
        stream_transformer = stream_transformer
    ):
        return {}
    return run_once_companions(pipe)


# Plan estimate set by refine_memory_plan_for_components when the card fits the streaming tier only with the run-once
# companions streamed too: _apply_streaming_offload then streams them unpinned rather than resident.
STREAM_COMPANIONS_UNPINNED_KEY = "stream_run_once_companions_unpinned"


def streams_companions_unpinned(plan: Any) -> bool:
    """Whether ``plan`` needs its run-once companions off the card even when the host cannot pin them."""
    return bool((getattr(plan, "estimates", None) or {}).get(STREAM_COMPANIONS_UNPINNED_KEY))


def _companion_widens_from_host(module: Any) -> bool:
    """bf16 CPU ``LTX2TextConnectors`` behind ``widen_from_host_`` stream slices from RAM without copy-back."""
    try:
        from .video_ltx25_lowram import connectors_widen_from_host
        return connectors_widen_from_host(module)
    except Exception:  # noqa: BLE001 -- fallback keeps prior placement
        return False


def _run_once_companions_pin(dit_mib: int, leaf_mib: int, companion_mib: int, device: Any) -> bool:
    """Pin budget fits the companions too; unpinned streaming is slower than resident."""
    forced = str(os.environ.get(GROUP_OFFLOAD_PIN_ENV, "")).strip().lower()
    if forced in ("0", "off", "false", "no") or not host_pinning_allowed(device):
        return False
    if forced in ("1", "on", "true", "yes"):
        return True
    budget = None if _pinned_memory_capped() else _pin_budget_mib()
    return budget is not None and budget > 0 and dit_mib + leaf_mib + companion_mib <= budget


def _stream_companion_unpinned(
    module: Any,
    onload: Any,
    logger: Any = None,
) -> bool:
    """Unpinned leaf offload: a refused pin cannot surface at onload; False removes its hooks."""
    try:
        import inspect

        import torch
        from diffusers.hooks import apply_group_offloading

        params = inspect.signature(apply_group_offloading).parameters
        kwargs: dict[str, Any] = {
            "onload_device": torch.device(onload),
            "offload_device": torch.device("cpu"),
            "offload_type": "leaf_level",
        }
        for key, value in (
            ("use_stream", False),
            ("non_blocking", False),
            ("record_stream", False),
            ("low_cpu_mem_usage", True),
        ):
            if key in params:
                kwargs[key] = value
        apply_group_offloading(module, **kwargs)
    except Exception as exc:  # noqa: BLE001 -- the caller keeps it resident
        _remove_group_offload_hooks(module)
        if logger is not None:
            logger.warning(
                "diffusion.memory: unpinned leaf offload unavailable for %s (%s); keeping it resident",
                type(module).__name__,
                exc,
            )
        return False
    if logger is not None:
        logger.info(
            "diffusion.memory: streaming %s leaf by leaf unpinned (host pin budget short): plain copies once per "
            "request, off the card for the denoise and the decode",
            type(module).__name__,
        )
    return True


# Set on a weight that is widened on the card for its call: the bytes it takes there, which every fit check prices.
CARD_BYTES_ATTR = "_unsloth_card_bytes"


def _module_storage_bytes(module: Any, seen: set[int]) -> int:
    storage_bytes = 0
    for tensor in list(module.parameters(recurse = True)) + list(module.buffers(recurse = True)):
        if id(tensor) in seen:
            continue
        seen.add(id(tensor))
        storage_bytes += int(
            getattr(tensor, CARD_BYTES_ATTR, 0) or tensor.numel() * tensor.element_size()
        )
    return storage_bytes


def largest_streamable_companion_mib(pipe: Any) -> Optional[int]:
    """MiB of the largest text encoder refinement could stream, as loaded, or None."""
    try:
        import torch
        mib = 1024 * 1024
        sizes = [
            (_module_storage_bytes(module, set()) + mib - 1) // mib
            for name, (module, offload_type) in _streamable_components(pipe, torch).items()
            if offload_type == "leaf_level"
        ]
    except Exception:  # noqa: BLE001 - a sizing aid; the caller treats unknown as unmeasured
        return None
    return max(sizes) if sizes else None


TWO_TOWER_STREAM_ENV = "UNSLOTH_DIFFUSION_TWO_TOWER_STREAM"


def stream_two_tower_plan(
    pipe: Any,
    plan: MemoryPlan,
    logger: Any = None,
) -> MemoryPlan:
    """Stream a 4-bit Ideogram 4 instead of whole-module offload. Its hooks leave both denoisers on the card from the
    second step on (10 GiB, out of memory at 12 GB) and never bring up the text encoder, whose layers the pipeline calls
    directly: the prompt encode ran on the CPU for minutes. ``UNSLOTH_DIFFUSION_TWO_TOWER_STREAM=0`` keeps the old plan."""
    if plan.offload_policy != OFFLOAD_MODEL or _env_off(TWO_TOWER_STREAM_ENV):
        return plan
    if getattr(plan.device_memory, "backend", None) != "cuda":
        return plan
    try:
        towers = [getattr(pipe, n, None) for n in ("transformer", "unconditional_transformer")]
        if not all(
            t is not None
            and any(getattr(p, "quant_state", None) is not None for p in t.parameters())
            for t in towers
        ):
            return plan
    except Exception:  # noqa: BLE001 - not two modules: the plan stands
        return plan
    reason = (
        "two 4-bit denoisers: whole-module offload would hold both on the card and encode the prompt on the CPU; "
        "streaming their blocks and the text encoder's layers"
    )
    if logger is not None:
        logger.info("diffusion.memory: %s", reason)
    return replace(
        plan,
        offload_policy = OFFLOAD_GROUP,
        stream_text_encoders = True,
        stream_transformer = True,
        reasons = tuple(plan.reasons) + (reason,),
    )


BALANCED_FIT_CHECK_ENV = "UNSLOTH_DIFFUSION_BALANCED_FIT_CHECK"


def _balanced_fit_check_enabled() -> bool:
    return str(os.environ.get(BALANCED_FIT_CHECK_ENV, "")).strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def refine_balanced_plan_for_components(pipe: Any, plan: MemoryPlan) -> MemoryPlan:
    """Fit-checks balanced plans on the loaded encoders, since pre-load estimates can be the dense size."""
    if not _balanced_fit_check_enabled():
        return plan
    if getattr(plan, "requested_mode", None) != MEMORY_MODE_BALANCED:
        return plan
    if plan.offload_policy != OFFLOAD_GROUP or not bool(getattr(plan, "stream_transformer", True)):
        return plan
    estimates = dict(plan.estimates)
    budget = estimates.get("safe_device_budget_mib")
    if budget is None:
        return plan
    try:
        import torch

        components = getattr(pipe, "components", {})
        if not isinstance(components, dict):
            return plan
        streamed = _streamable_components(pipe, torch)
        mib = 1024 * 1024
        resident = 0
        encoders = 0
        for name, component in components.items():
            if not isinstance(component, torch.nn.Module):
                continue
            if name in streamed and streamed[name][1] == "block_level":
                continue  # the denoisers already stream under group offload
            size = (_module_storage_bytes(component, set()) + mib - 1) // mib
            resident += size
            if name in streamed:
                encoders += size
        overhead = int(estimates.get("runtime_headroom_mib") or 0) + int(
            estimates.get("base_overhead_mib") or 0
        )
    except Exception:  # noqa: BLE001 - a sizing aid; keep the plan the user asked for
        return plan

    estimates["balanced_resident_companions_mib"] = resident
    if resident + overhead <= int(budget):
        return plan
    if encoders > 0 and bool(getattr(plan, "stream_text_encoders", False)) is False:
        if (resident - encoders) + overhead <= int(budget):
            return replace(
                plan,
                stream_text_encoders = True,
                estimates = estimates,
                reasons = plan.reasons
                + (
                    f"balanced: the loaded companions ({resident} MiB) do not fit the {int(budget)} MiB budget "
                    "beside the runtime headroom; streaming the text encoders too (they run once, before step 0)",
                ),
            )
    torchao = _pipe_denoisers_hold_torchao(pipe)
    return replace(
        plan,
        offload_policy = OFFLOAD_STREAMING if torchao else OFFLOAD_MODEL,
        stream_text_encoders = False,
        vae_tiling = True,
        vae_slicing = True,
        estimates = estimates,
        reasons = plan.reasons
        + (
            f"balanced: the loaded companions ({resident} MiB) do not fit the {int(budget)} MiB budget even with "
            "the text encoders streamed; "
            + (
                "streaming transformer blocks and text-encoder layers"
                if torchao
                else "whole-module offload of every component"
            ),
        ),
    )


def refine_memory_plan_for_components(
    pipe: Any,
    plan: MemoryPlan,
    *,
    headroom_mib: int = 0,
) -> MemoryPlan:
    """Switches to granular streaming only when a loaded component cannot fit; keeps whole-module offload if all fit, and checks streamed parts fit together.

    ``headroom_mib``: what the component's own phase holds beside it (a whole-module onload holds the component AND
    that phase's activations at once); the caller prices it per phase. 0 (the image path) is the bare size check."""
    if plan.offload_policy != OFFLOAD_MODEL:
        return plan
    budget = plan.estimates.get("safe_device_budget_mib")
    if budget is None or int(budget) <= 0:
        return plan

    try:
        import torch

        components = getattr(pipe, "components", {})
        transformer = getattr(pipe, "transformer", None)
        if not isinstance(components, dict) or not isinstance(transformer, torch.nn.Module):
            return plan
        # Streaming cannot move torchao weights; the loader already checked fit (torchao numel reads bf16-sized here).
        if _pipe_denoisers_hold_torchao(pipe):
            return plan
        streamable = _streamable_components(pipe, torch)
        # Companions resident if unpinnable; streamed only if they won't fit beside the rest.
        companions = (
            {}
            if getattr(plan.device_memory, "is_unified", False)
            else {
                name: module
                for name, module in run_once_companions(pipe).items()
                if name not in streamable and isinstance(module, torch.nn.Module)
            }
        )

        sizes: dict[str, int] = {}
        mib = 1024 * 1024
        for name, component in components.items():
            if not isinstance(component, torch.nn.Module):
                continue
            sizes[str(name)] = (_module_storage_bytes(component, set()) + mib - 1) // mib
    except Exception:  # noqa: BLE001 - runtime measurement is an optional refinement
        return plan

    streamed_sizes = {n: m for n, m in sizes.items() if n in streamable}
    if not streamed_sizes:
        return plan
    beside = max(0, int(headroom_mib or 0))

    def need(name: str) -> int:
        # the headroom is the denoise phase's: a text encoder runs in its own phase and keeps the bare check
        return streamed_sizes[name] + (beside if streamable[name][1] == "block_level" else 0)

    largest_name = max(streamed_sizes, key = need)
    largest_mib = streamed_sizes[largest_name]
    if need(largest_name) <= int(budget):
        return plan
    if streamable[largest_name][1] != "block_level":
        beside = 0
    # what streaming leaves resident, all at once: over budget here means streaming OOMs too
    resident_mib = sum(m for n, m in sizes.items() if n not in streamable)
    companions_unpinned = False
    if resident_mib > int(budget):
        # Only streaming the companions as well fits: they then stream even when the host cannot pin them
        # (STREAM_COMPANIONS_UNPINNED_KEY tells _apply_streaming_offload), never resident.
        without = resident_mib - sum(sizes.get(n, 0) for n in companions)
        if not companions or without > int(budget):
            return plan
        resident_mib, companions_unpinned = without, True

    estimates = dict(plan.estimates)
    estimates["largest_component_mib"] = largest_mib
    estimates["streaming_resident_mib"] = resident_mib
    if companions_unpinned:
        estimates[STREAM_COMPANIONS_UNPINNED_KEY] = 1
    return replace(
        plan,
        offload_policy = OFFLOAD_STREAMING,
        estimates = estimates,
        reasons = plan.reasons
        + (
            f"loaded {largest_name} is {largest_mib} MiB"
            + (f" (+{beside} MiB runtime headroom)" if beside else "")
            + f", above the {int(budget)} MiB device budget; streaming transformer blocks and text-encoder layers",
        ),
    )


# Flat planner's 8192 MiB/MP activation reserve overstates peaks, so it streams models that fit.
MEASURED_ACTIVATION_ENV = "UNSLOTH_DIFFUSION_MEASURED_ACTIVATION"
PARTIAL_RESIDENT_ENV = "UNSLOTH_DIFFUSION_PARTIAL_RESIDENT"

# Worst measured CUDA MiB above the resident weights, one 1024x1024 image, encoder + every step + VAE decode, torchao
# int8 / fp8 denoisers on the compiled tiers (Qwen-Image-2.1: encoder 1849 streamed, denoise 1442, decode 1730).
# FLUX.1 / Z-Image: their worst phase is the untiled 16-channel VAE decode (_MEASURED_IMAGE_ACTIVATION_MIB).
# MOSS-Image: 2905 MiB worst-phase peak fully streamed (B200 capped at 16 GiB).
# Qwen-Image-Edit-2511: 6046 MiB whole render (1024^2, one 1024^2 source, 40 steps, true CFG 3), int8 DiT + encoder.
# Qwen-Image-2512 t2i: 6032 MiB whole render (1024^2, 20 steps, true CFG 4), int8 DiT + encoder, recorded on sm_120.
_MEASURED_IMAGE_PEAK_MIB: dict[str, int] = {
    "qwen-image-2.1": 1849,
    "flux.1": 2666,
    "z-image": 2666,
    "moss-image": 2976,
    "qwen-image-edit": 6046,
    "qwen-image": 6032,
}
# "0": Qwen-Image-Edit places from its learned peak only.
MEASURED_ACTIVATION_QWEN_EDIT_ENV = "UNSLOTH_DIFFUSION_MEASURED_ACTIVATION_QWEN_EDIT"
# "0": Qwen-Image / Qwen-Image-2512 text-to-image places from its learned peak only.
MEASURED_ACTIVATION_QWEN_IMAGE_ENV = "UNSLOTH_DIFFUSION_MEASURED_ACTIVATION_QWEN_IMAGE"
# Streamed tier: peak reserved above resident weights AND the prefetch window (the resident seed already pads it).
# Qwen-Image t2i has its own figure: the borrowed Edit figure (3824) left 3.5 GiB unused at a 16 GiB budget.
_MEASURED_STREAMED_IMAGE_PEAK_MIB: dict[str, int] = {
    "qwen-image-edit": 3824,
    "qwen-image": 2560,
}
MEASURED_ACTIVATION_STREAMED_ENV = "UNSLOTH_DIFFUSION_MEASURED_ACTIVATION_STREAMED"
# "0": Qwen-Image t2i streams with the borrowed Edit figure again.
QWEN_IMAGE_STREAMED_SEED_ENV = "UNSLOTH_DIFFUSION_QWEN_IMAGE_STREAMED_SEED"
_QWEN_IMAGE_BORROWED_STREAMED_MIB = 3824
_MEASURED_PEAK_SPEED_MODES = ("default", "max")
_MEASURED_PEAK_MARGIN = 1.15
_MEASURED_PEAK_ROUND_MIB = 256

# Dense denoisers, eager tier: worst CUDA MiB above resident weights, fp16, 1024x1024, encode + steps + VAE decode.
# family -> (peak MiB, largest loaded DiT MiB it covers; a bigger DiT keeps the flat estimate)
MEASURED_ACTIVATION_DENSE_ENV = "UNSLOTH_DIFFUSION_MEASURED_ACTIVATION_DENSE"
_MEASURED_DENSE_EAGER_PEAK_MIB: dict[str, tuple[int, int]] = {
    "flux.2-klein": (2455, 7800),
    # FLUX.3 Klein: worst phase is the untiled VAE decode (2_437 MiB @1024^2, bf16); DiT 10_583 MiB bf16.
    "flux.3-klein": (2437, 10600),
    "flux.1": (2448, 23800),
    "qwen-image": (4248, 40900),
}
_MEASURED_DENSE_SPEED_MODES = ("off",)
# Pre-Ampere dense fp16/fp32 on default/max tiers: measured peaks; "0" = flat 8 GiB/MP.
MEASURED_ACTIVATION_DENSE_TIERS_ENV = "UNSLOTH_DIFFUSION_MEASURED_ACTIVATION_DENSE_TIERS"


# Dense bf16, eager tier: worst recorded whole-render peak at 1024x1024, all groups streamed (what a learned peak holds).
# family -> (peak MiB, largest loaded DiT MiB it covers). "0" = learned peak alone.
MEASURED_ACTIVATION_BF16_ENV = "UNSLOTH_DIFFUSION_MEASURED_ACTIVATION_BF16"
_MEASURED_DENSE_BF16_EAGER_PEAK_MIB: dict[str, tuple[int, int]] = {
    # FLUX.1-schnell, Colab L4, 4 steps: 3417 (4 loads), 3581 (1 load).
    "flux.1": (3581, 23800),
    # Not seeded: FLUX.2-klein-4B's 2446 used a tiled decode; Qwen-Image-2.1's 5486 was recorded resident, unstreamed.
}
# Dense bf16 per tier (also "off" when the eager table lacks the family), 1024^2, encoders streamed: family -> ({tier:
# worst whole-render peak MiB}, largest DiT MiB covered). Read only beside a resident transformer, to size the encoders.
_MEASURED_DENSE_BF16_TIER_PEAK_MIB: dict[str, tuple[dict[str, int], int]] = {
    # A100-SXM4-40GB, 25 steps, worst of one image and a request of four (default); eager: its untiled VAE decode
    "qwen-image-2.1": ({"default": 3212, "off": 4432}, 13600),
    # FLUX.2 klein 4B (7393 MiB DiT; not the 9B), 4 steps, sliced untiled decode: RTX 4090 2349, L4 2382-2409
    "flux.2-klein": ({"default": 2560}, 7800),
    # Z-Image(-Turbo) (11735 MiB DiT), 8 steps, sliced untiled decode: L4 1995 learned; seeded at the family's measured
    # untiled-decode worst (2666, _MEASURED_IMAGE_PEAK_MIB), so a fresh 24 GB load keeps part of its 7.3 GiB encoder
    "z-image": ({"default": 2666}, 12000),
}
# Dense bf16 families whose encoders beside the resident transformer also take the wider room (free less the 10% slack,
# as torchao denoisers do). Z-Image-Turbo on an L4: 5141 of 7480 MiB encoder resident, peak 19.8 of 22.5 GiB.
_DENSE_BF16_WIDE_TE_FAMILIES = frozenset({"z-image"})


# Small-host int8 DiT, eager, 1024^2: family -> (peak MiB above weights, DiT MiB covered); T4 fp16 4
# steps: 4B 2805, 9B 2459, the 4B's covers both; "0" = learned peak alone.
MEASURED_ACTIVATION_SMALL_HOST_ENV = "UNSLOTH_DIFFUSION_MEASURED_ACTIVATION_SMALL_HOST"
_MEASURED_SMALL_HOST_INT8_EAGER_PEAK_MIB: dict[str, tuple[int, int]] = {
    "flux.2-klein": (2805, 8700),
}


# Small-host memory-mapped dense DiT, 1024^2: family -> ({tier: whole-render MiB above the resident weights, prefetch
# window included (learned-peak scale)}, largest loaded DiT MiB covered). Qwen-Image-2.1 T4 fp16: learned 2006-2071.
# "off" = Auto on fp16 (fp16_compile_explicit_only), T4 learned 3189; "eager" learned 1846.
MEASURED_ACTIVATION_SMALL_HOST_DENSE_ENV = "UNSLOTH_DIFFUSION_MEASURED_ACTIVATION_SMALL_HOST_DENSE"
_MEASURED_SMALL_HOST_DENSE_PEAK_MIB: dict[str, tuple[dict[str, int], int]] = {
    "qwen-image-2.1": ({"default": 2560, "off": 3328, "eager": 2560}, 13700),
}


def _env_off(name: str) -> bool:
    return (os.environ.get(name) or "").strip().lower() in ("0", "off", "false", "no")


def _small_host_mapped_denoiser(pipe: Any) -> bool:
    try:
        from .diffusion_small_host import mapped_denoiser
        return mapped_denoiser(pipe)
    except Exception:  # noqa: BLE001 - unreadable: not the small-host dense route
        return False


def _small_host_dense_seed_mib(
    family: Optional[str], speed_mode: Optional[str], dit_mib: Optional[int]
) -> Optional[int]:
    """Seed MiB for a small-host dense denoiser of ``dit_mib`` loaded MiB, or None (unmeasured: the flat plan)."""
    if _env_off(MEASURED_ACTIVATION_SMALL_HOST_DENSE_ENV) or dit_mib is None:
        return None
    entry = _MEASURED_SMALL_HOST_DENSE_PEAK_MIB.get(str(family or "").lower())
    if entry is None or not 0 < int(dit_mib) <= entry[1]:
        return None
    return entry[0].get(str(speed_mode or ""))


def _small_host_int8_seed_mib(
    family: Optional[str], speed_mode: Optional[str], int8_dit_mib: int, widen: int
) -> Optional[int]:
    """Seed MiB for a small-host int8 denoiser (``widen`` = the compute element size), or None."""
    if _env_off(MEASURED_ACTIVATION_SMALL_HOST_ENV):
        return None
    entry = _MEASURED_SMALL_HOST_INT8_EAGER_PEAK_MIB.get(str(family or "").lower())
    if entry is None or str(speed_mode or "") not in _MEASURED_DENSE_SPEED_MODES:
        return None
    if not 0 < int(int8_dit_mib) <= entry[1]:
        return None
    return entry[0] * max(2, int(widen)) // 2


def pipe_small_host_int8(pipe: Any) -> bool:
    """Whether the small-host route stored this pipe's denoiser as int8 weights (diffusion_small_host.mark)."""
    info = getattr(pipe, "_unsloth_small_host", None)
    comps = info.get("components") if isinstance(info, dict) else None
    if not isinstance(comps, dict):
        return False
    return any(
        str(comps.get(name, "")).startswith("int8 weights")
        for name in ("transformer", "transformer_2", "unconditional_transformer")
    )


def dense_bf16_seeded(
    family: Optional[str],
    speed_mode: Optional[str] = None,
    transformer_resident: bool = False,
) -> bool:
    """The eager table for any plan; the compiled-tier table for ``speed_mode`` only beside a resident transformer."""
    if _env_off(MEASURED_ACTIVATION_BF16_ENV):
        return False
    name = str(family or "").lower()
    if name in _MEASURED_DENSE_BF16_EAGER_PEAK_MIB:
        return True
    tiers = _MEASURED_DENSE_BF16_TIER_PEAK_MIB.get(name)
    return bool(transformer_resident and tiers is not None and str(speed_mode or "") in tiers[0])


def _dense_seed_mib(
    family: str,
    speed_mode: str,
    dense_mib: int,
    widen: int,
    tier_seeds: bool,
    bf16: bool = False,
) -> Optional[int]:
    """Seed MiB for a dense fp16 / fp32 denoiser (``widen`` = its element size), or None. Eager: the dense table. Default
    / max: the larger of the dense table and the tier's worst phase (encoder, denoise, untiled decode), only for a
    family the dense table measured at this DiT size. Families it lacks keep the flat estimate: on a T4, Z-Image's 11.5
    GiB DiT would then be kept partly resident, which ran slower per step than streaming it whole (3.8-4.4 vs 3.2-3.6
    s/step). ``tier_seeds``: the target is where the phase table was measured (NVIDIA with a sub-quadratic attention
    kernel, ``diffusion._measured_target``); elsewhere (math-only attention, ROCm) the tiers keep the flat estimate.
    ``bf16``: the bf16 tables (eager, or the compiled tier measured) on ``tier_seeds`` targets only (all they were
    measured on)."""
    if bf16:
        if not tier_seeds or _env_off(MEASURED_ACTIVATION_BF16_ENV):
            return None
        entry = _MEASURED_DENSE_BF16_EAGER_PEAK_MIB.get(family)
        if speed_mode in _MEASURED_DENSE_SPEED_MODES and entry is not None:
            peak, cover = entry
        else:
            tiers, cover = _MEASURED_DENSE_BF16_TIER_PEAK_MIB.get(family, ({}, 0))
            peak = tiers.get(speed_mode)
        if peak is None or not 0 < dense_mib <= cover:
            return None
        return peak
    entry = _MEASURED_DENSE_EAGER_PEAK_MIB.get(family)
    if entry is None or not 0 < dense_mib <= entry[1] * widen // 2:
        return None
    peak = entry[0] * widen // 2
    if speed_mode in _MEASURED_DENSE_SPEED_MODES:
        return peak
    phases = _MEASURED_IMAGE_ACTIVATION_MIB.get(family)
    if (
        speed_mode not in _MEASURED_PEAK_SPEED_MODES
        or not tier_seeds
        or phases is None
        or _env_off(MEASURED_ACTIVATION_DENSE_TIERS_ENV)
    ):
        return None
    return max(peak, max(phases[1 if speed_mode == "max" else 0][:3]) * widen // 2)


def measured_image_runtime_mib(
    family: Optional[str],
    speed_mode: Optional[str],
    *,
    width: Optional[int] = None,
    height: Optional[int] = None,
    batch_size: int = 1,
    dense_transformer_mib: Optional[int] = None,
    compute_bytes: int = 2,
    quant: Optional[str] = None,
    phase_seeds: bool = False,
    static_seed: bool = True,
    dense_tier_seeds: bool = False,
    phase: Optional[str] = None,
    dense_bf16: bool = False,
    small_host_int8: bool = False,
    streamed: bool = False,
    small_host_dense: bool = False,
    rocm_native_int8: bool = False,
) -> Optional[int]:
    """Measured runtime headroom for ``family`` at this size, or None (unmeasured: use the flat estimate).
    ``streamed``: use ``_MEASURED_STREAMED_IMAGE_PEAK_MIB`` (window excluded) where present.
    ``small_host_dense``: the small-host route's memory-mapped dense denoiser (``_MEASURED_SMALL_HOST_DENSE_PEAK_MIB``).
    ``phase`` (``diffusion_measured_peaks.PHASES``) reads that phase's learned peak instead of the whole render's.
    ``dense_transformer_mib`` selects the dense eager table; ``compute_bytes`` scales it (fp32 Qwen-Image: 8480 vs 4248).

    Seeds: the peak tables above, then the per-phase calibration (``_MEASURED_IMAGE_ACTIVATION_MIB``, the same
    quantity per phase) for a quantised family the peak table lacks, only with ``phase_seeds`` (the target is where
    those were measured: NVIDIA with a sub-quadratic attention kernel, ``_calibrated_activation``). ``quant`` (``denoiser_quant_label``) adds the
    peak this machine recorded for (family, quant, speed tier, resolution bucket) at an earlier render
    (diffusion_measured_peaks): it raises a seed and stands in for a missing one, never lowers a seed.
    ``static_seed=False`` (a denoiser no static table was measured on: bf16 or GGUF / int8 packed dense weights)
    answers from the learned peak alone. ``dense_tier_seeds`` enables the dense default / max tier seeds (``_dense_seed_mib``)
    on the target the phase table was measured on."""
    if _env_off(MEASURED_ACTIVATION_ENV):
        return None
    seed: Optional[int] = None
    if dense_transformer_mib is not None and _env_off(MEASURED_ACTIVATION_DENSE_ENV):
        return None
    if small_host_dense and dense_transformer_mib is not None:
        # whole render only: no phase split was measured on this route
        seed = (
            _small_host_dense_seed_mib(family, speed_mode, int(dense_transformer_mib))
            if phase is None
            else None
        )
    elif static_seed and dense_transformer_mib is not None:
        seed = _dense_seed_mib(
            str(family or "").lower(),
            str(speed_mode or ""),
            int(dense_transformer_mib),
            max(2, int(compute_bytes or 2)),
            dense_tier_seeds,
            bf16 = dense_bf16,
        )
    elif small_host_int8 and dense_transformer_mib is not None and phase is None:
        seed = _small_host_int8_seed_mib(
            family, speed_mode, int(dense_transformer_mib), max(2, int(compute_bytes or 2))
        )
    elif rocm_native_int8 and dense_transformer_mib is not None and phase is None:
        from .diffusion_rocm_discrete import rocm_native_int8_seed_mib
        seed = rocm_native_int8_seed_mib(family, speed_mode)
    elif static_seed and str(speed_mode or "") in _MEASURED_PEAK_SPEED_MODES:
        seed = _MEASURED_IMAGE_PEAK_MIB.get(str(family or "").lower())
        if streamed and phase is None and not _env_off(MEASURED_ACTIVATION_STREAMED_ENV):
            seed = _MEASURED_STREAMED_IMAGE_PEAK_MIB.get(str(family or "").lower(), seed)
            if str(family or "").lower() == "qwen-image" and _env_off(QWEN_IMAGE_STREAMED_SEED_ENV):
                seed = _QWEN_IMAGE_BORROWED_STREAMED_MIB
        if str(family or "").lower() == "qwen-image-edit" and _env_off(
            MEASURED_ACTIVATION_QWEN_EDIT_ENV
        ):
            seed = None
        if str(family or "").lower() == "qwen-image" and _env_off(
            MEASURED_ACTIVATION_QWEN_IMAGE_ENV
        ):
            seed = None
        if seed is None and phase_seeds:
            phases = _MEASURED_IMAGE_ACTIVATION_MIB.get(str(family or "").lower())
            if phases is not None:
                # worst of encoder / denoise / untiled decode at 1024x1024 for this tier
                seed = max(phases[1 if speed_mode == "max" else 0][:3])
    w = max(64, int(width or DEFAULT_IMAGE_WIDTH))
    h = max(64, int(height or DEFAULT_IMAGE_HEIGHT))
    batch = max(1, int(batch_size or 1))
    learned = None
    if quant is not None:
        from .diffusion_measured_peaks import lookup as learned_peak
        learned = learned_peak(
            family = family,
            quant = quant,
            speed_mode = speed_mode,
            width = w,
            height = h,
            batch_size = batch,
            phase = phase,
        )
    if seed is None and learned is None:
        return None
    scale = max(1.0, (w * h * batch) / float(DEFAULT_IMAGE_WIDTH * DEFAULT_IMAGE_HEIGHT))
    need = max(float(seed or 0) * scale, float(learned or 0)) * _MEASURED_PEAK_MARGIN
    step = _MEASURED_PEAK_ROUND_MIB
    return int(-(-need // step) * step)


def learned_peak_label(
    pipe: Any,
    attention: Optional[str] = None,
    model: Optional[str] = None,
    vae: Optional[str] = None,
    te: Optional[str] = None,
    cache: Optional[str] = None,
    graphs: Optional[str] = None,
) -> str:
    """``denoiser_quant_label`` plus the loaded model (variants of one family differ in size), the text encoders'
    precision (a dense streamed encoder peaks above a quantised one), the VAE savers (an untiled decode peaks far
    above a tiled one) and the engaged attention backend (backends with different workspaces): none shares a learned
    peak. The VAE savers and the backend can change after the load; ``with_label_part`` rewrites them."""
    label = denoiser_quant_label(pipe)
    for name, value in (
        ("model", model),
        ("te", te),
        ("cache", cache),
        ("vae", vae),
        ("attn", attention),
        ("graphs", graphs),
    ):
        if value is not None:
            label = f"{label}|{name}:{value}"
    # AdaLN precompute keeps the modulation weights off the card: its peaks never size a load without it.
    transformer = getattr(pipe, "transformer", None)
    state = (
        getattr(transformer, "__dict__", {}).get("_unsloth_adaln")
        if transformer is not None
        else None
    )
    if state is not None and getattr(state, "active", False):
        label = f"{label}|adaln:on"
    return label


# Renders without guidance on a CFG-capable family; read only when no CFG peak exists.
CFG_OFF_PART = "cfg:off"
LEARNED_PEAKS_CFG_OFF_ENV = "UNSLOTH_DIFFUSION_LEARNED_PEAKS_CFG_OFF"


def cfg_off_peaks_enabled() -> bool:
    return not _env_off(LEARNED_PEAKS_CFG_OFF_ENV)


# Deferred profiles record and price their own tier's learned peak; 0 = flat estimate for compiled renders.
TIER_PEAKS_ENV = "UNSLOTH_DIFFUSION_TIER_PEAKS"
TIER_MOVED_ATTR = "_unsloth_peak_tier_moved"


def tier_peaks_enabled() -> bool:
    return not _env_off(TIER_PEAKS_ENV)


def without_cfg_off(label: str) -> str:
    return "|".join(part for part in str(label).split("|") if part != CFG_OFF_PART)


def _learned_read_label(
    pipe: Any, family: Optional[str], quant: str, speed_mode: Optional[str]
) -> tuple[str, bool]:
    """``(label, cfg_off_only)``: True means CFG requests must be sized from the flat estimate."""
    from .diffusion_measured_peaks import lookup_bucket

    if (
        not getattr(pipe, "_unsloth_peak_expects_cfg", False)
        or not cfg_off_peaks_enabled()
        or lookup_bucket(family = family, quant = quant, speed_mode = speed_mode) is not None
    ):
        return quant, False
    off = f"{quant}|{CFG_OFF_PART}"
    if lookup_bucket(family = family, quant = off, speed_mode = speed_mode) is None:
        return quant, False
    return off, True


def with_label_part(label: str, name: str, value: str) -> str:
    """``label`` with its ``name:`` part replaced by ``value`` (unchanged when it has no such part)."""
    return "|".join(
        f"{name}:{value}" if part.startswith(f"{name}:") else part for part in str(label).split("|")
    )


# Non-txt2img workflows record under ``wf:<workflow>`` so an edit's larger peak never inflates the next txt2img load.
WORKFLOW_PART = "wf"
TXT2IMG_WORKFLOW = "txt2img"


def with_workflow(label: str, workflow: Optional[str]) -> str:
    """``label`` keyed for ``workflow``: unchanged for text-to-image (and an unknown workflow), else ``|wf:<name>``."""
    name = str(workflow or "").strip().lower()
    if not name or name == TXT2IMG_WORKFLOW:
        return str(label)
    return f"{label}|{WORKFLOW_PART}:{name}"


def learned_phase_split(
    family: Optional[str], quant: Optional[str], speed_mode: Optional[str]
) -> Optional[dict]:
    """Learned phases (+ ``pixels`` / ``quadratic``) at the default bucket, or None unless every phase shares the
    whole-render bucket and the larger padded phase reaches the whole-render peak."""
    from .diffusion_measured_peaks import PHASE_DECODE, PHASE_PRE_DECODE, PHASES, lookup_bucket

    if quant is None:
        return None
    total = lookup_bucket(family = family, quant = quant, speed_mode = speed_mode)
    if total is None:
        return None
    found = {}
    for phase in PHASES:
        value = lookup_bucket(family = family, quant = quant, speed_mode = speed_mode, phase = phase)
        if value is None or value[1] != total[1]:
            return None
        found[phase] = int(value[0])
    if max(found[PHASE_PRE_DECODE], found[PHASE_DECODE]) < int(total[0]):
        return None
    found.update(pixels = int(total[1]), quadratic = bool(total[2]))
    return found


_VAE_SAVERS = (
    ("use_tiling", "enable_vae_tiling", "enable_tiling"),
    ("use_slicing", "enable_vae_slicing", "enable_slicing"),
)


def _vae_saver_can(pipe: Any, pipe_method: str, vae_method: str) -> bool:
    return callable(getattr(pipe, pipe_method, None)) or callable(
        getattr(getattr(pipe, "vae", None), vae_method, None)
    )


def _vae_savers_observable(pipe: Any) -> bool:
    """False when a saver can be engaged but the VAE keeps no ``use_*`` flag to read it back: its state is unknown."""
    vae = getattr(pipe, "vae", None)
    return all(
        hasattr(vae, flag) or not _vae_saver_can(pipe, pm, vm) for flag, pm, vm in _VAE_SAVERS
    )


def planned_vae_saver_tag(pipe: Any, plan: Any) -> str:
    """The VAE savers ``plan`` asks for that this pipeline can engage (what ``apply_memory_plan`` will turn on);
    ``unknown`` (no learned peak used or recorded) when the VAE cannot report them."""
    if not _vae_savers_observable(pipe):
        return "unknown"
    return vae_saver_tag(
        getattr(plan, "vae_tiling", False) and _vae_saver_can(pipe, *_VAE_SAVERS[0][1:]),
        getattr(plan, "vae_slicing", False) and _vae_saver_can(pipe, *_VAE_SAVERS[1][1:]),
    )


def live_vae_saver_tag(pipe: Any) -> str:
    """The VAE savers in force right now (``unknown`` as in ``planned_vae_saver_tag``)."""
    if not _vae_savers_observable(pipe):
        return "unknown"
    vae = getattr(pipe, "vae", None)
    return vae_saver_tag(getattr(vae, "use_tiling", False), getattr(vae, "use_slicing", False))


def stream_window_pad_mib(pipe: Any) -> Optional[int]:
    """MiB a learned peak measured with no denoiser group streaming adds to reach the streamed baseline (the prefetch
    window a streamed placement holds above its start allocation), so every placement reads one conservative scale.
    None when that window cannot be sized, or the denoiser is neither group-streamed nor on the card (whole-module /
    sequential offload onloads it whole inside the render): the peak is then not recorded. Resident text encoders add
    their leaf-streaming window the same way (``_encoder_stream_window_mib``)."""
    encoders = _encoder_stream_window_mib(pipe)
    if encoders is None:
        return None
    streaming = partial = False
    for name, module in (getattr(pipe, "components", {}) or {}).items():
        if str(name) not in ("transformer", "transformer_2", "unconditional_transformer"):
            continue
        if module is None:
            continue  # an empty slot (Wan2.2-TI2V-5B and Wan2.1 register transformer_2 = None)
        state = _streaming_state(module)
        if state is None:
            return None
        if state:
            streaming = True
            partial = partial or any(
                getattr(g, "_unsloth_resident", False) for g in _offload_groups(module)
            )
    if streaming and not partial:
        return encoders
    window = _stream_window_mib(pipe)
    if window < 0:
        return None
    if streaming:
        # some groups resident: the measured window is the largest STREAMED group's, a fully streamed load holds the
        # largest of all; pad the difference
        streamed = _streamed_group_window_mib(pipe)
        if streamed < 0:
            return None
        window = max(0, window - streamed)
    return window + encoders


def _streamed_group_window_mib(pipe: Any) -> int:
    """Device MiB the prefetcher holds for the denoiser groups that stream now: ``depth + 1`` of the largest, or -1."""
    try:
        from .diffusion_offload_prefetch import prefetch_depth

        largest = 0
        for name, module in (getattr(pipe, "components", {}) or {}).items():
            if str(name) not in ("transformer", "transformer_2", "unconditional_transformer"):
                continue
            if module is None:
                continue
            for group in _offload_groups(module):
                if getattr(group, "_unsloth_resident", False):
                    continue
                largest = max(largest, _group_nbytes(group))
        if largest <= 0:
            return -1
        return -(-largest * (prefetch_depth() + 1) // (1024 * 1024))
    except Exception:  # noqa: BLE001
        return -1


def _group_nbytes(group: Any) -> int:
    """Storage bytes of one offload group's modules, parameters and buffers (shared tensors once)."""
    seen: set[int] = set()
    nbytes = 0
    for member in getattr(group, "modules", None) or ():
        for t in (*member.parameters(), *member.buffers()):
            if id(t) not in seen:
                seen.add(id(t))
                nbytes += sum(_storage_nbytes(t))
    for t in (
        *(getattr(group, "parameters", None) or ()),
        *(getattr(group, "buffers", None) or ()),
    ):
        if id(t) not in seen:
            seen.add(id(t))
            nbytes += sum(_storage_nbytes(t))
    return nbytes


def _streaming_state(module: Any) -> Optional[bool]:
    """True if streaming offload groups, False if on the card, None if neither can be told."""
    try:
        groups = _offload_groups(module) or ()
        if any(not getattr(g, "_unsloth_resident", False) for g in groups):
            return True
        if not groups:
            if getattr(module, "_hf_hook", None) is not None:
                return None
            first = next(iter(module.parameters()), None)
            if first is not None and getattr(first.device, "type", None) != "cuda":
                return None
        return False
    except Exception:  # noqa: BLE001
        return None


# "0": legacy pad of ``depth + 1`` copies of the largest encoder leaf on the whole render's peak.
ENCODER_PAD_PHASE_ENV = "UNSLOTH_DIFFUSION_ENCODER_PAD_PHASE"


def encoder_pad_phase_enabled() -> bool:
    return not _env_off(ENCODER_PAD_PHASE_ENV)


def _window_of(sizes: list, depth: int, legacy: bool) -> int:
    """MiB ``depth + 1`` groups of ``sizes`` (bytes) hold in flight: the largest ones (``legacy``: the largest, again)."""
    if not sizes:
        return 0
    ordered = sorted((int(x) for x in sizes), reverse = True)
    nbytes = ordered[0] * (depth + 1) if legacy else sum(ordered[: depth + 1])
    return -(-nbytes // (1024 * 1024))


def _encoder_stream_window_mib(pipe: Any, legacy: bool = True) -> Optional[int]:
    """MiB a load that streams the text encoders (leaf-level groups) holds in flight that a render with them resident
    did not: ``depth + 1`` of the largest leaf of each resident encoder (``legacy``; else the ``depth + 1`` largest
    leaves), less the streamed leaves' window of a partially resident one. None when an encoder's placement is unknown."""
    try:
        import torch

        from .diffusion_offload_prefetch import prefetch_depth

        depth = int(prefetch_depth())
        total = 0
        for name, module in (getattr(pipe, "components", {}) or {}).items():
            if not str(name).startswith("text_encoder") or not isinstance(module, torch.nn.Module):
                continue
            state = _streaming_state(module)
            if state is None:
                return None
            groups = list(_offload_groups(module) or ()) if state else []
            if state and not any(getattr(g, "_unsloth_resident", False) for g in groups):
                continue  # fully streamed during the render: its whole window is in the peak
            leaves: list = []
            for sub in module.modules():
                seen: set[int] = set()
                nbytes = 0
                for t in (*sub.parameters(recurse = False), *sub.buffers(recurse = False)):
                    if id(t) not in seen:
                        seen.add(id(t))
                        nbytes += sum(_storage_nbytes(t))
                if nbytes:
                    leaves.append(nbytes)
            window = _window_of(leaves, depth, legacy)
            if state:
                # partially resident: pad the fully streamed window less the streamed leaves' window
                streamed = [
                    _group_nbytes(g) for g in groups if not getattr(g, "_unsloth_resident", False)
                ]
                window = max(0, window - _window_of(streamed, depth, legacy))
            total += window
        return total
    except Exception:  # noqa: BLE001
        return None


def encoder_window_pad_mib(pipe: Any) -> Optional[tuple[int, int]]:
    """``(share of stream_window_pad_mib, prompt-encode phase window)``; None when off, unknown or nothing is resident."""
    if not encoder_pad_phase_enabled():
        return None
    share = _encoder_stream_window_mib(pipe)
    window = _encoder_stream_window_mib(pipe, legacy = False)
    if not share or window is None:
        return None
    return int(share), int(window)


def vae_saver_tag(tiling: Any, slicing: Any) -> str:
    """The VAE savers in force, as the learned-peak key names them."""
    return "+".join(name for name, on in (("tiled", tiling), ("sliced", slicing)) if on) or "full"


def denoiser_quant_label(pipe: Any) -> str:
    """Stable label of the denoiser weights' format for the learned-peak key: torchao subclasses, GGUF, int8 / uint8
    packed, fp8-stored (codes in buffers, widened per layer: ``fp8_stored:<float dtypes>#<variant>``), or the dense
    dtype."""
    try:
        import torch

        dits = [
            getattr(pipe, name, None)
            for name in ("transformer", "transformer_2", "unconditional_transformer", "unet")
        ]
        dits = [d for d in dits if isinstance(d, torch.nn.Module)]
        if not dits:
            return "none"
        classes: set[str] = set()
        for dit in dits:
            classes |= _torchao_weight_classes(dit)
        if classes:
            return "torchao:" + "+".join(sorted(classes)) + _quant_variant_tag(dits)
        dtypes: set[str] = set()
        from .diffusion_compile_cache import _adapter_path

        for dit in dits:
            for name, param in dit.named_parameters():
                if _adapter_path(name):
                    continue
                if type(param).__name__ == "GGUFParameter":
                    return "gguf"
                if param.dtype in (torch.int8, torch.uint8):
                    dtypes.add("int8")
                elif param.is_floating_point():
                    dtypes.add(str(param.dtype).replace("torch.", ""))
        if "int8" in dtypes:
            return "packed:int8" + _quant_variant_tag(dits)
        if any(_holds_fp8_stored(dit) for dit in dits):
            # Never the dense key: same model file, same float dtype, but a per-layer widen the dense run lacks.
            return "fp8_stored:" + "+".join(sorted(dtypes)) + _quant_variant_tag(dits)
        return "dense:" + "+".join(sorted(dtypes)) if dtypes else "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def _quant_variant_tag(dits: list) -> str:
    """``#`` plus a short digest of the denoisers' quant graph variant (``graph_variant``, the compile cache's key):
    plain vs ConvRot, W8A8 vs weight-only, hosted vs runtime scales share a weight class but not their kernels or
    workspaces. ``#unknown`` when it cannot be read (the label then neither reads nor records a peak)."""
    try:
        import hashlib
        import json

        from .diffusion_compile_cache import graph_variant

        variants = [graph_variant(dit, skip_adapters = True) for dit in dits]
        if any(isinstance(v.get("weights"), str) for v in variants):
            return "#unknown"
        blob = json.dumps(variants, sort_keys = True, default = str)
        return "#" + hashlib.sha256(blob.encode()).hexdigest()[:12]
    except Exception:  # noqa: BLE001
        return "#unknown"


def _loaded_component_mib(pipe: Any) -> Optional[dict[str, tuple[int, str]]]:
    """name -> (MiB, role in 'dit' / 'text_encoder' / 'other') from the bytes on the card (a torchao int8 weight
    counts its int8 data + scales); None when unreadable."""
    try:
        import torch

        out: dict[str, tuple[int, str]] = {}
        for name, module in (getattr(pipe, "components", {}) or {}).items():
            if not isinstance(module, torch.nn.Module):
                continue
            seen: set[int] = set()
            nbytes = 0
            for tensor in (*module.parameters(), *module.buffers()):
                if id(tensor) in seen:
                    continue
                seen.add(id(tensor))
                nbytes += getattr(tensor, CARD_BYTES_ATTR, 0) or sum(_storage_nbytes(tensor))
            name = str(name)
            role = (
                "dit"
                if name in ("transformer", "transformer_2", "unconditional_transformer")
                else "text_encoder"
                if name.startswith("text_encoder")
                else "other"
            )
            out[name] = (-(-nbytes // (1024 * 1024)), role)
        return out
    except Exception:  # noqa: BLE001 - an optional refinement
        return None


RESIDENT_DIT_ENV = "UNSLOTH_DIFFUSION_RESIDENT_DIT"
# Resident slack: 10% of card (min 1 GiB) for fragmentation and lazy kernels; peak covers the rest.
_RESIDENT_DIT_SLACK_FRACTION = 0.10
_RESIDENT_DIT_SLACK_MIN_MIB = 1024


def _resident_dit_slack_mib(memory: Any) -> int:
    """The measured-residency margin, or what the user's VRAM Budget keeps free when larger (as the planner reserve)."""
    base = getattr(memory, "total_mib", None) or getattr(memory, "free_mib", None) or 0
    return max(
        _RESIDENT_DIT_SLACK_MIN_MIB,
        int(int(base) * _RESIDENT_DIT_SLACK_FRACTION),
        _device_user_budget_reserve_mib(memory, int(base)),
    )


def _resident_dit_fits(memory: Any, dit_mib: int, headroom_mib: int, other_mib: int) -> bool:
    """Whole denoiser + non-encoder companions + measured peak x margin + slack within free memory, encoders streamed."""
    if _env_off(RESIDENT_DIT_ENV):
        return False
    free = getattr(memory, "free_mib", None)
    if free is None:
        return False
    return int(dit_mib) + int(other_mib) + int(headroom_mib) + _resident_dit_slack_mib(
        memory
    ) <= int(free)


STREAMED_RESIDENCY_ENV = "UNSLOTH_DIFFUSION_STREAMED_RESIDENCY"

# "0": encoders beside a whole-resident transformer keep only the flat room (none on the streaming tier).
TE_RESIDENT_ROOM_ENV = "UNSLOTH_DIFFUSION_TE_RESIDENT_ROOM"
EDIT_WIDE_TE_COVER_ENV = "UNSLOTH_DIFFUSION_EDIT_WIDE_TE_COVER"
TE_YIELDS_ATTR = "_unsloth_te_yields_to_edit"
TE_BACKGROUND_RESTORE_ENV = "UNSLOTH_DIFFUSION_TE_BACKGROUND_RESTORE"


def _mark_te_yields(pipe: Any, yields: bool) -> None:
    try:
        setattr(pipe, TE_YIELDS_ATTR, bool(yields))
        for name, module in (getattr(pipe, "components", {}) or {}).items():
            if str(name).startswith("text_encoder") and module is not None:
                setattr(module, TE_YIELDS_ATTR, bool(yields))
    except Exception:  # noqa: BLE001
        pass


def te_yields_to_edit(pipe: Any) -> bool:
    return bool(getattr(pipe, TE_YIELDS_ATTR, False))


def _free_reading_untrusted() -> bool:
    """True where ``mem_get_info``'s free half over-reports (Windows ROCm, utils.hardware); False when unknown."""
    try:
        from utils.hardware import rocm_windows_free_is_untrusted
        return bool(rocm_windows_free_is_untrusted())
    except Exception:  # noqa: BLE001 - no hardware helper: the reading stands, as for every other placement
        return False


def _resident_te_room_mib(
    memory: Any, encoders_mib: int, dit_mib: int, headroom_mib: int, other_mib: int
) -> int:
    """Encoder MiB resident beside a whole transformer: free less slack, measured peak, other components and the
    transformer (no reserve: free already excludes the CUDA context). 0 when off, unreadable or on Windows ROCm."""
    free = getattr(memory, "free_mib", None)
    if free is None or _env_off(TE_RESIDENT_ROOM_ENV) or _free_reading_untrusted():
        return 0
    return min(
        int(encoders_mib),
        max(
            0,
            int(free)
            - _resident_dit_slack_mib(memory)
            - int(other_mib)
            - int(headroom_mib)
            - int(dit_mib),
        ),
    )


@functools.lru_cache(maxsize = 1)
def _diffusers_takes_block_modules() -> bool:
    """Whether the installed diffusers' ``apply_group_offloading`` accepts ``block_modules``."""
    try:
        import inspect

        from diffusers.hooks import apply_group_offloading
        return "block_modules" in inspect.signature(apply_group_offloading).parameters
    except Exception:  # noqa: BLE001 - no diffusers / unreadable: the stock grouping
        return False


def _block_stacks(module: Any) -> list:
    """The block stacks block-level group offload streams: ``ModuleList`` / ``Sequential`` children, plus the stacks of
    the ModuleDicts ``_dict_block_modules`` hands to diffusers as ``block_modules``."""
    import torch

    stacks = []
    dicts = set(_dict_block_modules(module)) if _diffusers_takes_block_modules() else set()
    for name, child in module.named_children():
        if isinstance(child, (torch.nn.ModuleList, torch.nn.Sequential)):
            stacks.append(child)
        elif name in dicts:
            stacks.extend(child.values())
    return stacks


def _stream_window_mib(pipe: Any) -> int:
    """Device MiB the block prefetcher holds in flight: ``depth + 1`` of the largest denoiser block, or -1."""
    try:
        import torch

        from .diffusion_offload_prefetch import prefetch_depth

        largest = 0
        for name, module in (getattr(pipe, "components", {}) or {}).items():
            if str(name) not in ("transformer", "transformer_2", "unconditional_transformer"):
                continue
            if not isinstance(module, torch.nn.Module):
                continue
            for child in _block_stacks(module):
                for block in child:
                    seen: set[int] = set()
                    nbytes = 0
                    for t in (*block.parameters(), *block.buffers()):
                        if id(t) not in seen:
                            seen.add(id(t))
                            nbytes += sum(_storage_nbytes(t))
                    largest = max(largest, nbytes * DEFAULT_GROUP_BLOCKS)
        if largest <= 0:
            return -1
        return -(-largest * (prefetch_depth() + 1) // (1024 * 1024))
    except Exception:  # noqa: BLE001
        return -1


def _streamed_dit_room_mib(memory: Any, headroom_mib: int, other_mib: int, window_mib: int) -> int:
    """Partial room: the whole-resident fit plus the prefetch window, not the flat reserve AND base overhead."""
    free = getattr(memory, "free_mib", None)
    if free is None or window_mib < 0 or _env_off(STREAMED_RESIDENCY_ENV):
        return 0
    return max(
        0,
        int(free)
        - _resident_dit_slack_mib(memory)
        - int(other_mib)
        - int(headroom_mib)
        - int(window_mib),
    )


# Size a streamed denoiser's resident blocks from the denoise phase (encode/decode release around it); "0" = whole-render peak.
DENOISE_PHASE_RESIDENCY_ENV = "UNSLOTH_DIFFUSION_DENOISE_PHASE_RESIDENCY"
_PHASE_DENOISE_COLUMN = 1
_PHASE_UNTILED_DECODE_COLUMN = 2
_PHASE_TILED_DECODE_COLUMN = 3


def denoise_phase_residency_enabled() -> bool:
    return not _env_off(DENOISE_PHASE_RESIDENCY_ENV)


# (denoise, tiled decode) MiB, streamed int8, default tier, 1024^2, window excluded, no margin; measured on an L4 at
# 6 GiB. The resident table (901 / 2437) left ~2 GiB unused. "0" = the resident table.
STREAMED_PHASE_SEED_ENV = "UNSLOTH_DIFFUSION_STREAMED_PHASE_SEED"
_MEASURED_STREAMED_PHASE_MIB: dict[str, tuple[int, int]] = {
    "flux.3-klein": (308, 904),
}


def _streamed_phase_seed(
    family: Optional[str], speed_mode: Optional[str], quant: Optional[str], tiled: bool
) -> Optional[tuple[int, int]]:
    if _env_off(STREAMED_PHASE_SEED_ENV) or not tiled or str(speed_mode or "") != "default":
        return None
    if "int8" not in str(quant or "").split("|", 1)[0].lower():
        return None
    return _MEASURED_STREAMED_PHASE_MIB.get(str(family or "").lower())


def _top_level_group_mib(pipe: Any) -> Optional[int]:
    """MiB of largest top-level group, onloaded whole if not resident; None if unreadable."""
    try:
        import torch

        largest = 0
        for name, module in (getattr(pipe, "components", {}) or {}).items():
            if str(name) not in ("transformer", "transformer_2", "unconditional_transformer"):
                continue
            if not isinstance(module, torch.nn.Module):
                continue
            blocks: set[int] = set()
            for child in _block_stacks(module):
                blocks.update(id(t) for t in (*child.parameters(), *child.buffers()))
            seen: set[int] = set()
            nbytes = 0
            for t in (*module.parameters(), *module.buffers()):
                if id(t) in seen or id(t) in blocks:
                    continue
                seen.add(id(t))
                nbytes += sum(_storage_nbytes(t))
            largest = max(largest, -(-nbytes // (1024 * 1024)))
        return largest
    except Exception:  # noqa: BLE001
        return None


def _denoise_phase_reserve(
    pipe: Any,
    *,
    family: Optional[str],
    speed_mode: Optional[str],
    quant: Optional[str],
    static_seed: bool,
    window_mib: int,
    tiled: bool,
) -> Optional[tuple[int, tuple[int, int, bool]]]:
    """``(denoise MiB, (decode peak MiB, bucket pixels, quadratic))`` for a 1024x1024 render, or None.

    The denoise MiB is what the steps allocate above the resident weights besides the prefetch window (margin
    included): the larger of the static denoise seed (``_MEASURED_IMAGE_ACTIVATION_MIB``, window excluded) and this
    build's learned pre-decode peak less the part of the window it is sure to hold (learned peaks are on the streamed
    scale, ``stream_window_pad_mib``, at the prefetch depth they were recorded with), so no window is charged twice. The decode peak (no margin) is the larger of the
    static decode seed for the VAE savers in force and the learned unpadded decode phase. None when neither source
    covers both phases, when a learned whole-render peak has no consistent phase split (its phases are unknown), or
    when the switch is off."""
    if not denoise_phase_residency_enabled() or _env_off(MEASURED_ACTIVATION_ENV):
        return None
    try:
        from .diffusion_measured_peaks import (
            PHASE_DECODE_UNPADDED,
            PHASE_PRE_DECODE,
            lookup_bucket,
        )

        name = str(family or "").lower()
        denoise = decode = None
        pixels, quadratic = DEFAULT_IMAGE_WIDTH * DEFAULT_IMAGE_HEIGHT, False
        phases = _MEASURED_IMAGE_ACTIVATION_MIB.get(name)
        if (
            static_seed
            and phases is not None
            and bool(getattr(pipe, "_unsloth_phase_seeds", False))
            and str(speed_mode or "") in _MEASURED_PEAK_SPEED_MODES
        ):
            row = phases[1 if speed_mode == "max" else 0]
            streamed = _streamed_phase_seed(family, speed_mode, quant, tiled)
            if streamed is not None:
                row = (row[0], streamed[0], row[2], streamed[1], row[4])
            denoise = int(math.ceil(row[_PHASE_DENOISE_COLUMN] * _MEASURED_PEAK_MARGIN))
            decode = int(row[_PHASE_TILED_DECODE_COLUMN if tiled else _PHASE_UNTILED_DECODE_COLUMN])
        if quant is not None:
            whole = lookup_bucket(family = family, quant = quant, speed_mode = speed_mode)
            if whole is not None:
                split = learned_phase_split(family, quant, speed_mode)
                if split is None:
                    return None
                from .diffusion_offload_prefetch import prefetch_depth

                # Depth not in key: credit only the depth-1 sample, avoiding double-credit.
                held = max(0, int(window_mib)) * 2 // (prefetch_depth() + 1)
                learned_pre = int(math.ceil(split[PHASE_PRE_DECODE] * _MEASURED_PEAK_MARGIN)) - held
                denoise = max(int(denoise or 0), learned_pre, 0)
                decode = max(int(decode or 0), int(split[PHASE_DECODE_UNPADDED]))
                pixels, quadratic = int(split["pixels"]), bool(split["quadratic"])
        if denoise is None or not decode:
            return None
        step = _MEASURED_PEAK_ROUND_MIB
        return int(-(-int(denoise) // step) * step), (int(decode), int(pixels), bool(quadratic))
    except Exception:  # noqa: BLE001 - unreadable: the whole-render placement
        return None


def _denoiser_compute_bytes(pipe: Any) -> Optional[int]:
    """Denoiser compute element size for the dense table: 2 (fp16), 4 (fp32); None for bf16 / unreadable."""
    try:
        import torch
        for name in ("transformer", "unet"):
            module = getattr(pipe, name, None)
            dtype = getattr(module, "dtype", None) if module is not None else None
            if dtype is not None:
                return {torch.float16: 2, torch.float32: 4}.get(dtype)
    except Exception:  # noqa: BLE001
        pass
    return None


_DENOISER_FIRST_REASON = (
    "the text encoders stream instead of staying resident: that keeps {streamed} MiB of the denoiser resident "
    "rather than {resident} MiB (the denoiser runs every step, the encoders once per prompt)"
)


def refine_plan_from_loaded_weights(
    pipe: Any,
    plan: MemoryPlan,
    *,
    family: Optional[str],
    speed_mode: Optional[str],
    logger: Any = None,
    **labels: Optional[str],
) -> MemoryPlan:
    """Re-place a streamed auto load from loaded weights, denoiser first; flat plan keeps encoders
    resident once their floor fits; streamed encoders only if more denoiser stays resident.

    ``graphs="on"`` reads the envelope of both graph modes' learned peaks. A placement that leaves the denoiser
    streamed never arms graphs where the guidance branches pair per streamed block (arm_graphs_after_placement), so
    it is sized from the graph-free peak instead when that placement is still streamed (graphs then stay off) and
    keeps more of the denoiser resident (or the graph-free peak needs more room); one the graph-free peak would make
    fully resident keeps the graph envelope, since graphs would arm there."""
    try:
        pipe.__dict__.pop(PLANNED_GRAPHS_OFF_ATTR, None)
    except Exception:  # noqa: BLE001
        pass
    if (
        labels.get("graphs") == "on"
        and not _env_off(GRAPHS_OFF_PLACEMENT_ENV)
        and not _may_split_across_cards(plan)
    ):
        try:
            on = _refine_chain(pipe, plan, family, speed_mode, None, labels)
            if _denoiser_partly_streamed(on) and graphs_off_when_streamed(pipe):
                off_labels = {**labels, "graphs": "off"}
                pipe.__dict__.pop(_STARVED_HEADROOM_ATTR, None)
                try:
                    off = _refine_chain(pipe, plan, family, speed_mode, None, off_labels)
                finally:
                    starved = pipe.__dict__.pop(_STARVED_HEADROOM_ATTR, None)
                if (
                    _headroom_mib(off) > 0
                    and _denoiser_partly_streamed(off)
                    and not (_cfg_off_only(off) and not _cfg_off_only(on))
                    and (
                        _resident_dit_mib(off) > _resident_dit_mib(on)
                        # an unrefined graph envelope read no reserve (0 is not a 0 MiB reserve): residency decides
                        or (_headroom_mib(on) > 0 and _headroom_mib(off) > _headroom_mib(on))
                        or (
                            _learned_peak(on)
                            and _denoise_headroom_mib(off) > _denoise_headroom_mib(on)
                        )
                    )
                ) or (
                    # graph-free peak leaves no room for a group, yet the envelope sized groups from a smaller reserve
                    starved is not None
                    and _headroom_mib(off) == 0
                    and _denoiser_partly_streamed(off)
                    and not (starved[1] and not _cfg_off_only(on))
                    and 0 < _headroom_mib(on) < starved[0]
                ):
                    # marked first: a pipe refusing the mark keeps the graph envelope (outer except)
                    setattr(pipe, PLANNED_GRAPHS_OFF_ATTR, True)
                    labels = off_labels
                    if logger is not None:
                        logger.info(
                            "diffusion.memory: placed from the graph-free peak (the denoiser stays "
                            "streamed, so CUDA graphs stay off for this load)"
                        )
        except Exception as exc:  # noqa: BLE001 - keep the graph envelope
            if logger is not None:
                logger.debug("diffusion.memory: graph-free placement skipped (%s)", exc)
    chosen = _refine_chain(pipe, plan, family, speed_mode, logger, labels)
    try:
        pipe.__dict__.pop(_STARVED_HEADROOM_ATTR, None)
    except Exception:  # noqa: BLE001
        pass
    return chosen


# Set on a pipe placed from the graph-free learned peak: arm_graphs_after_placement then keeps graphs off.
PLANNED_GRAPHS_OFF_ATTR = "_unsloth_planned_graphs_off"
_STARVED_HEADROOM_ATTR = "_unsloth_starved_headroom"
# 0 = always size a graphs-on load from the envelope of both graph modes (the pre-fix behaviour).
GRAPHS_OFF_PLACEMENT_ENV = "UNSLOTH_DIFFUSION_GRAPHS_OFF_PLACEMENT"


def planned_graphs_off(pipe: Any) -> bool:
    return bool(getattr(pipe, PLANNED_GRAPHS_OFF_ATTR, False))


def _resident_dit_mib(plan: Any) -> int:
    return int(getattr(plan, "resident_transformer_mib", None) or 0)


def _headroom_mib(plan: Any) -> int:
    """The whole-render reserve the placement was sized from (a streamed placement reads its streamed peak)."""
    est = getattr(plan, "estimates", None) or {}
    return int(
        est.get("measured_streamed_headroom_mib") or est.get("measured_runtime_headroom_mib") or 0
    )


def _denoise_headroom_mib(plan: Any) -> int:
    """The reserve the resident denoiser groups were sized from: the denoise phase when split, else the whole render."""
    est = getattr(plan, "estimates", None) or {}
    return int(est.get("measured_denoise_phase_headroom_mib") or _headroom_mib(plan))


def _learned_peak(plan: Any) -> bool:
    return bool((getattr(plan, "estimates", None) or {}).get("measured_learned_peak_mib"))


def _cfg_off_only(plan: Any) -> bool:
    return bool((getattr(plan, "estimates", None) or {}).get("measured_learned_cfg_off"))


def _denoiser_partly_streamed(plan: Any) -> bool:
    """The plan streams part of a loaded denoiser (some block groups stay off the card); an unrefined streamed plan
    (no room for a resident group) streams all of it."""
    if not bool(getattr(plan, "stream_transformer", True)):
        return False
    if getattr(plan, "offload_policy", None) not in (OFFLOAD_GROUP, OFFLOAD_STREAMING):
        return False
    resident = int(getattr(plan, "resident_transformer_mib", None) or 0)
    estimates = getattr(plan, "estimates", None) or {}
    dit = estimates.get("loaded_transformer_mib") or estimates.get(
        "small_host_loaded_transformer_mib"
    )
    if not dit:
        return resident == 0
    return resident < int(dit)


def _may_split_across_cards(plan: Any) -> bool:
    """A second card could take part of this load (refine_plan_for_multigpu sizes it from the same estimates, and a
    resident split arms graphs): keep the graph envelope there."""
    try:
        from .diffusion_multigpu import current_selection  # noqa: PLC0415 - import cycle
        selection = current_selection()
        return selection is not None and bool(selection.secondaries)
    except Exception:  # noqa: BLE001 - unknown: keep the graph envelope
        return True


def graphs_off_when_streamed(pipe: Any) -> bool:
    """True when a streamed placement of this pipe turns CUDA graphs off (arm_graphs_after_placement): offload graphs
    disabled, or the guidance branches would pair per streamed block. Asked before placement, so only the checks
    the offload hooks do not decide; a placement that still declines the pairing keeps graphs off
    (``PLANNED_GRAPHS_OFF_ATTR``) rather than replay graphs above the reserve."""
    try:
        from . import diffusion_cuda_graph as cuda_graph  # noqa: PLC0415 - import cycle
        from .diffusion_block_graph import block_graphs_requested  # noqa: PLC0415

        if block_graphs_requested():
            # opted-in per-block graphs arm on a streamed denoiser too, offload graphs off or not
            return False
        if not cuda_graph.offload_graphs_enabled():
            return True
        from .diffusion_cfg_batch import cfg_pair_decline_before_placement  # noqa: PLC0415

        return cfg_pair_decline_before_placement(pipe) is None
    except Exception:  # noqa: BLE001 - unknown: keep the graph envelope
        return False


def _refine_chain(
    pipe: Any,
    plan: MemoryPlan,
    family: Optional[str],
    speed_mode: Optional[str],
    logger: Any,
    labels: dict,
) -> MemoryPlan:
    refined = _refine_plan_from_loaded_weights(
        pipe, plan, family = family, speed_mode = speed_mode, logger = logger, **labels
    )
    chosen = _refine_streamed_alternative(pipe, plan, refined, family, speed_mode, logger, labels)
    _mark_te_yields(
        pipe,
        bool((getattr(chosen, "estimates", None) or {}).get("te_yields_to_edit"))
        and bool(getattr(chosen, "resident_text_encoder_mib", None)),
    )
    return chosen


def _refine_streamed_alternative(
    pipe: Any,
    plan: MemoryPlan,
    refined: MemoryPlan,
    family: Optional[str],
    speed_mode: Optional[str],
    logger: Any,
    labels: dict,
) -> MemoryPlan:
    if (
        getattr(plan, "requested_mode", None) != MEMORY_MODE_AUTO
        or plan.offload_policy != OFFLOAD_GROUP
        or bool(getattr(plan, "stream_text_encoders", False))
        or not bool(getattr(plan, "stream_transformer", True))
        or plan.estimates.get("text_encoder_dense_mib") is None
    ):
        return refined
    try:
        streamed = _refine_plan_from_loaded_weights(
            pipe,
            replace(plan, stream_text_encoders = True),
            family = family,
            speed_mode = speed_mode,
            logger = None,
            **labels,
        )
        resident_dit = int(getattr(refined, "resident_transformer_mib", None) or 0)
        streamed_dit = int(getattr(streamed, "resident_transformer_mib", None) or 0)
        if streamed_dit <= resident_dit:
            return refined
        reason = _DENOISER_FIRST_REASON.format(streamed = streamed_dit, resident = resident_dit)
        if logger is not None:
            logger.info("diffusion.memory: %s", reason)
        return replace(
            streamed,
            reasons = streamed.reasons + (reason,),
            estimates = {**streamed.estimates, "denoiser_first_resident_te_dit_mib": resident_dit},
        )
    except Exception as exc:  # noqa: BLE001 - keep the encoders-resident refinement
        if logger is not None:
            logger.debug("diffusion.memory: streamed-encoder comparison skipped (%s)", exc)
        return refined


def _denoiser_is_dense_bf16(pipe: Any) -> bool:
    """A plain bf16 denoiser: no torchao, packed (GGUF / int8) or fp8-stored weights."""
    try:
        import torch

        module = next(
            (
                getattr(pipe, n, None)
                for n in ("transformer", "unet")
                if getattr(pipe, n, None) is not None
            ),
            None,
        )
        if module is None or getattr(module, "dtype", None) != torch.bfloat16:
            return False
        if _pipe_denoisers_hold_torchao(pipe) or _pipe_denoisers_hold_packed(pipe):
            return False
        return not any(
            _holds_fp8_stored(getattr(pipe, n, None))
            for n in ("transformer", "transformer_2", "unet")
        )
    except Exception:  # noqa: BLE001 - unreadable: keep the streamed plan
        return False


_WHOLE_MODULE_KEPT_REASON = (
    "whole-module offload ran the {dit} MiB denoiser whole below the streamed tiers' {floor} MiB floor; it still "
    "fits, and uploading it once per call beats streaming it every step"
)
_WHOLE_MODULE_COST_REASON = (
    " (measured {h2d:.0f} GiB/s host-to-device and {tflops:.0f} bf16 TFLOPS: {model:.2f} s vs {group:.2f} s "
    "streamed for a {steps}-step {side}px render)"
)
_WHOLE_MODULE_DECLINED_REASON = (
    "streaming kept over whole-module offload of the {dit} MiB denoiser: measured {h2d:.0f} GiB/s host-to-device "
    "and {tflops:.0f} bf16 TFLOPS price a {steps}-step {side}px render at {model:.2f} s whole vs {group:.2f} s streamed"
)

_WHOLE_MODULE_PAGEABLE_REASON = (
    "streaming kept over whole-module offload of the {dit} MiB denoiser: {avail} MiB of host RAM cannot also hold "
    "pinned copies of it and the {te} MiB text encoder ({reserve} MiB reserve), and on ROCm a whole-module upload "
    "from pageable memory left hipBLASLt unable to load its kernels (RX 9060 XT, 15 GB host: every denoise step hung)"
)
# ``0`` turns the ROCm pageable-upload refusal off.
WHOLE_MODULE_ROCM_PAGEABLE_ENV = "UNSLOTH_DIFFUSION_ROCM_WHOLE_PAGEABLE_GUARD"
_PIN_SLAB_OVERHEAD = 1.06  # pinned slabs round each weight up


def _rocm_whole_upload_pageable(dit_mib: int, te_mib: int) -> Optional[dict]:
    """ROCm only: reason fields when the auto pin gate (same available / reserve reading) would leave the
    whole-module denoiser pageable, else None."""
    if _env_off(WHOLE_MODULE_ROCM_PAGEABLE_ENV):
        return None
    try:
        import torch
        if not is_rocm_torch(torch):
            return None
    except Exception:  # noqa: BLE001 - no torch: nothing uploads
        return None
    if _pin_mode() == "on":
        return None
    available, total = _available_system_memory_mib(), _host_ram_capacity_mib()
    if available is None or total is None:
        return None
    reserve = max(_PIN_RESERVE_MIN_BYTES >> 20, int(int(total) * _PIN_RESERVE_FRACTION))
    pinned = int((max(0, int(dit_mib)) + max(0, int(te_mib))) * _PIN_SLAB_OVERHEAD)
    if int(available) - pinned >= reserve:
        return None
    return {
        "dit": int(dit_mib),
        "te": int(te_mib),
        "avail": int(available),
        "reserve": int(reserve),
    }


# ``auto``: whole-module offload only where priced cheaper; ``1`` always (#15129); ``0`` never.
WHOLE_MODULE_OFFLOAD_ENV = "UNSLOTH_DIFFUSION_WHOLE_MODULE_OFFLOAD"
WHOLE_MODULE_PER_REQUEST_ENV = "UNSLOTH_DIFFUSION_WHOLE_MODULE_PER_REQUEST"
WHOLE_TIER_ATTR = "_unsloth_whole_tier"


def per_request_whole_enabled() -> bool:
    return not _env_off(WHOLE_MODULE_PER_REQUEST_ENV)


# Un-overlapped whole upload vs one streamed step's transfer: 1.47x B200, 1.27-1.58x RTX PRO 6000 (klein-4B bf16).
_WHOLE_UPLOAD_FACTOR = 1.5
# Resident step time / probe-priced FLOPs: 1.38 B200, 0.97 RTX PRO 6000; 1.0 picks right on both, 1.35 does not.
_DIT_COMPUTE_EFFICIENCY = 1.0
_COST_CANVAS_PX = 1024
# 2x2 patches of an 8x VAE latent
_DIT_PIXELS_PER_TOKEN = 16

_OFFLOAD_COST_PROBES: dict = {}


def _offload_cost_measurements() -> Optional[tuple[float, float]]:
    """(pinned H2D GiB/s, bf16 TFLOPS), cached per device; best of a few runs; None off CUDA."""
    result = None
    key = None
    try:
        import torch

        # integrated GPU: the probe's pinned buffer only takes RAM from the card; unpriced keeps the whole-module plan
        if not torch.cuda.is_available() or is_rocm_torch(torch) or not host_pinning_allowed():
            return None
        key = torch.cuda.current_device()
        if key in _OFFLOAD_COST_PROBES:
            return _OFFLOAD_COST_PROBES[key]
        device = torch.device("cuda", key)
        with torch.cuda.device(device):
            nbytes = 256 << 20
            host = torch.empty(nbytes, dtype = torch.uint8, pin_memory = True)
            dev = torch.empty(nbytes, dtype = torch.uint8, device = device)
            a = torch.randn(4096, 3072, dtype = torch.bfloat16, device = device)
            b = torch.randn(3072, 3072, dtype = torch.bfloat16, device = device)
            start, end = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)

            def _best_ms(fn, reps: int, inner: int) -> float:
                fn()
                torch.cuda.synchronize()
                best = float("inf")
                for _ in range(reps):
                    start.record()
                    for _ in range(inner):
                        fn()
                    end.record()
                    end.synchronize()
                    best = min(best, start.elapsed_time(end) / inner)
                return best

            copy_ms = _best_ms(lambda: dev.copy_(host, non_blocking = True), 3, 2)
            gemm_ms = _best_ms(lambda: torch.mm(a, b), 3, 10)
            del host, dev, a, b
            torch.cuda.empty_cache()
        if copy_ms > 0 and gemm_ms > 0:
            result = (
                (nbytes / 2**30) / (copy_ms / 1000.0),
                2.0 * 4096 * 3072 * 3072 / (gemm_ms / 1000.0) / 1e12,
            )
    except Exception:  # noqa: BLE001 - unmeasurable: the caller keeps its unpriced choice
        result = None
    if key is not None:
        _OFFLOAD_COST_PROBES[key] = result
    return result


def _whole_module_offload_costs(
    dit_mib: int,
    *,
    steps: int,
    h2d_gib_s: float,
    bf16_tflops: float,
    side_px: int = _COST_CANVAS_PX,
    tokens: Optional[int] = None,
) -> tuple[float, float]:
    """(whole-module, streamed) denoiser seconds for one ``steps``-step render.

    streamed = ``steps * max(compute, transfer)``; transfer counts the whole denoiser even when partly resident (B200
    klein step stayed 0.145-0.170 s at 0-6751 of 7393 MiB resident). whole = one un-overlapped upload + resident steps.
    """
    gib = max(0, int(dit_mib)) / 1024.0
    transfer = gib / max(float(h2d_gib_s), 1e-6)
    params = max(0, int(dit_mib)) * 2**20 / 2.0  # bf16
    if tokens is None:
        tokens = (int(side_px) // _DIT_PIXELS_PER_TOKEN) ** 2
    compute = (
        _DIT_COMPUTE_EFFICIENCY * 2.0 * params * tokens / (max(float(bf16_tflops), 1e-6) * 1e12)
    )
    n = max(1, int(steps))
    whole = _WHOLE_UPLOAD_FACTOR * transfer + n * compute
    streamed = n * max(compute, transfer)
    return whole, streamed


def prefer_whole_module_offload(
    pipe: Any,
    refined: MemoryPlan,
    *,
    logger: Any = None,
    steps: Optional[int] = None,
    family: Optional[str] = None,
) -> MemoryPlan:
    """``refined``, or whole-module offload in its place where it beats streaming. With ``steps`` the switch is
    priced from this card's measured bandwidth and bf16 throughput (RTX PRO 6000 streams faster at 4 steps, B200 does
    not); unmeasurable or without ``steps`` it is kept. Plain bf16 only: an fp16 T4 run pointed the other way.
    A ``_CALIBRATED_KEEPS_WHOLE_MODULE`` family's measured plan is priced as the streamed plan it replaced.
    """
    switch = (os.environ.get(WHOLE_MODULE_OFFLOAD_ENV) or "auto").strip().lower()
    if switch in ("0", "off", "false", "no", "never"):
        return refined
    try:
        if (
            getattr(refined, "requested_mode", None) != MEMORY_MODE_AUTO
            or refined.offload_policy != OFFLOAD_GROUP
            or getattr(refined, "secondary_ordinal", None) is not None
        ):
            return refined
        est = refined.estimates
        if est.get(_POOL_STREAMS_DENOISER):
            return refined
        calibrated = bool(
            str(family or "") in _CALIBRATED_KEEPS_WHOLE_MODULE
            and est.get("calibrated_over_streamed_transformer")
        )
        if not calibrated and not bool(getattr(refined, "stream_transformer", True)):
            return refined
        model_dense, companions = est.get("model_dense_mib"), est.get("companion_dense_mib")
        floors = [
            int(f)
            for f in (est.get("group_floor_mib"), est.get("group_floor_streamed_te_mib"))
            if f is not None
        ]
        if model_dense is None or companions is None or not floors:
            return refined
        transformer = int(model_dense) - int(companions)
        te = max(0, int(est.get("text_encoder_dense_mib") or 0))
        others = max(0, int(companions) - te)
        floor = min(floors)
        if transformer <= 0 or max(transformer, te, others) >= floor:
            return refined
        if not _denoiser_is_dense_bf16(pipe):
            return refined
        # A refined plan pinning the whole denoiser runs every step resident: kept.
        sizes = _loaded_component_mib(pipe) or {}
        dit = sum(m for m, r in sizes.values() if r == "dit") or transformer
        if not calibrated and int(getattr(refined, "resident_transformer_mib", None) or 0) >= dit:
            return refined
        pageable = (
            None
            if switch in ("1", "on", "true", "yes", "always")
            else _rocm_whole_upload_pageable(dit, te)
        )
        if pageable is not None:
            declined = _WHOLE_MODULE_PAGEABLE_REASON.format(**pageable)
            if logger is not None:
                logger.info("diffusion.memory: %s", declined)
            return replace(
                refined,
                reasons = refined.reasons + (declined,),
                estimates = {**refined.estimates, "whole_module_declined": "rocm_pageable_upload"},
            )
        reason = _WHOLE_MODULE_KEPT_REASON.format(dit = transformer, floor = floor)
        priced: dict = {}
        if (
            steps is not None
            and switch not in ("1", "on", "true", "yes", "always")
            and getattr(pipe, "transformer", None) is not None
        ):
            measured = _offload_cost_measurements()
            if measured is not None:
                h2d, tflops = measured
                whole, streamed = _whole_module_offload_costs(
                    dit, steps = int(steps), h2d_gib_s = h2d, bf16_tflops = tflops
                )
                fields = dict(
                    dit = dit,
                    h2d = h2d,
                    tflops = tflops,
                    model = whole,
                    group = streamed,
                    steps = int(steps),
                    side = _COST_CANVAS_PX,
                )
                priced = {
                    "whole_module_cost_s": round(whole, 4),
                    "streamed_cost_s": round(streamed, 4),
                    "whole_module_cost_steps": int(steps),
                    "measured_h2d_gib_s": round(h2d, 2),
                    "measured_bf16_tflops": round(tflops, 1),
                }
                if whole >= streamed:
                    declined = _WHOLE_MODULE_DECLINED_REASON.format(**fields)
                    if logger is not None:
                        logger.info("diffusion.memory: %s", declined)
                    if calibrated:
                        return refined
                    if per_request_whole_enabled():
                        try:
                            setattr(
                                pipe,
                                WHOLE_TIER_ATTR,
                                {"dit_mib": int(dit), "h2d_gib_s": h2d, "bf16_tflops": tflops},
                            )
                        except Exception:  # noqa: BLE001 - the load-time plan then stays for every request
                            pass
                    return replace(
                        refined,
                        reasons = refined.reasons + (declined,),
                        estimates = {**refined.estimates, **priced},
                    )
                reason += _WHOLE_MODULE_COST_REASON.format(**fields)
        if logger is not None:
            logger.info("diffusion.memory: %s", reason)
        kept = dict(refined.estimates)
        if calibrated:
            # the generate guard prices it as main's flat whole-module plan
            kept.pop("calibrated_headroom_mib", None)
        try:
            # whole-module offload replaces any graph-free group placement: graphs may arm on it, so the learned-peak
            # key goes back to graphs:on (resolved to the engaged mode after placement)
            if pipe.__dict__.pop(PLANNED_GRAPHS_OFF_ATTR, None):
                identity = getattr(pipe, "_unsloth_peak_identity", None)
                if identity and len(identity) >= 3:
                    pipe._unsloth_peak_identity = (
                        identity[0],
                        with_label_part(str(identity[1]), "graphs", "on"),
                        *identity[2:],
                    )
        except Exception:  # noqa: BLE001
            pass
        return replace(
            refined,
            offload_policy = OFFLOAD_MODEL,
            stream_text_encoders = False,
            stream_transformer = True,
            vae_tiling = True,
            vae_slicing = True,
            resident_transformer_mib = None,
            resident_text_encoder_mib = None,
            reasons = refined.reasons + (reason,),
            estimates = {**kept, "whole_module_kept_below_floor_mib": floor, **priced},
        )
    except Exception as exc:  # noqa: BLE001 - keep the streamed refinement
        if logger is not None:
            logger.debug("diffusion.memory: whole-module comparison skipped (%s)", exc)
        return refined


def whole_tier_request_costs(
    pipe: Any,
    *,
    steps: Optional[int],
    width: Optional[int],
    height: Optional[int],
    batch_size: int = 1,
    cfg: Optional[bool] = None,
    condition_pixels: int = 0,
) -> Optional[tuple[float, float]]:
    """(whole, streamed) seconds for this request's own tokens (canvas, condition images, batch, CFG); None when the
    load did not record :data:`WHOLE_TIER_ATTR` or the per-request choice is off."""
    tier = getattr(pipe, WHOLE_TIER_ATTR, None)
    if not isinstance(tier, dict) or steps is None or not per_request_whole_enabled():
        return None
    try:
        w = max(64, int(width or DEFAULT_IMAGE_WIDTH))
        h = max(64, int(height or DEFAULT_IMAGE_HEIGHT))
        per_image = (w // _DIT_PIXELS_PER_TOKEN) * (h // _DIT_PIXELS_PER_TOKEN) + max(
            0, int(condition_pixels or 0)
        ) // (_DIT_PIXELS_PER_TOKEN**2)
        tokens = per_image * max(1, int(batch_size or 1)) * (2 if cfg else 1)
        return _whole_module_offload_costs(
            int(tier["dit_mib"]),
            steps = int(steps),
            h2d_gib_s = float(tier["h2d_gib_s"]),
            bf16_tflops = float(tier["bf16_tflops"]),
            tokens = tokens,
        )
    except Exception:  # noqa: BLE001 - unpriced: the load's streamed plan
        return None


_MISSING = object()


def pin_denoiser_for_call(
    pipe: Any,
    device: Any,
    *,
    activation_mib: int,
    logger: Any = None,
) -> Optional[Callable[[], None]]:
    """Pin every streamed offload group of ``pipe.transformer`` for one call; returns the release, or None.

    The hooks stay and blocks compile below them, so compiled code never sees the pin. Pinned only if the groups plus
    ``activation_mib`` fit free memory now (VAE reserve kept); all or nothing."""
    transformer = getattr(pipe, "transformer", None)
    try:
        import torch

        groups = _offload_groups(transformer) if transformer is not None else []
        if not groups or any(getattr(g, "offload_to_disk_path", None) for g in groups):
            return None
        streamed = [g for g in groups if not getattr(g, "_unsloth_resident", False)]
        if not streamed:
            return None
        onload = torch.device(device if device is not None else "cuda")
        if onload.type != "cuda":
            return None
        if onload.index is None:
            onload = torch.device("cuda", torch.cuda.current_device())
        unique: dict = {}
        for group in streamed:
            for t in _resident_tensors(group):
                unique.setdefault(id(t), t)
        need = sum(sum(_storage_nbytes(t)) for t in unique.values())
        free, total = (int(x) for x in torch.cuda.mem_get_info(onload))
        free -= user_budget_reserve_bytes(onload, total)
        cached = max(
            0,
            int(torch.cuda.memory_reserved(onload))
            - int(torch.cuda.memory_allocated(onload))
            - _graph_held_cache_bytes(onload.index),
        )
        room = (free + cached) >> 20
        if (need >> 20) + max(0, int(activation_mib)) > room:
            if logger is not None:
                logger.info(
                    "diffusion.memory: the denoiser keeps streaming: running it whole needs %d MiB + %d MiB of "
                    "activations, %d MiB free",
                    need >> 20,
                    int(activation_mib),
                    room,
                )
            return None
        every: dict = {}
        for group in groups:
            for t in _resident_tensors(group):
                every.setdefault(id(t), t)
        whole_mib = (sum(sum(_storage_nbytes(t)) for t in every.values()) >> 20) + 2
        saved = {
            name: transformer.__dict__.get(name, _MISSING)
            for name in ("_unsloth_resident_room", "_unsloth_resident_device")
        }
        _keep_groups_resident(transformer, whole_mib, onload, logger)
        pinned = [g for g in streamed if getattr(g, "_unsloth_resident", False)]
        done = [False]

        def release() -> None:
            if done[0]:
                return
            done[0] = True
            state = getattr(transformer, "_unsloth_stream_state", None)
            if isinstance(state, dict):
                state["streamed"] = (
                    1  # a release that fails part way still waits on the copy stream
                )
            try:
                for group in reversed(pinned):
                    if getattr(group, "_unsloth_resident", False):
                        _release_group(group)
                        _release_group_range(transformer, group)
            finally:
                if isinstance(state, dict):
                    state["streamed"] = _streamed_group_count(groups)
                for name, value in saved.items():
                    try:
                        if value is _MISSING:
                            transformer.__dict__.pop(name, None)
                        else:
                            setattr(transformer, name, value)
                    except Exception:  # noqa: BLE001
                        pass
                from .diffusion_cuda_graph import synchronize_outside_capture

                synchronize_outside_capture(onload)

        if len(pinned) != len(streamed):
            release()
            return None
        return release
    except Exception as exc:  # noqa: BLE001 - streaming every group is the safe state
        if logger is not None:
            logger.warning("diffusion.memory: whole denoiser for this call skipped (%s)", exc)
        return None


def _refine_plan_from_loaded_weights(
    pipe: Any,
    plan: MemoryPlan,
    *,
    family: Optional[str],
    speed_mode: Optional[str],
    logger: Any = None,
    attention: Optional[str] = None,
    model: Optional[str] = None,
    vae: Optional[str] = None,
    te: Optional[str] = None,
    cache: Optional[str] = None,
    graphs: Optional[str] = None,
) -> MemoryPlan:
    """Re-place a streamed ``auto`` load from its LOADED weights and the family's measured activation peak.

    Keeps the flat plan's offload hooks and makes whole groups resident (denoiser first, then encoders) within the
    safe budget left after the measured peak x margin and the base overhead. No-op for explicit modes, non-CUDA / unified memory, unmeasured families (dense denoisers: the eager-tier table)
    or speed tiers and ``model`` plans. A bf16, GGUF / int8 packed or fp8-stored denoiser (no static table measured it)
    places only from a learned peak recorded for its exact build."""
    try:
        if getattr(plan, "requested_mode", None) != MEMORY_MODE_AUTO:
            return plan
        policy = plan.offload_policy
        if policy not in (OFFLOAD_GROUP, OFFLOAD_STREAMING):
            return plan
        memory = plan.device_memory
        if memory.is_unified or getattr(memory, "device", None) != "cuda":
            return plan
        budget = plan.estimates.get("safe_device_budget_mib")
        if budget is None:
            return plan
        budget = int(budget)
        sizes = _loaded_component_mib(pipe)
        if not sizes:
            return plan
        dit = sum(m for m, r in sizes.values() if r == "dit")
        encoders = sum(m for m, r in sizes.values() if r == "text_encoder")
        other = sum(m for m, r in sizes.values() if r == "other")
        # a priced LoRA set's forward sits beside every phase's measured peak
        from .diffusion_lora_memory import load_reserve_mib as lora_load_reserve_mib

        lora_mib = lora_load_reserve_mib(pipe)
        priced_other = other + lora_mib
        if dit <= 0:
            return plan
        dense_mib = None if _pipe_denoisers_hold_torchao(pipe) else dit
        compute_bytes = _denoiser_compute_bytes(pipe)
        # Dense tables cover unpacked fp16 / fp32 / seeded bf16 only; stored fp8 widens per forward, never priced.
        packed = dense_mib is not None and _pipe_denoisers_hold_packed(pipe)
        fp8_stored = any(
            _holds_fp8_stored(getattr(pipe, name, None))
            for name in ("transformer", "transformer_2", "unconditional_transformer", "unet")
        )
        dense_bf16 = bool(
            dense_mib is not None
            and compute_bytes is None
            and not packed
            and not fp8_stored
            and dense_bf16_seeded(
                family,
                speed_mode,
                transformer_resident = policy == OFFLOAD_GROUP
                and bool(getattr(plan, "stream_text_encoders", False))
                and not bool(getattr(plan, "stream_transformer", True)),
            )
            and _denoiser_is_dense_bf16(pipe)
            and bool(getattr(pipe, "_unsloth_dense_tier_seeds", False))
        )
        static_seed = not (
            fp8_stored
            or (dense_mib is not None and ((compute_bytes is None and not dense_bf16) or packed))
        )
        small_host_int8 = bool(
            packed and not fp8_stored and compute_bytes is not None and pipe_small_host_int8(pipe)
        )
        # memory-mapped stored weights cast per call: no dense table measured it, its own seed sizes it
        small_host_dense = bool(
            dense_mib is not None
            and not packed
            and not fp8_stored
            and not dense_bf16
            and policy == OFFLOAD_GROUP
            and bool(getattr(plan, "stream_text_encoders", False))
            and bool(getattr(plan, "stream_transformer", True))
            and _small_host_mapped_denoiser(pipe)
            and _small_host_dense_seed_mib(family, speed_mode, dense_mib) is not None
            # measured with sub-quadratic SDPA on NVIDIA: math-only / ROCm keep the flat plan
            and bool(getattr(pipe, "_unsloth_dense_tier_seeds", False))
        )
        if small_host_dense:
            static_seed = False
        rocm_native_int8 = bool(
            dense_mib is not None
            and not fp8_stored
            and not small_host_int8
            and not small_host_dense
            and bool(getattr(pipe, "_unsloth_rocm_native_int8_seed", False))
            and _pipe_denoisers_hold_native_int8(pipe)
        )
        quant = learned_peak_label(pipe, attention, model, vae, te, cache, graphs)
        try:
            pipe._unsloth_peak_identity = (family, quant, speed_mode)
        except Exception:  # noqa: BLE001 - a pipe refusing attributes only skips recording
            pass
        read_quant, cfg_off_only = _learned_read_label(pipe, family, quant, speed_mode)
        if apu_pool_is_card():
            # A learned peak keeps more weights on the GPU and streams them out for the decode, into the same RAM: no
            # peak is recorded under this label, so a second load is placed like the first one.
            read_quant, cfg_off_only = f"{read_quant}|apu_pool", False
        headroom = measured_image_runtime_mib(
            family,
            speed_mode,
            dense_transformer_mib = dense_mib,
            compute_bytes = compute_bytes or 2,
            quant = read_quant,
            phase_seeds = bool(getattr(pipe, "_unsloth_phase_seeds", False)),
            dense_tier_seeds = bool(getattr(pipe, "_unsloth_dense_tier_seeds", False)),
            static_seed = static_seed,
            dense_bf16 = dense_bf16,
            small_host_int8 = small_host_int8,
            small_host_dense = small_host_dense,
            rocm_native_int8 = rocm_native_int8,
        )
        if headroom is None:
            return plan
        from .diffusion_measured_peaks import lookup_bucket

        learned, learned_pixels, learned_quadratic = lookup_bucket(
            family = family, quant = read_quant, speed_mode = speed_mode
        ) or (None, None, False)
        overhead = int(plan.estimates.get("base_overhead_mib") or DEFAULT_BASE_OVERHEAD_MIB)
        floor = headroom + overhead + priced_other
        estimates = dict(plan.estimates)
        estimates.update(
            measured_runtime_headroom_mib = headroom,
            measured_learned_peak_mib = learned,
            measured_learned_peak_pixels = learned_pixels,
            measured_learned_peak_quadratic = learned_quadratic,
            measured_dense_transformer_mib = dense_mib,
            measured_compute_bytes = compute_bytes,
            measured_static_seed = static_seed,
            measured_dense_bf16 = dense_bf16,
            measured_small_host_int8 = small_host_int8,
            measured_rocm_native_int8 = rocm_native_int8,
            measured_small_host_dense = small_host_dense,
            measured_learned_cfg_off = bool(cfg_off_only and learned),
            # tier / phase seed measured on text-to-image: unpriced references size flat (measured_request_extra_mib)
            measured_omits_references = bool(
                getattr(pipe, "_unsloth_unpriced_references", False)
                and str(speed_mode or "") in _MEASURED_PEAK_SPEED_MODES
                and (
                    (dense_mib is not None and getattr(pipe, "_unsloth_dense_tier_seeds", False))
                    or (dense_mib is None and getattr(pipe, "_unsloth_phase_seeds", False))
                )
            ),
            loaded_transformer_mib = dit,
            loaded_text_encoder_mib = encoders,
            loaded_other_mib = other,
        )
        if lora_mib:
            estimates["lora_activation_mib"] = lora_mib
        if _env_off(PARTIAL_RESIDENT_ENV):
            return plan
        # Flat hooks stay installed; release_resident_groups lets an oversized request stream groups again.
        stream_te = bool(getattr(plan, "stream_text_encoders", False))
        # The whole-render peak includes the stream prefetch window, which an all-resident placement never allocates:
        # all-resident is checked against the unpadded peak, else encoders against the padded pre-decode phase. Extra
        # residency is lent to the decode; release_for_decode re-streams it only if free memory is short then.
        pre_headroom = resident_headroom = None
        split = None
        if stream_te and policy == OFFLOAD_GROUP:
            split = learned_phase_split(family, read_quant, speed_mode)
        if split is not None:
            from .diffusion_measured_peaks import PHASE_PRE_DECODE, PHASE_UNPADDED

            def _phase_headroom(phase: str) -> Optional[int]:
                value = measured_image_runtime_mib(
                    family,
                    speed_mode,
                    dense_transformer_mib = dense_mib,
                    compute_bytes = compute_bytes or 2,
                    quant = read_quant,
                    phase_seeds = bool(getattr(pipe, "_unsloth_phase_seeds", False)),
                    dense_tier_seeds = bool(getattr(pipe, "_unsloth_dense_tier_seeds", False)),
                    static_seed = static_seed,
                    phase = phase,
                    dense_bf16 = dense_bf16,
                )
                return value if value is not None and value < headroom else None

            pre_headroom = _phase_headroom(PHASE_PRE_DECODE)
            if not bool(getattr(plan, "stream_transformer", True)):
                resident_headroom = _phase_headroom(PHASE_UNPADDED)
        room = budget - floor
        if policy == OFFLOAD_GROUP and not stream_te:
            room -= encoders  # resident companions
        whole_dit = wide_dit = False
        if not bool(getattr(plan, "stream_transformer", True)):
            room -= dit
            dit_room = 0
        else:
            dit_room = min(max(room, 0), dit)
            if (
                dit_room < dit
                # torchao denoisers only: the slack was measured on the int8 route, not the dense eager table
                and dense_mib is None
                and not small_host_dense
                and (policy == OFFLOAD_STREAMING or stream_te)
                and _resident_dit_fits(memory, dit, headroom, priced_other)
            ):
                # pin it whole; during the encode it drops back to the flat room (install_encode_release)
                encode_room = int(dit_room)
                dit_room, room, whole_dit = dit, dit, True
            elif (
                dit_room < dit
                and (dense_mib is None or small_host_dense)
                and (policy == OFFLOAD_STREAMING or stream_te)
            ):
                # partial: the encode keeps the flat room (install_encode_release)
                window = _stream_window_mib(pipe)
                streamed_headroom = headroom
                if static_seed and not small_host_int8:
                    streamed_headroom = min(
                        headroom,
                        measured_image_runtime_mib(
                            family,
                            speed_mode,
                            compute_bytes = compute_bytes or 2,
                            quant = read_quant,
                            phase_seeds = bool(getattr(pipe, "_unsloth_phase_seeds", False)),
                            static_seed = static_seed,
                            streamed = True,
                        )
                        or headroom,
                    )
                streamed_room = min(
                    # the small-host dense seed already holds the window (the learned scale)
                    _streamed_dit_room_mib(
                        memory, streamed_headroom, priced_other, 0 if small_host_dense else window
                    ),
                    dit,
                )
                phase_reserve = None
                if window >= 0 and not small_host_dense:
                    phase_reserve = _denoise_phase_reserve(
                        pipe,
                        family = family,
                        speed_mode = speed_mode,
                        quant = read_quant,
                        static_seed = static_seed and not small_host_int8,
                        window_mib = window,
                        tiled = "tiled" in planned_vae_saver_tag(pipe, plan),
                    )
                    top = _top_level_group_mib(pipe) if phase_reserve is not None else None
                    if top is None:
                        phase_reserve = None
                    if phase_reserve is not None:
                        phase_room = min(
                            _streamed_dit_room_mib(memory, phase_reserve[0], priced_other, window),
                            dit,
                        )
                        if (
                            phase_reserve[0] >= streamed_headroom
                            or phase_room <= streamed_room
                            # the top-level group goes resident first; one that misses is onloaded whole for every
                            # forward beside the block window, which the denoise seed (measured resident) omits
                            or phase_room < top
                        ):
                            phase_reserve = None
                        else:
                            streamed_room = phase_room
                if streamed_room > dit_room:
                    encode_room = int(dit_room)
                    dit_room, room, wide_dit = streamed_room, streamed_room, True
                    estimates["stream_window_mib"] = window
                    if streamed_headroom < headroom:
                        estimates["measured_streamed_headroom_mib"] = streamed_headroom
                        # seed covers denoise only; flat encode room on top overran at 16 GiB
                        encode_room = 0
                    if phase_reserve is not None:
                        decode_peak, decode_pixels, decode_quadratic = phase_reserve[1]
                        # the encode keeps the flat room, the decode streams the shortfall again
                        estimates.update(
                            measured_denoise_phase_headroom_mib = phase_reserve[0],
                            decode_lend_transformer_mib = int(streamed_room),
                            measured_decode_peak_mib = decode_peak,
                            measured_decode_peak_pixels = decode_pixels,
                            measured_decode_peak_quadratic = decode_quadratic,
                        )
        te_room = (
            min(max(0, room - dit_room), encoders) if stream_te and policy == OFFLOAD_GROUP else 0
        )
        lend = 0
        phase_headroom = None
        flat_te_room = te_room
        if split is not None and not whole_dit and not wide_dit:
            phase_te_room = te_room
            if (
                resident_headroom is not None
                and room + (headroom - resident_headroom) - dit_room >= encoders
            ):
                phase_headroom, phase_te_room = resident_headroom, encoders
            elif pre_headroom is not None:
                phase_headroom = pre_headroom
                phase_te_room = min(max(0, room + (headroom - pre_headroom) - dit_room), encoders)
            lend = max(0, phase_te_room - te_room)
            if lend > 0:
                from .diffusion_measured_peaks import PHASE_DECODE_UNPADDED
                te_room = phase_te_room
                estimates.update(
                    measured_phase_headroom_mib = phase_headroom,
                    measured_phase_all_resident = phase_headroom == resident_headroom,
                    measured_decode_peak_mib = split[PHASE_DECODE_UNPADDED],
                    measured_decode_peak_pixels = split["pixels"],
                    measured_decode_peak_quadratic = split["quadratic"],
                    decode_lend_text_encoder_mib = lend,
                )
        reference_cut = 0
        reference = None
        te_yields = False
        if (
            policy == OFFLOAD_GROUP
            and stream_te
            and not whole_dit
            and not wide_dit
            and (not bool(getattr(plan, "stream_transformer", True)) or dit_room >= dit)
        ):
            # The resident transformer must also hold an edit's denoise, else the first edit streams it mid-render.
            reference = _load_reference_need(
                pipe,
                family = family,
                speed_mode = speed_mode,
                quant = read_quant,
                static_seed = static_seed,
            )
            if reference is not None:
                basis = phase_headroom if lend > 0 and phase_headroom is not None else headroom
                spare = max(
                    0, int(room) + int(headroom) - int(basis) - int(dit_room) - int(te_room)
                )
                short = max(0, int(reference[1]) - int(basis) - spare)
                # An edit's guard releases free-room encoder groups first, so they count toward covering the reference.
                cover = int(te_room)
                if dense_mib is None and short > cover and not _env_off(EDIT_WIDE_TE_COVER_ENV):
                    cover = max(
                        cover, _resident_te_room_mib(memory, encoders, dit, headroom, priced_other)
                    )
                # Cut the encoder only when a render-time release of it could not cover the reference.
                reference_cut = int(te_room) if short > cover else 0
                te_yields = int(te_room) < short <= cover
                te_room -= reference_cut
                if lend > 0:
                    lend = max(0, lend - reference_cut)
                    estimates["decode_lend_text_encoder_mib"] = lend
                estimates.update(
                    measured_reference_phase_mib = reference[0],
                    measured_reference_need_mib = reference[1],
                    measured_reference_reserve_mib = int(basis) + spare + reference_cut,
                    measured_reference_te_cut_mib = reference_cut,
                )
        whole_beside = (
            # the transformer is held whole: unhooked by the group plan, or pinned whole on the streaming tier
            (policy == OFFLOAD_GROUP and stream_te and not wide_dit and not whole_dit
             and (not bool(getattr(plan, "stream_transformer", True)) or dit_room >= dit))
            or (policy == OFFLOAD_STREAMING and whole_dit)
        )  # fmt: skip
        if (
            whole_beside
            and te_room < encoders
            # torchao, or a bf16 family measured there (the slack's source); an edit's cut stays on the flat room
            and (
                dense_mib is None
                or (
                    dense_bf16
                    and str(family or "").lower() in _DENSE_BF16_WIDE_TE_FAMILIES
                    # only at the DiT size the seed was measured on, learned peaks included
                    and int(dit) <= _MEASURED_DENSE_BF16_TIER_PEAK_MIB[str(family or "").lower()][1]
                )
            )
            and not reference_cut
        ):
            wide_te = _resident_te_room_mib(memory, encoders, dit, headroom, priced_other)
            # a decode lend yields to the wider room when that keeps more (priced on the whole-render peak + slack)
            unlend = lend > 0 and wide_te > te_room
            ref_update: dict = {}
            if unlend and reference is not None:
                spare = max(0, int(room) - int(dit_room) - int(flat_te_room))
                short = max(0, int(reference[1]) - int(headroom) - spare)
                wide_cover = (
                    int(flat_te_room)
                    if _env_off(EDIT_WIDE_TE_COVER_ENV)
                    else max(int(flat_te_room), int(wide_te))
                )
                if short > wide_cover:
                    unlend = False
                    wide_te = te_room
                else:
                    te_yields = te_yields or short > int(flat_te_room)
                    ref_update = {
                        "measured_reference_reserve_mib": int(headroom) + spare,
                        "measured_reference_te_cut_mib": 0,
                    }
            if unlend:
                for key in (
                    "measured_phase_headroom_mib",
                    "measured_phase_all_resident",
                    "measured_decode_peak_mib",
                    "measured_decode_peak_pixels",
                    "measured_decode_peak_quadratic",
                    "decode_lend_text_encoder_mib",
                ):
                    estimates.pop(key, None)
                estimates.update(ref_update)
                estimates["lent_resident_text_encoder_mib"] = int(te_room)
                lend, phase_headroom, te_room = 0, None, flat_te_room
            if wide_te > te_room:
                estimates["flat_resident_text_encoder_mib"] = int(te_room)
                estimates["resident_te_slack_mib"] = _resident_dit_slack_mib(memory)
                te_room = wide_te
        if te_yields and te_room > 0:
            estimates["te_yields_to_edit"] = True
        if dit_room <= 0 and te_room <= 0 and not reference_cut:
            if learned:
                # no room for any group at a learned peak: refine_plan_from_loaded_weights must not read as no reserve
                try:
                    pipe.__dict__[_STARVED_HEADROOM_ATTR] = (int(headroom), bool(cfg_off_only))
                except Exception:  # noqa: BLE001
                    pass
            return plan
        if whole_dit or wide_dit:
            estimates["resident_dit_slack_mib"] = _resident_dit_slack_mib(memory)
            estimates["encode_resident_transformer_mib"] = encode_room
        new = replace(
            plan,
            resident_transformer_mib = int(dit_room) if dit_room > 0 else None,
            resident_text_encoder_mib = int(te_room) if te_room > 0 else None,
            estimates = {
                **estimates,
                "resident_transformer_mib": int(dit_room),
                "resident_text_encoder_mib": int(te_room),
            },
            reasons = plan.reasons
            + (
                (
                    f"the {dit} MiB transformer is resident (not streamed by the plan)"
                    if not bool(getattr(plan, "stream_transformer", True))
                    else f"{int(dit_room)} MiB of the {dit} MiB transformer"
                )
                + f" and {int(te_room)} MiB of the {encoders} MiB "
                f"encoders stay resident (measured peak {headroom} MiB"
                + (f" + {lora_mib} MiB for the LoRA forward" if lora_mib else "")
                + (
                    (
                        f"; {phase_headroom} MiB without the streaming window, every weight resident"
                        if phase_headroom == resident_headroom
                        else f"; {phase_headroom} MiB before the VAE decode"
                    )
                    + f", the decode may stream {lend} MiB of them again"
                    if lend > 0
                    else ""
                )
                + "); the rest streams"
                + (
                    f" ({reference_cut} MiB of the encoders stream instead so the transformer also holds a "
                    f"{estimates['measured_reference_need_mib']} MiB edit denoise)"
                    if reference_cut
                    else ""
                )
                + (
                    f" (whole transformer within free memory less a {_resident_dit_slack_mib(memory)} MiB slack;"
                    f" {encode_room} MiB of it while the encoders run)"
                    if whole_dit
                    else f" (free memory less a {_resident_dit_slack_mib(memory)} MiB slack and a "
                    f"{estimates.get('stream_window_mib')} MiB prefetch window"
                    + (
                        f", sized from the {estimates['measured_denoise_phase_headroom_mib']} MiB denoise phase"
                        " (the decode may stream part of it again)"
                        if estimates.get("measured_denoise_phase_headroom_mib") is not None
                        else ""
                    )
                    + f"; {encode_room} MiB of it while the encoders run)"
                    if wide_dit
                    else ""
                ),
            ),
        )
        if logger is not None:
            logger.info(
                "diffusion.memory: measured-activation placement %s -> %s (%s)",
                policy,
                new.offload_policy,
                new.reasons[-1],
            )
        return new
    except Exception as exc:  # noqa: BLE001 - keep the flat plan
        if logger is not None:
            logger.debug("diffusion.memory: measured-activation placement skipped (%s)", exc)
        return plan


def _placed_on(tensor: Any, device_type: str, is_torchao: Callable[[Any], bool]) -> bool:
    """torchao subclasses are judged by inner tensors: after a streamed offload the wrapper can report the wrong device."""
    if is_torchao(tensor):
        try:
            names, _ = tensor.__tensor_flatten__()
            inner = [getattr(tensor, n) for n in names]
            return all(getattr(t, "device", tensor.device).type == device_type for t in inner)
        except Exception:  # noqa: BLE001 - unflattenable: move it, the swap is idempotent
            return False
    return tensor.device.type == device_type


# "0" copies resident groups straight from their host tensors on ROCm too; "1" stages them on any host (tests).
ROCM_RESIDENT_STAGE_ENV = "UNSLOTH_ROCM_RESIDENT_COPY_STAGE"


def _resident_copy_staged() -> bool:
    raw = (os.environ.get(ROCM_RESIDENT_STAGE_ENV) or "").strip().lower()
    if raw in ("0", "off", "false", "no"):
        return False
    if raw in ("1", "on", "true", "yes", "force"):
        return True
    torch = sys.modules.get("torch")
    return torch is not None and is_rocm_torch(torch)


def _gguf_parameter(src: Any) -> bool:
    return type(src).__name__ == "GGUFParameter" and hasattr(src, "quant_type")


def _resident_device_copy(src: Any, device: Any) -> Any:
    """``src.to(device)``; on ROCm a pageable source goes through a transient clone. ROCm keeps the host pages of a
    pageable copy locked while their mapping lives, and resident groups keep their checkpoint-mapping host tensors,
    so later ``pin_memory`` calls fail (MADV_DONTNEED does not unlock); GGUF file-page copies also stall on a short host."""
    import torch

    if (
        getattr(src, "device", None) is not None
        and src.device.type == "cpu"
        and (type(src) in (torch.Tensor, torch.nn.Parameter) or _gguf_parameter(src))
        and _resident_copy_staged()
        and not src.is_pinned()
    ):
        return src.detach().clone().to(device)
    return src.to(device)


def _resident_cast_copy(
    src: Any, device: Any, want: Any, staging: list, targets: dict, module: Any
) -> Any:
    """Device copy of host ``src`` at dtype ``want`` (same width): through one staging buffer sized for the largest
    target, so the stored-dtype transients share one allocation the caller frees whole."""
    import torch

    if type(src) not in (torch.Tensor, torch.nn.Parameter) or not src.is_contiguous():
        return _resident_device_copy(src, device).to(want)
    buf = staging[0]
    if buf is None or buf.dtype != src.dtype or buf.numel() < src.numel():
        staging[0] = None
        largest = max(
            [t.numel() for t in module.parameters() if id(t) in targets and t.dtype == src.dtype]
            + [src.numel()]
        )
        buf = staging[0] = torch.empty(largest, dtype = src.dtype, device = device)
    view = buf[: src.numel()].view(src.shape)
    host = src.detach()
    if host.device.type == "cpu" and _resident_copy_staged() and not host.is_pinned():
        host = host.clone()
    view.copy_(host)
    return view.to(want)


def _undo_partial_resident_move(
    module: Any, undo: list, arena: list, is_torchao: Callable[[Any], bool], go: Any, go_compat: Any
) -> None:
    for t, prev, host in reversed(undo):
        try:
            if is_torchao(t):
                # a swap hands its source t's contents: never swap with the group's host copy itself
                if prev is not None:
                    go_compat.swap(t, prev, go)
                elif host is not None:
                    go_compat.restore(t, host, go)
                else:
                    go_compat.swap(t, t.detach().to("cpu"), go)
            else:
                t.data = (
                    prev if prev is not None else host if host is not None else t.detach().to("cpu")
                )
        except Exception:  # noqa: BLE001
            pass
    if arena:
        try:
            from .diffusion_stable_arena import release_group_range
            for member, members_tensors in arena:
                release_group_range(module, member, members_tensors)
        except Exception:  # noqa: BLE001
            pass


def _groups_that_fit(ordered: list, tied: dict, left: int, only: Optional[set]) -> list:
    """``(tied groups, bytes)`` of every group of ``ordered`` that ``left`` bytes still hold."""
    chosen: list = []
    done: set = set()
    for group in ordered:
        if getattr(group, "offload_to_disk_path", None):
            break
        if id(group) in done:
            continue
        closure = tied.get(id(group)) or [group]
        done.update(id(g) for g in closure)
        tensors = {id(t): t for member in closure for t in _resident_tensors(member)}
        need = sum(sum(_storage_nbytes(t)) for t in tensors.values())
        if all(getattr(g, "_unsloth_resident", False) for g in closure):
            left -= need
            continue
        if (
            need > left
            or any(getattr(g, "offload_to_disk_path", None) for g in closure)
            or (only is not None and any(id(g) not in only for g in closure))
        ):
            # too large (a later, smaller group may still fit), or another release's group
            continue
        chosen.append((closure, need))
        left -= need
    return chosen


def _uncast_hosts(closure: list, cast_to: dict, placed: Callable[[Any], bool]) -> list:
    """The host tensors of ``closure`` that still go to the card, in the dtype they have."""
    out: list = []
    for member in closure:
        cpu = getattr(member, "cpu_param_dict", None) or {}
        for t in _resident_tensors(member):
            src = cpu.get(t, t)
            if cast_to.get(id(t)) in (None, src.dtype) and not placed(t):
                out.append(src)
    return out


def _copy_with_room(copy: Callable[[], Any], uploaded: dict) -> Any:
    """``copy()``; if it fails while copies for later groups wait on the card, once more without them."""
    try:
        return copy()
    except Exception:  # noqa: BLE001
        if not uploaded:
            raise
        uploaded.clear()
    return copy()


def _keep_groups_resident(
    module: Any,
    room_mib: int,
    device: Any,
    logger: Any = None,
    only: Optional[set] = None,
    last: Optional[Callable[[Any], bool]] = None,
) -> int:
    """Make whole offload groups of a streamed ``module`` resident within ``room_mib`` (top-level group first, then
    blocks in order); their onload / offload become no-ops and the rest keeps streaming. Returns the MiB kept.
    ``only`` (group ids): a restore pins back what its own release streamed, not an enclosing release's groups.
    ``last``: groups it accepts are considered after every other one (a vision tower a text prompt never runs)."""
    if room_mib is None or int(room_mib) <= 0 or _env_off(PARTIAL_RESIDENT_ENV):
        return 0
    try:
        import torch
        from diffusers.hooks import group_offloading as go

        groups = _offload_groups(module)
        if not groups:
            return 0
        top = [g for g in groups if getattr(g, "offload_leader", None) is module]
        ordered = top + [g for g in groups if getattr(g, "offload_leader", None) is not module]
        if last is None:
            # a restore re-pins in the order the placement chose
            last = getattr(module, "_unsloth_resident_last", None)
        else:
            try:
                module._unsloth_resident_last = last
            except AttributeError:
                pass
        if last is not None:
            ordered = [g for g in ordered if not last(g)] + [g for g in ordered if last(g)]
        from . import diffusion_go_compat as go_compat

        is_torchao = go_compat.is_wrapper_or_false(go)
        onload = torch.device(device)
        left = int(room_mib) * 1024 * 1024
        kept = 0
        try:
            from .diffusion_stable_arena import pin_group_in_range, stable_repin_wanted
            stable = stable_repin_wanted(module)
        except Exception:  # noqa: BLE001 - re-pins move the stock way
            stable = False
        _tensors = _resident_tensors
        disable = getattr(getattr(torch, "compiler", None), "disable", None)

        def _noop(*args: Any, **kwargs: Any) -> None:
            return None

        # Groups of this module still on the copy stream; with none, nothing can be in flight to wait for.
        state = getattr(module, "_unsloth_stream_state", None)
        if not isinstance(state, dict):
            state = {"streamed": 1}
            try:
                module._unsloth_stream_state = state
            except AttributeError:
                pass

        def _resident_onload(stream: Any) -> Callable[[], None]:
            # a prefetching predecessor skips its own copy-stream wait and relies on this onload_ to do it
            def onload_(*args: Any, **kwargs: Any) -> None:
                # event-fenced prefetch: streamed groups wait on their own copy; a resident block may start the forward's fill
                kick = state.get("kick")
                if callable(kick):
                    kick()
                if stream is not None and state["streamed"] and not state.get("fenced"):
                    stream.synchronize()

            return disable(onload_) if callable(disable) else onload_

        noop = disable(_noop) if callable(disable) else _noop

        try:
            module._unsloth_resident_room = int(room_mib)
            module._unsloth_resident_device = onload
        except AttributeError:
            pass
        # Tied groups stay together: a streamed partner's offload repoints the shared tensor.
        tied = _tied_group_closures(ordered, _tensors)
        from .diffusion_manual_cast import resident_cast_targets

        # same-width manual cast (bf16 stored, fp16 compute): the resident copy holds the compute dtype, the host copy
        # stays as stored, so the forward skips its per-call cast while resident
        cast_to = resident_cast_targets(module) if onload.type != "cpu" else {}
        cast_bytes = 0
        # one stored-dtype staging buffer for every cast copy, freed whole after: per-tensor staging left a ~100 MiB
        # split block among live weights that the cache could not return (FLUX.3 Klein on a T4)
        staging: list = [None]
        chosen = _groups_that_fit(ordered, tied, left, only)
        uploaded: dict = {}
        if onload.type == "cuda" and not stable:
            from .diffusion_fast_load import upload_mapped
            uploaded = upload_mapped(
                [
                    host
                    for closure, _ in chosen
                    for host in _uncast_hosts(
                        closure, cast_to, lambda t: _placed_on(t, onload.type, is_torchao)
                    )
                ],
                onload,
                logger,
            )
        for closure, need in chosen:
            undo: list = []
            arena: list = []
            try:
                for member in closure:
                    cpu = getattr(member, "cpu_param_dict", None) or {}
                    members_tensors = _tensors(member)
                    placed: set = set()
                    if stable and onload.type == "cuda":
                        # The step graph recorded the resident groups' addresses: a re-pin lands where the last one did.
                        try:
                            placed = pin_group_in_range(
                                module,
                                member,
                                members_tensors,
                                lambda t: not _placed_on(t, onload.type, is_torchao),
                                lambda t, cpu = cpu: cpu.get(t, t),
                                onload,
                                go_compat.swap_fn(go) or go._swap_torchao_tensor,
                            )
                            if placed:
                                arena.append((member, members_tensors))
                                undo.extend(
                                    (t, None, cpu.get(t))
                                    for t in members_tensors
                                    if id(t) in placed
                                )
                        except Exception as exc:  # noqa: BLE001
                            placed = set()
                            try:
                                from .diffusion_stable_arena import release_group_range
                                release_group_range(module, member, members_tensors)
                            except Exception:  # noqa: BLE001
                                pass
                            if logger is not None:
                                logger.warning(
                                    "diffusion.memory: stable re-pin range unavailable (%s); the group moves the stock way",
                                    exc,
                                )
                    for t in members_tensors:
                        if id(t) in placed or _placed_on(t, onload.type, is_torchao):
                            continue
                        src = cpu.get(t, t)
                        want = cast_to.get(id(t))
                        if want is not None and src.dtype != want:
                            moved = _copy_with_room(
                                lambda src = src, want = want: _resident_cast_copy(
                                    src, onload, want, staging, cast_to, module
                                ),
                                uploaded,
                            )
                            cast_bytes += moved.numel() * moved.element_size()
                        else:
                            moved = uploaded.pop(id(src), None)
                            if moved is None:
                                moved = _copy_with_room(
                                    lambda src = src: _resident_device_copy(src, onload), uploaded
                                )
                        if is_torchao(t):
                            go_compat.swap(
                                t, moved, go
                            )  # ``moved`` now holds t's previous contents
                            undo.append((t, moved, None))
                        else:
                            undo.append((t, t.data, None))
                            t.data = moved
            except Exception as exc:  # noqa: BLE001
                _undo_partial_resident_move(module, undo, arena, is_torchao, go, go_compat)
                if logger is not None:
                    logger.warning(
                        "diffusion.memory: a resident group did not fit (%s); it was moved back and keeps streaming",
                        exc,
                    )
                break
            for i, member in enumerate(closure):
                if getattr(member, "_unsloth_resident", False):
                    continue
                # host copies stay: release_resident_groups streams the group again for an oversized request
                member._unsloth_streamed_hooks = (
                    member.__dict__.get("onload_"),
                    member.__dict__.get("offload_"),
                )
                member.onload_ = _resident_onload(getattr(member, "stream", None))
                member.offload_ = noop
                member._unsloth_resident = True
                member._unsloth_resident_bytes = need if i == 0 else 0
                member._unsloth_tied_groups = [g for g in closure if g is not member]
            kept += need
        staging[0] = None
        uploaded.clear()
        state["streamed"] = _streamed_group_count(ordered)
        if kept:
            _bump_placement_epoch()
        if kept and onload.type == "cuda":
            from .diffusion_cuda_graph import synchronize_outside_capture
            synchronize_outside_capture(onload)
            if cast_bytes:
                # the stored-dtype staging copies left a cached block as large as the biggest weight: return it
                from .diffusion_cuda_graph import release_cached_outside_capture
                release_cached_outside_capture()
        if logger is not None and kept:
            logger.info(
                "diffusion.memory: %s keeps %d MiB resident (%d of %d offload groups); the rest streams",
                type(module).__name__,
                kept >> 20,
                sum(1 for g in ordered if getattr(g, "_unsloth_resident", False)),
                len(ordered),
            )
        if logger is not None and cast_bytes:
            logger.info(
                "diffusion.manual_cast: %s converts %d MiB of resident weights to the compute dtype once "
                "(UNSLOTH_STUDIO_MANUAL_CAST_RESIDENT=0 casts per call)",
                type(module).__name__,
                cast_bytes >> 20,
            )
        return kept >> 20
    except Exception as exc:  # noqa: BLE001 - streaming every group is the safe state
        if logger is not None:
            logger.warning("diffusion.memory: partial residency skipped (%s)", exc)
        return 0


_VISION_SUBMODULES = ("visual", "vision_tower", "vision_model")


# ``0`` keeps a streamed text encoder's groups resident in registration order (Qwen-VL: vision tower first).
TE_VISION_LAST_ENV = "UNSLOTH_DIFFUSION_TE_VISION_LAST"


def _vision_group_test(module: Any) -> Optional[Callable[[Any], bool]]:
    """Predicate for offload groups under a vision tower (placed last: text prompts never run them); None if absent."""
    if _env_off(TE_VISION_LAST_ENV):
        return None
    try:
        vision: set = set()
        for name, sub in module.named_modules():
            if any(part in _VISION_SUBMODULES for part in str(name).split(".")):
                vision.add(id(sub))
        if not vision:
            return None

        def _test(group: Any) -> bool:
            members = list(getattr(group, "modules", None) or ())
            return bool(members) and all(id(m) in vision for m in members)

        return _test
    except Exception:  # noqa: BLE001 - module order stands
        return None


def _cond_blocks_last(module: Any, device: Any) -> Optional[Callable[[Any], bool]]:
    try:
        from .diffusion_cond_blocks import resident_last_test
        return resident_last_test(module, device)
    except Exception:  # noqa: BLE001 - block order stands
        return None


def _tied_group_closures(groups: list, tensors_of: Callable[[Any], list]) -> dict:
    """id(group) -> every group that shares a tensor with it, transitively (only for groups that share any)."""
    owners: dict[int, list] = {}
    for group in groups:
        for t in tensors_of(group):
            owners.setdefault(id(t), []).append(group)
    closures: dict = {}
    for group in groups:
        if id(group) in closures:
            continue
        stack, seen = [group], {id(group): group}
        while stack:
            current = stack.pop()
            for t in tensors_of(current):
                for other in owners.get(id(t), ()):
                    if id(other) not in seen:
                        seen[id(other)] = other
                        stack.append(other)
        if len(seen) > 1:
            members = [g for g in groups if id(g) in seen]
            for g in members:
                closures[id(g)] = members
    return closures


def _bump_placement_epoch() -> None:
    try:
        from .diffusion_offload_prefetch import bump_placement_epoch
        bump_placement_epoch()
    except Exception:  # noqa: BLE001 - no graph layer to invalidate
        pass


def _streamed_group_count(groups: list) -> int:
    return sum(
        1
        for g in groups
        if getattr(g, "stream", None) is not None and not getattr(g, "_unsloth_resident", False)
    )


def _resident_tensors(group: Any) -> list:
    """Every tensor of an offload group, each once (its modules' parameters, their buffers, then the group's own)."""
    out: list = []
    seen: set[int] = set()
    for t in (
        [p for m in group.modules for p in m.parameters()]
        + [b for m in group.modules for b in m.buffers()]
        + list(group.parameters or [])
        + list(group.buffers or [])
    ):
        if id(t) not in seen:
            seen.add(id(t))
            out.append(t)
    return out


def _release_group(group: Any) -> None:
    # resident encoder groups with a dropped host copy get it back first
    rebuild_dropped_host_copy(group)
    onload_, offload_ = getattr(group, "_unsloth_streamed_hooks", (None, None))
    for name, fn in (("onload_", onload_), ("offload_", offload_)):
        if fn is not None:
            setattr(group, name, fn)
        else:
            group.__dict__.pop(name, None)
    group._unsloth_resident = False
    group.offload_()
    _bump_placement_epoch()


def _release_group_range(owner: Any, group: Any) -> None:
    """On host copies again; the re-pin range frees physical memory, addresses stay reserved."""
    if "_unsloth_repin_range" in getattr(group, "__dict__", {}):
        from .diffusion_stable_arena import release_group_range
        release_group_range(owner, group, _resident_tensors(group))


def release_resident_groups(
    pipe: Any,
    need_mib: int,
    logger: Any = None,
    denoisers_only: bool = False,
    reason: str = "an oversized request",
    device: Any = None,
    encoders_only: bool = False,
) -> Optional[Callable[[], None]]:
    """Stream resident offload groups again until ``need_mib`` is freed (text encoders first, then the denoiser's
    blocks from the last); returns a callable pinning exactly those groups again, or None when nothing was resident.
    A request larger than the measured placement reserved (reference images, a bigger canvas, a batch) then runs as
    the flat plan. ``denoisers_only`` leaves the text encoders' groups alone (the prompt encode needs them);
    ``encoders_only`` streams only theirs (``diffusion_te_residency``). ``device``: only modules resident on that card."""
    released: list = []
    streamed: set = set()
    by_module: dict = {}

    def restore(strict: bool = False) -> None:
        """Re-pin; strict raises if a group stays streamed, since re-pin catches its failures."""
        for module in released:
            _keep_groups_resident(
                module,
                module._unsloth_resident_room,
                module._unsloth_resident_device,
                logger,
                only = streamed,
            )
        if strict:
            left = [
                g
                for module in released
                for g in (_offload_groups(module) or [])
                if id(g) in streamed and not getattr(g, "_unsloth_resident", False)
            ]
            if left:
                raise RuntimeError(f"re-pinning resident offload groups left {len(left)} streamed")

    try:
        import torch

        modules = [
            m
            for m in (getattr(pipe, "components", {}) or {}).values()
            if getattr(m, "_unsloth_resident_room", None)
            and not (denoisers_only and _is_text_encoder_module(pipe, m))
            and not (encoders_only and not _is_text_encoder_module(pipe, m))
        ]
        if device is not None:
            from .diffusion_vae_oom import _same_card
            modules = [
                m
                for m in modules
                if _same_card(getattr(m, "_unsloth_resident_device", None) or device, device)
            ]
        if not modules or int(need_mib) <= 0:
            return None
        modules.sort(key = lambda m: 0 if _is_text_encoder_module(pipe, m) else 1)
        left = int(need_mib) * 1024 * 1024
        # Groups the load kept no host copy of get theirs back in one batch (one slab, one sync) before any streams.
        pending: list = []
        budget = left
        for module in modules:
            for group in reversed(_offload_groups(module) or []):
                if budget <= 0:
                    break
                if not getattr(group, "_unsloth_resident", False):
                    continue
                for member in [group, *(getattr(group, "_unsloth_tied_groups", None) or [])]:
                    if getattr(member, "_unsloth_resident", False) and member not in pending:
                        pending.append(member)
                        budget -= int(getattr(member, "_unsloth_resident_bytes", 0))
        # every group this release frees already held a host copy: nothing below copies back from the card
        copied_before = not any(getattr(m, _HOST_DROPPED_ATTR, None) for m in pending)
        try:
            rebuild_dropped_host_copies(pending)
        except Exception as exc:  # noqa: BLE001 - a group still without a host copy stays resident below
            if logger is not None:
                logger.warning(
                    "diffusion.memory: copying resident groups back to the host failed (%s)", exc
                )
        for module in modules:
            for group in reversed(_offload_groups(module) or []):
                if left <= 0:
                    break
                if not getattr(group, "_unsloth_resident", False):
                    continue
                if any(
                    getattr(m, _HOST_DROPPED_ATTR, None)
                    for m in [group, *(getattr(group, "_unsloth_tied_groups", None) or [])]
                ):
                    continue  # no host copy to stream from: it stays resident, later groups may still free room
                # Before demoting: a release that fails part way must still wait on the copy stream.
                state = getattr(module, "_unsloth_stream_state", None)
                if isinstance(state, dict):
                    state["streamed"] = 1
                if module not in released:
                    released.append(module)
                # tied partners stream together (a resident partner would keep reading the host copy)
                for member in [group, *(getattr(group, "_unsloth_tied_groups", None) or [])]:
                    if not getattr(member, "_unsloth_resident", False):
                        continue
                    # Recorded before demoting: a release that fails part way is still re-pinned by ``restore``.
                    streamed.add(id(member))
                    by_module.setdefault(id(module), set()).add(id(member))
                    _release_group(member)
                    _release_group_range(module, member)
                    left -= int(getattr(member, "_unsloth_resident_bytes", 0))
        if not released:
            return None
        for module in released:
            state = getattr(module, "_unsloth_stream_state", None)
            if isinstance(state, dict):
                state["streamed"] = _streamed_group_count(_offload_groups(module))
        device = getattr(released[0], "_unsloth_resident_device", None)
        if device is not None and torch.device(device).type == "cuda":
            from .diffusion_cuda_graph import synchronize_outside_capture
            synchronize_outside_capture(device)
        if logger is not None:
            logger.info(
                "diffusion.memory: streaming %d MiB of resident groups for %s",
                (int(need_mib) * 1024 * 1024 - max(left, 0)) >> 20,
                reason,
            )
        restore.released_mib = (int(need_mib) * 1024 * 1024 - left) >> 20  # take_deferred_restore
        restore.parts = [(module, frozenset(by_module.get(id(module), ()))) for module in released]
        restore.encoders_only = all(_is_text_encoder_module(pipe, m) for m in released)
        restore.copied_before = copied_before
        return restore
    except Exception as exc:  # noqa: BLE001 - the guard still refuses what cannot fit
        if logger is not None:
            logger.warning("diffusion.memory: releasing resident groups failed (%s)", exc)
        # groups released before the failure stay streamed until the caller re-pins them: hand back their restore
        return restore if released else None


# Restoring after every oversized request costs a host-to-device round trip per render; wait for one that needs them.
DEFERRED_RESTORE_ATTR = "_unsloth_deferred_resident_restore"


def _phase_placement(pipe: Any) -> bool:
    reserve = getattr(pipe, "_unsloth_measured_reserve", None) or ()
    return bool(
        len(reserve) > MEASURED_RESERVE_DENOISE_PHASE_INDEX
        and reserve[MEASURED_RESERVE_DENOISE_PHASE_INDEX]
        and denoise_phase_residency_enabled()
    )


def chained_restore(first: Callable[[], None], second: Callable[[], None]) -> Callable[[], None]:
    def restore() -> None:
        try:
            first()
        finally:
            second()

    restore.released_mib = int(getattr(first, "released_mib", 0) or 0) + int(
        getattr(second, "released_mib", 0) or 0
    )
    parts = (getattr(first, "parts", None), getattr(second, "parts", None))
    if all(p is not None for p in parts):
        restore.parts = list(parts[0]) + list(parts[1])
        restore.encoders_only = bool(getattr(first, "encoders_only", False)) and bool(
            getattr(second, "encoders_only", False)
        )
    restore.copied_before = bool(getattr(first, "copied_before", False)) and bool(
        getattr(second, "copied_before", False)
    )
    return restore


_BG_RESTORE_ATTR = "_unsloth_background_te_restore"
_BG_RESTORE_CHUNK_MIB = 256
_BG_RESTORE_QUIET_S = 0.25
_BG_RESTORE_POLL_S = 0.02
_BG_RESTORE_DRIFT_MIB = 256


def _bg_restore_free_mib(device: Any) -> Optional[int]:
    from .diffusion_te_residency import live_free_mib
    live = live_free_mib(device)
    return None if live is None else int(live[0])


class _BackgroundRestore:
    def __init__(
        self, pipe: Any, parts: list, lock: Any, busy: Callable[[], bool], logger: Any
    ) -> None:
        import threading
        import weakref

        self.pipe = weakref.ref(pipe)
        self.pending = [(module, set(ids)) for module, ids in parts if ids]
        self.lock = lock
        self.busy = busy
        self.logger = logger
        self.stop = threading.Event()
        # The request thread's card (a device scope there), so ``"cuda"`` resolves to the same one here.
        self.cuda_index: Optional[int] = None
        try:
            import torch
            if torch.cuda.is_available():
                self.cuda_index = torch.cuda.current_device()
        except Exception:  # noqa: BLE001
            self.cuda_index = None
        self.restored_mib = 0
        self.free_at_start: Optional[int] = None
        self.flushed = False
        self.thread = threading.Thread(target = self._run, name = "unsloth-te-restore", daemon = True)

    def _left(self) -> list:
        return [(module, ids) for module, ids in self.pending if ids]

    def _chunk(self) -> bool:
        import torch

        left = self._left()
        if not left:
            return False
        if not self.flushed:
            self.flushed = True
            device = getattr(left[0][0], "_unsloth_resident_device", None)
            if device is not None and torch.device(device).type == "cuda":
                from .diffusion_cuda_graph import synchronize_outside_capture
                synchronize_outside_capture(device)
                torch.cuda.empty_cache()
        module, ids = left[0]
        groups = _offload_groups(module) or ()
        ids.intersection_update(id(g) for g in groups)
        budget = _BG_RESTORE_CHUNK_MIB << 20
        chunk: set = set()
        for group in groups:
            if id(group) not in ids or id(group) in chunk:
                continue
            # a tied set is one unit
            members = (group, *(getattr(group, "_unsloth_tied_groups", None) or ()))
            chunk.update(id(m) for m in members)
            tensors = {id(t): t for m in members for t in _resident_tensors(m)}
            budget -= sum(sum(_storage_nbytes(t)) for t in tensors.values())
            if budget <= 0:
                break
        if not chunk:
            return True
        device = module._unsloth_resident_device
        free = _bg_restore_free_mib(device) if torch.device(device).type == "cuda" else None
        if free is not None:
            if self.free_at_start is None:
                self.free_at_start = free
            chunk_mib = ((_BG_RESTORE_CHUNK_MIB << 20) - budget) >> 20
            if (
                free + self.restored_mib < self.free_at_start - _BG_RESTORE_DRIFT_MIB
                or free - chunk_mib < _DECODE_SLACK_MIB
            ):
                self.stop.set()
                if self.logger is not None:
                    self.logger.info(
                        "diffusion.memory: background re-pin paused, %d MiB free (%d MiB at its start)",
                        free,
                        self.free_at_start,
                    )
                return False
        self.restored_mib += _keep_groups_resident(
            module,
            module._unsloth_resident_room,
            module._unsloth_resident_device,
            None,
            only = chunk,
        )
        ids.difference_update(chunk)
        return True

    def _run(self) -> None:
        import time
        quiet_since: Optional[float] = None
        try:
            if self.cuda_index is not None:
                import torch
                torch.cuda.set_device(self.cuda_index)
            while not self.stop.is_set() and self.pipe() is not None and self._left():
                if self.busy() or self.lock.locked():
                    quiet_since = None
                    time.sleep(_BG_RESTORE_POLL_S)
                    continue
                now = time.monotonic()
                if quiet_since is None:
                    quiet_since = now
                if now - quiet_since < _BG_RESTORE_QUIET_S:
                    time.sleep(_BG_RESTORE_POLL_S)
                    continue
                if not self.lock.acquire(blocking = False):
                    quiet_since = None
                    continue
                try:
                    if self.stop.is_set() or self.busy():
                        continue
                    self._chunk()
                finally:
                    self.lock.release()
            if not self._left() and self.logger is not None:
                self.logger.info(
                    "diffusion.memory: re-pinned %d MiB of yielded text-encoder groups between requests",
                    self.restored_mib,
                )
        except Exception as exc:  # noqa: BLE001
            if self.logger is not None:
                self.logger.warning("diffusion.memory: background re-residency stopped: %s", exc)
            self.pending = []

    def leftover(self) -> Optional[Callable[[], None]]:
        left = [(module, frozenset(ids)) for module, ids in self._left()]
        if not left:
            return None

        def restore() -> None:
            for module, ids in left:
                _keep_groups_resident(
                    module,
                    module._unsloth_resident_room,
                    module._unsloth_resident_device,
                    self.logger,
                    only = set(ids),
                )

        restore.parts = left
        restore.encoders_only = True
        restore.released_mib = 0
        return restore


def background_restore_enabled() -> bool:
    return not _env_off(TE_BACKGROUND_RESTORE_ENV)


def restore_in_background(
    pipe: Any,
    restore: Optional[Callable[[], None]],
    *,
    lock: Any,
    busy: Callable[[], bool],
    logger: Any = None,
) -> bool:
    if (
        restore is None
        or not background_restore_enabled()
        or not te_yields_to_edit(pipe)
        or not getattr(restore, "encoders_only", False)
        or getattr(restore, "parts", None) is None
    ):
        return False
    try:
        job = _BackgroundRestore(pipe, list(restore.parts), lock, busy, logger)
        if not job.pending:
            return False
        setattr(pipe, _BG_RESTORE_ATTR, job)
        job.thread.start()
    except Exception:  # noqa: BLE001
        return False
    return True


def take_background_restore(pipe: Any) -> Optional[Callable[[], None]]:
    """Stop ``pipe``'s background re-pin (call holding the generation lock) and return what it left streamed."""
    job = getattr(pipe, _BG_RESTORE_ATTR, None)
    if job is None:
        return None
    try:
        setattr(pipe, _BG_RESTORE_ATTR, None)
    except Exception:  # noqa: BLE001
        pass
    job.stop.set()
    return job.leftover()


def pause_background_restore(pipe: Any) -> None:
    job = getattr(pipe, _BG_RESTORE_ATTR, None)
    if job is not None:
        job.stop.set()
    # a held restore's idle re-pin too: what it left re-pins at the next guard
    _stop_idle_restore(pipe)


def _drop_background_restore(pipe: Any, timeout: Optional[float]) -> None:
    job = getattr(pipe, _BG_RESTORE_ATTR, None)
    if job is None:
        return
    job.stop.set()
    # its encoder modules would otherwise outlive the teardown's cache clear
    job.pending = []
    try:
        setattr(pipe, _BG_RESTORE_ATTR, None)
    except Exception:  # noqa: BLE001
        pass
    if job.thread.is_alive():
        job.thread.join(timeout)


def defer_resident_restore(
    pipe: Any,
    restore: Optional[Callable[[], None]],
    *,
    lock: Any = None,
    busy: Optional[Callable[[], bool]] = None,
    logger: Any = None,
) -> bool:
    """Hold ``restore`` (an oversized request's ``release_resident_groups``) on ``pipe`` instead of running it, for a
    placement sized from the denoise phase, or encoder groups whose pinned host copies re-pin off the oversized
    request's own time: on idle time after it (with ``lock`` / ``busy``, like the #21515 re-pin), and whatever is left
    at the next request's guard. True when held; False: the caller restores now."""
    # only a release that found every copy already made defers; one that copied back from the card restores at the end
    # of its own request, as before the idle copy existed
    pinned = (
        keep_resident_encoder_pins_enabled()
        and bool(getattr(restore, "copied_before", False))
        and restore_reads_pinned_copies(restore)
    )
    if restore is None or not (_phase_placement(pipe) or pinned):
        return False
    try:
        _stop_idle_restore(
            pipe
        )  # its progress lands on the restore it worked for, before any chaining
        held = getattr(pipe, DEFERRED_RESTORE_ATTR, None)
        setattr(
            pipe, DEFERRED_RESTORE_ATTR, restore if held is None else chained_restore(held, restore)
        )
    except Exception:  # noqa: BLE001 - unheld: restore now
        return False
    if pinned and lock is not None and busy is not None and background_restore_enabled():
        try:
            job = _BackgroundRestore(pipe, list(restore.parts), lock, busy, logger)
            if job.pending:
                setattr(pipe, _IDLE_RESTORE_ATTR, job)
                job.thread.start()
        except Exception:  # noqa: BLE001 - the next request's guard re-pins it
            pass
    return True


_IDLE_RESTORE_ATTR = "_unsloth_idle_deferred_restore"


def _stop_idle_restore(pipe: Any, timeout: Optional[float] = None) -> None:
    """Stop a held restore's idle re-pin (the caller holds the generation lock, so no chunk is in flight) and take
    what it re-pinned off the held restore's streamed MiB. ``timeout`` (teardown): also drop its modules and join."""
    job = getattr(pipe, _IDLE_RESTORE_ATTR, None)
    if job is None:
        return
    job.stop.set()
    try:
        setattr(pipe, _IDLE_RESTORE_ATTR, None)
    except Exception:  # noqa: BLE001
        pass
    repinned = int(getattr(job, "restored_mib", 0) or 0)
    held = getattr(pipe, DEFERRED_RESTORE_ATTR, None)
    if repinned and held is not None:
        try:
            held.released_mib = max(0, int(getattr(held, "released_mib", 0) or 0) - repinned)
        except Exception:  # noqa: BLE001
            pass
    if timeout is not None:
        job.pending = []
        if job.thread.is_alive():
            job.thread.join(timeout)


# A held restore carries on while the next request's own release is at least this close to what it streamed out.
_DEFER_TOLERANCE_MIB = 256


def _unused_room_mib(pipe: Any) -> int:
    """MiB of the placement's resident rooms its whole groups left unused (free memory a request may count on)."""
    room = placed = 0
    for module in (getattr(pipe, "components", {}) or {}).values():
        if not getattr(module, "_unsloth_resident_room", None):
            continue
        room += int(module._unsloth_resident_room)
        placed += sum(
            int(getattr(g, "_unsloth_resident_bytes", 0) or 0)
            for g in (_offload_groups(module) or ())
        )
    return max(0, room - (placed >> 20))


def take_deferred_restore(pipe: Any, extra_mib: int) -> tuple[Optional[Callable[[], None]], int]:
    """At a request's guard: ``(restore to carry on, MiB the request must still release)``. For a placement sized from
    the denoise phase the request's MiB (priced against its room) first counts the room its whole groups left unused.
    A request releasing about as much as a held restore streamed out (or more) keeps those groups streamed and
    releases only the rest; any other request (one the placement was sized for, or a much smaller release) pins them
    back first."""
    _stop_idle_restore(pipe)
    extra = int(extra_mib or 0)
    if extra > 0 and _phase_placement(pipe):
        extra = max(0, extra - _unused_room_mib(pipe))
    held = getattr(pipe, DEFERRED_RESTORE_ATTR, None)
    if held is None:
        return None, extra
    try:
        setattr(pipe, DEFERRED_RESTORE_ATTR, None)
    except Exception:  # noqa: BLE001
        pass
    streamed = int(getattr(held, "released_mib", 0) or 0)
    if extra > 0 and extra + _DEFER_TOLERANCE_MIB >= streamed:
        return held, max(0, extra - streamed)
    held()
    return None, extra


DECODE_LEND_ATTR = "_unsloth_decode_lend"
# Kept free beside the decode's learned peak x margin when deciding whether lent encoder groups must stream again.
_DECODE_SLACK_MIB = 256


def decode_lend_from_plan(plan: Any) -> Optional[tuple[int, int, int, bool]]:
    """``(lent MiB, decode peak MiB, bucket pixels, quadratic)`` when ``plan`` lent encoder residency, or denoiser
    residency sized from the denoise phase, to the decode."""
    estimates = getattr(plan, "estimates", None) or {}
    lend = estimates.get("decode_lend_text_encoder_mib")
    if not lend or not getattr(plan, "resident_text_encoder_mib", None):
        lend = estimates.get("decode_lend_transformer_mib")
        if not lend or not getattr(plan, "resident_transformer_mib", None):
            return None
    return (
        int(lend),
        int(estimates.get("measured_decode_peak_mib") or 0),
        int(
            estimates.get("measured_decode_peak_pixels")
            or DEFAULT_IMAGE_WIDTH * DEFAULT_IMAGE_HEIGHT
        ),
        bool(estimates.get("measured_decode_peak_quadratic")),
    )


def decode_need_mib(
    lend: Any,
    *,
    width: Optional[int],
    height: Optional[int],
    batch_size: int = 1,
) -> int:
    """MiB the decode of a ``width x height x batch`` request needs above the allocation at its start (margin
    included), scaled from the learned decode peak the way the store scales (``diffusion_measured_peaks``)."""
    from .diffusion_measured_peaks import resolution_bucket

    _, decode_mib, covered, quadratic = lend
    w = max(64, int(width or DEFAULT_IMAGE_WIDTH))
    h = max(64, int(height or DEFAULT_IMAGE_HEIGHT))
    batch = max(1, int(batch_size or 1))
    covered = max(1, int(covered))
    scale = 1.0
    if quadratic:
        if w * h > covered:
            scale = (resolution_bucket(w, h, 1) / float(covered)) ** 2
        scale *= batch
    elif w * h * batch > covered:
        scale = resolution_bucket(w, h, batch) / float(covered)
    return int(math.ceil(float(decode_mib) * scale * _MEASURED_PEAK_MARGIN))


# Physical page an expandable segment maps and unmaps (PyTorch kLargeBuffer / kSmallBuffer).
_EXPANDABLE_PAGE_BYTES = {"large": 20 << 20, "small": 2 << 20}


def _expandable_releasable_bytes(seg: dict) -> int:
    """Releasable bytes: whole pages in inactive blocks, plus the largest block in full (it can back one allocation)."""
    page = _EXPANDABLE_PAGE_BYTES.get(str(seg.get("segment_type") or "large"), 20 << 20)
    base = seg.get("address")
    offset = 0
    pages = largest = largest_pages = 0
    for block in seg.get("blocks", ()):
        size = int(block.get("size", 0))
        addr = block.get("address")
        start = int(addr) - int(base) if addr is not None and base is not None else offset
        offset = start + size
        if block.get("state") != "inactive" or size <= 0:
            continue
        whole = max(0, (start + size) // page - (start + page - 1) // page) * page
        pages += whole
        if size > largest:
            largest, largest_pages = size, whole
    return pages - largest_pages + largest


def _decode_usable_cache_bytes(device: Optional[int]) -> Optional[int]:
    """Usable cache after the OOM retry; split blocks of a partly used fixed segment cannot back a large allocation."""
    try:
        from .diffusion_cuda_graph import _allocator_segments

        usable = 0
        for seg in _allocator_segments():
            if device is not None and seg.get("device", device) != device:
                continue
            if tuple(seg.get("segment_pool_id") or (0, 0)) != (0, 0):
                continue
            if seg.get("is_expandable"):
                usable += _expandable_releasable_bytes(seg)
            elif int(seg.get("active_size", 1)) == 0:
                usable += int(seg.get("total_size", 0))
        return usable
    except Exception:  # noqa: BLE001
        return None


def release_for_decode(
    pipe: Any,
    *,
    width: Optional[int],
    height: Optional[int],
    batch_size: int = 1,
    device: Any = None,
    logger: Any = None,
) -> Optional[Callable[[], None]]:
    """If free memory (driver + the allocator cache outside CUDA graph pools) is short of the learned decode peak x margin, stream the shortfall of
    lent groups again (text encoders first) and return the restore; else None. Mirrors ComfyUI's
    ``load_models_gpu(memory_required=...)``. The decode is untouched, so output is bit-identical."""
    lend = getattr(pipe, DECODE_LEND_ATTR, None)
    if not lend:
        return None
    try:
        import torch

        dev = torch.device(device if device is not None else "cuda")
        if dev.type != "cuda":
            return None
        if dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        need = decode_need_mib(lend, width = width, height = height, batch_size = batch_size)
        free, total = (int(x) for x in torch.cuda.mem_get_info(dev))
        # keep the VRAM Budget reserve free, like every other decode-time check
        free -= user_budget_reserve_bytes(dev, total)
        cached = _decode_usable_cache_bytes(dev.index)
        if cached is None:
            stats = getattr(torch.cuda, "memory_stats", None)
            split = int(
                (stats(dev) if callable(stats) else {}).get("inactive_split_bytes.all.current", 0)
                or 0
            )
            cached = max(
                0,
                int(torch.cuda.memory_reserved(dev))
                - int(torch.cuda.memory_allocated(dev))
                - _graph_held_cache_bytes(dev.index)
                - split,
            )
        short = need + _DECODE_SLACK_MIB - ((free + cached) >> 20)
        # the size the lend was planned for: a call back there repeats on every render of that size
        planned = need <= decode_need_mib(lend, width = None, height = None)
    except Exception as exc:  # noqa: BLE001 - unreadable: the decode's OOM retry still frees the card
        if logger is not None:
            logger.debug("diffusion.memory: decode residency check skipped (%s)", exc)
        return None
    if short <= 0:
        if planned:
            _set_decode_recalls(pipe, 0)
        return None
    short = max(short, _rocm_decode_lend_floor(pipe, lend, torch, dev))
    restore = release_resident_groups(pipe, short, logger, reason = "the VAE decode", device = dev)
    if restore is not None and planned:
        restore = _keep_recalled_lend_streamed(pipe, restore, logger)
    if restore is not None:
        # hand the released segments back so the decode's largest allocation can map them
        empty_cache = getattr(torch.cuda, "empty_cache", None)
        if callable(empty_cache):
            try:
                empty_cache()
            except Exception:  # noqa: BLE001 - the decode's OOM retry still frees the card
                pass
        restore = _free_decode_cache_before_repin(restore, dev, logger)
    return restore


# "0": re-pin without flushing the decode's cache first.
DECODE_REPIN_FREE_CACHE_ENV = "UNSLOTH_DIFFUSION_DECODE_REPIN_FREE_CACHE"
_REPIN_FREE_CACHE_MIN_MIB = 64


def _free_decode_cache_before_repin(
    restore: Callable[..., None], device: Any, logger: Any
) -> Callable[..., None]:
    """Flush the decode's cache before a short re-pin: WDDM spills the re-pin into shared host memory instead of
    failing and freeing the cache (#23945)."""

    def repin(*args: Any, **kwargs: Any) -> None:
        try:
            _release_cache_for_repin(int(getattr(restore, "released_mib", 0) or 0), device, logger)
        except Exception as exc:  # noqa: BLE001 - the re-pin itself still runs
            if logger is not None:
                logger.debug("diffusion.memory: cache release before the re-pin skipped (%s)", exc)
        return restore(*args, **kwargs)

    for attr in ("released_mib", "parts", "encoders_only", "copied_before"):
        if hasattr(restore, attr):
            setattr(repin, attr, getattr(restore, attr))
    return repin


def _release_cache_for_repin(need_mib: int, device: Any, logger: Any) -> bool:
    if need_mib <= 0 or _env_off(DECODE_REPIN_FREE_CACHE_ENV):
        return False
    import torch

    free, total = (int(x) for x in torch.cuda.mem_get_info(device))
    free -= user_budget_reserve_bytes(device, total)
    if (free >> 20) >= need_mib + _DECODE_SLACK_MIB:
        return False
    cached = _decode_usable_cache_bytes(getattr(device, "index", None))
    if cached is None:
        cached = max(
            0,
            int(torch.cuda.memory_reserved(device))
            - int(torch.cuda.memory_allocated(device))
            - _graph_held_cache_bytes(getattr(device, "index", None)),
        )
    if (cached >> 20) < _REPIN_FREE_CACHE_MIN_MIB:
        return False
    from .diffusion_cuda_graph import empty_cache_synced, run_if_capture_idle

    released = run_if_capture_idle(empty_cache_synced)
    if logger is not None:
        if released:
            logger.info(
                "diffusion.memory: returned %d MiB of the VAE decode's cache before re-pinning %d MiB "
                "(%d MiB free)",
                cached >> 20,
                need_mib,
                max(0, free) >> 20,
            )
        else:
            logger.debug(
                "diffusion.memory: a CUDA graph is recording; re-pinning without a cache release"
            )
    return bool(released)


# "0": re-pin the lent encoder groups after every VAE decode, even when each planned-size decode calls them back.
DECODE_LEND_KEEP_STREAMED_ENV = "UNSLOTH_DIFFUSION_DECODE_LEND_KEEP_STREAMED"
_DECODE_RECALLS_ATTR = "_unsloth_decode_lend_recalls"
_DECODE_RECALLED_GROUPS_ATTR = "_unsloth_decode_lend_recalled_groups"
# Planned-size decodes in a row that called the encoder lend back before its groups stay streamed.
_DECODE_RECALLS_TO_KEEP = 2


def _set_decode_recalls(pipe: Any, count: int) -> None:
    try:
        setattr(pipe, _DECODE_RECALLS_ATTR, int(count))
    except Exception:  # noqa: BLE001 - a pipe refusing attributes re-pins after every decode
        pass


def _keep_recalled_lend_streamed(
    pipe: Any, restore: Callable[[], None], logger: Any
) -> Callable[[], None]:
    """Planned-size decodes call lent encoder groups back on every render, and re-pinning them after is a synchronous
    host-to-device copy per image. After ``_DECODE_RECALLS_TO_KEEP`` in a row they stay streamed (no-op restore). The
    lend itself stays, so an oversized decode still streams the groups left resident. Denoiser groups always re-pin."""
    if _env_off(DECODE_LEND_KEEP_STREAMED_ENV) or not getattr(restore, "encoders_only", False):
        return restore
    count = int(getattr(pipe, _DECODE_RECALLS_ATTR, 0) or 0) + 1
    _set_decode_recalls(pipe, 0 if count >= _DECODE_RECALLS_TO_KEEP else count)
    parts = getattr(restore, "parts", None)
    ids = frozenset(i for _module, members in (parts or ()) for i in members)
    previous = getattr(pipe, _DECODE_RECALLED_GROUPS_ATTR, None) or frozenset()
    try:
        setattr(pipe, _DECODE_RECALLED_GROUPS_ATTR, ids)
    except Exception:  # noqa: BLE001
        pass
    if count < _DECODE_RECALLS_TO_KEEP:
        return restore
    # Only groups every one of those decodes called back stay streamed; a bigger shortfall's extra groups re-pin.
    extra = []
    if parts is not None:
        keep_ids = ids & previous
        if not keep_ids:
            _set_decode_recalls(pipe, 1)
            return restore
        extra = [(module, members - keep_ids) for module, members in parts if members - keep_ids]
    released = int(getattr(restore, "released_mib", 0) or 0)
    repinned = 0
    for module, members in extra:
        for group in _offload_groups(module) or []:
            if id(group) in members:
                repinned += int(getattr(group, "_unsloth_resident_bytes", 0))
    released = max(0, released - (repinned >> 20))
    if logger is not None:
        logger.info(
            "diffusion.memory: the VAE decode called back %d MiB of lent encoder groups on %d renders of the size "
            "it was planned for; they stay streamed for this load (%s=0 re-pins them after every decode)",
            released,
            count,
            DECODE_LEND_KEEP_STREAMED_ENV,
        )

    def kept(strict: bool = False) -> None:
        for module, members in extra:
            _keep_groups_resident(
                module,
                module._unsloth_resident_room,
                module._unsloth_resident_device,
                logger,
                only = members,
            )

    kept.released_mib = repinned >> 20
    kept.parts = extra
    kept.encoders_only = True
    kept.copied_before = bool(getattr(restore, "copied_before", False))
    return kept


ROCM_DECODE_FULL_LEND_ENV = "UNSLOTH_DIFFUSION_ROCM_DECODE_FULL_LEND"


def _rocm_decode_lend_floor(pipe: Any, lend: Any, torch: Any, device: Any) -> int:
    """Encoder MiB a short ROCm decode streams: free VRAM overstates its room. Encoders only: a DiT lend would move every decode."""
    try:
        if _env_off(ROCM_DECODE_FULL_LEND_ENV) or not is_rocm_torch(torch):
            return 0
        from .diffusion_vae_oom import _same_card

        encoders = 0
        for name, module in (getattr(pipe, "components", {}) or {}).items():
            if not str(name).startswith("text_encoder") or not getattr(
                module, "_unsloth_resident_room", None
            ):
                continue
            if not _same_card(getattr(module, "_unsloth_resident_device", None) or device, device):
                continue
            for group in _offload_groups(module) or []:
                if getattr(group, "_unsloth_resident", False):
                    encoders += int(getattr(group, "_unsloth_resident_bytes", 0))
        return max(0, min(int(lend[0]), encoders >> 20))
    except Exception:  # noqa: BLE001 - unreadable keeps the shortfall
        return 0


def resident_group_mib(pipe: Any) -> int:
    """MiB an oversized request could release: every resident offload group of the pipeline's components."""
    total = 0
    for module in (getattr(pipe, "components", {}) or {}).values():
        if not getattr(module, "_unsloth_resident_room", None):
            continue
        for group in _offload_groups(module) or []:
            if getattr(group, "_unsloth_resident", False):
                total += int(getattr(group, "_unsloth_resident_bytes", 0))
    return total >> 20


def _any_layer_split(pipe: Any) -> bool:
    from .diffusion_layer_split import is_layer_split
    from .diffusion_multigpu import DENOISER_ATTRS
    return any(is_layer_split(getattr(pipe, name, None)) for name in DENOISER_ATTRS)


def hook_resident_denoiser(
    pipe: Any,
    device: Any,
    logger: Any = None,
    resident: bool = True,
) -> bool:
    """Give a hookless resident torchao transformer block-level offload hooks, every group kept resident, so
    release_resident_groups can stream part of it. On demand, not at load: hooks at load recompile every load's second
    render. True when installed. ``resident=False``: every group streams (the load's flat plan), for a transformer
    that cannot come back to the card whole. A failure whose own return to the card fails raises, the transformer
    split between host and card with no hooks (return_torchao_denoiser / hook_resident_denoiser(resident=False) are
    the ways out)."""
    transformer = getattr(pipe, "transformer", None)
    if (
        transformer is None
        or _offload_groups(transformer)
        or not _pipe_denoisers_hold_torchao(pipe)
        or _any_layer_split(pipe)
    ):
        return False
    import torch

    onload = torch.device(device)
    if onload.type != "cuda":
        return False
    dit_mib = _module_pin_mib(transformer)
    # the load's _torchao_stream_pinnable rule: unpinned, the apply copies the whole transformer to pageable host RAM
    if not _streamed_pin_plan(dit_mib, 0, device = onload)[0]:
        if logger is not None:
            logger.info(
                "diffusion.memory: the resident transformer keeps no offload hooks (%d MiB cannot be pinned)",
                dit_mib,
            )
        return False
    torch_hooks = _module_forward_hook_ids(transformer)
    try:
        import inspect

        from diffusers.hooks import apply_group_offloading

        install_group_offload_buffer_restore()
        install_group_offload_hooks_eager()
        gkwargs: dict[str, Any] = {
            "onload_device": onload,
            "offload_device": torch.device("cpu"),
            "offload_type": "block_level",
            "num_blocks_per_group": DEFAULT_GROUP_BLOCKS,
            "use_stream": True,
        }
        params = inspect.signature(apply_group_offloading).parameters
        for name in ("non_blocking", "record_stream"):
            if name in params:
                gkwargs[name] = True
        if "low_cpu_mem_usage" in params:
            gkwargs["low_cpu_mem_usage"] = False
        pinned_mib = [0]
        _apply_group_offloading_packed(
            apply_group_offloading,
            transformer,
            _torchao_group_offload_kwargs(transformer, gkwargs, pinned_mib),
            logger,
        )
        if not _pin_top_level_group(transformer, logger, pinned_mib, device = onload):
            _skip_top_level_copy_back(transformer, logger)
        if gkwargs.get("record_stream"):
            install_group_prefetch(transformer, onload, logger)
        kept = 0
        if resident:
            kept = _keep_groups_resident(transformer, dit_mib + 1, onload, logger)
            if not all(
                getattr(g, "_unsloth_resident", False) for g in _offload_groups(transformer)
            ):
                raise RuntimeError("not every offload group stayed resident")
    except Exception as exc:  # noqa: BLE001 - the guard still refuses what cannot fit
        # Weights are on host copies; a return to the card that fails raises to the caller.
        _unhook_and_return(transformer, onload, torch_hooks)
        if logger is not None:
            logger.warning("diffusion.memory: resident transformer left without hooks (%s)", exc)
        return False
    # The weights left the card and came back at new addresses: a resident CUDA graph re-reads them before a replay.
    _bump_placement_epoch()
    if resident and _resident_graph_over(transformer):
        # Its graph re-records once at these addresses; later re-pins of streamed groups land where they last did.
        try:
            from .diffusion_stable_arena import want_stable_repin
            why = want_stable_repin(transformer)
        except Exception as exc:  # noqa: BLE001 - re-pins move the stock way and the graph re-records
            why = str(exc)
        if why is not None and logger is not None:
            logger.info("diffusion.memory: resident transformer re-pins the stock way (%s)", why)
    if logger is not None:
        logger.info(
            "diffusion.memory: the resident transformer takes offload hooks (%d MiB kept resident) so this request "
            "can stream part of it",
            kept,
        )
    return True


def _resident_graph_over(module: Any) -> bool:
    try:
        from .diffusion_cuda_graph import wrappers_over
    except Exception:  # noqa: BLE001
        return False
    return any(
        getattr(w, "module", None) is module and getattr(w, "placement", None) is None
        for w in wrappers_over(module)
    )


_FORWARD_HOOK_DICTS = (
    "_forward_pre_hooks",
    "_forward_pre_hooks_with_kwargs",
    "_forward_hooks",
    "_forward_hooks_with_kwargs",
    "_forward_hooks_always_called",
)


def _module_forward_hook_ids(module: Any) -> dict[str, set]:
    return {name: set(getattr(module, name, None) or ()) for name in _FORWARD_HOOK_DICTS}


def _unhook_and_return(transformer: Any, onload: Any, torch_hooks: Optional[dict]) -> None:
    _remove_group_offload_hooks(transformer)
    if torch_hooks is not None:
        _drop_module_forward_hooks_since(transformer, torch_hooks)
    from .diffusion_offload_prefetch import PREFETCHER_ATTR

    for attr in (PREFETCHER_ATTR, "_unsloth_stream_state"):
        transformer.__dict__.pop(attr, None)
    _return_module_tensors(transformer, onload)
    _bump_placement_epoch()


def return_torchao_denoiser(
    pipe: Any,
    device: Any,
    logger: Any = None,
    torch_hooks: Optional[dict] = None,
) -> None:
    """The way back to where a hookless resident torchao transformer started, from wherever a failed
    hook_resident_denoiser left it: streamed under offload hooks (settled) -> every group resident again, the state
    a successful hook_resident_denoiser leaves; split with no hooks -> whole on the card. Raises if it is not there."""
    import torch

    transformer = getattr(pipe, "transformer", None)
    if transformer is None:
        return
    onload = torch.device(device)
    if _offload_groups(transformer):
        _keep_groups_resident(transformer, _module_host_mib(transformer) + 1, onload, logger)
        if not all(getattr(g, "_unsloth_resident", False) for g in _offload_groups(transformer)):
            raise RuntimeError("the transformer's offload groups are not all resident again")
        return
    _unhook_and_return(transformer, onload, torch_hooks)


def module_forward_hook_ids(module: Any) -> dict[str, set]:
    return _module_forward_hook_ids(module)


def _drop_module_forward_hooks_since(module: Any, before: dict[str, set]) -> None:
    """Remove the torch forward hooks registered on ``module`` after ``before`` was taken (the group prefetcher's)."""
    for name, ids in before.items():
        hooks = getattr(module, name, None)
        if hooks is not None:
            for key in set(hooks) - ids:
                hooks.pop(key, None)


def _return_module_tensors(module: Any, onload: Any) -> None:
    """Move ``module``'s weights back to ``onload`` after its hooks are gone. A torchao weight on its host copy can
    still report the card (``Module.to`` skips or fails on it), so its inner tensors move under a new wrapper."""
    import torch
    from diffusers.hooks import group_offloading as go

    from . import diffusion_go_compat as go_compat

    is_torchao = go_compat.is_wrapper_or_false(go)
    for t in [*module.parameters(), *module.buffers()]:
        if _placed_on(t, onload.type, is_torchao):
            continue
        if is_torchao(t):
            names, ctx = t.__tensor_flatten__()
            moved = type(t).__tensor_unflatten__(
                {name: getattr(t, name).to(onload) for name in names}, ctx, t.size(), t.stride()
            )
            go_compat.swap(t, moved, go)
        else:
            t.data = t.data.to(onload)
    if onload.type == "cuda":
        from .diffusion_cuda_graph import synchronize_outside_capture
        synchronize_outside_capture(onload)


def _unwind_group_offload(
    pipe: Any,
    snapshots: list,
    logger: Any = None,
) -> bool:
    """Undo a partial ``_apply_group_offload``: group hooks, the prefetchers' torch hooks and attributes, deferred
    pins. The weights stay where the hooks left them (host copies or the card); the caller's retry moves them."""
    try:
        from .diffusion_offload_prefetch import PREFETCHER_ATTR
        from .diffusion_small_host import ENCODER_PREFETCH_ATTR

        for module, before in snapshots:
            _remove_group_offload_hooks(module)
            _drop_module_forward_hooks_since(module, before)
            for attr in (PREFETCHER_ATTR, ENCODER_PREFETCH_ATTR, "_unsloth_stream_state"):
                module.__dict__.pop(attr, None)
            _drop_deferred_pinning(pipe, module)
        return bool(snapshots)
    except Exception as exc:  # noqa: BLE001 - the original failure propagates
        if logger is not None:
            logger.warning("diffusion.memory: could not unwind partial group offload (%s)", exc)
        return False


def _is_text_encoder_module(pipe: Any, module: Any) -> bool:
    for name, component in (getattr(pipe, "components", {}) or {}).items():
        if component is module:
            return str(name).startswith("text_encoder")
    return False


# "0": pin the denoiser back after every text encoder instead of once per encode_prompt call.
ENCODE_RELEASE_ONCE_ENV = "UNSLOTH_DIFFUSION_ENCODE_RELEASE_ONCE"
# MiB of resident denoiser groups each prompt encode streams at most.
_ENCODE_SURPLUS_ATTR = "_unsloth_encode_surplus_mib"
# "0": the prompt encode always streams the whole surplus, even when free memory holds the encoder's need.
ENCODE_SHORTFALL_ENV = "UNSLOTH_DIFFUSION_ENCODE_SHORTFALL"
_ENCODE_SLACK_MIB = 512
# Per token, in hidden_size x 2 bytes (plus one per layer: output_hidden_states keeps every layer).
_ENCODE_TOKEN_HIDDEN_FACTOR = 32
# Vision inputs are not priced.
_ENCODE_VISUAL_KWARGS = (
    "pixel_values",
    "pixel_values_videos",
    "image_grid_thw",
    "video_grid_thw",
    "images",
)


def _encoder_width(module: Any) -> tuple[Optional[int], int, int]:
    config = getattr(module, "config", None)
    for cfg in (config, getattr(config, "text_config", None)):
        hidden = getattr(cfg, "hidden_size", None) or getattr(cfg, "d_model", None)
        if hidden:
            heads = (
                getattr(cfg, "num_attention_heads", None) or getattr(cfg, "num_heads", None) or 1
            )
            layers = (
                getattr(cfg, "num_hidden_layers", None) or getattr(cfg, "num_layers", None) or 0
            )
            return int(hidden), int(heads), int(layers)
    return None, 1, 0


def encode_need_mib(module: Any, args: Any, kwargs: Any) -> Optional[int]:
    """MiB per encoder call: depth+1 largest streamed groups + activations; None if unpriceable"""
    try:
        import torch

        from .diffusion_offload_prefetch import prefetch_depth

        kwargs = kwargs or {}
        if any(kwargs.get(name) is not None for name in _ENCODE_VISUAL_KWARGS):
            return None
        ids = kwargs.get("input_ids")
        if ids is None:
            ids = next(
                (
                    a
                    for a in (args or ())
                    if isinstance(a, torch.Tensor)
                    and a.dim() == 2
                    and not torch.is_floating_point(a)
                ),
                None,
            )
        if ids is None:
            embeds = kwargs.get("inputs_embeds")
            if not isinstance(embeds, torch.Tensor) or embeds.dim() != 3:
                return None
            batch, tokens = int(embeds.shape[0]), int(embeds.shape[1])
        elif isinstance(ids, torch.Tensor) and ids.dim() == 2:
            batch, tokens = int(ids.shape[0]), int(ids.shape[1])
        else:
            return None
        hidden, heads, layers = _encoder_width(module)
        if not hidden:
            return None
        streamed = sorted(
            (
                _group_nbytes(g)
                for g in (_offload_groups(module) or ())
                if not getattr(g, "_unsloth_resident", False)
            ),
            reverse = True,
        )
        window = sum(streamed[: prefetch_depth() + 1])
        acts = (
            batch
            * tokens
            * (hidden * 2 * (_ENCODE_TOKEN_HIDDEN_FACTOR + layers) + heads * tokens * 4)
        )
        return (
            int(math.ceil((window + acts) / float(1 << 20) * _MEASURED_PEAK_MARGIN))
            + _ENCODE_SLACK_MIB
        )
    except Exception:  # noqa: BLE001 - unpriced: the whole surplus streams
        return None


def encode_available_mib(device: Any = None) -> Optional[int]:
    """Driver free less the VRAM Budget reserve, plus allocator cache outside CUDA graph pools, in MiB."""
    try:
        import torch

        dev = torch.device(device if device is not None else "cuda")
        if dev.type != "cuda":
            return None
        if dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        free, total = (int(x) for x in torch.cuda.mem_get_info(dev))
        free -= user_budget_reserve_bytes(dev, total)
        cached = max(
            0,
            int(torch.cuda.memory_reserved(dev))
            - int(torch.cuda.memory_allocated(dev))
            - _graph_held_cache_bytes(dev.index),
        )
        # clamp after adding the cache: a reserve larger than driver free still claims part of it
        return max(free + cached, 0) >> 20
    except Exception:  # noqa: BLE001
        return None


def _encode_device(pipe: Any) -> Any:
    for module in (getattr(pipe, "components", {}) or {}).values():
        device = getattr(module, "_unsloth_resident_device", None)
        if device is not None and getattr(module, "_unsloth_resident_room", None):
            return device
    return None


def encode_release_mib(pipe: Any, module: Any, args: Any, kwargs: Any, surplus: int) -> int:
    """Only the shortfall (ComfyUI's ``free_memory(memory_required - free)``), at most ``surplus``; unpriced: all."""
    if _env_off(ENCODE_SHORTFALL_ENV):
        return surplus
    need = encode_need_mib(module, args, kwargs)
    if need is None:
        return surplus
    available = encode_available_mib(_encode_device(pipe))
    if available is None:
        return surplus
    return max(0, min(int(surplus), int(need) - int(available)))


def install_encode_release(
    pipe: Any,
    plan: Any,
    logger: Any = None,
) -> int:
    """Stream denoiser to flat room during encodes, pin back per prompt; return hooked count."""
    estimates = getattr(plan, "estimates", None) or {}
    encode_room = estimates.get("encode_resident_transformer_mib")
    whole = getattr(plan, "resident_transformer_mib", None)
    if encode_room is None or not whole:
        return 0
    surplus = int(whole) - max(int(encode_room), 0)
    if surplus <= 0:
        return 0
    from .diffusion_multigpu import parked_components

    if any(str(n).startswith("text_encoder") for n in parked_components(pipe)):
        return 0  # the encoders run on another card: the denoiser keeps its room on this one
    try:
        import weakref

        import torch

        try:
            pipe_ref = weakref.ref(pipe)  # the hooks live on the encoder, which the pipe owns
        except TypeError:
            pipe_ref = lambda: pipe  # noqa: E731 - not weak-referenceable
        disable = getattr(getattr(torch, "compiler", None), "disable", None)
        pending: list = []
        asked = [0]
        active = [0]

        def _before(
            module: Any,
            args: Any,
            kwargs: Any = None,
        ) -> None:
            active[0] += 1
            owner = pipe_ref()
            if owner is None or active[0] > 1:
                return  # nested encoder call: the outer one already released
            # Each encoder prices its own shortfall; a prompt never streams more than the surplus in total.
            need = min(
                encode_release_mib(owner, module, args, kwargs, surplus),
                surplus - asked[0],
            )
            if need <= 0:
                return
            asked[0] += need
            restore = release_resident_groups(
                owner, need, logger, denoisers_only = True, reason = "the prompt encode"
            )
            # No empty_cache: the allocator frees cached segments and retries on OOM; flushing per prompt cost a sync.
            if restore is not None:
                pending.append(restore)

        # encode_prompt calls in flight: their encoders keep one release and the outermost return pins back
        scope = [0]

        def _restore_pending() -> None:
            asked[0] = 0
            while pending:
                pending.pop()()

        def _after(module: Any, args: Any, output: Any) -> None:
            active[0] = max(0, active[0] - 1)
            if active[0] > 0 or scope[0] > 0:
                return  # the next encoder of this prompt reuses the room; encode_prompt's return pins back
            _restore_pending()

        before = disable(_before) if callable(disable) else _before
        after = disable(_after) if callable(disable) else _after
        hooked = 0
        for name, module in (getattr(pipe, "components", {}) or {}).items():
            if not str(name).startswith("text_encoder") or not isinstance(module, torch.nn.Module):
                continue
            handles = (
                module.register_forward_pre_hook(before, with_kwargs = True),
                # always_call: an encode that raises (cancel, OOM) still pins the denoiser back
                module.register_forward_hook(after, always_call = True),
            )
            module._unsloth_encode_release = handles
            hooked += 1
        encode = getattr(pipe, "encode_prompt", None)
        if (
            hooked > 1
            and callable(encode)
            and not _env_off(ENCODE_RELEASE_ONCE_ENV)
            and not getattr(encode, "_unsloth_encode_release_scope", False)
        ):

            @functools.wraps(encode)
            def encode_prompt(*args: Any, **kwargs: Any) -> Any:
                scope[0] += 1
                try:
                    return encode(*args, **kwargs)
                finally:
                    scope[0] -= 1
                    if scope[0] == 0:
                        _restore_pending()

            encode_prompt._unsloth_encode_release_scope = True
            try:
                pipe.encode_prompt = encode_prompt
            except Exception:  # noqa: BLE001 - a read-only attribute keeps the per-encoder pin-back
                pass
        if hooked:
            setattr(pipe, _ENCODE_SURPLUS_ATTR, int(surplus))
        if hooked and logger is not None:
            logger.info(
                "diffusion.memory: the prompt encode streams %d MiB of the resident transformer (%d MiB stay), "
                "pinned again before step 0",
                surplus,
                max(int(encode_room), 0),
            )
        return hooked
    except Exception as exc:  # noqa: BLE001 - fall back to the partial placement rather than risk the encode
        if logger is not None:
            logger.warning(
                "diffusion.memory: encode release not installed (%s); the transformer streams past the flat room",
                exc,
            )
        release_resident_groups(
            pipe, surplus, logger, denoisers_only = True, reason = "the partial placement"
        )
        return 0


MEASURED_RESERVE_DENOISE_PHASE_INDEX = 13

DERIVED_REFERENCE_PRICE_ENV = "UNSLOTH_DIFFUSION_DERIVED_REFERENCE_PRICE"
# References priced by token count, not the flat 8192 MiB/MP (Qwen-Image-2.1 edit 1024^2: 3271-3447 MiB, 2061 K/V cache).
_DERIVED_REFERENCE_FAMILIES = frozenset({"qwen-image-2.1"})


def derived_reference_pricing_enabled() -> bool:
    return not _env_off(DERIVED_REFERENCE_PRICE_ENV)


def _reference_pixels_per_token(pipe: Any) -> Optional[int]:
    try:
        scale = int(getattr(pipe, "vae_scale_factor", 0) or 0)
        config = getattr(getattr(pipe, "transformer", None), "config", None)
        patch = int(getattr(config, "patch_size", 1) or 1) if config is not None else 0
    except Exception:  # noqa: BLE001
        return None
    if scale <= 0 or patch <= 0:
        return None
    return (scale * patch) ** 2


def _prefix_kv_bytes_per_token(pipe: Any, compute_bytes: int) -> Optional[int]:
    """Condition K/V cache bytes per cached token (0: no prefix cache; None: unreadable)."""
    transformer = getattr(pipe, "transformer", None)
    config = getattr(transformer, "config", None)
    if transformer is None or config is None:
        return None
    try:
        from .diffusion_prefix_kv import _takes_prefix_kv

        if not _takes_prefix_kv(transformer) or not getattr(config, "causal_condition", False):
            return 0
        layers = int(getattr(config, "num_layers", 0) or 0)
        heads = int(
            getattr(config, "num_key_value_heads", None)
            or getattr(config, "num_attention_heads", 0)
            or 0
        )
        head_dim = int(getattr(config, "attention_head_dim", 0) or 0)
    except Exception:  # noqa: BLE001
        return None
    if layers <= 0 or heads <= 0 or head_dim <= 0:
        return None
    return layers * 2 * heads * head_dim * max(1, int(compute_bytes or 2))


def derived_reference_need_mib(
    pipe: Any,
    *,
    family: Optional[str],
    phase_mib: int,
    width: Optional[int],
    height: Optional[int],
    batch_size: int = 1,
    reference_pixels: int = 0,
    cfg: Optional[bool] = None,
    compute_bytes: int = 2,
    quadratic_attention: bool = False,
) -> Optional[int]:
    """Denoise MiB of a reference request: ``phase_mib`` scaled by joint sequence / 1024^2 plus the condition K/V cache,
    doubled under CFG. None keeps the flat allowance (unmeasured family, kill switch, quadratic attention, unreadable)."""
    if not derived_reference_pricing_enabled() or quadratic_attention:
        return None
    name = (str(family or "").split() or [""])[0].lower()
    if name not in _DERIVED_REFERENCE_FAMILIES or not phase_mib or int(reference_pixels or 0) <= 0:
        return None
    per_token = _reference_pixels_per_token(pipe)
    kv_bytes = _prefix_kv_bytes_per_token(pipe, compute_bytes)
    if per_token is None or kv_bytes is None:
        return None
    batch = max(1, int(batch_size or 1))
    target = max(64, int(width or DEFAULT_IMAGE_WIDTH)) * max(
        64, int(height or DEFAULT_IMAGE_HEIGHT)
    )
    reference = int(reference_pixels)
    bucket = float(DEFAULT_IMAGE_WIDTH * DEFAULT_IMAGE_HEIGHT)
    branches = 1 if cfg is False else 2
    activation = float(phase_mib) * max(1.0, (target + reference) * batch / bucket) * branches
    cache = (reference // per_token) * batch * branches * kv_bytes / float(1 << 20)
    step = _MEASURED_PEAK_ROUND_MIB
    total = activation + cache * _MEASURED_PEAK_MARGIN
    return int(-(-total // step) * step)


# "0": the load places for text-to-image only; an edit's reference then streams resident groups mid-render.
EDIT_LOAD_PLACEMENT_ENV = "UNSLOTH_DIFFUSION_EDIT_LOAD_PLACEMENT"
# ``_unsloth_measured_reserve`` slot: (denoise phase MiB, MiB the placement covers).
MEASURED_RESERVE_REFERENCE_INDEX = 14
# Whether the small-host dense seed (``_MEASURED_SMALL_HOST_DENSE_PEAK_MIB``) sized the load.
MEASURED_RESERVE_SMALL_HOST_DENSE_INDEX = 15
MEASURED_RESERVE_ROCM_NATIVE_INT8_INDEX = 16


def edit_load_placement_enabled() -> bool:
    return derived_reference_pricing_enabled() and not _env_off(EDIT_LOAD_PLACEMENT_ENV)


def _default_reference_pixels(family: str) -> int:
    """Uses the request path's helpers so the load and the render-time guard price the same image."""
    try:
        from .diffusion_conditioning import default_reference_pixels
        from .diffusion_families import _FAMILIES

        fam = next((f for f in _FAMILIES if str(f.name).lower() == family), None)
        return default_reference_pixels(fam) if fam is not None else 0
    except Exception:  # noqa: BLE001 - unreadable: no edit placement
        return 0


def _reference_output_within(
    family: Optional[str],
    width: Optional[int],
    height: Optional[int],
    batch_size: int = 1,
) -> bool:
    pixels = (
        max(64, int(width or DEFAULT_IMAGE_WIDTH))
        * max(64, int(height or DEFAULT_IMAGE_HEIGHT))
        * max(1, int(batch_size or 1))
    )
    side = 0
    try:
        from .diffusion_families import _FAMILIES

        name = (str(family or "").split() or [""])[0].lower()
        fam = next((f for f in _FAMILIES if str(f.name).lower() == name), None)
        side = int(getattr(fam, "edit_output_resolution", None) or 0) if fam is not None else 0
    except Exception:  # noqa: BLE001
        side = 0
    return pixels <= max(DEFAULT_IMAGE_WIDTH * DEFAULT_IMAGE_HEIGHT, side * side)


def _load_reference_need(
    pipe: Any,
    *,
    family: Optional[str],
    speed_mode: Optional[str],
    quant: Optional[str],
    static_seed: bool,
) -> Optional[tuple[int, int]]:
    """(denoise phase MiB, denoise MiB) of a guidance-free default edit; None when unpriced or switched off."""
    name = (str(family or "").split() or [""])[0].lower()
    if not edit_load_placement_enabled() or name not in _DERIVED_REFERENCE_FAMILIES:
        return None
    phases = _MEASURED_IMAGE_ACTIVATION_MIB.get(name)
    if (
        phases is None
        or not static_seed
        or not bool(getattr(pipe, "_unsloth_phase_seeds", False))
        or str(speed_mode or "") not in _MEASURED_PEAK_SPEED_MODES
    ):
        return None
    reference = _default_reference_pixels(name)
    if not reference:
        return None
    step = _MEASURED_PEAK_ROUND_MIB
    row = phases[1 if speed_mode == "max" else 0]
    phase = int(math.ceil(row[_PHASE_DENOISE_COLUMN] * _MEASURED_PEAK_MARGIN))
    phase = int(-(-phase // step) * step)
    need = derived_reference_need_mib(
        pipe,
        family = family,
        phase_mib = phase,
        width = DEFAULT_IMAGE_WIDTH,
        height = DEFAULT_IMAGE_HEIGHT,
        reference_pixels = reference,
        cfg = False,
    )
    if need is None:
        return None
    if quant is not None:
        learned = measured_image_runtime_mib(
            family, speed_mode, quant = with_workflow(quant, "edit"), static_seed = False
        )
        if learned is not None:
            need = max(int(need), int(learned))
    return phase, int(need)


def load_covered_reference_need_mib(
    pipe: Any,
    *,
    width: Optional[int],
    height: Optional[int],
    batch_size: int = 1,
    reference_pixels: int = 0,
    cfg: Optional[bool] = None,
    quadratic_attention: bool = False,
) -> Optional[int]:
    reserve = getattr(pipe, "_unsloth_measured_reserve", None) or ()
    if len(reserve) <= MEASURED_RESERVE_REFERENCE_INDEX or int(reference_pixels or 0) <= 0:
        return None
    covered = reserve[MEASURED_RESERVE_REFERENCE_INDEX]
    if not covered or not edit_load_placement_enabled():
        return None
    return derived_reference_need_mib(
        pipe,
        family = reserve[1],
        phase_mib = int(covered[0]),
        width = width,
        height = height,
        batch_size = batch_size,
        reference_pixels = int(reference_pixels),
        cfg = cfg,
        compute_bytes = reserve[4] if len(reserve) > 4 and reserve[4] else 2,
        quadratic_attention = quadratic_attention,
    )


def static_reference_release_mib(pipe: Any, need_mib: int) -> Optional[int]:
    reserve = getattr(pipe, "_unsloth_measured_reserve", None)
    if not reserve or len(reserve) <= MEASURED_RESERVE_REFERENCE_INDEX:
        return None
    covered = reserve[MEASURED_RESERVE_REFERENCE_INDEX]
    if not covered:
        return None
    return max(0, int(need_mib) - max(int(reserve[0]), int(covered[1])))


def live_reference_shortfall_mib(
    pipe: Any,
    need_mib: int,
    device: Any = None,
) -> Optional[int]:
    """MiB ``need_mib`` lacks in free memory now (driver free less budget reserve, plus reusable cache); None if unreadable."""
    try:
        import torch

        dev = torch.device(device if device is not None else "cuda")
        if dev.type != "cuda":
            return None
        if dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        free, total = (int(x) for x in torch.cuda.mem_get_info(dev))
        free -= user_budget_reserve_bytes(dev, total)
        cached = max(
            0,
            int(torch.cuda.memory_reserved(dev))
            - int(torch.cuda.memory_allocated(dev))
            - _graph_held_cache_bytes(dev.index),
        )
        return max(0, int(need_mib) + _DECODE_SLACK_MIB - ((free + cached) >> 20))
    except Exception:  # noqa: BLE001 - unreadable: the planned release stands
        return None


def placement_measured_activation(pipe: Any) -> Optional[CalibratedImageActivation]:
    """The measured activation row the load placed ``pipe`` from (its family, speed tier and compute width, as recorded
    in ``_unsloth_measured_reserve``), else None: the generate guard then keeps the flat estimate. Never raises."""
    try:
        reserve = getattr(pipe, "_unsloth_measured_reserve", None) or ()
        if len(reserve) < 3:
            return None
        family, speed_mode = reserve[1], reserve[2]
        compute_bytes = reserve[4] if len(reserve) > 4 and reserve[4] else 2
        return calibrated_image_activation(
            family,
            max_speed = str(speed_mode or "").strip().lower() == "max",
            compute_bytes = int(compute_bytes),
        )
    except Exception:  # noqa: BLE001 - unknown keeps the flat estimate
        return None


def measured_request_extra_mib(
    pipe: Any,
    *,
    width: Optional[int],
    height: Optional[int],
    batch_size: int = 1,
    condition_pixels: int = 0,
    cfg: Optional[bool] = None,
    unpriced_references: bool = False,
    workflow: Optional[str] = None,
    tier_peak_mib: Optional[int] = None,
    reference_pixels: int = 0,
    quadratic_attention: bool = False,
) -> int:
    """MiB a request needs beyond what the measured placement reserved; plus a priced LoRA forward past its load reserve."""
    extra = _measured_request_extra_mib(
        pipe,
        width = width,
        height = height,
        batch_size = batch_size,
        condition_pixels = condition_pixels,
        cfg = cfg,
        unpriced_references = unpriced_references,
        workflow = workflow,
        tier_peak_mib = tier_peak_mib,
        reference_pixels = reference_pixels,
        quadratic_attention = quadratic_attention,
    )
    if not getattr(pipe, "_unsloth_measured_reserve", None) or not getattr(
        pipe, "_unsloth_loras", None
    ):
        return extra
    from .diffusion_lora_memory import request_extra_mib as lora_request_extra_mib

    return extra + lora_request_extra_mib(
        pipe,
        width = width,
        height = height,
        batch_size = batch_size,
        extra_pixels = max(int(condition_pixels or 0), int(reference_pixels or 0)),
    )


def _measured_request_extra_mib(
    pipe: Any,
    *,
    width: Optional[int],
    height: Optional[int],
    batch_size: int = 1,
    condition_pixels: int = 0,
    cfg: Optional[bool] = None,
    unpriced_references: bool = False,
    workflow: Optional[str] = None,
    tier_peak_mib: Optional[int] = None,
    reference_pixels: int = 0,
    quadratic_attention: bool = False,
) -> int:
    """MiB a request needs beyond what the measured placement reserved (0 when it fits or none was made).  ``tier_peak_mib``:
    a deferred profile's tier peak (``TIER_MOVED_ATTR``), raising eager pricing; None keeps the flat estimate. ``workflow``:
    a workflow other than text-to-image also reads the peak recorded under its own key (``with_workflow``). ``cfg``:
    whether the request runs classifier-free guidance (None: unknown, treated as running it). ``unpriced_references``:
    the request carries reference images whose latents join the denoiser's sequence but are not in
    ``condition_pixels`` (FLUX.2 Klein's primary reference): a placement made from a dense default / max tier seed,
    measured on text-to-image, then sizes the request from the flat estimate.

    A placement that sized its resident blocks from the denoise phase (``MEASURED_RESERVE_DENOISE_PHASE_INDEX``) holds
    only that phase's reserve while the steps run: a request it was sized for (text-to-image, at most the 1024x1024
    bucket, no condition images or tier peak, within the whole-render reserve) releases nothing, its encode and decode
    priced by their own hooks; any other request is priced against the denoise reserve, which first streams the blocks
    the phase sizing added. ``reference_pixels`` (unweighted): priced by ``derived_reference_need_mib`` when set."""
    from .diffusion_lora_memory import priced as lora_priced

    reserve = getattr(pipe, "_unsloth_measured_reserve", None)
    if not reserve:
        return 0
    phase = (
        reserve[MEASURED_RESERVE_DENOISE_PHASE_INDEX]
        if len(reserve) > MEASURED_RESERVE_DENOISE_PHASE_INDEX
        else None
    )
    headroom, family, speed_mode = reserve[:3]
    dense_mib = reserve[3] if len(reserve) > 3 else None
    compute_bytes = reserve[4] if len(reserve) > 4 and reserve[4] else 2
    identity = getattr(pipe, "_unsloth_peak_identity", None)
    sized = dict(
        width = width,
        height = height,
        batch_size = batch_size,
        dense_transformer_mib = dense_mib,
        compute_bytes = compute_bytes,
    )
    # Seeded families keep their seed and load-time peak; a later peak only places the next load, so
    # a same-size request must not stream resident groups. Unseeded: learned peak only.
    sized["phase_seeds"] = bool(getattr(pipe, "_unsloth_phase_seeds", False))
    sized["dense_tier_seeds"] = bool(getattr(pipe, "_unsloth_dense_tier_seeds", False))
    sized["static_seed"] = bool(reserve[8]) if len(reserve) > 8 and reserve[8] is not None else True
    sized["dense_bf16"] = bool(len(reserve) > 10 and reserve[10])
    sized["small_host_int8"] = bool(len(reserve) > 11 and reserve[11])
    sized["streamed"] = bool(len(reserve) > 12 and reserve[12])
    sized["small_host_dense"] = bool(
        len(reserve) > MEASURED_RESERVE_SMALL_HOST_DENSE_INDEX
        and reserve[MEASURED_RESERVE_SMALL_HOST_DENSE_INDEX]
    )
    sized["rocm_native_int8"] = bool(
        len(reserve) > MEASURED_RESERVE_ROCM_NATIVE_INT8_INDEX
        and reserve[MEASURED_RESERVE_ROCM_NATIVE_INT8_INDEX]
    )
    need = measured_image_runtime_mib(family, speed_mode, **sized)
    learned = reserve[5] if len(reserve) > 5 else None
    # placed from a peak recorded without CFG: a request that runs it doubles the denoiser batch no measurement covers
    cfg_unmeasured = bool(len(reserve) > 9 and reserve[9]) and cfg is not False
    # tier and phase seeds were measured on text-to-image: an unsized reference is not covered
    tier_seeded = str(speed_mode or "") in _MEASURED_PEAK_SPEED_MODES and (
        (dense_mib is not None and sized["dense_tier_seeds"])
        or (dense_mib is None and sized["phase_seeds"])
    )
    tier_moved = bool(getattr(pipe, TIER_MOVED_ATTR, False))
    tier_peak = int(tier_peak_mib) if tier_moved and tier_peak_mib else None
    if (
        tier_peak is None
        and tier_moved
        and sized["dense_bf16"]
        and isinstance(identity, tuple)
        and len(identity) == 3
        and identity[2] not in (None, speed_mode)
    ):
        # a deferred profile's engaged tier with a bf16 seed of its own: priced from it until it records a peak, not
        # from the flat estimate (which streamed resident encoder groups out and back on every compiled render)
        tier_peak = _dense_seed_mib(
            str(family or "").lower(),
            str(identity[2]),
            int(dense_mib or 0),
            max(2, int(compute_bytes or 2)),
            sized["dense_tier_seeds"],
            bf16 = True,
        )
        if tier_peak is not None:
            tier_peak = measured_image_runtime_mib(
                family, str(identity[2]), **{**sized, "static_seed": True}
            )
    if (unpriced_references and tier_seeded) or (
        # eager-only seeds: same invalidation as a learned peak
        (
            learned
            or need is None
            or sized["dense_bf16"]
            or sized["small_host_int8"]
            or sized["rocm_native_int8"]
            or sized["small_host_dense"]
        )
        and (
            getattr(pipe, "_unsloth_peak_static", False)
            or (tier_moved and tier_peak is None)
            or (getattr(pipe, "_unsloth_loras", None) and lora_priced(pipe) is None)
            or cfg_unmeasured
        )
    ):
        # Learned peak stale (unpriced LoRA, VAE saver not engaged): size from flat estimate.
        flat = estimate_image_runtime_mib(
            width = width,
            height = height,
            batch_size = batch_size,
            family = family,
            condition_pixels = condition_pixels,
        )
        return max(0, int(flat) - int(phase or headroom))
    if learned:
        # Scaled from the load-reserved peak, not the store (may be evicted or left empty).
        from .diffusion_measured_peaks import resolution_bucket

        w = max(64, int(width or DEFAULT_IMAGE_WIDTH))
        h = max(64, int(height or DEFAULT_IMAGE_HEIGHT))
        batch = max(1, int(batch_size or 1))
        covered = (
            reserve[6]
            if len(reserve) > 6 and reserve[6]
            else DEFAULT_IMAGE_WIDTH * DEFAULT_IMAGE_HEIGHT
        )
        # the learned store's own scaling: a request past the covered bucket takes its bucket's ceiling, squared over
        # the image's pixels for a math-attention entry (linear over the batch)
        scale = 1.0
        if len(reserve) > 7 and reserve[7]:
            if w * h > int(covered):
                scale = (resolution_bucket(w, h, 1) / float(covered)) ** 2
            scale *= batch
        elif w * h * batch > int(covered):
            scale = resolution_bucket(w, h, batch) / float(covered)
        step = _MEASURED_PEAK_ROUND_MIB
        scaled = int(-(-(float(learned) * scale * _MEASURED_PEAK_MARGIN) // step) * step)
        seeded = need is not None
        need = scaled if need is None else max(need, scaled)
        if not seeded and isinstance(identity, tuple) and len(identity) == 3:
            stored = measured_image_runtime_mib(family, speed_mode, quant = identity[1], **sized)
            if stored is not None:
                need = max(need, stored)
    if need is None and isinstance(identity, tuple) and len(identity) == 3:
        need = measured_image_runtime_mib(family, speed_mode, quant = identity[1], **sized)
    if tier_peak is not None:
        need = tier_peak if need is None else max(int(need), tier_peak)
    base_need = need
    own_learned = None
    cond = max(0, int(condition_pixels or 0)) * max(1, int(batch_size or 1))
    allowance = int(
        8192 * cond / float(DEFAULT_IMAGE_WIDTH * DEFAULT_IMAGE_HEIGHT) * _MEASURED_PEAK_MARGIN
    )
    if need is not None:
        need += allowance
    sized_for = True  # the request is the one the placement was sized for (``phase`` pricing)
    if isinstance(identity, tuple) and len(identity) == 3:
        keyed = with_workflow(identity[1], workflow)
        if keyed != identity[1]:
            sized_for = False  # another workflow: its denoise phase was never measured against the placement
            off = (
                with_workflow(f"{without_cfg_off(identity[1])}|{CFG_OFF_PART}", workflow)
                if cfg is False
                and getattr(pipe, "_unsloth_peak_expects_cfg", False)
                and cfg_off_peaks_enabled()
                else None
            )

            def _own(**kw: Any) -> Optional[int]:
                found = None
                if off is not None:
                    found = measured_image_runtime_mib(family, speed_mode, quant = off, **kw)
                if found is None:
                    found = measured_image_runtime_mib(family, speed_mode, quant = keyed, **kw)
                return found

            own = _own(**sized)
            # Learned peak only: the pixel-scaled static seed must not raise the token price.
            own_learned = _own(**{**sized, "static_seed": False}) if own is not None else None
            if own is not None:
                # Learned workflow peak: condition images resident, so no allowance is charged.
                need = own if need is None else max(need, own)
    if need is None:
        return 0
    covered = (
        reserve[MEASURED_RESERVE_REFERENCE_INDEX]
        if len(reserve) > MEASURED_RESERVE_REFERENCE_INDEX
        else None
    )
    if (
        not phase
        and covered
        and allowance > 0
        and int(reference_pixels or 0) > 0
        and tier_peak is None
        and base_need is not None
        and (
            int(base_need) <= int(headroom)
            or _reference_output_within(family, width, height, batch_size)
        )
    ):
        # only the steps grow with the reference (encode and decode run under their own hooks)
        derived = load_covered_reference_need_mib(
            pipe,
            width = width,
            height = height,
            batch_size = batch_size,
            reference_pixels = int(reference_pixels),
            cfg = cfg,
            quadratic_attention = quadratic_attention,
        )
        if derived is not None:
            if own_learned is not None:
                derived = max(int(derived), int(own_learned))
            return max(0, int(derived) - max(int(headroom), int(covered[1])))
    if phase:
        pixels = (
            max(64, int(width or DEFAULT_IMAGE_WIDTH))
            * max(64, int(height or DEFAULT_IMAGE_HEIGHT))
            * max(1, int(batch_size or 1))
        )
        within = (
            tier_peak is None
            and pixels <= DEFAULT_IMAGE_WIDTH * DEFAULT_IMAGE_HEIGHT
            and base_need is not None
            and int(base_need) <= int(headroom)
        )
        if sized_for and allowance == 0 and within and int(need) <= int(headroom):
            return 0
        if within and allowance > 0 and int(reference_pixels or 0) > 0:
            # encode and decode run under their own hooks; only the steps grow with the reference
            derived = derived_reference_need_mib(
                pipe,
                family = family,
                phase_mib = int(phase),
                width = width,
                height = height,
                batch_size = batch_size,
                reference_pixels = int(reference_pixels),
                cfg = cfg,
                compute_bytes = compute_bytes,
                quadratic_attention = quadratic_attention,
            )
            if derived is not None:
                if own_learned is not None:
                    derived = max(int(derived), int(own_learned))
                return max(0, int(derived) - int(phase))
        return max(0, int(need) - int(phase))
    return max(0, int(need) - int(headroom))


def apply_memory_plan(
    pipe: Any,
    plan: MemoryPlan,
    *,
    device: str,
    placement_device: Optional[str] = None,
    logger: Any = None,
) -> tuple[str, bool]:
    """placement_device must be indexed (cuda:1); a bare cuda lets CPU offload fall back to cuda:0."""
    placement = placement_device or device
    try:
        pipe._unsloth_applied_plan = None
        setattr(pipe, _PARTIAL_PIN_ATTR, plan_pins_streamed_part(plan))
        setattr(pipe, _LATE_PARTIAL_PIN_ATTR, False)
    except Exception:  # noqa: BLE001
        pass
    # Before any hook keeps a host copy: ROCm turns copies from private file mappings into anonymous memory.
    from .rocm_shared_mapping import share_pipeline_mapped_weights

    share_pipeline_mapped_weights(pipe, logger)
    tiling_engaged = False
    if plan.vae_tiling:
        tiling_engaged = _enable_vae_saver(pipe, "enable_vae_tiling", "enable_tiling", logger)
    if plan.vae_slicing:
        _enable_vae_saver(pipe, "enable_vae_slicing", "enable_slicing", logger)

    def _fallback_to_model_offload() -> None:
        # Group plan set vae_tiling=False; model-offload fallback can OOM on decode, so enable tiling.
        nonlocal tiling_engaged
        pipe.enable_model_cpu_offload(device = placement)
        keep_cpu_weights_on_offload(pipe, logger)
        if not tiling_engaged:
            tiling_engaged = _enable_vae_saver(pipe, "enable_vae_tiling", "enable_tiling", logger)

    _WSL2_PIN_REFUSED.clear()  # an earlier load may have held what WSL2 refused then
    policy = plan.offload_policy
    from .diffusion_tp2 import PlacementError as _TPPlacementError
    from .diffusion_tp2 import is_installed as _tp_installed

    tp_denoiser = _tp_installed(getattr(pipe, "transformer", None))
    if tp_denoiser and policy not in (OFFLOAD_NONE, OFFLOAD_GROUP):
        # every other tier moves or hooks the denoiser, whose shards it cannot see (diffusion_tp2)
        raise _TPPlacementError(
            f"offload policy {policy!r} cannot keep a tensor-parallel denoiser resident"
        )
    unet_whole = (
        _low_vram_whole_module(
            plan,
            "group offload streams transformer blocks only; the U-Net takes whole-module offload",
        )
        if getattr(pipe, "transformer", None) is None
        else None
    )
    if unet_whole is not None and getattr(pipe, "unet", None) is not None:
        # Group offload streams only transformer blocks; U-Nets take the whole-module tier.
        policy = OFFLOAD_MODEL
        try:
            pipe._unsloth_applied_plan = unet_whole
        except Exception:  # noqa: BLE001
            pass
    if policy == OFFLOAD_MODEL and _stream_unet_instead_of_model_offload(pipe, placement, logger):
        policy = OFFLOAD_GROUP
        try:
            pipe._unsloth_applied_plan = replace(
                plan, offload_policy = OFFLOAD_GROUP, stream_text_encoders = True
            )
        except Exception:  # noqa: BLE001
            pass
    elif policy == OFFLOAD_MODEL:
        pipe.enable_model_cpu_offload(device = placement)
        keep_cpu_weights_on_offload(pipe, logger)
        _defer_module_pins(pipe, placement, logger)
    elif policy == OFFLOAD_GROUP:
        # getattr, not attribute access: manually built / duck-typed plans predate this field.
        group_kwargs: dict[str, Any] = {
            "stream_text_encoders": bool(getattr(plan, "stream_text_encoders", False))
        }
        if not bool(getattr(plan, "stream_transformer", True)):
            group_kwargs["stream_transformer"] = False
        resident_mib = getattr(plan, "resident_transformer_mib", None)
        if resident_mib:
            group_kwargs["resident_transformer_mib"] = int(resident_mib)
        resident_te_mib = getattr(plan, "resident_text_encoder_mib", None)
        if resident_te_mib and group_kwargs["stream_text_encoders"]:
            group_kwargs["resident_text_encoder_mib"] = int(resident_te_mib)
        parked_ordinal = getattr(plan, "parked_ordinal", None)
        if parked_ordinal is not None and getattr(plan, "parked_components", None):
            group_kwargs["parked"] = (int(parked_ordinal), tuple(plan.parked_components))
        _set_group_offload_failure(pipe, None)
        applied = _apply_group_offload(pipe, placement, logger, **group_kwargs)
        failure = getattr(pipe, _GROUP_OFFLOAD_FAILURE_ATTR, None)
        if not applied and tp_denoiser:
            # the fallbacks below stream or whole-module offload the denoiser: TP must be undone first
            raise _TPPlacementError(
                f"the encoders could not be group offloaded beside the shards ({failure})"
            )
        if not applied and failure is not None and _is_oom(failure):
            _set_group_offload_failure(pipe, None)  # the retry records its own failure, if any
            lowered = _retry_group_offload_lower(pipe, plan, placement, logger, failure)
            if lowered is not None:
                applied = True
                try:
                    pipe._unsloth_applied_plan = lowered
                except Exception:  # noqa: BLE001
                    pass
        if not applied:
            if "stream_transformer" in group_kwargs and _pipe_denoisers_hold_torchao(pipe):
                raise RuntimeError(
                    "the text encoder could not be streamed beside the resident quantised "
                    "transformer, and whole-module offload cannot move torchao weights"
                )
            if _pipe_denoisers_hold_torchao(pipe) and not _model_offload_fits_quantised(plan):
                # Whole-module offload would onload the quantised transformer whole, which is what streaming avoided.
                raise RuntimeError(
                    "group offloading could not be set up for the quantised transformer, and it does not "
                    "fit the GPU whole for whole-module offload"
                )
            declined = _rocm_whole_fallback_refusal(pipe)
            if declined is not None:
                if logger is not None:
                    logger.warning("diffusion.memory: %s", declined)
                raise RuntimeError(declined)
            _fallback_to_model_offload()
            policy = OFFLOAD_MODEL
    elif policy == OFFLOAD_STREAMING:
        resident_mib = getattr(plan, "resident_transformer_mib", None)
        resident_te_mib = getattr(plan, "resident_text_encoder_mib", None)
        unpinned = streams_companions_unpinned(plan)
        if resident_mib and resident_te_mib:
            _apply_streaming_offload(
                pipe,
                placement,
                logger,
                resident_transformer_mib = int(resident_mib),
                resident_text_encoder_mib = int(resident_te_mib),
                stream_companions_unpinned = unpinned,
            )
        elif resident_mib:
            _apply_streaming_offload(
                pipe,
                placement,
                logger,
                resident_transformer_mib = int(resident_mib),
                stream_companions_unpinned = unpinned,
            )
        else:
            _apply_streaming_offload(pipe, placement, logger, stream_companions_unpinned = unpinned)
    elif policy == OFFLOAD_SEQUENTIAL:
        try:
            pipe.enable_sequential_cpu_offload(device = placement)
        except Exception as exc:  # noqa: BLE001 - keep the model loadable
            if logger is not None:
                logger.warning(
                    "diffusion.memory: sequential offload failed (%s); "
                    "falling back to whole-module offload",
                    exc,
                )
            _fallback_to_model_offload()
            policy = OFFLOAD_MODEL
    elif (
        getattr(plan, "secondary_ordinal", None) is not None
        or getattr(plan, "layer_split", None) is not None
    ):
        if getattr(plan, "layer_split", None) is not None:
            from .diffusion_layer_split_plan import apply_layer_split_plan as _apply_split
        else:
            from .diffusion_multigpu import apply_split_plan as _apply_split
        if not _apply_split(pipe, plan, placement = placement, logger = logger):
            fallback = getattr(plan, "fallback_plan", None)
            if (
                fallback is not None
                and getattr(fallback, "secondary_ordinal", None) is None
                and getattr(fallback, "layer_split", None) is None
            ):
                # the policy one card would have used (group offload keeps a torchao denoiser loadable)
                result = apply_memory_plan(
                    pipe, fallback, device = device, placement_device = placement_device, logger = logger
                )
                # applied_plan() must report the fallback (or the lower re-plan it recorded), not the split
                if getattr(pipe, "_unsloth_applied_plan", None) is None:
                    try:
                        pipe._unsloth_applied_plan = fallback
                    except Exception:  # noqa: BLE001
                        pass
                return result
            _fallback_to_model_offload()
            policy = OFFLOAD_MODEL
            try:
                pipe._unsloth_applied_plan = replace(
                    plan,
                    offload_policy = OFFLOAD_MODEL,
                    secondary_ordinal = None,
                    secondary_components = None,
                    fallback_plan = None,
                    layer_split = None,
                )
            except Exception:  # noqa: BLE001
                pass
    else:
        from .diffusion_fast_load import fast_upload

        components = getattr(pipe, "components", None)
        modules = list(components.values()) if isinstance(components, dict) else []
        with fast_upload(modules, placement, logger = logger):
            pipe.to(placement)
    from .diffusion_manual_cast import convert_resident_pipe_

    convert_resident_pipe_(pipe, logger = logger)
    return policy, tiling_engaged


UNET_STREAM_ENV = "UNSLOTH_DIFFUSION_UNET_STREAM"
# Measured SDXL 1024^2, 25 steps, diffusers 0.41, L4 bf16 / T4 fp16; MiB above weights.
_MEASURED_UNET_OFFLOAD_DENOISE_MIB = 817
# Streamed: worst phase is the VAE decode (L4 bf16).
_MEASURED_UNET_STREAMED_PEAK_MIB = 2435
# force_upcast fp16 VAE (T4) decodes in fp32.
_MEASURED_UNET_STREAMED_FP32_DECODE_PEAK_MIB = 3228
_UNET_STREAM_SLACK_MIB = 512
# 333 MiB above weights at 1024^2 (168 prefetch + 165 activations); 2048^2: 168 + 4 x 165.
_MEASURED_UNET_STREAMED_DENOISE_MIB = 828
# =0: size the resident leaves from the decode peak for the whole render (no lending, the #16295 sizing).
UNET_STREAM_LEND_ENV = "UNSLOTH_DIFFUSION_UNET_STREAM_LEND"


def unet_stream_lends_decode() -> bool:
    """Resident UNet leaves are sized from the denoise peak and lent to the VAE decode (release_for_decode streams the
    shortfall again before the decode and re-pins it after), as ComfyUI unloads part of the UNet for its decode."""
    return not _env_off(UNET_STREAM_LEND_ENV)


def unet_decode_lend(fp32_decode: bool = False) -> tuple[int, int, int, bool]:
    """The ``DECODE_LEND_ATTR`` tuple of a streamed UNet: the decode's measured peak above the weights at 1024^2,
    scaled linearly with the canvas (a tiled decode grows slower: it releases more than it needs, never less)."""
    peak = (
        _MEASURED_UNET_STREAMED_FP32_DECODE_PEAK_MIB
        if fp32_decode
        else _MEASURED_UNET_STREAMED_PEAK_MIB
    )
    return (peak, peak, DEFAULT_IMAGE_WIDTH * DEFAULT_IMAGE_HEIGHT, False)


def _measured_reserve_mib(peak_mib: int) -> int:
    step = _MEASURED_PEAK_ROUND_MIB
    return int(-(-(peak_mib * _MEASURED_PEAK_MARGIN) // step) * step)


def unet_stream_room_mib(
    free_mib: int,
    unet_mib: int,
    vae_mib: int,
    *,
    fp32_decode: bool = False,
    lend: Optional[bool] = None,
) -> Optional[int]:
    """None if whole-module offload fits; else MiB of UNet leaves to keep resident. ``lend`` (default: the kill switch
    ``UNSLOTH_DIFFUSION_UNET_STREAM_LEND``): sized from the denoise peak, the decode borrows the shortfall through
    release_for_decode; off: sized so the decode fits beside every resident leaf for the whole render."""
    if unet_mib + _measured_reserve_mib(_MEASURED_UNET_OFFLOAD_DENOISE_MIB) <= free_mib:
        return None
    if lend is None:
        lend = unet_stream_lends_decode()
    if lend:
        peak = _MEASURED_UNET_STREAMED_DENOISE_MIB
    else:
        peak = (
            _MEASURED_UNET_STREAMED_FP32_DECODE_PEAK_MIB
            if fp32_decode
            else _MEASURED_UNET_STREAMED_PEAK_MIB
        )
    reserve = _measured_reserve_mib(peak) + _UNET_STREAM_SLACK_MIB
    return max(0, int(free_mib) - int(vae_mib) - reserve)


def _vae_decodes_in_fp32(vae: Any) -> bool:
    try:
        import torch
        first = next(iter(vae.parameters()), None)
        return (
            first is not None
            and first.dtype == torch.float16
            and bool(getattr(getattr(vae, "config", None), "force_upcast", False))
        )
    except Exception:  # noqa: BLE001
        return True


def _stream_unet_instead_of_model_offload(
    pipe: Any,
    placement: str,
    logger: Any = None,
) -> bool:
    """Stream a UNet too large for whole-module offload (which OOMs on step one) leaf by leaf."""
    if _env_off(UNET_STREAM_ENV):
        return False
    try:
        import torch

        unet = getattr(pipe, "unet", None)
        if not isinstance(unet, torch.nn.Module) or getattr(pipe, "transformer", None) is not None:
            return False
        onload = torch.device(placement)
        if onload.type != "cuda" or not torch.cuda.is_available():
            return False
        free, total = (int(x) for x in torch.cuda.mem_get_info(onload))
        free_mib = max(0, free - user_budget_reserve_bytes(onload, total)) >> 20

        def _mib(m: Any) -> int:
            if not isinstance(m, torch.nn.Module):
                return 0
            ts = {id(t): t for t in list(m.parameters()) + list(m.buffers())}
            return sum(t.numel() * t.element_size() for t in ts.values()) >> 20

        unet_mib = _mib(unet)
        vae = getattr(pipe, "vae", None)
        fp32_decode = vae is not None and _vae_decodes_in_fp32(vae)
        lend = unet_stream_lends_decode()
        room = unet_stream_room_mib(
            free_mib, unet_mib, _mib(vae), fp32_decode = fp32_decode, lend = lend
        )
        if room is None:
            return False
    except Exception:  # noqa: BLE001
        return False
    _set_group_offload_failure(pipe, None)
    applied = _apply_group_offload(
        pipe,
        placement,
        logger,
        stream_text_encoders = True,
        resident_transformer_mib = room or None,
        denoiser = "unet",
    )
    if applied:
        try:
            # deferred speed profile would rebuild weights outside the leaf hooks; read by _engage_deferred_speed
            pipe._unsloth_unet_streamed = True
        except Exception:  # noqa: BLE001
            pass
        try:
            # the leaves were sized from the denoise peak: the decode borrows its shortfall (release_for_decode)
            setattr(
                pipe, DECODE_LEND_ATTR, unet_decode_lend(fp32_decode) if lend and room else None
            )
        except Exception:  # noqa: BLE001
            pass
    if logger is not None:
        logger.info(
            "diffusion.memory: UNet (%d MiB) does not fit %d MiB free for whole-module offload; %s",
            unet_mib,
            free_mib,
            f"streaming it leaf by leaf, {room} MiB kept resident"
            if applied
            else "streaming failed, whole-module offload",
        )
    return applied


_GROUP_OFFLOAD_FAILURE_ATTR = "_unsloth_group_offload_failure"


class _GroupOffloadFailure(Exception):
    """Type and message of a failed group offload setup. The live exception is not kept: its traceback holds the
    failed frames, whose tensors would stay allocated through the very retry that needs the room."""

    def __init__(self, exc: BaseException) -> None:
        super().__init__(f"{type(exc).__name__}: {exc}")
        self.type_name = type(exc).__name__
        self.oom = _is_oom(exc)


def _set_group_offload_failure(pipe: Any, exc: Optional[BaseException]) -> None:
    """What made ``_apply_group_offload`` return False (it absorbs the exception so the caller can fall back)."""
    if exc is not None and not isinstance(exc, _GroupOffloadFailure):
        exc = _GroupOffloadFailure(exc)
    try:
        setattr(pipe, _GROUP_OFFLOAD_FAILURE_ATTR, exc)
    except Exception:  # noqa: BLE001
        pass


def _is_oom(exc: BaseException) -> bool:
    if isinstance(exc, _GroupOffloadFailure):
        return exc.oom
    from .diffusion_batched import is_oom_error
    return is_oom_error(exc)


def applied_plan(pipe: Any, plan: Any) -> Any:
    """The plan ``apply_memory_plan`` actually placed: ``plan``, or the lower-residency re-plan a transient setup OOM
    forced (callers gate graphs, fused GEMMs and the encode release on residency)."""
    return getattr(pipe, "_unsloth_applied_plan", None) or plan


SETUP_OOM_ROCM_HOST_GUARD_ENV = "UNSLOTH_DIFFUSION_ROCM_SETUP_OOM_HOST_GUARD"
_SETUP_OOM_HOST_REFUSAL = (
    "group offload setup ran out of GPU memory, and moving the {card} MiB of weights already on the GPU back to host "
    "RAM would leave {left} MiB of the {avail} MiB available (under the {reserve} MiB reserve): on ROCm that copy "
    "swaps for tens of minutes (RX 7900 XTX, 15 GB host, Krea-2-Turbo). Refusing the load instead. A smaller "
    "transformer quant (int8, a GGUF) or more free host RAM avoids it; {env}=0 retries anyway"
)
_WHOLE_FALLBACK_PAGEABLE_REFUSAL = (
    "group offload could not be set up, and the whole-module fallback would upload the {dit} MiB denoiser from "
    "pageable memory: {avail} MiB of host RAM cannot also hold pinned copies of it and the {te} MiB text encoder "
    "({reserve} MiB reserve), which on ROCm hung every denoise step (RX 9060 XT, 15 GB host). Refusing the load "
    "instead. {env}=0 allows the fallback"
)


def _setup_oom_retry_modules(pipe: Any) -> list:
    import torch
    return [
        (str(name), comp)
        for name, comp in (getattr(pipe, "components", {}) or {}).items()
        if isinstance(comp, torch.nn.Module)
        and (
            str(name) in ("transformer", "transformer_2", "unconditional_transformer")
            or str(name).startswith("text_encoder")
        )
    ]


def _leaf_nbytes(
    tensor: Any,
    counts: Callable[[Any], bool],
    depth: int = 0,
) -> int:
    # torchao wrappers can report the card while their inner tensors already sit on the host (see ``_placed_on``)
    flatten = getattr(type(tensor), "__tensor_flatten__", None)
    if flatten is not None and depth < 4:
        try:
            names, _ctx = tensor.__tensor_flatten__()
            inner = [getattr(tensor, name, None) for name in names]
            if inner and all(t is not None for t in inner):
                return sum(_leaf_nbytes(t, counts, depth + 1) for t in inner)
        except Exception:  # noqa: BLE001
            pass
    try:
        if not counts(tensor):
            return 0
    except Exception:  # noqa: BLE001
        pass
    return sum(_storage_nbytes(tensor))


def _modules_mib(modules: list, counts: Callable[[Any], bool]) -> int:
    seen: set[int] = set()
    nbytes = 0
    for _name, module in modules:
        for tensor in (*module.parameters(), *module.buffers()):
            if id(tensor) in seen:
                continue
            seen.add(id(tensor))
            nbytes += _leaf_nbytes(tensor, counts)
    return -(-nbytes // (1024 * 1024))


def _off_host_mib(modules: list) -> int:
    """MiB of the modules' weights and buffers not on the CPU (what returning them to the host allocates anew)."""
    return _modules_mib(modules, lambda t: t.device.type != "cpu")


def _unpinned_mib(modules: list) -> int:
    # the whole-module pin pass skips tensors a partial group offload setup already pinned
    return _modules_mib(modules, lambda t: not (t.device.type == "cpu" and t.is_pinned()))


def _rocm_setup_oom_host_refusal(pipe: Any, modules: Optional[list] = None) -> Optional[str]:
    """ROCm only: why the setup-OOM retry must not copy the card's weights back to host RAM, else None."""
    if _env_off(SETUP_OOM_ROCM_HOST_GUARD_ENV):
        return None
    try:
        import torch
        if not is_rocm_torch(torch):
            return None
        card = _off_host_mib(_setup_oom_retry_modules(pipe) if modules is None else modules)
    except Exception:  # noqa: BLE001
        return None
    if card <= 0:
        return None
    available, total = _available_system_memory_mib(), _host_ram_capacity_mib()
    if available is None or total is None:
        return None
    reserve = max(_PIN_RESERVE_MIN_BYTES >> 20, int(int(total) * _PIN_RESERVE_FRACTION))
    left = int(available) - card
    if left >= reserve:
        return None
    return _SETUP_OOM_HOST_REFUSAL.format(
        card = card,
        left = left,
        avail = int(available),
        reserve = reserve,
        env = SETUP_OOM_ROCM_HOST_GUARD_ENV,
    )


def _rocm_whole_fallback_refusal(pipe: Any) -> Optional[str]:
    switch = (os.environ.get(WHOLE_MODULE_OFFLOAD_ENV) or "auto").strip().lower()
    if switch in ("1", "on", "true", "yes", "always"):
        return None
    try:
        modules = _setup_oom_retry_modules(pipe)
        dit = _unpinned_mib([m for m in modules if not m[0].startswith("text_encoder")])
        te = _unpinned_mib([m for m in modules if m[0].startswith("text_encoder")])
    except Exception:  # noqa: BLE001
        return None
    if dit <= 0:
        return None
    pageable = _rocm_whole_upload_pageable(dit, te)
    if pageable is None:
        return None
    return _WHOLE_FALLBACK_PAGEABLE_REFUSAL.format(env = WHOLE_MODULE_ROCM_PAGEABLE_ENV, **pageable)


def _retry_group_offload_lower(
    pipe: Any, plan: MemoryPlan, placement: str, logger: Any, exc: BaseException
) -> Optional[MemoryPlan]:
    """One retry after an OOM while setting up group offload (another process can move VRAM between the plan's
    snapshot and placement): return every denoiser and text encoder to the host, empty the cache, and stream the
    denoisers and encoders with nothing kept resident. Returns the re-plan, or None (the caller refuses as before)."""
    modules = _setup_oom_retry_modules(pipe)
    refusal = _rocm_setup_oom_host_refusal(pipe, modules)
    if refusal is not None:
        if logger is not None:
            logger.warning("diffusion.memory: %s", refusal)
        raise RuntimeError(refusal)
    try:
        import gc

        import torch

        for _name, comp in modules:
            _return_module_tensors(comp, torch.device("cpu"))
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if logger is not None:
            logger.warning(
                "diffusion.memory: group offload setup hit OOM (%s); emptied the cache and re-planning once with "
                "the transformer and text encoders streamed",
                str(exc).splitlines()[0][:200] if str(exc) else type(exc).__name__,
            )
    except Exception as retry_exc:  # noqa: BLE001 - the caller's refusal stands
        if logger is not None:
            logger.warning(
                "diffusion.memory: lower-residency group offload retry failed (%s)", retry_exc
            )
        return None
    # outside the catch: a raise here left hooks on part of the pipe, which the caller's whole-module fallback rejects
    if not _apply_group_offload(pipe, placement, logger, stream_text_encoders = True):
        return None
    estimates = dict(plan.estimates or {})
    estimates.update(resident_transformer_mib = 0, resident_text_encoder_mib = 0, setup_oom_retry = True)
    return replace(
        plan,
        stream_text_encoders = True,
        stream_transformer = True,
        resident_transformer_mib = None,
        resident_text_encoder_mib = None,
        estimates = estimates,
        reasons = tuple(plan.reasons)
        + (
            "group offload setup hit OOM; re-planned once with the transformer and text encoders streamed",
        ),
    )


def _enable_vae_saver(pipe: Any, pipe_method: str, vae_method: str, logger: Any) -> bool:
    """Returns whether it engaged: pipe_method on pipe, then vae_method on pipe.vae (Z-Image)."""
    for owner, method in ((pipe, pipe_method), (getattr(pipe, "vae", None), vae_method)):
        fn = getattr(owner, method, None)
        if not callable(fn):
            continue
        try:
            fn()
            return True
        except Exception as exc:  # noqa: BLE001 - a VAE saver is an optimisation, never fatal
            if logger is not None:
                logger.warning("diffusion.memory: %s() failed: %s", method, exc)
    return False


def _install_qwen3vl_text_prefetch(module: Any) -> None:
    """Text calls skip the vision merger, so RoPE (buffers only) needs its prefetch routed explicitly."""
    model = getattr(module, "model", module)
    if (
        type(model).__name__ != "Qwen3VLModel"
        or getattr(model, "_unsloth_text_prefetch", False)
        or _env_off("UNSLOTH_QWEN3VL_TEXT_PREFETCH")
    ):
        return

    def hook(sub):
        get_hook = getattr(getattr(sub, "_diffusers_hook", None), "get_hook", None)
        return get_hook("group_offloading") if callable(get_hook) else None

    def vision_group(current):
        patch = getattr(getattr(current, "visual", None), "patch_embed", None)
        return getattr(hook(getattr(patch, "proj", None)), "group", None)

    if getattr(vision_group(model), "stream", None) is None:
        return

    changed = None

    def route(current, args, kwargs):
        nonlocal changed
        if len(args) > 1 or any(
            kwargs.get(k) is not None
            for k in ("pixel_values", "pixel_values_videos", "inputs_embeds")
        ):
            return
        vision = vision_group(current)
        language = current.language_model
        # H3 removes the embedding hook when it gathers rows on the host. The root prefetches instead.
        embed = hook(language.embed_tokens)
        previous = embed or hook(current)
        if vision is None or getattr(previous, "next_group", None) is not vision:
            return
        rotary = getattr(hook(language.rotary_emb), "group", None)
        if (
            getattr(rotary, "onload_self", True)
            or getattr(rotary, "stream", None) is None
            or rotary.stream is not getattr(vision, "stream", None)
            or (embed is not None and rotary.stream is not getattr(embed.group, "stream", None))
        ):
            return
        changed = previous, vision, rotary
        previous.next_group = rotary

    def restore(_module, _args, _output):
        nonlocal changed
        if changed is not None:
            previous, vision, rotary = changed
            changed = None
            if previous.next_group is rotary:
                previous.next_group = vision

    model.register_forward_hook(restore, always_call = True)
    model.register_forward_pre_hook(route, with_kwargs = True)
    model._unsloth_text_prefetch = True


# Smaller tables (CLIP, 75 MiB: its textual inversion extends the table in place) stream as before.
TOKEN_TABLE_HOST_MIN_MIB = 256


def _keep_token_table_on_host(module: Any, logger: Any = None) -> bool:
    """Take a streamed text encoder's token table out of its offload groups: the prompt's rows are gathered in RAM and
    only they go to the card, so the table's share of the resident room (or of the per-encode upload) goes to decoder
    layers. The rows are the same bytes. Run right after ``apply_group_offloading``, before the groups are pinned.
    ``UNSLOTH_DIFFUSION_TE_EMBED_HOST=0`` streams the table like every other leaf. Never raises."""
    try:
        from .diffusion_te_embed_host import enabled
        from .video_minimax_h3_te import keep_h3_embedding_on_host

        if not enabled():
            return False
        emb = module.get_input_embeddings()
        weight = emb.weight
        users = [m for m in module.modules() if m._parameters.get("weight") is weight]
        if weight.numel() * weight.element_size() < TOKEN_TABLE_HOST_MIN_MIB << 20:
            return False
        if users != [emb]:
            return False  # tied to an lm_head, which still needs it on the card
        weight.requires_grad_(False)
        if not keep_h3_embedding_on_host(module):
            return False
        if logger is not None:
            logger.info(
                "diffusion.memory: %s keeps its token table (%d MiB) in RAM; only the prompt's rows go to the card",
                type(module).__name__,
                (weight.numel() * weight.element_size()) >> 20,
            )
        return True
    except Exception:  # noqa: BLE001 - the table streams like every other leaf
        return False


def _pin_vision_embedding_device(module: Any) -> int:
    import types

    _install_qwen3vl_text_prefetch(module)

    walk = getattr(module, "modules", None)
    if not callable(walk):
        return 0
    patched = 0
    for sub in walk():
        original = getattr(sub, "fast_pos_embed_interpolate", None)
        if not callable(original) or getattr(original, "_unsloth_device_pinned", False):
            continue

        def _on_grid_device(
            self: Any,
            grid_thw: Any,
            *,
            _original: Any = original,
        ) -> Any:
            out = _original(grid_thw)
            device = getattr(grid_thw, "device", None)
            return out.to(device) if device is not None and out.device != device else out

        _on_grid_device._unsloth_device_pinned = True  # type: ignore[attr-defined]
        sub.fast_pos_embed_interpolate = types.MethodType(_on_grid_device, sub)
        patched += 1
    return patched


# ``0`` never pins the streamed-encoder tiers, ``1`` always does.
GROUP_OFFLOAD_PIN_ENV = "UNSLOTH_DIFFUSION_GROUP_OFFLOAD_PIN"
_PIN_RESERVE_MIN_MIB = _PIN_RESERVE_MIN_BYTES >> 20


def _module_host_mib(module: Any) -> int:
    """Pinned host MiB for ``module``; per tensor rounded to a power of two like torch's pinned allocator."""
    try:
        seen: set[int] = set()
        total = 0
        tensors = list(module.parameters(recurse = True)) + list(module.buffers(recurse = True))
        for tensor in tensors:
            if id(tensor) in seen:
                continue
            seen.add(id(tensor))
            for nbytes in _storage_nbytes(tensor):
                if nbytes > 0:
                    total += 1 << (nbytes - 1).bit_length()
        return total // (1024 * 1024)
    except Exception:  # noqa: BLE001 - an unsizeable module is priced as nothing to pin
        return 0


_HOST_PAGE = 4096


def _page_bytes(nbytes: int) -> int:
    return -(-int(nbytes) // _HOST_PAGE) * _HOST_PAGE


def _module_registered_mib(module: Any) -> int:
    """Pinned host MiB of ``module`` in registered host memory (``registered_host_copy``): each tensor page-rounded."""
    try:
        total = sum(
            _page_bytes(nbytes)
            for tensor in _unique_tensors(module)
            for nbytes in _storage_nbytes(tensor)
            if nbytes > 0
        )
        return -(-total // (1024 * 1024))
    except Exception:  # noqa: BLE001 - priced as the per-tensor pin
        return _module_host_mib(module)


def _module_offload_registered_mib(module: Any) -> int:
    """MiB, page-rounded, counted once per owning submodule: a tied head's table pins twice."""
    try:
        total = 0
        for sub in module.modules():
            seen: set[int] = set()
            for tensor in list(sub.parameters(recurse = False)) + list(sub.buffers(recurse = False)):
                if id(tensor) in seen:
                    continue
                seen.add(id(tensor))
                total += sum(
                    _page_bytes(nbytes) for nbytes in _storage_nbytes(tensor) if nbytes > 0
                )
        return -(-total // (1024 * 1024))
    except Exception:  # noqa: BLE001 - priced as the per-tensor pin
        return _module_host_mib(module)


def _unique_tensors(module: Any) -> list:
    seen: set[int] = set()
    out = []
    for tensor in list(module.parameters(recurse = True)) + list(module.buffers(recurse = True)):
        if id(tensor) not in seen:
            seen.add(id(tensor))
            out.append(tensor)
    return out


def _module_pin_mib(module: Any) -> int:
    """Pinned host MiB of an up-front pin of ``module``: slab packing when the arena is on, else per-tensor rounding."""
    from .diffusion_pinned_arena import arena_reserved_bytes, pin_arena_enabled

    if not pin_arena_enabled():
        return _module_host_mib(module)
    try:
        return -(-arena_reserved_bytes(_unique_tensors(module)) // (1024 * 1024))
    except Exception:  # noqa: BLE001 - priced as the per-tensor pin
        return _module_host_mib(module)


# Block-level offload groups only direct ModuleList children; split FLUX.3's ModuleDict of block stacks too ("0": off).
GROUP_OFFLOAD_DICT_BLOCKS_ENV = "UNSLOTH_DIFFUSION_GROUP_OFFLOAD_DICT_BLOCKS"
_DICT_BLOCK_CLASSES = frozenset({"Flux3Transformer2DModel"})


def _dict_block_modules(module: Any) -> list[str]:
    """Direct children of ``module`` that are ModuleDicts of block stacks."""
    if _env_off(GROUP_OFFLOAD_DICT_BLOCKS_ENV) or type(module).__name__ not in _DICT_BLOCK_CLASSES:
        return []
    try:
        import torch

        names = []
        for name, child in module.named_children():
            if (
                isinstance(child, torch.nn.ModuleDict)
                and len(child) > 0
                and all(
                    isinstance(v, (torch.nn.ModuleList, torch.nn.Sequential))
                    for v in child.values()
                )
            ):
                names.append(name)
        return names
    except Exception:  # noqa: BLE001 - unreadable: the stock grouping
        return []


def _with_dict_block_modules(
    apply: Callable[..., Any], module: Any, kwargs: dict[str, Any]
) -> dict[str, Any]:
    if kwargs.get("offload_type", "block_level") != "block_level" or "block_modules" in kwargs:
        return kwargs
    names = _dict_block_modules(module)
    if not names:
        return kwargs
    try:
        import inspect
        if "block_modules" not in inspect.signature(apply).parameters:
            return kwargs
    except (TypeError, ValueError):
        return kwargs
    return {**kwargs, "block_modules": names}


def _apply_group_offloading_packed(
    apply: Callable[..., Any],
    module: Any,
    kwargs: dict[str, Any],
    logger: Any = None,
) -> Any:
    """``apply(module, **kwargs)`` with an up-front pin (stream, ``low_cpu_mem_usage=False``) packed into slabs.

    diffusers pins each tensor through torch's host allocator, which rounds it up to a power of two: a 23.8 GB bf16
    Flux DiT held 37.2 GB pinned. Slabs hold the same tensors in ~weight bytes; the H2D copies read the same pinned
    pages, so overlap is unchanged. Lazy (``low_cpu_mem_usage``) and unstreamed applies run as before."""
    from .diffusion_pinned_arena import packable_bytes, pinned_arena_for_group_offload

    if type(module).__name__ == "Flux3Transformer2DModel":
        # merged groups live outside the module tree: drop them before the hooks take the weights
        from .diffusion_flux_convrot_fused import retire_merged_linears
        retire_merged_linears(module, logger)
    kwargs = _with_dict_block_modules(apply, module, kwargs)
    pack = (
        bool(kwargs.get("use_stream"))
        and not kwargs.get("low_cpu_mem_usage", False)
        and host_pinning_allowed(kwargs.get("onload_device"))
    )
    expected = None
    if pack:
        try:
            expected = packable_bytes(_unique_tensors(module))
        except Exception:  # noqa: BLE001 - whole slabs, as without a size
            expected = None
    with pinned_arena_for_group_offload(
        enabled = None if pack else False, expected_bytes = expected
    ) as arena:
        out = apply(module, **kwargs)
    if arena is not None and arena.payload_bytes:
        try:
            module._unsloth_pin_arena_bytes = (arena.payload_bytes, arena.reserved_bytes)
        except Exception:  # noqa: BLE001 - only a diagnostic
            pass
        if logger is not None:
            logger.info(
                "diffusion.memory: %s pinned in %.2f GB of slabs (%.2f GB of weights)",
                type(module).__name__,
                arena.reserved_bytes / 1e9,
                arena.payload_bytes / 1e9,
            )
    return out


def _storage_nbytes(tensor: Any, depth: int = 0) -> list[int]:
    """Bytes per allocation; torchao subclasses report their logical bf16 size, so size the packed inner tensors."""
    flatten = getattr(type(tensor), "__tensor_flatten__", None)
    if flatten is not None and depth < 4:
        try:
            names, _ctx = tensor.__tensor_flatten__()
            inner = [getattr(tensor, name, None) for name in names]
            if inner and all(t is not None for t in inner):
                return [n for t in inner for n in _storage_nbytes(t, depth + 1)]
        except Exception:  # noqa: BLE001 - fall back to the logical size, which only over-counts
            pass
    return [int(tensor.numel()) * int(tensor.element_size())]


def _pin_reserve_mib(total_mib: int) -> int:
    return max(_PIN_RESERVE_MIN_MIB, int(total_mib * _PIN_RESERVE_FRACTION))


def _pin_budget_after_unload_mib(reclaimable_mib: int, **kwargs: Any) -> Optional[int]:
    """``_pin_budget_mib`` as it reads once the outgoing models gave ``reclaimable_mib`` back. Added to the free RAM,
    not to the budget: that is floored at 0 under the reserve and capped on WSL2."""
    credit = max(0, int(reclaimable_mib))
    return (
        _pin_budget_mib(**kwargs, reclaimable_mib = credit) if credit else _pin_budget_mib(**kwargs)
    )


def _pin_budget_mib(
    pageable: bool = False,
    reclaimable_mib: int = 0,
    commit_credit_mib: int = 0,
) -> Optional[int]:
    """Pinnable host MiB leaving ``max(4 GiB, 15%)`` of the cgroup-capped total free, or None if unreadable.
    ``pageable``: the same share for a copy that is not pinned (WSL2 bounds the pinned one further).
    ``commit_credit_mib``: Windows commit charge the pin gives back (``_mapped_commit_mib``)."""
    total = _host_ram_capacity_mib()
    available = _available_system_memory_mib()
    if total is None or available is None:
        return None
    available = _pin_available_mib(int(available)) + reclaimable_mib
    reserve = _pin_reserve_mib(int(total))
    if sys.platform == "win32":
        # page-locked pages are charged to the commit limit; physical availability alone does not see it (#13432)
        headroom = _windows_commit_headroom_mib()
        if headroom is None:
            return None
        available = min(available, int(headroom) + reclaimable_mib + commit_credit_mib)
    elif not pageable and _is_wsl2_nvidia() and not _WSL2_VIDEO_LOAD.is_set():
        reserve = max(reserve, int(int(total) * _WSL2_PIN_FREE_SHARE))
        locked = max(0, _locked_host_mib() - reclaimable_mib)
        share = int(int(total) * _WSL2_PIN_SHARE) - locked
        available = min(available, reserve + max(0, share))
    return max(0, available - reserve)


# 0 restores the stricter cgroup reading that counts mapped file pages on the active list as used.
PIN_CREDIT_MAPPED_ENV = "UNSLOTH_DIFFUSION_PIN_CREDIT_MAPPED"


def _pin_available_mib(available_mib: int) -> int:
    """Under a cgroup limit, the reading with clean mapped page cache credited (pins replace the checkpoint's mmap
    views), taken whole rather than added to ``available_mib``: the lists move between two samples."""
    if str(os.environ.get(PIN_CREDIT_MAPPED_ENV, "")).strip().lower() in (
        "0",
        "off",
        "false",
        "no",
    ):
        return available_mib
    limit = _cgroup_memory_limit_mib()
    if limit is None:
        # No enforcing limit: the caller's reading already is MemAvailable, which counts this page cache.
        return available_mib
    try:
        from utils import host_memory

        headroom = host_memory.credited_cgroup_headroom_mib()
        if headroom is None:
            return available_mib
        # Never above the limit the capacity reads (a looser ancestor level cannot lend more than that).
        headroom = min(int(headroom), int(limit))
        return int(host_memory.usable_mib(_system_memory_mib()[1], headroom))
    except Exception:  # noqa: BLE001 - the uncredited reading still stands
        return available_mib


def _remove_group_offload_hooks(module: Any) -> None:
    """Undo a group offloading apply that raised part way (best effort)."""
    try:
        from diffusers.hooks import group_offloading as go
        from diffusers.hooks.hooks import HookRegistry

        registry = HookRegistry.check_if_exists_or_initialize(module)
        for name in (
            "_GROUP_OFFLOADING",
            "_LAZY_PREFETCH_GROUP_OFFLOADING",
            "_LAYER_EXECUTION_TRACKER",
        ):
            hook = getattr(go, name, None)
            if isinstance(hook, str):
                registry.remove_hook(hook, recurse = True)
    except Exception:  # noqa: BLE001 - the fallback reports its own failure
        pass
    with contextlib.suppress(Exception):
        from .video_minimax_h3_te import release_host_rows
        release_host_rows(module)


# "0" treats native Windows as capped again (streamed weights stay pageable, as WSL2).
WINDOWS_PIN_STREAMED_ENV = "UNSLOTH_WINDOWS_PIN_STREAMED"


# "0" treats WSL2 as capped again (streamed weights stay pageable).
WSL2_PIN_STREAMED_ENV = "UNSLOTH_WSL2_PIN_STREAMED"
# Windows page-locks about 44% of the PC's RAM at the lowest reported, and the VM can be configured up to all of it.
_WSL2_PIN_SHARE = 0.40
# Below about 35% available RAM, NumPy's large arrays get several times slower next to pinned pages (#25106).
_WSL2_PIN_FREE_SHARE = 0.35
_WSL2_PIN_REFUSED = threading.Event()
_WSL2_VIDEO_LOAD = threading.Event()


def wsl2_pins_for(video: bool) -> None:
    """Called when an image or video load starts. Video models keep WSL2's pageable streaming: their encoders fill the
    RAM after the denoiser pinned, which left 22% to 25% of a 62.6 GiB VM free (``_WSL2_PIN_FREE_SHARE``)."""
    (_WSL2_VIDEO_LOAD.set if video else _WSL2_VIDEO_LOAD.clear)()


def _is_wsl2() -> bool:
    if sys.platform == "win32":
        return False
    try:
        with open("/proc/version", "r", encoding = "utf-8") as f:
            return "microsoft" in f.read().lower()
    except Exception:  # noqa: BLE001 - not Linux, or unreadable: not WSL
        return False


def _is_wsl2_nvidia() -> bool:
    torch = sys.modules.get("torch")
    return _is_wsl2() and not (torch is not None and is_rocm_torch(torch))


def wsl2_pin_refused(exc: BaseException, logger: Any = None) -> bool:
    """Whether ``exc`` is WSL2 refusing to page-lock more RAM. The caller then keeps that weight pageable, and nothing
    more pins until the next load (``apply_memory_plan``). False anywhere else: the error is the caller's."""
    if not isinstance(exc, RuntimeError) or not _is_wsl2():
        return False
    if not _WSL2_PIN_REFUSED.is_set():
        import logging

        _WSL2_PIN_REFUSED.set()
        _host_empty_cache()  # torch keeps freed pinned blocks: give them back
        (logger or logging.getLogger(__name__)).warning(
            "diffusion.memory: WSL2 refused to pin more host RAM (%s); the remaining streamed weights stay pageable",
            str(
                exc
            ),  # a kept log record would hold the exception, its frames and their pinned tensors
        )
    return True


# Small staging buffers (block prefetch, uploads, previews) must still pin after the weights hit WSL2's limit.
_WSL2_PIN_HEADROOM_BYTES = 512 << 20


@contextlib.contextmanager
def wsl2_pin_headroom() -> Iterator[None]:
    """Hold some pinned memory while weights pin, and free it after: that much can still be pinned then. WSL2 only."""
    held = None
    if _is_wsl2() and not _pinned_memory_capped():
        import torch
        try:
            held = torch.empty(_WSL2_PIN_HEADROOM_BYTES, dtype = torch.uint8, pin_memory = True)
        except RuntimeError as exc:
            wsl2_pin_refused(exc)
    try:
        yield
    finally:
        if held is not None:
            del held
            _host_empty_cache()


def _pinned_memory_capped() -> bool:
    """Whether streamed weights must stay pageable. Native Windows CUDA pins them (31.5 GiB on an RTX 5090), and so does
    WSL2 (52.5 GiB of a 62.6 GiB VM on driver 616.56, never refused) until it refuses once (``wsl2_pin_refused``).
    ROCm on either stays capped (unmeasured)."""
    windows = sys.platform == "win32"
    if not windows and not _is_wsl2():
        return False
    torch = sys.modules.get("torch")
    return (
        _env_off(WINDOWS_PIN_STREAMED_ENV if windows else WSL2_PIN_STREAMED_ENV)
        or (not windows and (_WSL2_PIN_REFUSED.is_set() or _WSL2_VIDEO_LOAD.is_set()))
        or (torch is not None and is_rocm_torch(torch))
    )


def _streamed_pin_plan(
    transformer_mib: int,
    encoder_mib: int,
    logger: Any = None,
    device: Any = None,
    commit_credit_mib: int = 0,
) -> tuple[bool, bool]:
    """(pin transformer, pin encoders), transformer first. ``device``: the onload target the pins serve."""
    forced = str(os.environ.get(GROUP_OFFLOAD_PIN_ENV, "")).strip().lower()
    if forced in ("0", "off", "false", "no") or not host_pinning_allowed(device):
        return False, False
    if forced in ("1", "on", "true", "yes"):
        return True, True
    credit = {"commit_credit_mib": commit_credit_mib} if commit_credit_mib else {}
    budget = None if _pinned_memory_capped() else _pin_budget_mib(**credit)
    if budget is None or budget <= 0:
        pin_transformer = pin_encoders = False
    else:
        pin_transformer = transformer_mib <= budget
        pinned = transformer_mib if pin_transformer else 0
        pin_encoders = pinned + encoder_mib <= budget
    if logger is not None:
        try:
            logger.info(
                "diffusion.memory: streamed-encoder tier pins transformer=%s (%d MiB) encoders=%s (%d MiB) "
                "against %s MiB of pinnable host RAM",
                pin_transformer,
                transformer_mib,
                pin_encoders,
                encoder_mib,
                budget,
            )
        except Exception:  # noqa: BLE001
            pass
    return pin_transformer, pin_encoders


def install_group_offload_torchao_swap_retry() -> bool:
    """``swap_tensors`` refuses a weakref'd tensor; retry once after gc so uncollected compile garbage does not fail."""
    try:
        from diffusers.hooks import group_offloading as go
    except Exception:  # noqa: BLE001 - no group offload in this diffusers
        return False
    from . import diffusion_go_compat as go_compat

    # the name diffusers' own onload / offload calls: _swap_torchao_tensor, or _swap_wrapper_tensor after #15383
    name = go_compat.swap_name(go) or go_compat.LEGACY_SWAP
    original = getattr(go, name, None)
    if original is None or getattr(original, "_unsloth_swap_retry", False):
        return False

    @functools.wraps(original)
    def _swap_torchao_tensor(param: Any, source: Any) -> None:
        try:
            original(param, source)
        except RuntimeError as exc:
            if "weakref" not in str(exc):
                raise
            import gc

            gc.collect()
            original(param, source)

    _swap_torchao_tensor._unsloth_swap_retry = True
    setattr(go, name, _swap_torchao_tensor)
    return True


BACKGROUND_PIN_ENV = "UNSLOTH_DIFFUSION_BACKGROUND_PIN"
_BG_PIN_ATTR = "_unsloth_background_pin"
_PENDING_PINS_ATTR = "_unsloth_background_pins"
_BACKGROUND_PIN_REQUEST_ATTR = "_unsloth_background_pin_requested"


def request_background_pins(pipe: Any) -> None:
    """Ask the next group offload apply on ``pipe`` to pin off the load path (see _GroupPinner)."""
    try:
        setattr(pipe, _BACKGROUND_PIN_REQUEST_ATTR, True)
    except Exception:  # noqa: BLE001 - a pipe refusing attributes pins eagerly, as before
        pass


def _background_pin_enabled(device: Any = None) -> bool:
    return (os.environ.get(BACKGROUND_PIN_ENV) or "").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    ) and host_pinning_allowed(device)


# "0": image-load streamed encoders pin into slabs up front instead of on a background worker.
ENCODER_BACKGROUND_PIN_ENV = "UNSLOTH_DIFFUSION_ENCODER_BACKGROUND_PIN"
# "0": an encoder that does not fit the pin budget whole pins nothing instead of a fitting prefix.
PARTIAL_ENCODER_PIN_ENV = "UNSLOTH_DIFFUSION_PARTIAL_ENCODER_PIN"
_ENCODER_PIN_REQUEST_ATTR = "_unsloth_background_encoder_pin_requested"
_PARTIAL_PIN_MIN_MIB = 256
# "0": old behaviour (power-of-two pin price, no partial encoder prefix).
VIDEO_EXACT_PIN_PLAN_ENV = "UNSLOTH_VIDEO_EXACT_PIN_PLAN"
_CAST_WRITES_PENDING_ATTR = "_unsloth_cast_writes_pending"


def request_background_encoder_pins(pipe: Any) -> None:
    """Mark ``pipe`` so the next group offload defers its streamed encoder pins; denoisers still pin up front."""
    try:
        setattr(pipe, _ENCODER_PIN_REQUEST_ATTR, True)
    except Exception:  # noqa: BLE001 - a pipe refusing attributes pins eagerly, as before
        pass


def finish_encoder_pins_at_load(pipe: Any, logger: Any = None) -> float:
    """Wait for the encoder pins; left running into the first prompt they cost what they saved (FLUX.1 B200)."""
    if pipe is None:
        return 0.0
    start_background_pins(pipe)
    waited = finish_background_pins(pipe)
    if waited >= 0.5 and logger is not None:
        logger.info("diffusion.memory: the load waited %.1f s for the encoder pins", waited)
    return waited


# "0": an image load pins (and keeps) the host copy of every text-encoder offload group, resident ones too.
RESIDENT_HOST_DROP_ENV = "UNSLOTH_DIFFUSION_DROP_RESIDENT_HOST_COPY"
_HOST_DROPPED_ATTR = "_unsloth_host_dropped"
# "0": no idle-time pinned copy of a resident text encoder (a release copies it back from the card first, and the
# restore runs at the end of the oversized request, as before).
KEEP_RESIDENT_ENCODER_PINS_ENV = "UNSLOTH_DIFFUSION_KEEP_RESIDENT_ENCODER_PINS"
_PINNED_COPY_ATTR = "_unsloth_pinned_host_copy"
_BG_HOST_COPY_ATTR = "_unsloth_bg_host_copy"


_BG_HOST_COPY_PIECE_MIB = 64
_COPY_RETRY = object()


def _group_holds_pinned_copy(group: Any) -> bool:
    """Whether ``group`` keeps a pinned host copy of every weight (built on idle time, or the load's own pin)."""
    if getattr(group, _HOST_DROPPED_ATTR, None):
        return False
    if getattr(group, _PINNED_COPY_ATTR, False):
        return True
    try:
        import torch

        cpu = getattr(group, "cpu_param_dict", None)
        if not isinstance(cpu, dict):
            return False
        # a group with no weights of its own (a leaf-level remainder) has nothing to copy
        pinned = all(type(src) is torch.Tensor and src.is_pinned() for src in cpu.values())
    except Exception:  # noqa: BLE001 - unknown: not cheap
        return False
    if pinned:
        setattr(group, _PINNED_COPY_ATTR, True)
    return pinned


def _registered_on(device: Any, nbytes: int) -> Optional[Any]:
    """Register the slab with ``device`` current: its finalizer syncs that card, not the thread's current one."""
    index = getattr(device, "index", None)
    if index is None:
        return registered_pinned_empty(nbytes)
    import torch

    with torch.cuda.device(index):
        return registered_pinned_empty(nbytes)


class _BackgroundHostCopy:
    """Pinned host copies of a resident text encoder's dropped groups, built on idle time and never in a render's way.
    The device-to-host copy runs on its own stream without the generation lock (the resident weights are read-only),
    in ``_BG_HOST_COPY_PIECE_MIB`` pieces; a request queued or running drops the group in flight (and its device
    refs), which restarts in the next quiet spell. A finished group's copy is installed under a non-blocking take of
    the lock, only if the group is still resident and still without a host copy (a release may have rebuilt it
    meanwhile). Each group starts only while the pin budget still holds it. Until a group has its copy, a release
    copies it back from the card."""

    def __init__(
        self, pipe: Any, modules: list, lock: Any, busy: Callable[[], bool], logger: Any
    ) -> None:
        import threading
        import weakref

        self.pipe = weakref.ref(pipe)
        self.modules = modules
        self.lock = lock
        self.busy = busy
        self.logger = logger
        self.stop = threading.Event()
        self.copied = 0
        self.paused = 0
        self.stage = "start"
        # quiet confirmed and not interrupted since: the next group starts at once, not after another quiet spell
        self.quiet_ok = False
        self.stream: Any = None
        self.arena: Any = None  # Windows: slabs the groups' copies pack into
        self.cuda_index: Optional[int] = None
        try:
            import torch
            if torch.cuda.is_available():
                self.cuda_index = torch.cuda.current_device()
        except Exception:  # noqa: BLE001
            self.cuda_index = None
        self.thread = threading.Thread(target = self._run, name = "unsloth-te-host-copy", daemon = True)

    def _next_group(self) -> Optional[Any]:
        for module in self.modules:
            for group in _offload_groups(module) or []:
                if getattr(group, "_unsloth_resident", False) and getattr(
                    group, _HOST_DROPPED_ATTR, None
                ):
                    return group
        return None

    def _next_chunk(self) -> list:
        group = self._next_group()
        return [] if group is None else [group]

    def _stopped(self, why: str) -> None:
        if self.logger is not None:
            self.logger.info(
                "diffusion.memory: idle-time pinned copy of the resident text encoder stopped at %.1f GiB: %s",
                self.copied / 2**30,
                why,
            )

    def _quiet(self) -> bool:
        quiet = not (self.stop.is_set() or self.busy() or self.lock.locked())
        if not quiet:
            self.quiet_ok = False
        return quiet

    def _wait_quiet(self) -> bool:
        """Block until a quiet spell of ``_BG_RESTORE_QUIET_S``; False when stopped or the pipeline is gone."""
        import time

        self.stage = "wait_quiet"
        if self.quiet_ok and self._quiet():
            return True

        quiet_since: Optional[float] = None
        while not self.stop.is_set() and self.pipe() is not None:
            if not self._quiet():
                quiet_since = None
                time.sleep(_BG_RESTORE_POLL_S)
                continue
            now = time.monotonic()
            if quiet_since is None:
                quiet_since = now
            if now - quiet_since >= _BG_RESTORE_QUIET_S:
                self.quiet_ok = True
                return True
            time.sleep(_BG_RESTORE_POLL_S)
        return False

    def _copy_group(self, group: Any) -> bool:
        """Copy ``group`` (tied partners included) to one pinned slab and install it; False to stop the job."""
        members = [group, *(getattr(group, "_unsloth_tied_groups", None) or [])]
        members = [m for m in members if getattr(m, _HOST_DROPPED_ATTR, None)]
        if not members or not getattr(group, "_unsloth_resident", False):
            # a release streamed it (and rebuilt its copy) since it was picked: next group
            return True
        keys: dict = {}
        for member in members:
            for t in getattr(member, _HOST_DROPPED_ATTR, None) or ():
                keys.setdefault(id(t), t)
        # Sizes only: device tensors are read after registration, so a request arriving meanwhile can free them.
        sizes, devices = self._device_sizes(keys)
        if not sizes or any(dev.type != "cuda" for dev in devices):
            self._stopped("a group has no device weights to copy")
            return False
        device = devices[0]
        offsets: dict = {}
        total = 0
        for key, nbytes in sizes.items():
            offsets[key] = total
            total += -(-nbytes // _REBUILD_ALIGN) * _REBUILD_ALIGN
        slabs = _encoder_slab_pins()
        need = max(total, self._slabs().growth(total)) if slabs else total
        budget = None if _pinned_memory_capped() else _pin_budget_mib()
        if budget is None or (need >> 20) > budget or not host_pinning_allowed(device):
            if self.logger is not None:
                self.logger.info(
                    "diffusion.memory: idle-time pinned copy of the resident text encoder stopped at %.1f GiB "
                    "(pin budget %s MiB)",
                    self.copied / 2**30,
                    budget,
                )
            return False
        self.stage = f"register {total >> 20} MiB"
        slab = _registered_on(device, total)
        shared = slab is None and slabs
        if shared:
            slab = self._arena_room(total)
        if slab is None:
            self._stopped(
                f"no registered pin for {total >> 20} MiB"
            )  # releases keep copying back from the card
            return False
        box = [slab]
        del slab
        hosts = None
        installed = False
        try:
            if not getattr(group, "_unsloth_resident", False) or any(
                not getattr(m, _HOST_DROPPED_ATTR, None) for m in members
            ):
                return True
            lives = {key: (t.data if hasattr(t, "data") else t) for key, t in keys.items()}
            if any(
                getattr(getattr(live, "device", None), "type", None) != "cuda"
                or int(live.nbytes) != sizes[key]
                for key, live in lives.items()
            ):
                self._stopped("a group has no device weights to copy")
                return False
            self.stage = "copy"
            hosts = self._copy_into(lives, offsets, box[0])
            if hosts is _COPY_RETRY:
                return True
            # drop the device views before waiting on the lock, so a release can free their memory
            nbytes = sum(sizes.values())
            del lives
            self.stage = "install"
            while True:
                if self.stop.is_set() or self.pipe() is None:
                    return False
                if self.lock.acquire(blocking = False):
                    break
                if not self._wait_quiet():
                    return False
            try:
                if not getattr(group, "_unsloth_resident", False):
                    return True
                for member in members:
                    if not getattr(member, _HOST_DROPPED_ATTR, None):
                        continue
                    cpu = member.cpu_param_dict
                    for t in getattr(member, _HOST_DROPPED_ATTR, None) or ():
                        cpu[t] = hosts[id(t)]
                    setattr(member, _HOST_DROPPED_ATTR, None)
                    setattr(member, _PINNED_COPY_ATTR, True)
                installed = True
                self.copied += nbytes
            finally:
                self.lock.release()
            return True
        finally:
            lives = hosts = None
            if installed:
                box.clear()  # the installed views keep the slab alive: no finalizer runs here
            elif shared:
                self.arena.give_back(box.pop())
            else:
                self._drop_outside_capture(box)

    def _slabs(self) -> Any:
        """The slabs all groups share (one each would round up to a power of two)."""
        from .diffusion_pinned_arena import EXACT_SLAB_BYTES, PinnedArena

        if self.arena is None:
            self.arena = PinnedArena(slab_bytes = EXACT_SLAB_BYTES)
        return self.arena

    def _close_slabs(self) -> None:
        """Let the slabs go; room no copy took returns to the system, not to torch's cache of locked blocks."""
        arena, self.arena = self.arena, None
        unused = arena is not None and arena.has_returned_room
        del arena
        if unused:
            from .diffusion_cuda_graph import release_when_capture_idle
            release_when_capture_idle(release_pinned_host_memory)

    def _unmap_checkpoints(self) -> None:
        """Windows: free the checkpoints the load left mapped, before their encoder is pinned a second time."""
        for module in self.modules:
            if self.stop.is_set() or not (own := own_copies_of_mapped_leftovers(module)):
                continue
            while not self.lock.acquire(blocking = False):
                if not self._wait_quiet():
                    return
            try:
                for tensor, copy in own:
                    tensor.data = copy
            finally:
                self.lock.release()

    def _arena_room(self, total: int) -> Optional[Any]:
        """``total`` pinned bytes of the slabs; None when stopped or refused."""
        import time

        from .diffusion_cuda_graph import hold_off_capture

        while not self.stop.is_set():
            with hold_off_capture() as clear:
                if clear:
                    try:
                        return self._slabs().empty(total)
                    except Exception:  # noqa: BLE001 - pin refused
                        return None
            self.stage = "capture held (slab)"
            time.sleep(_BG_RESTORE_POLL_S)
        return None

    @staticmethod
    def _device_sizes(keys: dict) -> tuple:
        sizes: dict = {}
        devices: list = []
        for key, t in keys.items():
            live = t.data if hasattr(t, "data") else t
            sizes[key] = int(live.nbytes)
            if live.device not in devices:
                devices.append(live.device)
        return sizes, devices

    def _drop_outside_capture(self, box: list) -> None:
        """Drop the slab's last ref under a capture hold: its finalizer's device sync breaks a recording."""
        import time

        from .diffusion_cuda_graph import hold_off_capture

        while box:
            with hold_off_capture() as clear:
                if clear:
                    box.clear()
                    return
            self.stage = "capture held (slab drop)"
            time.sleep(_BG_RESTORE_POLL_S)

    def _copy_into(self, lives: dict, offsets: dict, slab: Any) -> Optional[dict]:
        """Device-to-host copies into ``slab`` on a side stream, in pieces; the host views by tensor key, or
        ``_COPY_RETRY`` when a request arrived (the group restarts in the next quiet spell)."""
        import time

        import torch

        from .diffusion_cuda_graph import hold_off_capture

        device = next(iter(lives.values())).device
        if self.stream is None:
            self.stream = torch.cuda.Stream(device = device)
        stream = self.stream
        piece = _BG_HOST_COPY_PIECE_MIB << 20
        hosts: dict = {}
        with torch.no_grad():
            for key, live in lives.items():
                off = offsets[key]
                nbytes = int(live.nbytes)
                host = slab[off : off + nbytes].view(live.dtype).view(live.shape)
                flat = live.reshape(-1).view(torch.uint8) if live.is_contiguous() else None
                dst = slab[off : off + nbytes]
                start = 0
                while start < nbytes:
                    if not self._quiet():
                        self.paused += 1
                        # drop this group's device refs: a release during the request must free its memory
                        return _COPY_RETRY
                    self.stage = "copy piece"
                    with hold_off_capture() as clear:
                        if clear:
                            stream.wait_stream(torch.cuda.current_stream(device))
                            with torch.cuda.stream(stream):
                                if flat is None:
                                    host.copy_(live, non_blocking = True)
                                    start = nbytes
                                else:
                                    end = min(nbytes, start + piece)
                                    dst[start:end].copy_(flat[start:end], non_blocking = True)
                                    start = end
                            # Sync before the hold ends: a copy in flight beside a recording broke capture (sm120 Windows).
                            stream.synchronize()
                    if not clear:
                        self.stage = "capture held"
                        time.sleep(_BG_RESTORE_POLL_S)
                hosts[key] = host
        return hosts

    def _run(self) -> None:
        try:
            if self.cuda_index is not None:
                import torch
                torch.cuda.set_device(self.cuda_index)
            if _encoder_slab_pins() and self._wait_quiet():
                self._unmap_checkpoints()
            while not self.stop.is_set() and self.pipe() is not None:
                group = self._next_group()
                if group is None:
                    break
                if not self._wait_quiet():
                    break
                if not self._copy_group(group):
                    self.stop.set()
                    break
            if not self.stop.is_set() and self.logger is not None and self.copied:
                self.logger.info(
                    "diffusion.memory: pinned a %.1f GiB host copy of the resident text encoder on idle time "
                    "(paused %d time(s) for a request)",
                    self.copied / 2**30,
                    self.paused,
                )
        except Exception as exc:  # noqa: BLE001 - releases keep copying back from the card
            if self.logger is not None:
                self.logger.warning("diffusion.memory: idle-time host copy stopped: %s", exc)
        finally:
            self._close_slabs()


def cheap_encoder_release_mib(pipe: Any) -> int:
    """MiB of resident text-encoder groups an oversized request can free without any copy (every one holds its pinned
    host copy), else 0. Freeing all of them gives the request the free memory a streamed encoder leaves."""
    if not keep_resident_encoder_pins_enabled():
        return 0
    total = 0
    try:
        for name, module in (getattr(pipe, "components", {}) or {}).items():
            if not str(name).startswith("text_encoder") or not getattr(
                module, "_unsloth_resident_room", None
            ):
                continue
            for group in _offload_groups(module) or []:
                if not getattr(group, "_unsloth_resident", False):
                    continue
                if not _group_holds_pinned_copy(group):
                    return 0
                total += int(getattr(group, "_unsloth_resident_bytes", 0) or 0)
    except Exception:  # noqa: BLE001 - unknown: release only what the request needs
        return 0
    return total >> 20


def start_host_copy_build(
    pipe: Any,
    *,
    lock: Any,
    busy: Callable[[], bool],
    logger: Any = None,
) -> bool:
    """Start (once per load) the idle-time pinned copy of resident text-encoder groups the load dropped; True if started."""
    if (
        not keep_resident_encoder_pins_enabled()
        or getattr(pipe, _BG_HOST_COPY_ATTR, None) is not None
    ):
        return False
    try:
        modules = [
            m
            for name, m in (getattr(pipe, "components", {}) or {}).items()
            if str(name).startswith("text_encoder") and getattr(m, "_unsloth_idle_host_copy", False)
        ]
        if not modules:
            return False
        job = _BackgroundHostCopy(pipe, modules, lock, busy, logger)
        if not job._next_chunk():
            return False
        setattr(pipe, _BG_HOST_COPY_ATTR, job)
        job.thread.start()
        if logger is not None:
            logger.info(
                "diffusion.memory: building a pinned host copy of the resident text encoder on idle time "
                "(%.1f GiB to copy)",
                sum(
                    int(getattr(g, "_unsloth_resident_bytes", 0) or 0)
                    for m in modules
                    for g in (_offload_groups(m) or [])
                    if getattr(g, "_unsloth_resident", False)
                    and getattr(g, _HOST_DROPPED_ATTR, None)
                )
                / 2**30,
            )
    except Exception:  # noqa: BLE001
        return False
    return True


def drop_host_copy_build(pipe: Any, timeout: Optional[float] = None) -> None:
    job = getattr(pipe, _BG_HOST_COPY_ATTR, None)
    if job is None:
        return
    job.stop.set()
    job.modules = []
    try:
        setattr(pipe, _BG_HOST_COPY_ATTR, None)
    except Exception:  # noqa: BLE001
        pass
    if job.thread.is_alive():
        job.thread.join(timeout)


def encoder_placed_mib(pipe: Any) -> int:
    """MiB of text-encoder groups the placement made resident, streamed by a release now or not (each module's
    ``_unsloth_resident_room`` is the budget left when it was placed, so summing those over-counts)."""
    total = 0
    try:
        for name, module in (getattr(pipe, "components", {}) or {}).items():
            if str(name).startswith("text_encoder") and getattr(
                module, "_unsloth_resident_room", None
            ):
                for group in _offload_groups(module) or []:
                    total += int(getattr(group, "_unsloth_resident_bytes", 0) or 0)
    except Exception:  # noqa: BLE001
        return 0
    return total >> 20


def keep_resident_encoder_pins_enabled() -> bool:
    return not _env_off(KEEP_RESIDENT_ENCODER_PINS_ENV)


def restore_reads_pinned_copies(restore: Any) -> bool:
    """Whether every group ``restore`` re-pins is a text encoder group with a pinned host copy (cheap to re-pin later)."""
    try:
        parts = getattr(restore, "parts", None)
        if not parts or not getattr(restore, "encoders_only", False):
            return False
        for module, ids in parts:
            if not ids:
                continue
            for group in _offload_groups(module) or []:
                if id(group) in ids and not _group_holds_pinned_copy(group):
                    return False
        return True
    except Exception:  # noqa: BLE001 - unknown: restore now
        return False


def _resident_host_drop_enabled() -> bool:
    return not _env_off(RESIDENT_HOST_DROP_ENV)


def drop_resident_host_copies(
    groups: list,
    logger: Any = None,
    label: str = "",
) -> tuple[list, int]:
    """Free the pageable host copy of each resident group (its weights live on the card); returns ``(kept, bytes)``:
    the groups that still need a pin, and the bytes freed. A group whose eviction ever streams it again gets an exact
    copy back from the card first (``rebuild_dropped_host_copy``). Tied partners drop together or not at all."""
    import torch

    def droppable(group: Any) -> bool:
        if not getattr(group, "_unsloth_resident", False) or getattr(
            group, "offload_to_disk_path", None
        ):
            return False
        cpu = getattr(group, "cpu_param_dict", None)
        if not isinstance(cpu, dict) or not cpu:
            return False
        for t, src in cpu.items():
            if (
                type(src) is not torch.Tensor
                or src.device.type != "cpu"
                or src.is_pinned()
                # the weight itself must be on the card, not reading this host copy
                or getattr(t, "device", None) is None
                or t.device.type == "cpu"
            ):
                return False
        return True

    kept: list = []
    dropped: set = set()
    freed = 0
    for group in groups:
        if id(group) in dropped:
            continue
        closure = [group, *(getattr(group, "_unsloth_tied_groups", None) or [])]
        if not all(droppable(g) for g in closure):
            kept.append(group)
            continue
        seen: set = set()
        for member in closure:
            cpu = member.cpu_param_dict
            for src in cpu.values():
                key = (src.data_ptr(), src.nbytes)
                if key not in seen:
                    seen.add(key)
                    freed += int(src.nbytes)
            setattr(member, _HOST_DROPPED_ATTR, list(cpu.keys()))
            cpu.clear()
            dropped.add(id(member))
    if freed and logger is not None:
        try:
            logger.info(
                "diffusion.memory: %s keeps no host copy of its %d resident offload groups (%.1f GiB not pinned); "
                "an eviction copies them back from the card",
                label,
                len(dropped),
                freed / 2**30,
            )
        except Exception:  # noqa: BLE001
            pass
    return kept, freed


def rebuild_dropped_host_copy(group: Any) -> int:
    """Give ``group`` (and its tied partners) host copies of their device weights again; returns bytes copied."""
    return rebuild_dropped_host_copies([group])


_REBUILD_ALIGN = 512


def rebuild_dropped_host_copies(groups: Iterable[Any]) -> int:
    """Host copies of the device weights of every dropped group in ``groups`` (tied partners included), in one
    registered slab (Windows: allocator slabs) filled by device-to-host copies; returns bytes copied. Each tensor
    shared by tied partners is copied once. Without a slab (refused, or no CUDA) each gets its own pageable copy."""
    import torch

    members: list = []
    seen_groups: set = set()
    for group in groups:
        for member in [group, *(getattr(group, "_unsloth_tied_groups", None) or [])]:
            if id(member) not in seen_groups and getattr(member, _HOST_DROPPED_ATTR, None):
                seen_groups.add(id(member))
                members.append(member)
    if not members:
        return 0
    tensors: dict = {}
    for member in members:
        for t in getattr(member, _HOST_DROPPED_ATTR, None) or ():
            tensors.setdefault(id(t), t)
    lives = {key: (t.data if hasattr(t, "data") else t) for key, t in tensors.items()}
    offsets: dict = {}
    total = 0
    for key, live in lives.items():
        offsets[key] = total
        total += -(-int(live.nbytes) // _REBUILD_ALIGN) * _REBUILD_ALIGN
    device = next((live.device for live in lives.values() if live.device.type == "cuda"), None)
    slab = arena = None
    # Pin only if allowed and fits host RAM now; else pageable (release never waits on a pin).
    budget = None if device is None or _pinned_memory_capped() else _pin_budget_mib()
    if (
        device is not None
        and host_pinning_allowed(device)
        and budget is not None
        and (total >> 20) <= budget
    ):
        try:
            slab = registered_pinned_empty(total)
        except Exception:  # noqa: BLE001 - per-tensor pageable copies below
            slab = None
        if slab is None and _encoder_slab_pins():
            from .diffusion_pinned_arena import PinnedArena, slabs_reserved_bytes
            sizes = [int(live.nbytes) for live in lives.values()]
            if slabs_reserved_bytes(sizes) >> 20 <= budget:
                arena = PinnedArena(expected_bytes = sum(sizes))
    hosts: dict = {}
    all_pinned = True
    with torch.no_grad():
        if device is not None:
            torch.cuda.current_stream(device).synchronize()
        for key, live in lives.items():
            room = None
            if slab is not None:
                off = offsets[key]
                room = slab[off : off + int(live.nbytes)]
            elif arena is not None:
                try:
                    room = arena.empty(int(live.nbytes))
                except Exception:  # noqa: BLE001 - pin refused: pageable from here
                    arena = None
            if room is not None:
                host = room.view(live.dtype).view(live.shape)
                host.copy_(live, non_blocking = True)
            else:
                all_pinned = False
                host = live.detach().to("cpu", copy = True)
            hosts[key] = host
        if device is not None:
            torch.cuda.current_stream(device).synchronize()
    for member in members:
        cpu = member.cpu_param_dict
        for t in getattr(member, _HOST_DROPPED_ATTR, None) or ():
            cpu[t] = hosts[id(t)]
        setattr(member, _HOST_DROPPED_ATTR, None)
        setattr(member, _PINNED_COPY_ATTR, all_pinned)
    return sum(int(live.nbytes) for live in lives.values())


def _mapped_region(address: int) -> Optional[tuple[int, int]]:
    """Native Windows: (start of the file mapping ``address`` lies in, end of its region); None for ordinary memory."""
    import ctypes
    from ctypes import wintypes

    class _MEMORY_BASIC_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BaseAddress", ctypes.c_void_p),
            ("AllocationBase", ctypes.c_void_p),
            ("AllocationProtect", wintypes.DWORD),
            ("PartitionId", wintypes.WORD),
            ("RegionSize", ctypes.c_size_t),
            ("State", wintypes.DWORD),
            ("Protect", wintypes.DWORD),
            ("Type", wintypes.DWORD),
        ]

    info = _MEMORY_BASIC_INFORMATION()
    query = ctypes.WinDLL("kernel32", use_last_error = True).VirtualQuery
    query.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    query.restype = ctypes.c_size_t
    if not query(address, ctypes.byref(info), ctypes.sizeof(info)):
        return None
    if info.Type != 0x40000:  # MEM_MAPPED
        return None
    return int(info.AllocationBase), int(info.BaseAddress) + int(info.RegionSize)


def _mapped_file_base(address: int) -> Optional[int]:
    region = _mapped_region(address)
    return None if region is None else region[0]


def _mapped_commit_mib(modules: Iterable[Any]) -> int:
    """Windows: MiB of ``modules`` still mapped from their checkpoints. A mapping is charged to commit like a copy, and
    an up-front pin releases it file by file, so the pin does not need that commit twice."""
    if sys.platform != "win32":
        return 0
    try:
        return (
            sum(
                int(t.nbytes)
                for m in modules
                for t in _unique_tensors(m)
                if t.device.type == "cpu" and t.numel() and _mapped_file_base(t.data_ptr())
            )
            >> 20
        )
    except Exception:  # noqa: BLE001 - no credit: the stricter limit
        return 0


def _trim_mapping(base: int) -> None:
    """Take a mapping's pages out of the working set (VirtualUnlock of unlocked pages does that) without the GIL:
    unmapping 9 GB of them holds it for 0.7 s, which stops every request."""
    import ctypes

    unlock = ctypes.WinDLL("kernel32", use_last_error = True).VirtualUnlock
    unlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    at = base
    while (region := _mapped_region(at)) is not None and region[0] == base:
        unlock(at, region[1] - at)
        at = region[1]


def own_copies_of_mapped_leftovers(module: Any) -> list:
    """Windows: ``(tensor, own copy)`` of each host weight no offload group reads (a token table) that alone keeps its
    checkpoint mapped: all of it stays in the process's RAM and commit charge, and an Unload waits for the unmap."""
    if sys.platform != "win32":
        return []
    import torch

    def base(src: Any) -> Optional[int]:
        if type(src) is not torch.Tensor or src.device.type != "cpu" or not src.numel():
            return None
        return None if src.is_pinned() else _mapped_file_base(src.data_ptr())

    try:
        read: set = set()
        for group in _offload_groups(module) or []:
            for src in (getattr(group, "cpu_param_dict", None) or {}).values():
                if type(src) is not torch.Tensor:
                    return []  # a packed weight: its file is not looked up
                read.add(base(src))
        left, files = [], set()
        for tensor in _unique_tensors(module):
            at = base(tensor.data)
            if at is not None and at not in read:
                left.append(tensor)
                files.add(at)
        budget = _pin_budget_mib()
        if budget is None or sum(int(t.nbytes) for t in left) >> 20 > budget:
            return []
        own = [(t, t.data.clone()) for t in left]
        for at in files:
            _trim_mapping(at)
        return own
    except Exception:  # noqa: BLE001 - the file stays mapped until the unload
        return []


def _encoder_slab_pins() -> bool:
    """Native Windows, NVIDIA: no registered pin there, the encoder pinner packs into the slabs an up-front pin fills."""
    return _background_slab_pins() and not _pinned_memory_capped()


def _encoder_background_pin_wanted(pipe: Any, device: Any = None) -> bool:
    # Registered pins or slabs: per-tensor pin_memory() rounds to a power of two, past the weight-byte budget.
    return (
        bool(getattr(pipe, _ENCODER_PIN_REQUEST_ATTR, False))
        and not _env_off(ENCODER_BACKGROUND_PIN_ENV)
        and _background_pin_enabled(device)
        and (_fast_pin_supported(device) or _encoder_slab_pins())
    )


def note_cast_cache_writes(pipe: Any, writes: Any) -> None:
    """Record the cast-cache writes a first load in a Studio home deferred; the pin plan reads them (``done()``)."""
    try:
        setattr(pipe, _CAST_WRITES_PENDING_ATTR, writes)
    except Exception:  # noqa: BLE001 - a pipe refusing attributes keeps the exact plan
        pass


def _cast_cache_write_pending(pipe: Any) -> bool:
    writes = getattr(pipe, _CAST_WRITES_PENDING_ATTR, None)
    if writes is None:
        return False
    try:
        return not writes.done()
    except Exception:  # noqa: BLE001 - unreadable: treat as still writing
        return True


def _video_exact_pins(
    pipe: Any,
    device: Any = None,
    logger: Any = None,
) -> bool:
    """Video load priced at page-rounded bytes; a first load still writing its cast cache keeps the default plan (extra pins cost it 3-11 s)."""
    if not (
        bool(getattr(pipe, _FAST_PIN_REQUEST_ATTR, False))
        and not _env_off(VIDEO_EXACT_PIN_PLAN_ENV)
        and _fast_pin_supported(device)
    ):
        return False
    if _cast_cache_write_pending(pipe):
        if logger is not None:
            logger.info(
                "diffusion.memory: this load writes its cast cache (first load in this home): its pins keep the "
                "default pricing"
            )
        return False
    return True


# "0": a first video load pins no late encoder prefix (Colab T4 Wan2.1 1.3B UMT5 then re-reads disk: 90-115 s per clip).
VIDEO_FIRST_LOAD_PREFIX_ENV = "UNSLOTH_VIDEO_FIRST_LOAD_ENCODER_PREFIX"


def _video_late_prefix(
    pipe: Any,
    device: Any = None,
    exact: bool = False,
) -> bool:
    """Whether streamed encoders missing the plan-time pin pin a prefix after the load returns."""
    if exact:
        return True
    return (
        bool(getattr(pipe, _FAST_PIN_REQUEST_ATTR, False))
        and not _env_off(VIDEO_EXACT_PIN_PLAN_ENV)
        and not _env_off(VIDEO_FIRST_LOAD_PREFIX_ENV)
        and _fast_pin_supported(device)
    )


def _late_encoder_pin_cap(
    pipe: Any,
    module: Any,
    device: Any = None,
) -> Callable[[], int]:
    """Encoder pin cap read when the pinner starts, not at plan time (the load still holds source shards then), minus earlier pinners' unplaced bytes."""

    def cap() -> int:
        budget = _streamed_pin_leftover_mib(0, False, device)
        owed = 0
        later = False
        for pinner in list(getattr(pipe, _PENDING_PINS_ATTR, None) or ()):
            if pinner.module is module:
                later = True
                continue
            # a later whole or fixed-cap pin was budgeted by the plan: its bytes are committed before this cap runs
            committed = getattr(pinner, "byte_cap", callable)
            if not later or committed is None or isinstance(committed, int):
                owed += pinner.outstanding_bytes()
        return max(0, (int(budget) << 20) - owed)

    return cap


# "0": pin only the plan-time encoder prefix (0 on a 12 GB host, since the denoiser host copy is still held).
LATE_IMAGE_ENCODER_PIN_ENV = "UNSLOTH_DIFFUSION_LATE_IMAGE_ENCODER_PIN"


def _late_image_encoder_pin_enabled(small_host: bool) -> bool:
    # a forced GROUP_OFFLOAD_PIN keeps its plan: "0" queues no encoder pinner at all, as before
    return (
        not small_host
        and not _env_off(LATE_IMAGE_ENCODER_PIN_ENV)
        and not _env_off(PARTIAL_ENCODER_PIN_ENV)
        and not _env_off(GROUP_OFFLOAD_PIN_ENV)
    )


def _late_image_encoder_pin_cap(
    pipe: Any,
    module: Any,
    device: Any = None,
) -> Callable[[], int]:
    """``_late_encoder_pin_cap`` after trimming the heap, so the dropped denoiser host copy counts as free."""
    late = _late_encoder_pin_cap(pipe, module, device)

    def cap() -> int:
        trim_host_heap_after_load(None)
        return max(0, late() - (_first_render_reserve_mib(pipe) << 20))

    return cap


# "0": no late denoiser pin; on a 12 GB host every step re-reads streamed groups from disk (Qwen-Image int8 T4: 23 s/step).
LATE_DENOISER_PIN_ENV = "UNSLOTH_DIFFUSION_LATE_DENOISER_PIN"


def _late_denoiser_pin_enabled(
    module: Any,
    use_stream: bool,
    device: Any = None,
) -> bool:
    # Needs the registered pin: the byte cap prices page-rounded bytes, per-tensor pin_memory() rounds to a power of two.
    return (
        bool(use_stream)
        and not _env_off(LATE_DENOISER_PIN_ENV)
        and not _env_off(PARTIAL_ENCODER_PIN_ENV)
        and (
            not _torchao_weight_classes(module)
            or getattr(module, _PARTIAL_PIN_ATTR, False)
            or _pins_int8_later(module)
        )
        and _fast_pin_supported(device)
    )


def _pins_int8_later(module: Any) -> bool:
    """WSL2: a torchao denoiser whose blocks can stream pageable (``torchao_stream_staged``), so nothing has to pin
    before the placement says which of them leave the card. Pinning the rest costs RAM and load time for no speed."""
    classes = _torchao_weight_classes(module)
    return (
        bool(classes)
        and classes <= _TORCHAO_STREAM_SAFE_CLASSES
        and not _WSL2_VIDEO_LOAD.is_set()
        and torchao_stream_staged()
    )


def _defer_late_denoiser_pin(pipe: Any, module: Any, device: Any, logger: Any) -> bool:
    try:
        return bool(
            _defer_pinning(
                pipe,
                module,
                device,
                logger,
                fast = True,
                byte_cap = _late_image_encoder_pin_cap(pipe, module, device),
                skip_resident = True,
                evicted_mib = (lambda: getattr(pipe, _ENCODE_SURPLUS_ATTR, 0))
                if _pins_int8_later(module)
                else None,
            )
        )
    except Exception as exc:  # noqa: BLE001 - the denoiser streams unpinned, as before
        if logger is not None:
            logger.warning("diffusion.memory: late denoiser pin unavailable (%s)", exc)
        return False


def _streamed_pin_leftover_mib(
    transformer_mib: int,
    pin_transformer: bool,
    device: Any = None,
) -> int:
    """Pin budget MiB left after the transformer; 0 wherever ``_streamed_pin_plan`` would not pin by budget."""
    if _env_off(PARTIAL_ENCODER_PIN_ENV) or not host_pinning_allowed(device):
        return 0
    forced = str(os.environ.get(GROUP_OFFLOAD_PIN_ENV, "")).strip().lower()
    if forced in ("0", "off", "false", "no", "1", "on", "true", "yes") or _pinned_memory_capped():
        return 0
    budget = _pin_budget_mib()
    if budget is None:
        return 0
    left = int(budget) - (int(transformer_mib) if pin_transformer else 0)
    return left if left >= _PARTIAL_PIN_MIN_MIB else 0


_DENOISER_NAMES = ("transformer", "transformer_2", "unconditional_transformer", "unet")

DENOISER_RESIDENT = "resident"
DENOISER_PARTIAL = "partial"
DENOISER_STREAMED = "streamed"


def denoiser_residency(pipe: Any) -> Optional[tuple[int, int]]:
    """``(resident, total)`` offload groups across the denoisers, read off the live hooks: a denoiser another offload
    hook moves counts as one streamed group, an unhooked one as one resident group, None when unreadable."""
    resident = total = 0
    try:
        for name in _DENOISER_NAMES:
            module = getattr(pipe, name, None)
            if module is None:
                continue
            groups = _offload_groups(module)
            if groups:
                total += len(groups)
                resident += sum(1 for g in groups if getattr(g, "_unsloth_resident", False))
                continue
            registry = getattr(module, "_diffusers_hook", None)
            total += 1
            if not (
                any(getattr(sub, "_hf_hook", None) is not None for sub in module.modules())
                or any("offload" in str(key) for key in (getattr(registry, "hooks", None) or {}))
            ):
                resident += 1
    except Exception:  # noqa: BLE001 - a status read must never fail the load or the render
        return None
    return resident, total


def denoiser_offload(pipe: Any, offload_policy: Any) -> Optional[str]:
    """resident | partial | streamed for a group-offloaded pipeline; None for other policies or an unreadable one."""
    if offload_policy != OFFLOAD_GROUP or pipe is None:
        return None
    counts = denoiser_residency(pipe)
    if counts is None:
        return None
    resident, total = counts
    if resident >= total:
        return DENOISER_RESIDENT
    return DENOISER_PARTIAL if resident else DENOISER_STREAMED


def agreed_placement(placements: Iterable[Optional[str]]) -> Optional[str]:
    """The placement every denoise of one image ran with; None when they differ."""
    distinct = set(placements)
    return distinct.pop() if len(distinct) == 1 else None


def denoisers_pinned_resident(pipe: Any) -> bool:
    """Every denoiser unhooked or with all its offload groups pinned, at least one pinned. The hooks stay so an
    oversized request can stream it again (``release_resident_groups``)."""
    pinned = False
    for name in _DENOISER_NAMES:
        module = getattr(pipe, name, None)
        if module is None:
            continue
        try:
            if any(getattr(sub, "_hf_hook", None) is not None for sub in module.modules()):
                return False  # accelerate (model / sequential) offload moves it
        except Exception:  # noqa: BLE001 - unreadable: assume it moves
            return False
        groups = _offload_groups(module)
        if not groups:
            registry = getattr(module, "_diffusers_hook", None)
            if any("offload" in str(key) for key in (getattr(registry, "hooks", None) or {})):
                return False
            continue
        if not all(getattr(g, "_unsloth_resident", False) for g in groups):
            return False
        pinned = True
    return pinned


def _has_offload_groups(module: Any) -> bool:
    try:
        return bool(_offload_groups(module))
    except Exception:  # noqa: BLE001 - an unreadable module counts as unhooked
        return False


def _offload_groups(module: Any) -> list:
    """The diffusers offload groups hooked under ``module``, in registration (block) order."""
    try:
        from diffusers.hooks import group_offloading as go
        name = getattr(go, "_GROUP_OFFLOADING", "group_offloading")
    except Exception:  # noqa: BLE001
        return []
    groups: list = []
    seen: set = set()
    for sub in module.modules():
        registry = getattr(sub, "_diffusers_hook", None)
        get_hook = getattr(registry, "get_hook", None)
        group = getattr(get_hook(name), "group", None) if callable(get_hook) else None
        if group is not None and id(group) not in seen:
            seen.add(id(group))
            groups.append(group)
    return groups


def host_copied_ids(modules: Iterable[Any]) -> set:
    return {
        id(t)
        for module in modules
        for group in _offload_groups(module)
        for t in getattr(group, "cpu_param_dict", None) or ()
    }


# Video loads only. "0" restores the per-tensor ``pin_memory()``.
FAST_PIN_ENV = "UNSLOTH_VIDEO_FAST_PIN"
_FAST_PIN_REQUEST_ATTR = "_unsloth_fast_pin_requested"
_FAST_PIN_THREADS = 8


def request_fast_pins(pipe: Any) -> None:
    """Ask the background pinners of ``pipe`` to use registered host memory."""
    try:
        setattr(pipe, _FAST_PIN_REQUEST_ATTR, True)
    except Exception:  # noqa: BLE001 - a pipe refusing attributes pins the default way
        pass


def _fast_pin_supported(device: Any = None) -> bool:
    if (os.environ.get(FAST_PIN_ENV) or "").strip().lower() in ("0", "off", "false", "no"):
        return False
    # WDDM / WSL2 cap page-locked memory; ROCm's register path is unmeasured.
    if not sys.platform.startswith("linux") or _pinned_memory_capped():
        return False
    try:
        import torch

        if (
            is_rocm_torch(torch)
            or not torch.cuda.is_available()
            or not host_pinning_allowed(device)
        ):
            return False
        cudart = torch.cuda.cudart()
        return hasattr(cudart, "cudaHostRegister") and hasattr(cudart, "cudaHostUnregister")
    except Exception:  # noqa: BLE001
        return False


# address -> bytes; a dict because ``__del__`` can run inside any other update of a counter
_REGISTERED_HOST_BYTES: dict[int, int] = {}


def _locked_host_mib() -> int:
    """Host MiB this process holds page-locked: registered buffers and torch's pinned allocator, its cache included."""
    held = sum(list(_REGISTERED_HOST_BYTES.values()))
    try:
        import torch
        held += int(torch.cuda.host_memory_stats().get("allocated_bytes.current", 0))
    except Exception:  # noqa: BLE001 - no CUDA, or a torch without these stats
        pass
    return held >> 20


class _RegisteredHostBuffer:
    """Anonymous mapping page-locked with ``cudaHostRegister``; tensor views keep it alive, the last one unregisters it.

    Torch's pinned allocator pins on one thread (10.9-13.1 s for LTX-2.3's 24.6 GiB Gemma3); 8 threads + register: 2.3 s."""

    def __init__(self, nbytes: int):
        import ctypes
        import mmap

        import torch

        self._cudart = torch.cuda.cudart()
        self._size = max(int(nbytes), 1)
        self._map = mmap.mmap(-1, self._size)
        self._anchor = ctypes.c_char.from_buffer(self._map)
        self.ptr = ctypes.addressof(self._anchor)
        self._registered = False
        self._device: Optional[int] = None
        self.__array_interface__ = {
            "shape": (int(nbytes),),
            "typestr": "|u1",
            "data": (self.ptr, False),
            "version": 3,
        }

    def register(self) -> None:
        err = self._cudart.cudaHostRegister(self.ptr, self._size, 0)
        if int(err) != 0:
            # The refusal stays this thread's pending CUDA error; left there, the next kernel launch raises it.
            consume_cuda_error()
            raise RuntimeError(f"cudaHostRegister failed ({err})")
        import torch

        # A bare synchronize() on another thread would wait on (and open a context on) device 0.
        self._device = torch.cuda.current_device()
        self._registered = True
        _REGISTERED_HOST_BYTES[self.ptr] = self._size

    def __del__(self) -> None:
        try:
            if self._registered:
                import torch

                # An async upload may still read these pages; never unmap under it.
                torch.cuda.synchronize(self._device)
                self._registered = False
                if int(self._cudart.cudaHostUnregister(self.ptr)) != 0:
                    # As a refused register: the failure stays pending on whichever thread dropped the last view.
                    consume_cuda_error()
        except Exception:  # noqa: BLE001 - interpreter teardown
            pass
        try:
            _REGISTERED_HOST_BYTES.pop(self.ptr, None)
            del self._anchor
            self._map.close()
        except Exception:  # noqa: BLE001
            pass


# "0" restores torch's pinned allocator for up-front pinned slabs.
REGISTERED_SLAB_ENV = "UNSLOTH_DIFFUSION_REGISTERED_SLABS"


def registered_pinned_empty(
    nbytes: int, fill: Optional[Callable[[Any], None]] = None
) -> Optional[Any]:
    """Returns page-locked uint8 host tensor or None; fill(buf) replaces the zeroing that faults
    pages in parallel (torch's pinned allocator faults on one thread); its errors propagate."""
    if (os.environ.get(REGISTERED_SLAB_ENV) or "").strip().lower() in ("0", "off", "false", "no"):
        return None
    if int(nbytes) <= 0 or not _fast_pin_supported():
        return None
    import numpy as np
    import torch

    try:
        holder = _RegisteredHostBuffer(int(nbytes))
        buf = torch.from_numpy(np.asarray(holder))
    except Exception:  # noqa: BLE001
        return None
    if fill is not None:
        fill(buf)
    try:
        if fill is None:
            buf.zero_()
        holder.register()
    except Exception:  # noqa: BLE001
        return None
    return buf


def registered_host_copy(src: Any, reader: Any = None) -> Any:
    """Pinned copy of host tensor ``src``; ``reader`` (``PinnedFileReader``) reads a cold mapped source from its file."""
    import numpy as np
    import torch

    holder = _RegisteredHostBuffer(src.numel() * src.element_size())
    out = torch.from_numpy(np.asarray(holder)).view(src.dtype).view(src.shape)
    if reader is None or not reader.fill(out, src):
        out.copy_(src)
    holder.register()
    return out


def _packed_wrapper(src: Any) -> bool:
    return type(src).__name__ in _TORCHAO_STREAM_SAFE_CLASSES and hasattr(src, "__tensor_flatten__")


def _pin_page_bytes(src: Any) -> int:
    """Pinned host bytes of ``src``; a packed wrapper reports its dequantised size, so its inner tensors are sized."""
    if not _packed_wrapper(src):
        return _page_bytes(src.nbytes)
    return sum(_page_bytes(n) for n in _storage_nbytes(src))


def _reads_host_copy(tensor: Any, src: Any) -> bool:
    """Whether ``tensor`` itself (not a device copy) still points at the host copy ``src``."""
    if not _packed_wrapper(src):
        return tensor.device.type == "cpu" and tensor.data_ptr() == src.data_ptr()
    from .diffusion_pinned_arena import _plain_leaves

    mine, theirs = _plain_leaves(tensor), _plain_leaves(src)
    return len(mine) == len(theirs) and all(
        a.device.type == "cpu" and a.data_ptr() == b.data_ptr() for a, b in zip(mine, theirs)
    )


def _registered_pin(
    src: Any,
    device: Any = None,
    reader: Any = None,
) -> Any:
    """``src.pin_memory()`` in registered host memory where the type allows (GGUF re-wrapped, avoiding pow2 rounding)."""
    import torch

    if not host_pinning_allowed(device):
        return src  # integrated GPU: a pinned copy only takes RAM from the card
    read = {} if reader is None else {"reader": reader}
    if type(src) is torch.Tensor:
        return registered_host_copy(src, **read)
    if _packed_wrapper(src):
        # a torchao int8 / fp8 weight: its packed inner tensors pin, the wrapper is rebuilt around them
        names, ctx = src.__tensor_flatten__()
        inner = {name: _registered_pin(getattr(src, name), device, **read) for name in names}
        return type(src).__tensor_unflatten__(inner, ctx, src.size(), src.stride())
    gguf = _gguf_parameter_class()
    if gguf is not None and type(src) is gguf and _exact_pin_supported(device):
        pinned = registered_host_copy(src.as_tensor(), **read)
        return gguf(pinned, requires_grad = False, quant_type = src.quant_type)
    return src.pin_memory()


# "0": native Windows background pins go back to one torch pin per tensor, each rounded up to a power of two.
BACKGROUND_PIN_SLABS_ENV = "UNSLOTH_DIFFUSION_BACKGROUND_PIN_SLABS"
# "0": a Parameter tied across two offload groups (UMT5's 2 GiB embedding) is pinned once per group again.
SHARE_TIED_PINS_ENV = "UNSLOTH_DIFFUSION_SHARE_TIED_PINS"


def _background_slab_pins() -> bool:
    """Native Windows only: Linux pins registered (exact) memory, WSL2 never pins streamed weights."""
    if sys.platform != "win32" or _env_off(BACKGROUND_PIN_SLABS_ENV):
        return False
    from .diffusion_pinned_arena import pin_arena_enabled

    return pin_arena_enabled()


def _deferred_pin_mib(module: Any) -> int:
    if not _background_slab_pins():
        return _module_host_mib(module)
    from .diffusion_pinned_arena import _pow2_ceil, arena_reserved_bytes

    gguf = _gguf_parameter_class()
    try:
        tensors = []
        loose = 0
        for sub in module.modules():
            seen: set[int] = set()
            for tensor in list(sub.parameters(recurse = False)) + list(sub.buffers(recurse = False)):
                if id(tensor) in seen:
                    continue
                seen.add(id(tensor))
                if gguf is not None and isinstance(tensor, gguf):
                    loose += _pow2_ceil(tensor.numel() * tensor.element_size())
                else:
                    tensors.append(tensor)
        return -(-(arena_reserved_bytes(tensors) + loose) // (1024 * 1024))
    except Exception:  # noqa: BLE001 - priced as the per-tensor pin
        return _module_host_mib(module)


BACKGROUND_GGUF_SLABS_ENV = "UNSLOTH_DIFFUSION_BACKGROUND_GGUF_SLABS"


def _background_gguf_arena(groups: list) -> Any:
    """The plan still prices GGUF bytes per weight, as an upper bound."""
    if _env_off(BACKGROUND_GGUF_SLABS_ENV):
        return None
    gguf = _gguf_parameter_class()
    if gguf is None or not callable(getattr(gguf, "as_tensor", None)):
        return None
    import torch
    from .diffusion_pinned_arena import PinnedArena, _pow2_ceil, arena_reserved_bytes

    raw = []
    for group in groups:
        for src in group.cpu_param_dict.values():
            if (
                type(src) is not gguf
                or src.device.type != "cpu"
                or not src.numel()
                or src.is_pinned()
            ):
                continue
            if src.dtype != torch.uint8 or not src.is_contiguous() or src.quant_type is None:
                return None
            raw.append(src.as_tensor())
    slab = 64 << 20
    if not raw or arena_reserved_bytes(raw, slab) >= sum(_pow2_ceil(t.nbytes) for t in raw):
        return None
    return PinnedArena(slab_bytes = slab, expected_bytes = sum(t.nbytes for t in raw))


def _background_pin_one(src: Any, arena: Any, gguf_arena: Any) -> Any:
    import torch

    if type(src) is torch.Tensor:
        return arena.pin_plain(src)
    if gguf_arena is None or type(src) is not _gguf_parameter_class():
        return src.pin_memory()
    # As in _registered_pin: wrap the packed bytes in the original quant, never dequantized.
    pinned = gguf_arena.pin_plain(src.as_tensor())
    return type(src)(pinned, requires_grad = False, quant_type = src.quant_type)


class _GroupPinner:
    """Pins a streamed module's offload groups on a worker thread, first block first.

    Pinning at load reads every streamed byte from disk before the load returns: 125-139 s of LTX-2.3's 37 GB DiT,
    20-44 s of Wan2.2-5B's text encoder on Colab. Off the load path the read overlaps the prompt encode and the
    first compile. A group's ``onload_`` waits for that group only, and the swap happens before the wait releases,
    so no group is ever onloaded while its host copy is being replaced."""

    def __init__(
        self,
        module: Any,
        groups: list,
        device: Any,
        logger: Any = None,
        fast: bool = False,
        byte_cap: Optional[int] = None,
    ):
        import threading

        self.fast = bool(fast)
        # Pin whole groups in order while they fit; the rest stay pageable.
        if byte_cap is None or callable(byte_cap):
            self.byte_cap = byte_cap
        else:
            self.byte_cap = max(0, int(byte_cap))
        self.module = module
        self.label = type(module).__name__
        self.groups = groups
        self.device = device
        self.logger = logger
        self.pinned = 0
        self.copied = 0
        # logical bytes served by a tied partner's pinned copy (``pinned`` still counts them, as the cap charged them)
        self.shared_bytes = 0
        self.dropped = 0
        self.arena = None
        self.gguf_arena = None
        self.reader = None
        self._read: dict = {}
        self.waited_s = 0.0
        self._done = {id(g): threading.Event() for g in groups}
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.after: list = []
        self.late = False
        # image-load text encoders: groups resident when the pin starts drop their host copy instead of pinning it
        self.lazy_resident = False
        # groups resident when the pin starts keep their host copy unpinned and spend none of the cap
        self.skip_resident = False
        # with ``skip_resident``: MiB of resident groups every prompt encode sends off the card; those pin too, and
        # torchao weights with them (WSL2, ``_pins_int8_later``)
        self.evicted_mib: Optional[Callable[[], int]] = None
        # torchao int8 / fp8 weights pin here too (a partial denoiser pin); elsewhere they are pinned up front
        self.packed = bool(getattr(module, _PARTIAL_PIN_ATTR, False))
        self._thread = threading.Thread(target = self._entry, name = "unsloth-offload-pin", daemon = True)
        self._started = False
        for group in groups:
            setattr(group, _BG_PIN_ATTR, self)

    def start(self) -> None:
        with self._lock:
            if not self._started:
                self._started = True
                self._thread.start()

    def _entry(self) -> None:
        import time

        began = time.perf_counter()
        for dep in self.after:
            dep.start()
        while self.after and not self._stop.is_set():
            if all(dep.join(0) for dep in self.after):
                break
            elapsed = time.perf_counter() - began
            # Fast (not disk-bound) pins: pinning beside the others wins; overlapping the render only moves the cost.
            rate = sum(max(dep.copied, dep.pinned) for dep in self.after) / max(elapsed, 1e-3)
            if elapsed >= _LATE_PIN_PROBE_S and rate >= _LATE_PIN_PARALLEL_BPS:
                self.late = False
                if self.logger is not None:
                    self.logger.info(
                        "diffusion.memory: host weights pin at %.1f GiB/s; %s pins beside the others",
                        rate / 2**30,
                        self.label,
                    )
                break
            time.sleep(0.1)
        if self._stop.is_set():
            for event in self._done.values():
                event.set()
            return
        with wsl2_pin_headroom():
            self._run()

    def wait(self, group: Any) -> None:
        import threading

        event = self._done.get(id(group))
        if event is None or threading.current_thread() is self._thread:
            return
        self.start()
        if not event.is_set():
            import time

            began = time.perf_counter()
            event.wait()
            self.waited_s += time.perf_counter() - began

    def join(self, timeout: Optional[float] = None) -> bool:
        """Wait for the worker; True once it has exited (or when called from the worker itself)."""
        import threading

        if threading.current_thread() is self._thread:
            return True
        self._thread.join(timeout)
        return not self._thread.is_alive()

    def stop(self, timeout: Optional[float] = None) -> None:
        self._stop.set()
        if self._started:
            self._thread.join(timeout)

    def _movable_groups(self) -> list:
        """The groups whose host copy is read again: the streamed ones, then the resident ones a prompt encode
        releases (``release_resident_groups``: from the last)."""
        moving = [g for g in self.groups if not getattr(g, "_unsloth_resident", False)]
        left = int(self.evicted_mib() or 0) << 20 if self.evicted_mib is not None else 0
        for group in reversed(self.groups):
            if left <= 0:
                break
            if getattr(group, "_unsloth_resident", False):
                moving.append(group)
                left -= int(getattr(group, "_unsloth_resident_bytes", 0))
        return moving

    def _unpinned(self, group: Any) -> list:
        import torch

        # pin_memory keeps the GGUFParameter subclass; unpinned, it kept CUDA graphs off GGUF.
        gguf = _gguf_parameter_class()
        return [
            (tensor, src)
            for tensor, src in list(group.cpu_param_dict.items())
            if (
                type(src) is torch.Tensor
                or (gguf is not None and type(src) is gguf)
                or ((self.packed or self.evicted_mib is not None) and _packed_wrapper(src))
            )
            and src.device.type == "cpu"
            and src.numel() > 0
            and not src.is_pinned()
        ]

    def _submit(self, pool: Any, src: Any) -> Any:
        future = pool.submit(_registered_pin, src, self.device, **self._read)
        future.add_done_callback(functools.partial(self._count_copy, sum(_storage_nbytes(src))))
        return future

    def _count_copy(self, nbytes: int, future: Any) -> None:
        if not future.cancelled():
            self.copied += nbytes

    @staticmethod
    def _fast_result(future: Any, src: Any) -> Any:
        try:
            return future.result()
        except Exception:  # noqa: BLE001 - registration refused: the allocator's pin for this tensor
            return src.pin_memory()

    def outstanding_bytes(self) -> int:
        """Bytes this pinner may still place: unpinned groups, capped by what its byte cap has left."""
        try:
            need = sum(
                _pin_page_bytes(src)
                for group in (self._movable_groups() if self.skip_resident else self.groups)
                for _t, src in self._unpinned(group)
            )
        except Exception:  # noqa: BLE001 - unreadable: owes nothing
            return 0
        cap = self.byte_cap
        if callable(cap) or cap is None:
            return need
        return min(need, max(0, int(cap) - int(self.pinned)))

    def _tied_pin_sharer(self, arena: Any) -> Callable[[Any, Any, Callable[[Any], Any]], Any]:
        """``pin(tensor, src, make)`` = ``make(src)``, except a Parameter tied across admitted groups reuses the first
        group's pinned copy (or pending future), so both dicts hold one pinned tensor that lives while either does."""
        import torch

        def plain(tensor: Any, src: Any, make: Callable[[Any], Any]) -> Any:
            return make(src)

        if _env_off(SHARE_TIED_PINS_ENV):
            return plain
        owners: dict[int, int] = {}
        for group in self.groups:
            for tensor in list(group.cpu_param_dict):
                if type(tensor) is torch.nn.Parameter:
                    owners[id(tensor)] = owners.get(id(tensor), 0) + 1
        tied = {key: n for key, n in owners.items() if n > 1}
        if not tied:
            return plain
        shared: dict = {}

        def pin(tensor: Any, src: Any, make: Callable[[Any], Any]) -> Any:
            if (
                id(tensor) not in tied
                or type(src) is not torch.Tensor
                or not src.is_contiguous()
                or src.is_conj()
                or src.is_neg()
            ):
                return make(src)
            key = (id(tensor), src.storage_offset(), tuple(src.shape), src.stride(), src.dtype)
            prior = shared.get(key)
            # Same storage, offset and view: the same bytes. A replaced or re-snapshotted weight pins its own copy.
            if (
                prior is not None
                and prior[0].untyped_storage().data_ptr() == src.untyped_storage().data_ptr()
            ):
                prior[2] -= 1
                if prior[2] <= 1:
                    shared.pop(key, None)  # every owner served: stop holding the pageable source
                if arena is not None and arena.expected_bytes is not None:
                    from .diffusion_pinned_arena import packable_bytes
                    arena.expected_bytes = max(
                        0, int(arena.expected_bytes) - packable_bytes((src,))
                    )
                self.shared_bytes += int(src.nbytes)
                return prior[1]
            job = make(src)
            shared[key] = [src, job, tied[id(tensor)]]
            return job

        return pin

    def _page_dropper(self) -> Any:
        """A dropper for the pages this pin copies, or None when ``pin_drop_pages_wanted`` declines or anything fails."""
        try:
            from .diffusion_offload_prefetch import pin_drop_pages_wanted, source_page_dropper

            need = sum(
                sum(_storage_nbytes(src))
                for group in self.groups
                for _t, src in self._unpinned(group)
            )
            budget = None if _pinned_memory_capped() else _pin_budget_mib()
            if not pin_drop_pages_wanted(need, budget):
                return None
            return source_page_dropper()
        except Exception:  # noqa: BLE001
            return None

    def _capped_groups(self) -> list:
        if self.byte_cap is None:
            return list(self.groups)
        left = self.byte_cap
        out: list = []
        for group in self.groups:
            need = sum(_pin_page_bytes(src) for _t, src in self._unpinned(group))
            if need > left:
                break
            left -= need
            out.append(group)
        return out

    def _run(self) -> None:
        import time

        import torch

        from .diffusion_pinned_arena import _plain_leaves, _repoint

        start = time.perf_counter()
        failed = None
        pool = None
        dropper = None
        try:
            if (
                self.lazy_resident
                and _resident_host_drop_enabled()
                and not te_yields_to_edit(self.module)
            ):
                # Resident groups are read from the card; pinning their host copy only cost RAM and load time.
                kept, _freed = drop_resident_host_copies(self.groups, self.logger, self.label)
                kept_ids = {id(g) for g in kept}
                for group in self.groups:
                    if id(group) not in kept_ids:
                        self._done[id(group)].set()
                self.groups = kept
            if self.skip_resident:
                kept = self._movable_groups()
                kept_ids = {id(g) for g in kept}
                for group in self.groups:
                    if id(group) not in kept_ids:
                        self._done[id(group)].set()
                self.groups = kept
            if callable(self.byte_cap):
                self.byte_cap = max(0, int(self.byte_cap()))
                if self.logger is not None:
                    self.logger.info(
                        "diffusion.memory: %s pins up to %.1f GiB of its offload groups (cap read at pin start)",
                        self.label,
                        self.byte_cap / 2**30,
                    )
            if self.byte_cap is not None:
                kept = self._capped_groups()
                kept_ids = {id(g) for g in kept}
                # A group past the cap never pins here: its onload must not wait for the prefix.
                for group in self.groups:
                    if id(group) not in kept_ids:
                        self._done[id(group)].set()
                self.groups = kept
            if (
                getattr(self.device, "type", None) == "cuda"
                and getattr(self.device, "index", None) is not None
            ):
                torch.cuda.set_device(self.device)
            copies: dict = {}
            arena = None
            if not self.fast and _background_slab_pins():
                from .diffusion_pinned_arena import PinnedArena, packable_bytes

                arena = PinnedArena(
                    expected_bytes = packable_bytes(
                        src
                        for group in self.groups
                        for _t, src in self._unpinned(group)
                        if type(src) is torch.Tensor
                    )
                )
                self.arena = arena
                if self.byte_cap is None:
                    self.gguf_arena = _background_gguf_arena(self.groups)
            pin = self._tied_pin_sharer(arena)
            dropper = self._page_dropper()
            if self.fast:
                from concurrent.futures import ThreadPoolExecutor

                from .pinned_file_read import pinned_file_reader

                self.reader = pinned_file_reader(
                    src for group in self.groups for _t, src in self._unpinned(group)
                )
                self._read = {} if self.reader is None else {"reader": self.reader}

                # Queued in group order, so the first group is ready first.
                pool = ThreadPoolExecutor(
                    max_workers = _FAST_PIN_THREADS,
                    thread_name_prefix = "unsloth-fast-pin",
                    initializer = torch.cuda.set_device,
                    initargs = (torch.cuda.current_device(),),
                )
                for group in self.groups:
                    copies[id(group)] = [
                        (tensor, src, pin(tensor, src, lambda s: self._submit(pool, s)))
                        for tensor, src in self._unpinned(group)
                    ]
            for group in self.groups:
                if self._stop.is_set():
                    break
                if self.fast:
                    placed = [
                        (tensor, src, self._fast_result(future, src))
                        for tensor, src, future in copies.pop(id(group))
                    ]
                elif arena is not None:
                    placed = [
                        (
                            tensor,
                            src,
                            pin(
                                tensor,
                                src,
                                lambda s: _background_pin_one(s, arena, self.gguf_arena),
                            ),
                        )
                        for tensor, src in self._unpinned(group)
                    ]
                else:
                    placed = [
                        (tensor, src, pin(tensor, src, lambda s: s.pin_memory()))
                        for tensor, src in self._unpinned(group)
                    ]
                cpu = group.cpu_param_dict
                copied = []
                for tensor, src, pinned in placed:
                    if cpu.get(tensor) is src:
                        cpu[tensor] = pinned
                        if _packed_wrapper(src):
                            if self.evicted_mib is not None and pinned is not src:
                                copied.extend(_plain_leaves(src))
                            if _reads_host_copy(tensor, src):
                                _repoint(tensor, pinned)
                            self.pinned += sum(_storage_nbytes(src))
                            continue
                        if tensor.device.type == "cpu" and tensor.data_ptr() == src.data_ptr():
                            tensor.data = pinned
                        self.pinned += src.nbytes
                        if pinned is not src and pinned.data_ptr() != src.data_ptr():
                            copied.append(src)
                # Done before the epoch: a capture check that sees the new epoch must also see this group ready.
                self._done[id(group)].set()
                _bump_placement_epoch()
                if dropper is not None and copied:
                    try:
                        self.dropped += dropper(copied)
                    except Exception:  # noqa: BLE001
                        pass
        except Exception as exc:  # noqa: BLE001 - diffusers pins what is left on each onload
            failed = exc
        finally:
            if dropper is not None:
                dropper.close()
            if pool is not None:
                pool.shutdown(wait = True, cancel_futures = True)
            if self.reader is not None:
                self.reader.close()
            for event in self._done.values():
                event.set()
            if failed is not None:
                _bump_placement_epoch()
        if (
            self.lazy_resident
            and self.arena is not None
            and any(not getattr(g, "_unsloth_resident", False) for g in self.groups)
        ):
            # an encoder that streams: its checkpoint goes now, as after an up-front pin
            for tensor, copy in own_copies_of_mapped_leftovers(self.module):
                tensor.data = copy
        if self.logger is not None:
            try:
                if failed is not None:
                    self.logger.warning(
                        "diffusion.memory: background pinning of %s stopped (%s); the rest pins on each onload",
                        self.label,
                        failed,
                    )
                if self.fast:
                    how = ", registered"
                elif self.arena is not None:
                    reserved = self.arena.reserved_bytes
                    if self.gguf_arena is not None:
                        reserved += self.gguf_arena.reserved_bytes
                    how = ", in %.2f GiB of slabs" % (reserved / 2**30)
                else:
                    how = ""
                if self.shared_bytes:
                    how += ", %.1f GiB of it shared by tied groups" % (self.shared_bytes / 2**30)
                if self.dropped:
                    how += ", %.1f GiB of copied checkpoint pages advised out of the page cache" % (
                        self.dropped / 2**30
                    )
                if self.reader is not None and self.reader.read_bytes:
                    how += ", %.1f GiB read from the file (%s)" % (
                        self.reader.read_bytes / 2**30,
                        self.reader.pace,
                    )
                self.logger.info(
                    "diffusion.memory: pinned %.1f GiB of %s host weights in the background in %.1f s "
                    "(onloads waited %.1f s%s)",
                    self.pinned / 2**30,
                    self.label,
                    time.perf_counter() - start,
                    self.waited_s,
                    how,
                )
            except Exception:  # noqa: BLE001
                pass


def install_group_pin_wait() -> bool:
    """Make a diffusers offload group wait for its background pin before it onloads."""
    try:
        import torch
        from diffusers.hooks import group_offloading as go
    except Exception:  # noqa: BLE001
        return False
    group_cls = getattr(go, "ModuleGroup", None)
    original = getattr(group_cls, "onload_", None)
    if original is None or getattr(original, "_unsloth_pin_wait", False):
        return False

    @functools.wraps(original)
    def onload_(self, *args: Any, **kwargs: Any) -> Any:
        pinner = getattr(self, _BG_PIN_ATTR, None)
        if pinner is not None:
            pinner.wait(self)
        return original(self, *args, **kwargs)

    disable = getattr(getattr(torch, "compiler", None), "disable", None)
    wrapped = disable(onload_) if callable(disable) else onload_
    wrapped._unsloth_pin_wait = True
    group_cls.onload_ = wrapped
    return True


def start_background_pins(pipe: Any) -> int:
    """Start the pinners the load deferred; returns how many."""
    pinners = list(getattr(pipe, _PENDING_PINS_ATTR, None) or ())
    for pinner in pinners:
        pinner.start()
    return len(pinners)


def background_pins_fit(pipe: Any, spare_mib: int) -> bool:
    """Whether every deferred pin fits the pin budget with ``spare_mib`` left, or with what a pinner itself keeps free
    if that is more; False with none or an unread budget."""
    pinners = list(getattr(pipe, _PENDING_PINS_ATTR, None) or ())
    spare_mib = max([int(spare_mib), *(int(getattr(p, "spare_mib", 0)) for p in pinners)])
    budget = _pin_budget_mib() if pinners else None
    if budget is None:
        return False
    return sum(p.outstanding_bytes() for p in pinners) + (spare_mib << 20) <= budget << 20


def finish_background_pins(
    pipe: Any,
    cancel: Any = None,
    include_late: bool = True,
) -> float:
    """Blocks until deferred pinners finish, since a render overlapping one runs measurably slower."""
    import time

    start = time.perf_counter()
    pinners = list(getattr(pipe, _PENDING_PINS_ATTR, None) or ())
    for pinner in pinners:
        pinner.start()
    # Late pinners last: one may still turn early until the pinners before it finish.
    for pinner in sorted(pinners, key = lambda p: bool(getattr(p, "late", False))):
        if not include_late and getattr(pinner, "late", False):
            continue
        # Polled so a cancelled request leaves now; the pin itself keeps running for the next render.
        while not pinner.join(0.25):
            if cancel is not None and cancel.is_set():
                return time.perf_counter() - start
    return time.perf_counter() - start


# "0": a two-expert denoiser's second expert pins beside the other weights, before the first render.
LATE_EXPERT_PIN_ENV = "UNSLOTH_VIDEO_LATE_EXPERT_PIN"
_LATE_PIN_PROBE_S = 0.2
_LATE_PIN_PARALLEL_BPS = 3 << 30


def defer_late_expert_pins(
    pipe: Any,
    late_modules: Any,
    logger: Any = None,
) -> int:
    """When disk-bound, pin late_modules after the other pinners so the render waits only for those;
    a late group onload still waits for its own pin."""
    if _env_off(LATE_EXPERT_PIN_ENV):
        return 0
    late_ids = {id(m) for m in late_modules or () if m is not None}
    pending = list(getattr(pipe, _PENDING_PINS_ATTR, None) or ())
    late = [p for p in pending if id(p.module) in late_ids]
    early = [p for p in pending if id(p.module) not in late_ids]
    if not late or not early:
        return 0
    for pinner in late:
        pinner.after = list(early)
        pinner.late = True
    if logger is not None:
        logger.info(
            "diffusion.memory: %d late expert(s) (%.1f GiB) pin after the other %d pinner(s) (%.1f GiB); "
            "the first render waits for those only",
            len(late),
            sum(p.outstanding_bytes() for p in late) / 2**30,
            len(early),
            sum(p.outstanding_bytes() for p in early) / 2**30,
        )
    return len(late)


def stop_background_pins(pipe: Any, timeout: Optional[float] = 30.0) -> None:
    _drop_background_restore(pipe, timeout)
    drop_host_copy_build(pipe, timeout)
    _stop_idle_restore(pipe, timeout)
    for pinner in list(getattr(pipe, _PENDING_PINS_ATTR, None) or ()):
        try:
            pinner.stop(timeout)
        except Exception:  # noqa: BLE001 - teardown is best effort
            pass


def _drop_deferred_pinning(pipe: Any, module: Any) -> None:
    pending = getattr(pipe, _PENDING_PINS_ATTR, None)
    if pending:
        pending[:] = [pinner for pinner in pending if pinner.module is not module]


def _defer_pinning(
    pipe: Any,
    module: Any,
    device: Any,
    logger: Any,
    *,
    fast: Optional[bool] = None,
    byte_cap: Optional[int] = None,
    lazy_resident: bool = False,
    skip_resident: bool = False,
    evicted_mib: Optional[Callable[[], int]] = None,
) -> bool:
    groups = _offload_groups(module)
    if not groups:
        return False
    if fast is None:
        fast = bool(getattr(pipe, _FAST_PIN_REQUEST_ATTR, False))
    fast = bool(fast) and _fast_pin_supported(device)
    pinner = _GroupPinner(module, groups, device, logger, fast = fast, byte_cap = byte_cap)
    pinner.lazy_resident = bool(lazy_resident)
    pinner.skip_resident = bool(skip_resident)
    pinner.evicted_mib = evicted_mib
    pending = getattr(pipe, _PENDING_PINS_ATTR, None)
    if pending is None:
        pending = []
        try:
            setattr(pipe, _PENDING_PINS_ATTR, pending)
        except Exception:  # noqa: BLE001 - nowhere to park it: pin now, like the eager path
            pinner.start()
            return True
    pending.append(pinner)
    return True


EAGER_OFFLOAD_HOOKS_ENV = "UNSLOTH_DIFFUSION_EAGER_OFFLOAD_HOOKS"


def install_group_offload_hooks_eager() -> bool:
    """Keep diffusers' group-offload hooks out of compiled blocks: traced, the first-forward layer tracker guards on the
    block name and recompiles per block (44 recompiles on Qwen-Image-2.1 at 16 GB, 5 eager). Must run before the hooks register."""
    if _env_off(EAGER_OFFLOAD_HOOKS_ENV):
        return False
    try:
        import torch
        from diffusers.hooks import group_offloading as go
    except Exception:  # noqa: BLE001 - no group offload in this diffusers
        return False
    disable = getattr(getattr(torch, "compiler", None), "disable", None)
    if not callable(disable):
        return False
    patched = False
    for cls_name, methods in (
        ("GroupOffloadingHook", ("pre_forward", "post_forward")),
        ("LayerExecutionTrackerHook", ("pre_forward",)),
        ("LazyPrefetchGroupOffloadingHook", ("post_forward",)),
    ):
        cls = getattr(go, cls_name, None)
        for name in methods:
            fn = getattr(cls, "__dict__", {}).get(name) if cls is not None else None
            if fn is None or getattr(fn, "_unsloth_eager", False):
                continue
            eager = disable(fn)
            eager._unsloth_eager = True
            eager._unsloth_orig = fn
            setattr(cls, name, eager)
            patched = True
    return patched


def _install_group_offload_torchao_host_copy(go: Any) -> bool:
    """Give aliased torchao host copies a separate wrapper so ``swap_tensors`` cannot move them to CUDA."""
    group_cls = getattr(go, "ModuleGroup", None)
    original = getattr(group_cls, "_to_cpu", None)
    # only the torchao-era _to_cpu can hand back the weight itself; after #15383 it always rebuilds the wrapper
    is_torchao = getattr(go, "_is_torchao_tensor", None)
    if (
        original is None
        or not callable(is_torchao)
        or getattr(original, "_unsloth_host_copy", False)
    ):
        return False

    def _to_cpu(tensor: Any, low_cpu_mem_usage: bool) -> Any:
        copy = original(tensor, low_cpu_mem_usage)
        if copy is not tensor or not is_torchao(tensor):
            return copy
        names, ctx = tensor.__tensor_flatten__()
        return type(tensor).__tensor_unflatten__(
            {name: getattr(tensor, name) for name in names}, ctx, tensor.size(), tensor.stride()
        )

    _to_cpu._unsloth_host_copy = True
    group_cls._to_cpu = staticmethod(_to_cpu)
    return True


def _keep_quant_states_onloaded(group: Any) -> None:
    """A group without a stream offloads with ``module.to("cpu")``, which moves a bitsandbytes 4-bit weight's scales
    too, while its onload re-points ``.data`` only: the 4-bit kernel then read a host pointer and broke the CUDA context."""
    params = [p for m in getattr(group, "modules", None) or () for p in m.parameters()]
    for param in (*params, *(getattr(group, "parameters", None) or ())):
        state = getattr(param, "quant_state", None)
        if state is not None and callable(getattr(state, "to", None)):
            state.to(group.onload_device)


def _host_copies_to_keep(group: Any) -> list:
    """(tensor, host data) of a group about to go to an integrated ROCm GPU, which has no copy stream. diffusers copies
    such weights back from the GPU after every use, into new memory: slower, and a weight read from its file then takes
    RAM of its own. They do not change while a picture renders, so the host copy they came from can stay."""
    if getattr(group, "stream", None) is not None or getattr(group, "offload_to_disk_path", None):
        return []
    from .host_pinning import rocm_is_integrated

    if not rocm_is_integrated(group.onload_device):
        return []
    tensors = [t for m in group.modules for t in (*m.parameters(), *m.buffers())]
    tensors += [*group.parameters, *group.buffers]
    return [(t, t.data) for t in tensors if t.device.type == "cpu" and _top_group_tensor_ok(t)]


def install_group_offload_buffer_restore() -> bool:
    """Fix buffer restoration, torchao host-copy aliasing and bitsandbytes 4-bit scales in diffusers group offload."""
    try:
        from diffusers.hooks import group_offloading as go
    except Exception:  # noqa: BLE001 - no group offload in this diffusers
        return False
    from . import diffusion_go_compat as go_compat

    _install_group_offload_torchao_host_copy(go)
    group_cls = getattr(go, "ModuleGroup", None)
    original = getattr(group_cls, "_offload_to_memory", None)
    if original is None or getattr(original, "_unsloth_buffer_restore", False):
        return False

    onload = getattr(group_cls, "_onload_from_memory", None)
    if onload is not None:

        @functools.wraps(onload)
        def _onload_from_memory(self, *args: Any, **kwargs: Any) -> Any:
            # already on the GPU (a second onload): the copies of the first one stay
            self._unsloth_kept = _host_copies_to_keep(self) or getattr(self, "_unsloth_kept", [])
            return onload(self, *args, **kwargs)

        group_cls._onload_from_memory = _onload_from_memory

    @functools.wraps(original)
    def _offload_to_memory(self, *args: Any, **kwargs: Any) -> Any:
        kept, self._unsloth_kept = getattr(self, "_unsloth_kept", []), []
        for tensor, host in kept:
            if tensor.dtype == host.dtype and tensor.shape == host.shape:
                tensor.data = host
        out = original(self, *args, **kwargs)
        _keep_quant_states_onloaded(self)
        cpu_copies = getattr(self, "cpu_param_dict", None)
        if getattr(self, "stream", None) is None or not cpu_copies:
            return out
        restore_torchao = go_compat.restore_fn(go)
        is_torchao = go_compat.is_wrapper_fn(go)
        for group_module in getattr(self, "modules", None) or ():
            for buffer in group_module.buffers():
                cpu = cpu_copies.get(buffer)
                if cpu is None:
                    continue
                if callable(is_torchao) and callable(restore_torchao) and is_torchao(buffer):
                    restore_torchao(buffer, cpu)
                else:
                    buffer.data = cpu
        return out

    _offload_to_memory._unsloth_buffer_restore = True
    group_cls._offload_to_memory = _offload_to_memory
    if hasattr(group_cls, "_pinned_memory_tensors"):
        from .diffusion_offload_prefetch import _pin_or_pageable

        @contextlib.contextmanager
        def _pinned_memory_tensors(self) -> Iterator[dict]:
            # diffusers' own (each onload of an unpinned group), minus the failure where WSL2 refuses a pin
            ahead = getattr(self, "_unsloth_read_ahead", None)
            if ahead is None:
                yield {param: _pin_or_pageable(cpu) for param, cpu in self.cpu_param_dict.items()}
                return
            staged = {}
            for param, cpu in self.cpu_param_dict.items():
                moved = ahead.copy(cpu)
                staged[param] = _pin_or_pageable(cpu) if moved is None else moved
            if not self.non_blocking:
                # diffusers' first forward relies on blocking copies, the read-ahead's never are
                self.stream.synchronize()
            yield staged

        group_cls._pinned_memory_tensors = _pinned_memory_tensors
    return True


PIN_TOP_GROUP_ENV = "UNSLOTH_DIFFUSION_PIN_TOP_GROUP"
# read-only: diffusers leaves the top-level group's cpu_param_dict empty
TOP_GROUP_HOST_ATTR = "_unsloth_top_host"


TOP_GROUP_GGUF_ENV = "UNSLOTH_DIFFUSION_TOP_GROUP_GGUF"


def _top_group_tensor_ok(t: Any) -> bool:
    """Plain tensors and GGUFParameter (a ``.data`` re-point keeps its quant type); other subclasses keep diffusers' path."""
    import torch

    if type(t) in (torch.Tensor, torch.nn.Parameter):
        return True
    gguf = _gguf_parameter_class()
    return gguf is not None and type(t) is gguf and not _env_off(TOP_GROUP_GGUF_ENV)


def _pin_top_level_group(
    module: Any,
    logger: Any = None,
    pinned_mib: Optional[list] = None,
    device: Any = None,
) -> bool:
    """Onloads from one pinned host copy, async; skipped for torchao weights (not re-pointable) and when the copy does not fit pinnable host RAM.
    ``device``: the group's onload target (None: the current device)."""
    if (os.environ.get(PIN_TOP_GROUP_ENV) or "").strip().lower() in ("0", "off", "false", "no"):
        return False
    if not host_pinning_allowed(device):
        return False
    try:
        import torch
        from diffusers.hooks import group_offloading as go

        registry = getattr(module, "_diffusers_hook", None)
        get_hook = getattr(registry, "get_hook", None)
        hook = (
            get_hook(getattr(go, "_GROUP_OFFLOADING", "group_offloading"))
            if callable(get_hook)
            else None
        )
        group = getattr(hook, "group", None)
        if (
            group is None
            or getattr(group, "stream", None) is not None
            or getattr(group, "offload_to_disk_path", None)
            or getattr(getattr(group, "onload_device", None), "type", None) != "cuda"
            or getattr(group, "_unsloth_pinned_top", False)
            or getattr(group, "_unsloth_top_no_copy_back", False)
        ):
            return False
        tensors: list = []
        seen: set = set()
        for tensor in (
            [p for m in group.modules for p in m.parameters()]
            + [b for m in group.modules for b in m.buffers()]
            + list(group.parameters or [])
            + list(group.buffers or [])
        ):
            if id(tensor) not in seen:
                seen.add(id(tensor))
                tensors.append(tensor)
        from . import diffusion_go_compat as go_compat

        is_torchao = go_compat.is_wrapper_fn(go)
        if not tensors or (callable(is_torchao) and any(is_torchao(t) for t in tensors)):
            return False
        if any(not _top_group_tensor_ok(t) for t in tensors):
            return False
        # the user's "pin nothing" override wins, as on every other streamed path
        if str(os.environ.get(GROUP_OFFLOAD_PIN_ENV, "")).strip().lower() in (
            "0",
            "off",
            "false",
            "no",
        ):
            return False
        # per tensor rounded to a power of two, like torch's pinned allocator (and _module_host_mib)
        need_mib = sum(
            1 << (int(t.numel()) * int(t.element_size()) - 1).bit_length()
            for t in tensors
            if int(t.numel()) * int(t.element_size()) > 0
        ) // (1024 * 1024)
        budget = None if _pinned_memory_capped() else _pin_budget_mib()
        # on the running total the encoders and torchao denoisers already pinned (or will, deferred) count against
        already = pinned_mib[0] if pinned_mib else 0
        if budget is None or already + need_mib > budget:
            return False
        host = {
            t: (t.data if t.data.device.type == "cpu" else t.data.cpu()).pin_memory()
            for t in tensors
        }
        device = group.onload_device
        from .diffusion_offload_prefetch import _pin_or_pageable

        def onload_() -> None:
            for tensor, pinned in list(host.items()):
                current = tensor.data
                if current.device.type == "cpu" and current.data_ptr() != pinned.data_ptr():
                    # replaced while offloaded (a .to() conversion, an adapter fused on the host): re-pin what is there now
                    pinned = _pin_or_pageable(current)
                    host[tensor] = pinned
                tensor.data = pinned.to(device, non_blocking = True)

        def offload_() -> None:
            for tensor, pinned in host.items():
                tensor.data = pinned

        disable = getattr(getattr(torch, "compiler", None), "disable", None)
        if callable(disable):
            onload_, offload_ = disable(onload_), disable(offload_)
        offload_()
        group.onload_ = onload_
        group.offload_ = offload_
        group._unsloth_pinned_top = True
        # capture_refusal keeps streamed CUDA graphs off for GGUF: their pool starved a 6 GiB T4 decode
        gguf = _gguf_parameter_class()
        group._unsloth_top_gguf = gguf is not None and any(type(t) is gguf for t in tensors)
        setattr(group, TOP_GROUP_HOST_ATTR, host)
        if pinned_mib is not None:
            pinned_mib[0] = already + need_mib
        if logger is not None:
            logger.info(
                "diffusion.memory: %s top-level weights (%d MiB) onload from a pinned copy, no copy back",
                type(module).__name__,
                need_mib,
            )
        return True
    except Exception as exc:  # noqa: BLE001 - diffusers keeps its own (slower) path
        if logger is not None:
            logger.debug("diffusion.memory: top-level group left as diffusers built it (%s)", exc)
        return False


def _skip_top_level_copy_back(module: Any, logger: Any = None) -> bool:
    """Fallback when ``_pin_top_level_group`` cannot pin: offload re-points to the group's existing host tensors
    instead of copying the (inference-constant) weights back on the compute stream. Same kill switch as the pinned path."""
    if (os.environ.get(PIN_TOP_GROUP_ENV) or "").strip().lower() in ("0", "off", "false", "no"):
        return False
    try:
        import torch
        from diffusers.hooks import group_offloading as go

        registry = getattr(module, "_diffusers_hook", None)
        get_hook = getattr(registry, "get_hook", None)
        hook = (
            get_hook(getattr(go, "_GROUP_OFFLOADING", "group_offloading"))
            if callable(get_hook)
            else None
        )
        group = getattr(hook, "group", None)
        if (
            group is None
            or getattr(group, "stream", None) is not None
            or getattr(group, "offload_to_disk_path", None)
            or getattr(getattr(group, "onload_device", None), "type", None) != "cuda"
            or getattr(group, "_unsloth_pinned_top", False)
            or getattr(group, "_unsloth_top_no_copy_back", False)
        ):
            return False
        tensors: list = []
        seen: set = set()
        for tensor in (
            [p for m in group.modules for p in m.parameters()]
            + [b for m in group.modules for b in m.buffers()]
            + list(group.parameters or [])
            + list(group.buffers or [])
        ):
            if id(tensor) not in seen:
                seen.add(id(tensor))
                tensors.append(tensor)
        from . import diffusion_go_compat as go_compat

        is_torchao = go_compat.is_wrapper_fn(go)
        if not tensors or (callable(is_torchao) and any(is_torchao(t) for t in tensors)):
            return False
        if any(not _top_group_tensor_ok(t) for t in tensors):
            return False
        host = {t: (t.data if t.data.device.type == "cpu" else t.data.cpu()) for t in tensors}
        device = group.onload_device

        def onload_() -> None:
            for tensor, cpu in list(host.items()):
                current = tensor.data
                if current.device.type == "cpu" and current.data_ptr() != cpu.data_ptr():
                    # replaced while offloaded (a .to() conversion, an adapter fused on the host): upload that instead
                    cpu = current
                    host[tensor] = cpu
                tensor.data = cpu.to(device)

        def offload_() -> None:
            for tensor, cpu in host.items():
                tensor.data = cpu

        disable = getattr(getattr(torch, "compiler", None), "disable", None)
        if callable(disable):
            onload_, offload_ = disable(onload_), disable(offload_)
        offload_()
        group.onload_ = onload_
        group.offload_ = offload_
        group._unsloth_top_no_copy_back = True
        setattr(group, TOP_GROUP_HOST_ATTR, host)
        if logger is not None:
            logger.info(
                "diffusion.memory: %s top-level weights (%d MiB) not pinnable here; offload re-points to the host "
                "copy instead of copying them back",
                type(module).__name__,
                sum(int(t.numel()) * int(t.element_size()) for t in tensors) >> 20,
            )
        return True
    except Exception as exc:  # noqa: BLE001 - diffusers keeps its own path
        if logger is not None:
            logger.debug(
                "diffusion.memory: top-level group copy-back left as diffusers built it (%s)", exc
            )
        return False


def _rocm_klein_stream_pins(pipe: Any, device: Any) -> bool:
    import torch
    from .diffusion_pinned_arena import pin_arena_enabled
    from .rocm_bf16 import _device_gfx_arch

    return (
        sys.platform.startswith("linux")
        and is_rocm_torch(torch)
        and not _env_off("UNSLOTH_ROCM_KLEIN_STREAM_PINS")
        and not _env_off(PARTIAL_ENCODER_PIN_ENV)
        and not _env_off(PARTIAL_RESIDENT_ENV)
        and pin_arena_enabled()
        and _device_gfx_arch(torch, device.index) == "gfx1200"
        and type(pipe.transformer).__name__ == "Flux2Transformer2DModel"
        and getattr(pipe.transformer, "inner_dim", None) == 3072
        and _denoiser_is_dense_bf16(pipe)
        and type(getattr(pipe, "text_encoder", None)).__name__ == "Qwen3ForCausalLM"
        and getattr(pipe.text_encoder, "dtype", None) == torch.bfloat16
        and not _torchao_weight_classes(pipe.text_encoder)
        and not _holds_fp8_stored(pipe.text_encoder)
    )


def _pin_rocm_klein_groups(
    dit: list,
    encoder: list,
    cap: int,
    logger: Any = None,
) -> None:
    """Streamed groups pin first; resident encoder groups follow in reverse, the order decode releases them."""
    import torch
    from .diffusion_pinned_arena import PinnedArena, arena_reserved_bytes, packable_bytes

    try:
        groups = [g for g in dit + encoder if not getattr(g, "_unsloth_resident", False)]
        groups.extend(g for g in reversed(encoder) if getattr(g, "_unsloth_resident", False))
        rows = [
            (g.cpu_param_dict, t)
            for g in groups
            if getattr(g, "stream", None) is not None
            for t, src in g.cpu_param_dict.items()
            if type(src) is torch.Tensor
            and src.device.type == "cpu"
            and src.is_contiguous()
            and src.numel()
            and not src.dtype.is_complex
            and not src.is_pinned()
        ]
        lo, hi = 0, len(rows)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if arena_reserved_bytes(cpu[t] for cpu, t in rows[:mid]) <= cap:
                lo = mid
            else:
                hi = mid - 1
        rows = rows[:lo]
        arena = PinnedArena(expected_bytes = packable_bytes(cpu[t] for cpu, t in rows))
        for cpu, t in rows:
            src = cpu[t]
            pinned = arena.pin_plain(src)
            cpu[t] = pinned
            if t.device.type == "cpu" and t.data_ptr() == src.data_ptr():
                t.data = pinned
        if logger is not None:
            logger.info(
                "diffusion.memory: ROCm klein streamed weights first, %d MiB pinned in %d MiB of slabs",
                arena.payload_bytes >> 20,
                arena.reserved_bytes >> 20,
            )
    except Exception as exc:  # noqa: BLE001
        if logger is not None:
            logger.warning(
                "diffusion.memory: ROCm klein pin stopped (%s), rest pins at upload", exc
            )


def _apply_group_offload(
    pipe: Any,
    device: str,
    logger: Any,
    *,
    stream_text_encoders: bool = False,
    stream_transformer: bool = True,
    background_pin: Optional[bool] = None,
    resident_transformer_mib: Optional[int] = None,
    resident_text_encoder_mib: Optional[int] = None,
    denoiser: str = "transformer",
    parked: Optional[tuple[int, tuple[str, ...]]] = None,
) -> bool:
    """Streams transformer blocks in groups; encoders stay resident unless stream_text_encoders is set; returns False on any failure, caller falls back.
    ``denoiser="unet"`` streams leaf by leaf (UNet blocks are too coarse for groups). ``parked`` = (ordinal, names):
    those components go resident on that card instead (diffusion_multigpu.park_beside_stream), never hooked here."""
    transformer = getattr(pipe, denoiser, None)
    if transformer is None:
        return False
    if not stream_transformer and not stream_text_encoders:
        return False
    if _any_layer_split(pipe):
        from .diffusion_layer_split_plan import undo_layer_split
        undo_layer_split(pipe)
        if logger is not None:
            logger.info("diffusion.memory: removed the layer split before applying group offload")
    installed = 0
    # every component's torch forward hooks before this call: an OOM after hooks exist unwinds to this state
    hook_snapshots: list = []
    grouped_before: set = set()
    try:
        import inspect

        import torch
        from diffusers.hooks import apply_group_offloading

        install_group_offload_buffer_restore()
        install_group_offload_hooks_eager()
        hook_snapshots = [
            (comp, _module_forward_hook_ids(comp))
            for comp in (getattr(pipe, "components", {}) or {}).values()
            if isinstance(comp, torch.nn.Module)
        ]
        grouped_before = {id(comp) for comp, _ in hook_snapshots if _has_offload_groups(comp)}

        # Dual-DiT pipelines (Ideogram 4): second DiT is as large as the first, so stream all DiTs.
        streamed: dict[str, Any] = {}
        if stream_transformer and denoiser != "transformer":
            streamed[denoiser] = transformer
        elif stream_transformer:
            streamed["transformer"] = transformer
            for extra in ("transformer_2", "unconditional_transformer"):
                module = getattr(pipe, extra, None)
                if isinstance(module, torch.nn.Module):
                    streamed[extra] = module
        onload = torch.device(device)
        parked_names: tuple[str, ...] = ()
        if parked is not None:
            from .diffusion_multigpu import park_beside_stream
            parked_names = park_beside_stream(
                pipe,
                primary = onload,
                secondary_ordinal = int(parked[0]),
                names = tuple(n for n in parked[1] if n not in streamed),
                logger = logger,
            )
        # Encoders stream separately from DiTs, in their own dict so the resident placement loop skips them.
        streamed_encoders: dict[str, Any] = {}
        if stream_text_encoders:
            # Encoders run once before step 0, so stream them; match components by name prefix text_encoder.
            for name, comp in getattr(pipe, "components", {}).items():
                if (
                    name.startswith("text_encoder")
                    and name not in parked_names
                    and isinstance(comp, torch.nn.Module)
                ):
                    merge_tied_token_tables(comp)
                    streamed_encoders[name] = comp
        # overlap H2D copies with compute; a stream makes diffusers pin, so not on an integrated GPU
        use_stream = onload.type == "cuda" and host_pinning_allowed(onload)
        gkwargs: dict[str, Any] = {
            "onload_device": onload,
            "offload_device": torch.device("cpu"),
            "offload_type": "block_level",
            "num_blocks_per_group": DEFAULT_GROUP_BLOCKS,
            "use_stream": use_stream,
        }
        if denoiser != "transformer":
            gkwargs["offload_type"] = "leaf_level"
            gkwargs.pop("num_blocks_per_group")
        # Gated on the signature so older diffusers still works.
        _params = inspect.signature(apply_group_offloading).parameters
        if use_stream:
            if "non_blocking" in _params:
                gkwargs["non_blocking"] = True
            if "record_stream" in _params:
                gkwargs["record_stream"] = True
        # background_pin: applied unpinned; a _GroupPinner pins it once the load commits (start_background_pins).
        if background_pin is None:
            background_pin = bool(getattr(pipe, _BACKGROUND_PIN_REQUEST_ATTR, False))
        defer = (
            background_pin
            and use_stream
            and "low_cpu_mem_usage" in _params
            and _background_pin_enabled(onload)
        )
        # up-front pins pack into slabs (_apply_group_offloading_packed); deferred ones too on native Windows
        pin_mib = _deferred_pin_mib if defer else _module_pin_mib
        # Power-of-two pricing read Wan's 12.5 GiB UMT5 as 17 GiB, so it never pinned on 31-51 GiB hosts.
        exact_defer = defer and _video_exact_pins(pipe, onload, logger)
        if exact_defer:
            _host_price = pin_mib

            def pin_mib(module: Any) -> int:
                if _torchao_weight_classes(module):
                    return _host_price(module)
                return _module_offload_registered_mib(module)

        # Image loads: only the streamed encoders defer (registered pins, priced at weight bytes); torchao ones cannot.
        encoders_defer = (
            not defer
            and stream_text_encoders
            and use_stream
            and "low_cpu_mem_usage" in _params
            and _encoder_background_pin_wanted(pipe, onload)
        )

        def _encoder_defers(module: Any) -> bool:
            return encoders_defer and not _torchao_weight_classes(module)

        # slabs (Windows) keep the up-front pin's price and pin an encoder whole or not at all
        encoder_prefixes = encoders_defer and not _encoder_slab_pins()

        def enc_pin_mib(module: Any) -> int:
            if encoder_prefixes and _encoder_defers(module):
                return _module_registered_mib(module)
            return pin_mib(module)

        pin_streamed = (True, True)
        dit_pin_mib = 0
        partial_dits = False
        # A torchao denoiser beside resident encoders keeps its up-front pin: its planner already checked the host RAM.
        if (
            stream_text_encoders
            or getattr(pipe, _PARTIAL_PIN_ATTR, False)
            or (use_stream and not any(_torchao_weight_classes(m) for m in streamed.values()))
        ) and "low_cpu_mem_usage" in _params:
            # The streamed path PINS every offloaded parameter in host RAM when a copy stream is in use (diffusers
            # group_offloading `_init_cpu_param_dict`), which is a fine trade when group offload was already the plan.
            # Pin only what host RAM covers (unbounded pinning hurt #8188); unpinned re-pins on every onload.
            dit_pin_mib = sum(pin_mib(m) for m in streamed.values())
            partial_dits = (
                use_stream
                and not defer
                and _mark_partial_denoiser_pins(
                    pipe, streamed.values(), onload, resident_transformer_mib
                )
            )
            if partial_dits:
                dit_pin_mib = _partial_pin_share_mib(streamed.values(), resident_transformer_mib)
                dit_pin_mib += _first_render_reserve_mib(pipe)
            pin_streamed = _streamed_pin_plan(
                dit_pin_mib,
                sum(enc_pin_mib(m) for m in streamed_encoders.values()),
                logger,
                device = onload,
                commit_credit_mib = 0 if streamed_encoders else _mapped_commit_mib(streamed.values()),
            )
            if partial_dits:
                # an encoder pinned whole has no cap: without room for the first picture too it pins a capped prefix
                room = pin_streamed[0] or not _first_render_reserve_mib(pipe)
                pin_streamed = (False, pin_streamed[1] and room)
            gkwargs["low_cpu_mem_usage"] = not pin_streamed[0]
        small_host = bool(getattr(pipe, "_unsloth_small_host", None))
        if small_host and "low_cpu_mem_usage" in _params:
            # pinning would copy the small-host route's memory-mapped bytes back into host RAM
            pin_streamed = (False, False)
            gkwargs["low_cpu_mem_usage"] = True
        klein_pins = (
            pin_streamed == (True, False)
            and use_stream
            and not defer
            and not encoders_defer
            and parked is None
            and resident_transformer_mib
            and resident_text_encoder_mib
            and list(streamed) == ["transformer"]
            and list(streamed_encoders) == ["text_encoder"]
            and _rocm_klein_stream_pins(pipe, onload)
        )
        if klein_pins:
            gkwargs["low_cpu_mem_usage"] = True
        encoder_cap_mib = 0
        late_prefix = (
            defer
            and _video_late_prefix(pipe, onload, exact_defer)
            and stream_text_encoders
            and not pin_streamed[1]
            and not small_host
            and not _env_off(PARTIAL_ENCODER_PIN_ENV)
        )
        if late_prefix and logger is not None:
            logger.info(
                "diffusion.memory: streamed encoders pin the prefix of their offload groups that fits the host RAM "
                "free when the load returns"
            )
        late_image = False
        if encoder_prefixes and stream_text_encoders and not pin_streamed[1] and not small_host:
            encoder_cap_mib = _streamed_pin_leftover_mib(
                dit_pin_mib, pin_streamed[0] or partial_dits, onload
            )
            # only an encoder that can defer takes it (not torchao weights, not a pipe with none)
            late_image = _late_image_encoder_pin_enabled(small_host) and any(
                _encoder_defers(m) for m in streamed_encoders.values()
            )
            if late_image and logger is not None:
                logger.info(
                    "diffusion.memory: streamed encoders pin the prefix of their offload groups that fits the host RAM "
                    "free once the load has placed the denoiser (%d MiB would fit now)",
                    encoder_cap_mib,
                )
            elif encoder_cap_mib and logger is not None:
                logger.info(
                    "diffusion.memory: streamed encoders pin a %d MiB prefix of their offload groups in the background",
                    encoder_cap_mib,
                )
        if defer or encoders_defer:
            install_group_pin_wait()
        # Run-once companions (LTX-2) stream leaf by leaf; on the card only while they run.
        companions = group_run_once_companions(
            pipe, stream_transformer = stream_transformer, use_stream = use_stream
        )
        companions = {
            n: m
            for n, m in companions.items()
            if n not in streamed and n not in streamed_encoders and n not in parked_names
        }
        companions_pinned = False
        if companions and "low_cpu_mem_usage" in _params:
            companions_pinned = not small_host and _run_once_companions_pin(
                sum(pin_mib(m) for m in streamed.values()),
                (
                    sum(enc_pin_mib(m) for m in streamed_encoders.values())
                    if stream_text_encoders and pin_streamed[1]
                    else 0
                ),
                sum(pin_mib(m) for m in companions.values()),
                onload,
            )
        # Place companions BEFORE group hooks: a companion OOM then leaves no hooks, and
        # diffusers rejects enable_model_cpu_offload once group hooks exist.
        for name, comp in getattr(pipe, "components", {}).items():
            if (
                name in streamed
                or name in streamed_encoders
                or name in companions
                or name in parked_names
            ):
                continue
            if isinstance(comp, torch.nn.Module):
                comp.to(onload)
        # Encoders the plan pins count against the same budget as any torchao denoiser pinned below.
        pinned_mib = [
            sum(enc_pin_mib(m) for m in streamed_encoders.values())
            if stream_text_encoders and pin_streamed[1]
            else encoder_cap_mib
        ]
        pinned_mib[0] += _first_render_reserve_mib(pipe)
        defer_dit_pin = False
        for module in streamed.values():
            # torchao weights need their up-front pin (lazy pinning refuses them), so they never defer.
            if (
                defer
                and not gkwargs.get("low_cpu_mem_usage", False)
                and not _torchao_weight_classes(module)
            ):
                apply_group_offloading(
                    module,
                    **_with_dict_block_modules(
                        apply_group_offloading, module, {**gkwargs, "low_cpu_mem_usage": True}
                    ),
                )
                _defer_pinning(pipe, module, onload, logger)
            else:
                _apply_group_offloading_packed(
                    apply_group_offloading,
                    module,
                    _torchao_group_offload_kwargs(module, gkwargs, pinned_mib),
                    logger,
                )
                if (
                    (not defer or not stream_text_encoders)
                    and gkwargs.get("low_cpu_mem_usage", False)
                    and _late_denoiser_pin_enabled(module, use_stream, onload)
                    and _defer_late_denoiser_pin(pipe, module, onload, logger)
                ):
                    defer_dit_pin = True
            installed += 1
            if use_stream and not _pin_top_level_group(module, logger, pinned_mib, device = onload):
                _skip_top_level_copy_back(module, logger)
            if use_stream and gkwargs.get("record_stream"):
                install_group_prefetch(module, onload, logger)
        if resident_transformer_mib:
            room = int(resident_transformer_mib)
            for module in streamed.values():
                room -= _keep_groups_resident(
                    module, room, onload, logger, last = _cond_blocks_last(module, onload)
                )
        if defer_dit_pin:
            install_group_pin_wait()
            if logger is not None:
                logger.info(
                    "diffusion.memory: streamed denoiser groups pin the prefix that fits the host RAM free once the "
                    "load returns, before the encoders"
                )
        # Encoders after the DiTs, one by one, failures absorbed: a refusing encoder stays resident
        # since hooks already exist. Leaf level: encoders are not uniform block stacks.
        ekwargs = {k: v for k, v in gkwargs.items() if k != "num_blocks_per_group"}
        ekwargs["offload_type"] = "leaf_level"
        if "low_cpu_mem_usage" in gkwargs:
            ekwargs["low_cpu_mem_usage"] = not pin_streamed[1]
        transformer_demoted = False
        te_room = int(resident_text_encoder_mib or 0)
        encoder_left_mib = encoder_cap_mib
        for name, module in streamed_encoders.items():
            try:
                whole = not ekwargs.get("low_cpu_mem_usage", False)
                if defer and whole:
                    apply_group_offloading(module, **{**ekwargs, "low_cpu_mem_usage": True})
                    _keep_token_table_on_host(module, logger)
                    _defer_pinning(pipe, module, onload, logger)
                elif late_prefix and use_stream and not _torchao_weight_classes(module):
                    apply_group_offloading(module, **{**ekwargs, "low_cpu_mem_usage": True})
                    _keep_token_table_on_host(module, logger)
                    _defer_pinning(
                        pipe,
                        module,
                        onload,
                        logger,
                        fast = True,
                        byte_cap = _late_image_encoder_pin_cap(pipe, module, onload),
                    )
                elif _encoder_defers(module) and (whole or late_image or encoder_left_mib > 0):
                    apply_group_offloading(module, **{**ekwargs, "low_cpu_mem_usage": True})
                    _keep_token_table_on_host(module, logger)
                    if whole:
                        cap = None
                    elif late_image:
                        cap = _late_image_encoder_pin_cap(pipe, module, onload)
                    else:
                        cap = int(encoder_left_mib) << 20
                    _defer_pinning(
                        pipe, module, onload, logger, fast = True, byte_cap = cap, lazy_resident = True
                    )
                    # the pin rule covers the whole encoder (what streaming it would pin): its resident groups get
                    # a pinned host copy on idle time after the load (start_host_copy_build), never during it
                    module._unsloth_idle_host_copy = bool(
                        whole and keep_resident_encoder_pins_enabled()
                    )
                    if not whole:
                        encoder_left_mib = max(0, encoder_left_mib - _module_registered_mib(module))
                else:
                    _apply_group_offloading_packed(apply_group_offloading, module, ekwargs, logger)
                    _keep_token_table_on_host(module, logger)
                installed += 1
                _pin_vision_embedding_device(module)
                if use_stream and ekwargs.get("record_stream") and not small_host:
                    # leaves are small: stock diffusers is one leaf ahead and waits on the host for every copy
                    from .diffusion_offload_prefetch import (
                        DEFAULT_PREFETCH_DEPTH,
                        MAX_PREFETCH_DEPTH,
                        install_group_prefetch as install_leaf_prefetch,
                        prefetch_depth_override,
                    )

                    # unpinned leaves are pinned as they are copied: WSL2 has room for few at once
                    ahead = (
                        DEFAULT_PREFETCH_DEPTH if _pinned_memory_capped() else MAX_PREFETCH_DEPTH
                    )
                    install_leaf_prefetch(
                        module,
                        onload,
                        logger,
                        depth = prefetch_depth_override() or ahead,
                        carry = False,
                    )
                if te_room > 0:
                    # vision tower last, as on the streaming tier: a text prompt never runs it, an edit streams it once
                    te_room -= _keep_groups_resident(
                        module, te_room, onload, logger, last = _vision_group_test(module)
                    )
                if getattr(pipe, "_unsloth_small_host", None):
                    from .diffusion_small_host import install_encoder_prefetch
                    install_encoder_prefetch(module, onload, logger)
            except Exception as exc:  # noqa: BLE001 -- degrade this encoder, never fail the load
                if not stream_transformer and installed == 0:
                    # Resident encoder here would OOM; fall back to model offload, which rejects partial hooks.
                    _remove_group_offload_hooks(module)
                    raise
                if not stream_transformer and not transformer_demoted:
                    if _pipe_denoisers_hold_torchao(pipe):
                        raise
                    # Model offload is gone once hooks exist: stream the transformer before this encoder goes resident.
                    for dit_name in ("transformer", "transformer_2", "unconditional_transformer"):
                        dit = getattr(pipe, dit_name, None)
                        if isinstance(dit, torch.nn.Module):
                            dkwargs = dict(gkwargs)
                            if "low_cpu_mem_usage" in _params and use_stream:
                                dkwargs["low_cpu_mem_usage"] = True
                            apply_group_offloading(
                                dit,
                                **_with_dict_block_modules(
                                    apply_group_offloading,
                                    dit,
                                    _torchao_group_offload_kwargs(dit, dkwargs, pinned_mib),
                                ),
                            )
                            installed += 1
                    transformer_demoted = True
                    if logger is not None:
                        logger.warning(
                            "diffusion.memory: %s refused group offload on the resident-transformer tier; "
                            "streaming the transformer instead",
                            name,
                        )
                if logger is not None:
                    logger.warning(
                        "diffusion.memory: group offload unavailable for %s (%s); "
                        "keeping it resident",
                        name,
                        exc,
                    )
                # A failed leaf apply may leave partial hooks; resident must mean no hooks.
                _remove_group_offload_hooks(module)
                _drop_deferred_pinning(pipe, module)
                module.to(onload)
        if klein_pins:
            cap_mib = min(dit_pin_mib - pinned_mib[0], _pin_budget_mib() or 0)
            _pin_rocm_klein_groups(
                _offload_groups(transformer),
                _offload_groups(pipe.text_encoder),
                max(0, cap_mib) << 20,
                logger,
            )
        for name, module in companions.items():
            if not companions_pinned:
                if (
                    _companion_widens_from_host(module)
                    and host_pinning_allowed(onload)
                    and _stream_companion_unpinned(module, onload, logger)
                ):
                    installed += 1
                    continue
                # host RAM short: resident, as before (streaming them unpinned costs more than it frees here)
                module.to(onload)
                continue
            ckwargs = {k: v for k, v in gkwargs.items() if k != "num_blocks_per_group"}
            ckwargs["offload_type"] = "leaf_level"
            try:
                if "low_cpu_mem_usage" in _params:
                    # a deferred pin applies unpinned, the background pinner pins it once the load commits
                    ckwargs["low_cpu_mem_usage"] = defer
                if defer:
                    apply_group_offloading(module, **ckwargs)
                    _defer_pinning(pipe, module, onload, logger)
                else:
                    _apply_group_offloading_packed(apply_group_offloading, module, ckwargs, logger)
                installed += 1
                if logger is not None:
                    logger.info(
                        "diffusion.memory: streaming %s (%d MiB, pinned) leaf by leaf under group offload: run once "
                        "before step 0, off the card for the denoise and the decode",
                        type(module).__name__,
                        _module_host_mib_on_cpu(module),
                    )
            except Exception as exc:  # noqa: BLE001 -- resident as before, never fail the load
                if logger is not None:
                    logger.warning(
                        "diffusion.memory: group offload unavailable for %s (%s); keeping it resident",
                        name,
                        exc,
                    )
                _remove_group_offload_hooks(module)
                _drop_deferred_pinning(pipe, module)
                module.to(onload)
        return True
    except Exception as exc:  # noqa: BLE001 - fall back to whole-module offload
        if parked is not None:
            from .diffusion_multigpu import unpark_components
            unpark_components(pipe)  # every fallback below places the components on the primary
        # apply_group_offloading can raise after hooking part of a module, before ``installed`` counts it
        if not installed and any(
            id(comp) not in grouped_before and _has_offload_groups(comp)
            for comp, _ in hook_snapshots
        ):
            installed = 1
        if installed and _is_oom(exc) and _unwind_group_offload(pipe, hook_snapshots, logger):
            # An OOM after hooks exist unwinds them, so a lower-residency retry can run.
            installed = 0
        if installed:
            # Partial group-offload hooks make enable_model_cpu_offload reject the pipe; raise the real failure.
            if logger is not None:
                logger.warning(
                    "diffusion.memory: group offload failed after installing hooks on %d "
                    "module(s) (%s); cannot fall back to whole-module offload",
                    installed,
                    exc,
                )
            raise
        _set_group_offload_failure(pipe, exc)
        if logger is not None:
            logger.warning(
                "diffusion.memory: group offload failed (%s); falling back to "
                "whole-module offload",
                exc,
            )
        return False


def stream_text_encoders_onto(
    pipe: Any,
    device: Any,
    logger: Any = None,
) -> list[str]:
    """Leaf-level group offload of every ``text_encoder*`` onto ``device`` and nothing else: the denoisers and the other
    components are not touched (a layer split places them; ``_apply_group_offload`` would move every unstreamed
    component onto one card). A text encoder runs once, before step 0, so it pages in for that encode. Returns the
    streamed names; raises (with this call's hooks removed) when an encoder refuses, and the caller falls back."""
    import inspect

    import torch
    from diffusers.hooks import apply_group_offloading

    install_group_offload_buffer_restore()
    install_group_offload_hooks_eager()
    onload = torch.device(device)
    use_stream = onload.type == "cuda" and host_pinning_allowed(onload)
    kwargs: dict[str, Any] = {
        "onload_device": onload,
        "offload_device": torch.device("cpu"),
        "offload_type": "leaf_level",
        "use_stream": use_stream,
    }
    params = inspect.signature(apply_group_offloading).parameters
    if use_stream:
        if "non_blocking" in params:
            kwargs["non_blocking"] = True
        if "record_stream" in params:
            kwargs["record_stream"] = True
    encoders = {
        str(n): m
        for n, m in (getattr(pipe, "components", {}) or {}).items()
        if str(n).startswith("text_encoder") and isinstance(m, torch.nn.Module)
    }
    if "low_cpu_mem_usage" in params:
        pin = _streamed_pin_plan(
            0, sum(_module_pin_mib(m) for m in encoders.values()), logger, device = onload
        )
        kwargs["low_cpu_mem_usage"] = not pin[1]
    done: list[str] = []
    try:
        for name, module in encoders.items():
            module.to("cpu")
            done.append(name)
            _apply_group_offloading_packed(apply_group_offloading, module, kwargs, logger)
            _pin_vision_embedding_device(module)
    except Exception:
        for name in done:
            _remove_group_offload_hooks(encoders[name])
        raise
    if logger is not None and done:
        logger.info(
            "diffusion.memory: streaming %s onto %s for the encode", ", ".join(done), onload
        )
    return done


# Generate-time activation guard. The load-time plan cannot know the output resolution: a model is loaded once and
# then generates at whatever size the sliders say, so ``_plan_memory`` budgets the 1024x1024 default. That is the
# right call for PLACEMENT, but it means a request for a much larger frame is never checked against anything, so this
# re-checks per generation with the real dimensions. Opt-in escape hatch, mirroring the load-time one: the activation
# estimate is coarse, so an operator who believes it is wrong keeps a way through. Also sent per request
# (``allow_oversized``): a desktop install has no terminal.
OVERSIZED_GENERATE_ENV = "UNSLOTH_DIFFUSION_ALLOW_OVERSIZED_GENERATE"

# Must match the Images page setting label (frontend memory-refusal.ts).
OVERSIZED_GENERATE_SETTING_LABEL = "Allow oversized generations"

# Exposed through CORS in main.py: the desktop app is cross-origin (tauri://localhost).
IMAGE_REFUSAL_HEADER = "X-Unsloth-Refusal"
IMAGE_REFUSAL_MEMORY_ESTIMATE = "memory-estimate"

ACTIVATION_RUN = "run"
ACTIVATION_TILE = "tile"
ACTIVATION_REFUSE = "refuse"

# Denoiser MiB per output megapixel per image; linear only for sub-quadratic (flash / mem-efficient) attention.
DENOISE_MIB_PER_MEGAPIXEL = 1024

DEFAULT_VAE_TILE_SIDE = 1024


class ImageActivationShortfallError(ValueError):
    """This generation's activations cannot fit the free device budget.

    A ValueError subclass so ``/images/generate``'s existing mapping still turns it into a 400
    with the reason. The distinct type is what lets the OpenAI-compatible route, whose boundary
    sanitises every other exception into a bare 500, recognise the one message here that is
    written FOR the caller and hand it back instead of "Image generation failed." The Images page
    recognises it too (the route tags the 400), so it can offer a retry with the override.
    """


@dataclass(frozen = True)
class ImageActivationVerdict:
    """Generate-time guard decision (MiB figures); ACTIVATION_TILE = tile and slice the VAE for this call."""

    action: str
    message: Optional[str] = None
    needed_mib: Optional[int] = None
    tiled_needed_mib: Optional[int] = None
    budget_mib: Optional[int] = None
    overridden: bool = False


def _oversized_generate_override() -> bool:
    return os.environ.get(OVERSIZED_GENERATE_ENV, "").strip().lower() in ("1", "true", "yes", "on")


def vae_tile_side(vae: Any) -> Optional[int]:
    """The pixel side a VAE tiles at, or None when it cannot tile at all."""
    if vae is None or not callable(getattr(vae, "enable_tiling", None)):
        return None
    decode_side = getattr(vae, "_unsloth_decode_tile_side", None)
    if isinstance(decode_side, int) and not isinstance(decode_side, bool) and decode_side > 0:
        # diffusion_vae_tiling decodes in wider tiles than the attributes
        return max(64, min(4096, decode_side))
    sides: list[int] = []
    for attr in ("tile_sample_min_size", "tile_sample_min_height", "tile_sample_min_width"):
        value = getattr(vae, attr, None)
        values = value if isinstance(value, (list, tuple)) else (value,)
        for item in values:
            if isinstance(item, bool):
                continue
            try:
                side = int(item)
            except (TypeError, ValueError):
                continue
            if side > 0:
                sides.append(side)
    if not sides:
        return DEFAULT_VAE_TILE_SIDE
    return max(64, min(4096, max(sides)))


def vae_can_slice(vae: Any) -> bool:
    if vae is None:
        return False
    return bool(getattr(vae, "use_slicing", False)) or callable(
        getattr(vae, "enable_slicing", None)
    )


def vae_is_sliced(vae: Any) -> bool:
    if vae is None:
        return False
    return bool(getattr(vae, "use_slicing", callable(getattr(vae, "enable_slicing", None))))


def engage_vae_tiling_for_call(pipe: Any, logger: Any = None) -> Optional[Callable[[], None]]:
    """Tile and slice ``pipe``'s VAE for one generation; returns the undo, or None if nothing changed."""
    return engage_vae_tiling(pipe, logger = logger)[0]


def engage_vae_tiling(pipe: Any, logger: Any = None) -> tuple[Optional[Callable[[], None]], bool]:
    """``engage_vae_tiling_for_call`` plus whether tiling is actually on (``enable_tiling()`` may fail)."""
    vae = getattr(pipe, "vae", None)
    if vae is None:
        return None, False
    tiled = bool(getattr(vae, "use_tiling", False))
    undo: list[str] = []
    for flag, enable, disable in (
        ("use_tiling", "enable_tiling", "disable_tiling"),
        ("use_slicing", "enable_slicing", "disable_slicing"),
    ):
        if bool(getattr(vae, flag, False)):
            continue
        fn = getattr(vae, enable, None)
        if not callable(fn):
            continue
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - a VAE saver is an optimisation, never fatal
            if logger is not None:
                logger.warning("diffusion.memory: %s() failed: %s", enable, exc)
            continue
        undo.append(disable)
        if enable == "enable_tiling":
            tiled = bool(getattr(vae, flag, True))
    if not undo:
        return None, tiled

    def _restore() -> None:
        for method in undo:
            fn = getattr(vae, method, None)
            if not callable(fn):
                continue
            try:
                fn()
            except Exception as exc:  # noqa: BLE001 - restoring is best-effort
                if logger is not None:
                    logger.warning("diffusion.memory: %s() failed: %s", method, exc)

    return _restore, tiled


def _family_activation_multiplier(family: Optional[str]) -> float:
    fam = (family or "").lower()
    multiplier = 1.0
    if "edit" in fam:
        multiplier *= 1.35
    if "turbo" in fam or "distilled" in fam or "schnell" in fam:
        multiplier *= 0.85
    return multiplier


# Tile side each family's measured tiled decode used (``_MEASURED_IMAGE_ACTIVATION_MIB``); others tile at the default.
_MEASURED_TILED_DECODE_SIDE: dict[str, int] = {"qwen-image-2.1": 512}


def _measured_tiled_decode_side(family: Optional[str]) -> int:
    # The generate guard passes the load's variant hint (family name, then file / repo / base, space-joined).
    parts = str(family or "").lower().split()
    fam = parts[0] if parts else ""
    for name, side in _MEASURED_TILED_DECODE_SIDE.items():
        if fam == name or fam.startswith(name + "-"):
            return side
    return DEFAULT_VAE_TILE_SIDE


def estimate_tiled_image_runtime_mib(
    *,
    width: Optional[int],
    height: Optional[int],
    batch_size: int = 1,
    family: Optional[str] = None,
    condition_pixels: int = 0,
    tile_side: Optional[int] = None,
    vae_sliced: bool = False,
    measured: Optional["CalibratedImageActivation"] = None,
    denoise_mib: Optional[int] = None,
    controlnet_mib: int = 0,
) -> int:
    """Per-call MiB with the VAE tiled: max(one-tile decode, denoiser); unsliced tiles carry the whole batch.
    ``denoise_mib``: a token-priced denoise for this request (``flux3_conditioned_denoise_mib``), which may only lower
    the flat denoise term, never raise it.
    Invalid under the SDPA math fallback, whose score matrix grows with the square of the tokens. ``measured``: the
    family's measured row the placement was sized from; its tiled decode (taken at 1024x1024 with the family's measured
    tile side, scaled by tile area)
    caps the flat one-tile figure, which prices a 1024 px DiT VAE tile like a U-Net's whole render."""
    w = max(64, int(width or DEFAULT_IMAGE_WIDTH))
    h = max(64, int(height or DEFAULT_IMAGE_HEIGHT))
    batch = max(1, int(batch_size or 1))
    cond = max(0, int(condition_pixels or 0))
    side = int(tile_side or DEFAULT_VAE_TILE_SIDE)
    megapixel = float(DEFAULT_IMAGE_WIDTH * DEFAULT_IMAGE_HEIGHT)
    vae_batch = 1 if vae_sliced else batch
    vae = estimate_image_runtime_mib(
        width = min(w, side),
        height = min(h, side),
        batch_size = vae_batch,
        family = family,
    )
    if measured is not None:
        cal_side = min(DEFAULT_IMAGE_WIDTH, _measured_tiled_decode_side(family))
        tile_scale = max(0.25, min(w, side) * min(h, side) * vae_batch / float(cal_side * cal_side))
        vae = min(vae, max(1024, int(measured.tiled_decode_mib * tile_scale)))
    denoise = batch * (
        DENOISE_MIB_PER_MEGAPIXEL * (w * h / megapixel) * _family_activation_multiplier(family)
        + 8192 * (cond / megapixel)
    )
    if denoise_mib is not None and int(denoise_mib) > 0:
        denoise = min(denoise, int(denoise_mib))
    denoise += max(0, int(controlnet_mib or 0))  # already for the whole batch
    return max(1024, vae, int(denoise))


def _activation_refusal_message(
    *,
    width: int,
    height: int,
    batch: int,
    total_mib: int,
    overhead_mib: int,
    budget_mib: int,
    free_mib: int,
    source_driven: bool,
    condition_pixels: int,
    tiled: bool,
    controlnet: bool = False,
    calibrated: bool = False,
) -> str:
    batch_note = f" at a batch of {batch}" if batch > 1 else ""
    cond_note = (
        " with ControlNet" if controlnet else " with its input images" if condition_pixels else ""
    )
    if source_driven:
        remedy = (
            "Upload a smaller source image (this workflow takes its output size from the image, "
            "not the Resolution setting)"
        )
    else:
        remedy = "Generate at a smaller resolution"
    # Two decimals and overhead included: refusals are decided by tens of MiB and must not contradict themselves.
    return (
        f"Generating at {width}x{height}{batch_note}{cond_note} needs about {total_mib / 1024:.2f} GB "
        f"of working memory{' even with tiled VAE decoding' if tiled else ''} (including about "
        f"{overhead_mib / 1024:.2f} GB of fixed overhead), but only about {budget_mib / 1024:.2f} GB "
        f"is usable on this device (of the {free_mib / 1024:.2f} GB currently free, after reserving "
        "room for fragmentation and other processes). Working memory holds the image being "
        "generated, so unlike model weights it cannot be moved to the CPU. "
        # Smaller-batch hint only when batch > 1: a one-image refusal cannot be fixed by asking for fewer.
        f"{remedy}"
        f"{' or a smaller batch size' if batch > 1 else ''}"
        f"{', use fewer input images or a lower reference detail' if condition_pixels else ''}"
        f"{', generate without ControlNet' if controlnet else ''}"
        f"{', reload the model with the balanced memory mode' if calibrated else ''}, "
        "or free GPU memory by closing other applications. To try anyway, turn on "
        f"'{OVERSIZED_GENERATE_SETTING_LABEL}' under Advanced on the Images page "
        "(API callers of /api/inference/images/generate can send allow_oversized; server installs "
        f"can set {OVERSIZED_GENERATE_ENV}=1)."
    )


def image_activation_verdict(
    *,
    device_memory: DeviceMemory,
    width: Optional[int],
    height: Optional[int],
    batch_size: int = 1,
    family: Optional[str] = None,
    base_overhead_mib: int = DEFAULT_BASE_OVERHEAD_MIB,
    source_driven: bool = False,
    condition_pixels: int = 0,
    vae_tile_side: Optional[int] = None,
    vae_sliced: bool = False,
    quadratic_attention: bool = False,
    allow_oversized: bool = False,
    calibrated_placement: bool = False,
    controlnet: bool = False,
    controlnet_mib: Optional[int] = None,
    measured_activation: Optional["CalibratedImageActivation"] = None,
    persistent_mib: int = 0,
    conditioned_denoise_mib: Optional[int] = None,
    env_override: bool = True,
) -> ImageActivationVerdict:
    """Activations cannot be offloaded, so tile the VAE decode or refuse; refuse here, not in torch, since Windows WDDM spills silently; fail open when unknown.
    ``measured_activation``: the measured row a calibrated placement was sized from; it prices the tiled VAE decode.
    ``controlnet_mib``: what the ControlNet adds to the denoise, streamed weights included; None = a whole picture.
    ``persistent_mib``: memory the denoise holds on top of its activations for the whole loop, whatever the decode
    does (``reference_kv_cache_mib``); added to the untiled and the tiled need alike, since tiling cannot shrink it.
    ``conditioned_denoise_mib``: the token-priced denoise of a request with input images (``flux3_conditioned_denoise_mib``);
    it caps the tiled estimate's flat denoise term and is ignored without input images, so text-to-image is unchanged.
    ``env_override``: False ignores ``UNSLOTH_DIFFUSION_ALLOW_OVERSIZED_GENERATE`` too (the un-overridden verdict)."""
    override = bool(allow_oversized) or (env_override and _oversized_generate_override())
    try:
        # Unified memory skips the check: 'free' moves with the OS, and load-time refusal already owns it.
        if getattr(device_memory, "is_unified", False):
            return ImageActivationVerdict(ACTIVATION_RUN)
        # CUDA / ROCm only (ROCm reports "cuda"); the estimate was measured on discrete VRAM.
        if getattr(device_memory, "device", None) != "cuda":
            return ImageActivationVerdict(ACTIVATION_RUN)
        free = getattr(device_memory, "free_mib", None)
        if free is None:
            return ImageActivationVerdict(ACTIVATION_RUN)
        budget = _safe_device_budget_mib(device_memory)
        if budget is None:
            return ImageActivationVerdict(ACTIVATION_RUN)
        # Calibrated tiers measured only the unconditioned denoise; a ControlNet counts as one output-sized image.
        # Not on a U-Net: its ControlNet adds no tokens and stays under the measured decode peak.
        if controlnet and _resident_only_hint(family):
            controlnet = False
        input_pixels = max(0, int(condition_pixels or 0))
        conditioned = bool(calibrated_placement) and (input_pixels > 0 or bool(controlnet))
        controlnet_need = 0
        if calibrated_placement and controlnet and controlnet_mib is not None:
            controlnet_need = max(0, int(controlnet_mib))
        elif calibrated_placement and controlnet:
            condition_pixels = input_pixels + max(64, int(width or DEFAULT_IMAGE_WIDTH)) * max(
                64, int(height or DEFAULT_IMAGE_HEIGHT)
            )
        needed = estimate_image_runtime_mib(
            width = width,
            height = height,
            batch_size = batch_size,
            family = family,
            condition_pixels = condition_pixels,
        )
        # Load budget: same estimator and family hint as _plan_memory, at default resolution.
        planned = estimate_image_runtime_mib(
            width = None,
            height = None,
            batch_size = 1,
            family = family,
        )
        tiled = None
        if vae_tile_side is not None and not quadratic_attention:
            tiled = estimate_tiled_image_runtime_mib(
                width = width,
                height = height,
                batch_size = batch_size,
                family = family,
                condition_pixels = condition_pixels,
                tile_side = vae_tile_side,
                vae_sliced = vae_sliced,
                measured = measured_activation if calibrated_placement else None,
                denoise_mib = conditioned_denoise_mib if input_pixels > 0 else None,
                controlnet_mib = controlnet_need,
            )
        if controlnet_need:
            needed = max(int(needed), int(tiled or 0), DENOISE_MIB_PER_MEGAPIXEL + controlnet_need)
        held = max(0, int(persistent_mib or 0))
        if held:
            needed = int(needed) + held
            if tiled is not None:
                tiled = int(tiled) + held
    except Exception:  # noqa: BLE001 -- a broken probe must never block a generation
        return ImageActivationVerdict(ACTIVATION_RUN)
    overhead = max(0, int(base_overhead_mib))
    # Base overhead counts here too: the load plan sums it with the activations.
    numbers = dict(needed_mib = int(needed), tiled_needed_mib = tiled, budget_mib = int(budget))
    if int(needed) + overhead <= int(budget):
        return ImageActivationVerdict(ACTIVATION_RUN, **numbers)
    if not conditioned and needed <= planned:
        if (
            tiled is not None
            and int(tiled) + overhead <= int(budget)
            and _device_user_budget_reserve_mib(
                device_memory, device_memory.total_mib or device_memory.free_mib
            )
            > _reserve_mib(
                _budget_reserve_kind(device_memory),
                device_memory.total_mib or device_memory.free_mib,
            )
        ):
            return ImageActivationVerdict(ACTIVATION_TILE, **numbers)
        return ImageActivationVerdict(ACTIVATION_RUN, **numbers)
    if tiled is not None and (
        int(tiled) + overhead <= int(budget) or (not conditioned and tiled <= planned)
    ):
        return ImageActivationVerdict(ACTIVATION_TILE, **numbers)
    if override:
        # Tile even under quadratic attention: the estimate is untrusted there, but tiling still lowers the peak.
        return ImageActivationVerdict(
            ACTIVATION_TILE if vae_tile_side is not None else ACTIVATION_RUN,
            overridden = True,
            **numbers,
        )
    w = max(64, int(width or DEFAULT_IMAGE_WIDTH))
    h = max(64, int(height or DEFAULT_IMAGE_HEIGHT))
    message = _activation_refusal_message(
        width = w,
        height = h,
        batch = max(1, int(batch_size or 1)),
        total_mib = int(tiled if tiled is not None else needed) + overhead,
        overhead_mib = overhead,
        budget_mib = int(budget),
        free_mib = int(free),
        source_driven = source_driven,
        condition_pixels = input_pixels,
        tiled = tiled is not None,
        controlnet = bool(controlnet),
        calibrated = conditioned,
    )
    held = max(0, int(persistent_mib or 0))
    if held:
        message = (
            f"{message} That includes about {held} MiB for the reference images' cached keys and values, which "
            "this model holds for the whole render: fewer or smaller reference images lower it."
        )
    return ImageActivationVerdict(ACTIVATION_REFUSE, message = message, **numbers)


def image_activation_shortfall_message(
    *,
    device_memory: DeviceMemory,
    width: Optional[int],
    height: Optional[int],
    batch_size: int = 1,
    family: Optional[str] = None,
    base_overhead_mib: int = DEFAULT_BASE_OVERHEAD_MIB,
    source_driven: bool = False,
    condition_pixels: int = 0,
    vae_tile_side: Optional[int] = None,
    vae_sliced: bool = False,
    quadratic_attention: bool = False,
    allow_oversized: bool = False,
    calibrated_placement: bool = False,
    controlnet: bool = False,
    controlnet_mib: Optional[int] = None,
    measured_activation: Optional["CalibratedImageActivation"] = None,
    persistent_mib: int = 0,
    conditioned_denoise_mib: Optional[int] = None,
) -> Optional[str]:
    return image_activation_verdict(
        device_memory = device_memory,
        width = width,
        height = height,
        batch_size = batch_size,
        family = family,
        base_overhead_mib = base_overhead_mib,
        source_driven = source_driven,
        condition_pixels = condition_pixels,
        vae_tile_side = vae_tile_side,
        vae_sliced = vae_sliced,
        quadratic_attention = quadratic_attention,
        allow_oversized = allow_oversized,
        calibrated_placement = calibrated_placement,
        controlnet = controlnet,
        controlnet_mib = controlnet_mib,
        measured_activation = measured_activation,
        persistent_mib = persistent_mib,
        conditioned_denoise_mib = conditioned_denoise_mib,
    ).message


def raise_on_image_activation_shortfall(
    *,
    device_memory: DeviceMemory,
    width: Optional[int],
    height: Optional[int],
    batch_size: int = 1,
    family: Optional[str] = None,
    base_overhead_mib: int = DEFAULT_BASE_OVERHEAD_MIB,
    source_driven: bool = False,
    condition_pixels: int = 0,
    vae_tile_side: Optional[int] = None,
    vae_sliced: bool = False,
    quadratic_attention: bool = False,
    allow_oversized: bool = False,
    calibrated_placement: bool = False,
    controlnet: bool = False,
    controlnet_mib: Optional[int] = None,
    measured_activation: Optional["CalibratedImageActivation"] = None,
    persistent_mib: int = 0,
    conditioned_denoise_mib: Optional[int] = None,
    logger: Any = None,
) -> ImageActivationVerdict:
    """Raises ValueError so the route answers 400 with the reason; RuntimeError becomes an opaque 500."""
    verdict = image_activation_verdict(
        device_memory = device_memory,
        width = width,
        height = height,
        batch_size = batch_size,
        family = family,
        base_overhead_mib = base_overhead_mib,
        source_driven = source_driven,
        condition_pixels = condition_pixels,
        vae_tile_side = vae_tile_side,
        vae_sliced = vae_sliced,
        quadratic_attention = quadratic_attention,
        allow_oversized = allow_oversized,
        calibrated_placement = calibrated_placement,
        controlnet = controlnet,
        controlnet_mib = controlnet_mib,
        measured_activation = measured_activation,
        persistent_mib = persistent_mib,
        conditioned_denoise_mib = conditioned_denoise_mib,
    )
    if verdict.action == ACTIVATION_REFUSE:
        if logger is not None:
            logger.error("diffusion.memory: refusing oversized generation: %s", verdict.message)
        raise ImageActivationShortfallError(verdict.message)
    if logger is not None and (verdict.action == ACTIVATION_TILE or verdict.overridden):
        logger.warning(
            "diffusion.memory: %dx%d needs ~%s MiB untiled, ~%s MiB tiled, budget %s MiB: %s",
            int(width or DEFAULT_IMAGE_WIDTH),
            int(height or DEFAULT_IMAGE_HEIGHT),
            verdict.needed_mib,
            verdict.tiled_needed_mib,
            verdict.budget_mib,
            (
                "running anyway (allow_oversized)"
                if verdict.overridden
                else "tiling the VAE for this generation"
            ),
        )
    return verdict


STREAMING_PREFETCH_ENV = "UNSLOTH_DIFFUSION_STREAMING_PREFETCH"


def install_group_prefetch(
    module: Any,
    device: Any,
    logger: Any = None,
) -> int:
    """Event-fenced, deeper prefetch for a block-streamed module's offload groups (diffusion_offload_prefetch)."""
    from .diffusion_offload_prefetch import install_group_prefetch as _install
    return _install(module, device, logger)


def _streaming_prefetch_enabled() -> bool:
    """Kill switch for the streaming tier's overlapped onload (pinned host copies + record_stream); default on."""
    return (os.environ.get(STREAMING_PREFETCH_ENV) or "").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def _apply_streaming_offload(
    pipe: Any,
    device: str,
    logger: Any,
    *,
    resident_transformer_mib: Optional[int] = None,
    resident_text_encoder_mib: Optional[int] = None,
    stream_companions_unpinned: bool = False,
) -> None:
    """Streams blocks and encoder leaves; a whole-component onload would OOM, so setup failure is fatal.
    ``resident_text_encoder_mib``: leaf groups of the text encoders kept on the card beside the whole transformer.
    ``stream_companions_unpinned``: run-once companions the host cannot pin stream unpinned instead of staying
    resident (the plan fits only with them off the card, ``streams_companions_unpinned``)."""
    installed = 0
    try:
        import inspect

        import torch
        from diffusers.hooks import apply_group_offloading

        install_group_offload_buffer_restore()
        install_group_offload_hooks_eager()

        components = getattr(pipe, "components", {})
        if not isinstance(components, dict):
            raise RuntimeError("pipeline does not expose its components")

        # same selection the planner sized against, so what it promised to stream is what streams
        streamed = _streamable_components(pipe, torch)
        if "transformer" not in streamed:
            raise RuntimeError("pipeline has no transformer to stream")

        for component, offload_type in streamed.values():
            if offload_type == "leaf_level":
                merge_tied_token_tables(component)

        onload = torch.device(device)
        offload = torch.device("cpu")
        params = inspect.signature(apply_group_offloading).parameters
        use_stream = (
            onload.type == "cuda" and "low_cpu_mem_usage" in params and host_pinning_allowed(onload)
        )

        companions = run_once_companions(pipe)
        # Small companions (tiled VAE) stay resident; transformers and encoders stay on CPU behind hooks.
        for name, component in components.items():
            if str(name) in streamed or str(name) in companions:
                continue
            if isinstance(component, torch.nn.Module):
                component.to(onload)

        pinned_mib = [0]
        # Overlap needs a pinned host copy and record_stream (record_stream=False syncs the compute stream per group).
        prefetch = use_stream and _streaming_prefetch_enabled()
        pin_dits, pin_encoders = False, False
        defer = (
            prefetch
            and bool(getattr(pipe, _BACKGROUND_PIN_REQUEST_ATTR, False))
            and _background_pin_enabled(onload)
        )
        # up-front pins pack into slabs (_apply_group_offloading_packed); deferred ones too on native Windows
        pin_mib = _deferred_pin_mib if defer else _module_pin_mib
        exact_defer = defer and _video_exact_pins(pipe, onload, logger)
        if exact_defer:
            _host_price = pin_mib

            def pin_mib(module: Any) -> int:
                if _torchao_weight_classes(module):
                    return _host_price(module)
                return _module_offload_registered_mib(module)

        encoders_defer = not defer and prefetch and _encoder_background_pin_wanted(pipe, onload)

        def _encoder_defers(name: Any, module: Any, offload_type: str) -> bool:
            return (
                encoders_defer
                and offload_type != "block_level"
                and str(name).startswith("text_encoder")
                and not _torchao_weight_classes(module)
            )

        # as on the group tier: slabs (Windows) keep the up-front price and pin an encoder whole or not at all
        encoder_prefixes = encoders_defer and not _encoder_slab_pins()

        def leaf_pin_mib(name: Any, module: Any, offload_type: str) -> int:
            if encoder_prefixes and _encoder_defers(name, module, offload_type):
                return _module_registered_mib(module)
            return pin_mib(module)

        # WSL2 image loads: int8 blocks stay pageable, then only the ones that leave the card pin (_movable_groups)
        int8_later = {
            name
            for name, (module, kind) in streamed.items()
            if kind == "block_level" and prefetch and not defer and _pins_int8_later(module)
        }
        dit_pin_mib = sum(
            pin_mib(m)
            for n, (m, t) in streamed.items()
            if t == "block_level" and n not in int8_later
        )
        leaf_mib = 0
        if prefetch:
            leaf_mib = sum(
                leaf_pin_mib(n, m, t) for n, (m, t) in streamed.items() if t != "block_level"
            )
            companion_mib = sum(pin_mib(m) for m in companions.values())
            if companions and _run_once_companions_pin(
                dit_pin_mib, leaf_mib, companion_mib, onload
            ):
                for comp_name, module in companions.items():
                    streamed[comp_name] = (module, "leaf_level")
                leaf_mib += companion_mib
                if logger is not None:
                    logger.info(
                        "diffusion.memory: streaming %s (%d MiB) leaf by leaf: run once before step 0, off the "
                        "card for the denoise",
                        ", ".join(type(m).__name__ for m in companions.values()),
                        companion_mib,
                    )
        for comp_name, module in companions.items():
            # unpinned rather than resident only when the plan fits with them off the card alone
            if comp_name not in streamed and not (
                (stream_companions_unpinned or _companion_widens_from_host(module))
                and host_pinning_allowed(onload)
                and _stream_companion_unpinned(module, onload, logger)
            ):
                module.to(onload)
        dits = [m for m, t in streamed.values() if t == "block_level"]
        partial_dits = (
            prefetch
            and not defer
            and _mark_partial_denoiser_pins(pipe, dits, onload, resident_transformer_mib)
        )
        if partial_dits:
            dit_pin_mib = _partial_pin_share_mib(dits, resident_transformer_mib)
            dit_pin_mib += _first_render_reserve_mib(pipe)
        if prefetch:
            pin_dits, pin_encoders = _streamed_pin_plan(
                dit_pin_mib, leaf_mib, logger, device = onload
            )
        late_prefix = (
            defer
            and _video_late_prefix(pipe, onload, exact_defer)
            and prefetch
            and not pin_encoders
            and not getattr(pipe, "_unsloth_small_host", None)
            and not _env_off(PARTIAL_ENCODER_PIN_ENV)
            and host_pinning_allowed(onload)
        )
        if late_prefix and logger is not None:
            logger.info(
                "diffusion.memory: streamed encoders pin the prefix of their offload groups that fits the host RAM "
                "free when the load returns"
            )
        encoder_left_mib = 0
        small_host = bool(getattr(pipe, "_unsloth_small_host", None))
        # image loads: a plan-time miss re-reads the budget at pin start; denoiser prefix first, then encoders
        late_dits = prefetch and not defer and (not pin_dits or partial_dits)
        if partial_dits:
            # an encoder pinned whole has no cap: without room for the first picture too it pins a capped prefix
            pin_encoders = pin_encoders and (pin_dits or not _first_render_reserve_mib(pipe))
            pin_dits = False  # the streamed groups pin once the resident ones are on the card
        late_image = False
        if encoder_prefixes and not pin_encoders:
            encoder_left_mib = _streamed_pin_leftover_mib(
                dit_pin_mib, pin_dits or partial_dits, onload
            )
            late_image = _late_image_encoder_pin_enabled(small_host)
            if late_image and logger is not None:
                logger.info(
                    "diffusion.memory: streamed encoders pin the prefix of their offload groups that fits the host RAM "
                    "free once the load has placed the denoiser (%d MiB would fit now)",
                    encoder_left_mib,
                )
            elif encoder_left_mib and logger is not None:
                logger.info(
                    "diffusion.memory: streamed encoders pin a %d MiB prefix of their offload groups in the background",
                    encoder_left_mib,
                )
        deferred_dits = 0
        if defer or encoders_defer:
            install_group_pin_wait()
        # pinned encoders count against the budget a torchao denoiser pins within, as on the group tier
        if pin_encoders:
            pinned_mib[0] = leaf_mib
        else:
            pinned_mib[0] = encoder_left_mib
        pinned_mib[0] += _first_render_reserve_mib(pipe)

        for comp_name, (module, offload_type) in streamed.items():
            kwargs: dict[str, Any] = {
                "onload_device": onload,
                "offload_device": offload,
                "offload_type": offload_type,
            }
            if offload_type == "block_level":
                kwargs["num_blocks_per_group"] = DEFAULT_GROUP_BLOCKS
            if "use_stream" in params:
                kwargs["use_stream"] = use_stream
            if use_stream and "non_blocking" in params:
                kwargs["non_blocking"] = True
            if use_stream and "record_stream" in params:
                kwargs["record_stream"] = prefetch
            later = comp_name in int8_later
            pin = (pin_dits and not later) if offload_type == "block_level" else pin_encoders
            enc_defer = _encoder_defers(comp_name, module, offload_type) and (
                pin or late_image or encoder_left_mib > 0
            )
            if use_stream and "low_cpu_mem_usage" in params:
                kwargs["low_cpu_mem_usage"] = not (pin and not defer and not enc_defer)
            kwargs = _torchao_group_offload_kwargs(module, kwargs, pinned_mib, pin_later = later)
            _apply_group_offloading_packed(apply_group_offloading, module, kwargs, logger)
            if offload_type == "leaf_level" and str(comp_name).startswith("text_encoder"):
                _keep_token_table_on_host(module, logger)
            if pin and defer and kwargs.get("use_stream") and kwargs.get("low_cpu_mem_usage"):
                _defer_pinning(pipe, module, onload, logger)
            elif (
                late_prefix
                and not pin
                and offload_type != "block_level"
                and str(comp_name).startswith("text_encoder")
                and not _torchao_weight_classes(module)
                and kwargs.get("use_stream")
                and kwargs.get("low_cpu_mem_usage")
            ):
                _defer_pinning(
                    pipe,
                    module,
                    onload,
                    logger,
                    fast = True,
                    byte_cap = _late_image_encoder_pin_cap(pipe, module, onload),
                )
            elif enc_defer and kwargs.get("use_stream") and kwargs.get("low_cpu_mem_usage"):
                if pin:
                    cap = None
                elif late_image:
                    cap = _late_image_encoder_pin_cap(pipe, module, onload)
                else:
                    cap = int(encoder_left_mib) << 20
                _defer_pinning(pipe, module, onload, logger, fast = True, byte_cap = cap)
                if not pin:
                    encoder_left_mib = max(0, encoder_left_mib - _module_registered_mib(module))
            elif (
                (late_dits or later)
                and offload_type == "block_level"
                and kwargs.get("use_stream")
                and kwargs.get("low_cpu_mem_usage")
                and _late_denoiser_pin_enabled(module, True, onload)
                and _defer_late_denoiser_pin(pipe, module, onload, logger)
            ):
                deferred_dits += 1
            installed += 1
            if (
                use_stream
                and offload_type == "block_level"
                and not _pin_top_level_group(module, logger, pinned_mib, device = onload)
            ):
                _skip_top_level_copy_back(module, logger)
            if use_stream and prefetch and offload_type == "block_level":
                install_group_prefetch(module, onload, logger)
            if offload_type == "leaf_level":
                _pin_vision_embedding_device(module)
        if resident_transformer_mib:
            room = int(resident_transformer_mib)
            for module, offload_type in streamed.values():
                if offload_type == "block_level":
                    room -= _keep_groups_resident(
                        module, room, onload, logger, last = _cond_blocks_last(module, onload)
                    )
        if resident_transformer_mib and resident_text_encoder_mib:
            te_room = int(resident_text_encoder_mib)
            for comp_name, (module, offload_type) in streamed.items():
                if offload_type == "leaf_level" and str(comp_name).startswith("text_encoder"):
                    te_room -= _keep_groups_resident(
                        module, te_room, onload, logger, last = _vision_group_test(module)
                    )
        if deferred_dits:
            install_group_pin_wait()
            if logger is not None:
                logger.info(
                    "diffusion.memory: streamed denoiser groups pin the prefix that fits the host RAM free once the "
                    "load returns"
                )
    except Exception as exc:
        if logger is not None:
            logger.warning(
                "diffusion.memory: granular streaming offload failed after installing hooks "
                "on %d module(s): %s",
                installed,
                exc,
            )
        raise RuntimeError(
            "A diffusion component is larger than the available GPU memory, and granular "
            f"streaming offload could not be enabled: {exc}"
        ) from exc
