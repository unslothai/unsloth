# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.

"""Step-scoped cache of the NVFP4 per-tensor / per-expert weight amax for fake quantized QAT.

NVFP4 QAT fake quantizes a trainable weight on every forward: each gradient accumulation micro batch and each
gradient checkpointing recompute first reads the whole weight once just for its amax (the per-tensor scale),
then again to quantize it. The weight only changes at optimizer.step(), so the amax is kept (a few bytes per
weight or expert) and reused until then: every later micro batch and recompute skips the extra full-weight read.
The cached value is the one the same call would compute, so losses and gradients are bitwise identical.

An entry is served only while all of these still hold: the weight is the same live nn.Parameter (or a view of
one) that requires grad, with the same storage pointer, offset, shape, strides, dtype, device, version counter
(any in-place write bumps it) and CUDA stream. Every optimizer step (any torch.optim.Optimizer, also ones that
write weights through raw pointers without bumping the version) and every CUDA graph replay drop the whole
cache. Frozen weights, plain tensors (merged QAT-LoRA's W + delta), tensor subclasses / DTensors, inference
tensors, torch.compile traces, CUDA graph captures / cudagraph tree warmups, weights off the current device,
any initialized process group (FSDP2 / DeepSpeed / TP), forward-mode AD, TorchFunctionModes and fake /
functorch tensors are computed as before. UNSLOTH_NVFP4_AMAX_CACHE=0 turns the cache off."""

import collections
import functools
import os
import sys
import weakref

import torch

__all__ = [
    "NVFP4_AMAX_CACHE_ENV",
    "nvfp4_amax_cache_enabled",
    "cached_weight_amax",
    "clear_nvfp4_amax_cache",
    "nvfp4_amax_cache_stats",
]

NVFP4_AMAX_CACHE_ENV = "UNSLOTH_NVFP4_AMAX_CACHE"

# (id(root parameter), amax function, view key) -> (weakref to the root's lifetime token, version, amax)
_CACHE = {}
_TOKEN_ATTR = "_unsloth_nvfp4_amax_token"
_STATS = {"hits": 0, "misses": 0, "clears": 0}
_HOOK = []
# Optimizer steps in flight (nested wrapper steps each count; post-step hooks included): weights may be half updated.
_STEPPING = [0]


def nvfp4_amax_cache_enabled() -> bool:
    return os.environ.get(NVFP4_AMAX_CACHE_ENV, "1").strip().lower() not in (
        "0",
        "false",
        "off",
        "no",
    )


def clear_nvfp4_amax_cache():
    if _CACHE:
        _CACHE.clear()
        _STATS["clears"] += 1


def nvfp4_amax_cache_stats():
    return dict(_STATS, entries = len(_CACHE))


# No cache reads: a compiled optimizer.step() (fullgraph included) traces them, guarding only on a zero count.
def _on_optimizer_step_pre(optimizer, args, kwargs):
    _STEPPING[0] += 1
    _CACHE.clear()


def _on_optimizer_step(optimizer, args, kwargs):
    _STEPPING[0] = max(_STEPPING[0] - 1, 0)
    _CACHE.clear()


@functools.lru_cache(maxsize = 1)
def _step_wrapper_code():
    try:
        return torch.optim.Optimizer.profile_hook_step(lambda *a, **k: None).__code__
    except Exception:
        return None


def _live_step_frames(frame):
    """Optimizer step frames live on the stack from `frame` outwards, or None when the wrapper can't be found."""
    code = _step_wrapper_code()
    if code is None:
        return None
    live = 0
    while frame is not None:
        if frame.f_code is code:
            live += 1
        frame = frame.f_back
    return live


def _inside_optimizer_step():
    """True while an optimizer step's frame is live; else the count is stale (a step raised before its post hook)."""
    live = _live_step_frames(sys._getframe(1))
    if live is None or live:
        return True
    _STEPPING[0] = 0
    return False


def _on_graph_replay(*args, **kwargs):
    # A replayed CUDA graph (a captured optimizer step) writes weights without hooks or version bumps.
    clear_nvfp4_amax_cache()


def _install_hook():
    if _HOOK:
        return True
    handles = []
    try:
        from torch.optim.optimizer import (
            register_optimizer_step_post_hook,
            register_optimizer_step_pre_hook,
        )

        handles.append(register_optimizer_step_pre_hook(_on_optimizer_step_pre))
        handles.append(register_optimizer_step_post_hook(_on_optimizer_step))
        graphs = getattr(torch.cuda, "graphs", None)
        replay = getattr(graphs, "register_graph_replay_start_hook", None)
        if replay is not None:
            handles.append(replay(_on_graph_replay))
    except Exception:
        # Not every invalidation hook installed: caching could outlive a weight update, so never cache.
        for handle in handles:
            handle.remove()
        return False
    _HOOK.extend(handles)
    # Installed by a read inside a step (a wrapper optimizer computing amax): that step's pre hook never ran, so
    # count the steps already on the stack; their post hooks, now installed, take the count back down.
    live = _live_step_frames(sys._getframe(1))
    if live:
        _STEPPING[0] = max(_STEPPING[0], live)
    return True


def _cacheable_root(w):
    """The live trainable nn.Parameter `w` is (or views), else None."""
    if type(w) not in (torch.Tensor, torch.nn.Parameter):
        return None
    root = w if w._base is None else w._base
    if type(root) is not torch.nn.Parameter or not root.requires_grad:
        return None
    if w.is_inference() or root.is_inference():
        return None
    # In-backward optimizers (post-accumulate-grad hooks) update weights outside optimizer.step().
    if getattr(root, "_post_accumulate_grad_hooks", None):
        return None
    return root


class _Token:
    """Owned by the parameter (in its __dict__), weakly referenced here: a weakref to the Parameter itself would
    make torch.utils.swap_tensors (load_state_dict / .to() with swapped conversion) refuse it."""

    __slots__ = ("__weakref__",)

    def __reduce__(self):
        # Pickled / copied parameters carry an empty OrderedDict (weights_only allowlisted), replaced on next use.
        return (collections.OrderedDict, ())


def _evict(key, ref):
    entry = _CACHE.get(key)
    if entry is not None and entry[0] is ref:
        _CACHE.pop(key, None)


def _storage_ref(w):
    try:
        from torch.multiprocessing.reductions import StorageWeakRef
        return StorageWeakRef(w.untyped_storage())
    except Exception:
        return None


def _token_ref(root):
    token = root.__dict__.get(_TOKEN_ATTR)
    if type(token) is not _Token:
        token = _Token()
        root.__dict__[_TOKEN_ATTR] = token
    return token


def _on_graph_stream(w):
    # A captured graph would bake in a cached amax that outlives the optimizer step's clear, and a cudagraph
    # tree's warmup allocates into the tree's private pool, which must hold only graph outputs.
    if w.device.index != torch.cuda.current_device() or torch.cuda.is_current_stream_capturing():
        return True
    from .dequant_cache import on_graph_tree_stream
    return on_graph_tree_stream(w.device.index)


def _function_modes_active():
    n = (
        torch._C._len_torch_function_stack()
        if hasattr(torch._C, "_len_torch_function_stack")
        else 0
    )
    if not n:
        return False
    stack_at = getattr(torch._C, "_get_function_stack_at", None)
    if stack_at is None:
        return True
    from torch.utils._device import DeviceContext

    return any(not isinstance(stack_at(i), DeviceContext) for i in range(n))


def _declined(w):
    if torch.compiler.is_compiling() or torch.jit.is_tracing():
        return True
    # Any process group: FSDP2 / DeepSpeed / TP regather or rewrite weights outside optimizer.step().
    dist = torch.distributed
    if dist.is_available() and dist.is_initialized():
        return True
    if getattr(torch.autograd.forward_ad, "_current_level", -1) >= 0 or _function_modes_active():
        return True
    if (
        torch.is_inference_mode_enabled()
    ):  # an inference-tensor amax cannot be saved for backward later
        return True
    stack = getattr(torch._C, "_len_torch_dispatch_stack", None)
    if stack is not None and stack() != 0:
        return True
    # torch 2.16's C++ fake mode is not on that stack.
    if hasattr(torch._C, "_CppFakeTensorMode") and (
        torch._C._get_dispatch_mode(torch._C._TorchDispatchModeKey.FAKE) is not None
    ):
        return True
    try:
        from torch._C._functorch import is_functorch_wrapped_tensor
        if is_functorch_wrapped_tensor(w):
            return True
    except Exception:
        pass
    return False


def cached_weight_amax(w, amax_fn):
    """amax_fn(w), served from the step-scoped cache when `w` is an unchanged trainable parameter (or a view)."""
    if not nvfp4_amax_cache_enabled() or _declined(w):
        return amax_fn(w)
    root = _cacheable_root(w)
    try:
        hash(amax_fn)
    except TypeError:
        root = None
    if (
        root is None
        or not _install_hook()
        or (_STEPPING[0] and _inside_optimizer_step())
        or (w.is_cuda and _on_graph_stream(w))
    ):
        return amax_fn(w)
    stream = torch.cuda.current_stream(w.device).cuda_stream if w.is_cuda else 0
    key = (
        id(root),
        amax_fn,
        w.data_ptr(),
        w.storage_offset(),
        tuple(w.shape),
        tuple(w.stride()),
        w.dtype,
        w.device,
        stream,
    )
    version = w._version
    token = _token_ref(root)
    entry = _CACHE.get(key)
    if (
        entry is not None
        and entry[0]() is token
        and entry[1] == version
        and not entry[3].expired()  # p.data = ... freed the old storage: its address may be reused
    ):
        _STATS["hits"] += 1
        return entry[2]
    _STATS["misses"] += 1
    amax = amax_fn(w)
    storage = _storage_ref(w)
    if amax.requires_grad or storage is None:  # a graph would be kept alive and reused across steps
        return amax
    # One entry per weight view: a newer version replaces the old one.
    # The token dies with the parameter: its callback drops the entry, so no amax outlives its weight.
    _CACHE[key] = (weakref.ref(token, functools.partial(_evict, key)), version, amax, storage)
    return amax
