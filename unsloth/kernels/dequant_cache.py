# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""VRAM-budgeted cache of dequantized frozen NF4 LoRA base weights.

Under Unsloth gradient checkpointing a frozen NF4 linear is dequantized three times per micro-batch
(no-grad forward, checkpoint replay, backward). The decode is deterministic, so keeping the 16-bit copy
of as many weights as fit in otherwise idle VRAM is exact and removes those decodes.

UNSLOTH_NF4_DEQUANT_CACHE:
  auto (default) / 1   on, sized from free memory at every optimizer step (below), only inside a Trainer.train()
                       whose callbacks all come from transformers / TRL / PEFT / accelerate / Unsloth; off while
                       a vLLM engine runs in this process (fast_inference, TRL colocate, standby), several ranks
                       share a GPU or another process uses it. vLLM merely imported does not count.
  0 / off              off: every call site runs its original code.
  <float>              on, at most that many GiB per device (also with vLLM loaded, another process on the GPU
                       or user callbacks).
Budget (the zoo moe_expert_cache design), measured at the safe point after each optimizer step, when the
step's activations are freed: room = free + reserved-unused - 2 * transient - margin, with transient the
largest step peak above the resident memory seen so far and margin max(1 GiB, 5% of the card). The allocator's
peak is only read, never reset or patched. After the cache shrinks, a peak that has not risen since may still
hold the freed cache: after a plain clear the last measured transient is kept (the cache refills); after a size
drop or memory pressure the conservative peak - current bound is used until a new peak is measured. Free memory is
also capped by torch.cuda.set_per_process_memory_fraction. Nothing is cached before the first optimizer step, and
nothing outside transformers' Trainer.train(), so inference, evaluation-only runs and custom loops are untouched.
Between optimizer steps only the trainer's own code and its callbacks run: auto mode requires every callback to
come from a known library (user callbacks may allocate anything there), and drops the cache before evaluation.
Safety: the budget only covers steps no larger than those already measured, so the cache is dropped (until the
next safe point) when it is needed for anything else:
  * a model call with more tokens or a longer sequence than any measured before the last safe point (a longer
    batch, a larger evaluation or generation batch), seen by a forward pre-hook before the model allocates
    anything (embeddings, attention masks); also any LoRA matmul with more rows than measured;
  * Trainer.evaluate() / predict(), for_inference() and saving; the end of Trainer.train() also returns it to
    the driver;
  * auto mode only: another process holding more than the margin on the device, or growing by more than it.
Weights are only admitted while room is left; every 8th hit re-reads free memory and drops the oldest entries
while it is under the margin (and admits nothing more until the next safe point); an out-of-memory error while
admitting drops the cache for the rest of the process. Entries die with their packed weight
(storage weak reference, also swept after every gc collection), on any in-place change to it (version
counter), at the end of SFTTrainer.train(), in for_inference() and before saving, and are never served on
another stream or during CUDA graph capture.
Only the LoRA kernels' own matmul sites read the cache, so the dense tensor never reaches other code. Eager
they take the cached tensor; traced (per-block compile) they call an opaque op that does the lookup and the
same GEMM, so the compiled graph does not depend on what is cached and nothing recompiles."""

import collections
import contextlib
import gc
import os
import sys
import threading
import time
import weakref
from typing import List, Optional

import torch

__all__ = [
    "STATS",
    "vllm_engine_loaded",
    "cache_mode",
    "clear_dequant_cache",
    "cached_count",
    "dequantize",
    "traced_route",
    "nf4_matmul",
    "nf4_addmm_",
    "nf4_lora_first",
]

STATS = collections.Counter()

_OFF = ("0", "off", "false", "no", "none")
_ON = ("", "1", "auto", "on", "true", "yes")
MARGIN_MIN_BYTES = 1 << 30
MARGIN_FRAC = 0.05
TRANSIENT_SLACK = 2.0
_CHECK_EVERY = 8


def parse_mode(raw):
    """UNSLOTH_NF4_DEQUANT_CACHE -> None (off), "auto", or a byte cap (float)."""
    raw = (raw if raw is not None else "auto").strip().lower()
    if raw in _OFF:
        return None
    if raw in _ON:
        return "auto"
    try:
        gib = float(raw)
    except ValueError:
        return None
    return gib * 2**30 if gib > 0 else None


_MODE = parse_mode(os.environ.get("UNSLOTH_NF4_DEQUANT_CACHE"))


def gguf_explicit(raw):
    return parse_mode(raw) is not None and (raw or "").strip().lower() not in ("", "auto")


# "auto" admits GGUF packed Linears only on the reference decode: with the zoo kernels the dense cache measured ~7%
# slower and +6.8 GB peak (Qwen3-4B Q4_K_M, A100). An explicit on / byte cap admits them on any decode.
_GGUF_EXPLICIT = gguf_explicit(os.environ.get("UNSLOTH_NF4_DEQUANT_CACHE"))


def cache_mode():
    return _MODE


_lock = threading.RLock()
# key (packed storage ptr, dtype) -> [storage ref, version, scales key, stream, dense, owner ref]
_CACHE = collections.OrderedDict()
# Keys shared by two live weights (block swap slots); never cached.
_SHARED = set()
_BUDGET = {}  # device index -> bytes the cache may hold (set at safe points only)
_TRANSIENT = {}  # device index -> largest step peak above the resident memory seen so far
_SEEN = set()  # device indices with eligible lookups
_CALLS = collections.Counter()  # device index -> lookups since the last memory check
_HELD = collections.Counter()  # device index -> bytes cached
_DISABLED = False  # set for good after an out-of-memory error while anything was cached
_ROWS_SEEN = {}  # device index -> most matmul rows of any lookup before the last safe point (budget covers these)
_ROWS_NEW = {}  # device index -> most matmul rows since the last safe point
_FOREIGN = {}  # device index -> memory other processes held at the first safe point
_FRACTIONS = {}  # device index -> set_per_process_memory_fraction (torch without the getter)
_ACTIVE = 0  # Trainer.train() calls running: nothing is cached outside them
# device indices whose free memory was re-read at an admission since the last safe point
_CHECKED = set()
_SHAPE_SEEN = [0, 0]  # most tokens / longest sequence of a model input before the last safe point
_SHAPE_NEW = [0, 0]  # the same since the last safe point
# Largest padded attention mask (batch x length^2 elements) before and since the last safe point;
# built before any LoRA op; a joint bound since max batch and max length may differ.
_PADDED_SEEN = [0]
_PADDED_NEW = [0]
_HOOKS = []  # forward pre-hooks on the trained model, removed when training ends
_PRE_RAN = [0]  # eager runs of the model pre-hook since the last safe point
_EVALUATING = [
    0
]  # Trainer.evaluate / predict calls running: their batches never size a training step


def _storage_ref(W):
    try:
        from torch.multiprocessing.reductions import StorageWeakRef
        return StorageWeakRef(W.untyped_storage())
    except Exception:
        return None


def _owner(W):
    return W if W._base is None else W._base


def _owner_ref(W):
    try:
        return weakref.ref(_owner(W))
    except TypeError:
        return None


def _same_owner(owner, W):
    if owner is _owner(W):
        return True
    # A compiled backward passes the saved weight as Inductor's reinterpret_tensor (no _base, not a Parameter):
    # the cached weight's alias if that Parameter still sits at this address with the same size.
    return (
        isinstance(owner, torch.nn.Parameter)
        and not isinstance(_owner(W), torch.nn.Parameter)
        and owner.data_ptr() == W.data_ptr()
        and owner.numel() == W.numel()
    )


def _dead(entry):
    # A block swap slot's storage outlives its layers, so the owner must be checked too.
    return entry[0].expired() or entry[5] is None or entry[5]() is None


def _version(t):
    # Inference tensors carry no version counter (and cannot be written in place outside inference mode).
    return None if t.is_inference() else t._version


def _offset_key(offset):
    # A nested state's offset may be a Python scalar (_unpack_quant_state accepts it): key it by value.
    if offset is None:
        return None
    if isinstance(offset, torch.Tensor):
        return (offset.data_ptr(), _version(offset))
    return ("value", float(offset))


def _scales_key(
    absmax,
    absmax2 = None,
    offset = None,
):
    """Address and version of scale tensors (absmax, absmax2, offset): replacing or in-place writes
    change it; host reads only; versions read alone so inference tensors don't hide writes."""
    if absmax2 is None and offset is None:
        return (absmax.data_ptr(), _version(absmax))
    return (
        absmax.data_ptr(),
        _version(absmax),
        None if absmax2 is None else (absmax2.data_ptr(), _version(absmax2)),
        _offset_key(offset),
    )


def _raw_stream(index):
    try:
        return torch._C._cuda_getCurrentRawStream(index)
    except Exception:
        return None  # not a CUDA device (the bookkeeping unit tests run on CPU tensors)


def _nbytes(dense):
    return dense.numel() * dense.element_size()


def _cached_bytes(index = None):
    if index is not None:
        return _HELD[index]
    return sum(_HELD.values())


def _put(key, entry):
    old = _CACHE.pop(key, None)
    if old is not None:
        _HELD[old[4].device.index] -= _nbytes(old[4])
    _CACHE[key] = entry
    _HELD[entry[4].device.index] += _nbytes(entry[4])
    # After the insert, so a clear from a finalizer in between cannot leave an entry without its sweep.
    # Only while something is cached: any gc callback makes _gc_passes.collect_garbage run every pass.
    if _sweep_after_gc not in gc.callbacks:
        gc.callbacks.append(_sweep_after_gc)


def _pop(key):
    entry = _CACHE.pop(key, None)
    if entry is not None:
        _HELD[entry[4].device.index] -= _nbytes(entry[4])
    return entry


def cached_count():
    return len(_CACHE)


def clear_dequant_cache(oom = False, release = False):
    """Drop cached weights and budgets; release=True also returns freed blocks to the driver."""
    with _lock:
        held = bool(_CACHE)
        shrunk = [index for index, size in _HELD.items() if size > 0]
        _CACHE.clear()
        with contextlib.suppress(ValueError):
            gc.callbacks.remove(_sweep_after_gc)
        _SHARED.clear()
        _HELD.clear()
        _BUDGET.clear()
        _CHECKED.clear()
        if oom:
            STATS["oom_clears"] += 1
        STATS["bytes"] = 0
    for index in shrunk:
        _note_shrink(index, "clear")
    if release and held:
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass


def _drop_device(index, reason):
    """Drop index's entries and admit nothing more on it until the next safe point."""
    with _lock:
        if _CACHE:
            _evict(index, 0, kind = "size")
        _mark_growth(
            index
        )  # also when nothing of index was cached: the larger step's transient is unknown
        _BUDGET[index] = 0
        STATS[reason] += 1


def _fraction(index):
    """The caching allocator's set_per_process_memory_fraction for the device (1.0 when unset)."""
    get = getattr(torch.cuda, "get_per_process_memory_fraction", None)
    if get is not None:
        try:
            return float(get(index))
        except Exception:
            pass
    return _FRACTIONS.get(index, 1.0)


def _record_fraction_setter():
    # torch without get_per_process_memory_fraction: remember what is set from now on.
    if hasattr(torch.cuda, "get_per_process_memory_fraction"):
        return
    setter = getattr(torch.cuda, "set_per_process_memory_fraction", None)
    if setter is None or getattr(setter, "_unsloth_dq_recorded", False):
        return

    def set_per_process_memory_fraction(fraction, device = None):
        out = setter(fraction, device)
        try:
            index = torch.cuda._utils._get_device_index(device, optional = True)
            _FRACTIONS[index] = float(fraction)
        except Exception:
            pass
        return out

    set_per_process_memory_fraction._unsloth_dq_recorded = True
    torch.cuda.set_per_process_memory_fraction = set_per_process_memory_fraction
    try:
        torch.cuda.memory.set_per_process_memory_fraction = set_per_process_memory_fraction
    except Exception:
        pass


_record_fraction_setter()


def _margin(total):
    return max(MARGIN_MIN_BYTES, int(MARGIN_FRAC * total))


_SHRINK_PEAK = {}  # device index -> allocator peak when the cache last shrank (it may still hold that cache)
_SHRINK_UNSAFE = set()  # device indices whose last shrink was a size drop or memory pressure


def _note_shrink(index, kind):
    """Until the peak rises, peak - current counts freed cache; after a plain clear the last
    transient still holds; size drops or pressure stay conservative"""
    measured = _usable(index)
    peak = measured[2].get("allocated_bytes.all.peak", 0) if measured is not None else float("inf")
    _SHRINK_PEAK[index] = peak
    if kind in ("size", "pressure", "foreign"):
        _SHRINK_UNSAFE.add(index)


def _mark_growth(index):
    """Growth past the last measurement marks a stale post-shrink peak unsafe until remeasured."""
    if index in _SHRINK_PEAK and index not in _SHRINK_UNSAFE:
        _SHRINK_UNSAFE.add(index)
        STATS["growth_marks"] += 1


def _usable(index):
    """(memory that can still be allocated on the device, total) or None."""
    try:
        free, total = torch.cuda.mem_get_info(index)
        stats = torch.cuda.memory_stats(index)
        allocated = stats.get("allocated_bytes.all.current", 0)
        unused = stats.get("reserved_bytes.all.current", 0) - allocated
        usable = free + max(unused, 0)
        fraction = _fraction(index)
        if fraction < 1.0:
            # Allocator caps at fraction of total, free or not; margin is a share of that cap.
            total = int(fraction * total)
            usable = min(usable, total - allocated)
        return usable, total, stats
    except Exception:
        return None


def _foreign_bytes(index):
    """Device memory held outside this process's caching allocator (other processes, CUDA contexts)."""
    try:
        free, total = torch.cuda.mem_get_info(index)
        return max(total - free - torch.cuda.memory_reserved(index), 0)
    except Exception:
        return 0


def vllm_engine_loaded():
    """True while an in-process vLLM engine has initialized its distributed world, or standby is requested:
    its memory comes and goes, so memory-sized defaults stay off. Importing vllm alone (unsloth's import probe) is not enough."""
    if os.environ.get("UNSLOTH_VLLM_STANDBY", "0") == "1":
        return True
    state = sys.modules.get("vllm.distributed.parallel_state")
    return state is not None and getattr(state, "_WORLD", None) is not None


def _auto_allowed():
    if vllm_engine_loaded():
        return False
    try:
        local = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
        if local > max(torch.cuda.device_count(), 1):
            return False
    except Exception:
        pass
    return True


def _evict(
    index,
    target_bytes,
    stat = "evictions",
    kind = "pressure",
):
    held = _cached_bytes(index)
    shrunk = False
    for key in [k for k, e in _CACHE.items() if e[4].device.index == index]:
        if held <= target_bytes:
            break
        held -= _nbytes(_pop(key)[4])
        STATS[stat] += 1
        shrunk = True
    STATS["bytes"] = _cached_bytes()
    if shrunk:
        _note_shrink(index, kind)


_GC_SKIP_WAIT_MAX = 4


def _checkpoint_skip_pending():
    pending = getattr(sys.modules.get("unsloth.models._utils"), "checkpoint_skip_pending", None)
    return pending is not None and bool(pending())


def _on_optimizer_step(optimizer, args, kwargs):
    """Safe point: the step's activations are freed; size every device's budget from what is free now."""
    # Host-side bookkeeping: a compiled optimizer step must not trace it (torch.cuda.device_count and
    # mem_get_info return ints, a graph break per step); the next eager step sizes the budget.
    if _MODE is None or _DISABLED or not _SEEN or torch.compiler.is_compiling():
        return
    if not _ACTIVE or (_MODE == "auto" and not _auto_allowed()):
        # A positive budget with an empty cache (engine started mid-training) would still admit misses.
        if _CACHE or any(_BUDGET.values()):
            clear_dequant_cache(release = True)
        return
    if _checkpoint_skip_pending() and STATS["gc_skip_wait"] < _GC_SKIP_WAIT_MAX:
        # Auto plan's kept activations not measured yet; capped at _GC_SKIP_WAIT_MAX so it cannot stay off.
        with _lock:
            for index in list(_SEEN):
                if _cached_bytes(index):
                    _evict(index, 0, kind = "budget")
                _BUDGET[index] = 0
        STATS["gc_skip_wait"] += 1
        return
    with _lock:
        for key in [k for k, e in _CACHE.items() if _dead(e)]:
            _pop(key)
            STATS["stale"] += 1
        _CHECKED.clear()
        if _HOOKS and not _PRE_RAN[0]:
            # Forward compiled as a whole skips the pre-forward hook, so nothing is cached.
            for index in list(_SEEN):
                if _cached_bytes(index):
                    _evict(index, 0, kind = "budget")
                _BUDGET[index] = 0
            STATS["no_pre_guard"] += 1
            return
        _PRE_RAN[0] = 0
        _SHAPE_SEEN[0] = max(_SHAPE_SEEN[0], _SHAPE_NEW[0])
        _SHAPE_SEEN[1] = max(_SHAPE_SEEN[1], _SHAPE_NEW[1])
        _SHAPE_NEW[0] = _SHAPE_NEW[1] = 0
        _PADDED_SEEN[0] = max(_PADDED_SEEN[0], _PADDED_NEW[0])
        _PADDED_NEW[0] = 0
        for index in list(_SEEN):
            # The budget below covers steps up to the largest matmul seen so far, no larger.
            _ROWS_SEEN[index] = max(_ROWS_SEEN.get(index, 0), _ROWS_NEW.pop(index, 0))
            measured = _usable(index)
            if measured is None:
                continue
            usable, total, stats = measured
            if _MODE == "auto":
                # Another process on this GPU (a kept chat model, a server) may grow into what the cache
                # takes: stay off while one holds more than the margin, or once one grew by more than it.
                foreign = _foreign_bytes(index)
                first = _FOREIGN.setdefault(index, foreign)
                if foreign > _margin(total) or foreign - first > _margin(total):
                    if _cached_bytes(index):
                        _evict(index, 0, kind = "foreign")
                        try:
                            torch.cuda.empty_cache()
                        except Exception:
                            pass
                    _BUDGET[index] = 0
                    STATS["foreign_off"] += 1
                    continue
            allocated = stats.get("allocated_bytes.all.current", 0)
            peak = stats.get("allocated_bytes.all.peak", 0)
            shrink_peak = _SHRINK_PEAK.get(index)
            if shrink_peak is None or peak > shrink_peak:
                # No shrink since the last measurement, or a new peak after it: peak - current is real activation
                # memory (conservative). The allocator's peak is only read, never reset.
                transient = max(_TRANSIENT.get(index, 0), peak - allocated)
                _TRANSIENT[index] = transient
                _SHRINK_PEAK.pop(index, None)
                _SHRINK_UNSAFE.discard(index)
            elif index in _SHRINK_UNSAFE:
                # Stale peak after size drop or pressure bounds unknown transient; no refill.
                transient = max(_TRANSIENT.get(index, 0), peak - allocated)
                STATS["stale_peak_bound"] += 1
            else:
                # Stale peak after a plain clear: same shapes as measured, keep the last measured transient.
                transient = _TRANSIENT.get(index, 0)
                STATS["stale_peak_kept"] += 1
            held = _cached_bytes(index)
            room = usable - int(TRANSIENT_SLACK * transient) - _margin(total)
            budget = max(held + room, 0)
            if _MODE != "auto":
                budget = min(budget, int(_MODE))
            if held > budget:
                _evict(index, budget, kind = "budget")
            _BUDGET[index] = budget
            STATS["safe_points"] += 1


try:
    from torch.optim.optimizer import register_optimizer_step_post_hook
    _on_optimizer_step._unsloth_step_observer = True
    register_optimizer_step_post_hook(_on_optimizer_step)
except Exception:
    pass


def _sweep_after_gc(phase, info):
    # `del model; gc.collect(); torch.cuda.empty_cache()` must also free the dense copies of its weights.
    if phase != "stop" or not _CACHE:
        return
    with _lock:
        for key in [k for k, e in _CACHE.items() if _dead(e)]:
            _pop(key)
            STATS["stale"] += 1
        STATS["bytes"] = _cached_bytes()


def _guard(index):
    """Every _CHECK_EVERY hits: drop the oldest cached weights while free memory is under the margin."""
    _CALLS[index] += 1
    if _CALLS[index] < _CHECK_EVERY:
        return
    _CALLS[index] = 0
    try:
        # The driver's free memory alone is cheap; only when it is short count the allocator's unused cache too.
        # Under a per-process memory fraction the driver's free memory does not bound the allocator.
        free, total = torch.cuda.mem_get_info(index)
        if free >= _margin(total) and _fraction(index) >= 1.0:
            return
    except Exception:
        pass
    measured = _usable(index)
    if measured is None:
        return
    usable, total, _ = measured
    margin = _margin(total)
    if usable >= margin:
        return
    with _lock:
        held = _cached_bytes(index)
        _evict(index, max(held - (margin - usable), 0))
        # Do not refill what was just dropped before the next safe point re-measures.
        _BUDGET[index] = min(_BUDGET.get(index, 0), _cached_bytes(index))


def _eligible(W, quant_state_dtype):
    return (
        _MODE is not None
        and not _DISABLED
        and W.is_cuda
        and not W.requires_grad
        and quant_state_dtype in (torch.float16, torch.bfloat16, torch.float32)
        and not torch.is_inference_mode_enabled()
        and not torch.cuda.is_current_stream_capturing()
    )


def _graph_pool_stream(index, stream):
    """True on the device's cudagraph tree stream: its warmup allocates into the tree's private pool, which must
    hold only graph outputs ("Detected N tensor(s) in the cudagraph pool not tracked as outputs")."""
    trees = sys.modules.get("torch._inductor.cudagraph_trees")
    if trees is None or stream is None:
        return False
    try:
        manager = trees.get_manager(index, create_if_none_exists = False)
        tree_stream = getattr(manager, "stream", None)
        return tree_stream is not None and tree_stream.cuda_stream == stream
    except Exception:
        return False


def on_graph_tree_stream(index):
    return _graph_pool_stream(index, _raw_stream(index))


def _lookup(
    W,
    absmax,
    decode,
    dtype,
    rows = 0,
    absmax2 = None,
    offset = None,
    need = None,
):
    """Dense [N, K] for the packed W (or its .t() view), from the cache or decode(); decode(fresh) returns the
    oriented result of fast_dequantize. Returns the oriented tensor like fast_dequantize. rows: the matmul's
    row count (tokens), which sizes the step's activations. absmax2 / offset: nested quantization's scales."""
    index = W.device.index
    if rows > _ROWS_NEW.get(index, 0) and not _EVALUATING[0]:
        _ROWS_NEW[index] = rows
    if not _CACHE and _BUDGET.get(index, 0) <= 0:
        _SEEN.add(index)
        # A larger training step while the cache is empty (after evaluation or a clear).
        if rows > _ROWS_SEEN.get(index, 0) and index in _SHRINK_PEAK and not _EVALUATING[0]:
            _mark_growth(index)
        return decode(False)  # nothing cached and no budget (before the first optimizer step)
    if rows > _ROWS_SEEN.get(index, 0):
        # More tokens than any step the budget was measured on: its activations may need what the cache holds.
        _drop_device(index, "rows_drops")
        return decode(False)
    if W.is_inference():
        return decode(False)  # no version counter to tell an in place reload: never cached
    # Hit path kept short: it runs for every frozen linear, three times per micro-batch.
    entry = _CACHE.get((W.data_ptr(), dtype))
    scales = None if absmax is None else _scales_key(absmax, absmax2, offset)
    if entry is not None:
        _guard(index)
        # New quant state or in-place scales (absmax, absmax2, offset) mean another weight.
        if (
            entry[1] == W._version
            and entry[2] == scales
            and entry[3] == _raw_stream(index)
            and not entry[0].expired()
            and entry[5] is not None
            and _same_owner(entry[5](), W)
        ):
            STATS["hits"] += 1
            dense = entry[4]
            return dense.t() if need is None and W.shape[0] == 1 else dense
    return _miss(W, scales, decode, dtype, index, need)


def _miss(
    W,
    scales,
    decode,
    dtype,
    index,
    need = None,
):
    global _DISABLED
    nf4 = need is None
    _SEEN.add(index)
    key = (W.data_ptr(), dtype)
    stream = _raw_stream(index)
    with _lock:
        entry = _CACHE.get(key)
        if entry is not None:
            owner = None if entry[5] is None else entry[5]()
            if owner is not None and not _same_owner(owner, W):
                _pop(key)
                if isinstance(_owner(W), torch.nn.Parameter):
                    # Two live weights decode from one address: a block swap slot.
                    _SHARED.add(key)
                    STATS["shared"] += 1
                else:
                    STATS["stale"] += 1
                entry = None
            elif (
                entry[0].expired() or entry[1] != W._version or entry[2] != scales or owner is None
            ):
                _pop(key)
                STATS["stale"] += 1
        if key in _SHARED:
            return decode(False)
        STATS["misses"] += 1
        budget = _BUDGET.get(index, 0)
        if budget <= 0 or (entry is not None and key in _CACHE):
            return decode(False)  # no budget, or cached for another stream
        if index not in _CHECKED:
            # Once per step, at first admission, not per weight: memory taken since the safe point
            # shrinks the budget, so the reserve (2 x transient + margin) stays usable.
            _CHECKED.add(index)
            measured = _usable(index)
            if measured is None:
                _BUDGET[index] = 0
                return decode(False)
            usable, total, _ = measured
            reserve = int(TRANSIENT_SLACK * _TRANSIENT.get(index, 0)) + _margin(total)
            budget = max(min(budget, _cached_bytes(index) + usable - reserve), 0)
            _BUDGET[index] = budget
        if need is None:
            # Two NF4 values per packed byte; float quant storage (FSDP2 QLoRA) packs several bytes per element.
            need = W.numel() * W.element_size() * 2 * (torch.finfo(dtype).bits // 8)
        ref = _storage_ref(W) if _cached_bytes(index) + need <= budget else None
        if ref is None:
            STATS["declined"] += 1
            return decode(False)
        if _graph_pool_stream(index, stream):
            STATS["graph_pool"] += 1
            return decode(False)
        try:
            out = decode(True)
        except torch.cuda.OutOfMemoryError:
            out = None
        if out is None:
            _DISABLED = True
            clear_dequant_cache(oom = True)
            torch.cuda.empty_cache()
            return decode(False)
        _put(
            key,
            [
                ref,
                W._version,
                scales,
                stream,
                out.t() if nf4 and W.shape[0] == 1 else out,
                _owner_ref(W),
            ],
        )
        STATS["admits"] += 1
        STATS["bytes"] = _cached_bytes()
        return out


def _is_bnb_nf4(quant_state):
    # bitsandbytes' QuantState class (not the legacy list form, not FP8 / INT4 / packed states), NF4 only.
    cls = type(quant_state)
    return (
        cls.__name__ == "QuantState"
        and cls.__module__.startswith("bitsandbytes")
        and getattr(quant_state, "quant_type", None) == "nf4"
    )


def rows_of(X):
    """Matmul rows (tokens) of X; 0 while tracing, since a shape test on a SymInt adds a guard."""
    if torch.compiler.is_compiling():
        return 0
    return X.numel() // X.shape[-1] if X.dim() > 1 and X.shape[-1] else X.numel()


def dequantize(
    W,
    quant_state,
    use_global_buffer = False,
    dtype = None,
    rows = 0,
):
    """fast_dequantize(W, quant_state, ...) for the LoRA kernels' matmul sites, from the cache when it
    holds W. Eager only; callers must not write into the result. rows: rows_of(X) of the matmul."""
    from .utils import fast_dequantize

    if (
        _MODE is None
        or quant_state is None
        or torch.compiler.is_compiling()
        or not _is_bnb_nf4(quant_state)
        or not _eligible(W, quant_state.dtype)
    ):
        return fast_dequantize(W, quant_state, use_global_buffer = use_global_buffer, dtype = dtype)

    def decode(fresh):
        if fresh:
            return fast_dequantize(W, quant_state, use_global_buffer = False, dtype = dtype)
        return fast_dequantize(W, quant_state, use_global_buffer = use_global_buffer, dtype = dtype)

    state2 = getattr(quant_state, "state2", None)
    return _lookup(
        W,
        quant_state.absmax,
        decode,
        quant_state.dtype,
        rows,
        getattr(state2, "absmax", None),
        getattr(quant_state, "offset", None),
    )


# ----------------------------------------------------------------------------------------------------------
# Opaque so Inductor cannot reuse dense weight buffers; grad-off CUDA, cheaper than custom_op.


def _parts(quant_state):
    from .utils import _unpack_quant_state
    absmax, shape, dtype, blocksize, code, code2, absmax2, offset, blocksize2 = _unpack_quant_state(
        quant_state
    )
    return absmax, code2, absmax2, offset, code, int(blocksize), int(blocksize2), list(shape), dtype


def _dense_from_parts(
    W, absmax, code2, absmax2, offset, code, blocksize, blocksize2, shape, dtype, rows
):
    def decode(fresh):
        from .nf4 import dequantize_nf4
        out = dequantize_nf4(
            W, absmax, code2, absmax2, offset, code, blocksize, blocksize2, shape, dtype
        )
        return out.t() if W.shape[0] == 1 else out

    if (
        _MODE is None
        or _DISABLED
        or torch.is_inference_mode_enabled()
        or torch.cuda.is_current_stream_capturing()
    ):
        return decode(False)
    return _lookup(W, absmax, decode, dtype, rows, absmax2, offset)


def traced_route(W, quant_state):
    """True when a traced (Dynamo) caller should use the nf4_* ops below for this weight. Decided from
    the module constant and the quant state type only, so it adds no guards that change during a run."""
    if not _HAS_OPS or _MODE is None or quant_state is None or not _is_bnb_nf4(quant_state):
        return False
    from . import utils as _U

    if not getattr(_U, "_USE_NF4_KERNELS", False):
        return False
    if quant_state.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return False
    if getattr(quant_state, "state2", None) is not None and not hasattr(
        quant_state.state2, "absmax"
    ):
        return False
    return (
        torch.compiler.is_compiling()
        and not torch.is_grad_enabled()
        and isinstance(W, torch.Tensor)
        and W.dtype == torch.uint8
    )


def _out_features(W, shape):
    # X @ dense(W).t(): dense(W) is [N, K] for the packed weight and [K, N] for its .t() view.
    return shape[1] if W.shape[0] == 1 else shape[0]


def _matmul_impl(
    X, W, absmax, code2, absmax2, offset, code, blocksize, blocksize2, shape, dtype, XA, Bt, alpha
):
    Wd = _dense_from_parts(
        W, absmax, code2, absmax2, offset, code, blocksize, blocksize2, shape, dtype, X.shape[0]
    )
    if XA is None:
        if Wd.dtype != X.dtype:
            # nf4_matmul cast X to the autocast dtype, as autocast casts both matmul operands: Wd too.
            Wd = Wd.to(X.dtype)
        return torch.matmul(X, Wd.t())
    if _lora_first_addmm is None:
        _bind_lora_first()
    return _lora_first_addmm(X, Wd.t(), XA, Bt, alpha)


def _addmm_impl(
    out, X, W, absmax, code2, absmax2, offset, code, blocksize, blocksize2, shape, dtype
):
    Wd = _dense_from_parts(
        W, absmax, code2, absmax2, offset, code, blocksize, blocksize2, shape, dtype, X.shape[0]
    )
    if Wd.dtype != out.dtype:
        # NF4 decodes to the quant state's dtype, and in-place addmm_ needs matching dtypes (autocast skips it).
        Wd = Wd.to(out.dtype)
    out.addmm_(X, Wd.t())


_HAS_OPS = False
_lora_first_addmm = None
try:
    if hasattr(torch.ops.unsloth, "nf4_cached_matmul") and hasattr(
        torch.ops.unsloth, "nf4_cached_addmm_"
    ):
        _HAS_OPS = (
            True  # a re-executed module: the first definition (and its library) stays registered
        )
    else:
        _LIB = torch.library.Library("unsloth", "FRAGMENT")
        _PARTS_SCHEMA = (
            "Tensor W, Tensor absmax, Tensor? code2, Tensor? absmax2, Tensor? offset, Tensor code, "
            "int blocksize, int blocksize2, int[] shape, ScalarType dtype"
        )
        _LIB.define(
            f"nf4_cached_matmul(Tensor X, {_PARTS_SCHEMA}, Tensor? XA, Tensor? Bt, float alpha) -> Tensor"
        )
        _LIB.define(f"nf4_cached_addmm_(Tensor(a!) out, Tensor X, {_PARTS_SCHEMA}) -> ()")
        _LIB.impl("nf4_cached_matmul", _matmul_impl, "CUDA")
        _LIB.impl("nf4_cached_addmm_", _addmm_impl, "CUDA")

        @torch.library.register_fake("unsloth::nf4_cached_matmul", lib = _LIB)
        def _(
            X,
            W,
            absmax,
            code2,
            absmax2,
            offset,
            code,
            blocksize,
            blocksize2,
            shape,
            dtype,
            XA,
            Bt,
            alpha,
        ):
            return X.new_empty((X.shape[0], _out_features(W, shape)))

        @torch.library.register_fake("unsloth::nf4_cached_addmm_", lib = _LIB)
        def _(out, X, W, absmax, code2, absmax2, offset, code, blocksize, blocksize2, shape, dtype):
            return None

        _HAS_OPS = True
except Exception:
    _HAS_OPS = False


def _bind_lora_first():
    global _lora_first_addmm
    if _lora_first_addmm is None:
        from .utils import _lora_first_addmm as fn
        _lora_first_addmm = fn


_AUTOCAST_FLOATS = (torch.float32, torch.float16, torch.bfloat16)


def nf4_matmul(
    X,
    W,
    quant_state,
    XA = None,
    Bt = None,
    alpha = 1.0,
):
    """Traced X @ fast_dequantize(W).t() (XA None) or _lora_first_addmm(X, dense.t(), XA, Bt, alpha)."""
    if X.dim() != 2:
        shape = X.shape
        out = nf4_matmul(X.reshape(-1, shape[-1]), W, quant_state, XA, Bt, alpha)
        return out.view(*shape[:-1], out.shape[-1])
    if XA is None:
        # Autocast skips opaque ops, so cast X to the autocast dtype here (an fp16 X under bf16
        # autocast overflowed in fp16); the lora-first form is already opaque and uncast too.
        device = X.device.type
        if torch.is_autocast_enabled(device) and X.dtype in _AUTOCAST_FLOATS:
            dtype = torch.get_autocast_dtype(device)
            if X.dtype != dtype:
                X = X.to(dtype)
    return torch.ops.unsloth.nf4_cached_matmul(X, W, *_parts(quant_state), XA, Bt, float(alpha))


def nf4_addmm_(out, X, W, quant_state):
    """Traced out.addmm_(X, fast_dequantize(W).t()); returns out."""
    torch.ops.unsloth.nf4_cached_addmm_(out, X, W, *_parts(quant_state))
    return out


def nf4_lora_first(X, W, quant_state, XA, Bt, alpha):
    return nf4_matmul(X, W, quant_state, XA, Bt, alpha)


# Opaque ops: a compiled block's graph is the same whether or not a weight is cached.


def _gguf_bytes(shape, dtype):
    return int(shape[0]) * int(shape[1]) * (torch.finfo(dtype).bits // 8)


def _gguf_cacheable(packed, dtype):
    if _MODE is None or _DISABLED or not _eligible(packed, dtype):
        return False
    return (packed.data_ptr(), dtype) in _CACHE or _BUDGET.get(packed.device.index, 0) > 0


def _gguf_note(packed, dtype, rows):
    if _MODE is None or _DISABLED or not _eligible(packed, dtype):
        return
    index = packed.device.index
    if rows > _ROWS_NEW.get(index, 0) and not _EVALUATING[0]:
        _ROWS_NEW[index] = rows
        if rows > _ROWS_SEEN.get(index, 0) and index in _SHRINK_PEAK:
            _mark_growth(index)
    _SEEN.add(index)


def _gguf_lookup(packed, ggml_type, shape, dtype, inverse, rows):
    from ..models.gguf_packed import _effective_weight, gguf_eager_ops
    return _lookup(
        packed,
        None,
        # None when not admitted: the caller keeps the packed kernels instead of a dense decode per call.
        lambda fresh: (
            _effective_weight(packed, ggml_type, shape, dtype, inverse, gguf_eager_ops())
            if fresh
            else None
        ),
        dtype,
        rows,
        need = _gguf_bytes(shape, dtype),
    )


try:
    from unsloth_zoo import kept_outputs as _KEPT
except Exception:
    _KEPT = None

# Not unsloth_zoo's LINEARS, which stays set after any offloaded load.
KEEPING = [False]


def keeps_linear(inputs):
    return KEEPING[0] and inputs >= _KEPT.LINEAR_MIN_INPUTS and GGUF_OPS_SYMBOLIC


def _gguf_mm_impl(x, packed, ggml_type, shape, inverse, bias, transposed):
    if transposed or not KEEPING[0]:
        return _gguf_mm(x, packed, ggml_type, shape, inverse, bias, transposed)
    kind = _KEPT.linear_kind(shape[0], shape[1])
    kept = _KEPT.take(kind, [(x.shape[0], shape[0])], x.dtype)
    if kept is not None:
        return kept[0].read()
    y = _gguf_mm(x, packed, ggml_type, shape, inverse, bias, transposed)
    _KEPT.keep(kind, [y])
    return y


def _gguf_mm(x, packed, ggml_type, shape, inverse, bias, transposed):
    if _gguf_cacheable(packed, x.dtype):
        W = _gguf_lookup(packed, ggml_type, shape, x.dtype, inverse, x.shape[0])
        if W is not None:
            if transposed:
                return torch.matmul(x, W)
            return torch.nn.functional.linear(x, W, bias)
    else:
        _gguf_note(packed, x.dtype, x.shape[0])
    from ..models.gguf_packed import _packed_matmul, gguf_eager_ops
    return _packed_matmul(x, packed, ggml_type, shape, inverse, bias, transposed, gguf_eager_ops())


def _gguf_dense_impl(packed, ggml_type, shape, dtype, inverse, rows):
    if _gguf_cacheable(packed, dtype):
        W = _gguf_lookup(packed, ggml_type, shape, dtype, inverse, rows)
        if W is not None:
            return W
    else:
        _gguf_note(packed, dtype, rows)
    from ..models.gguf_packed import _effective_weight, gguf_eager_ops
    return _effective_weight(packed, ggml_type, shape, dtype, inverse, gguf_eager_ops())


def _gguf_mm_setup(ctx, inputs, output):
    x, packed, ggml_type, shape, inverse, bias, transposed = inputs
    ctx.save_for_backward(packed, inverse)
    ctx.ggml_type, ctx.shape, ctx.transposed = ggml_type, list(shape), transposed
    ctx.bias_grad = bias is not None and bias.requires_grad
    ctx.bias_rows = bias is not None and bias.dim() == 2


def _gguf_mm_backward(ctx, grad):
    # The packed base is frozen: dX decodes again, nothing 16-bit is saved.
    packed, inverse = ctx.saved_tensors
    grad_x = grad_bias = None
    if ctx.needs_input_grad[0]:
        grad_x = torch.ops.unsloth.gguf_cached_mm(
            grad.contiguous(), packed, ctx.ggml_type, ctx.shape, inverse, None, not ctx.transposed
        )
    if ctx.bias_grad:
        grad_bias = grad if ctx.bias_rows else grad.sum(0)
    return grad_x, None, None, None, None, grad_bias, None


_HAS_GGUF_OPS = False
# The ops take the ggml type as a SymInt and dX through autograd: a compiled block can run every type mix in one graph.
GGUF_OPS_SYMBOLIC = False
try:
    if hasattr(torch.ops.unsloth, "gguf_cached_mm") and hasattr(
        torch.ops.unsloth, "gguf_cached_dense"
    ):
        _HAS_GGUF_OPS = True
    else:
        _GGUF_LIB = torch.library.Library("unsloth", "FRAGMENT")
        _GGUF_LIB.define(
            "gguf_cached_mm(Tensor x, Tensor packed, SymInt ggml_type, SymInt[] shape, Tensor? inverse, "
            "Tensor? bias, bool transposed) -> Tensor"
        )
        _GGUF_LIB.define(
            "gguf_cached_dense(Tensor packed, SymInt ggml_type, SymInt[] shape, ScalarType dtype, "
            "Tensor? inverse, SymInt rows) -> Tensor"
        )
        _GGUF_LIB.impl("gguf_cached_mm", _gguf_mm_impl, "CUDA")
        _GGUF_LIB.impl("gguf_cached_dense", _gguf_dense_impl, "CUDA")

        @torch.library.register_fake("unsloth::gguf_cached_mm", lib = _GGUF_LIB)
        def _(x, packed, ggml_type, shape, inverse, bias, transposed):
            return x.new_empty((x.shape[0], shape[1] if transposed else shape[0]))

        @torch.library.register_fake("unsloth::gguf_cached_dense", lib = _GGUF_LIB)
        def _(packed, ggml_type, shape, dtype, inverse, rows):
            return packed.new_empty((shape[0], shape[1]), dtype = dtype)

        _HAS_GGUF_OPS = True
        try:
            torch.library.register_autograd(
                "unsloth::gguf_cached_mm",
                _gguf_mm_backward,
                setup_context = _gguf_mm_setup,
                lib = _GGUF_LIB,
            )
            GGUF_OPS_SYMBOLIC = True
        except Exception:
            GGUF_OPS_SYMBOLIC = False
except Exception:
    _HAS_GGUF_OPS = False


def _gguf_admits(reference):
    """reference: gguf_ops() is the torch reference decode (callers pass it: no import while tracing)."""
    return _MODE is not None and (_GGUF_EXPLICIT or reference)


def gguf_route(packed, reference):
    return _HAS_GGUF_OPS and packed.is_cuda and _gguf_admits(reference)


def _end_train():
    global _ACTIVE
    _ACTIVE = 0
    while _HOOKS:
        try:
            _HOOKS.pop().remove()
        except Exception:
            pass
    clear_dequant_cache(release = True)
    # The next train() may run another model or other data on these devices: what this run measured does not
    # size it, so a stale peak keeps the conservative bound until that run measures a new one.
    for index in list(_SHRINK_PEAK):
        _mark_growth(index)


def _input_shape(args, kwargs):
    """(tokens, sequence length) of a causal LM call, from input_ids or inputs_embeds."""
    x = kwargs.get("input_ids")
    embeds = x is None
    if embeds:
        x = kwargs.get("inputs_embeds")
    if x is None and args:
        x, embeds = args[0], False
    if not isinstance(x, torch.Tensor) or x.dim() < 1:
        return None
    if embeds:
        if x.dim() < 2:
            return None
        return x.numel() // max(x.shape[-1], 1), x.shape[-2]
    return x.numel(), x.shape[-1]


def _padded(kwargs):
    """A 2D attention mask with any zero: the forward may build a dense 4D mask before the first LoRA matmul."""
    mask = kwargs.get("attention_mask")
    if not isinstance(mask, torch.Tensor) or mask.dim() != 2 or mask.numel() == 0:
        return False
    try:
        return not bool(mask.all())
    except Exception:
        return True


def _model_pre_hook(module, args, kwargs):
    # Runs before the call allocates; a call bigger than any measured step drops the cache.
    if torch.compiler.is_compiling():
        # A whole-model torch.compile would trace this bookkeeping (graph breaks, guards); LoRA ops
        # check rows eagerly, and the safe point gives no budget as this never ran eagerly.
        return
    _PRE_RAN[0] += 1
    shape = _input_shape(args, kwargs)
    if shape is None:
        return
    tokens, length = shape
    # Only training calls widen the budget; eval or generation (module in eval mode) does not.
    if module is None or getattr(module, "training", True):
        if tokens > _SHAPE_NEW[0]:
            _SHAPE_NEW[0] = tokens
        if length > _SHAPE_NEW[1]:
            _SHAPE_NEW[1] = length
    mask = tokens * length if _padded(kwargs) else 0
    if mask > _PADDED_NEW[0] and (module is None or getattr(module, "training", True)):
        _PADDED_NEW[0] = mask
    if tokens > _SHAPE_SEEN[0] or length > _SHAPE_SEEN[1] or mask > _PADDED_SEEN[0]:
        if _CACHE or any(b > 0 for b in _BUDGET.values()):
            for index in list(_BUDGET):
                _drop_device(index, "shape_drops")
        if module is None or getattr(module, "training", True):
            # Cache empty: stale peak, not a smaller transient, sizes budget until remeasured.
            for index in list(_SHRINK_PEAK):
                _mark_growth(index)


_KNOWN_CALLBACK_PACKAGES = frozenset(
    ("transformers", "trl", "peft", "accelerate", "unsloth", "unsloth_zoo")
)


def _user_callbacks(callbacks):
    """Callbacks defined outside the libraries whose between-step code is known not to allocate GPU memory
    (their generation goes through for_inference, their evaluation through Trainer.evaluate)."""
    return [
        c for c in callbacks if type(c).__module__.split(".")[0] not in _KNOWN_CALLBACK_PACKAGES
    ]


def _has_nf4_weights(model):
    try:
        for module in model.modules():
            if _is_bnb_nf4(module.__dict__.get("quant_state")):
                return True
            if getattr(type(module), "_unsloth_gguf_packed_linear", False):
                from ..models.gguf_packed import gguf_ops
                if _gguf_admits(gguf_ops().name == "reference"):
                    return True
            for param in module._parameters.values():
                if _is_bnb_nf4(getattr(param, "quant_state", None)):
                    return True
        return False
    except Exception:
        return True  # cannot tell: keep the guarded behaviour


def _make_callback():
    from transformers.trainer_callback import TrainerCallback
    class UnslothDequantCacheScope(TrainerCallback):
        handler = None  # weak reference to the CallbackHandler holding this instance

        def on_train_begin(self, args, state, control, **kwargs):
            global _ACTIVE
            handler = self.handler() if self.handler is not None else None
            if handler is None:
                _ACTIVE = 0  # cannot see the other callbacks
            elif _MODE == "auto" and _user_callbacks(handler.callbacks):
                # A user callback runs between optimizer steps and may allocate anything there.
                _ACTIVE = 0
                STATS["user_callbacks_off"] += 1
            else:
                _ACTIVE = 1
            model = kwargs.get("model")
            if _ACTIVE and isinstance(model, torch.nn.Module) and not _has_nf4_weights(model):
                # Nothing to cache: no pre-hook (its padded-mask check reads the mask on the host every forward).
                _ACTIVE = 0
            if _ACTIVE and isinstance(model, torch.nn.Module) and not _HOOKS:
                try:
                    _HOOKS.append(
                        model.register_forward_pre_hook(_model_pre_hook, with_kwargs = True)
                    )
                except Exception:
                    _ACTIVE = 0  # cannot see the input sizes before the model allocates for them

        def on_step_end(self, args, state, control, **kwargs):
            if control.should_evaluate:
                clear_dequant_cache()  # evaluation follows this step: no budget until the next safe point

        def on_epoch_end(self, args, state, control, **kwargs):
            if control.should_evaluate:
                clear_dequant_cache()

        def on_train_end(self, args, state, control, **kwargs):
            _end_train()

    return UnslothDequantCacheScope


def install_trainer_scope():
    try:
        import transformers.trainer as T
    except Exception:
        return False
    import functools

    import weakref
    from transformers.trainer_callback import CallbackHandler

    Trainer = T.Trainer
    callbacks = getattr(T, "DEFAULT_CALLBACKS", None)
    if isinstance(callbacks, list) and not any(
        getattr(c, "__name__", "") == "UnslothDequantCacheScope" for c in callbacks
    ):
        callbacks.append(_make_callback())

    add_callback = CallbackHandler.add_callback
    if not getattr(add_callback, "_unsloth_dq_scope", False):

        @functools.wraps(add_callback)
        def scoped_add_callback(self, callback):
            out = add_callback(self, callback)
            for cb in self.callbacks:
                if type(cb).__name__ == "UnslothDequantCacheScope" and cb.handler is None:
                    cb.handler = weakref.ref(self)
            return out

        scoped_add_callback._unsloth_dq_scope = True
        CallbackHandler.add_callback = scoped_add_callback

    train = Trainer.train
    if not getattr(train, "_unsloth_dq_scope", False):

        @functools.wraps(train)
        def scoped_train(self, *args, **kwargs):
            try:
                return train(self, *args, **kwargs)
            finally:
                _end_train()

        scoped_train._unsloth_dq_scope = True
        Trainer.train = scoped_train

    def uncached(method):
        @functools.wraps(method)
        def run(self, *args, **kwargs):
            clear_dequant_cache()
            _EVALUATING[0] += 1
            try:
                return method(self, *args, **kwargs)
            finally:
                _EVALUATING[0] -= 1

        run._unsloth_dq_scope = True
        return run

    for name in ("evaluate", "predict"):
        method = getattr(Trainer, name, None)
        if method is not None and not getattr(method, "_unsloth_dq_scope", False):
            setattr(Trainer, name, uncached(method))
    return True


if _MODE is not None:
    try:
        install_trainer_scope()
    except Exception:
        pass
