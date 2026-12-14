# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""UNSLOTH_OFFLOAD_OPTIMIZER_STATE=1: state on host, chunked to GPU in step; parameter-local only.

On CUDA the chunk copies overlap the step through a fixed staging ring no larger than one serial
chunk (UNSLOTH_OFFLOAD_OPTIMIZER_STATE_OVERLAP=0 keeps them serial).

UNSLOTH_OFFLOAD_OPTIMIZER_STATE_RESIDENT = auto keeps the largest weights' state on the GPU within the
memory the first steps left unused (minus max(1 GiB, 5%)), or = <GiB> as the budget. Sized once: batches that
later grow can run out of memory, so use a fixed budget when shapes vary.

UNSLOTH_OFFLOAD_OPTIMIZER_STATE_SEGMENT_MB (default 64, 0 = off): bfloat16 stochastic rounding steps a weight
with larger state in element ranges, bitwise identical, so its copies overlap the step.

Adam(W) and AdamWBF16 weights with state over the chunk cap step in element ranges (UNSLOTH_OFFLOAD_OPTIMIZER_STATE_TILE=0
disables). AdamWBF16 builds such a weight's first-step state on the host and keys each range's stochastic rounding
by its element offset, so ranges match the whole-weight step bit for bit.

Pinned state is capped at this local rank's share of free host RAM (UNSLOTH_OFFLOAD_OPTIMIZER_STATE_PIN_GB overrides);
state past the cap stays pageable. Train end unpins it (UNSLOTH_OFFLOAD_OPTIMIZER_STATE_UNPIN_AT_END=0 keeps it).

UNSLOTH_OFFLOAD_OPTIMIZER_STATE_ZERO_COPY=1 (opt-in, CUDA, torch.optim steps): the step runs on device aliases of the
pinned host state; between steps the state is plain host tensors, as without it. Anything it cannot alias uses the ring."""

import contextlib
import copy
import inspect
import os

import torch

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
    "optimizer_state_offload_enabled",
    "offload_optimizer_state",
    "install_optimizer_state_offload",
]

_ENV = "UNSLOTH_OFFLOAD_OPTIMIZER_STATE"
# A failed pin can be transient (host pressure): retry it this many times per buffer.
_PIN_ATTEMPTS = 3
_PIN_NOTICE = False
_EXACT_PINNED_ASKED = False


def _request_exact_pinned():
    # torch rounds pinned blocks up to a power of two (192 MiB pins 256 MiB); Unsloth Zoo turns on exact
    # blocks (torch 2.14+ CUDA) only from its gradient checkpointing, so ask before the first pin.
    global _EXACT_PINNED_ASKED
    if _EXACT_PINNED_ASKED:
        return
    _EXACT_PINNED_ASKED = True
    try:
        from unsloth_zoo.gradient_checkpointing import _maybe_enable_exact_pinned
        _maybe_enable_exact_pinned()
    except Exception:
        pass


try:
    from torch.distributed.tensor import DTensor
except Exception:
    DTensor = None


_GIB = 1 << 30
_PIN_BUDGET_NOTICE = False


def _local_world_size():
    try:
        return max(1, int(os.environ.get("LOCAL_WORLD_SIZE", "1")))
    except ValueError:
        return 1


def _host_memory():
    """(total, available) host RAM, cgroup and Windows commit aware through Unsloth Zoo when present."""
    try:
        from unsloth_zoo.memory_budget import host_memory_bytes
    except Exception:
        import psutil
        vm = psutil.virtual_memory()
        return vm.total, vm.available
    return host_memory_bytes()


def _pin_budget_bytes():
    value = os.environ.get(_ENV + "_PIN_GB", "").strip()
    if value:
        try:
            return max(0, int(float(value) * _GIB))
        except ValueError:
            pass
    try:
        total, available = _host_memory()
        total, available = int(total), int(available)
    except Exception:
        return None
    reserve = max(min(4 * _GIB, total // 4), int(total * 0.15))
    return max(0, available - reserve) // _local_world_size()


class _PinCharges(dict):
    """Pinned bytes per (param, key); `total` is exact only while every write goes through these methods."""

    __slots__ = ("total",)

    def __init__(self):
        super().__init__()
        self.total = 0

    def __setitem__(self, entry, nbytes):
        self.total += nbytes - dict.get(self, entry, 0)
        dict.__setitem__(self, entry, nbytes)

    def __delitem__(self, entry):
        self.total -= dict.pop(self, entry)

    def pop(self, entry, *default):
        if entry in self:
            nbytes = dict.pop(self, entry)
            self.total -= nbytes
            return nbytes
        return dict.pop(self, entry, *default)

    def setdefault(
        self,
        entry,
        nbytes = None,
    ):
        if entry not in self:
            self[entry] = nbytes
        return dict.__getitem__(self, entry)

    def update(self, *args, **kwargs):
        for entry, nbytes in dict(*args, **kwargs).items():
            self[entry] = nbytes

    def popitem(self):
        entry, nbytes = dict.popitem(self)
        self.total -= nbytes
        return entry, nbytes

    def clear(self):
        dict.clear(self)
        self.total = 0


class _PinBudget:
    def __init__(self):
        self.limit = None
        self.read = False
        self.pinned = _PinCharges()


def _unpin_at_end():
    return os.environ.get(_ENV + "_UNPIN_AT_END", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _chunk_bytes():
    try:
        mb = float(os.environ.get(_ENV + "_CHUNK_MB", "1024"))
    except ValueError:
        mb = 1024.0
    return int(mb * 2**20) if mb > 0 else float("inf")


def _tile_enabled():
    return os.environ.get(_ENV + "_TILE", "1").strip().lower() not in ("0", "false", "no", "off")


# Element-wise steps: state is weight-shaped (or the scalar step), so a range steps on its own.
_TILEABLE_STEP_MODULES = ("torch.optim.adam", "torch.optim.adamw")


# torch's step hook wrapper; a user @functools.wraps(Parent.step) override also copies .hooked and __wrapped__.
_PROFILE_STEP_CODE = torch.optim.Optimizer.profile_hook_step(lambda self: None).__code__


def _is_profile_hook(step):
    return getattr(step, "__code__", None) is _PROFILE_STEP_CODE


def _unhooked(step):
    while _is_profile_hook(step) and getattr(step, "__wrapped__", None) is not None:
        step = step.__wrapped__
    return step


def _step_owners(optimizer):
    """Step owners in the MRO; skips a subclass that only wraps an inherited step (torch hooks the instance's class)."""
    mro = type(optimizer).__mro__
    for i, cls in enumerate(mro):
        step = vars(cls).get("step")
        if step is None:
            continue
        inner = _unhooked(step)
        if inner is not step and any(
            _unhooked(vars(base).get("step")) is inner
            for base in mro[i + 1 :]
            if "step" in vars(base)
        ):
            continue
        yield cls


def _tileable_optimizer(optimizer):
    for cls in _step_owners(optimizer):
        if cls.__module__.startswith("bitsandbytes.optim"):
            return _bnb_tileable(optimizer)
        return cls.__module__ in _TILEABLE_STEP_MODULES or vars(cls).get(
            "_unsloth_tileable_step", False
        )
    return False


def _bnb_tileable(optimizer):
    """bitsandbytes 32-bit state (the 32-bit nn.Embedding override under 8-bit optimizers) is element-wise,
    unless a whole-weight norm is read: max_unorm (LAMB, LARS) or percentile clipping (older releases)."""
    args = getattr(optimizer, "args", None)
    if args is None or not callable(getattr(optimizer, "get_config", None)):
        return False
    if getattr(optimizer, "mng", None) is None or not hasattr(optimizer, "initialized"):
        return False
    if (getattr(args, "max_unorm", 0.0) or 0.0) > 0.0:
        return False
    # percentile_clipping 0 clips at the history's minimum: only None / 100 mean off
    if _clipping_on(getattr(args, "percentile_clipping", 100)):
        return False
    # AdEMAMix keeps a double-sized state1, not weight-shaped.
    return "ademamix" not in type(optimizer).__name__.lower() and not _pages_state(optimizer)


def _clipping_on(percentile):
    return percentile is not None and percentile < 100


def _bnb_32bit_keys(optimizer, param, config):
    """State keys a bitsandbytes first step creates in fp32 for param, or None if 8-bit or not element-wise."""
    # Per-weight overrides can turn on whole-weight norms the optimizer-wide check did not see.
    if (config.get("max_unorm", 0.0) or 0.0) > 0.0:
        return None
    if _clipping_on(config.get("percentile_clipping", 100)):
        return None
    if config.get("optim_bits") != 32 and param.numel() >= config.get("min_8bit_size", 4096):
        return None
    names = {cls.__name__ for cls in type(optimizer).__mro__}
    if "Optimizer2State" in names:
        return ["state1", "state2"]
    if "Optimizer1State" in names:
        return ["state1"]
    return None


def optimizer_state_offload_enabled():
    return os.environ.get(_ENV, "0").strip().lower() in ("1", "true", "yes", "on")


def _overlap_enabled():
    return os.environ.get(_ENV + "_OVERLAP", "1").strip().lower() not in ("0", "false", "no", "off")


def _zero_copy_enabled():
    return os.environ.get(_ENV + "_ZERO_COPY", "0").strip().lower() in ("1", "true", "yes", "on")


class _HostMapping:
    """__cuda_array_interface__ over pinned host memory; unified addressing maps it at the same device pointer."""

    def __init__(self, host):
        self.host = host  # keeps the host buffer alive for the alias's lifetime
        self.__cuda_array_interface__ = {
            "shape": (host.numel() * host.element_size(),),
            "typestr": "|u1",
            "data": (host.data_ptr(), False),
            "version": 3,
            "strides": None,
        }


def _device_alias(host, device):
    if not host.is_pinned() or not host.is_contiguous() or host.numel() == 0:
        return None
    try:
        with torch.cuda.device(device):
            raw = torch.as_tensor(_HostMapping(host), device = device)
    except Exception:
        return None
    if raw.data_ptr() != host.data_ptr() or raw.device != device:
        return None
    return raw.view(host.dtype).view(host.shape)


def _resident_setting():
    value = os.environ.get(_ENV + "_RESIDENT", "0").strip().lower()
    if value in ("", "0", "false", "no", "off"):
        return None
    if value in ("1", "auto", "true", "yes", "on"):
        return "auto"
    try:
        gib = float(value)
    except ValueError:
        return None
    return int(gib * 2**30) if gib > 0 else None


def _segment_bytes():
    try:
        mb = float(os.environ.get(_ENV + "_SEGMENT_MB", "64"))
    except ValueError:
        return 0
    return int(mb * 2**20) if mb > 0 else 0


_HINTED = False  # the unused-GPU-memory hint prints once per process

# Element ranges are multiples of the one-pass kernel's block.
_SEGMENT_ALIGN = 1024


_RING_ALIGN = 512
_RING_PARTS = 4
# Each range is one optimizer call: a tiny cap must not split a weight into thousands of them.
_TILE_MIN_ELEMENTS = 1 << 18
_TILE_MAX_RANGES = 64
_RING_SEGMENT_BYTES = 64 << 20


def _pages_state(optimizer):
    # Unsloth's bitsandbytes stand-in accepts is_paged but keeps the state in device memory.
    if getattr(optimizer, "_unsloth_state_not_paged", False):
        return False
    return bool(getattr(optimizer, "is_paged", False))


def _innermost(optimizer):
    # accelerate's AcceleratedOptimizer is itself an Optimizer subclass wrapping .optimizer.
    while isinstance(getattr(optimizer, "optimizer", None), torch.optim.Optimizer):
        optimizer = optimizer.optimizer
    return optimizer


# Classes whose step only touches parameters that have a gradient, so stepping one chunk at a time
# is the same update.
_CHUNK_SAFE_MODULES = (
    "torch.optim.",
    "bitsandbytes.",
    "transformers.optimization",
    "unsloth.optimizers.",
    "torchao.optim.adam",
)


# Schedule-free steps also advance group bookkeeping (k, weight_sum, lr_max) on every call: chunk calls
# restore it, so only the step's own gradient-free call advances it. Closure variants and the wrapper step unchunked.
_GROUP_REPLAY_MODULES = (
    "schedulefree.adamw_schedulefree",
    "schedulefree.radam_schedulefree",
    "schedulefree.sgd_schedulefree",
)


def _group_replay_step(optimizer):
    for cls in type(optimizer).__mro__:
        if "step" in vars(cls):
            return cls.__module__ in _GROUP_REPLAY_MODULES
    return False


def _replaying_groups(step, groups):
    saved = [{k: v for k, v in g.items() if k != "params"} for g in groups]

    def run(optimizer, *args, **kwargs):
        try:
            return step(optimizer, *args, **kwargs)
        finally:
            for group, values in zip(groups, saved):
                for key in [k for k in group if k != "params" and k not in values]:
                    del group[key]
                group.update(values)

    return run


def _grad_only_step(optimizer):
    for cls in type(optimizer).__mro__:
        if "step" in vars(cls):
            # torch.optim.Muon and Adafactor are defined with __module__ = "torch.optim" (no trailing dot).
            return cls.__module__ == "torch.optim" or cls.__module__.startswith(_CHUNK_SAFE_MODULES)
    return False


def _unhooked_step(optimizer):
    # unhooked steps live in the instance dict: accelerate swaps the instance step, and the class step would skip them.
    for name in (
        "_unsloth_torchao_fast_4bit_step",
        "_unsloth_torchao_fast_8bit_step",
        "_unsloth_torchao_chunked_step_fn",
    ):
        own = vars(optimizer).get(name)
        if own is not None:
            return own
    step = type(optimizer).step
    if _is_profile_hook(step):
        step = getattr(step, "__wrapped__", step)
    return step


def _chunk_safe(optimizer):
    # Q-GaLore weight_quant swaps p.data for a one element placeholder inside step, so the full
    # size gradients hidden between chunks can no longer be put back on it.
    if any(group.get("weight_quant", False) for group in optimizer.param_groups):
        return False
    # Muon on FSDP2 shards runs collectives inside its step: per-rank chunks would pair different calls and hang.
    unsafe = getattr(_innermost(optimizer), "_unsloth_chunk_unsafe", None)
    if callable(unsafe) and unsafe():
        return False
    return _grad_only_step(optimizer) or _group_replay_step(optimizer)


def _tensor_attrs(value):
    # Tensors held by state objects such as GaLoreProjector (__slots__, no __dict__).
    if isinstance(value, (torch.Tensor, dict, list, tuple, str, int, float, bool)) or value is None:
        return ()
    names = set(getattr(value, "__dict__", ()))
    for cls in type(value).__mro__:
        slots = vars(cls).get("__slots__", ())
        names.update((slots,) if isinstance(slots, str) else slots)
    return [
        (name, getattr(value, name))
        for name in sorted(names)
        if isinstance(getattr(value, name, None), torch.Tensor)
    ]


def _held_tensors(value):
    if isinstance(value, torch.Tensor):
        return [value]
    # LBFGS keeps its history (old_dirs, old_stps, ro) as lists of tensors.
    if isinstance(value, (list, tuple)):
        return [v for v in value if isinstance(v, torch.Tensor)]
    return [t for _, t in _tensor_attrs(value)]


def _local(tensor):
    """This rank's shard of a DTensor (FSDP2), whose numel() is the global one; else the tensor."""
    if DTensor is not None and isinstance(tensor, DTensor):
        return tensor._local_tensor
    return tensor


def _with_local(value, local):
    """`local` in the place of `value`: a DTensor keeps its wrapper (DCP sees the stock layout)."""
    if DTensor is not None and isinstance(value, DTensor):
        value = copy.copy(value)
        value._local_tensor = local
        return value
    return local


def _inner_tensors(tensor):
    if type(tensor) in (torch.Tensor, torch.nn.Parameter):
        return None
    flatten = getattr(tensor, "__tensor_flatten__", None)
    if flatten is None or getattr(type(tensor), "__tensor_unflatten__", None) is None:
        return None
    try:
        names, context = flatten()
        return {name: getattr(tensor, name) for name in names}, context
    except Exception:
        return None


def _nbytes(tensor):
    inner = _inner_tensors(tensor)
    if inner is not None:
        return sum(_nbytes(t) for t in inner[0].values())
    return tensor.numel() * tensor.element_size()


def _pinned_size(nbytes):
    # torch's host allocator pins a power of two unless Unsloth Zoo enabled exact blocks (over its threshold).
    if nbytes <= 0:
        return 0
    try:
        from unsloth_zoo import gradient_checkpointing as _gc
        if _gc._GC_PINNED_EXACT and nbytes > (_gc._GC_PINNED_EXACT_MB << 20):
            return nbytes
    except Exception:
        pass
    return 1 << (nbytes - 1).bit_length()


def _pinned_nbytes(tensor):
    inner = _inner_tensors(tensor)
    if inner is not None:
        return sum(_pinned_nbytes(t) for t in inner[0].values())
    return _pinned_size(tensor.numel() * tensor.element_size())


def _rebuilt(tensor, inner):
    return type(tensor).__tensor_unflatten__(inner[0], inner[1], tensor.size(), tensor.stride())


def _empty_host(src, pin_memory):
    inner = _inner_tensors(src)
    if inner is None:
        return torch.empty(src.shape, dtype = src.dtype, device = "cpu", pin_memory = pin_memory)
    return _rebuilt(src, ({n: _empty_host(t, pin_memory) for n, t in inner[0].items()}, inner[1]))


def _same_layout(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    inner_a, inner_b = _inner_tensors(a), _inner_tensors(b)
    if inner_a is None or inner_b is None:
        return inner_a is None and inner_b is None
    if type(a) is not type(b):
        return False
    try:
        same_context = bool(inner_a[1] == inner_b[1])
    except Exception:
        return False
    return (
        same_context
        and inner_a[0].keys() == inner_b[0].keys()
        and all(_same_layout(inner_a[0][n], inner_b[0][n]) for n in inner_a[0])
    )


def _copy_into(dst, src, non_blocking):
    # Recurse: dense copy_ dequantizes packed state; subclass copy_ ignores non_blocking.
    inner = _inner_tensors(src)
    if inner is None:
        dst.copy_(src, non_blocking = non_blocking)
        return
    held = _inner_tensors(dst)[0]
    for name, value in inner[0].items():
        _copy_into(held[name], value, non_blocking)


def _to_device(tensor, device):
    inner = _inner_tensors(tensor)
    if inner is None:
        return tensor.to(device, non_blocking = True)
    return _rebuilt(tensor, ({n: _to_device(t, device) for n, t in inner[0].items()}, inner[1]))


def _local_nbytes(tensor):
    return _nbytes(_local(tensor))


def _source_device(local, param, key, device_of):
    if local.device.type != "cpu":
        return local.device
    return device_of(param, key, local) if device_of is not None else None


def _synchronize(device):
    module = getattr(torch, device.type, None)
    sync = getattr(module, "synchronize", None)
    if sync is not None:
        # torch.mps.synchronize takes no device argument.
        sync() if device.type == "mps" else sync(device)


def _plain_copy_source(tensor, host):
    # A tensor the side stream can copy straight into `host` (no temporary on that stream).
    return (
        type(tensor) is torch.Tensor
        and tensor.device.type == "cuda"
        and tensor.dtype == host.dtype
        and tensor.shape == host.shape
        and tensor.is_contiguous()
    )


class _Inner:
    """Ring key of one inner tensor of a packed state subclass (torchao OptimState codes, scale, qmap)."""

    __slots__ = ("key", "name")

    def __init__(self, key, name):
        self.key, self.name = key, name


class _Ring:
    """Device staging buffer: copies in on one side stream, out on another, events order reuse.
    Nothing is allocated on a side stream (record_stream only on state a step replaced)."""

    def __init__(self, device, capacity, streams):
        self.device, self.capacity = device, capacity
        self.compute = torch.cuda.current_stream(device)
        self.h2d, self.d2h = streams
        self.buffer = torch.empty(capacity, dtype = torch.uint8, device = device)
        # The buffer may reuse memory the compute stream is still working on.
        self.h2d.wait_stream(self.compute)
        self.d2h.wait_stream(self.compute)
        self.head = 0
        self.live = []
        self.done = []  # (start, end, event) of copied out ranges, in copy order
        self.packed = {}  # (param, key) -> state subclass rebuilt on its staged inner tensors

    def place(self, tensors):
        """Copy [(param, key, host, padded bytes)] in: (views, ready event, range), or None if full."""
        nbytes = sum(t[3] for t in tensors)
        start = 0 if self.head + nbytes > self.capacity else self.head
        end = start + nbytes
        if any(s < end and start < e for s, e in self.live):
            return None
        last = -1
        for i, (s, e, _) in enumerate(self.done):
            if s < end and start < e:
                last = i
        if last >= 0:
            # Copies out finish in order, so the newest overlapping one covers the older ones.
            self.h2d.wait_event(self.done[last][2])
            self.done = self.done[last + 1 :]
        views, offset = [], start
        with torch.cuda.stream(self.h2d):
            for p, key, host, n, *whole in tensors:
                raw = self.buffer[offset : offset + host.numel() * host.element_size()]
                view = raw.view(host.dtype).view(host.shape)
                view.copy_(host, non_blocking = True)
                # host may be a range of the state's buffer: the state gets whole back.
                views.append((p, key, host, view, offset, n, whole[0] if whole else host))
                offset += n
        ready = torch.cuda.Event()
        ready.record(self.h2d)
        self.live.append((start, end))
        self.head = end
        return views, ready, (start, end)

    def use(self, placed, state):
        views, ready, _ = placed
        self.compute.wait_event(ready)
        inner = {}
        for p, key, _, view, *_ in views:
            if type(key) is _Inner:
                inner.setdefault((p, key.key), {})[key.name] = view
            else:
                state[p][key] = _with_local(state[p][key], view)
        for (p, key), tensors in inner.items():
            host = _local(state[p][key])
            staged = _rebuilt(host, (tensors, _inner_tensors(host)[1]))
            self.packed[(p, key)] = staged
            state[p][key] = _with_local(state[p][key], staged)

    def copy_out(self, placed, state):
        views, _, (start, end) = placed
        stepped = torch.cuda.Event()
        stepped.record(self.compute)
        self.d2h.wait_event(stepped)
        segment, copied = start, 0
        with torch.cuda.stream(self.d2h):
            for p, key, host, view, offset, n, whole in views:
                packed = type(key) is _Inner
                if packed:
                    key = key.key
                current = state[p].get(key)
                local = _local(current)
                if packed:
                    # The step updates a packed state in place; one replaced by the step is left to offload().
                    staged = self.packed.pop((p, key), None)
                    if local is not whole and (staged is None or local is not staged):
                        continue
                    host.copy_(view, non_blocking = True)
                elif local is view:
                    host.copy_(view, non_blocking = True)
                elif _plain_copy_source(local, host):
                    # Replaced by the step (bfloat16 stochastic rounding stores new moments).
                    host.copy_(local, non_blocking = True)
                    local.record_stream(self.d2h)
                else:
                    continue
                state[p][key] = _with_local(current, whole)
                copied += n
                if copied >= _RING_SEGMENT_BYTES:
                    event = torch.cuda.Event()
                    event.record(self.d2h)
                    self.done.append((segment, offset + n, event))
                    segment, copied = offset + n, 0
        event = torch.cuda.Event()
        event.record(self.d2h)
        self.done.append((segment, end, event))
        self.live.remove((start, end))

    def close(self):
        # The buffer goes back to the compute stream's pool only after every copy.
        self.compute.wait_stream(self.h2d)
        self.compute.wait_stream(self.d2h)
        self.buffer = None


class _Sequence:
    __slots__ = ("ring", "parts", "placed", "next", "current", "stopped", "segments")

    def __init__(
        self,
        ring,
        parts,
        segments = None,
    ):
        self.ring, self.parts = ring, parts
        self.placed = []
        self.next = 0
        self.current = None
        self.stopped = False
        self.segments = segments or {}  # param -> [(start, end)] element ranges, one step call each


class _StateOffloader:
    def __init__(
        self,
        optimizer,
        pin_memory = True,
        chunk_bytes = None,
        pin_budget = None,
    ):
        self.optimizer = optimizer
        self.pin_memory = pin_memory
        self.pageable = {}  # (param, key) -> failed pin attempts
        self.budget = pin_budget if pin_budget is not None else _PinBudget()
        self.pinned = self.budget.pinned
        self.unpinned_bytes = 0
        self.pin_failures = 0
        self.chunk_bytes = chunk_bytes if chunk_bytes is not None else _chunk_bytes()
        self.buffers = {}
        self.offloaded = {}
        self.offloaded_bytes = 0
        self.steps = 0
        self.inside = False
        self.hidden = None
        self.pending = set()
        self.overlapped_steps = 0
        self.streams = None
        self.sequence = None
        self.ring_oom_fallbacks = 0
        self.zero_copy_steps = 0
        self.tiled_steps = 0
        self.zero_copy_failed = False
        self.aliases = {}
        self.resident = set()
        self.saved_overrides = None
        self.params = [p for group in optimizer.param_groups for p in group["params"]]
        self.resident_bytes = 0
        self.resident_decided = False
        self.stepped = False
        self.last_params = None

    def _resident_candidates(self):
        by_param = {}
        for (param, key), device in self.offloaded.items():
            by_param.setdefault(param, []).append((key, device))
        device, out = None, []
        for param, entries in by_param.items():
            if param in self.resident or any(isinstance(key, tuple) for key, _ in entries):
                continue
            devices = {d for _, d in entries}
            if len(devices) != 1:
                continue
            (here,) = devices
            if here.type != "cuda":
                continue
            if device is None:
                device = here
            elif here != device:
                return None, []
            nbytes = sum(
                _nbytes(self.buffers[(param, key)])
                for key, _ in entries
                if (param, key) in self.buffers
            )
            out.append((nbytes, param))
        return device, out

    def _decide_resident(self):
        """Once: keep the largest weights' state on the GPU within the unused memory (or the given budget)."""
        if self.resident_decided or not self.stepped or self.sequence is not None:
            return
        # Per-weight steps: wait until every weight with a gradient has state.
        state = self.optimizer.state
        if any(p.grad is not None and not state.get(p) for p in self.params):
            return
        setting = _resident_setting()
        self.resident_decided = True
        if not torch.cuda.is_available():
            return
        device, candidates = self._resident_candidates()
        if device is None or not candidates:
            return
        budget = setting if setting not in (None, "auto") else self._unused_gpu_bytes(device)
        if budget is None:
            return
        if setting is None:
            global _HINTED
            if budget >= 1 << 30 and not _HINTED:
                _HINTED = True
                print(
                    f"Unsloth: {budget / 2**30:.1f} GB of GPU memory stayed unused while optimizer state is offloaded; "
                    "UNSLOTH_OFFLOAD_OPTIMIZER_STATE_RESIDENT=auto keeps that much state on the GPU (faster steps)."
                )
            return
        chosen, used = [], 0
        for nbytes, param in sorted(candidates, key = lambda c: -c[0]):
            if used + nbytes <= budget:
                chosen.append(param)
                used += nbytes
        if not chosen:
            return
        self._pin_resident(chosen)
        streamed = sum(n for n, _ in candidates) - used
        print(
            f"Unsloth: keeping {used / 2**30:.2f} GB of optimizer state on the GPU ({len(chosen)} weights), "
            f"{streamed / 2**30:.2f} GB stays on the host (UNSLOTH_OFFLOAD_OPTIMIZER_STATE_RESIDENT)."
        )

    def _unused_gpu_bytes(self, device):
        try:
            free, total = torch.cuda.mem_get_info(device)
        except Exception:
            return None
        reserved = torch.cuda.memory_reserved(device)
        peak = torch.cuda.max_memory_reserved(device)
        try:
            total = min(total, int(torch.cuda.get_per_process_memory_fraction(device) * total))
        except Exception:
            pass
        return min(free + reserved, total) - peak - max(1 << 30, int(0.05 * total))

    def _pin_resident(self, params):
        params = [p for p in params if p in self.optimizer.state]
        self.resident.update(params)
        self.restore(params)
        mine = set(params)
        for entry in [k for k in self.offloaded if k[0] in mine]:
            self.offloaded.pop(entry, None)
            # Recycle a pinned buffer only after the non_blocking copy reading it.
            self.buffers.pop(entry, None)
            self.pageable.pop(entry, None)
            self.pinned.pop(entry, None)
            self.aliases.pop(entry, None)
        self.resident_bytes = sum(
            _local_nbytes(t)
            for p in self.resident
            for v in self.optimizer.state.get(p, {}).values()
            for t in _held_tensors(v)
            if _local(t).device.type != "cpu"
        )
        self.offloaded_bytes = sum(_nbytes(b) for b in self.buffers.values())
        empty = getattr(torch._C, "_host_emptyCache", None)
        if callable(empty) and params:
            # Return freed pinned buffers to the OS once copies are done.
            for device in {p.device for p in params if p.device.type == "cuda"}:
                _synchronize(device)
            empty()

    def _host_buffer(self, param, key, src):
        entry = (param, key)
        buffer = self.buffers.get(entry)
        fits = buffer is not None and _same_layout(buffer, src)
        failed = self.pageable.get(entry)
        if not fits or (self.pin_memory and failed is not None and failed < _PIN_ATTEMPTS):
            pinned = None
            if self.pin_memory and self._pin_allowed(entry, _pinned_nbytes(src)):
                _request_exact_pinned()
                try:
                    pinned = _empty_host(src, pin_memory = True)
                except RuntimeError:
                    # No pinnable host memory (some WSL / container setups): pageable still works.
                    self._pin_failed(entry)
            if pinned is not None:
                buffer = pinned
                self.pageable.pop(entry, None)
                self.pinned[entry] = _pinned_nbytes(pinned)
            elif not fits:
                buffer = _empty_host(src, pin_memory = False)
                self.pinned.pop(entry, None)
            self.buffers[entry] = buffer
        _copy_into(buffer, src, non_blocking = self.pin_memory and entry not in self.pageable)
        return buffer

    def _pin_allowed(self, entry, nbytes):
        global _PIN_BUDGET_NOTICE
        budget = self.budget
        if not budget.read:
            budget.read = True
            budget.limit = _pin_budget_bytes()
        if budget.limit is None:
            return True
        used = self.pinned.total - self.pinned.get(entry, 0)
        if used + nbytes <= budget.limit:
            return True
        self.pageable[entry] = _PIN_ATTEMPTS
        if not _PIN_BUDGET_NOTICE:
            _PIN_BUDGET_NOTICE = True
            print(
                f"Unsloth: offloaded optimizer state past {budget.limit / _GIB:.1f} GB (this rank's share of free "
                "host RAM) stays in pageable memory so the OS can swap it; set "
                f"{_ENV}_PIN_GB to change the cap."
            )
        return False

    def release_pinned(self):
        # This optimizer's own buffers: layerwise optimizers share the pinned table.
        entries = {e for e in self.buffers if e in self.pinned and e in self.offloaded}
        if not entries or self.inside:
            return 0
        # The last step's non_blocking copies into the pinned buffers must have landed.
        for device in set(self.offloaded.values()) | self.pending:
            if device.type != "cpu":
                _synchronize(device)
        self.pending = set()
        released = sum(self.pinned[e] for e in entries)
        for entry in entries:
            self.buffers.pop(entry, None)
        pin_memory, self.pin_memory = self.pin_memory, False
        try:
            self.offload(
                device_of = lambda param, key, local: self.offloaded.get((param, key))
                if (param, key) in entries
                else None
            )
        finally:
            self.pin_memory = pin_memory
        for entry in entries:
            self.pinned.pop(entry, None)
            if entry in self.buffers:
                self.pageable[entry] = 0
        if not self.pinned:
            self.budget.read = False  # the next run measures free RAM again
        self.aliases.clear()  # zero-copy aliases point at the released blocks
        self.offloaded_bytes = sum(_nbytes(b) for b in self.buffers.values())
        self.unpinned_bytes += released
        empty = getattr(torch._C, "_host_emptyCache", None)
        if callable(empty):
            try:
                empty()
            except Exception:
                pass
        return released

    def _pin_failed(self, entry):
        global _PIN_NOTICE
        self.pageable[entry] = self.pageable.get(entry, 0) + 1
        self.pin_failures += 1
        if not _PIN_NOTICE:
            _PIN_NOTICE = True
            print(
                "Unsloth: could not pin host memory for offloaded optimizer state; that state uses "
                "pageable memory (slower copies, no overlap) and retries the pin on later steps."
            )

    def _states(self, params):
        if params is None:
            return list(self.optimizer.state.items())
        state = self.optimizer.state
        return [(p, state[p]) for p in params if p in state]

    def offload(
        self,
        params = None,
        device_of = None,
    ):
        # device_of returns the device for host-resident state, or None to leave it host-only.
        devices = set()
        for param, state in self._states(params):
            if param in self.resident:
                continue
            for key, value in list(state.items()):
                if isinstance(value, (list, tuple)):
                    items = list(value)
                    for i, local in enumerate(items):
                        if not isinstance(local, torch.Tensor):
                            continue
                        device = _source_device(local, param, (key, i), device_of)
                        if device is not None:
                            devices.add(local.device)
                            items[i] = self._host_buffer(param, (key, i), local)
                            self.offloaded[(param, (key, i))] = device
                    if isinstance(value, list):
                        value[:] = items
                    else:
                        state[key] = type(value)(items)
                    continue
                for name, local in _tensor_attrs(value):
                    device = _source_device(local, param, (key, name), device_of)
                    if device is None:
                        continue
                    devices.add(local.device)
                    setattr(value, name, self._host_buffer(param, (key, name), local))
                    self.offloaded[(param, (key, name))] = device
                is_dtensor = DTensor is not None and isinstance(value, DTensor)
                local = value._local_tensor if is_dtensor else value
                if not isinstance(local, torch.Tensor):
                    continue
                device = _source_device(local, param, key, device_of)
                if device is None:
                    continue
                devices.add(local.device)
                host = self._host_buffer(param, key, local)
                self.offloaded[(param, key)] = device
                if is_dtensor:
                    value = copy.copy(value)
                    value._local_tensor = host
                    state[key] = value
                else:
                    state[key] = host
        return devices

    def finish(self, devices):
        # The host copies must be complete before anything reads them (torch.save, the next step).
        for device in devices:
            _synchronize(device)
        self.offloaded_bytes = sum(_nbytes(b) for b in self.buffers.values())

    def restore(self, params = None):
        for param, state in self._states(params):
            for key, value in list(state.items()):
                if isinstance(value, (list, tuple)):
                    items = list(value)
                    for i, local in enumerate(items):
                        device = self.offloaded.get((param, (key, i)))
                        if (
                            device is not None
                            and isinstance(local, torch.Tensor)
                            and local.device != device
                        ):
                            items[i] = _to_device(local, device)
                    if isinstance(value, list):
                        value[:] = items
                    else:
                        state[key] = type(value)(items)
                    continue
                for name, local in _tensor_attrs(value):
                    device = self.offloaded.get((param, (key, name)))
                    if device is not None and local.device != device:
                        setattr(value, name, _to_device(local, device))
                device = self.offloaded.get((param, key))
                if device is None:
                    continue
                is_dtensor = DTensor is not None and isinstance(value, DTensor)
                local = value._local_tensor if is_dtensor else value
                if not isinstance(local, torch.Tensor) or local.device == device:
                    continue
                local = _to_device(local, device)
                if is_dtensor:
                    value = copy.copy(value)
                    value._local_tensor = local
                    state[key] = value
                else:
                    state[key] = local

    def _chunks(self, params):
        # Optimizers update only parameters that have a gradient, so stepping one chunk at a time
        # (other gradients hidden) bounds the on-device state to chunk_bytes instead of all of it.
        chunks, chunk, size = [], [], 0
        state = self.optimizer.state
        groups = {p: g for g in self.optimizer.param_groups for p in g["params"]}
        for p in params:
            held = [t for v in state.get(p, {}).values() for t in _held_tensors(v)]
            if p in self.resident:
                nbytes = 0  # already on the device
            elif held:
                nbytes = sum(_local_nbytes(v) for v in held)
            else:
                # Not stepped yet: two moments, a third with amsgrad or centered RMSprop with
                # momentum (square_avg, momentum_buffer, grad_avg), at least fp32 each.
                group = groups.get(p, {})
                # bitsandbytes AdEMAMix keeps a double-sized state1 next to state2.
                third = (
                    group.get("amsgrad")
                    or (group.get("centered") and group.get("momentum", 0) > 0)
                    or "ademamix" in type(self.optimizer).__name__.lower()
                )
                moments = 3 if third else 2
                nbytes = moments * max(p.element_size(), 4) * _local(p).numel()
            if chunk and size + nbytes > self.chunk_bytes:
                chunks.append(chunk)
                chunk, size = [], 0
            chunk.append(p)
            size += nbytes
        if chunk:
            chunks.append(chunk)
        return chunks

    def _pre_step(self, optimizer, args, kwargs):
        if self.inside:
            return
        self.last_params = None
        self._decide_resident()
        # torch passes the step's own args to hooks, self included.
        has_self = bool(args) and args[0] is optimizer
        rest = args[1:] if has_self else args
        closure = rest[0] if rest else kwargs.get("closure")
        # A closure recomputes the loss on every call, so it must run once over all parameters.
        if closure is not None or not _chunk_safe(optimizer):
            if self.sequence is not None:
                self._sequence_end(self.sequence)
            if closure is not None or not _grad_only_step(optimizer):
                self.restore()
                return

            # Unchunked weight_quant Q-GaLore still skips parameters without a gradient. Select
            # them from the step's closure, after later pre hooks that may create gradients.
            def _restore_active():
                self.restore(
                    [
                        p
                        for group in optimizer.param_groups
                        for p in group["params"]
                        if p.grad is not None
                    ]
                )
                return None

            if rest:
                rest = (_restore_active,) + tuple(rest[1:])
            else:
                kwargs = dict(kwargs, closure = _restore_active)
            return ((optimizer,) + tuple(rest) if has_self else tuple(rest)), kwargs

        # Chunk-safe steps call a closure first, before any update, so the chunked updates run
        # after every step pre hook (registered later ones too), as a plain step would.
        def _chunked_updates():
            self._step_chunks(optimizer, rest[1:], dict(kwargs))
            return None

        if rest:
            rest = (_chunked_updates,) + tuple(rest[1:])
        else:
            kwargs = dict(kwargs, closure = _chunked_updates)
        return ((optimizer,) + tuple(rest) if has_self else tuple(rest)), kwargs

    def _ring_tensors(self, params):
        """(device, {param: [(param, key, host, padded bytes)]}) for one CUDA device, or None to stay
        serial (ROCm, CPU, first step, nested state, pageable memory, kill switch). FSDP2 DTensor
        state is staged by its local shard, the only part this rank holds."""
        if not _overlap_enabled() or not self.pin_memory:
            return None
        if is_rocm_torch(torch) or not torch.cuda.is_available():
            return None
        state = self.optimizer.state
        device = None
        sizes = {}
        for p in params:
            if p in self.resident:
                sizes[p] = []  # its state is on the device: nothing to stage
                continue
            entries = state.get(p)
            if not entries:
                return None
            tensors = []
            for key, value in entries.items():
                if not isinstance(value, torch.Tensor):
                    if _held_tensors(value):
                        return None
                    continue
                value = _local(value)
                target = self.offloaded.get((p, key))
                if target is None:
                    if value.device.type != "cpu":
                        return None
                    continue
                if value is not self.buffers.get((p, key)) or target.type != "cuda":
                    return None
                if (p, key) in self.pageable:
                    return None  # pageable memory: the side stream copies would not overlap
                if device is None:
                    device = target
                elif target != device:
                    return None
                inner = _inner_tensors(value)
                if inner is None:
                    nbytes = value.numel() * value.element_size()
                    tensors.append((p, key, value, -(-nbytes // _RING_ALIGN) * _RING_ALIGN))
                    continue
                # A packed state (torchao OptimState) is staged by its plain inner tensors.
                for name, t in inner[0].items():
                    if type(t) is not torch.Tensor or not t.is_contiguous():
                        return None
                    nbytes = t.numel() * t.element_size()
                    padded = -(-nbytes // _RING_ALIGN) * _RING_ALIGN
                    tensors.append((p, _Inner(key, name), t, padded, value))
            sizes[p] = tensors
        if device is None:
            return None
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        return device, sizes

    def _streams(self, device):
        if self.streams is None or self.streams[0].device != device:
            self.streams = (torch.cuda.Stream(device), torch.cuda.Stream(device))
        return self.streams

    def _new_ring(self, device, capacity):
        """The staging ring, or None (serial copies) if its one contiguous block hits OOM (fragmentation)."""
        try:
            return _Ring(device, capacity, self._streams(device))
        except torch.cuda.OutOfMemoryError:
            self.ring_oom_fallbacks += 1
            return None

    def _ring_plan(self, params, chunks):
        found = self._ring_tensors(params)
        if found is None:
            return None
        device, sizes = found
        nbytes = {p: sum(t[3] for t in sizes[p]) for p in params}
        # As large as the biggest serial chunk, so device staging never grows.
        capacity = max(sum(nbytes[p] for p in chunk) for chunk in chunks)
        target = max(capacity // _RING_PARTS, 1)
        parts, part, size = [], [], 0
        for p in params:
            if part and size + nbytes[p] > target:
                parts.append(part)
                part, size = [], 0
            part.append(p)
            size += nbytes[p]
        if part:
            parts.append(part)
        if len(parts) <= 1 or capacity <= 0:
            return None
        return device, capacity, [(part, [t for p in part for t in sizes[p]]) for part in parts]

    def _step_ring(self, optimizer, step, args, kwargs, params, grads, plan, ring, devices):
        """Chunked step with neighbouring parts' copies overlapping each part's step; same updates."""
        device, capacity, parts = plan
        state = self.optimizer.state
        grad_of = dict(zip(params, grads))
        devices.add(device)
        for p in params:
            p.grad = None
        placed = []
        try:
            for index, (members, _) in enumerate(parts):
                while len(placed) < len(parts):
                    slot = ring.place(parts[len(placed)][1])
                    if slot is None:
                        break
                    placed.append(slot)
                ring.use(placed[index], state)
                for p in members:
                    p.grad = grad_of[p]
                step(optimizer, *args, **kwargs)
                for p in members:
                    p.grad = None
                ring.copy_out(placed[index], state)
                placed[index] = None
                # State the step added, or could not copy on the side stream.
                devices |= self.offload(members)
        finally:
            ring.close()
            for p, g in grad_of.items():
                p.grad = g
        self.overlapped_steps += 1

    def _staged_bytes(self, param, sizes):
        if param not in self.resident:
            return sum(t[3] for t in sizes[param])
        held = [t for v in self.optimizer.state.get(param, {}).values() for t in _held_tensors(v)]
        return sum(-(-_local_nbytes(t) // _RING_ALIGN) * _RING_ALIGN for t in held)

    def segments_of(self, param):
        sequence = self.sequence
        return sequence.segments.get(param) if sequence is not None else None

    def _only_own_step_hooks(self):
        """Ranges only when no other step hooks: data-parallel sync / idle-expert hooks must run once per weight."""
        return all(
            getattr(h, "__self__", None) is self
            for name in ("_optimizer_step_pre_hooks", "_optimizer_step_post_hooks")
            for h in getattr(self.optimizer, name, {}).values()
        )

    def _segment(self, batches, sizes, segmentable):
        limit = _segment_bytes() if callable(segmentable) and self._only_own_step_hooks() else 0
        parts, segments = [], {}
        for batch in batches:
            tensors = [t for p in batch for t in sizes[p]]
            p = batch[0]
            full = [t for t in tensors if t[2].shape == p.shape]
            scalar = [t for t in tensors if t[2].numel() == 1 and t[2].shape != p.shape]
            per_element = sum(t[2].element_size() for t in full)
            if (
                not limit
                or len(batch) != 1
                or any(type(t[1]) is _Inner for t in tensors)
                or sum(t[3] for t in tensors) <= limit
                or not full
                or len(full) + len(scalar) != len(tensors)
                or any(not t[2].is_contiguous() for t in full)
                or not segmentable(p)
            ):
                parts.append((list(batch), tensors))
                continue
            numel = p.numel()
            step = max(_SEGMENT_ALIGN, (limit // per_element) // _SEGMENT_ALIGN * _SEGMENT_ALIGN)
            ranges = [(a, min(a + step, numel)) for a in range(0, numel, step)]
            for i, (a, b) in enumerate(ranges):
                part = [
                    (
                        q,
                        key,
                        host.view(-1)[a:b],
                        -(-(b - a) * host.element_size() // _RING_ALIGN) * _RING_ALIGN,
                        host,
                    )
                    for q, key, host, _ in full
                ]
                parts.append(([p], part + (scalar if i == 0 else [])))
            segments[p] = ranges
        return parts, segments

    @contextlib.contextmanager
    def pipelined(
        self,
        batches,
        segmentable = None,
    ):
        """Step calls for these batches follow in order (bf16 stochastic rounding: one weight per call):
        prefetch the next batches' state while each steps, one sync at the end instead of per call.
        segmentable(param) says the caller can step param one element range per call (segments_of)."""
        found = None
        self._decide_resident()
        flat = [p for batch in batches for p in batch]
        if self.sequence is None and len(batches) > 1 and len({id(p) for p in flat}) == len(flat):
            found = self._ring_tensors(flat)
        if found is None:
            yield
            return
        device, sizes = found
        parts, segments = self._segment(batches, sizes, segmentable)
        largest = max(sum(t[3] for t in tensors) for _, tensors in parts)
        # Capped at the largest whole batch; room for _RING_PARTS of the largest staged part so copies overlap.
        whole = max(sum(self._staged_bytes(p, sizes) for p in batch) for batch in batches)
        capacity = min(max(whole, largest), _RING_PARTS * largest)
        if capacity <= 0:
            yield
            return
        ring = self._new_ring(device, capacity)
        if ring is None:
            yield
            return
        sequence = _Sequence(ring, parts, segments)
        self.sequence = sequence
        try:
            yield
            complete = (
                not sequence.stopped and sequence.current is None and sequence.next == len(parts)
            )
        finally:
            self._sequence_end(sequence)
        if complete:
            self.overlapped_steps += 1

    def _sequence_end(self, sequence):
        if sequence.stopped:
            return
        sequence.stopped = True
        if self.sequence is sequence:
            self.sequence = None
        current = sequence.current
        if current is not None and sequence.placed[current] is not None:
            # Restore a raised call's staged state first (a range has no buffer of its own).
            sequence.ring.copy_out(sequence.placed[current], self.optimizer.state)
            sequence.placed[current] = None
            sequence.current = None
        sequence.ring.close()
        # Anything an error or an unexpected call left on the device.
        self.finish({sequence.ring.device} | self.offload())

    def _sequence_take(self, params):
        """Serve this step call from the sequence; False (sequence ended) if it is not the next batch."""
        sequence = self.sequence
        index = sequence.next
        expected = sequence.parts[index][0] if index < len(sequence.parts) else None
        if (
            sequence.current is not None
            or expected is None
            or len(expected) != len(params)
            or any(a is not b for a, b in zip(expected, params))
        ):
            self._sequence_end(sequence)
            return False
        ring = sequence.ring
        while len(sequence.placed) < len(sequence.parts):
            slot = ring.place(sequence.parts[len(sequence.placed)][1])
            if slot is None:
                break
            sequence.placed.append(slot)
        ring.use(sequence.placed[index], self.optimizer.state)
        sequence.current = index
        sequence.next = index + 1
        return True

    def _zero_copy_plan(self, optimizer, params):
        """[(param, key, host, alias)] for params' offloaded state, or None when the ring must stage it."""
        if not _zero_copy_enabled() or self.zero_copy_failed or not self.pin_memory:
            return None
        if is_rocm_torch(torch) or not torch.cuda.is_available():
            return None
        # bf16 stochastic rounding replaces the instance's step; the class step below would bypass it.
        if getattr(optimizer, "_unsloth_bf16_stochastic_rounding", None) is not None:
            return None
        # Only torch.optim steps: their kernels take the state as plain device tensors.
        for cls in type(optimizer).__mro__:
            if "step" in vars(cls):
                if not cls.__module__.startswith("torch.optim."):
                    return None
                break
        state = optimizer.state
        plan = []
        for p in params:
            if p in self.resident:
                continue
            entries = state.get(p)
            if not entries:
                return None
            for key, value in entries.items():
                if not isinstance(value, torch.Tensor):
                    if _held_tensors(value):
                        return None
                    continue
                target = self.offloaded.get((p, key))
                if target is None:
                    if value.device.type != "cpu":
                        return None
                    continue
                if type(value) is not torch.Tensor or value is not self.buffers.get((p, key)):
                    return None
                if (p, key) in self.pageable:
                    return None  # only pinned memory maps into the device
                if target.type != "cuda":
                    return None
                if target.index is None:
                    target = torch.device("cuda", torch.cuda.current_device())
                cached = self.aliases.get((p, key))
                if cached is not None and cached[0] is value and cached[1].device == target:
                    alias = cached[1]
                else:
                    alias = _device_alias(value, target)
                    if alias is None:
                        self.zero_copy_failed = True
                        self.aliases.clear()
                        return None
                    self.aliases[(p, key)] = (value, alias)
                plan.append((p, key, value, alias))
        return plan

    def _step_zero_copy(self, optimizer, step, args, kwargs, params, plan):
        """Step over the mapped host state one chunk at a time: foreach temporaries scale with each call."""
        state = optimizer.state
        grads = [p.grad for p in params]
        try:
            for p, key, _, alias in plan:
                state[p][key] = alias
            grad_of = dict(zip(params, grads))
            for p in params:
                p.grad = None
            for chunk in self._chunks(params):
                for p in chunk:
                    p.grad = grad_of[p]
                step(optimizer, *args, **kwargs)
                for p in chunk:
                    p.grad = None
        finally:
            for p, g in zip(params, grads):
                p.grad = g
            for p, key, host, alias in plan:
                current = state[p].get(key)
                if (
                    current is not alias
                    and isinstance(current, torch.Tensor)
                    and current is not host
                ):
                    # Replaced by the step: copy the new tensor back into the host buffer.
                    host.copy_(current, non_blocking = True)
                state[p][key] = host
        self.zero_copy_steps += 1

    def _step_chunks(self, optimizer, args, kwargs):
        kwargs.pop("closure", None)
        params = [
            p for group in optimizer.param_groups for p in group["params"] if p.grad is not None
        ]
        plan = self._zero_copy_plan(optimizer, params) if self.sequence is None else None
        if plan:
            step = _unhooked_step(optimizer)
            # Kernels write host buffers asynchronously; their devices sync before any read, errors included.
            devices = {alias.device for *_, alias in plan}
            self.inside = True
            try:
                self._step_zero_copy(optimizer, step, args, kwargs, params, plan)
            except BaseException:
                self.finish(devices | self.offload())
                raise
            finally:
                self.inside = False
            grads = [p.grad for p in params]
            for p in params:
                p.grad = None
            self.hidden = (params, grads)
            self.pending = devices | self.offload(params)
            return
        tiles = self._tile_plan(optimizer, params)
        if tiles:
            self._step_tiled(optimizer, args, kwargs, params, tiles)
            return
        self._step_params(optimizer, args, kwargs, params)

    def _step_params(
        self,
        optimizer,
        args,
        kwargs,
        params,
        tiled = False,
    ):
        chunks = self._chunks(params)
        # The caller's step gets the injected closure, which bypasses the instance's row-chunked step.
        row_chunked = bool(chunks) and getattr(optimizer, "_unsloth_torchao_chunked_step", False)
        # Chunk-safe steps never touch parameters without a gradient, so their state stays on host.
        if len(chunks) <= 1 and not tiled and not row_chunked:
            if self.sequence is None or not self._sequence_take(params):
                self.restore(params)
                self.last_params = params
            return
        # Each chunk's step sees only its own grads: check every weight's overrides once, before any chunk steps.
        preflight = getattr(optimizer, "_unsloth_preflight_overrides", None)
        if preflight is not None:
            preflight()
        # Unhooked class step so hooks run once per logical step; then hide grads so the caller's step finds none.
        step = _unhooked_step(optimizer)
        if _group_replay_step(optimizer):
            step = _replaying_groups(step, optimizer.param_groups)
        if self.sequence is not None:
            # Not a per-weight call of the sequence: its prefetched copies must not go stale.
            self._sequence_end(self.sequence)
        grads = [p.grad for p in params]
        devices = set()
        plan = self._ring_plan(params, chunks)
        ring = self._new_ring(plan[0], plan[1]) if plan is not None else None
        self.inside = True
        try:
            if ring is not None:
                self._step_ring(optimizer, step, args, kwargs, params, grads, plan, ring, devices)
            else:
                grad_of = dict(zip(params, grads))
                for p in params:
                    p.grad = None
                for chunk in chunks:
                    for p in chunk:
                        p.grad = grad_of[p]
                    self.restore(chunk)
                    step(optimizer, *args, **kwargs)
                    for p in chunk:
                        p.grad = None
                    devices |= self.offload(chunk)
        except BaseException:
            for p, g in zip(params, grads):
                p.grad = g
            self.finish(devices | self.offload())
            raise
        finally:
            self.inside = False
            # torchao_fast_8bit / 4bit launch plans point at this step's staged state (its qmaps keep the ring
            # buffer alive); every chunk rebuilds them anyway.
            optimizer.__dict__.pop("_unsloth_torchao_fast_8bit_plans", None)
            optimizer.__dict__.pop("_unsloth_torchao_fast_4bit_plans", None)
        for p in params:
            p.grad = None
        self.hidden = (params, grads)
        # The chunk copies are still in flight; the post hook's offload finds nothing left to copy.
        self.pending = devices

    def _tile_plan(self, optimizer, params):
        limit = self.chunk_bytes
        if (
            not _tile_enabled()
            or self.sequence is not None
            or limit == float("inf")
            or not _tileable_optimizer(optimizer)
            # bf16 stochastic rounding replaces the instance's step (and ranges weights itself).
            or getattr(optimizer, "_unsloth_bf16_stochastic_rounding", None) is not None
        ):
            return {}
        groups = {p: g for g in optimizer.param_groups for p in g["params"]}
        state = optimizer.state
        bnb = hasattr(optimizer, "mng")
        if bnb:
            if not optimizer.initialized:
                # The step's first-call setup minus to_gpu (which would pull host state to the GPU),
                # so overrides map to the untiled indices.
                optimizer.check_overrides()
                optimizer.initialized = True
            index = {
                p: (gi, pi)
                for gi, group in enumerate(optimizer.param_groups)
                for pi, p in enumerate(group["params"])
            }
        plan = {}
        for p in params:
            g = p.grad
            if (
                p in self.resident
                or (DTensor is not None and isinstance(p, DTensor))
                or type(p.data) is not torch.Tensor
                or p.device.type == "cpu"
                or p.is_complex()
                or not p.is_contiguous()
                or g is None
                or g.is_sparse
                or g.layout != torch.strided
                or type(g) is not torch.Tensor
                or g.shape != p.shape
                or g.device != p.device
                or not g.is_contiguous()
            ):
                continue
            if bnb:
                keys = _bnb_32bit_keys(optimizer, p, optimizer.get_config(*index[p], groups[p]))
                if not keys:
                    continue
            entries = state.get(p)
            if entries:
                full, ok = [], True
                for key, value in entries.items():
                    if not isinstance(value, torch.Tensor) or type(value) is not torch.Tensor:
                        ok = ok and not _held_tensors(value)
                    elif value.shape == p.shape and p.numel() > 1:
                        # bitsandbytes 8-bit state is weight-shaped too, but quantized per block.
                        if bnb and value.dtype != torch.float32:
                            ok = False
                        if (
                            value is not self.buffers.get((p, key))
                            or (p, key) not in self.offloaded
                            or not value.is_contiguous()
                        ):
                            ok = False
                        full.append((key, value.dtype))
                    elif value.numel() != 1:
                        ok = False
                if not ok or not full:
                    continue
            elif bnb:
                full = [(key, torch.float32) for key in keys]
            elif callable(getattr(optimizer, "_unsloth_tile_state", None)):
                full = optimizer._unsloth_tile_state(p, groups.get(p, {}))
                if not full:
                    continue
            else:
                group = groups.get(p, {})
                keys = ["exp_avg", "exp_avg_sq"] + (
                    ["max_exp_avg_sq"] if group.get("amsgrad") else []
                )
                # AdamWBF16 keeps FP32 moments for BF16 weights.
                dtype = getattr(optimizer, "_unsloth_moment_dtype", None) or p.dtype
                full = [(key, dtype) for key in keys]
            per_element = sum(torch.empty((), dtype = dtype).element_size() for _, dtype in full)
            numel = p.numel()
            if per_element * numel <= limit:
                continue
            # Ranges of a quarter of the cap: the staging ring holds several, so their copies overlap.
            step = max(
                (limit // _RING_PARTS) // per_element,
                _TILE_MIN_ELEMENTS,
                -(-numel // _TILE_MAX_RANGES),
            )
            step = -(-step // _SEGMENT_ALIGN) * _SEGMENT_ALIGN
            if step >= numel:
                continue
            plan[p] = ([(a, min(a + step, numel)) for a in range(0, numel, step)], full)
        if any(not state.get(p) for p in plan):
            self._initialize_on_host(optimizer)
        return plan

    def _initialize_on_host(self, optimizer):
        """AdamWBF16 builds all first-step state at once: build it as offloaded host state instead."""
        initialize = getattr(optimizer, "_unsloth_initialize_on_host", None)
        if not callable(initialize):
            return
        created = []

        def empty(param, key, shape, dtype):
            host = self._empty_host((param, key), shape, dtype)
            created.append((param, key, host))
            return host

        initialize(empty)
        state = optimizer.state
        for param, key, host in created:
            if state.get(param, {}).get(key) is host:
                self.buffers[(param, key)] = host
                self.offloaded[(param, key)] = param.device

    def _empty_host(self, entry, shape, dtype):
        buffer = None
        nbytes = _pinned_size(torch.Size(shape).numel() * dtype.itemsize)
        if self.pin_memory and self._pin_allowed(entry, nbytes):
            _request_exact_pinned()
            try:
                buffer = torch.empty(shape, dtype = dtype, device = "cpu", pin_memory = True)
                self.pinned[entry] = nbytes
            except RuntimeError:
                self._pin_failed(entry)
        if buffer is None:
            buffer = torch.empty(shape, dtype = dtype, device = "cpu")
            self.pinned.pop(entry, None)
        return buffer

    def _tile_in(self, optimizer, tiles):
        state = optimizer.state
        standins = {}
        for p, (ranges, full) in tiles.items():
            entries = state.get(p) or {}
            hosts = {}
            for key, dtype in full:
                host = entries.get(key)
                failed = self.pageable.get((p, key))
                if (
                    host is not None
                    and self.pin_memory
                    and failed is not None
                    and failed < _PIN_ATTEMPTS
                ):
                    host = self._host_buffer(p, key, host)
                    entries[key] = host
                if host is None:
                    host = self._empty_host((p, key), p.shape, dtype)
                    self.buffers[(p, key)] = host
                hosts[key] = host
            flat_p, flat_g = p.detach().view(-1), p.grad.view(-1)
            views = []
            for i, (a, b) in enumerate(ranges):
                v = flat_p[a:b]
                v.grad = flat_g[a:b]
                # AdamWBF16 seeds the range's rounding from this offset; AdamW4bit takes its weight's seed from the origin.
                v._unsloth_flat_offset = a
                v._unsloth_flat_origin = p
                sub = {}
                for key, value in entries.items():
                    if key in hosts:
                        continue
                    if isinstance(value, torch.Tensor):
                        # Scalar step: only the last range uses the weight's own tensor, so it advances once.
                        if i < len(ranges) - 1:
                            value = value.clone()
                        if (p, key) in self.offloaded:
                            self.buffers[(v, key)] = value
                            self.offloaded[(v, key)] = self.offloaded[(p, key)]
                    sub[key] = value
                for key, host in hosts.items():
                    piece = host.view(-1)[a:b]
                    self.buffers[(v, key)] = piece
                    if key in entries:
                        sub[key] = piece
                        self.offloaded[(v, key)] = self.offloaded[(p, key)]
                    if (p, key) in self.pageable:
                        # Keep the range a view of the pageable buffer: never re-pinned on its own.
                        self.pageable[(v, key)] = _PIN_ATTEMPTS
                if sub:
                    state[v] = sub
                views.append(v)
            standins[p] = (views, hosts)
        saved = []
        for group in optimizer.param_groups:
            if any(p in standins for p in group["params"]):
                saved.append((group, group["params"]))
                group["params"] = [
                    v for p in group["params"] for v in (standins[p][0] if p in standins else (p,))
                ]
        if saved:
            self._remap_bnb_overrides(optimizer, standins, saved)
        return standins, saved

    def _remap_bnb_overrides(self, optimizer, standins, saved):
        """bitsandbytes looks per-weight overrides up by (group, position): give each range its weight's
        override and shift the later weights' entries, for this step only (_tile_out restores them)."""
        mng = getattr(optimizer, "mng", None)
        old = getattr(mng, "index2config", None)
        by_id = getattr(mng, "pid2config", None)
        if not isinstance(old, dict) or not isinstance(by_id, dict) or not (old or by_id):
            return
        remapped = dict(old)
        added = []
        for p, (views, _) in standins.items():
            if id(p) in by_id:
                for v in views:
                    by_id[id(v)] = by_id[id(p)]
                    added.append(id(v))
        for gindex, group in enumerate(optimizer.param_groups):
            originals = next((params for g, params in saved if g is group), None)
            if originals is None:
                continue
            for pindex in range(max(len(originals), len(group["params"]))):
                remapped.pop((gindex, pindex), None)
            pindex = 0
            for oindex, p in enumerate(originals):
                config = old.get((gindex, oindex))
                for _ in standins[p][0] if p in standins else (p,):
                    if config is not None:
                        remapped[(gindex, pindex)] = config
                    pindex += 1
        self.saved_overrides = (mng, old, added)
        mng.index2config = remapped

    def _tile_out(self, optimizer, standins, saved):
        restore = self.saved_overrides
        if restore is not None:
            self.saved_overrides = None
            mng, old, added = restore
            mng.index2config = old
            for key in added:
                mng.pid2config.pop(key, None)
        state = optimizer.state
        # First step: the weight's state takes its first range's place to keep state order.
        first = {
            id(views[0]): p
            for p, (views, _) in standins.items()
            if p not in state and views[0] in state
        }
        for group, params in saved:
            group["params"] = params
        if first:
            order = [first.get(id(k), k) for k in state]
        for p, (views, hosts) in standins.items():
            last = state.get(views[-1])
            if last and all(set(hosts) <= set(state.get(v, ())) for v in views):
                entries = state[p]
                for key, value in last.items():
                    if key not in hosts and isinstance(value, torch.Tensor) and value.numel() > 1:
                        if (views[-1], key) in self.offloaded:
                            self.finish({self.offloaded[(views[-1], key)]})
                        whole = torch.cat([state[v][key].reshape(-1).cpu() for v in views])
                        hosts[key] = self._empty_host((p, key), p.shape, whole.dtype)
                        hosts[key].view(-1).copy_(whole)
                        self.offloaded.setdefault((views[-1], key), p.device)
                    if key in hosts:
                        entries[key] = hosts[key]
                        self.buffers[(p, key)] = hosts[key]
                        device = self.offloaded.get((views[-1], key))
                        if device is not None:
                            self.offloaded[(p, key)] = device
                    else:
                        entries[key] = value
                        if (views[-1], key) in self.buffers:
                            self.buffers[(p, key)] = self.buffers[(views[-1], key)]
                            self.offloaded[(p, key)] = self.offloaded[(views[-1], key)]
                            if (views[-1], key) in self.pinned:
                                self.pinned[(p, key)] = self.pinned[(views[-1], key)]
            elif not state.get(p):
                for key in hosts:
                    self.buffers.pop((p, key), None)
                    self.pageable.pop((p, key), None)
                    self.pinned.pop((p, key), None)
            for v in views:
                state.pop(v, None)
                v.grad = None
                for table in (
                    self.buffers,
                    self.offloaded,
                    self.pageable,
                    self.pinned,
                    self.aliases,
                ):
                    for entry in [e for e in table if e[0] is v]:
                        del table[entry]
        if first:
            items = [(k, state[k]) for k in order if k in state]
            state.clear()
            state.update(items)

    def _step_tiled(self, optimizer, args, kwargs, params, tiles):
        grads = [p.grad for p in params]
        standins, saved = self._tile_in(optimizer, tiles)
        flat = [v for p in params for v in (standins[p][0] if p in standins else (p,))]
        for p in standins:
            p.grad = None
        stepped = False
        try:
            self._step_params(optimizer, args, kwargs, flat, tiled = True)
            stepped = True
        finally:
            # Range copies may still be in flight: the post hook syncs.
            self._tile_out(optimizer, standins, saved)
            for p, g in zip(params, grads):
                p.grad = g
        if stepped:
            for p in params:
                p.grad = None
            self.hidden = (params, grads)
            self.tiled_steps += 1

    def _post_step(self, optimizer, args, kwargs):
        if self.inside:
            return
        if self.hidden is not None:
            for p, g in zip(*self.hidden):
                p.grad = g
            self.hidden = None
        self.steps += 1
        self.stepped = True
        sequence = self.sequence
        if sequence is not None and sequence.current is not None:
            members = sequence.parts[sequence.current][0]
            sequence.ring.copy_out(sequence.placed[sequence.current], self.optimizer.state)
            sequence.placed[sequence.current] = None
            sequence.current = None
            # Copies still in flight; the sequence synchronizes once when it ends.
            self.offload(members)
            return
        devices, self.pending = self.pending, set()
        params, self.last_params = self.last_params, None
        self.finish(devices | self.offload(params))


def _takes_move_to_device(load, optimizer):
    # bitsandbytes' load_state_dict moves its 8-bit state to the device unless move_to_device=False;
    # wrappers like flat_adamw8bit's forward **kwargs to it. Only the optimizer's own method walks its MRO.
    fns = [load]
    if getattr(load, "__func__", None) is getattr(type(optimizer), "load_state_dict", None):
        fns += [
            c.__dict__["load_state_dict"]
            for c in type(optimizer).__mro__
            if "load_state_dict" in c.__dict__
        ]
    for fn in fns:
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            return False
        if "move_to_device" in params:
            return True
        if not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return False
    return False


def offload_optimizer_state(
    optimizer,
    pin_memory = True,
    chunk_bytes = None,
    _pin_budget = None,
):
    """Keep `optimizer`'s state on the host between steps. Idempotent; returns the offloader or None."""
    optimizer = _innermost(optimizer)
    if not isinstance(optimizer, torch.optim.Optimizer):
        return None
    # LayerWiseDummyOptimizer keeps real optimizers in optimizer_dict, stepped by grad hooks.
    layerwise = getattr(optimizer, "optimizer_dict", None)
    if isinstance(layerwise, dict):
        unique = {id(o): o for o in layerwise.values()}.values()
        budget = _PinBudget()
        offloaders = [offload_optimizer_state(o, pin_memory, chunk_bytes, budget) for o in unique]
        offloaders = [o for o in offloaders if o is not None]
        return offloaders or None
    existing = getattr(optimizer, "_unsloth_state_offloader", None)
    if existing is not None:
        return existing
    # Paged bitsandbytes state already spills to host through unified memory.
    if _pages_state(optimizer):
        return None
    if not any(p.device.type != "cpu" for group in optimizer.param_groups for p in group["params"]):
        return None

    # The fused 8-bit AdamW (flat_adamw8bit) runs stock under an offloader; drop its packed buffers.
    optimizer.__dict__.pop("_unsloth_flat_plans", None)
    offloader = _StateOffloader(
        optimizer, pin_memory = pin_memory, chunk_bytes = chunk_bytes, pin_budget = _pin_budget
    )
    # Step hooks, not a step override: accelerate swaps the instance's step on each fp16 step.
    optimizer.register_step_pre_hook(offloader._pre_step)
    optimizer.register_step_post_hook(offloader._post_step)

    # Instance override, not register_load_state_dict_post_hook: bitsandbytes replaces
    # Optimizer.load_state_dict and does not run torch's post hooks. Loading moves every
    # state tensor to its parameter's device, so offload again right after.
    load_state_dict = optimizer.load_state_dict

    def _load_state_dict_and_offload(state_dict, *args, **kwargs):
        return _load_on_host(load_state_dict, state_dict, *args, **kwargs)

    def _load_on_host(load, state_dict, *args, **kwargs):
        # load(state_dict) fills the optimizer state; models/portable_resume.py passes its own loader.
        moved = {}
        original = vars(torch.optim.Optimizer).get("_process_value_according_to_param_policy")
        if isinstance(original, staticmethod):
            policy = original.__func__

            # torch casts every loaded state tensor onto its parameter's device; keep it on the
            # host instead so a resume never holds the whole state on device at once.
            def _host_policy(param, value, *policy_args, **policy_kwargs):
                if param.device.type in ("cpu", "meta"):
                    return policy(param, value, *policy_args, **policy_kwargs)
                stand_in = torch.empty(0, dtype = param.dtype, device = "meta")
                out = policy(stand_in, value, *policy_args, **policy_kwargs)
                if out.device.type != "meta":
                    return out
                out = value.to(dtype = out.dtype)
                moved[id(out)] = param.device
                if DTensor is not None and isinstance(out, DTensor):
                    # offload() looks a DTensor up by its local shard.
                    moved[id(out._local_tensor)] = param.device
                return out

            torch.optim.Optimizer._process_value_according_to_param_policy = staticmethod(
                _host_policy
            )
        if not args and "move_to_device" not in kwargs and _takes_move_to_device(load, optimizer):
            # Else bitsandbytes holds every weight's state on the device at once before offload() below.
            kwargs["move_to_device"] = False
        try:
            result = load(state_dict, *args, **kwargs)
        finally:
            if isinstance(original, staticmethod):
                torch.optim.Optimizer._process_value_according_to_param_policy = original
        if moved:
            device_of = lambda param, key, local: moved.get(id(local))
        elif callable(getattr(optimizer, "to_gpu", None)) and hasattr(optimizer, "initialized"):
            # bitsandbytes loaded state on the host (move_to_device=False) and its first step moves all of
            # it to the device (to_gpu), defeating the chunks: do its first-step setup here, minus that move.
            if not optimizer.initialized:
                if callable(getattr(optimizer, "check_overrides", None)):
                    optimizer.check_overrides()
                optimizer.initialized = True
            device_of = lambda param, key, local: (
                param.device
                if not isinstance(key, tuple)
                and param.device.type != "cpu"
                and not getattr(local, "is_paged", False)
                else None
            )
        else:
            device_of = None
        resident, offloader.resident = offloader.resident, set()
        offloader.finish(offloader.offload(device_of = device_of))
        if resident:
            offloader._pin_resident(resident)
        return result

    optimizer.load_state_dict = _load_state_dict_and_offload
    offloader.load_on_host = _load_on_host
    optimizer._unsloth_state_offloader = offloader
    offloader.finish(offloader.offload())
    return offloader


_PRINTED = False


def install_optimizer_state_offload(trainer):
    """Offload the trainer's optimizer state once its optimizer is final (inside create_scheduler)."""
    if not optimizer_state_offload_enabled():
        return False
    if getattr(trainer, "is_deepspeed_enabled", False):
        print(
            "Unsloth: UNSLOTH_OFFLOAD_OPTIMIZER_STATE is ignored under DeepSpeed (use its offload_optimizer)."
        )
        return False
    create_scheduler = trainer.create_scheduler
    if getattr(create_scheduler, "_unsloth_state_offload", False):
        return True

    def _create_scheduler_offload_state(*args, **kwargs):
        global _PRINTED
        scheduler = create_scheduler(*args, **kwargs)
        optimizer = kwargs.get("optimizer", args[1] if len(args) > 1 else None)
        optimizer = optimizer if optimizer is not None else getattr(trainer, "optimizer", None)
        if (
            optimizer is not None
            and offload_optimizer_state(optimizer) is not None
            and not _PRINTED
        ):
            _PRINTED = True
            print(
                "Unsloth: Optimizer state is offloaded to CPU between steps (UNSLOTH_OFFLOAD_OPTIMIZER_STATE=1)."
            )
        return scheduler

    _create_scheduler_offload_state._unsloth_state_offload = True
    trainer.create_scheduler = _create_scheduler_offload_state
    _add_unpin_callback(trainer)
    return True


def _offloaders_of(optimizer):
    optimizer = _innermost(optimizer)
    layerwise = getattr(optimizer, "optimizer_dict", None)
    if isinstance(layerwise, dict):
        found = {id(o): o for o in layerwise.values()}.values()
    else:
        found = [optimizer]
    out = [getattr(o, "_unsloth_state_offloader", None) for o in found]
    return [o for o in out if o is not None]


def release_pinned_optimizer_state(optimizer):
    if optimizer is None:
        return 0
    return sum(o.release_pinned() for o in _offloaders_of(optimizer))


def _add_unpin_callback(trainer):
    add = getattr(trainer, "add_callback", None)
    if not callable(add) or not _unpin_at_end():
        return
    try:
        from transformers import TrainerCallback
    except Exception:
        return

    class _UnpinOptimizerState(TrainerCallback):
        def on_train_end(self, args, state, control, **kwargs):
            try:
                release_pinned_optimizer_state(getattr(trainer, "optimizer", None))
            except Exception:
                pass

    add(_UnpinOptimizerState())
