# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Checkpoints only as many DiT blocks as the card needs."""

from __future__ import annotations

import functools
import gc
import os
from typing import Any, Optional

GC_MODE_ENV = "UNSLOTH_DIFFUSION_GC_MODE"
SWAPPED_ATTR = "_unsloth_block_swapped"
# Reserve for allocator fragmentation, the CUDA workspace and a preview's VAE decode.
_MARGIN_MIN_BYTES = 2 << 30
_MARGIN_FRACTION = 0.10
_HEADROOM_SHARE = 0.85


def gc_budget_mode() -> str:
    raw = (os.environ.get(GC_MODE_ENV, "") or "auto").strip().lower()
    return raw if raw in ("plain", "partial") else "auto"


def _mem_get_info() -> tuple[int, int]:
    """(free, total); Studio's reading caps Windows ROCm's free over-report."""
    try:
        from core.inference.diffusion_memory import credit_page_cache
        from utils.hardware import trusted_mem_get_info
    except ImportError:
        import torch
        return torch.cuda.mem_get_info()
    return credit_page_cache(*trusted_mem_get_info())


def rocm_windows_discrete(device = "cuda") -> bool:
    """True for a discrete Radeon on Windows ROCm (WDDM spills, so OOM never fires); measured only on gfx1151."""
    import sys

    if sys.platform != "win32":
        return False
    try:
        import torch
        from core.inference.rocm_bf16 import is_rocm_torch

        if not is_rocm_torch(torch):
            return False
        from core.inference.host_pinning import device_integrated_status

        # An unreadable property must not turn an APU's budgets off.
        return device_integrated_status(device) is False
    except Exception:  # noqa: BLE001
        return False


def _owner(function: Any) -> Any:
    while isinstance(function, functools.partial):
        function = function.func
    return getattr(function, "__self__", function)


def _proxy_numel(args: tuple, kwargs: dict) -> int:
    import torch

    total = 0
    for value in (*args, *kwargs.values()):
        if isinstance(value, torch.Tensor) and value.ndim >= 3 and value.is_floating_point():
            total += value.numel()
    return total


def _output_bytes(out: Any) -> int:
    import torch

    if isinstance(out, torch.Tensor):
        return out.numel() * out.element_size()
    if isinstance(out, (tuple, list)):
        return sum(_output_bytes(o) for o in out)
    return 0


def _memory_allocated() -> int:
    import torch
    return torch.cuda.memory_allocated()


SAVE_ATTENTION_ENV = "UNSLOTH_DIFFUSION_GC_SAVE_ATTENTION"
# Key count from which outputs are kept; short text cross-attention is cheap to redo.
_SAVE_ATTENTION_MIN_KEYS = 1024


def _attention_ops() -> frozenset:
    import torch
    names = (
        "_scaled_dot_product_flash_attention",
        "_scaled_dot_product_efficient_attention",
        "_scaled_dot_product_cudnn_attention",
        "_scaled_dot_product_flash_attention_for_cpu",
    )
    return frozenset(
        getattr(torch.ops.aten, n).default for n in names if hasattr(torch.ops.aten, n)
    )


def _attention_bytes(args: tuple) -> int:
    q = args[0] if args else None
    v = args[2] if len(args) > 2 else None
    if getattr(q, "ndim", 0) < 2:
        return 0
    rows = q.numel() // q.shape[-1]
    head = v.shape[-1] if getattr(v, "ndim", 0) >= 2 else q.shape[-1]
    return rows * head * q.element_size() + rows * 4


def save_attention_context_fn(on_save: Optional[Any] = None) -> Optional[Any]:
    """None when off, or when torch's selective checkpoint modes would push compiled blocks to eager."""
    if (os.environ.get(SAVE_ATTENTION_ENV, "") or "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return None
    try:
        import torch.utils.checkpoint as ck

        ignores = getattr(
            getattr(ck, "_CachingTorchDispatchMode", None), "ignore_compile_internals", None
        )
        if not callable(ignores) or not ignores():
            return None
        ops = _attention_ops()
        save, recompute = ck.CheckpointPolicy.MUST_SAVE, ck.CheckpointPolicy.PREFER_RECOMPUTE
        create = ck.create_selective_checkpoint_contexts
    except Exception:  # noqa: BLE001 -- no selective checkpointing: plain recompute
        return None
    if not ops:
        return None

    def keeps(op: Any, args: tuple) -> bool:
        if op not in ops:
            return False
        key = args[1] if len(args) > 1 else None
        return getattr(key, "ndim", 0) >= 2 and key.shape[-2] >= _SAVE_ATTENTION_MIN_KEYS

    def policy(ctx: Any, op: Any, *args: Any, **kwargs: Any) -> Any:
        if keeps(op, args):
            # torch 2.10 / 2.11 ask again during the recompute: count the first pass only.
            if on_save is not None and not getattr(ctx, "is_recompute", False):
                on_save(_attention_bytes(args))
            return save
        return recompute

    def contexts() -> tuple:
        forward, recompute_ctx = create(policy)
        return _private_saved_outputs(forward, keeps), recompute_ctx

    return contexts


def _private_saved_outputs(caching: Any, keeps: Any) -> Any:
    """Copies kept outputs: Inductor reuses the buffer in place, corrupting the cache (pytorch #201158)."""
    cls = _private_caching_class(type(caching))
    if cls is None:
        return caching
    caching.__class__ = cls
    caching._unsloth_keeps = keeps
    return caching


@functools.lru_cache(maxsize = None)
def _private_caching_class(base: type) -> Optional[type]:
    try:
        import torch
        from torch.utils._python_dispatch import TorchDispatchMode
        if not (isinstance(base, type) and issubclass(base, TorchDispatchMode)):
            return None
    except Exception:  # noqa: BLE001
        return None

    def _copy(t: Any) -> Any:
        # Fake / functional tensors mean compile tracing: nothing is replayed.
        return t.clone() if type(t) is torch.Tensor else t

    class _PrivateSavedOutputs(base):
        def __torch_dispatch__(
            self,
            func,
            types,
            args = (),
            kwargs = None,
        ):
            out = super().__torch_dispatch__(func, types, args, kwargs)
            if self._unsloth_keeps(func, args):
                # Mode is off the stack here, so the copy is not cached.
                return torch.utils._pytree.tree_map(_copy, out)
            return out

    _PrivateSavedOutputs.__name__ = base.__name__
    return _PrivateSavedOutputs


class _Checkpoint:
    def __init__(self, save_attention: bool = False):
        self.saved_attention = 0
        self.saved_attention_bytes = 0
        self.context_fn = save_attention_context_fn(self._on_save) if save_attention else None

    def _on_save(self, nbytes: int) -> None:
        self.saved_attention += 1
        self.saved_attention_bytes += int(nbytes)

    def drop_saved_attention(self) -> bool:
        had = self.context_fn is not None and self.saved_attention > 0
        self.context_fn = None
        return had

    def __call__(self, function: Any, *args: Any, **kwargs: Any) -> Any:
        import torch.utils.checkpoint as ck

        fn = getattr(ck, "_unsloth_pristine_checkpoint", None) or ck.checkpoint
        if kwargs:
            function = functools.partial(function, **kwargs)
        if self.context_fn is not None:
            return fn(function, *args, use_reentrant = False, context_fn = self.context_fn)
        return fn(function, *args, use_reentrant = False)


class BudgetedCheckpoint:
    def __init__(
        self,
        base: Optional[Any] = None,
        swapped: Optional[Any] = None,
    ):
        self.base = base or _Checkpoint(save_attention = True)
        self.swapped = swapped or _Checkpoint(save_attention = False)
        self.keep: frozenset = frozenset()
        self.probing = True
        self.planned = False
        self.disabled = False
        self.index: dict[int, int] = {}
        self.block_class: dict[int, str] = {}
        self.block_proxy: dict[int, int] = {}
        self.class_cost: dict[str, float] = {}
        # Attention-output bytes per proxy element that a checkpointed block keeps, by class.
        self.class_attention: dict[str, float] = {}
        self.kept_bytes = 0
        self.probe_area: Optional[int] = None
        self.scale = 1.0
        self.step_downs = 0
        self.headroom = 0
        self.planned_avail = 0

    def _block_index(self, owner: Any) -> int:
        key = id(owner)
        idx = self.index.get(key)
        if idx is None:
            if self.planned:
                return -1
            idx = len(self.index)
            self.index[key] = idx
        return idx

    def __call__(self, function: Any, *args: Any, **kwargs: Any) -> Any:
        owner = _owner(function)
        if getattr(owner, SWAPPED_ATTR, False):
            # Always checkpointed: swap hooks copy weights on recompute, which selective checkpoints reject.
            return self.swapped(function, *args, **kwargs)
        idx = self._block_index(owner)
        if self.probing and not self.disabled:
            cls = type(owner).__name__
            self.block_class[idx] = cls
            self.block_proxy[idx] = max(self.block_proxy.get(idx, 0), _proxy_numel(args, kwargs))
            if cls not in self.class_cost:
                return self._measure(cls, idx, function, args, kwargs)
            if cls not in self.class_attention:
                return self._measure_attention(cls, idx, function, args, kwargs)
        if idx in self.keep and not self.disabled:
            return function(*args, **kwargs)
        return self.base(function, *args, **kwargs)

    def _measure_attention(
        self, cls: str, idx: int, function: Any, args: tuple, kwargs: dict
    ) -> Any:
        before = getattr(self.base, "saved_attention_bytes", 0)
        out = self.base(function, *args, **kwargs)
        kept = max(0, getattr(self.base, "saved_attention_bytes", 0) - before)
        self.class_attention[cls] = kept / max(1, self.block_proxy.get(idx, 0))
        return out

    def _measure(self, cls: str, idx: int, function: Any, args: tuple, kwargs: dict) -> Any:
        before = _memory_allocated()
        out = function(*args, **kwargs)
        kept = max(0, _memory_allocated() - before - _output_bytes(out))
        self.class_cost[cls] = kept / max(1, self.block_proxy.get(idx, 0))
        return out

    def note_canvas(self, area: int) -> None:
        self.probe_area = max(self.probe_area or 0, int(area))

    def estimate(self, idx: int) -> int:
        """Added bytes over checkpointing, which already keeps the attention outputs."""
        cls = self.block_class.get(idx, "")
        cost = self.class_cost.get(cls)
        if cost is None:
            return -1
        cost -= self.class_attention.get(cls, 0.0)
        return max(0, int(cost * self.block_proxy.get(idx, 0)))

    def plan(
        self,
        projected_peak: int,
        free_bytes: int,
        reserved_bytes: int,
        total_bytes: int,
        max_canvas_area: Optional[int] = None,
    ) -> int:
        self.probing = False
        self.planned = True
        if self.disabled:
            return 0
        scale = 1.0
        if max_canvas_area and self.probe_area:
            scale = max(1.0, max_canvas_area / self.probe_area)
        self.scale = scale
        margin = max(_MARGIN_MIN_BYTES, int(total_bytes * _MARGIN_FRACTION))
        headroom = int((free_bytes + reserved_bytes - projected_peak - margin) * _HEADROOM_SHARE)
        self.headroom = max(0, headroom)
        self.planned_avail = int(free_bytes) + int(reserved_bytes)
        self._choose(sorted(self.block_class), headroom)
        return len(self.keep)

    @property
    def spare_bytes(self) -> int:
        if self.disabled or self.step_downs:
            return 0
        return max(0, self.headroom - self.kept_bytes)

    def spare_bytes_now(self) -> int:
        spare = self.spare_bytes
        if spare <= 0:
            return 0
        try:
            import torch
            free, _total = _mem_get_info()
            avail = int(free) + int(torch.cuda.memory_reserved())
        except Exception:  # noqa: BLE001 -- unknown: cache nothing
            return 0
        return max(0, spare - max(0, self.planned_avail - avail))

    def _choose(self, order: list, room: int) -> None:
        keep, used = [], 0
        for idx in order:
            need = int(self.estimate(idx) * self.scale)
            if need < 0 or used + need > room:
                continue
            keep.append(idx)
            used += need
        self.keep = frozenset(keep)
        self.kept_bytes = used

    def step_down(self) -> bool:
        if self.disabled:
            return False
        if self.probing or not self.keep:
            self.fall_back()
            return False
        order, before, kept = sorted(self.keep), self.keep, self.kept_bytes
        self._choose(order, kept // 2)
        if self.keep == before:
            # Blocks measured at zero bytes: drop the last one so the retry still changes something.
            self._choose(order[:-1], kept)
        if not self.keep:
            self.fall_back()
            return False
        self.step_downs += 1
        return True

    def fall_back(self) -> bool:
        changed = not self.disabled and (bool(self.keep) or self.probing or self._saving_attention)
        self.disabled = True
        self.probing = False
        self.keep = frozenset()
        drop = getattr(self.base, "drop_saved_attention", None)
        if callable(drop):
            drop()
        return changed

    @property
    def _saving_attention(self) -> bool:
        return (
            getattr(self.base, "context_fn", None) is not None
            and getattr(self.base, "saved_attention", 0) > 0
        )

    @property
    def can_retry(self) -> bool:
        return not self.disabled and (self.probing or bool(self.keep) or self._saving_attention)

    @property
    def records_inputs(self) -> bool:
        """Attention saving can make ``can_retry`` true mid-step, after inputs went unrecorded."""
        return self.can_retry or (
            not self.disabled and getattr(self.base, "context_fn", None) is not None
        )

    @property
    def total_blocks(self) -> int:
        return len(self.block_class)


def _to_host(obj: Any, pin: bool) -> Any:
    import torch

    if isinstance(obj, torch.Tensor):
        if obj.device.type == "cpu":
            return obj.detach().clone()
        host = torch.empty(obj.shape, dtype = obj.dtype, pin_memory = pin)
        # Pinned + non_blocking: queued on the current stream, so it is complete before any later copy back.
        return host.copy_(obj.detach(), non_blocking = pin)
    if isinstance(obj, (tuple, list)):
        return type(obj)(_to_host(o, pin) for o in obj)
    if isinstance(obj, dict):
        return {k: _to_host(v, pin) for k, v in obj.items()}
    return obj


def _to_device(obj: Any, device: Any) -> Any:
    import torch

    if isinstance(obj, torch.Tensor):
        return obj.to(device, non_blocking = obj.is_pinned())
    if isinstance(obj, (tuple, list)):
        return type(obj)(_to_device(o, device) for o in obj)
    if isinstance(obj, dict):
        return {k: _to_device(v, device) for k, v in obj.items()}
    return obj


class StepReplay:
    def __init__(self, device: str):
        self.device = device
        self.entries: list = []

    def clear(self) -> None:
        self.entries.clear()

    def _rng_state(self) -> tuple:
        import torch
        cuda = torch.cuda.get_rng_state() if self.device == "cuda" else None
        return torch.get_rng_state(), cuda

    def _set_rng_state(self, state: tuple) -> None:
        import torch

        cpu, cuda = state
        torch.set_rng_state(cpu)
        if cuda is not None:
            torch.cuda.set_rng_state(cuda)

    def record(self, inputs: tuple) -> None:
        from core.inference.host_pinning import host_pinning_allowed
        pin = self.device == "cuda" and host_pinning_allowed(self.device)
        self.entries.append((_to_host(inputs, pin = pin), self._rng_state()))

    def replay(self, fn: Any) -> list:
        out = []
        for host, state in self.entries:
            self._set_rng_state(state)
            out.append(fn(*_to_device(host, self.device)))
        return out


def plan_from_device(
    budget: BudgetedCheckpoint,
    fb_peak: int,
    alloc_before_step: int,
    max_canvas_area: Optional[int] = None,
    held_bytes: int = 0,
) -> None:
    import logging

    import torch

    log = logging.getLogger(__name__)
    try:
        # The optimizer's first step allocates its moments, which every later step carries.
        projected = int(fb_peak) + max(0, torch.cuda.memory_allocated() - int(alloc_before_step))
        projected += max(0, int(held_bytes))
        free, total = _mem_get_info()
        kept = budget.plan(
            projected, free, torch.cuda.memory_reserved(), total, max_canvas_area = max_canvas_area
        )
    except Exception as exc:  # noqa: BLE001 -- an optimisation only: every block stays checkpointed
        budget.fall_back()
        log.info("gradient checkpointing budget not applied: %s", exc)
        return
    log.info(
        "gradient checkpointing: keeping activations for %d of %d blocks (%.2f GiB)",
        kept,
        budget.total_blocks,
        budget.kept_bytes / (1 << 30),
    )


def step_down_message(budget: BudgetedCheckpoint) -> str:
    if budget.keep and not budget.disabled:
        return (
            "Ran out of GPU memory while keeping block activations; keeping "
            f"{len(budget.keep)} of {budget.total_blocks} blocks from this step on."
        )
    return (
        "Ran out of GPU memory while keeping block activations; every block is checkpointed "
        "from this step on."
    )


OUT_OF_MEMORY = object()


class BudgetedSteps:
    """On OUT_OF_MEMORY the caller drops its micro-batch references, calls rerun(fn), restarts its accumulators."""

    def __init__(
        self,
        budget: Optional[BudgetedCheckpoint],
        device: str,
        optimizer: Any,
        warn: Optional[Any] = None,
        on_step_down: Optional[Any] = None,
    ):
        self.budget = budget
        self.device = device
        self.optimizer = optimizer
        self.warn = warn
        self.on_step_down = on_step_down
        self.replay = StepReplay(device) if budget is not None else None
        self.reruns = 0
        self._pending: Optional[tuple] = None

    def start_step(self) -> None:
        if self.replay is not None:
            self.replay.clear()

    def forward_backward(self, fn: Any, inputs: tuple) -> Any:
        budget = self.budget
        if budget is None:
            return fn(*inputs)
        if budget.records_inputs:
            self.replay.record(inputs)
        try:
            return fn(*inputs)
        except Exception as exc:  # noqa: BLE001 -- re-raised unless a rerun can use less memory
            if not budget.can_retry or not is_out_of_memory(exc):
                raise
        # Outside the except block, so the failed graph is freed with its traceback.
        return OUT_OF_MEMORY

    def rerun(self, fn: Any) -> list:
        budget = self.budget
        while True:
            budget.step_down()
            self.reruns += 1
            # Partial gradients of the step are already accumulated: the whole step reruns.
            self.optimizer.zero_grad(set_to_none = True)
            gc.collect()
            _empty_cache(self.device)
            if self.on_step_down is not None:
                self.on_step_down()
            if self.warn is not None:
                self.warn(step_down_message(budget))
            try:
                results = self.replay.replay(fn)
            except Exception as exc:  # noqa: BLE001
                if not budget.can_retry or not is_out_of_memory(exc):
                    raise
                continue
            if not budget.can_retry:
                self.replay.clear()
            return results

    def before_update(self) -> None:
        import torch

        budget = self.budget
        self._pending = None
        if budget is not None and not budget.planned:
            self._pending = (torch.cuda.max_memory_allocated(), torch.cuda.memory_allocated())

    def after_update(self, max_canvas_area: Optional[int] = None) -> None:
        """Call only after an update that applied (an fp16 skipped step allocates no optimizer state)."""
        pending, self._pending = self._pending, None
        if pending is not None:
            plan_from_device(self.budget, pending[0], pending[1], max_canvas_area)


def _empty_cache(device: str) -> None:
    try:
        import torch
        module = getattr(torch, device, None)
        if module is not None and hasattr(module, "empty_cache"):
            module.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def is_out_of_memory(exc: BaseException) -> bool:
    try:
        import torch
        if isinstance(exc, torch.cuda.OutOfMemoryError):
            return True
    except Exception:  # noqa: BLE001
        pass
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def enable_budgeted_checkpointing(model: Any, device: str) -> Optional[BudgetedCheckpoint]:
    if gc_budget_mode() != "auto" or device != "cuda":
        return None
    if (os.environ.get(GC_MODE_ENV, "") or "").strip().lower() != "auto" and rocm_windows_discrete(
        device
    ):
        return None
    enable = getattr(model, "enable_gradient_checkpointing", None)
    if not callable(enable):
        return None
    try:
        import inspect
        if "gradient_checkpointing_func" not in inspect.signature(enable).parameters:
            return None
    except (TypeError, ValueError):
        return None
    budget = BudgetedCheckpoint()
    enable(gradient_checkpointing_func = budget)
    return budget
