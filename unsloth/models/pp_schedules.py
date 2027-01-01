# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Usage: apply_pipeline_parallel(model, mesh["pp"], n_microbatches = 8, schedule = "interleaved1f1b")"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
from typing import Optional

import torch
import torch.nn as nn

__all__ = [
    "ScheduleSpec",
    "schedule_spec",
    "stage_indices",
    "validate_schedule",
    "SCHEDULE_NAMES",
]


@dataclasses.dataclass(frozen = True)
class ScheduleSpec:
    name: str
    torch_name: str
    multi: bool  # PipelineScheduleMulti: a list of local stages
    style: str
    default_stages_per_rank: int


_SPECS = {
    "gpipe": ScheduleSpec("gpipe", "ScheduleGPipe", False, "single", 1),
    "1f1b": ScheduleSpec("1f1b", "Schedule1F1B", False, "single", 1),
    "interleaved1f1b": ScheduleSpec("interleaved1f1b", "ScheduleInterleaved1F1B", True, "loop", 2),
    "loopedbfs": ScheduleSpec("loopedbfs", "ScheduleLoopedBFS", True, "loop", 2),
    "interleavedzerobubble": ScheduleSpec(
        "interleavedzerobubble", "ScheduleInterleavedZeroBubble", True, "loop", 2
    ),
    "zbvzerobubble": ScheduleSpec("zbvzerobubble", "ScheduleZBVZeroBubble", True, "v", 2),
    "dualpipev": ScheduleSpec("dualpipev", "ScheduleDualPipeV", True, "v", 2),
}
_ALIASES = {"zbv": "zbvzerobubble", "interleavedzb": "interleavedzerobubble"}
SCHEDULE_NAMES = tuple(_SPECS)


def _normalize(name):
    key = str(name).lower().replace("-", "").replace("_", "").replace(" ", "")
    if key.startswith("schedule"):
        key = key[len("schedule") :]
    return _ALIASES.get(key, key)


def schedule_spec(name) -> ScheduleSpec:
    spec = _SPECS.get(_normalize(name))
    if spec is None:
        raise ValueError(
            f"Unsloth: pipeline schedule must be one of {SCHEDULE_NAMES}, got {name!r}."
        )
    return spec


def torch_schedule_class(spec):
    from torch.distributed.pipelining import schedules

    cls = getattr(schedules, spec.torch_name, None)
    if cls is None:
        raise RuntimeError(
            f"Unsloth: torch {torch.__version__} has no {spec.torch_name} "
            f"(pipeline schedule {spec.name!r})."
        )
    return cls


def resolve_stages_per_rank(spec, stages_per_rank):
    v = spec.default_stages_per_rank if stages_per_rank is None else int(stages_per_rank)
    if v < 1:
        raise ValueError("Unsloth: PPConfig.stages_per_rank must be >= 1.")
    if spec.style == "single" and v != 1:
        raise ValueError(
            f"Unsloth: the {spec.name} schedule runs one stage per rank (PPConfig.stages_per_rank = {v}); "
            "use 'interleaved1f1b' or 'loopedbfs' for several."
        )
    if spec.style == "v" and v != 2:
        raise ValueError(
            f"Unsloth: the {spec.name} schedule runs exactly 2 stages per rank (V placement), got "
            f"PPConfig.stages_per_rank = {v}."
        )
    return v


def stage_indices(spec, rank, pp, stages_per_rank):
    """Global stage indices pp rank `rank` keeps, in execution order of its forward."""
    if spec.style == "single":
        return (rank,)
    if spec.style == "loop":
        return tuple(rank + k * pp for k in range(stages_per_rank))
    return (rank, 2 * pp - 1 - rank)


class _NoParams(nn.Module):
    def forward(self, x):
        return x


def v_schedules_supported():
    """V placement needs PipelineStage._is_same_rank (torch >= 2.12)."""
    try:
        from torch.distributed.pipelining import PipelineStage
    except ImportError:
        return False
    return hasattr(PipelineStage, "_is_same_rank")


def validate_schedule(spec, group, pp, stages_per_rank, n_microbatches, rank):
    """Build the schedule on placeholder stages so torch's checks run before the model is cut."""
    from torch.distributed.pipelining import PipelineStage

    cls = torch_schedule_class(spec)
    if spec.style == "v" and not v_schedules_supported():
        raise ValueError(
            f"Unsloth: the {spec.name} pipeline schedule (V placement: two adjacent stages on one rank) needs "
            f"a torch whose PipelineStage handles adjacent stages on one rank (torch >= 2.12); on torch "
            f"{torch.__version__} torch's stage setup between them fails. Use 'interleaved1f1b' or "
            "'interleavedzerobubble'."
        )
    num_stages = pp * stages_per_rank
    local = stage_indices(spec, rank, pp, stages_per_rank)
    example = torch.empty((1, 1), device = "meta")
    stages = [
        PipelineStage(
            _NoParams(),
            k,
            num_stages,
            torch.device("cpu"),
            input_args = example,
            output_args = example,
            group = group,
        )
        for k in local
    ]
    loss_fn = lambda output, target: output.sum()  # noqa: E731
    try:
        if spec.multi:
            schedule = cls(stages, n_microbatches, loss_fn = loss_fn, scale_grads = False)
        else:
            schedule = cls(stages[0], n_microbatches, loss_fn = loss_fn, scale_grads = False)
    except (ValueError, AssertionError, RuntimeError) as exc:
        raise ValueError(
            f"Unsloth: the {spec.name} pipeline schedule cannot run {n_microbatches} micro-batches over "
            f"{num_stages} stages ({pp} ranks x {stages_per_rank}): {exc}"
        ) from None
    order = getattr(schedule, "pipeline_order", None)
    if not order:
        # GPipe runs every forward first; 1F1B interleaves.
        return {"interleaved": spec.name == "1f1b" and pp > 1, "split_backward": False}
    interleaved = split = False
    for actions in order.values():
        seen_backward = False
        for action in actions:
            if action is None:
                continue
            # By name: the enum's values are ints on torch 2.10, letters later.
            kind = getattr(action.computation_type, "name", str(action.computation_type))
            if kind == "FORWARD":
                interleaved = interleaved or seen_backward
            elif kind in ("FULL_BACKWARD", "BACKWARD_INPUT", "BACKWARD_WEIGHT"):
                seen_backward = True
                split = split or kind != "FULL_BACKWARD"
    return {"interleaved": interleaved, "split_backward": split}


def non_reentrant_checkpointing_only(model) -> Optional[bool]:
    """None: no checkpointing; True: all non-reentrant torch checkpointing; False otherwise."""
    import torch.utils.checkpoint as checkpointing

    # Unsloth's non_reentrant_checkpoint wrapper always calls torch's with use_reentrant = False.
    original = getattr(checkpointing, "_old_checkpoint", None) or checkpointing.checkpoint
    original = getattr(original, "_unsloth_original", original)

    def non_reentrant_wrapper(func):
        return getattr(func, "_unsloth_original", None) is original

    current = checkpointing.checkpoint
    patched = current is not original and not non_reentrant_wrapper(current)
    found = False
    for module in model.modules():
        if getattr(module, "gradient_checkpointing", False) is not True:
            continue
        found = True
        if patched:
            return False
        func = getattr(module, "_gradient_checkpointing_func", None)
        # offload_layers wraps the function of each layer it swaps; the one inside still does the checkpointing.
        while getattr(func, "_unsloth_block_swap_wrapper", None) is func and func is not None:
            func = func.__wrapped__
        if isinstance(func, functools.partial):
            if non_reentrant_wrapper(func.func):
                continue
            if func.func is not original or func.keywords.get("use_reentrant", True) is not False:
                return False
        elif not non_reentrant_wrapper(func):
            return False
    from unsloth.models._gc_config_default import (
        is_activation_checkpointing as _is_activation_checkpointing,
    )

    if not found and bool(_is_activation_checkpointing(model)):
        return False
    return True if found else None


def allow_split_backward():
    """True if AOTAutograd donated buffers are on, so a zero bubble step must turn them off."""
    try:
        import torch._functorch.config as functorch_config
    except ImportError:
        return False
    return bool(getattr(functorch_config, "donated_buffer", False))


@contextlib.contextmanager
def split_backward_scope(enabled = True):
    """Turns AOTAutograd donated buffers off by a plain write: config.patch is thread local on torch >= 2.12."""
    try:
        import torch._functorch.config as functorch_config
    except ImportError:
        functorch_config = None
    if (
        not enabled
        or functorch_config is None
        or not getattr(functorch_config, "donated_buffer", False)
    ):
        yield
        return
    functorch_config.donated_buffer = False
    try:
        yield
    finally:
        functorch_config.donated_buffer = True


@functools.lru_cache(maxsize = None)
def split_backward_keeps_function_nodes() -> bool:
    """Split backward needs _input_metadata after the output dies; torch <= 2.12 fails, so this probes."""

    class _Probe(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x * 2

        @staticmethod
        def backward(ctx, grad):
            return grad * 2

    try:
        with torch.enable_grad():
            out = _Probe.apply(torch.ones(1, requires_grad = True))
            node = out.grad_fn
            del out
            node._input_metadata
    except RuntimeError:
        return False
    except Exception:
        # Do not refuse on a probe we cannot interpret.
        return True
    return True


def compiled_blocks(model):
    found = []
    calls = {}
    for name, module in model.named_modules():
        cls_forward = getattr(type(module), "forward", None)
        inst_forward = module.__dict__.get("forward")
        if id(cls_forward) not in calls:
            calls[id(cls_forward)] = _calls_compiled(cls_forward)
        if (
            getattr(cls_forward, "_unsloth_block_compiled", False)
            or module.__dict__.get("_compiled_call_impl") is not None
            or type(module).__name__ == "OptimizedModule"
            or hasattr(_unwrap_callable(inst_forward), "_torchdynamo_orig_callable")
            or hasattr(inst_forward, "_torchdynamo_orig_callable")
            or calls[id(cls_forward)]
            or (inst_forward is not None and _calls_compiled(inst_forward))
        ):
            found.append(name or type(module).__name__)
    return found


def _is_compiled(value):
    try:
        return (
            hasattr(value, "_torchdynamo_orig_callable")
            or hasattr(value, "_unsloth_compiled_func")
            or type(value).__name__ == "OptimizedModule"
        )
    except Exception:
        return False


def _calls_compiled(forward):
    """True if forward calls a compiled function; unsloth_zoo keeps class forward eager."""
    fn = _unwrap_callable(forward)
    code = getattr(fn, "__code__", None)
    scope = getattr(fn, "__globals__", None)
    if code is None or not isinstance(scope, dict):
        return False
    if any(_is_compiled(scope.get(name)) for name in code.co_names if name in scope):
        return True
    for cell in getattr(fn, "__closure__", None) or ():
        try:
            value = cell.cell_contents
        except ValueError:
            continue
        if _is_compiled(value):
            return True
    return False


_SINGLE_BACKWARD_MODULES = ("unsloth.kernels.fast_lora",)


def _unwrap_callable(value):
    """Cohere MLP is MethodType(partial(apply_lora_mlp, ...))."""
    for _ in range(16):
        if isinstance(value, functools.partial):
            value = value.func
        elif hasattr(value, "__func__"):
            value = value.__func__
        else:
            break
    return value


def single_backward_kernels(model):
    """Fused LoRA kernels: backward mutates saved tensors, so split backward cannot run."""
    found = set()
    for module in model.modules():
        candidates = list(module.__dict__.values()) + [getattr(type(module), "forward", None)]
        for value in candidates:
            fn = _unwrap_callable(value)
            if callable(fn) and getattr(fn, "__module__", None) in _SINGLE_BACKWARD_MODULES:
                found.add(getattr(fn, "__name__", repr(fn)))
    return sorted(found)
