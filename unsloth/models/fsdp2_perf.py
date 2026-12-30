# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Throughput FSDP2 layout for models fitting one GPU: frozen weights replicated, trainable sharded."""

from dataclasses import dataclass, field
from typing import Optional
import os
from types import SimpleNamespace

import torch

__all__ = [
    "FSDP2Layout",
    "plan_fsdp2_layout",
    "unit_ignored_params",
    "resolve_reshard_after_forward",
    "apply_fsdp2_prefetch",
    "shard_model_layout",
]

_TRUE = ("1", "true", "yes", "on")
_FALSE = ("0", "false", "no", "off")


def _env_tristate(name):
    value = os.environ.get(name, "auto").strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    return None


def _float8_stored_bytes(p):
    """Codes + scales bytes of a torchao Float8Tensor (its element_size() is 2x the real bytes); else None."""
    local = getattr(p, "_local_tensor", p)
    qdata = getattr(local, "qdata", None)
    if (
        not isinstance(qdata, torch.Tensor)
        or qdata.element_size() != 1
        or local.element_size() == 1
    ):
        return None
    if not any(c.__name__ == "Float8Tensor" for c in type(local).__mro__):
        return None
    scale = getattr(local, "scale", None)
    total = qdata.numel()
    if isinstance(scale, torch.Tensor):
        total += scale.numel() * scale.element_size()
    return total


_FLOAT8_DTYPES = frozenset(
    getattr(torch, name)
    for name in (
        "float8_e4m3fn",
        "float8_e4m3fnuz",
        "float8_e5m2",
        "float8_e5m2fnuz",
        "float8_e8m0fnu",
    )
    if hasattr(torch, name)
)


def _param_bytes(params, dtype = None):
    total = 0
    seen = set()
    for p in params:
        if id(p) in seen:
            continue
        seen.add(id(p))
        stored = _float8_stored_bytes(p)
        if stored is not None:
            total += stored
            continue
        size = dtype.itemsize if dtype is not None and p.is_floating_point() else p.element_size()
        total += p.numel() * size
    return total


def _device_bytes(device = None):
    """0 for CPU or non-CUDA meshes, which plan the sharded layout."""
    if device is not None and torch.device(device).type != "cuda":
        return 0
    try:
        if device is None:
            device = torch.cuda.current_device()
        return torch.cuda.get_device_properties(device).total_memory
    except Exception:
        return 0


def _device_free_bytes(device = None):
    if device is not None and torch.device(device).type != "cuda":
        return None
    try:
        if device is None:
            device = torch.cuda.current_device()
        free, _ = torch.cuda.mem_get_info(device)
        cached = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
        return int(free) + max(int(cached), 0)
    except Exception:
        return None


def _resident_bytes(params, device):
    if device is None:
        return 0
    target = torch.device(device)
    if target.type == "cuda" and target.index is None:
        try:
            target = torch.device("cuda", torch.cuda.current_device())
        except Exception:
            return 0
    return _param_bytes(p for p in params if p.device == target)


@dataclass
class FSDP2Layout:
    replicate_frozen: bool = False
    reshard_after_forward: bool = True
    prefetch: bool = False
    root_only: bool = False
    fits: bool = False
    frozen_bytes: int = 0
    trainable_bytes: int = 0
    device_bytes: int = 0
    available_bytes: Optional[int] = None
    reasons: list = field(default_factory = list)

    def as_dict(self):
        return {
            "replicate_frozen": self.replicate_frozen,
            "reshard_after_forward": self.reshard_after_forward,
            "prefetch": self.prefetch,
            "root_only": self.root_only,
            "fits": self.fits,
            "frozen_gib": round(self.frozen_bytes / 2**30, 3),
            "trainable_gib": round(self.trainable_bytes / 2**30, 3),
            "device_gib": round(self.device_bytes / 2**30, 1),
            "available_gib": None
            if self.available_bytes is None
            else round(self.available_bytes / 2**30, 2),
            "reasons": list(self.reasons),
        }


def plan_fsdp2_layout(
    model,
    param_dtype = None,
    reshard_after_forward = None,
    device = None,
    cpu_offload = False,
    fits = None,
    replicate_frozen = None,
    allow_root_only = True,
):
    """``fits`` / ``replicate_frozen`` None = auto or env; ``allow_root_only`` False keeps per-unit wrapping."""
    params = list(model.parameters())
    frozen = [p for p in params if not p.requires_grad]
    trainable = [p for p in params if p.requires_grad]
    layout = FSDP2Layout(
        frozen_bytes = _param_bytes(frozen),
        trainable_bytes = _param_bytes(trainable, param_dtype),
        device_bytes = _device_bytes(device),
    )
    try:
        fraction = float(os.environ.get("UNSLOTH_FSDP2_FIT_FRACTION", "0.4"))
    except ValueError:
        fraction = 0.4
    # Scales with `fraction`, so the free-memory rule binds only once > 20% of the card is in use.
    default_free_fraction = max(0.5, fraction / 0.8)
    try:
        free_fraction = float(
            os.environ.get("UNSLOTH_FSDP2_FREE_FIT_FRACTION", str(default_free_fraction))
        )
    except ValueError:
        free_fraction = default_free_fraction
    model_bytes = layout.frozen_bytes + layout.trainable_bytes
    forced = os.environ.get("UNSLOTH_FSDP2_LAYOUT", "auto").strip().lower()
    if fits is None and forced in ("fit", "sharded"):
        fits = forced == "fit"
    if fits is not None:
        layout.fits = bool(fits) and not cpu_offload
    else:
        layout.fits = (
            not cpu_offload
            and layout.device_bytes > 0
            and model_bytes <= fraction * layout.device_bytes
        )
        if layout.fits:
            # Ranks AND their decision, so one crowded rank shards everyone.
            free = _device_free_bytes(device)
            if free is not None:
                layout.available_bytes = free + _resident_bytes(params, device)
                if model_bytes > free_fraction * layout.available_bytes:
                    layout.fits = False
                    layout.reasons.append(
                        f"fits=False: only {layout.available_bytes / 2**30:.2f} GiB usable on this GPU "
                        f"(free + cached + resident model), model needs <= {free_fraction} of it"
                    )
    layout.reasons.append(
        f"fits={layout.fits} (model {model_bytes / 2**30:.2f} GiB vs {fraction} x {layout.device_bytes / 2**30:.1f} GiB)"
    )

    replicate = replicate_frozen
    if replicate is None:
        replicate = _env_tristate("UNSLOTH_FSDP2_REPLICATE_FROZEN")
    if replicate is None:
        replicate = layout.fits and len(frozen) > 0 and len(trainable) > 0
    layout.replicate_frozen = bool(replicate and frozen and trainable)

    resolve_reshard_after_forward(layout, reshard_after_forward)
    # The sharded layout keeps the caller's prefetch knobs.
    layout.prefetch = (
        layout.fits and os.environ.get("UNSLOTH_FSDP2_PREFETCH", "1").strip().lower() not in _FALSE
    )
    # Small LoRA set as one root unit: one all-gather and reduce-scatter per step, not per block.
    units = os.environ.get("UNSLOTH_FSDP2_TRAINABLE_UNITS", "auto").strip().lower()
    small = layout.trainable_bytes <= min(1 << 30, 0.01 * layout.device_bytes)
    layout.root_only = (
        allow_root_only
        and layout.replicate_frozen
        and (units == "root" or (units == "auto" and small))
    )
    layout.reasons.append(
        f"root_only={layout.root_only} (trainable {layout.trainable_bytes / 2**20:.1f} MiB)"
    )
    return layout


def resolve_reshard_after_forward(
    layout,
    reshard_after_forward = None,
    note = True,
):
    """Call again after ``fits`` changes (ranks agreeing on one layout) so every rank derives the same value."""
    env_reshard = _env_tristate("UNSLOTH_FSDP2_RESHARD_AFTER_FORWARD")
    if reshard_after_forward is not None:
        layout.reshard_after_forward = reshard_after_forward
        source = "config"
    elif env_reshard is not None:
        layout.reshard_after_forward = env_reshard
        source = "env"
    else:
        layout.reshard_after_forward = not layout.fits
        source = None
    if note and source is not None:
        layout.reasons.append(f"reshard_after_forward from {source}")
    return layout.reshard_after_forward


def unit_ignored_params(module, layout):
    if not layout.replicate_frozen:
        return None
    ignored = {p for p in module.parameters() if not p.requires_grad}
    return ignored or None


def _has_managed_params(module, ignored):
    return any(ignored is None or p not in ignored for p in module.parameters())


def apply_fsdp2_prefetch(
    units,
    forward_depth = 1,
    backward_depth = 1,
    model = None,
):
    """With a verified fixed-loop decoder in `model`, the lists follow execution order, repeated passes included."""
    units = [u for u in units if hasattr(u, "set_modules_to_forward_prefetch")]
    loop = fixed_loop_schedule(model, units) if model is not None else None
    if loop is not None:
        _apply_scheduled_prefetch(units, loop[0], loop[1], forward_depth, backward_depth)
        return len(units)
    for i, unit in enumerate(units):
        ahead = units[i + 1 : i + 1 + forward_depth]
        behind = units[max(0, i - backward_depth) : i][::-1]
        if ahead:
            unit.set_modules_to_forward_prefetch(ahead)
            _skip_forward_prefetch_in_backward(unit, ahead)
        if behind:
            unit.set_modules_to_backward_prefetch(behind)
    return len(units)


# These decoders run layers [loop_layer_index_start, loop_layer_index_end) loop_num_passes times in a row.
_FIXED_LOOP_MODEL_TYPES = ("inkling2_loop_text", "inkling2_loop")


def fixed_loop_schedule(model, units):
    """`order` lists unit indices in execution order: A B C D with B C looped twice give [0, 1, 2, 1, 2, 3]."""
    found = []
    for module in model.modules():
        config = getattr(module, "config", None)
        if getattr(config, "model_type", None) not in _FIXED_LOOP_MODEL_TYPES:
            continue
        if not hasattr(module, "message_input") or not isinstance(
            getattr(module, "layers", None), torch.nn.ModuleList
        ):
            continue
        bounds = [
            getattr(config, k, None)
            for k in ("loop_layer_index_start", "loop_layer_index_end", "loop_num_passes")
        ]
        if not all(isinstance(v, int) and not isinstance(v, bool) for v in bounds):
            continue
        found.append((module, *bounds))
    if len(found) != 1:
        return None
    decoder, start, end, passes = found[0]
    layers = list(decoder.layers)
    if not (0 <= start < end <= len(layers)) or passes < 2:
        return None
    position = {id(u): i for i, u in enumerate(units)}
    looped = [position.get(id(layer)) for layer in layers[start:end]]
    if None in looped or looped != list(range(looped[0], looped[0] + len(looped))):
        return None
    first, last = looped[0], looped[-1] + 1
    order = list(range(first)) + looped * passes + list(range(last, len(units)))
    return order, decoder


def _lookahead(order, at, depth):
    """Stops at the unit itself or a repeat: a unit is gathered once however often it is named."""
    seen = {order[at]}
    out = []
    for j in order[at + 1 :]:
        if len(out) >= depth or j in seen:
            break
        seen.add(j)
        out.append(j)
    return out


def _shared_prefix(lists):
    out = []
    for column in zip(*lists):
        if any(c != column[0] for c in column):
            break
        out.append(column[0])
    return out


def _apply_scheduled_prefetch(units, order, decoder, forward_depth, backward_depth):
    """Backward gets only the prefix all occurrences share; when empty, FSDP2's default order applies."""
    rev = order[::-1]
    occurrences = {}
    for at, i in enumerate(order):
        occurrences.setdefault(i, []).append(at)
    rev_occurrences = {}
    for at, i in enumerate(rev):
        rev_occurrences.setdefault(i, []).append(at)
    counters = []
    for i, unit in enumerate(units):
        ahead = [_lookahead(order, at, forward_depth) for at in occurrences[i]]
        behind = _shared_prefix([_lookahead(rev, at, backward_depth) for at in rev_occurrences[i]])
        if all(a == ahead[0] for a in ahead):
            if ahead[0]:
                targets = [units[j] for j in ahead[0]]
                unit.set_modules_to_forward_prefetch(targets)
                _skip_forward_prefetch_in_backward(unit, targets)
        else:
            counters.append(
                _per_occurrence_forward_prefetch(unit, [[units[j] for j in a] for a in ahead])
            )
        if behind:
            unit.set_modules_to_backward_prefetch([units[j] for j in behind])
    if counters:

        def _reset(module, args):
            if not _in_backward():
                for counter in counters:
                    counter["n"] = 0

        decoder.register_forward_pre_hook(_reset, prepend = True)


def _per_occurrence_forward_prefetch(unit, lists):
    """lists[k] applies on the k-th call per decoder forward; checkpointing recomputes in backward do not count."""
    keep_in_backward = os.environ.get("UNSLOTH_FSDP2_RECOMPUTE_PREFETCH", "0").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    unit.set_modules_to_forward_prefetch(lists[0])
    unit._unsloth_occurrence_prefetch = lists
    counter = getattr(unit, "_unsloth_occurrence_counter", None)
    if counter is not None:  # already hooked: the hook reads the new lists
        counter["n"] = 0
        return counter
    counter = unit._unsloth_occurrence_counter = {"n": 0}

    def _pre_forward(module, args):
        if _in_backward():
            if not keep_in_backward:
                module.set_modules_to_forward_prefetch([])
            return
        lists = module._unsloth_occurrence_prefetch
        k = counter["n"] % len(lists)
        counter["n"] += 1
        module.set_modules_to_forward_prefetch(lists[k])

    # prepend: runs before FSDP's own pre-forward hook, which issues the prefetch.
    unit.register_forward_pre_hook(_pre_forward, prepend = True)
    return counter


def _in_backward():
    task = getattr(torch._C, "_current_graph_task_id", None)
    return task is not None and task() != -1


def _skip_forward_prefetch_in_backward(unit, ahead):
    """Checkpointing recompute would re-gather block i+1, whose backward already ran: a wasted all-gather."""
    if os.environ.get("UNSLOTH_FSDP2_RECOMPUTE_PREFETCH", "0").strip().lower() in (
        "1",
        "true",
        "yes",
    ):
        return
    if getattr(unit, "_unsloth_recompute_prefetch_hooked", False):
        unit._unsloth_forward_prefetch = list(ahead)
        return
    unit._unsloth_forward_prefetch = list(ahead)
    state = {"cleared": False}

    def _pre_forward(module, args):
        if _in_backward():
            if not state["cleared"]:
                module.set_modules_to_forward_prefetch([])
                state["cleared"] = True
        elif state["cleared"]:
            module.set_modules_to_forward_prefetch(module._unsloth_forward_prefetch)
            state["cleared"] = False

    # prepend: runs before FSDP's own pre-forward hook, which issues the prefetch.
    unit.register_forward_pre_hook(_pre_forward, prepend = True)
    unit._unsloth_recompute_prefetch_hooked = True


# Units ahead in forward and behind in backward for the sharded layout's explicit prefetch.
SHARDED_PREFETCH_DEPTH = 2


def sharded_prefetch_depths():
    return (
        _env_int("UNSLOTH_FSDP2_PREFETCH_FWD", SHARDED_PREFETCH_DEPTH),
        _env_int("UNSLOTH_FSDP2_PREFETCH_BWD", SHARDED_PREFETCH_DEPTH),
    )


def _offload_budget_bytes(device, params):
    free = _device_free_bytes(device)
    if free is None:
        return None
    try:
        fraction = float(os.environ.get("UNSLOTH_FSDP2_CPU_OFFLOAD_FRACTION", "0.6"))
    except ValueError:
        fraction = 0.6
    return int(fraction * (free + _resident_bytes(params, device)))


def _static_bytes(
    params,
    world,
    state_bytes = None,
):
    total = 0
    for p in params:
        stored = None if p.requires_grad else _float8_stored_bytes(p)
        if stored is not None:
            total += stored
            continue
        size = p.element_size()
        if p.requires_grad:
            total += p.numel() * (2 * size + (8 if state_bytes is None else state_bytes(p)))
        else:
            total += p.numel() * size
    return total / max(1, world)


def _state_size_module():
    """Loaded by path: this module is also loaded without the unsloth package."""
    import importlib.util
    import sys

    key = "_unsloth_fsdp2_perf_state_size"
    module = sys.modules.get(key)
    if module is None:
        path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "optimizers",
            "state_size.py",
        )
        spec = importlib.util.spec_from_file_location(key, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[key] = module
    return module


def optimizer_state_bytes(
    model,
    optim,
    world = 1,
    optim_args = None,
    device = None,
):
    flag = os.environ.get("UNSLOTH_FSDP2_CPU_OFFLOAD_OPTIM_AWARE", "1").strip().lower()
    if optim is None or flag in ("0", "false", "no", "off"):
        return None
    name = str(getattr(optim, "value", optim)).strip().lower()
    args = None if optim_args is None else SimpleNamespace(optim = name, optim_args = optim_args)
    # None keeps the float32 AdamW charge; _static_bytes multiplies by numel, so return bytes per element.
    total = _state_size_module().state_bytes_fn(
        name, model, args, world = world, sharded = True, device = device
    )
    if total is None:
        return None
    return lambda p: total(p) / max(1, p.numel())


def plan_cpu_offload_units(unit_bytes, fixed_bytes, budget):
    on_gpu = sum(unit_bytes)
    for n in range(len(unit_bytes) + 1):
        if fixed_bytes + on_gpu <= budget:
            return n
        if n < len(unit_bytes):
            on_gpu -= unit_bytes[len(unit_bytes) - 1 - n]
    return None


def auto_cpu_offload_units(
    model,
    units,
    layout,
    ignored,
    device,
    world,
    param_dtype = None,
    agree = None,
    unit_reshard_after_forward = None,
    prefetch = (0, 0),
    on_cpu = (),
    optim = None,
    optim_args = None,
):
    """`agree` must be a MAX over ranks."""
    ignored = set(ignored or ())
    targets = []
    for unit in [] if layout.root_only else units:
        own = ignored | (unit_ignored_params(unit, layout) or set())
        params = [p for p in unit.parameters() if p not in own]
        if params:
            targets.append((unit, params))
    in_units = {id(p) for _, params in targets for p in params}
    skip = in_units | set(on_cpu)
    rest = [p for p in model.parameters() if id(p) not in skip]
    whole = lambda p: p in ignored or (layout.replicate_frozen and not p.requires_grad)
    sharded = [p for p in rest if not whole(p)]
    replicated = [p for p in rest if whole(p)]
    state = optimizer_state_bytes(model, optim, world, optim_args, device = device)
    whole_state = (
        optimizer_state_bytes(model, optim, 1, optim_args, device = device) if world > 1 else state
    )
    fixed = _static_bytes(sharded, world, state) + _static_bytes(replicated, 1, whole_state)
    gather_size = param_dtype.itemsize if isinstance(param_dtype, torch.dtype) else 4

    def gathered(params):
        # Packed uint8 / float8 codes gather uncast (fsdp2_qlora's init_dtype_attrs).
        return sum(
            _float8_stored_bytes(p)
            or p.numel()
            * (
                gather_size
                if p.is_floating_point() and p.dtype not in _FLOAT8_DTYPES
                else p.element_size()
            )
            for p in params
        )

    fixed += gathered(sharded)
    # Mirrors shard_model_layout: root and kept units stay gathered, resharded ones peak at (1 + depth) units.
    kept, resharded = [], []
    for i, (unit, params) in enumerate(targets):
        reshard = layout.reshard_after_forward
        if unit_reshard_after_forward is not None:
            chosen = unit_reshard_after_forward(i, unit)
            reshard = reshard if chosen is None else chosen
        (resharded if reshard is True else kept).append(gathered(params))
    depth = max(*prefetch, *sharded_prefetch_depths())
    fixed += sum(kept) + (1 + depth) * max(resharded, default = 0)
    budget = _offload_budget_bytes(device, list(model.parameters()))
    n = None
    if budget is not None:
        n = plan_cpu_offload_units(
            [_static_bytes(params, world, state) for _, params in targets], fixed, budget
        )
    encoded = len(targets) + 1 if n is None else n
    if agree is not None:
        encoded = agree(encoded)
    n = None if encoded > len(targets) else encoded
    return n, len(targets), budget


def _env_int(name, default):
    try:
        return max(1, int(os.environ.get(name, default)))
    except ValueError:
        return default


def shard_model_layout(
    model,
    units,
    mp_policy,
    layout,
    mesh = None,
    offload_policy = None,
    ignored_params = None,
    extra_units = (),
    fully_shard_fn = None,
    reshard_last_block = False,
    unit_reshard_after_forward = None,
    forward_prefetch = 0,
    backward_prefetch = 0,
    shard_kwargs = None,
    offload_units = None,
):
    """The last unit never reshards after forward (backward starts there) unless `reshard_last_block`."""
    if fully_shard_fn is None:
        try:
            from torch.distributed.fsdp import fully_shard as fully_shard_fn
        except ImportError:  # torch 2.4 / 2.5
            from torch.distributed._composable.fsdp import fully_shard as fully_shard_fn

    kwargs = {"mp_policy": mp_policy}
    if mesh is not None:
        kwargs["mesh"] = mesh
    if offload_policy is not None:
        kwargs["offload_policy"] = offload_policy
    if shard_kwargs:
        kwargs.update(shard_kwargs)
    extra_ignored = set(ignored_params or ())

    def _ignored(module):
        own = unit_ignored_params(module, layout) or set()
        if extra_ignored:
            own = own | {p for p in module.parameters() if p in extra_ignored}
        return own or None

    def _wrap(
        module,
        reshard,
        ignored,
        offload = True,
    ):
        kw = dict(kwargs)
        if not offload:
            kw.pop("offload_policy", None)
        if ignored:
            kw["ignored_params"] = ignored
        fully_shard_fn(module, reshard_after_forward = reshard, **kw)
        module._unsloth_reshard_after_forward = reshard

    targets = []
    for unit in [] if layout.root_only else units:
        ignored = _ignored(unit)
        if _has_managed_params(unit, ignored):
            targets.append((unit, ignored))
    wrapped = []
    last = len(targets) - 1
    partial = offload_policy is not None and offload_units is not None
    first_offloaded = len(targets) - max(0, int(offload_units)) if partial else 0
    for i, (unit, ignored) in enumerate(targets):
        reshard = reshard_last_block if i == last else layout.reshard_after_forward
        if unit_reshard_after_forward is not None:
            chosen = unit_reshard_after_forward(i, unit)
            reshard = reshard if chosen is None else chosen
        _wrap(unit, reshard, ignored, offload = i >= first_offloaded)
        wrapped.append(unit)
    for unit in [] if layout.root_only else extra_units:
        ignored = _ignored(unit)
        if _has_managed_params(unit, ignored):
            _wrap(unit, layout.reshard_after_forward, ignored, offload = not partial)
    # The root holds embeddings / final norm / lm_head; it is used again first in backward.
    _wrap(model, False, _ignored(model), offload = not partial)
    if len(wrapped) > 1:
        if forward_prefetch > 0 or backward_prefetch > 0:
            apply_fsdp2_prefetch(wrapped, forward_prefetch, backward_prefetch, model = model)
        elif layout.prefetch:
            apply_fsdp2_prefetch(
                wrapped,
                forward_depth = _env_int("UNSLOTH_FSDP2_PREFETCH_FWD", 1),
                backward_depth = _env_int("UNSLOTH_FSDP2_PREFETCH_BWD", 1),
                model = model,
            )
    model._unsloth_fsdp2_layout = layout.as_dict()
    return wrapped
