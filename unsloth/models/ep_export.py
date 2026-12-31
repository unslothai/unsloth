# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Merged, GGUF and torchao exports of an expert parallel model: rank 0 gathers all experts and writes."""

from __future__ import annotations

import contextlib

import torch

from . import ep_native as epn
from . import tp_native as tpn
from . import tp_replica

__all__ = ["ep_collective", "export_problem"]

_ONE_PROCESS = (
    "Save the adapter (model.save_pretrained or trainer.save_model, on every rank), then load the base model with "
    "it in one process and call {what} there."
)


def _expert_items(model):
    """(parameter, [(module, name)]) of this rank's expert shards, by name: a forward reorders a module's parameters."""
    found = {}
    for path, module in model.named_modules():
        for name, param in module._parameters.items():
            if param is not None and getattr(param, epn._EP, None) is not None:
                found.setdefault(id(param), (f"{path}.{name}", param, []))[2].append((module, name))
    return [item[1:] for item in sorted(found.values(), key = lambda item: item[0])]


def export_problem(
    model,
    what,
    in_place = None,
):
    """Why this export cannot run here, or None. The same answer on every rank."""
    why = None
    if tpn.is_tensor_parallel(model):
        why = "with tensor parallel the attention and MLP weights are split too"
    elif epn._is_fsdp2(model):
        why = "with FSDP2 the other weights are split too"
    elif epn._lists().list_blocks(model):
        why = "this model keeps one module per expert, and a rank holds only its own ones"
    elif in_place is not None:
        why = f'save_method = "{in_place}" merges in place, which only the first process would do'
    if why is None:
        return None
    return f"Unsloth: {what} is not supported under expert parallel here: {why}. " + (
        _ONE_PROCESS.format(what = what)
    )


def _local_bytes(param):
    return param.data.numel() * param.data.element_size()


def _companion_bytes(param):
    state = getattr(param, "quant_state", None)
    if state is not None:
        return state.absmax.numel() * 4  # gathered as float32
    values = param._init_kwargs().values() if hasattr(param, "_init_kwargs") else ()
    return sum(v.numel() * v.element_size() for v in values if isinstance(v, torch.Tensor))


def _whole_bytes(items, ep):
    sizes = [(_local_bytes(param) + _companion_bytes(param)) * ep for param, _ in items]
    return sum(sizes) + 2 * max(sizes, default = 0)


def _agree(error, what):
    """Collective over the world: raises on every rank when one of them failed."""
    if not _any_failed(error, None):
        return
    if error is not None:
        raise error
    raise RuntimeError(
        f"Unsloth: {what} under expert parallel failed on another process; its error says why."
    )


def _any_failed(error, group):
    import torch.distributed as dist

    flag = torch.tensor([error is not None], dtype = torch.int32, device = tpn._flag_device(group))
    dist.all_reduce(flag, op = dist.ReduceOp.MAX, group = group)
    return bool(flag.item())


def _reserve(param, ep, keep):
    """Takes and frees the buffers of the next gather: out of memory must show before it, not inside it."""
    if keep or getattr(param, epn._EP)[0] == "4bit":  # 4-bit stacks go through an all_gather
        size = _local_bytes(param)
        # All at once, each its own block: the gather then takes these from the allocator's cache.
        held = [
            torch.empty(n, dtype = torch.uint8, device = param.device)
            for n in [size] * ep + [size * ep]
        ]
        del held


def _pick_device(model, items, ep, keep):
    """Collective over the world: rank 0's GPU if all experts fit there, else host RAM, else None."""
    import torch.distributed as dist

    device, choice = tp_replica._device(model), [None]
    if keep:
        need = _whole_bytes(items, ep)
        need += tp_replica._margin(need)
        if need <= tp_replica._free_bytes(device)[0]:
            choice = ["device"]
        elif need <= tp_replica._host_free():
            choice = ["cpu"]
    dist.broadcast_object_list(choice, src = 0)
    if choice[0] is None:
        return None
    return device if choice[0] == "device" else torch.device("cpu")


def _whole_packed(param, group, ep, device, keep):
    """The packed stacks (codes, scales) are expert-major; what every expert shares stays as it is."""
    held, kwargs = param.shape[0], dict(param._init_kwargs())
    data = tp_replica._gather_cat(param.data, 0, group, ep)
    for key, value in kwargs.items():
        if isinstance(value, torch.Tensor) and value.dim() and value.shape[0] == held:
            whole = tp_replica._gather_cat(value, 0, group, ep)
            kwargs[key] = whole.to(device) if keep else None
    if not keep:
        return None
    new = type(param)(data.to(device), requires_grad = False, **kwargs)
    for key, value in param.__dict__.items():
        if key != epn._EP and key not in new.__dict__:
            new.__dict__[key] = value
    new._original_shape = torch.Size((held * ep,) + tuple(param._original_shape)[1:])
    return new


def _whole(param, module, group, ep, device, keep):
    layout = getattr(param, epn._EP)
    if layout[0] != "4bit":
        full = epn._gather_expert(param, group, dst = 0)
        if not keep:
            return None
        return torch.nn.Parameter(full.to(device), requires_grad = param.requires_grad)
    if tpn._is_params4bit(param):
        new = tp_replica._full_expert_params4bit(param, module, group, device, keep, ep)
    else:
        new = _whole_packed(param, group, ep, device, keep)
    if keep:
        new.__dict__.pop(epn._EP, None)
    return new


def _swap_in(items, group, ep, device, keep, swaps):
    """This rank's error, or None. Every gather is agreed on first, so no rank waits in one that another left."""
    error = None
    for param, owners in items:
        if error is None:
            try:
                _reserve(param, ep, keep)
            except Exception as exc:
                error = exc
        if _any_failed(error, group):
            break
        try:
            new = _whole(param, owners[0][0], group, ep, device, keep)
        except Exception as exc:
            error = exc
            continue
        for owner, name in owners if keep else ():
            swaps.append((owner, name, param))
            owner._parameters[name] = new
    return error


@contextlib.contextmanager
def _without_layout(model):
    """Off: what marks the model as split. Exports refuse on it, and a copy of the model that an export merges could
    neither copy the process groups nor save itself (these methods save the model they were made for)."""
    hidden = []

    def hide(owner, key):
        if key in owner.__dict__:
            hidden.append((owner, key, owner.__dict__.pop(key)))

    try:
        for level in epn._levels(model):
            for key, prior in (level.__dict__.get(epn._EP_PRIOR) or {}).items():
                hide(level, key)
                if prior is not None:
                    level.__dict__[key] = prior
        for owner in (*epn._levels(model), *model.modules()):
            for key in (epn._EP, epn._EP_REP, "_unsloth_tp_expert_shard"):
                hide(owner, key)
        yield
    finally:
        for owner, key, value in hidden:
            owner.__dict__[key] = value


@contextlib.contextmanager
def _whole_experts(model, what):
    """Rank 0 holds every expert inside; the shards come back after. The other ranks only send theirs."""
    import torch.distributed as dist

    mesh = epn._mesh(model)
    group, ep, keep = mesh.get_group(), mesh.size(), dist.get_rank() == 0
    items, swaps, error = _expert_items(model), [], None
    device = _pick_device(model, items, ep, keep)
    if device is None:
        raise RuntimeError(
            f"Unsloth: {what} under expert parallel puts all experts together in the first process, and they fit "
            f"neither its GPU nor its host RAM. " + _ONE_PROCESS.format(what = what)
        )
    try:
        if 0 in dist.get_process_group_ranks(group):  # other replicas hold the same experts
            with torch.no_grad():
                error = _swap_in(items, group, ep, device, keep, swaps)
        _agree(error, what)
        yield
    finally:
        for owner, name, param in swaps:
            owner._parameters[name] = param


def _as_one_process(model, call):
    epn._SAVING.append(True)
    try:
        with epn._whole_expert_counts(model), _without_layout(model):
            return call()
    finally:
        epn._SAVING.pop()


def ep_collective(
    model,
    what,
    call,
    in_place = None,
):
    """Every rank must call it; only rank 0 runs `call`, the others wait and return its result."""
    if tp_replica._ACTIVE:
        return call()
    problem = export_problem(model, what, in_place)
    if problem is not None:
        raise NotImplementedError(problem)
    from ._decode_promote import whole_layers_for_export
    from .layout_offload import bring_back, put_back

    root, error = next(iter(epn._levels(model)), model), None
    if tp_replica._rank() == 0:
        print(
            f"Unsloth: {what}: gathering the experts of all processes to the first one, which saves."
        )
    try:
        try:
            whole_layers_for_export(model)
            bring_back(root, None, what)
        except Exception as exc:
            error = exc
        _agree(error, what)
        with _whole_experts(model, what):
            return tp_replica._on_rank0(
                tp_replica._key("save"), what, lambda: _as_one_process(model, call), root
            )
    finally:
        put_back(root)
