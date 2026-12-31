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
    """(parameter, [(module, name)]) of this rank's expert shards, in the same order on every rank."""
    found = {}
    for module in model.modules():
        for name, param in module._parameters.items():
            if param is not None and getattr(param, epn._EP, None) is not None:
                found.setdefault(id(param), (param, []))[1].append((module, name))
    return list(found.values())


def export_problem(model, what):
    """Why this export cannot run here, or None. The same answer on every rank."""
    why = None
    if tpn.is_tensor_parallel(model):
        why = "with tensor parallel the attention and MLP weights are split too"
    elif epn._is_fsdp2(model):
        why = "with FSDP2 the other weights are split too"
    elif epn._lists().list_blocks(model):
        why = "this model keeps one module per expert, and a rank holds only its own ones"
    if why is None:
        return None
    return f"Unsloth: {what} is not supported under expert parallel here: {why}. " + (
        _ONE_PROCESS.format(what = what)
    )


def _whole_bytes(items, ep):
    sizes = [param.numel() * param.element_size() * ep for param, _ in items]
    return sum(sizes) + 2 * max(sizes, default = 0)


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


def _hide_layout(model):
    """What marks the model as split: exports refuse on it, and a copy of the model that an export merges could
    neither copy the process groups nor save itself (these methods save the model they were made for)."""
    hidden = []
    for level in epn._levels(model):
        for key, prior in (level.__dict__.get(epn._EP_PRIOR) or {}).items():
            hidden.append((level, key, level.__dict__.pop(key)))
            if prior is not None:
                level.__dict__[key] = prior
    for owner in (*epn._levels(model), *model.modules()):
        for key in (epn._EP, epn._EP_REP, "_unsloth_tp_expert_shard"):
            if key in owner.__dict__:
                hidden.append((owner, key, owner.__dict__.pop(key)))
    return hidden


@contextlib.contextmanager
def _whole_experts(model, what):
    """Rank 0 holds every expert inside; the shards come back after. The other ranks only send theirs."""
    import torch.distributed as dist

    mesh = epn._mesh(model)
    group, ep, keep = mesh.get_group(), mesh.size(), dist.get_rank() == 0
    items, swaps = _expert_items(model), []
    device = _pick_device(model, items, ep, keep)
    if device is None:
        raise RuntimeError(
            f"Unsloth: {what} under expert parallel puts all experts together in the first process, and they fit "
            f"neither its GPU nor its host RAM. " + _ONE_PROCESS.format(what = what)
        )
    try:
        if 0 in dist.get_process_group_ranks(group):  # other replicas hold the same experts
            with torch.no_grad():
                for param, owners in items:
                    new = _whole(param, owners[0][0], group, ep, device, keep)
                    if not keep:
                        continue
                    for owner, name in owners:
                        swaps.append((owner, name, param))
                        owner._parameters[name] = new
        with epn._whole_expert_counts(model) if keep else contextlib.nullcontext():
            hidden = _hide_layout(model) if keep else []
            try:
                yield
            finally:
                for owner, key, value in hidden:
                    owner.__dict__[key] = value
    finally:
        for owner, name, param in swaps:
            owner._parameters[name] = param


def ep_collective(model, what, call):
    """Every rank must call it; only rank 0 runs `call`, the others wait and return its result."""
    if tp_replica._ACTIVE:
        return call()
    problem = export_problem(model, what)
    if problem is not None:
        raise NotImplementedError(problem)
    from ._decode_promote import whole_layers_for_export
    from .layout_offload import bring_back, put_back

    whole_layers_for_export(model)
    root = next(iter(epn._levels(model)), model)
    if tp_replica._rank() == 0:
        print(
            f"Unsloth: {what}: gathering the experts of all processes to the first one, which saves."
        )
    bring_back(root, epn._mesh(model).get_group(), what)
    try:
        with _whole_experts(model, what):
            epn._SAVING.append(True)
            try:
                return tp_replica._on_rank0(tp_replica._key("save"), what, call, root)
            finally:
                epn._SAVING.pop()
    finally:
        put_back(root)
