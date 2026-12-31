# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Generation under expert parallel: where the memory allows it, every rank holds all experts and generates alone."""

from __future__ import annotations

import contextlib

import torch

from . import ep_export, tp_replica
from . import ep_native as epn
from . import tp_native as tpn

__all__ = ["whole_experts"]

STATS = {"whole": 0, "split": 0}


def _blocks(model):
    blocks = tpn.moe_blocks_with_experts(model)
    return [b for b in blocks if b.__dict__.get("_unsloth_tp_expert_shard") is not None]


def _splits_more(model):
    """Other weights are split too, or experts are modules of their own: every token goes through the exchange."""
    return (
        tpn.is_tensor_parallel(model)
        or epn._is_fsdp2(model)
        or bool(epn._lists().list_blocks(model))
        or any(
            type(b.__dict__["_unsloth_tp_expert_shard"]) is not tpn._ExpertShard
            for b in _blocks(model)
        )
    )


def _fits(model, items, group, ep):
    """Collective: whether every rank of the group has room for the experts of all."""
    import torch.distributed as dist

    device = tp_replica._device(model)
    need = ep_export._whole_bytes(items, ep)
    ok = need + tp_replica._margin(need) <= tp_replica._free_bytes(device)[0]
    vote = torch.tensor([int(ok)], device = tp_replica._comm_device(group, device))
    dist.all_reduce(vote, op = dist.ReduceOp.MIN, group = group)
    return bool(vote.item())


@contextlib.contextmanager
def whole_experts(model):
    """Collective. Yields True while this rank holds all experts, False where they stay split."""
    blocks = _blocks(model)
    inside = blocks[0].__dict__.get(epn._EP_WHOLE) if blocks else False
    if inside is not None:  # an outer level of the same generation decided
        yield inside
        return
    mesh, swaps = epn._mesh(model), []
    items = [] if mesh is None or _splits_more(model) else ep_export._expert_items(model)
    whole = bool(items) and _fits(model, items, mesh.get_group(), mesh.size())
    STATS["whole" if whole else "split"] += 1
    try:
        if whole:
            group, device = mesh.get_group(), tp_replica._device(model)
            for param, owners in items:
                with torch.no_grad():
                    new = ep_export._whole(
                        param, owners[0][0], group, mesh.size(), device, True, everyone = True
                    )
                for owner, name in owners:
                    swaps.append((owner, name, param))
                    owner._parameters[name] = new
        for block in blocks:
            block.__dict__[epn._EP_WHOLE] = whole
        with epn._whole_expert_counts(model) if whole else contextlib.nullcontext():
            yield whole
    finally:
        for block in blocks:
            block.__dict__.pop(epn._EP_WHOLE, None)
        for owner, name, param in swaps:
            owner._parameters[name] = param
