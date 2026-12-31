# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Generation under expert parallel: where the memory allows it, every rank holds all experts and generates alone."""

from __future__ import annotations

import contextlib

import torch

from . import ep_export, tp_replica
from . import ep_native as epn
from . import tp_native as tpn
from ..out_of_memory import is_out_of_memory

__all__ = ["generate"]

STATS = {"whole": 0, "split": 0}
_SHORT = (
    "_unsloth_ep_no_room"  # on the first block of every rank, once all experts ran out of memory
)
_OK, _NO_ROOM, _FAILED = range(3)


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


def _fits(model, items, ep, args, kwargs):
    """Whether this rank has room for all experts and this call's KV cache; the margin covers its decode graphs."""
    from . import _decode_promote as promote
    from .layout_offload import _swapper

    device = tp_replica._device(model)
    if getattr(_swapper(model), "indices", None) or any(
        p.device.type != device.type for p, _ in items
    ):
        return False  # offload_layers: swapped layers hold empty stacks
    need, ids = ep_export._whole_bytes(items, ep), promote._input_ids(args, kwargs)
    if ids is not None:
        rows, prompt = promote._rows(model, kwargs, ids.shape[0]), ids.shape[-1]
        new = promote._max_new_tokens(model, kwargs, prompt) or 0
        need += promote._kv_bytes(model, rows, prompt + max(0, new))
    return need + tp_replica._margin(need) <= tp_replica._free_bytes(device)[0]


def _worst(*codes):
    """Collective over the world, as synced_gpus is: replicas that chose differently would wait for each other."""
    import torch.distributed as dist

    flags = torch.tensor(codes, dtype = torch.int32, device = tpn._flag_device())
    dist.all_reduce(flags, op = dist.ReduceOp.MAX)
    return flags.tolist()


def _settle(error, redo = True):
    """Collective: _OK, or _NO_ROOM where every rank can start again, else raises on every rank."""
    code = _OK if error is None else _NO_ROOM if is_out_of_memory(error) else _FAILED
    code, once = _worst(code, not redo)
    if code == _OK or (code == _NO_ROOM and not once):
        return code
    if error is not None:
        raise error
    raise RuntimeError(
        "Unsloth: generate under expert parallel failed on another process; its error says why."
    )


@contextlib.contextmanager
def _marked(blocks, whole):
    try:
        for block in blocks:
            block.__dict__[epn._EP_WHOLE] = whole
        yield
    finally:
        for block in blocks:
            block.__dict__.pop(epn._EP_WHOLE, None)


def _call(prior, args, kwargs, whole):
    if whole:  # no rank waits for another
        return prior(*args, **{k: v for k, v in kwargs.items() if k != "synced_gpus"})
    return prior(*args, **{"synced_gpus": True, **kwargs})


def _storage(tensor):
    try:
        return tensor.untyped_storage().data_ptr()
    except Exception:  # a wrapper subclass has none of its own
        return 0


def _reads(
    value,
    storages,
    depth = 3,
):
    if isinstance(value, torch.Tensor):
        return _storage(value) in storages
    if not depth or not isinstance(value, (dict, list, tuple)):
        return False
    values = value.values() if isinstance(value, dict) else value
    return any(_reads(v, storages, depth - 1) for v in values)


def _put_back(model, blocks, swaps, device):
    from ._decode_graphs import release

    storages = {_storage(owner._parameters[name]) for owner, name, _ in swaps} - {0}
    for owner, name, param in swaps:
        owner._parameters[name] = param
    # Fused kernels cache tables over their stacks, and decode graphs read them by address.
    for module in (m for block in blocks for m in block.modules()):
        for key, value in list(module.__dict__.items()):
            if key not in ("_parameters", "_buffers", "_modules") and _reads(value, storages):
                del module.__dict__[key]
    release(model)
    if device.type in ("cuda", "xpu"):
        getattr(torch, device.type).empty_cache()


def _alone(model, blocks, prior, args, kwargs):
    """(whether every rank generated on all experts, the output); the shards are back in any case."""
    from . import _decode_promote as promote

    items = ep_export._expert_items(model)
    try:
        room = _fits(model, items, epn._mesh(model).size(), args, kwargs)
    except Exception:
        room = False
    if _worst(not room)[0]:
        return False, None
    mesh, device = epn._mesh(model), tp_replica._device(model)
    rng, swaps, out = promote._rng_state(device), [], None
    try:
        with torch.inference_mode(False), torch.no_grad():
            error = ep_export._swap_in(
                items, mesh.get_group(), mesh.size(), device, True, swaps, everyone = True
            )
        code = _settle(error)
        if code == _OK:
            try:
                with _marked(blocks, True), epn._whole_expert_counts(model):
                    out = _call(prior, args, kwargs, True)
            except Exception as exc:
                error = exc
            code = _settle(error, promote._replayable(kwargs))
        out = out if code == _OK else None
        error = None  # its traceback keeps the failed call's memory
    finally:
        _put_back(model, blocks, swaps, device)
    if code == _OK:
        return True, out
    blocks[0].__dict__[_SHORT] = True
    promote._set_rng_state(rng)
    if tp_replica._rank() == 0:
        print(
            "Unsloth: a GPU ran out of memory while each held all experts: this generate runs again with the experts "
            "split, and later ones stay split."
        )
    return False, None


def generate(model, prior, args, kwargs):
    """Collective: every rank runs `prior` alone on all experts, or all run it together on the split ones."""
    blocks = _blocks(model)
    outer = blocks[0].__dict__.get(epn._EP_WHOLE) if blocks else False
    if outer is not None:  # an outer level of the same generation decided
        return _call(prior, args, kwargs, outer)
    if (
        epn._mesh(model) is not None
        and _SHORT not in blocks[0].__dict__
        and not _splits_more(model)
    ):
        done, out = _alone(model, blocks, prior, args, kwargs)
        if done:
            STATS["whole"] += 1
            return out
    STATS["split"] += 1
    with _marked(blocks, False):
        return _call(prior, args, kwargs, False)
