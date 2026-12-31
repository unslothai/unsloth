# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import contextlib
import types

import torch

from . import ep_export, tp_replica
from . import ep_native as epn
from . import tp_native as tpn
from ..out_of_memory import is_out_of_memory

__all__ = ["generate"]

STATS = {"whole": 0, "split": 0, "kept": 0}
_SHORT = "_unsloth_ep_no_room"
_KEPT = "_unsloth_ep_kept_experts"  # what a rollout gathered, for the next one
_OWN = ("_parameters", "_buffers", "_modules", _KEPT, tp_replica._SEEN)
_OK, _NO_ROOM, _FAILED = range(3)


def _blocks(model):
    blocks = tpn.moe_blocks_with_experts(model)
    return [b for b in blocks if b.__dict__.get("_unsloth_tp_expert_shard") is not None]


def _splits_more(model):
    return (
        tpn.is_tensor_parallel(model)
        or epn._is_fsdp2(model)
        or bool(epn._lists().list_blocks(model))
        or any(
            type(b.__dict__["_unsloth_tp_expert_shard"]) is not tpn._ExpertShard
            for b in _blocks(model)
        )
    )


def _fits(model, items, need, args, kwargs):
    from . import _decode_promote as promote
    from .layout_offload import _swapper

    device = tp_replica._device(model)
    if getattr(_swapper(model), "indices", None) or any(
        p.device.type != device.type for p, _ in items
    ):
        return False  # offload_layers: swapped layers hold empty stacks
    ids = promote._input_ids(args, kwargs)
    if ids is not None:
        rows, prompt = promote._rows(model, kwargs, ids.shape[0]), ids.shape[-1]
        new = promote._max_new_tokens(model, kwargs, prompt) or 0
        need += promote._kv_bytes(model, rows, prompt + max(0, new))
    need += tp_replica._margin(need)
    # Emptying the cache takes time: only where what is free without it does not do.
    if device.type == "cuda" and need <= torch.cuda.mem_get_info(device)[0]:
        return True
    return need <= tp_replica._free_bytes(device)[0]


def _refreshed(model, items):
    """Those gathered again for every rollout: trained, or an adapter, which is written between rollouts also when frozen."""
    lora = {id(param) for name, param in model.named_parameters() if "lora_" in name}
    return [param for param, _ in items if param.requires_grad or id(param) in lora]


class _Kept:
    """The whole experts of the last rollout, with the tables that kernels built over them."""

    def __init__(self, swaps, prints, tables):
        self.whole = {id(param): (param, owner._parameters[name]) for owner, name, param in swaps}
        self.prints, self.tables = prints, tables

    def holds(self, items, fresh, device):
        """The frozen experts are the ones it gathered, and the others have a place to go."""
        ids = {id(param) for param in fresh}
        for param, _ in items:
            old, new = self.whole.get(id(param), (None, None))
            if old is not param or new.device != device or new.is_inference():
                return False
            if param.requires_grad != new.requires_grad:
                return False
            if id(param) in ids and getattr(param, epn._EP)[0] == "4bit":
                return False
        frozen = [param for param, _ in items if id(param) not in ids]
        return len(items) == len(self.whole) and self.prints == tp_replica._prints(frozen, device)


def drop_kept(model, forget = False):
    from ._decode_graphs import release
    if forget:  # also the sizes training was seen to have room for
        for block in _blocks(model):
            block.__dict__.pop(tp_replica._SEEN, None)
    if [block for block in _blocks(model) if block.__dict__.pop(_KEPT, None) is not None]:
        release(model)  # its graphs read the tables that go with them


def _fresh_buffers(fresh, ep):
    """One send and one receive buffer for every expert weight that is gathered again (LoRA)."""
    if not fresh:
        return None
    n = sum(-(-ep_export._local_bytes(param) // 16) * 16 for param in fresh)
    device = fresh[0].device
    return tuple(torch.empty(size, dtype = torch.uint8, device = device) for size in (n, n * ep))


def _refill(fresh, kept, buffers, group, ep):
    """Collective: the weights of the moment, in one exchange. In place, since decode graphs hold addresses."""
    import torch.distributed as dist

    if buffers is None:
        return None
    (send, receive), at, places, error = buffers, 0, [], None
    try:
        for param in fresh:
            n = ep_export._local_bytes(param)
            send[at : at + n].view(param.dtype).view(param.shape).copy_(param.detach())
            places.append((param, at, n))
            at += -(-n // 16) * 16
    except Exception as exc:
        error = exc  # the others are on their way into the exchange
    gather_into = getattr(dist, "all_gather_single", None) or dist.all_gather_into_tensor
    gather_into(receive, send, group = group)
    if error is not None:
        return error
    try:
        rows = receive.view(ep, -1)
        for param, at, n in places:
            parts = [row[at : at + n].view(param.dtype).view(param.shape) for row in rows]
            # A plain copy_ counts as a write: casts and norms cached over the old values are made again.
            kept.whole[id(param)][1].copy_(epn._join_shards(parts, getattr(param, epn._EP)))
    except Exception as exc:
        error = exc
    return error


def _keeps(first, items, fresh, swaps, out, device):
    """A checksum of the frozen experts, or None where this rank cannot hold the whole ones while it trains."""
    from . import _decode_graphs

    rows = getattr(out, "sequences", out)
    if not _decode_graphs.rl_generating() or not isinstance(rows, torch.Tensor):
        return None
    ids, news = {id(param) for param in fresh}, {}
    for owner, name, param in swaps:
        news[id(param)] = owner._parameters[name]
    rollout = types.SimpleNamespace(
        streamed = None,
        split_over_dp = None,
        device = device,
        size = tuple(rows.shape[:2]),
        frozen = [param for param, _ in items if id(param) not in ids],
        whole = news,
        held = sum(ep_export._local_bytes(new) for new in news.values()),
    )
    if len(news) != len(items) or not tp_replica._keep(first, rollout):
        return None
    seen = first.__dict__[tp_replica._SEEN]
    seen.whole = {}
    return seen.prints


def _worst(*codes):
    # Over the world, as synced_gpus is: replicas that chose differently would wait for each other.
    import torch.distributed as dist

    flags = torch.tensor(codes, dtype = torch.int32, device = tpn._flag_device())
    dist.all_reduce(flags, op = dist.ReduceOp.MAX)
    return flags.tolist()


def _settle(error, redo = True):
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
    if whole:
        return prior(*args, **{k: v for k, v in kwargs.items() if k != "synced_gpus"})
    return prior(*args, **{"synced_gpus": True, **kwargs})


def _storage(tensor):
    try:
        return tensor.untyped_storage().data_ptr()
    except Exception:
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


def _tables(blocks, storages):
    for module in (m for block in blocks for m in block.modules()):
        for key, value in list(module.__dict__.items()):
            if key not in _OWN and _reads(value, storages):
                yield module, key, value


def _put_back(model, blocks, swaps, device, displaced, prints):
    from ._decode_graphs import release

    storages = {_storage(owner._parameters[name]) for owner, name, _ in swaps} - {0}
    # Fused kernels cache tables over their stacks, and decode graphs read them by address.
    tables = list(_tables(blocks, storages))
    kept = None if prints is None else _Kept(swaps, prints, tables)
    for owner, name, param in swaps:
        owner._parameters[name] = param
    for module, key, _ in tables:
        del module.__dict__[key]
    for module, key, value in displaced:
        module.__dict__.setdefault(key, value)
    if kept is not None:
        blocks[0].__dict__[_KEPT] = kept
        return
    release(model)
    if device.type in ("cuda", "xpu"):
        getattr(torch, device.type).empty_cache()


def _swap_kept(items, kept, swaps, displaced):
    for module, key, value in kept.tables:
        if key in module.__dict__:
            displaced.append((module, key, module.__dict__[key]))
        module.__dict__[key] = value
    for param, owners in items:
        for owner, name in owners:
            swaps.append((owner, name, param))
            owner._parameters[name] = kept.whole[id(param)][1]


def _reuses(model, items, fresh, kept, ep, args, kwargs):
    """The buffers to renew the kept experts with, or False where this rank cannot use them again."""
    try:
        if kept is None or not kept.holds(items, fresh, tp_replica._device(model)):
            return False
        need = (ep + 1) * sum(ep_export._local_bytes(param) + 16 for param in fresh)
        return _fits(model, items, need, args, kwargs) and _fresh_buffers(fresh, ep)
    except Exception:
        return False


def _short_of(model, items, ep, args, kwargs):
    try:
        return not _fits(model, items, ep_export._whole_bytes(items, ep), args, kwargs)
    except Exception:
        return True


def _alone(model, blocks, prior, args, kwargs):
    from . import _decode_promote as promote
    from ._decode_graphs import release

    items, mesh = ep_export._expert_items(model), epn._mesh(model)
    ep, device = mesh.size(), tp_replica._device(model)
    kept = blocks[0].__dict__.pop(_KEPT, None)
    fresh = _refreshed(model, items)
    buffers = _reuses(model, items, fresh, kept, ep, args, kwargs)
    again = buffers is not False
    short = not again and _short_of(model, items, ep, args, kwargs)
    # Every rank takes part in both votes, also one that kept nothing or offloads layers.
    lost, mixed, short = _worst(not again, again, short)
    if lost:
        seen = blocks[0].__dict__.get(tp_replica._SEEN)
        if seen is not None:
            seen.prints = None
        if kept is not None:
            kept = buffers = None
            release(model)  # its graphs read the tables that go with it
        if mixed:
            short = _worst(_short_of(model, items, ep, args, kwargs))[0]
        if short:
            return False, None
    rng, swaps, displaced, out, prints = promote._rng_state(device), [], [], None, None
    try:
        with torch.inference_mode(False), torch.no_grad():
            if kept is None:
                error = ep_export._swap_in(
                    items, mesh.get_group(), ep, device, True, swaps, everyone = True
                )
            else:
                error = _refill(fresh, kept, buffers, mesh.get_group(), ep)
                buffers = None
                _swap_kept(items, kept, swaps, displaced)
                STATS["kept"] += 1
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
        if code == _OK:
            with contextlib.suppress(
                Exception
            ):  # the other ranks have voted and go on: keep nothing
                prints = _keeps(blocks[0], items, fresh, swaps, out, device)
    finally:
        _put_back(model, blocks, swaps, device, displaced, prints)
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
    blocks = _blocks(model)
    outer = blocks[0].__dict__.get(epn._EP_WHOLE) if blocks else False
    if outer is not None:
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
