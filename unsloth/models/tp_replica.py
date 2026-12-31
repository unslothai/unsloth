# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Post-training calls on a tensor parallel model (save, generate, inference): every rank must make them."""

from __future__ import annotations

import datetime
import gc
import os
import sys
import types

import torch
import torch.nn as nn

from . import _store_codec, coalesced_gather
from . import tp_native as tpn

__all__ = [
    "tp_root",
    "gather_replica",
    "release_replica",
    "replica_active",
    "tp_for_inference",
    "tp_for_training",
    "tp_generate",
    "tp_collective",
    "tp_world_save",
    "mark_world_save",
    "tp_world_push",
]

_REPLICA = "_unsloth_tp_replica"
_ROLLOUTS = ("generate", "for_inference")
_SEEN = "_unsloth_tp_rollouts"
_ACTIVE = []  # rank 0 inside a collective save: nested saves write directly
_GENERATE_DEPTH = [0]
_COUNTERS = {}
_MiB = 1 << 20


def _dist():
    import torch.distributed as dist
    return dist if dist.is_available() and dist.is_initialized() else None


def _rank():
    dist = _dist()
    return dist.get_rank() if dist is not None else 0


def tp_root(model):
    for level in tpn._tp_chain(model):
        root = level.__dict__.get("_unsloth_tp_root")
        if root is not None:
            return root
    return model


def replica_active(model):
    return tp_root(model).__dict__.get(_REPLICA) is not None


def _device(root):
    # A host-served input embedding is often the first parameter; its CPU device would break NCCL collectives.
    return tpn._compute_device(root, torch.device("cpu"))


def _gib(n):
    return f"{n / (1 << 30):.2f} GiB" if n >= (1 << 30) // 10 else f"{n / _MiB:.1f} MiB"


def _marked(model, flag):
    return any(level.__dict__.get(flag) is not None for level in tpn._tp_chain(model))


def _fsdp2_units(model):
    try:
        from torch.distributed.fsdp import FSDPModule
    except ImportError:
        try:
            from torch.distributed._composable.fsdp import FSDPModule
        except ImportError:
            return []
    return [m for m in model.modules() if isinstance(m, FSDPModule)]


def _native_level(root):
    """The wrapper level native FSDP2 sharded, or None (torch's own FSDP2, or nothing sharded)."""
    from .fsdp2_native import is_native_fsdp2
    return next((level for level in tpn._tp_chain(root) if is_native_fsdp2(level)), None)


def _whole_over_dp(root, what):
    """Collective: gather what native FSDP2 split over dp. Returns the call that splits it again, or None."""
    level = _native_level(root)
    if level is None:
        return None
    from .fsdp2_native import _unit_gathered_bytes, native_fsdp2_unsharded

    sizes = [_unit_gathered_bytes(unit) for unit in _fsdp2_units(level)]
    device = _device(root)
    room = _room(sum(sizes) + max(sizes, default = 0), _free_bytes(device)[0], device)
    short = _short(room)
    if short is not None:
        need, free = room[short]
        raise RuntimeError(
            f"Unsloth: tensor parallel `{what}` gathers the weights native FSDP2 split over the data parallel GPUs "
            f"first, but rank {short} needs {_gib(need)} for it and has {_gib(free)} free. Free memory, or use DDP "
            "for the data parallel GPUs (UNSLOTH_FSDP2=0, or no fsdp=1 in UNSLOTH_PARALLEL)."
        )
    whole = native_fsdp2_unsharded(level)
    whole.__enter__()
    return lambda: whole.__exit__(None, None, None)


def _refusal(root, what):
    """None when `what` can run on this model, else why not."""
    if _marked(root, "_unsloth_pp"):
        from .pp_native import pipeline_stage_of

        stage = pipeline_stage_of(root)
        if stage is not None and stage._kept is not None:
            from .pp_env import replica_refusal
            refusal = replica_refusal(stage, what)
            if refusal is not None:
                return refusal
        return (
            f"Unsloth: `{what}` is not supported on a pipeline parallel model (each rank holds one stage); save "
            "the adapter (PipelineParallel.save_adapter) and run it on one GPU."
        )
    if _fsdp2_units(root):
        if what in _ROLLOUTS and _native_level(root) is not None:
            return None  # _whole_over_dp makes 1-D shards of them first
        return (
            f"Unsloth: `{what}` is not supported on a tensor parallel x native FSDP2 model yet; save the adapter "
            "(model.save_pretrained or save_tp_adapter, on every rank) and run it on one GPU."
        )
    if what not in ("generate", "for_inference"):
        from .ep_native import is_expert_parallel
        if is_expert_parallel(
            root
        ):  # the experts stay split: ep_native gathers an adapter save itself
            return (
                f"Unsloth: `{what}` is not supported under expert parallel with tensor parallel; save the adapter "
                "(model.save_pretrained on every rank) and run it on one GPU."
            )
    if any(tpn._is_dtensor(p) and p.device_mesh.ndim != 1 for p in root.parameters()):
        return f"Unsloth: `{what}` supports 1-D tensor parallel meshes only."
    return None


def collective_applies(model):
    """FSDP2 saves its own shards, so a whole model that for_inference left in their place is released first."""
    if not _marked(model, tpn._TP_FLAG):
        return False
    split_for_save(model)
    return _refusal(tp_root(model), "save") is None


def split_for_save(model):
    replica = tp_root(model).__dict__.get(_REPLICA)
    if replica is not None and replica.split_over_dp is not None:
        release_replica(model)


def _items(root, select):
    """Sharded parameters a replica replaces, in the same order on every rank."""
    owners, order, seen = {}, [], set()
    for module in root.modules():
        for name, param in module._parameters.items():
            if param is None:
                continue
            owners.setdefault(id(param), []).append((module, name))
            if id(param) not in seen:
                seen.add(id(param))
                order.append(param)
    names = {id(p): n for n, p in root.named_parameters(remove_duplicate = False)}
    out = []
    for param in order:
        name = names.get(id(param), "")
        four_bit = getattr(param, "_unsloth_tp_layout", None) is not None
        if not (tpn._is_dtensor(param) or four_bit):
            continue
        if select != "all" and (four_bit or not (param.requires_grad or "lora_" in name)):
            continue
        out.append((param, owners[id(param)]))
    return out


def _bytes(param):
    if tpn._is_dtensor(param):
        return param.numel() * param.element_size()  # global shape
    tp = param._unsloth_tp_layout[3]
    full_state = getattr(param, "_unsloth_tp_quant_state", None)
    absmax = (full_state or param.quant_state).absmax
    extra = absmax.numel() * absmax.element_size() * (1 if full_state is not None else tp)
    return param.data.numel() * param.data.element_size() * tp + extra


def _workspace(items):
    """Peak transient gather bytes: pieces, concatenation and reorder of the largest tensor."""
    return 3 * max((_bytes(p) for p, _ in items), default = 0)


def _merge_workspace(items):
    """Peak GPU bytes to merge one CPU-staged 4-bit projection (save.py _merge_lora)."""
    peak = 0
    for p, _ in items:
        # Expert stacks are gathered (in _workspace), never merged as a Linear4bit projection.
        if not tpn._is_dtensor(p) and p._unsloth_tp_layout[0] != tpn.EXPERT_STACK:
            numel = p.data.numel() * p.data.element_size() * 2 * p._unsloth_tp_layout[3]
            peak = max(peak, _bytes(p) + numel * (2 + 4 + 4))
    return max(_workspace(items), peak)


def _free_bytes(device):
    if device.type in ("cuda", "xpu"):
        backend = getattr(torch, device.type)
        gc.collect()
        backend.empty_cache()
        free, _ = backend.mem_get_info(device)
        return free, "free on its GPU"
    return _host_free(), "of available host RAM"


def _host_free():
    try:
        import psutil
        return psutil.virtual_memory().available
    except Exception:
        pages = os.sysconf("SC_AVPHYS_PAGES") if hasattr(os, "sysconf") else 0
        return pages * os.sysconf("SC_PAGE_SIZE") if pages else 1 << 62


def _margin(need):
    return max(512 * _MiB, need // 10)


def _comm_device(group, device):
    dist = _dist()
    backend = str(dist.get_backend(group)) if dist is not None else "gloo"
    if "nccl" in backend or "xccl" in backend or "hccl" in backend:
        return device
    return torch.device("cpu")


def _gather_cat(local, dim, group, tp):
    import torch.distributed as dist

    local = local.contiguous()
    pieces = [torch.empty_like(local) for _ in range(tp)]
    dist.all_gather(pieces, local, group = group)
    return torch.cat(pieces, dim = dim)


def _full_params4bit(weight, base, group, device, keep):
    """Concatenates the shards' packed codes back in the 1-GPU order, bitwise the 1-GPU codes."""
    import bitsandbytes as bnb

    style, parts, rank, tp = weight._unsloth_tp_layout
    if style == tpn.EXPERT_STACK:
        return _full_expert_params4bit(weight, base, group, device, keep, tp)
    state = weight.quant_state
    blocksize = state.blocksize
    out_local, in_local = state.shape
    codes = weight.data.reshape(-1).view(torch.uint8).view(out_local, in_local // 2)
    kv = style == tpn.KV_REPLICATED
    col = style == tpn.COLWISE or kv
    dim = 0 if col else 1
    codes = _gather_cat(codes, dim, group, tp)
    full_state = getattr(weight, "_unsloth_tp_quant_state", None)
    absmax = None
    if full_state is None:  # no 1-GPU state kept: gather the shards' float32 absmax
        absmax = _gather_cat(
            state.absmax.float().view(out_local, in_local // blocksize), dim, group, tp
        )
    head_rows = getattr(weight, "_unsloth_tp_head_rows", None)
    if head_rows is not None:  # a head held by several ranks: any copy
        rows = torch.cat(head_rows).to(codes.device)

        def whole(t):
            return t.new_empty((sum(parts),) + tuple(t.shape[1:])).index_copy_(0, rows, t)

        codes = whole(codes)
        absmax = None if absmax is None else whole(absmax)
        tp = 1
    elif kv:
        # Replicated key / value heads: tp / num_key_value_heads consecutive ranks hold the same head's rows.
        step = tp // (sum(parts) // out_local)
        codes = torch.cat(codes.split(out_local)[::step])
        absmax = None if absmax is None else torch.cat(absmax.split(out_local)[::step])
        tp = 1
    if not keep:
        return None
    if col:
        codes = tpn._unpermute(codes, 0, parts, tp)
        absmax = None if absmax is None else tpn._unpermute(absmax, 0, parts, tp)
        shape = (sum(parts), in_local)
    else:
        shape = (out_local, in_local * tp)
    storage = weight.data.dtype
    packed = codes.contiguous().view(storage).reshape(-1, 1).to(device)
    if full_state is not None:
        full_state = tpn.quant_state_copy(full_state, device)
    else:
        full_state = bnb.functional.QuantState(
            absmax = absmax.contiguous().to(device),
            shape = torch.Size(shape),
            code = state.code.to(device),
            blocksize = blocksize,
            quant_type = state.quant_type,
            dtype = state.dtype,
        )
    full = bnb.nn.Params4bit(
        packed,
        requires_grad = False,
        quant_state = full_state,
        blocksize = blocksize,
        compress_statistics = full_state.nested,
        quant_type = state.quant_type,
        quant_storage = storage,
        module = base,
        bnb_quantized = True,
    )
    if device.type == "cpu" and weight.device.type != "cpu":
        # CPU-staged export replica: save.py _merge_lora dequantizes it on its original GPU.
        full._unsloth_tp_stage_device = weight.device
    return full


def _full_expert_params4bit(weight, base, group, device, keep, tp):
    """Packed bytes and float32 absmax of every rank's experts, in expert order."""
    import bitsandbytes as bnb

    state = weight.quant_state
    codes = _gather_cat(weight.data.reshape(-1), 0, group, tp)
    absmax = _gather_cat(state.absmax.float().reshape(-1), 0, group, tp)
    if not keep:
        return None
    shape = torch.Size((state.shape[0] * tp,) + tuple(state.shape[1:]))
    full = torch.Tensor._make_subclass(type(weight), codes.to(device).unsqueeze(-1), False)
    for attr, value in weight.__dict__.items():
        if attr != "_unsloth_tp_layout":
            full.__dict__[attr] = value
    full.quant_state = bnb.functional.QuantState(
        absmax = absmax.to(device),
        shape = shape,
        code = state.code.to(device),
        blocksize = state.blocksize,
        quant_type = state.quant_type,
        dtype = state.dtype,
    )
    full.module = base
    full._original_shape = shape
    return full


class _Replica:
    def __init__(self, select, device):
        self.select = select
        self.device = device
        self.persistent = False  # for_inference: kept until for_training / a gradient forward
        self.swaps = []  # (module, name, sharded parameter)
        self.attrs = []  # (module __dict__, key, previous value or _MISSING)
        self.hooks = []
        self.streamed = None
        self.split_over_dp = None  # native FSDP2: what splits the shards over dp again
        self.rollout = False  # generates for an RL trainer
        self.held = None  # bytes of `whole` where the sharded parameters do not tell them
        self.size = None  # (rows, tokens) of the largest batch it generated
        self.whole = {}  # id: (sharded parameter, the whole one)
        self.frozen = []  # those a later rollout may take as they are

    def set(self, obj, key, value):
        d = obj.__dict__
        self.attrs.append((d, key, d.get(key, tpn._MISSING)))
        if value is tpn._MISSING:
            d.pop(key, None)
        else:
            d[key] = value


def _room(need, free, device):
    """Every rank's (need, free) in bytes, in rank order; all ranks must call it."""
    dist = _dist()
    mine = torch.tensor(
        [int(need), int(free)], dtype = torch.int64, device = _comm_device(None, device)
    )
    if dist is None:
        return [(need, free)]
    rows = [torch.empty_like(mine) for _ in range(dist.get_world_size())]
    dist.all_gather(rows, mine)
    return [(int(r[0].item()), int(r[1].item())) for r in rows]


def _short(room):
    return next(
        (r for r, (need, free) in enumerate(room) if need and need + _margin(need) > free), None
    )


class _Rollouts:
    """What the rollouts of an RL trainer leave for the next one."""

    def __init__(self):
        self.whole, self.prints = {}, None
        self.last = self.trained = self.steps = None

    def __reduce__(self):  # a copy of the model gathers its own
        return _Rollouts, ()


def drop_kept(model):
    """Local: frees what the last rollout left."""
    return tp_root(model).__dict__.pop(_SEEN, None) is not None


@torch.no_grad()
def _prints(params, device):
    """A checksum of each shard: writes through .data, load_state_dict and foreach kernels raise no version of it."""
    sums = []
    for param in params:
        state = getattr(param, "quant_state", None)
        for t in (getattr(param, "_local_tensor", param), getattr(state, "absmax", None)):
            if t is None:
                continue
            t = t.data.contiguous().reshape(-1).view(torch.uint8)
            if t.numel() % 8 == 0 and t.storage_offset() % 8 == 0:
                t = t.view(torch.int64)
            sums.append(t.sum(dtype = torch.int64).to(device))
    return torch.stack(sums).tolist() if sums else []


def _larger(a, b):
    return b if a is None else a if b is None else tuple(map(max, a, b))


def _keeps_whole(replica, growth):
    """Whether this rank can hold the gathered weights while it trains: the peak so far, for a batch `growth` larger."""
    from ._utils import usable_cuda_bytes

    device = replica.device
    if (
        replica.streamed is not None
        or replica.split_over_dp is not None
        or device.type != "cuda"
        or not replica.frozen
    ):
        return False
    total = torch.cuda.mem_get_info(device)[1]
    room = usable_cuda_bytes(device) + torch.cuda.memory_allocated(device)
    held = replica.held
    if held is None:
        held = sum(_bytes(param) for param, _ in replica.whole.values())
    peak = growth * torch.cuda.max_memory_allocated(device)
    return room - peak >= held + max(2 << 30, total // 10)


def _keep(root, replica):
    seen = root.__dict__.setdefault(_SEEN, _Rollouts())
    steps = getattr(sys.modules.get("unsloth.kernels.utils"), "_OPTIMIZER_STEPS", None)
    if steps is None or steps != seen.steps:
        seen.trained = _larger(seen.trained, seen.last)
    seen.last, seen.steps = replica.size, steps
    if seen.trained is None or replica.size is None:
        return False
    growth = 1.0
    for now, before in zip(replica.size, seen.trained):
        growth *= max(1.0, now / max(before, 1))
    if not _keeps_whole(replica, growth):
        return False
    seen.whole = replica.whole
    if seen.prints is None:
        seen.prints = _prints(replica.frozen, replica.device)
    return True


def _kept_weights(root, items, frozen, lora, streamed, device):
    """Collective over all ranks, as _plan is: what the last rollout left if it still holds on each, else nothing."""
    dist, seen = _dist(), root.__dict__.get(_SEEN)
    if dist is None:
        return {}
    kept, prints = ({}, None) if seen is None else (seen.whole, seen.prints)
    if seen is not None:
        seen.whole, seen.prints = {}, None

    def holds(param):
        old, new = kept.get(id(param), (None, None))
        return old is param and new.device == device

    same = streamed is None and bool(frozen) and all(holds(param) for param in frozen)
    if same:
        # The rest is gathered beside them: a rank without room for it must not find out alone.
        ids = {id(param) for param in frozen}
        others = [item for item in items if id(item[0]) not in ids]
        rest = sum(_bytes(param) for param, _ in others)
        need = rest + min(2 * rest, coalesced_gather._bucket_bytes())
        need += _workspace([item for item in others if id(item[0]) not in lora])
        need += _margin(need)
        # Emptying the cache takes time: only where what is free without it does not do.
        fits = device.type == "cuda" and need <= torch.cuda.mem_get_info(device)[0]
        same = (fits or need <= _free_bytes(device)[0]) and prints == _prints(frozen, device)
    vote = torch.tensor([int(same)], device = _comm_device(None, device))
    dist.all_reduce(vote, op = dist.ReduceOp.MIN)
    if not vote.item():
        return {}
    seen.prints = prints
    return {key: new for key, (_, new) in kept.items()}


def _refill(new, full):
    """Fills the whole weight of the last rollout: decode graphs hold its address."""
    if (
        new is None
        or new.is_inference()
        or (new.shape, new.dtype, new.device) != (full.shape, full.dtype, full.device)
    ):
        return None
    new.copy_(full)  # not through .data: the cast of a LoRA weight is cached by its version
    return new


def _plan(
    root,
    select,
    keep,
    what,
    allow_cpu,
    generation_lora = (),
    streamed = None,
):
    """Collective: every rank agrees that the gather fits, or all raise."""
    items = _items(root, select)
    kept = sum(_bytes(p) for p, _ in items if streamed is None or p not in streamed) if keep else 0
    if streamed is not None:
        kept += streamed.slot_bytes()
    workspace = _workspace(items)
    device = _device(root)
    free, where = _free_bytes(device)
    if select == "adapters" or generation_lora:
        # A coalesced gather holds every adapter whole at once, even on ranks that keep nothing.
        sharded = (
            sum(_bytes(p) for p in generation_lora)
            if generation_lora
            else sum(_bytes(p) for p, _ in items if tpn._is_dtensor(p))
        )
        need = (kept if keep else sharded) + min(2 * sharded, coalesced_gather._bucket_bytes())
        if _short(_room(need + workspace, free, device)) is None:
            return items, device, True
    room = _room(kept + workspace, free, device)
    short = _short(room)
    if short is None:
        return items, device, False
    if allow_cpu and device.type != "cpu":
        staging = _room(_merge_workspace(items), free, device)
        cpu_room = _room(kept, _host_free(), device)
        if _short(staging) is None and _short(cpu_room) is None:
            if keep:
                print(
                    f"Unsloth: tensor parallel `{what}`: the whole model ({_gib(kept)}) does not fit "
                    f"{device} ({_gib(free)} free); gathering it to the CPU instead."
                )
            return items, torch.device("cpu"), False
        where = f"{where}, {_gib(cpu_room[short][1])} of available host RAM"
    need_s, free_s = room[short]
    detail = (
        f"{_gib(need_s)} on its device for it ({_gib(need_s - workspace)} for the replica it keeps, "
        f"{_gib(workspace)} of gather workspace)"
    )
    raise RuntimeError(
        f"Unsloth: tensor parallel `{what}` gathers a whole single-GPU replica of the model, but rank {short} "
        f"needs {detail} (+ {_gib(_margin(need_s))} headroom) and has {_gib(free_s)} {where}. "
        "Free memory (e.g. del trainer; gc.collect(); torch.cuda.empty_cache()), or save the adapter with "
        "model.save_pretrained(...) and run this on one GPU."
    )


def gather_replica(
    model,
    select = "all",
    keep = True,
    what = "generate",
    allow_cpu = False,
):
    """Collective: every rank must call it, also with keep = False; release_replica undoes it."""
    root = tp_root(model)
    current = root.__dict__.get(_REPLICA)
    if current is not None and (current.select == "all" or current.select == select):
        return current
    if current is not None:
        release_replica(root)
    refusal = _refusal(root, what)
    if refusal is not None:
        raise RuntimeError(refusal)
    mesh = tpn._tp_meshes(root)[0]
    if mesh is None:
        raise RuntimeError("Unsloth: this tensor parallel model has no tp mesh.")
    group, tp = mesh.get_group(), mesh.size()
    replica = _Replica(select, None)
    if select == "all":
        from . import tp_streamed_replica
        from .layout_offload import bring_back

        if keep and what in _ROLLOUTS:
            replica.streamed = tp_streamed_replica.start(root, group)
        if replica.streamed is None:
            bring_back(root, group, what)
    try:
        if what in _ROLLOUTS:
            replica.split_over_dp = _whole_over_dp(root, what)
        return _gather(root, replica, group, tp, keep, what, allow_cpu)
    except BaseException:
        # No room for the replica: the shards return, and offload_layers takes its layers off the GPU again.
        root.__dict__[_REPLICA] = replica
        release_replica(root)
        raise


def _gather(root, replica, group, tp, keep, what, allow_cpu):
    select, streamed = replica.select, replica.streamed
    generation_lora = []
    if select == "all" and not allow_cpu and what in _ROLLOUTS:
        generation_lora = [
            p for name, p in root.named_parameters() if "lora_" in name and tpn._is_dtensor(p)
        ]
    kept = {}
    lora = {id(param) for param in generation_lora}
    if keep and select == "all" and not allow_cpu and what in _ROLLOUTS:
        items, device, coalesce = _items(root, select), _device(root), bool(generation_lora)
        # A frozen adapter is written between rollouts too (a reference that follows the policy).
        replica.frozen = [p for p, _ in items if not p.requires_grad and id(p) not in lora]
        kept = _kept_weights(root, items, replica.frozen, lora, streamed, device)
    elif select == "all":
        drop_kept(root)  # an export needs the room
    if not kept:
        items, device, coalesce = _plan(
            root, select, keep, what, allow_cpu, generation_lora, streamed
        )
    reused = {id(param) for param in replica.frozen} if kept else ()
    layouts = tpn._param_layouts(root)
    replica.device = device
    with torch.no_grad():
        pre = {}
        if coalesce:
            sharded = generation_lora or [param for param, _ in items if tpn._is_dtensor(param)]
            fulls = tpn._full_many((p, p, layouts.get(id(p))) for p in sharded)
            pre = {id(p): full for p, full in zip(sharded, fulls)}
            del fulls
        for param, owners in items:
            module = owners[0][0]
            if id(param) in reused:
                new = kept[id(param)]
                if not tpn._is_dtensor(param) and "quant_state" in module.__dict__:
                    replica.set(module, "quant_state", new.quant_state)
            elif streamed is not None and param in streamed:
                new = streamed.gather(param, layouts.get(id(param)), device)
            elif tpn._is_dtensor(param):
                full = pre.pop(id(param), None)
                if full is None:
                    full = tpn._full(param, param, layouts.get(id(param)))
                if not keep:
                    del full
                    continue
                full = full.detach().to(device)
                new = _refill(kept.get(id(param)), full)
                if new is None:
                    new = nn.Parameter(full, requires_grad = param.requires_grad)
                for owner, name in owners:
                    tpn._tag_fp8_gathered(owner, name, new)
            else:
                new = _full_params4bit(param, module, group, device, keep)
                if not keep:
                    continue
                if "quant_state" in module.__dict__:
                    replica.set(module, "quant_state", new.quant_state)
            replica.whole[id(param)] = (param, new)
            for owner, name in owners:
                if name == "weight_packed":
                    # Mxfp4PackedLinear caches a quant state over its codes: the replica's must not outlive it.
                    replica.set(owner, "_unsloth_packed_state", tpn._MISSING)
                replica.swaps.append((owner, name, param))
                owner._parameters[name] = new
    if not keep:
        return None
    if select == "all":
        _switch_to_one_gpu(root, replica)
    root.__dict__[_REPLICA] = replica
    if streamed is not None:
        streamed.attach(replica)
    return replica


def _switch_to_one_gpu(root, replica):
    plan = root.__dict__.get("_unsloth_tp_plan")
    for region in plan.regions if plan is not None else ():
        module = region.module
        replica.set(module, "_unsloth_tp_gathered", True)  # the region hooks pass through
        owners = [module] + [o for o, *_ in getattr(region, "child_params", ())]
        owners += [o for o, _ in getattr(region, "local_attrs", ())]
        for owner in {id(o): o for o in owners}.values():
            saved = owner.__dict__.get("_unsloth_tp_saved_attrs")
            if saved is not None:
                for key, value in saved.items():
                    replica.set(owner, key, value)
        for key in ("_unsloth_tp_heads", "_unsloth_tp_kv_heads"):
            if key in module.__dict__:
                replica.set(module, key, tpn._MISSING)
        for proj in region.projs:
            p = proj.module
            if "_unsloth_tp_prior_forward" in p.__dict__:
                replica.set(p, "forward", p.__dict__["_unsloth_tp_prior_forward"])
            if "_unsloth_tp_local" in p.__dict__:
                replica.set(p, "_unsloth_tp_local", tpn._MISSING)
    left = {id(b) for b in plan.moe_expert_parallel} if plan is not None else ()
    for block in plan.moe_blocks if plan is not None else ():
        if id(block) in left:
            continue  # expert parallel keeps routing to every rank's experts
        replica.set(block, "_unsloth_tp_gathered", True)  # replicated MoE: no tp average
        shard = block.__dict__.get("_unsloth_tp_expert_shard")
        for module, key, value in shard.full_attrs if shard is not None else ():
            replica.set(module, key, value)
    for level in tpn._tp_chain(root):
        forward = level.__dict__.get("forward")
        original = getattr(forward, "__wrapped__", None)
        if getattr(forward, "__name__", "") != "forward_without_cache" or original is None:
            continue
        bound_class = getattr(original, "__func__", None) is getattr(type(level), "forward", None)
        same = getattr(original, "__self__", None) is level
        replica.set(level, "forward", tpn._MISSING if bound_class and same else original)
    # Before FSDP2's own hook, which must find the parameters split over dp again.
    for module in {id(m): m for m in (root, _native_level(root)) if m is not None}.values():
        replica.hooks.append(
            module.register_forward_pre_hook(_release_before_training, prepend = True)
        )


def _release_before_training(module, args):
    # A grad-recording forward (also in eval mode) must run on the optimizer's shards, never the replica.
    if torch.is_grad_enabled() and not torch.is_inference_mode_enabled():
        release_replica(module)


def release_replica(model):
    """Local, no collective. True when a replica was in."""
    root = tp_root(model)
    replica = root.__dict__.pop(_REPLICA, None)
    if replica is None:
        _put_back(root)
        return False
    if replica.streamed is not None:
        replica.streamed.detach()
    for owner, name, param in reversed(replica.swaps):
        owner._parameters[name] = param
    for d, key, value in reversed(replica.attrs):
        if value is tpn._MISSING:
            d.pop(key, None)
        else:
            d[key] = value
    for hook in replica.hooks:
        hook.remove()
    keeps = replica.rollout and _keep(root, replica)
    replica.whole = {}
    replica.swaps.clear()
    replica.attrs.clear()
    if replica.streamed is not None:
        replica.streamed.stop()
    if replica.split_over_dp is not None:
        replica.split_over_dp()
    if keeps:
        _put_back(root)
        return True
    gc.collect()
    for name in ("cuda", "xpu"):
        backend = getattr(torch, name, None)
        if backend is not None and backend.is_available():
            backend.empty_cache()
            break
    _put_back(root)
    return True


def _put_back(root):
    """Puts offload_layers back on the shards, also on a rank that kept no replica."""
    if "_unsloth_offload_layers_back" in root.__dict__:
        from .layout_offload import put_back
        put_back(root)


def tp_for_inference(model):
    if _marked(model, tpn._TP_FLAG):
        replica = gather_replica(model, "all", keep = True, what = "for_inference")
        if (
            _GENERATE_DEPTH[0] == 0
        ):  # the user's call (generate's own for_inference does not keep it)
            replica.persistent = True
    elif _marked(model, "_unsloth_pp"):
        raise RuntimeError(_refusal(model, "for_inference"))


def tp_for_training(model):
    if _marked(model, tpn._TP_FLAG):
        release_replica(model)


def sync_generation_rng(model):
    """Sampled tokens must agree across tp ranks."""
    dist = _dist()
    root = tp_root(model)
    mesh = tpn._tp_meshes(root)[0]
    if dist is None or mesh is None or mesh.size() == 1:
        return
    group = mesh.get_group()
    src = dist.get_global_rank(group, 0)
    device = _device(root)
    comm = _comm_device(group, device)
    cpu = torch.get_rng_state().to(comm)
    dist.broadcast(cpu, src = src, group = group)
    torch.set_rng_state(cpu.cpu())
    if device.type in ("cuda", "xpu"):
        backend = getattr(torch, device.type)
        state = backend.get_rng_state(device).to(comm)
        dist.broadcast(state, src = src, group = group)
        backend.set_rng_state(state.cpu(), device)


def tp_generate(level, prior, args, kwargs):
    from . import _decode_graphs

    transient = False
    if _GENERATE_DEPTH[0] == 0:
        transient = not replica_active(level)
        gather_replica(level, "all", keep = True, what = "generate")
        sync_generation_rng(level)
    if prior is not None:
        fn = prior
    elif hasattr(type(level), "generate"):
        fn = types.MethodType(type(level).generate, level)
    else:  # a forwarding wrapper (PEFT LoraModel): its __getattr__ resolves the level below
        fn = type(level).__getattr__(level, "generate")
    _GENERATE_DEPTH[0] += 1
    try:
        out = fn(*args, **kwargs)
        replica = tp_root(level).__dict__.get(_REPLICA)
        if _GENERATE_DEPTH[0] == 1 and replica is not None and _decode_graphs.rl_generating():
            replica.rollout = True
            rows = getattr(out, "sequences", out)
            if isinstance(rows, torch.Tensor):
                replica.size = _larger(replica.size, tuple(rows.shape[:2]))
        return out
    finally:
        _GENERATE_DEPTH[0] -= 1
        replica = tp_root(level).__dict__.get(_REPLICA)
        if transient and replica is not None and not replica.persistent:
            release_replica(level)


def _timeout():
    try:
        return datetime.timedelta(
            seconds = float(os.environ.get("UNSLOTH_TP_SAVE_TIMEOUT", 7 * 86400))
        )
    except ValueError:
        return datetime.timedelta(days = 7)


def _key(namespace):
    _COUNTERS[namespace] = _COUNTERS.get(namespace, 0) + 1
    return f"unsloth_tp_{namespace}_{_COUNTERS[namespace]}"


def _store():
    dist = _dist()
    try:
        return dist.distributed_c10d._get_default_store()
    except Exception:
        return None


def _handshake_done(dist, store):
    """Call after each rank's last store access; rank 0 then outlives the readers."""
    from .fsdp2_save import _handshake_done as done
    done(dist, store)


def _publish(key, payload):
    store = _store()
    if store is None:
        _dist().barrier()
        return
    try:
        store.set(key, _store_codec.encode(tuple(payload)))
    finally:
        _handshake_done(_dist(), store)


def _wait(key):
    store = _store()
    if store is None:
        _dist().barrier()
        return ("ok", None)
    try:
        store.wait([key], _timeout())
        raw = store.get(key)
    finally:
        _handshake_done(_dist(), store)
    try:
        payload = _store_codec.decode(raw)
    except ValueError:
        payload = None
    if not isinstance(payload, tuple) or len(payload) < 2 or payload[0] not in ("ok", "error"):
        return ("error", "rank 0 left an unreadable result in the store")
    return payload


def _keep_tree(root):
    """A writer that unloads, merges or bakes in place must leave rank 0 the module tree the other ranks have."""
    if not isinstance(root, nn.Module):
        return []
    from .qat_expert_stacks import _HOOKS

    kept = []
    for module in root.modules():
        merged = getattr(module, "merged_adapters", None)
        hooks = module.__dict__.get(_HOOKS)
        kept.append(
            (
                module,
                list(module._modules.items()),
                list(module._parameters.items()),
                list(merged) if isinstance(merged, list) else None,
                dict(hooks) if hooks else None,
            )
        )
    return kept


def _restore_tree(kept):
    from .qat_expert_stacks import _HOOKS
    for module, children, params, merged, hooks in kept:
        if hooks is not None:
            module.__dict__.setdefault(_HOOKS, {}).update(hooks)
        if list(module._modules.items()) != children:
            module._modules.clear()
            module._modules.update(children)
        current = list(module._parameters.items())
        if len(current) != len(params) or any(
            k != k0 or v is not v0 for (k, v), (k0, v0) in zip(current, params)
        ):
            module._parameters.clear()
            module._parameters.update(params)
        if merged is not None and getattr(module, "merged_adapters", None) is not None:
            module.merged_adapters[:] = merged


def _on_rank0(
    key,
    what,
    call,
    model = None,
):
    if _rank() == 0:
        _ACTIVE.append(what)
        payload = ("error", "rank 0 did not finish")
        kept = _keep_tree(model)
        from .qat_expert_stacks import bake_out_of_place

        # A torchao export bakes MoE QAT stacks: into copies, since a replicated stack is rank 0's live weight.
        bake_scope = bake_out_of_place()
        bake_scope.__enter__()
        try:
            result = call()
            payload = ("ok", result)
            return result
        except BaseException as exc:
            payload = ("error", f"{type(exc).__name__}: {exc}")
            raise
        finally:
            bake_scope.__exit__(None, None, None)
            _restore_tree(kept)
            _ACTIVE.pop()
            _publish(key, payload)
    status, value = _wait(key)[:2]
    if status != "ok":
        raise RuntimeError(f"Unsloth: `{what}` failed on rank 0: {value}")
    return value


def tp_collective(
    model,
    what,
    call,
    select = "all",
):
    """Every rank must call it; only rank 0 runs `call`, the others wait and return its result."""
    if _ACTIVE or _dist() is None:
        return call()
    root = tp_root(model)
    refusal = _refusal(root, what)
    if refusal is not None:
        raise RuntimeError(refusal)
    key = _key("save")
    writer = _rank() == 0
    current = root.__dict__.get(_REPLICA)
    gathered = False
    if current is None or (current.select != "all" and select == "all"):
        if _rank() == 0 and select == "all":
            print(
                f"Unsloth: tensor parallel `{what}`: gathering the whole model to rank 0, which saves."
            )
        gather_replica(root, select, keep = writer, what = what, allow_cpu = select == "all")
        gathered = writer
    try:
        return _on_rank0(key, what, call, root)
    finally:
        if gathered:
            release_replica(root)
        elif root.__dict__.get(_REPLICA) is None:
            _put_back(root)


def mark_world_save(obj):
    d = getattr(obj, "__dict__", None)
    if not isinstance(d, dict) or d.get("_unsloth_tp_world_save"):
        return obj
    d["_unsloth_tp_world_save"] = True
    save = getattr(obj, "save_pretrained", None)
    if callable(save) and getattr(save, "__name__", "") != "unsloth_tokenizer_save_pretrained":
        from ..save import _TokenizerBoundMethod
        if "save_pretrained" in d:
            d["_unsloth_tp_inner_save"] = d["save_pretrained"]
        # A picklable bound wrapper, not a closure: spawn-based DataLoader workers pickle the processor.
        d["save_pretrained"] = _TokenizerBoundMethod(
            unsloth_tp_world_save_pretrained, obj, "save_pretrained"
        )
    nested = d.get("tokenizer")
    if nested is not None and nested is not obj:
        mark_world_save(nested)
    return obj


def unsloth_tp_world_save_pretrained(
    obj,
    save_directory,
    *args,
    push_to_hub = False,
    **kwargs,
):
    save = obj.__dict__.get("_unsloth_tp_inner_save") or type(obj).save_pretrained.__get__(obj)
    what = f"{type(obj).__name__}.save_pretrained"
    result = tp_world_save(what, lambda path: save(path, *args, **kwargs), save_directory)
    if push_to_hub:
        repo_id = kwargs.pop(
            "repo_id", os.path.basename(os.path.normpath(os.fspath(save_directory)))
        )
        push = {
            k: kwargs[k] for k in ("commit_message", "token", "private", "revision") if k in kwargs
        }
        tp_world_push(f"{type(obj).__name__}.push_to_hub", lambda: obj.push_to_hub(repo_id, **push))
    return result


def _relocated(value, private, target):
    if isinstance(value, (tuple, list)):
        return type(value)(_relocated(v, private, target) for v in value)
    if isinstance(value, (str, os.PathLike)):
        path = os.fspath(value)
        if os.path.abspath(path).startswith(private):
            moved = os.path.join(target, os.path.relpath(os.path.abspath(path), private))
            return type(value)(moved) if not isinstance(value, str) else moved
    return value


def tp_world_save(what, write, directory):
    """Each rank writes a private copy and os.replace's every file in; no rank waits, so nothing can desync."""
    dist = _dist()
    try:
        target = os.fspath(directory)
    except TypeError:
        target = None
    if _ACTIVE or dist is None or dist.get_world_size() == 1 or not target:
        return write(directory)
    import shutil
    import tempfile

    absolute = os.path.abspath(target)
    os.makedirs(absolute, exist_ok = True)
    # Staged inside the destination: os.replace from a sibling of a mounted output dir would raise EXDEV.
    private = tempfile.mkdtemp(prefix = f".unsloth_tp_rank{_rank()}_", dir = absolute)
    try:
        result = write(private)
        for root, _, files in os.walk(private):
            rel = os.path.relpath(root, private)
            destination = absolute if rel == "." else os.path.join(absolute, rel)
            os.makedirs(destination, exist_ok = True)
            for name in files:
                os.replace(os.path.join(root, name), os.path.join(destination, name))
    finally:
        shutil.rmtree(private, ignore_errors = True)
    return _relocated(result, private, target)


def tp_world_push(what, call):
    """No rendezvous, so an upload rank 0 makes alone desyncs nothing."""
    dist = _dist()
    if _ACTIVE or dist is None or dist.get_world_size() == 1:
        return call()
    if _rank() != 0:
        return None
    _ACTIVE.append(what)
    try:
        return call()
    finally:
        _ACTIVE.pop()
