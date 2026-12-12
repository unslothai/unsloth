# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Merged vLLM weight sync for AsyncGRPOTrainer / AsyncDistillationTrainer on an FSDP2-sharded model.

TRL's `_streaming_iter` calls `full_tensor()` on every parameter on every rank, in the dtype the parameter is
trained in, and only then lets rank 0's transfer client cast it to the manifest dtype and drop what the server
keeps itself. This walk is the same stream, but:

* each shard is cast to the manifest dtype before it is gathered (fp32 masters sent as bf16 / fp16 move half
  the bytes; a row concatenation commutes with an elementwise cast, so the values are bit identical);
* a plain `Shard(0)` weight on a 1-D mesh over all ranks is gathered to rank 0 alone, the only rank that sends
  it, instead of all-gathered into a full copy every other rank throws away;
* weights the server preserves across updates (`--sleep-preserve-parameter-names`) are not gathered at all,
  since the client drops them unread.

It is only installed over a TRL walk, sync loop and client it recognises, so any change there keeps TRL's own.
`UNSLOTH_ASYNC_SHARDED_SYNC=0` keeps TRL's walk.
"""

import hashlib
import inspect
import io
import os
import textwrap
import tokenize

import torch

__all__ = ["install_sharded_stream"]


def _digest(fn):
    """Hash of a function's tokens, without comments or layout, so a reworded comment does not count."""
    try:
        return _digest_source(inspect.getsource(fn))
    except Exception:
        return None


def _digest_source(source):
    skip = {
        tokenize.COMMENT,
        tokenize.NL,
        tokenize.NEWLINE,
        tokenize.INDENT,
        tokenize.DEDENT,
        tokenize.STRING,
    }
    # Python 3.12 splits an f-string into tokens, older ones keep it one STRING: leave literals out.
    start = getattr(tokenize, "FSTRING_START", None)
    end = getattr(tokenize, "FSTRING_END", None)
    kept, depth = [], 0
    for t in tokenize.generate_tokens(io.StringIO(textwrap.dedent(source)).readline):
        if start is not None and t.type == start:
            depth += 1
        elif end is not None and t.type == end:
            depth -= 1
        elif depth == 0 and t.type not in skip:
            kept.append(t.string)
    return hashlib.sha256(" ".join(kept).encode()).hexdigest()[:16]


# TRL's own walk (1.19; 1.20 and later, which moves an offloaded shard to the device before gathering), the
# sync loop that drives it on every rank, and the transfer clients that consume it on rank 0.
_KNOWN_WALKS = frozenset(("b21d64571d7850c0", "7bc40c4c546f078e"))
_KNOWN_SYNCS = frozenset(("c31c309579f94c1f",))
_KNOWN_SENDS = frozenset(("67e4415ffd546890", "d190b0e31e10c9f0"))


def _recognised(trainer):
    cls = type(trainer)
    walk = getattr(cls, "_streaming_iter", None)
    sync = getattr(cls, "_sync_weight_merged", None)
    module = inspect.getmodule(walk) if walk is not None else None
    client = getattr(module, "WeightTransferClient", None)
    needed = (
        "_iter_vllm_named_params",
        "_merge_lora",
        "is_peft_model",
        "implicit_replication",
        "DTensor",
    )
    if (
        module is None
        or client is None
        or not all(hasattr(module, name) for name in needed)
        or _digest(walk) not in _KNOWN_WALKS
        or _digest(sync) not in _KNOWN_SYNCS
        or _digest(getattr(client, "send_weights", None)) not in _KNOWN_SENDS
    ):
        return None
    return module


def install_sharded_stream(trainer):
    """Replaces the trainer's `_streaming_iter` with the sharded walk; False keeps TRL's."""
    if os.environ.get("UNSLOTH_ASYNC_SHARDED_SYNC", "1") == "0":
        return False
    if getattr(trainer, "_lora_sync", False) or "_streaming_iter" in vars(trainer):
        return False
    module = _recognised(trainer)
    if module is None:
        return False
    trainer._streaming_iter = lambda: _stream(trainer, module)
    trainer._unsloth_sharded_sync = True
    return True


def _world():
    import torch.distributed as dist
    if not dist.is_available() or not dist.is_initialized():
        return None, 0, 1
    return dist, dist.get_rank(), dist.get_world_size()


def _plan(trainer, module, count, device):
    """Per entry (manifest dtype or None, sent), the same on every rank: rank 0's client holds the manifest."""
    cached = getattr(trainer, "_unsloth_sharded_sync_plan", None)
    if cached is not None and len(cached) == count:
        return cached
    dist, rank, world = _world()
    payload = None
    if rank == 0:
        transfer = getattr(trainer, "weight_transfer", None)
        info = getattr(transfer, "_weight_update_info", None)
        names = info.get("dtype_names") if isinstance(info, dict) else None
        sent = getattr(transfer, "_sent", None)
        if sent is None and isinstance(names, list):
            sent = [True] * len(names)
        # Only TRL's own client casts each entry to the manifest dtype and drops unsent ones before reading them.
        if (
            type(transfer) is module.WeightTransferClient
            and "send_weights" not in vars(transfer)
            and isinstance(names, list)
            and len(names) == count
            and len(sent) == count
        ):
            payload = (list(names), [bool(s) for s in sent])
    if world > 1:
        box = [payload]
        backend = dist.get_backend()
        dist.broadcast_object_list(
            box, src = 0, device = device if backend == "nccl" else torch.device("cpu")
        )
        payload = box[0]
    if payload is None:
        plan = [(None, True)] * count
    else:
        plan = []
        for name, sent in zip(*payload):
            dtype = getattr(torch, name, None)
            plan.append((dtype if isinstance(dtype, torch.dtype) else None, sent))
    trainer._unsloth_sharded_sync_plan = plan
    return plan


def _gather_to_sender(param, dtype, dist, rank, world):
    """Rows of a `Shard(0)` DTensor gathered on rank 0 (None elsewhere); False when the layout is not that."""
    from torch.distributed.tensor import Shard

    mesh = param.device_mesh
    placements = param.placements
    if (
        dist is None
        or world < 2
        or mesh.ndim != 1
        or mesh.size() != world
        or len(placements) != 1
        or type(placements[0]) is not Shard
        or placements[0].dim != 0
        or param.dim() == 0
        or param.size(0) == 0
    ):
        return False
    group = mesh.get_group()
    if dist.get_global_rank(group, 0) != 0:
        return False
    total = param.size(0)
    rows = -(-total // world)
    local = param.to_local().detach()
    if dtype is not None:
        local = local.to(dtype)
    if local.size(0) != rows:
        # torch.chunk layout: the last ranks hold fewer (or no) rows; pad so every rank sends `rows`.
        padded = local.new_zeros((rows, *param.shape[1:]))
        padded[: local.size(0)].copy_(local)
        local = padded
    local = local.contiguous()
    if rank == 0:
        out = local.new_empty((rows * world, *param.shape[1:]))
        dist.gather(local, gather_list = list(out.chunk(world)), dst = 0, group = group)
        return out[:total]
    dist.gather(local, gather_list = None, dst = 0, group = group)
    return None


def _cast_commutes(param):
    from torch.distributed.tensor import Replicate, Shard
    return all(isinstance(p, (Shard, Replicate)) for p in param.placements)


def _stream(trainer, module):
    device = trainer.accelerator.device
    model = trainer.accelerator.unwrap_model(trainer.model)
    lora_layers = {}
    if module.is_peft_model(model):
        lora_layers = {
            layer.get_param()
            if isinstance(layer, module.ParamWrapper)
            else layer.get_base_layer().weight: layer
            for layer in model.modules()
            if isinstance(layer, module.LoraLayer)
        }
    params = list(module._iter_vllm_named_params(model))
    if any(isinstance(p, module.DTensor) for _, p in params):
        plan = _plan(trainer, module, len(params), device)
    else:
        # FSDP1 / ZeRO-3: nothing here gathers, so no rank needs the manifest either.
        plan = [(None, True)] * len(params)
    dist, rank, world = _world()
    for (name, param), (dtype, sent) in zip(params, plan):
        if not sent:
            # The client drops this entry before reading it, so no rank gathers it.
            yield name, None
            continue
        # Nothing here is differentiated; NCCL gathers into chunk views, which autograd refuses to write.
        with torch.no_grad():
            if param in lora_layers:
                with module.implicit_replication():
                    param = module._merge_lora(lora_layers[param], param)
            if param.is_cpu:
                param = param.to(device)
            if isinstance(param, module.DTensor):
                narrow = (
                    dtype is not None
                    and param.is_floating_point()
                    and dtype.is_floating_point
                    and dtype.itemsize < param.dtype.itemsize
                    and _cast_commutes(param)
                )
                full = _gather_to_sender(param, dtype if narrow else None, dist, rank, world)
                if full is False:
                    full = (param.to(dtype) if narrow else param).full_tensor()
            else:
                full = param.detach()
            if full is not None and full.device != device:
                full = full.to(device)
        yield name, full
