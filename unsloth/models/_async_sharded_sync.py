# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""TRL's vLLM weight-sync walk for FSDP2 shards, sending the same values with fewer bytes gathered."""

import hashlib
import inspect
import io
import itertools
import os
import textwrap
import tokenize

import torch

__all__ = ["install_sharded_stream"]


def _digest(fn):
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
    # 3.12+ splits f-strings into tokens; drop their contents so digests match older Pythons.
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


# Known digests: TRL's walk (1.19; 1.20 also moves offloaded shards to device), its sync loop, and send_weights.
_KNOWN_WALKS = frozenset(("b21d64571d7850c0", "7bc40c4c546f078e"))
# TRL 1.21's walks (AsyncGRPO, AsyncDistillation) also send checkpoint names and layout.
_REVERTING_WALKS = frozenset(("f56e1d2abece869e", "98ba1ad7d173f491"))
# transformers' conversions that only move values, so casting before them changes nothing.
_LAYOUT_OPS = frozenset(
    (
        "_IdentityOp",
        "Chunk",
        "Split",
        "Concatenate",
        "Interleave",
        "MergeModulelist",
        "SplitModulelist",
        "Transpose",
        "PermuteForRope",
    )
)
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
        or _digest(walk) not in _KNOWN_WALKS | _REVERTING_WALKS
        or _digest(sync) not in _KNOWN_SYNCS
        or _digest(getattr(client, "send_weights", None)) not in _KNOWN_SENDS
    ):
        return None, None
    if _digest(walk) not in _REVERTING_WALKS:
        return module, None
    revert = _reverter(module)
    return (None, None) if revert is None else (module, revert)


def _reverter(module):
    """TRL 1.21's own (base model, name, tensor) -> [(checkpoint name, tensor)]."""
    revert = getattr(module, "_revert_weight_conversion", None)
    if callable(revert):
        return lambda base, name, tensor: list(revert(base, name, tensor))
    revert = getattr(module, "revert_weight_conversion", None)
    if callable(revert):
        return lambda base, name, tensor: list(revert(base, {name: tensor}).items())
    return None


def _reverts_only_layout(base):
    try:
        from transformers.core_model_loading import revert_weight_conversion  # noqa: F401
    except ImportError:
        return True  # transformers < 5 converts nothing
    try:
        conversions = getattr(base, "_weight_conversions", None)
        if conversions is None:
            from transformers.conversion_mapping import get_model_conversion_mapping
            conversions = get_model_conversion_mapping(base, add_legacy = False)
        return all(
            type(op).__name__ in _LAYOUT_OPS
            for conversion in conversions or ()
            for op in getattr(conversion.reverse_transform(), "operations", None) or ()
        )
    except Exception:
        return False


def install_sharded_stream(trainer):
    if os.environ.get("UNSLOTH_ASYNC_SHARDED_SYNC", "1") == "0":
        return False
    if getattr(trainer, "_lora_sync", False) or "_streaming_iter" in vars(trainer):
        return False
    module, revert = _recognised(trainer)
    if module is None:
        if getattr(getattr(trainer, "accelerator", None), "is_main_process", True):
            print(
                f"Unsloth: {type(trainer).__name__}'s weight sync is not one Unsloth knows, so TRL's own runs: the "
                "same weights reach vLLM, but every GPU gathers all of them at each sync.",
                flush = True,
            )
        return False
    trainer._streaming_iter = lambda: _stream(trainer, module, revert)
    trainer._unsloth_sharded_sync = True
    return True


def _world():
    import torch.distributed as dist
    if not dist.is_available() or not dist.is_initialized():
        return None, 0, 1
    return dist, dist.get_rank(), dist.get_world_size()


def _plan(trainer, module, count, device):
    """Per entry (manifest dtype or None, sent), identical on every rank since only rank 0 holds the manifest."""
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
        # Only TRL's client is known to cast to the manifest dtype and drop unsent entries unread.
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


def _revert_plan(trainer, revert, base, params):
    """Manifest entries per parameter (read on meta, as TRL builds its manifest), and whether casts commute."""
    cached = getattr(trainer, "_unsloth_sharded_sync_revert", None)
    if cached is None or len(cached[0]) != len(params):
        counts = [
            len(revert(base, name, torch.empty(p.shape, dtype = p.dtype, device = "meta")))
            for name, p in params
        ]
        cached = trainer._unsloth_sharded_sync_revert = counts, _reverts_only_layout(base)
    return cached


def _gather_to_sender(param, dtype, dist, rank, world):
    """Gathers a plain `Shard(0)` DTensor's rows to rank 0 (None elsewhere); False if it doesn't qualify."""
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
        # torch.chunk leaves the last ranks short; pad so every rank sends `rows`.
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


def _stream(
    trainer,
    module,
    revert = None,
):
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
    base, counts, layout_only = None, [1] * len(params), True
    if revert is not None:
        base = model.get_base_model() if module.is_peft_model(model) else model
        counts, layout_only = _revert_plan(trainer, revert, base, params)
    if any(isinstance(p, module.DTensor) for _, p in params):
        plan = _plan(trainer, module, sum(counts), device)
    else:
        plan = [(None, True)] * sum(counts)
    dist, rank, world = _world()
    plan = iter(plan)
    for (name, param), count in zip(params, counts):
        entries = list(itertools.islice(plan, count))
        # One parameter can be several manifest entries: gather it once, narrowed only if all agree.
        dtype = entries[0][0] if len({entry[0] for entry in entries}) == 1 else None
        if not layout_only:
            dtype = None
        if not any(sent for _, sent in entries):
            for _ in entries:
                yield name, None
            continue
        # NCCL gathers into chunk views, which autograd refuses to write, hence no_grad.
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
        if revert is None or full is None:
            for _ in entries:
                yield name, full
        else:
            yield from revert(base, name, full)
