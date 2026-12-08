# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""DTensor.full_tensor() for many small tensors with one all_gather per (process group, device) bucket.

Many sharded LoRA tensors gathered one by one cost one collective each (hundreds per weight sync). Here
the local shards of every eligible tensor are packed as bytes into one flat buffer per bucket, gathered
with a single all_gather_into_tensor, and each whole tensor is rebuilt from the per-rank slices. The
result is bitwise equal to full_tensor(): only bytes move. Uneven Shard(d) splits (torch.chunk sizes)
are padded to the chunk size on the wire and trimmed on rebuild.

Eligible: a DTensor whose placements are Replicate except at most one plain Shard(d). Everything else
(Partial, _StridedShard, two sharded mesh dims) takes the per-tensor full_tensor() path. Eligibility only
reads metadata every rank shares, so all ranks issue the same collectives in the same order.
UNSLOTH_COALESCED_GATHER=0 turns the coalescing off; UNSLOTH_COALESCED_GATHER_BUCKET_MB caps one bucket
(default 256 MiB of gathered bytes)."""

__all__ = ["coalesced_full_tensors"]

import os

import torch

_ALIGN = 16  # bytes: every segment starts aligned, so a byte slice views back as any dtype


def _enabled():
    return os.environ.get("UNSLOTH_COALESCED_GATHER", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _bucket_bytes():
    try:
        mb = float(os.environ.get("UNSLOTH_COALESCED_GATHER_BUCKET_MB", "256"))
    except ValueError:
        mb = 256.0
    return max(int(mb * (1 << 20)), 1)


def _plan(t):
    """(group, world, coordinate, shard dim or None) for an eligible DTensor, else None."""
    from torch.distributed.tensor import Replicate, Shard

    mesh = t.device_mesh
    shard = None
    for i, placement in enumerate(t.placements):
        if type(placement) is Replicate:
            continue
        # type() is: _StridedShard subclasses Shard and interleaves differently.
        if type(placement) is not Shard or shard is not None:
            return None
        shard = (i, placement.dim)
    if shard is None:
        return None, 1, 0, None
    mesh_dim, dim = shard
    if t.dim() == 0:
        return None
    dim = dim % t.dim()
    group = mesh.get_group(mesh_dim) if mesh.ndim > 1 else mesh.get_group()
    return group, mesh.size(mesh_dim), mesh.get_local_rank(mesh_dim), dim


def _chunk(n, world):
    return -(-n // world) if n else 0


def coalesced_full_tensors(tensors, fallback = None):
    """[t.full_tensor() if DTensor else t for t in tensors], with the gathers coalesced. Collective:
    every rank of every involved mesh must call it with the same list (shapes, dtypes, placements).
    fallback(t) replaces t.full_tensor() for a tensor that is not coalesced."""
    tensors = list(tensors)
    try:
        from torch.distributed.tensor import DTensor
    except Exception:
        return tensors
    out = [None] * len(tensors)
    slow = []
    buckets = {}  # (group, device) -> list of open buckets
    limit = _bucket_bytes()
    enabled = _enabled()
    for i, t in enumerate(tensors):
        if not isinstance(t, DTensor):
            out[i] = t
            continue
        plan = _plan(t) if enabled else None
        if plan is None:
            slow.append(i)
            continue
        group, world, coord, dim = plan
        if dim is None:  # fully replicated: every rank already holds the whole tensor
            out[i] = t.to_local()
            continue
        shape = list(t.shape)
        chunk = _chunk(shape[dim], world)
        padded = shape[:dim] + [chunk] + shape[dim + 1 :]
        nbytes = t.element_size()
        for s in padded:
            nbytes *= s
        seg = -(-nbytes // _ALIGN) * _ALIGN
        device = t.to_local().device
        key = (id(group), device)
        open_ = buckets.setdefault(key, [])
        if not open_ or (open_[-1]["row"] + seg) * world > limit and open_[-1]["items"]:
            open_.append(
                {
                    "group": group,
                    "world": world,
                    "coord": coord,
                    "device": device,
                    "row": 0,
                    "items": [],
                }
            )
        bucket = open_[-1]
        bucket["items"].append((i, t, dim, padded, bucket["row"], nbytes))
        bucket["row"] += seg
    import torch.distributed as dist

    with torch.no_grad():
        for open_ in buckets.values():
            for bucket in open_:
                _gather_bucket(dist, bucket, out)
        for i in slow:
            out[i] = tensors[i].full_tensor() if fallback is None else fallback(tensors[i])
    return out


def _gather_bucket(dist, bucket, out):
    world, coord, device, row = bucket["world"], bucket["coord"], bucket["device"], bucket["row"]
    send = torch.empty(row, dtype = torch.uint8, device = device)
    for i, t, dim, padded, offset, nbytes in bucket["items"]:
        local = t.to_local()
        n = t.shape[dim]
        chunk = padded[dim]
        size = max(0, min(chunk, n - coord * chunk))
        if local.shape[dim] != size or local.dtype != t.dtype:
            raise RuntimeError(
                f"Unsloth: a DTensor shard has shape {tuple(local.shape)} on mesh coordinate {coord}, "
                f"expected {size} rows of {tuple(t.shape)} along dim {dim}. Set UNSLOTH_COALESCED_GATHER=0."
            )
        if size:
            view = send[offset : offset + nbytes].view(t.dtype).view(padded)
            view.narrow(dim, 0, size).copy_(local)
    recv = torch.empty(world * row, dtype = torch.uint8, device = device)
    dist.all_gather_into_tensor(recv, send, group = bucket["group"])
    recv = recv.view(world, row)
    for i, t, dim, padded, offset, nbytes in bucket["items"]:
        n = t.shape[dim]
        chunk = padded[dim]
        pieces = []
        for r in range(world):
            size = max(0, min(chunk, n - r * chunk))
            if size:
                pieces.append(
                    recv[r, offset : offset + nbytes]
                    .view(t.dtype)
                    .view(padded)
                    .narrow(dim, 0, size)
                )
        out[i] = (
            torch.cat(pieces, dim = dim)
            if pieces
            else torch.empty(t.shape, dtype = t.dtype, device = device)
        )
