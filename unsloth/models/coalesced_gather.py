# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""DTensor.full_tensor() for many tensors with one byte all_gather per (process group, device) bucket, bitwise
equal to the per-tensor path. Only DTensors that are Replicate except at most one plain Shard(d) are coalesced
(decided from metadata every rank shares, so ranks issue the same collectives); others use full_tensor().
UNSLOTH_COALESCED_GATHER=0 disables it; UNSLOTH_COALESCED_GATHER_BUCKET_MB caps a bucket's send + recv bytes (default 32)."""

__all__ = ["coalesced_full_tensors"]

import os

import torch

_ALIGN = 16  # segment start alignment, so a byte slice views back as any dtype


def _enabled():
    return os.environ.get("UNSLOTH_COALESCED_GATHER", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _bucket_bytes():
    try:
        return max(
            int(float(os.environ.get("UNSLOTH_COALESCED_GATHER_BUCKET_MB", "32")) * (1 << 20)), 1
        )
    except (ValueError, OverflowError):
        return 32 << 20


def _plan(t, orders):
    """(group, world, coordinate, shard dim or None), or None if not coalescible."""
    from torch.distributed.tensor import Replicate, Shard

    mesh = t.device_mesh
    if mesh.get_coordinate() is None:  # this rank is outside the mesh
        return None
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
    key = (id(mesh), mesh_dim)
    if key not in orders:
        # all_gather fills rows in process-group rank order; a mesh axis listing ranks in another order
        # would swap shards. Every member of the axis sees the same answer.
        import torch.distributed as dist

        index = list(mesh.get_coordinate())
        index[mesh_dim] = slice(None)
        orders[key] = mesh.mesh[tuple(index)].tolist() == dist.get_process_group_ranks(group)
    if not orders[key]:
        return None
    return group, mesh.size(mesh_dim), mesh.get_local_rank(mesh_dim), dim


def _chunk(n, world):
    return -(-n // world) if n else 0


def coalesced_full_tensors(tensors, fallback = None):
    """[t.full_tensor() if DTensor else t for t in tensors]. Collective: every rank must pass the same list
    (shapes, dtypes, placements). fallback(t) replaces full_tensor() for tensors not coalesced."""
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
    orders = {}
    for i, t in enumerate(tensors):
        if not isinstance(t, DTensor):
            out[i] = t
            continue
        # Autograd needs the differentiable full_tensor(); meta / offloaded shards have no collective on the
        # mesh's device; a tensor subclass or sparse shard keeps its own gather. _local_tensor, not to_local():
        # its view_as fails on some subclasses.
        plan = None
        local = getattr(t, "_local_tensor", None)
        if enabled and not (t.requires_grad and torch.is_grad_enabled()):
            if (
                type(local) is torch.Tensor
                and local.layout == torch.strided
                and not local.is_meta
                and local.device.type == t.device_mesh.device_type
            ):
                plan = _plan(t, orders)
        if plan is None:
            slow.append(i)
            continue
        group, world, coord, dim = plan
        if (
            dim is None
        ):  # replicated; a plain view, as full_tensor() returns (to_local() keeps Parameter)
            out[i] = local.view_as(local)
            continue
        if t.numel() == 0:
            out[i] = torch.empty(t.shape, dtype = t.dtype, device = local.device)
            continue
        shape = list(t.shape)
        chunk = _chunk(shape[dim], world)
        padded = shape[:dim] + [chunk] + shape[dim + 1 :]
        nbytes = t.element_size()
        for s in padded:
            nbytes *= s
        seg = -(-nbytes // _ALIGN) * _ALIGN
        # A bucket holds world + 1 rows (recv + send); a tensor too big for one is gathered alone.
        if seg * (world + 1) > limit:
            slow.append(i)
            continue
        device = local.device
        key = (id(group), device)
        open_ = buckets.setdefault(key, [])
        if not open_ or (open_[-1]["row"] + seg) * (world + 1) > limit:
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
        expected = tuple(padded[:dim] + [size] + padded[dim + 1 :])
        if tuple(local.shape) != expected or local.dtype != t.dtype:
            raise RuntimeError(
                f"Unsloth: a DTensor shard is {tuple(local.shape)} {local.dtype} on mesh coordinate {coord}, "
                f"expected {expected} {t.dtype} of {tuple(t.shape)}. Set UNSLOTH_COALESCED_GATHER=0."
            )
        if size:
            send[offset : offset + nbytes].view(t.dtype).view(padded).narrow(dim, 0, size).copy_(
                local
            )
    recv = torch.empty(world * row, dtype = torch.uint8, device = device)
    dist.all_gather_into_tensor(recv, send, group = bucket["group"])
    del send
    recv = recv.view(world, row)
    for i, t, dim, padded, offset, nbytes in bucket["items"]:
        n = t.shape[dim]
        chunk = padded[dim]
        # Copies into a preallocated result, not torch.cat: autocast would retype cat's inputs.
        full = torch.empty(t.shape, dtype = t.dtype, device = device)
        for r in range(world):
            size = max(0, min(chunk, n - r * chunk))
            if size:
                piece = (
                    recv[r, offset : offset + nbytes]
                    .view(t.dtype)
                    .view(padded)
                    .narrow(dim, 0, size)
                )
                full.narrow(dim, r * chunk, size).copy_(piece)
        out[i] = full
