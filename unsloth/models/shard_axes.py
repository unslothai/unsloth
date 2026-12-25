# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""What part of a weight this rank's optimizer holds: DTensor shards (native FSDP2, tensor parallel) and expert
parallel's slices, which are plain tensors tagged by models/ep_native.py. Read by the optimizers whose update needs
the whole matrix (optimizers/muon.py, adafactor_sharded.py)."""

import torch

__all__ = [
    "ShardAxes",
    "expert_slice",
    "join_missing_grads",
    "may_miss_grad",
    "shard_axes",
    "wire_device",
]

# The mesh expert parallel last cut the experts over, ep innermost (models/ep_native.py sets it).
EXPERT_MESH = None


class ShardAxes:
    """local(t): this rank's part of a tensor laid out like the weight. cuts: [(process group, tensor dim)] the whole
    weight is split over. shape: the whole weight's."""

    __slots__ = ("cuts", "shape", "dtensor")

    def __init__(self, cuts, shape, dtensor):
        self.cuts, self.shape, self.dtensor = cuts, tuple(shape), dtensor

    def local(self, t):
        return t._local_tensor if self.dtensor and hasattr(t, "_local_tensor") else t


def expert_slice(p):
    """(mesh, ep dimension of it, tensor dim, whole shape, padded shape) of an expert parallel slice, else None. The
    order of the experts along the cut does not matter to Muon or Adafactor, and padding rows are zero."""
    tag = p.__dict__.get("_unsloth_ep") if hasattr(p, "__dict__") else None
    if not isinstance(tag, tuple) or len(tag) != 6:
        return None  # a frozen packed stack, or an expert module held whole by its rank
    dim, groups, per, experts, padded, ep = tag
    if ep < 2:
        return None
    mesh = EXPERT_MESH
    if mesh is None:
        raise RuntimeError(
            "Unsloth: this expert slice has no expert parallel mesh; build the optimizer in the process that ran "
            "apply_expert_parallel."
        )
    shape, wide = list(p.shape), list(p.shape)
    shape[dim], wide[dim] = groups * experts * per, groups * padded * per
    return mesh, mesh.ndim - 1, dim, tuple(shape), tuple(wide)


def shard_axes(p):
    """ShardAxes of a weight cut over ranks; None for a weight this rank holds whole."""
    if hasattr(p, "_local_tensor") and hasattr(p, "placements"):
        mesh, cuts = p.device_mesh, []
        for d, placement in enumerate(p.placements):
            if placement.is_replicate() or mesh.size(d) == 1:
                continue
            dim = getattr(placement, "dim", None)
            if dim is None:
                raise RuntimeError(
                    f"Unsloth: a trainable weight is laid out as {placement}, not as shards."
                )
            cuts.append((mesh.get_group(d), dim % p.ndim))
        return ShardAxes(cuts, p.shape, True)
    cut = expert_slice(p)
    if cut is None:
        return None
    mesh, axis, dim, shape, _ = cut
    return ShardAxes([(mesh.get_group(axis), dim)], shape, False)


def wire_device(group, device):
    """Where `group` can reduce a tensor of `device`: NCCL takes no CPU tensors (weights offloaded to the host)."""
    import torch.distributed as dist

    if device.type == "cpu" and "gloo" not in str(dist.get_backend(group)):
        return torch.device("cuda", torch.cuda.current_device())
    return device


def may_miss_grad(p):
    """Expert slices, and tensor parallel's, whose experts no token of the step may have reached on this rank alone."""
    if hasattr(p, "_local_tensor"):
        return "tp" in (getattr(p.device_mesh, "mesh_dim_names", None) or ())
    return expert_slice(p) is not None


def join_missing_grads(params, which = may_miss_grad):
    """A rank none of whose experts were routed holds no gradient where its peers hold one, and would skip a step whose
    collectives they wait in: it gets zeros. A weight no rank has a gradient for stays without one."""
    import torch.distributed as dist

    voters = {}
    for p in params:
        axes = shard_axes(p) if which(p) else None
        for group, _ in axes.cuts if axes is not None else ():
            voters.setdefault(id(group), (group, []))[1].append((p, axes))
    for group, members in voters.values():
        device = wire_device(group, members[0][1].local(members[0][0]).device)
        has = torch.tensor(
            [p.grad is not None for p, _ in members], dtype = torch.int32, device = device
        )
        dist.all_reduce(has, op = dist.ReduceOp.MAX, group = group)
        for (p, _), used in zip(members, has.tolist()):
            if used and p.grad is None:
                p.grad = torch.zeros_like(p)
