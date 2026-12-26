# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""transformers' Adafactor on weights cut over ranks (native FSDP2, tensor parallel, expert parallel).

Adafactor keeps the mean squared gradient of every row and every column and clips by the root mean square of the whole
update. Each is a sum over the weight, so a rank sums its own part and the ranks add up: the update is the one a single
process computes. The step makes four all_reduce calls per process group however many weights there are. A rank keeps
the row and column means of its own rows and columns; for DTensor weights they are DTensors, so checkpoints gather
them like any other state."""

import functools
import glob
import math
import os
import sys

import torch

from .shard_axes import ShardAxes, join_missing_grads, shard_axes, wire_device

__all__ = [
    "install_sharded_adafactor",
    "is_sharded_adafactor",
    "refuse_adafactor_on_another_layout",
]

_FLAG = "_unsloth_sharded_step"


def _all_reduce(items):
    """[(tensor, process groups)]: every tensor reduced in place over its groups, one call per group and dtype."""
    import torch.distributed as dist

    buckets = {}
    for tensor, groups in items:
        for level, group in enumerate(groups):
            buckets.setdefault((level, id(group), tensor.dtype), (group, []))[1].append(tensor)
    for (level, _, _), (group, tensors) in sorted(buckets.items(), key = lambda kv: kv[0][0]):
        device = wire_device(group, tensors[0].device)
        flat = torch.cat([t.reshape(-1).to(device) for t in tensors])
        dist.all_reduce(flat, op = dist.ReduceOp.SUM, group = group)
        at = 0
        for t in tensors:
            t.copy_(flat[at : at + t.numel()].view(t.shape))
            at += t.numel()


class _Part:
    """One weight's share of the step on this rank."""

    __slots__ = (
        "p",
        "axes",
        "w",
        "grad",
        "state",
        "group",
        "lr",
        "row",
        "col",
        "wide",
        "mean",
        "sq",
        "update",
    )

    def groups(self, *dims):
        nd = len(self.axes.shape)
        want = {d % nd for d in dims}
        return [g for g, d in self.axes.cuts if d in want]

    def all_groups(self):
        return [g for g, _ in self.axes.cuts]


# The weight's dimensions each state keeps.
_STATE_DIMS = {
    "exp_avg": lambda dims: dims,
    "exp_avg_sq": lambda dims: dims,
    "exp_avg_sq_row": lambda dims: dims[:-1],
    "exp_avg_sq_col": lambda dims: dims[:-2] + dims[-1:],
}


def _state_like(part, local, key):
    """`local`, the state `key` of this weight, as a DTensor laid out like the weight when the weight is one."""
    if not part.axes.dtensor:
        return local
    dims = _STATE_DIMS[key](tuple(range(len(part.axes.shape))))
    from torch.distributed.tensor import DTensor, Replicate, Shard

    nd = part.p.ndim
    keep = {d % nd: i for i, d in enumerate(dims)}
    placements = [
        Shard(keep[pl.dim % nd]) if not pl.is_replicate() and pl.dim % nd in keep else Replicate()
        for pl in part.p.placements
    ]
    shape = torch.Size(part.axes.shape[d] for d in dims)
    stride, n = [], 1
    for size in reversed(shape):
        stride.insert(0, n)
        n *= size
    out = DTensor.from_local(
        local, part.p.device_mesh, placements, shape = shape, stride = tuple(stride)
    )
    # from_local moves the tensor to the mesh's GPU; with FSDP2's CPU offload the weights, and so their state, stay in RAM.
    out._local_tensor = local
    return out


def _local(t):
    return getattr(t, "_local_tensor", t)


def _begin(optimizer, group, p, axes):
    part = _Part()
    part.p, part.axes, part.group = p, axes, group
    local = axes.local(p.detach())
    grad = axes.local(p.grad)
    wide = torch.float32 if local.dtype in (torch.float16, torch.bfloat16) else local.dtype
    part.grad = grad.to(wide)
    part.w = local
    nd = len(axes.shape)
    factored, momentum = nd >= 2, group["beta1"] is not None
    state = optimizer.state[p]
    if len(state) == 0:
        state["step"] = 0
        g = part.grad
        if momentum:
            state["exp_avg"] = _state_like(part, torch.zeros_like(g), "exp_avg")
        if factored:
            state["exp_avg_sq_row"] = _state_like(part, g.new_zeros(g.shape[:-1]), "exp_avg_sq_row")
            state["exp_avg_sq_col"] = _state_like(
                part, g.new_zeros(g.shape[:-2] + g.shape[-1:]), "exp_avg_sq_col"
            )
        else:
            state["exp_avg_sq"] = _state_like(part, torch.zeros_like(g), "exp_avg_sq")
        state["RMS"] = 0
    else:
        for key in ("exp_avg", "exp_avg_sq_row", "exp_avg_sq_col", "exp_avg_sq"):
            if key not in state:
                continue
            # A DTensor's own `device` is the mesh's, also when its local tensor is in RAM.
            local = _local(state[key])
            if local.dtype != wide or local.device != part.grad.device:
                moved = local.to(device = part.grad.device, dtype = wide)
                state[key] = _state_like(part, moved, key)
    part.state = state
    state["step"] += 1
    part.sq = part.w.to(wide).square().sum()
    if factored:
        squared = part.grad.square().add_(group["eps"][0])
        part.row, part.col = squared.sum(dim = -1), squared.sum(dim = -2)
    return part


@torch.no_grad()
def _sharded_step(self, closure = None):
    loss = None
    if closure is not None:
        with torch.enable_grad():
            loss = closure()
    join_missing_grads((p for g in self.param_groups for p in g["params"]), lambda p: True)
    parts = []
    for group in self.param_groups:
        for p in group["params"]:
            if p.grad is None:
                continue
            if p.grad.is_sparse:
                raise RuntimeError("Adafactor does not support sparse gradients.")
            parts.append(_begin(self, group, p, shard_axes(p) or ShardAxes([], p.shape, False)))

    reduce = []
    for part in parts:
        reduce.append((part.sq, part.all_groups()))
        if len(part.axes.shape) >= 2:
            reduce += [(part.row, part.groups(-1)), (part.col, part.groups(-2))]
    _all_reduce(reduce)
    reduce = []
    for part in parts:
        shape, state, group = part.axes.shape, part.state, part.group
        state["RMS"] = (part.sq / math.prod(shape)).sqrt()
        part.lr = self._get_lr(group, state)
        decay = 1.0 - math.pow(state["step"], group["decay_rate"])
        if len(shape) >= 2:
            row, col = _local(state["exp_avg_sq_row"]), _local(state["exp_avg_sq_col"])
            row.mul_(decay).add_(part.row.div_(shape[-1]), alpha = 1.0 - decay)
            col.mul_(decay).add_(part.col.div_(shape[-2]), alpha = 1.0 - decay)
            part.mean = row.sum(dim = -1, keepdim = True)
            reduce.append((part.mean, part.groups(-2)))
        else:
            sq = _local(state["exp_avg_sq"])
            sq.mul_(decay).add_(part.grad.square().add_(group["eps"][0]), alpha = 1.0 - decay)
    _all_reduce(reduce)
    reduce = []
    for part in parts:
        shape, state = part.axes.shape, part.state
        if len(shape) >= 2:
            row, col = _local(state["exp_avg_sq_row"]), _local(state["exp_avg_sq_col"])
            r = (row / part.mean.div_(shape[-2])).rsqrt_().unsqueeze(-1)
            part.update = torch.mul(r, col.unsqueeze(-2).rsqrt()).mul_(part.grad)
        else:
            part.update = _local(state["exp_avg_sq"]).rsqrt().mul_(part.grad)
        part.grad = None
        part.sq = part.update.square().sum()
        reduce.append((part.sq, part.all_groups()))
    _all_reduce(reduce)
    for part in parts:
        group, state, update = part.group, part.state, part.update
        rms = (part.sq / math.prod(part.axes.shape)).sqrt()
        update.div_((rms / group["clip_threshold"]).clamp_(min = 1.0)).mul_(part.lr)
        if group["beta1"] is not None:
            avg = _local(state["exp_avg"])
            avg.mul_(group["beta1"]).add_(update, alpha = 1 - group["beta1"])
            update = avg
        w = part.w if part.w.dtype == update.dtype else part.w.to(update.dtype)
        if group["weight_decay"] != 0:
            w.add_(w, alpha = -group["weight_decay"] * part.lr)
        w.sub_(update)
        if w is not part.w:
            part.w.copy_(w)
        part.update = None
    changed = [part.p for part in parts]
    bump = getattr(torch.autograd.graph, "increment_version", None)
    if bump is not None and changed:
        bump(changed)  # the writes went to the local shards
    return loss


def _cut(optimizer):
    return any(
        (hasattr(p, "_local_tensor") and hasattr(p, "placements"))
        or "_unsloth_ep" in getattr(p, "__dict__", ())
        for group in optimizer.param_groups
        for p in group["params"]
    )


def install_sharded_adafactor():
    """transformers' Adafactor steps cut weights as above, and a resume keeps their float32 means; every other optimizer
    as before. Called when a layout cuts the model; idempotent."""
    module = sys.modules.get("transformers.optimization")
    if module is None:
        try:
            import transformers.optimization as module
        except ImportError:
            return False
    cls = getattr(module, "Adafactor", None)
    if cls is None:
        return False
    if getattr(cls.step, _FLAG, False):
        return True
    whole = cls.step
    cut = torch.optim.Optimizer.profile_hook_step(_sharded_step)

    @functools.wraps(whole)
    def step(self, *args, **kwargs):
        return (cut if _cut(self) else whole_hooked)(self, *args, **kwargs)

    # torch wraps `step` once per class to run the step hooks; both branches bring theirs.
    whole_hooked = (
        whole if getattr(whole, "hooked", None) else torch.optim.Optimizer.profile_hook_step(whole)
    )
    step.hooked = True
    setattr(step, _FLAG, True)
    cls.step = step
    load = cls.load_state_dict

    @functools.wraps(load)
    def load_state_dict(self, state_dict, *args, **kwargs):
        out = load(self, state_dict, *args, **kwargs)
        if _cut(self):
            from .portable_resume import _keep_adafactor_precision
            _keep_adafactor_precision(self, state_dict)
        return out

    cls.load_state_dict = load_state_dict
    return True


def is_sharded_adafactor(optimizer_or_cls):
    """transformers' Adafactor (the class optim = "adafactor" builds), which this module steps on cut weights."""
    cls = optimizer_or_cls if isinstance(optimizer_or_cls, type) else type(optimizer_or_cls)
    return cls.__name__ == "Adafactor" and cls.__module__.startswith("transformers.")


def _parallel(sizes, fsdp2 = False):
    named = [f"{k}={v}" for k, v in sizes if v > 1] + (["fsdp=1"] if fsdp2 else [])
    return 'UNSLOTH_PARALLEL="' + ",".join(named) + '"'


def _tp_words(layout):
    sizes = [(k, layout.get(k, 1)) for k in ("dp", "pp", "cp", "tp")]
    return _parallel(sizes, layout.get("dp_kind") == "fsdp2")


def _ep_words(layout):
    world, ep = layout["world"], layout["ep"]
    return _parallel([("dp", world if world > ep else 1), ("ep", ep)])


_WHOLE = "one GPU or DDP"


def _saved_layout(checkpoint):
    """(kind, words) of the layout an Adafactor checkpoint was written on, from the files each layout leaves."""
    from .tp_native import _load_payload_mapped

    for kind, words in (("tp", _tp_words), ("ep", _ep_words)):
        files = sorted(glob.glob(os.path.join(checkpoint, f"unsloth_{kind}", "rank*.pt")))
        if files:
            return kind, words(_load_payload_mapped(files[0])["layout"])
    from .fsdp2_native import _OPTIMIZER_DCP_DIR
    from .portable_resume import _is_named

    path = os.path.join(checkpoint, "optimizer.pt")
    if os.path.isdir(os.path.join(checkpoint, _OPTIMIZER_DCP_DIR)) or (
        os.path.isfile(path) and _is_named(_load_payload_mapped(path))
    ):
        ranks = len(glob.glob(os.path.join(checkpoint, "rng_state_*.pth")))
        return "fsdp2", _parallel([("dp", ranks)], True)
    return "whole", _WHOLE


def _live_layout(trainer):
    import torch.distributed as dist

    from . import ep_native, fsdp2_native, tp_native

    model = trainer.model
    if ep_native.is_expert_parallel(model):
        return "ep", _ep_words(ep_native._layout(model))
    if tp_native.is_tensor_parallel(model) or tp_native._pp_size(model) > 1:
        return "tp", _tp_words(tp_native._tp_layout(trainer))
    if fsdp2_native.is_native_fsdp2(model):
        return "fsdp2", _parallel([("dp", dist.get_world_size())], True)
    return "whole", _WHOLE


def refuse_adafactor_on_another_layout(trainer, checkpoint):
    """Before anything of `checkpoint` loads: Adafactor's row and column means belong to the parts the weights were
    cut into, and nothing converts them. A checkpoint of whole weights still resumes under native FSDP2, and FSDP2's
    on another number of GPUs."""
    if not checkpoint or not os.path.isdir(str(checkpoint)):
        return
    optimizer = getattr(trainer, "optimizer", None)
    optimizer = getattr(optimizer, "optimizer", optimizer)
    if optimizer is None:
        optim = getattr(trainer.args, "optim", "")
        if str(getattr(optim, "value", optim)).lower() != "adafactor":
            return
    elif not is_sharded_adafactor(optimizer):
        return
    checkpoint = str(checkpoint)
    (saved, was), (live, now) = _saved_layout(checkpoint), _live_layout(trainer)
    if (saved, was) == (live, now) or (live == "fsdp2" and saved in ("fsdp2", "whole")):
        return
    raise RuntimeError(
        f"Unsloth: a run with optim = 'adafactor' resumes only on the layout it was saved on. {checkpoint} was saved "
        f"on {was}, and this run is on {now}. Resume it on {was}, or start a new optimizer from its weights: load "
        "the checkpoint with from_pretrained and call train() without resume_from_checkpoint."
    )
