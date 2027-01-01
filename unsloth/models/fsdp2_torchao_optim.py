# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Fixes torchao/torch bugs: state views drop dtype; AOTAutograd cache mixes state classes. Never imports torchao."""

import dataclasses
import hashlib
import sys
import types

import torch

__all__ = ["prepare_torchao_dtensor_optimizer"]

_MARK = "_unsloth_torchao_dtensor_patch"
_STATE_CLASSES = (
    ("torchao.optim.subclass_8bit", "OptimState8bit"),
    ("torchao.optim.subclass_4bit", "OptimState4bit"),
    ("torchao.optim.subclass_fp8", "OptimStateFp8"),
)


def _torchao_low_bit(optimizer):
    return type(optimizer).__module__.startswith("torchao.") and hasattr(optimizer, "_new_buffer")


def _has_dtensor_params(optimizer):
    try:
        from torch.distributed.tensor import DTensor
    except Exception:
        return False
    return any(isinstance(p, DTensor) for group in optimizer.param_groups for p in group["params"])


def _keep_dtype(old, cls):
    def view(func, types, args, kwargs):
        out = old(func, types, args, kwargs)
        source = args[0]
        if type(out) is cls and out.dtype != source.dtype:
            names, attributes = out.__tensor_flatten__()
            if attributes and isinstance(attributes[-1], torch.dtype):
                attributes = list(attributes)
                attributes[-1] = source.dtype
                out = cls.__tensor_unflatten__(
                    {name: getattr(out, name) for name in names},
                    attributes,
                    out.shape,
                    out.stride(),
                )
        return out

    setattr(view, _MARK, True)
    return view


def _patch_state_views():
    patched = 0
    view_op = torch.ops.aten.view.default
    for module_name, class_name in _STATE_CLASSES:
        cls = getattr(sys.modules.get(module_name), class_name, None)
        table = getattr(cls, "_ATEN_OP_TABLE", None)
        table = table.get(cls) if isinstance(table, dict) else None
        old = table.get(view_op) if isinstance(table, dict) else None
        if old is None:
            continue
        if not getattr(old, _MARK, False):
            table[view_op] = _keep_dtype(old, cls)
        patched += 1
    return patched


def _key_dtensor_by_local_class():
    try:
        from torch.distributed.tensor import DTensor
    except Exception:
        return False
    original = getattr(DTensor, "_stable_hash_for_caching", None)
    if original is None:
        return False
    if getattr(original, _MARK, False):
        return True

    def _stable_hash_for_caching(self):
        key = original(self)
        local = getattr(self, "_local_tensor", None)
        flatten = getattr(local, "__tensor_flatten__", None)
        if local is None or type(local) is torch.Tensor or flatten is None:
            return key
        names, attributes = flatten()
        local_class = type(local)
        # Packed state layout (e.g. block size) lives only in the inner tensor shapes.
        inner = [
            (tuple(t.shape), tuple(t.stride()), str(t.dtype))
            for t in (getattr(local, name, None) for name in names)
            if isinstance(t, torch.Tensor)
        ]
        extra = f"{local_class.__module__}.{local_class.__qualname__}|{names}|{attributes}|{inner}"
        own = getattr(local_class, "_stable_hash_for_caching", None)
        if own is not None:  # torchao_8bit_floor: a step compiled before that patch must not run
            extra += "|" + own(local)
        return hashlib.blake2b((key + extra).encode(), digest_size = 16).hexdigest()

    setattr(_stable_hash_for_caching, _MARK, True)
    DTensor._stable_hash_for_caching = _stable_hash_for_caching
    return True


def keep_state_dtype(optimizer):
    """torch casts loaded moments to the weight's dtype. Older torchao moments ignore that and stay float32, but the
    layout of their DTensor then says bf16, and the compiled step stops on the mixed dtypes."""
    from torch.distributed.tensor import DTensor
    for entry in optimizer.state.values():
        for key, value in entry.items():
            local, spec = getattr(value, "_local_tensor", None), getattr(value, "_spec", None)
            if not hasattr(local, "__tensor_flatten__") or spec.tensor_meta.dtype == local.dtype:
                continue
            meta = spec.tensor_meta._replace(dtype = local.dtype)
            spec = dataclasses.replace(spec, tensor_meta = meta)
            entry[key] = DTensor(local, spec, requires_grad = False)


def _on_host(p):
    """A shard kept in RAM by FSDP2's CPU offload: its mesh is the GPUs'."""
    local, mesh = getattr(p, "_local_tensor", None), getattr(p, "device_mesh", None)
    return local is not None and local.device.type == "cpu" and mesh.device_type != "cpu"


def _step_host_shards(optimizer):
    """accelerate moves the learning rate tensor to the GPU, and torchao's compiled step then stops on a shard in RAM.
    The update is elementwise, so such shards step as the plain tensors they are; torchao steps the rest."""
    mark = _MARK + "_host_step"
    if getattr(optimizer, mark, False):
        return
    if not any(_on_host(p) for group in optimizer.param_groups for p in group["params"]):
        return
    fn = getattr(sys.modules.get(type(optimizer).__module__), "single_param_adam", None)
    raw = getattr(type(optimizer).step, "__wrapped__", None)
    if fn is None or raw is None:
        return
    from torch.distributed.tensor import DTensor

    compiled = torch.compile(fn, fullgraph = True, dynamic = False)

    def one(self, group, p, grad):
        state = self.state[p]
        weight = p._local_tensor.detach()
        if len(state) == 0:
            state["step"] = torch.tensor(0.0)
            for key, signed in (("exp_avg", True), ("exp_avg_sq", False)) + (
                (("max_exp_avg_sq", False),) if group["amsgrad"] else ()
            ):
                state[key] = DTensor(self._new_buffer(weight, signed), p._spec, requires_grad = False)
        # accelerate and a resume place both scalars on the GPU.
        state["step"] = state["step"].cpu() + 1
        if weight.numel() == 0:
            return
        compiled(
            weight,
            grad._local_tensor,
            state["step"],
            *(
                getattr(state.get(key), "_local_tensor", None)
                for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq")
            ),
            group["lr"].cpu(),
            group["betas"][0],
            group["betas"][1],
            group["weight_decay"],
            group["eps"],
            self.is_adamw,
            bool(self.bf16_stochastic_round) and p.dtype is torch.bfloat16,
        )

    def step(self, closure = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        host = [
            (group, p, p.grad)
            for group in self.param_groups
            for p in group["params"]
            if p.grad is not None and _on_host(p)
        ]
        with torch.no_grad(), torch._dynamo.utils.disable_cache_limit():
            for group, p, grad in host:
                one(self, group, p, grad)
        # torchao skips a weight without a gradient.
        for _, p, _ in host:
            p.grad = None
        try:
            raw(self)
        finally:
            for _, p, grad in host:
                p.grad = grad
        return loss

    # torch's own hook wrapper, so optimizer hooks run once around both parts.
    optimizer.step = types.MethodType(torch.optim.Optimizer.profile_hook_step(step), optimizer)
    setattr(optimizer, mark, True)


def prepare_torchao_dtensor_optimizer(optimizer):
    while isinstance(getattr(optimizer, "optimizer", None), torch.optim.Optimizer):
        optimizer = optimizer.optimizer
    if optimizer is None or not _torchao_low_bit(optimizer) or not _has_dtensor_params(optimizer):
        return False
    _patch_state_views()
    _key_dtensor_by_local_class()
    _step_host_shards(optimizer)
    return True
