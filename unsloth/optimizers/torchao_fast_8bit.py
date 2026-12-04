# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""torchao's 8-bit Adam / AdamW (optim = "adamw_torch_8bit") stepped by Unsloth's Triton 8-bit Adam kernel,
on torchao's own state.

torchao's OptimState8bit holds the same bytes as bitsandbytes' blockwise 8-bit state: uint8 codes shaped like the
weight, one float32 absmax per 256 elements, and the same dynamic maps (create_dynamic_map, equal values). So
unsloth/kernels/adam8bit_blockwise.py steps those buffers in place, every quantized weight in one launch per weight
dtype, instead of torchao's compiled step per weight (3.5x to 9x slower per optimizer step). The optimizer, its
state and its state_dict() stay torchao's: a checkpoint resumes with or without this, in either direction.
Weights torchao keeps unquantized (fewer than 4096 elements) with float32 moments (float32 weights) take the
32-bit launch; DTensors, amsgrad and half-precision unquantized moments keep torchao's own step.
The math is bitsandbytes' 8-bit Adam (same formula as torchao's, fp32 update, the decay factor 1 - lr * wd), with
its quantization rounding (nearest code, first moment sign kept); bfloat16 weights round stochastically when
torchao's bf16_stochastic_round is set, as Unsloth sets it.
UNSLOTH_TORCHAO_FAST_8BIT=0 (read per step) keeps torchao's own step."""

import os
import types

import torch

__all__ = ["fast_torchao_8bit_step", "STATS"]

STATS = {"fast_steps": 0, "fast_weights": 0, "torchao_steps": 0, "plan_builds": 0}
_MARK = "_unsloth_torchao_fast_8bit"
_PLANS = "_unsloth_torchao_fast_8bit_plans"
_BLOCK = 256
_PLAIN = (torch.Tensor, torch.nn.Parameter)


def _enabled():
    value = os.environ.get("UNSLOTH_TORCHAO_FAST_8BIT", "1").strip().lower()
    return value not in ("0", "false", "no", "off")


def _is_torchao_8bit(optimizer):
    if not (type(optimizer).__module__ or "").startswith("torchao.optim"):
        return False
    if type(optimizer).__name__ not in ("Adam8bit", "AdamW8bit"):
        return False
    return all(
        hasattr(optimizer, n)
        for n in ("_new_buffer", "is_adamw", "bf16_stochastic_round", "block_size")
    )


def _state8(t):
    """(codes, scale, qmap) of a plain torchao OptimState8bit with 256-element blocks, else None."""
    if type(t).__name__ != "OptimState8bit":
        return None
    codes, scale, qmap = (
        getattr(t, "codes", None),
        getattr(t, "scale", None),
        getattr(t, "qmap", None),
    )
    if not all(type(x) is torch.Tensor for x in (codes, scale, qmap)):
        return None
    if codes.dtype != torch.uint8 or not codes.is_contiguous() or not scale.is_contiguous():
        return None
    if (
        scale.dtype != torch.float32
        or scale.numel() * _BLOCK != codes.numel()
        or qmap.numel() != 256
    ):
        return None
    return codes, scale, qmap


def _stand_in():
    from .own_8bit import _stand_in as stand_in
    return stand_in()


def _kernels(device, dtypes):
    stand_in = _stand_in()
    if device.type != "cuda" or stand_in._is_rocm_torch(torch):
        return None
    if torch.bfloat16 in dtypes and not stand_in._bf16_triton_ok(device):
        return None
    return stand_in._triton_kernels(device)


def _collect(optimizer):
    """[(slot, group scalars, p, state, view)] of the weights this step covers, or None for none."""
    if len(optimizer.param_groups) > 4 or torch.compiler.is_compiling():
        return None
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return None
    out, device = [], None
    for slot, group in enumerate(optimizer.param_groups):
        if group.get("amsgrad") or len(group["betas"]) != 2:
            continue
        wd = float(group["weight_decay"])
        if wd != 0.0 and not optimizer.is_adamw:
            continue  # Adam's L2 decay goes into the gradient: torchao's step
        lr = group["lr"]
        scalars = (
            float(lr) if torch.is_tensor(lr) else float(lr),
            float(group["betas"][0]),
            float(group["betas"][1]),
            float(group["eps"]),
            wd,
        )
        for p in group["params"]:
            g = p.grad
            if g is None or type(p) not in _PLAIN or type(g) is not torch.Tensor or g.is_sparse:
                continue
            if (
                p.device.type != "cuda"
                or g.device != p.device
                or (device is not None and p.device != device)
            ):
                continue
            # float16 weights stay on torchao's step: it rounds once after decay and update, the reused kernel
            # rounds after each, which can lose a whole small update in float16
            if p.dtype not in (torch.float32, torch.bfloat16) or g.dtype != p.dtype:
                continue
            if not p.is_contiguous() or not g.is_contiguous():
                continue
            state = optimizer.state[p]
            if len(state) == 0:
                # torchao's own initialisation
                state["step"] = torch.tensor(0.0)
                state["exp_avg"] = optimizer._new_buffer(p, True)
                state["exp_avg_sq"] = optimizer._new_buffer(p, False)
            if "max_exp_avg_sq" in state or not torch.is_tensor(state.get("step")):
                continue
            exp_avg, exp_avg_sq = state.get("exp_avg"), state.get("exp_avg_sq")
            m, v = _state8(exp_avg), _state8(exp_avg_sq)
            if m is not None and v is not None:
                if m[0].device != p.device or v[0].device != p.device:
                    continue
                view = {
                    "state1": m[0],
                    "absmax1": m[1],
                    "qmap1": m[2],
                    "state2": v[0],
                    "absmax2": v[1],
                    "qmap2": v[2],
                }
            elif _dense32(exp_avg, p) and _dense32(exp_avg_sq, p):
                # unquantized float32 moments (small weights): the 32-bit launch, not a compiled call per weight
                view = {"state1": exp_avg, "state2": exp_avg_sq}
            else:
                continue
            device = p.device
            view["step"] = int(state["step"].item())
            out.append((slot, scalars, p, state, view))
    # weights sharing storage would be updated by independent programs of one launch: torchao's sequential step
    storages = [m[2].untyped_storage().data_ptr() for m in out]
    if len(set(storages)) != len(storages):
        return None
    return out or None


def _dense32(t, p):
    return (
        type(t) is torch.Tensor
        and t.dtype == torch.float32
        and t.device == p.device
        and t.shape == p.shape
        and t.is_contiguous()
    )


def _plan_ok(plan, members):
    if len(plan.members) != len(members):
        return False
    for (p0, ptrs0, step0), (_, _, p, state, view) in zip(plan.members, members):
        if p0 is not p or step0 != view["step"] or ptrs0 != _ptrs(p, view):
            return False
    return True


def _ptrs(p, view):
    return (p.data_ptr(),) + tuple(
        view[k].data_ptr() for k in ("state1", "state2", "absmax1", "absmax2") if k in view
    )


def _fast_step(optimizer):
    """Steps the covered weights; returns them (their gradients are then hidden from torchao's loop)."""
    members = _collect(optimizer)
    if members is None:
        return []
    kernels = _kernels(members[0][2].device, {m[2].dtype for m in members})
    if kernels is None:
        return []
    slots = sorted({m[0] for m in members})
    index = {s: i for i, s in enumerate(slots)}
    scalars = {}
    for slot, value, *_ in members:
        scalars[slot] = value
    group_scalars = [scalars[s] for s in slots]
    by_kind = {}  # (weight dtype, 8-bit state)
    for m in members:
        by_kind.setdefault((m[2].dtype, "qmap1" in m[4]), []).append(m)
    plans = optimizer.__dict__.setdefault(_PLANS, {})
    stochastic = bool(optimizer.bf16_stochastic_round)
    stepped = []
    for (dtype, eight), part in by_kind.items():
        plan = plans.get((dtype, eight))
        if plan is None or not _plan_ok(plan, part) or plan.slots != [index[m[0]] for m in part]:
            # one launch reads the first weight's maps: torchao builds the same ones for every weight (checked once
            # per build, a device compare per weight per step would cost more than the launch)
            if eight and any(
                not torch.equal(m[4]["qmap1"], part[0][4]["qmap1"])
                or not torch.equal(m[4]["qmap2"], part[0][4]["qmap2"])
                for m in part[1:]
            ):
                continue
            plan = kernels.MultiTensorPlan(
                [m[2] for m in part], [m[4] for m in part], [index[m[0]] for m in part], eight
            )
            plan.members = [[m[2], _ptrs(m[2], m[4]), m[4]["step"]] for m in part]
            plan.slots = [index[m[0]] for m in part]
            plans[(dtype, eight)] = plan
            STATS["plan_builds"] += 1
        try:
            plan.set_grads([m[2].grad for m in part])
            seeds = None
            if stochastic and dtype is torch.bfloat16:
                # the default generator, as torchao's own rounding: the Trainer's rounding wrapper seeds it from the
                # training seed and step, so a resumed run draws the same bits (a private generator would not)
                seeds = torch.randint(0, 2**62, (len(part),)).tolist()
            plan.set_seeds(seeds)
            plan.launch(group_scalars)
            kernels.bump_versions(
                [m[2] for m in part]
            )  # raw-pointer writes, as an in-place op (#21446)
        except Exception as error:
            plans.clear()
            if not _stand_in()._triton_failed(error) or stepped:
                raise
            return []
        for member, m in zip(plan.members, part):
            m[3]["step"] += 1
            member[2] += 1
        stepped.extend(m[2] for m in part)
    return stepped


def fast_torchao_8bit_step(optimizer):
    """Route a torchao Adam8bit / AdamW8bit's quantized weights through Unsloth's Triton 8-bit Adam (one launch per
    weight dtype). Returns True if it hooked the optimizer. Call before an LR scheduler wraps its step."""
    if optimizer is None or not _is_torchao_8bit(optimizer) or optimizer.__dict__.get(_MARK):
        return False
    if int(getattr(optimizer, "block_size", 0)) != _BLOCK or "step" in vars(optimizer):
        return False
    hooked = getattr(type(optimizer), "step", None)
    raw = getattr(hooked, "__wrapped__", None)
    profile_hook_step = getattr(torch.optim.Optimizer, "profile_hook_step", None)
    if raw is None or profile_hook_step is None:
        return False

    def step(self, closure = None):
        if torch.compiler.is_compiling():
            return raw(
                self, closure
            )  # traced: torchao's step, no counter update (it would add a guard)
        if not _enabled():
            STATS["torchao_steps"] += 1
            return raw(self, closure)
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        with torch.no_grad():
            stepped = _fast_step(self)
        if not stepped:
            STATS["torchao_steps"] += 1
            raw(self, None)
            return loss
        STATS["fast_steps"] += 1
        STATS["fast_weights"] = len(stepped)
        grads = [p.grad for p in stepped]
        for p in stepped:
            p.grad = None
        try:
            raw(self, None)  # torchao's loop steps the rest; it skips a weight without a gradient
        finally:
            for p, g in zip(stepped, grads):
                p.grad = g
        return loss

    optimizer.step = types.MethodType(profile_hook_step(step), optimizer)
    optimizer.__dict__[_MARK] = True
    return True
