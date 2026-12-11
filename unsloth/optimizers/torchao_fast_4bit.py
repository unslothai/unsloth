# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""torchao's 4-bit Adam/AdamW (optim="adamw_torch_4bit"), stepped by one Triton launch on torchao's own state.

torchao compiles and calls its step once per weight; on LoRA that is hundreds of calls per step. The launch here
covers every 4-bit weight of a device and dtype, with torchao's arithmetic and maps (state bytes unchanged in
layout, so checkpoints move both ways); a second one covers the small weights torchao keeps unquantized. Weights
it does not cover (float16, DTensor, amsgrad, CPU) keep torchao's step, row chunked when torchao_chunked_step.py hooked it first.
UNSLOTH_TORCHAO_FAST_4BIT=0 turns it off."""

import os
import types

import torch

__all__ = ["fast_torchao_4bit_step", "reference_step", "STATS"]

STATS = {"fast_steps": 0, "fast_weights": 0, "torchao_steps": 0, "plan_builds": 0}
_MARK = "_unsloth_torchao_fast_4bit"
_PLANS = "_unsloth_torchao_fast_4bit_plans"
_CHUNKED_FN = "_unsloth_torchao_chunked_step_fn"
_BLOCK = 128
_PLAIN = (torch.Tensor, torch.nn.Parameter)


def _enabled():
    value = os.environ.get("UNSLOTH_TORCHAO_FAST_4BIT", "1").strip().lower()
    return value not in ("0", "false", "no", "off")


def _is_torchao_4bit(optimizer):
    if not (type(optimizer).__module__ or "").startswith("torchao.optim"):
        return False
    if type(optimizer).__name__ not in ("Adam4bit", "AdamW4bit"):
        return False
    return all(
        hasattr(optimizer, n)
        for n in ("_new_buffer", "is_adamw", "bf16_stochastic_round", "block_size")
    )


def _state4(t, n):
    if type(t).__name__ != "OptimState4bit":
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
    if scale.dtype != torch.float32 or codes.numel() * 2 != n or scale.numel() * _BLOCK != n:
        return None
    if qmap.dtype != torch.float32 or qmap.numel() != 16:
        return None
    return codes, scale, qmap


def _kernels(device, dtypes):
    from .own_8bit import _stand_in

    stand_in = _stand_in()
    if device.type != "cuda" or stand_in._is_rocm_torch(torch):
        return None
    if torch.bfloat16 in dtypes and not stand_in._bf16_triton_ok(device):
        return None
    from ..kernels import torchao_adamw_4bit

    return torchao_adamw_4bit


def _triton_failed(error):
    from .own_8bit import _stand_in
    return _stand_in()._triton_failed(error)


def _collect(optimizer):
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
        if not torch.is_tensor(lr) or lr.device.type != "cpu":
            continue  # a device lr would need a sync to read: torchao's step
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
            if p.dtype not in (torch.float32, torch.bfloat16) or g.dtype != p.dtype:
                continue
            if not p.is_contiguous() or not g.is_contiguous():
                continue
            state = optimizer.state[p]
            if len(state) == 0:
                state["step"] = torch.tensor(0.0)
                state["exp_avg"] = optimizer._new_buffer(p, True)
                state["exp_avg_sq"] = optimizer._new_buffer(p, False)
            if "max_exp_avg_sq" in state or not torch.is_tensor(state.get("step")):
                continue
            if state["step"].device.type != "cpu":
                continue
            exp_avg, exp_avg_sq = state.get("exp_avg"), state.get("exp_avg_sq")
            if _dense(exp_avg, p) and _dense(exp_avg_sq, p):
                # torchao keeps small weights' moments unquantized, in the weight's dtype
                view = {"m": exp_avg, "v": exp_avg_sq, "step": int(state["step"].item())}
                device = p.device
                out.append((slot, group, p, state, view))
                continue
            m = _state4(exp_avg, p.numel())
            v = _state4(exp_avg_sq, p.numel())
            if m is None or v is None or m[0].device != p.device or v[0].device != p.device:
                continue
            view = {
                "m_codes": m[0],
                "m_scale": m[1],
                "m_qmap": m[2],
                "v_codes": v[0],
                "v_scale": v[1],
                "v_qmap": v[2],
                "step": int(state["step"].item()),
            }
            device = p.device
            out.append((slot, group, p, state, view))
    # weights sharing storage would race in one launch: torchao's sequential step instead
    storages = [m[2].untyped_storage().data_ptr() for m in out]
    if len(set(storages)) != len(storages):
        return None
    return out or None


def _dense(t, p):
    return (
        type(t) is torch.Tensor
        and t.dtype == p.dtype
        and t.device == p.device
        and t.shape == p.shape
        and t.is_contiguous()
    )


def _ptrs(p, view):
    keys = ("m", "v") if "m" in view else ("m_codes", "m_scale", "v_codes", "v_scale")
    return (p.data_ptr(),) + tuple(view[k].data_ptr() for k in keys)


def _plan_ok(plan, part):
    if len(plan.members) != len(part):
        return False
    for (p0, ptrs0), (_, _, p, _, view) in zip(plan.members, part):
        if p0 is not p or ptrs0 != _ptrs(p, view):
            return False
    return True


def _fast_step(optimizer):
    members = _collect(optimizer)
    if members is None:
        return []
    kernels = _kernels(members[0][2].device, {m[2].dtype for m in members})
    if kernels is None:
        return []
    slots = sorted({m[0] for m in members})
    index = {s: i for i, s in enumerate(slots)}
    groups = {m[0]: m[1] for m in members}
    lrs, lrwds = [], []
    for s in slots:
        lr = groups[s]["lr"]  # float32 CPU tensor (torchao's add_param_group): no device sync
        wd = float(groups[s]["weight_decay"]) if optimizer.is_adamw else 0.0
        lrs.append(float(lr))
        lrwds.append(float(lr * wd))  # torchao's float32 product
    # One launch per (dtype, step, betas, eps): the bias corrections are per launch.
    by_kind = {}
    for m in members:
        g = m[1]
        key = (
            "m" in m[4],
            m[2].dtype,
            m[4]["step"] + 1,
            float(g["betas"][0]),
            float(g["betas"][1]),
            float(g["eps"]),
        )
        by_kind.setdefault(key, []).append(m)
    plans = optimizer.__dict__.setdefault(_PLANS, {})
    stochastic = bool(optimizer.bf16_stochastic_round)
    stepped = []
    for (dense, dtype, step, b1, b2, eps), part in by_kind.items():
        # weights whose step counts drifted apart (a weight without a gradient on some steps) split into parts
        # with the same kind: key by membership so each part keeps its plan instead of rebuilding every step
        plan_key = (dense, dtype, b1, b2, eps, tuple(id(m[2]) for m in part))
        plan = plans.get(plan_key)
        if plan is None or not _plan_ok(plan, part) or plan.slots != [index[m[0]] for m in part]:
            # one launch reads the first weight's maps: compare on build
            if not dense and any(
                not torch.equal(m[4]["m_qmap"], part[0][4]["m_qmap"])
                or not torch.equal(m[4]["v_qmap"], part[0][4]["v_qmap"])
                for m in part[1:]
            ):
                continue
            plan = kernels.TorchaoMultiTensorPlan4bit(
                [m[2] for m in part], [m[4] for m in part], [index[m[0]] for m in part], dense
            )
            plan.members = [(m[2], _ptrs(m[2], m[4])) for m in part]
            plan.slots = [index[m[0]] for m in part]
            if len(plans) >= 16:
                plans.clear()
            plans[plan_key] = plan
            STATS["plan_builds"] += 1
        # torchao: 1 - beta ** step and its square root in float32 (step is a float32 tensor)
        t = torch.tensor(float(step), dtype = torch.float32)
        bc1 = 1 - b1**t
        bc2 = 1 - b2**t
        try:
            plan.set_grads([m[2].grad for m in part])
            seed = None
            if stochastic and dtype is torch.bfloat16:
                # default generator: the Trainer seeds it per step, so resumes draw the same bits
                seed = int(torch.randint(0, 2**31 - 1, ()).item())
            plan.launch(
                b1,
                b2,
                eps,
                float(bc1),
                float(bc2.sqrt()),
                lrs,
                lrwds,
                seed,
            )
            from ..kernels.adam8bit_blockwise import bump_versions

            bump_versions([m[2] for m in part])  # raw-pointer writes, as an in-place op
        except Exception as error:
            plans.clear()
            if not _triton_failed(error) or stepped:
                raise
            return []
        for m in part:
            m[3]["step"] += 1
        stepped.extend(m[2] for m in part)
    return stepped


def fast_torchao_4bit_step(optimizer):
    """Hook torchao's 4-bit Adam/AdamW step; True if hooked. Call before an LR scheduler wraps optimizer.step,
    after torchao_chunked_step.chunk_torchao_low_bit_step (its chunked step then covers the rest)."""
    if optimizer is None or not _is_torchao_4bit(optimizer) or optimizer.__dict__.get(_MARK):
        return False
    if int(getattr(optimizer, "block_size", 0)) != _BLOCK:
        return False
    hooked = getattr(type(optimizer), "step", None)
    raw = getattr(hooked, "__wrapped__", None)
    profile_hook_step = getattr(torch.optim.Optimizer, "profile_hook_step", None)
    if raw is None or profile_hook_step is None:
        return False
    rest = optimizer.__dict__.get(_CHUNKED_FN)
    if "step" in vars(optimizer) and rest is None:
        return False  # someone else's instance step
    if rest is None:
        rest = raw

    def step(self, closure = None):
        if torch.compiler.is_compiling():
            return raw(self, closure)
        if not _enabled():
            STATS["torchao_steps"] += 1
            return rest(self, closure)
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        with torch.no_grad():
            stepped = _fast_step(self)
        if not stepped:
            STATS["torchao_steps"] += 1
            rest(self, None)
            return loss
        STATS["fast_steps"] += 1
        STATS["fast_weights"] = len(stepped)
        grads = [p.grad for p in stepped]
        for p in stepped:
            p.grad = None
        try:
            rest(self, None)  # torchao's loop steps the rest; it skips a weight without a gradient
        finally:
            for p, g in zip(stepped, grads):
                p.grad = g
        return loss

    optimizer.step = types.MethodType(profile_hook_step(step), optimizer)
    optimizer.__dict__[_MARK] = True
    # Unhooked, for chunked state offload: its per-chunk calls must not rerun the step hooks.
    optimizer.__dict__[_MARK + "_step"] = step
    return True


def reference_step(p, g, view, lr, lrwd, b1, b2, eps, bc1, sqrt_bc2):
    """The kernel's arithmetic in torch (float32 weight, round to nearest): a reference for tests."""
    mq, vq = view["m_qmap"].float(), view["v_qmap"].float()

    def unpack(codes, scale, qmap):
        c = torch.stack([codes >> 4, codes & 15], -1).view(-1).long()
        return (qmap[c].view(-1, _BLOCK) * scale.view(-1, 1)).view(-1)

    def pack(x, qmap):
        x = x.view(-1, _BLOCK)
        scale = x.abs().amax(-1).clip(1e-12)
        y = (x / scale.view(-1, 1)).view(-1)
        c = torch.where(y >= qmap[8], 8, 0)
        for k in (4, 2, 1):
            c = c + torch.where(y >= qmap[c + k], k, 0)
        up = (c + 1).clip(max = 15)
        c = torch.where(y - qmap[c] >= (qmap[up] - qmap[c]) * 0.5, up, c).to(torch.uint8)
        return (c[::2] << 4) | c[1::2], scale

    gf = g.float().view(-1)
    m = unpack(view["m_codes"], view["m_scale"], mq).lerp(gf, 1 - b1)
    v = unpack(view["v_codes"], view["v_scale"], vq).lerp(gf.square(), 1 - b2)
    pf = p.float().view(-1)
    pf = pf - lrwd * pf
    pf = pf - lr * (m / bc1) / (v.sqrt() / sqrt_bc2 + eps)
    p.view(-1).copy_(pf)
    for key, x, qmap in (("m", m, mq), ("v", v, vq)):
        codes, scale = pack(x, qmap)
        view[key + "_codes"].copy_(codes)
        view[key + "_scale"].copy_(scale)
