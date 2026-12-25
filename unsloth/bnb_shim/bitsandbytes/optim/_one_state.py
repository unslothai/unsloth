# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Shared step of SGD, RMSprop, Adagrad, LARS (Optimizer1State) and LAMB: Unsloth's Triton kernels, or torch on CPU
tensors. State names and layout are bitsandbytes', so checkpoints move both ways."""

import functools

import torch

from .optimizer import (
    _KERNELS,
    Optimizer1State,
    _check_dtypes,
    _flat_state,
    _kernel_route,
    _multi_tensor_wanted,
    _overlapping,
    _python_lr,
    _refuse_unsupported,
    _triton_failed,
    _triton_kernels,
)

_NOTICED = set()


def notice_ignored(name, **values):
    """One line, once, for each argument bitsandbytes accepts and never reads."""
    for key, (value, default) in values.items():
        if value != default and (name, key) not in _NOTICED:
            _NOTICED.add((name, key))
            print(f"Unsloth: `{name}` ignores {key} = {value!r}, as bitsandbytes does.")


def kernels_for(p):
    if _triton_kernels(p.device) is None or not _kernel_route(p.device, p.dtype):
        return None
    if _KERNELS.get("one_state_lamb") is None:
        try:
            from unsloth.kernels import one_state_lamb_8bit
            _KERNELS["one_state_lamb"] = one_state_lamb_8bit
        except Exception as error:
            _triton_failed(error)
            return None
    return _KERNELS["one_state_lamb"]


def _config(optimizer, group, p, gindex, pindex):
    config = optimizer.get_config(gindex, pindex, group)
    _refuse_unsupported(config, optimizer)
    _check_dtypes(optimizer.optimizer_name, p, p.grad)
    return config


def _scalars(config):
    betas = config["betas"]
    return (_python_lr(config["lr"]), betas[0], betas[1], config["eps"], config["weight_decay"])


def _fits(p, state):
    """The kernels address plain contiguous weights, gradients and state of one size on one GPU."""
    n, state1 = p.numel(), state["state1"]
    eight = state1.dtype == torch.uint8
    sizes = {k: n for k in ("state1", "state2")}
    sizes.update({k: -(n // -256) for k in ("absmax1", "absmax2")}, unorm_vec = 1)
    return (
        n > 0
        and (eight or state1.dtype == torch.float32)
        and type(p) in (torch.nn.Parameter, torch.Tensor)
        and type(p.grad) is torch.Tensor
        and p.grad.layout == torch.strided
        and p.grad.device == p.device
        and p.grad.numel() == n
        and p.is_contiguous()
        and p.grad.is_contiguous()
        and all(
            state[k].device == p.device and state[k].numel() == size and state[k].is_contiguous()
            for k, size in sizes.items()
            if k in state
        )
    )


def _launch(optimizer, plans, key, kernels, members, signature, scalars, max_unorm):
    """One step of members [(weight, state, slot)] through the plan kept under `key`."""
    plan = plans.get(key)
    if plan is None or plan.signature != signature:
        plan = plans[key] = kernels.StepPlan(optimizer.optimizer_name, members, signature)
    weights = [p for p, _, _ in members]
    try:
        plan.launch(weights, [p.grad for p in weights], scalars, max_unorm)
    except BaseException:
        del plans[key]  # its step counts are unknown now
        raise
    for _, state, _ in members:
        state["step"] += 1


def _share_codes(optimizer, state):
    """A loaded checkpoint holds one copy of the codes per weight: use one per device. False: they differ."""
    shared = optimizer.__dict__.setdefault("_unsloth_codes", {})
    for key, name in (("qmap1", "dynamic"), ("qmap2", "udynamic")):
        if key not in state:
            continue
        at = (name, state[key].device)
        if at not in shared:
            if name not in optimizer.name2qmap:
                optimizer.fill_qmap()
            shared[at] = optimizer.name2qmap[name].to(at[1])
        if state[key] is not shared[at]:
            if not torch.equal(state[key], shared[at]):
                return False
            state[key] = shared[at]
    return True


def step_all(optimizer):
    """Every weight of the step in one launch per (device, weight dtype, state kind); without Triton, small weights of
    a one-state optimizer side by side. False, with nothing changed: a weight does not fit, and each one takes
    update_step in order."""
    cls = type(optimizer)
    if (
        not _multi_tensor_wanted()
        or torch.compiler.is_compiling()
        or any(k in vars(optimizer) for k in ("update_step", "init_state", "get_config"))
        or not cls._steps_all()
    ):
        return False
    active = [
        (gindex, pindex, group, p)
        for gindex, group in enumerate(optimizer.param_groups)
        for pindex, p in enumerate(group["params"])
        if p.grad is not None
    ]
    kernels = {}
    for *_, p in active:
        kind = (p.device, p.dtype)
        if kind not in kernels:
            kernels[kind] = kernels_for(p) if p.is_cuda else None
    slots, parts, without = {}, {}, {}
    for gindex, pindex, group, p in active:
        state = optimizer.state[p]
        if len(state) == 0:
            optimizer.init_state(group, p, gindex, pindex)
        config = _config(optimizer, group, p, gindex, pindex)
        max_unorm = config["max_unorm"]
        if (
            not _fits(p, state)
            or not _share_codes(optimizer, state)
            or (max_unorm > 0.0 and "unorm_vec" not in state)
        ):
            return False
        scalars = _scalars(config)
        # a weight whose own override differs from its param group takes a slot of its own
        slot = slots.setdefault(gindex, (len(slots), scalars))
        if slot[1] != scalars:
            slot = slots.setdefault((gindex, pindex), (len(slots), scalars))
        if kernels[p.device, p.dtype] is None:
            key = (p.device, p.dtype, state["state1"].dtype, max_unorm, state["step"], scalars)
            without.setdefault(key, []).append((p, state, None))
            continue
        key = (p.device, p.dtype, state["state1"].dtype, max_unorm, slot[0] // _SLOTS)
        parts.setdefault(key, []).append((p, state, slot[0] % _SLOTS))
    values = [scalars for _, scalars in slots.values()]
    plans = optimizer.__dict__.setdefault("_unsloth_step_plans", {})
    signatures = {k: kernels[k[:2]].StepPlan.sign(m) for k, m in parts.items()}
    if without or {k: plan.signature for k, plan in plans.items()} != signatures:
        # these weights step at the same time: none may share memory with another
        if _overlapping([p for *_, p in active]):
            return False
        for key in set(plans) - set(parts):
            del plans[key]
    left = list(parts.items())
    while left:
        key, members = left[0]
        first = key[-1] * _SLOTS
        try:
            _launch(
                optimizer, plans, key, kernels[key[:2]], members, signatures[key],
                values[first : first + _SLOTS], key[3],
            )  # fmt: skip
        except Exception as error:
            if not _triton_failed(error):
                raise
            break
        left.pop(0)
    left += _side_by_side_steps(optimizer, without)
    rest = {id(p) for _, members in left for p, _, _ in members}
    for gindex, pindex, group, p in active:
        if id(p) in rest:
            optimizer.update_step(group, p, gindex, pindex)
    return True


def _side_by_side_steps(optimizer, parts):
    """Step the small weights without Triton; returns the parts left for update_step."""
    from ._one_state_lamb_torch import one_state_many_torch

    left = []
    for key, members in parts.items():
        *_, max_unorm, step, scalars = key
        if max_unorm > 0.0 or optimizer.optimizer_name == "lamb" or len(members) == 1:
            left.append((key, members))  # a norm per weight
            continue
        weights = [(p, p.grad, state) for p, state, _ in members]
        one_state_many_torch(optimizer.optimizer_name, weights, step + 1, *scalars)
        for _, state, _ in members:
            state["step"] += 1
    return left


_SLOTS = 4  # param groups one launch takes (MAX_GROUPS of the kernels)


def step_one(optimizer, group, p, gindex, pindex, keys, on_torch):
    """bitsandbytes' update_step: contiguous tensors, the config, the update, the step count."""
    p.data = p.data.contiguous()
    p.grad = p.grad.contiguous()
    state = optimizer.state[p]
    for key in keys:
        if not state[key].is_contiguous():
            state[key] = _flat_state(state[key], p)
    config = _config(optimizer, group, p, gindex, pindex)
    max_unorm = config["max_unorm"]
    if max_unorm > 0.0 and "unorm_vec" not in state:
        state["unorm_vec"] = torch.zeros((1,), dtype = torch.float32, device = p.device)
    scalars = _scalars(config)
    kernels = kernels_for(p) if _fits(p, state) else None
    if kernels is not None:
        plans = optimizer.__dict__.setdefault("_unsloth_one_weight_plans", {})
        try:
            key = (p.data_ptr(), p.dtype, state["state1"].dtype)
            members = [(p, state, 0)]
            signature = kernels.StepPlan.sign(members)
            _launch(optimizer, plans, key, kernels, members, signature, [scalars], max_unorm)
            return
        except Exception as error:
            if not _triton_failed(error):
                raise
    state["step"] += 1
    on_torch(p, p.grad, state, state["step"], *scalars, max_unorm)


class OneState(Optimizer1State):
    # FSDP2 (fsdp2_bnb_optim.py) may step a local shard through init_state / update_step; LARS is refused by its name
    _unsloth_steps_any_tensor = True
    # torch.optim's name of the state and of the two betas: a checkpoint of the stand-in's former torch fallback
    _TORCH_STATE = "momentum_buffer"
    _TORCH_BETAS = ("momentum", "dampening")

    def init_state(self, group, p, gindex, pindex):
        super().init_state(group, p, gindex, pindex)
        if self.get_config(gindex, pindex, group)["max_unorm"] > 0.0:
            self.state[p]["unorm_vec"] = torch.zeros((1,), dtype = torch.float32, device = p.device)

    @torch._disable_dynamo
    @torch.no_grad()
    def update_step(self, group, p, gindex, pindex):
        from ._one_state_lamb_torch import one_state_torch
        on_torch = functools.partial(one_state_torch, self.optimizer_name)
        step_one(self, group, p, gindex, pindex, ("state1",), on_torch)

    @classmethod
    def _steps_all(cls):
        return (
            cls.update_step is OneState.update_step
            and cls.init_state is OneState.init_state
            and cls.get_config is Optimizer1State.get_config
        )

    def _step_all(self):
        return step_all(self)

    def load_state_dict(
        self,
        state_dict,
        move_to_device = True,
    ):
        super().load_state_dict(self._from_torch(state_dict), move_to_device = move_to_device)

    def _from_torch(self, saved):
        """A torch.optim checkpoint of the same rule as this optimizer's 32-bit state; any other one unchanged."""
        groups = saved["param_groups"]
        if len(groups) != len(self.param_groups) or any("betas" in g for g in groups):
            return saved
        new_groups = []
        for live, group in zip(self.param_groups, groups):
            new = {k: v for k, v in group.items() if k in live or k == "initial_lr"}
            new = {**live, **new, "params": group["params"]}
            new["betas"] = tuple(group.get(k, 0.0) for k in self._TORCH_BETAS)
            new_groups.append(new)
        state = {}
        for key, entry in saved["state"].items():
            moment = entry.get(self._TORCH_STATE)
            if moment is not None:
                # torch's SGD counts no steps; bitsandbytes' first one would drop the momentum
                step = int(entry.get("step", 1))
                state[key] = {"step": step, "state1": moment.float().contiguous()}
        return {**saved, "state": state, "param_groups": new_groups}
