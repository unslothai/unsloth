# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Shared step of SGD, RMSprop, Adagrad, LARS (Optimizer1State) and LAMB: Unsloth's Triton kernels, or torch on CPU
tensors. State names and layout are bitsandbytes', so checkpoints move both ways."""

import torch

from .optimizer import (
    _KERNELS,
    Optimizer1State,
    _check_dtypes,
    _flat_state,
    _kernel_route,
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


def begin_step(optimizer, group, p, gindex, pindex, keys):
    """What bitsandbytes' update_step does before its kernel: contiguous tensors, the config, the step count."""
    p.data = p.data.contiguous()
    p.grad = p.grad.contiguous()
    state = optimizer.state[p]
    for key in keys:
        if not state[key].is_contiguous():
            state[key] = _flat_state(state[key], p)
    config = optimizer.get_config(gindex, pindex, group)
    _refuse_unsupported(config, optimizer)
    _check_dtypes(optimizer.optimizer_name, p, p.grad)
    if config["max_unorm"] > 0.0 and "unorm_vec" not in state:
        state["unorm_vec"] = torch.zeros((1,), dtype = torch.float32, device = p.device)
    state["step"] += 1
    return state, config


def run_step(p, on_gpu, on_torch, args):
    kernels = kernels_for(p)
    if kernels is not None:
        try:
            getattr(kernels, on_gpu)(*args)
            return
        except Exception as error:
            # a dtype / layout the kernels do not take, or a kernel failure: torch ops; other errors re-raise
            if type(error).__name__ != "Adam8bitUnsupported" and not _triton_failed(error):
                raise
    on_torch(*args)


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

        state, config = begin_step(self, group, p, gindex, pindex, ("state1",))
        args = (self.optimizer_name, p, p.grad, state, state["step"], _python_lr(config["lr"]), config["betas"][0],
                config["eps"], config["weight_decay"], config["max_unorm"])  # fmt: skip
        run_step(p, "one_state_step", one_state_torch, args)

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
