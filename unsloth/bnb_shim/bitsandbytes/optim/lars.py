# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""LARS (plain, 8-bit, 32-bit) with bitsandbytes' signatures, and its PytorchLARS. bitsandbytes builds LARS8bit but has no
CUDA kernel for its 8-bit state; here it runs the 32-bit rule on 8-bit momentum."""

import torch

from ._one_state import OneState, notice_ignored

__all__ = ["LARS", "LARS8bit", "LARS32bit", "PytorchLARS"]


class _LARSBase(OneState):
    _NAMES = ("lars",)

    def _build(
        self,
        params,
        lr,
        momentum,
        dampening,
        weight_decay,
        nesterov,
        optim_bits,
        args,
        min_8bit_size,
        legacy,
        max_unorm,
    ):
        if momentum == 0:
            raise NotImplementedError("LARS without momentum is not supported!")
        notice_ignored(type(self).__name__, dampening = (dampening, 0), nesterov = (nesterov, False))
        OneState.__init__(
            self, self._NAMES[0], params, lr, (momentum, dampening), 0.0, weight_decay, optim_bits, args,
            min_8bit_size, **legacy,
        )  # fmt: skip
        if args is None:
            self.args.max_unorm = max_unorm


class LARS(_LARSBase):
    def __init__(
        self,
        params,
        lr,
        momentum = 0,
        dampening = 0,
        weight_decay = 0,
        nesterov = False,
        optim_bits = 32,
        args = None,
        min_8bit_size = 4096,
        max_unorm = 0.02,
        **legacy,
    ):
        self._build(
            params, lr, momentum, dampening, weight_decay, nesterov, optim_bits, args, min_8bit_size, legacy, max_unorm,
        )  # fmt: skip


class LARS8bit(_LARSBase):
    def __init__(
        self,
        params,
        lr,
        momentum = 0,
        dampening = 0,
        weight_decay = 0,
        nesterov = False,
        args = None,
        min_8bit_size = 4096,
        max_unorm = 0.02,
        **legacy,
    ):
        self._build(
            params, lr, momentum, dampening, weight_decay, nesterov, 8, args, min_8bit_size, legacy, max_unorm,
        )  # fmt: skip


class LARS32bit(_LARSBase):
    def __init__(
        self,
        params,
        lr,
        momentum = 0,
        dampening = 0,
        weight_decay = 0,
        nesterov = False,
        args = None,
        min_8bit_size = 4096,
        max_unorm = 0.02,
        **legacy,
    ):
        self._build(
            params, lr, momentum, dampening, weight_decay, nesterov, 32, args, min_8bit_size, legacy, max_unorm,
        )  # fmt: skip


class PytorchLARS(torch.optim.Optimizer):
    """bitsandbytes' reference LARS in torch: full precision state, float32 weights when max_unorm > 0."""

    def __init__(
        self,
        params,
        lr = 0.01,
        momentum = 0,
        dampening = 0,
        weight_decay = 0,
        nesterov = False,
        max_unorm = 0.02,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if momentum < 0.0:
            raise ValueError(f"Invalid momentum value: {momentum}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if nesterov and (momentum <= 0 or dampening != 0):
            raise ValueError("Nesterov momentum requires a momentum and zero dampening")
        defaults = dict(lr = lr, momentum = momentum, dampening = dampening, weight_decay = weight_decay,
                        nesterov = nesterov, max_unorm = max_unorm)  # fmt: skip
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            momentum, max_unorm = group["momentum"], group["max_unorm"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                update = p.grad
                if group["weight_decay"] != 0:
                    update = update.add(p, alpha = group["weight_decay"])
                if momentum != 0:
                    state = self.state[p]
                    buf = state.get("momentum_buffer")
                    if buf is None:
                        buf = state["momentum_buffer"] = update.detach().clone()
                    else:
                        buf.mul_(momentum).add_(update, alpha = 1 - group["dampening"])
                    update = update + buf * momentum if group["nesterov"] else buf
                scale = 1.0
                if max_unorm > 0.0:
                    assert p.dtype == torch.float32
                    limit, norm = max_unorm * torch.norm(p.detach()), torch.norm(update)
                    if norm > limit:
                        scale = limit / norm
                p.add_(update, alpha = -group["lr"] * scale)
        return loss
