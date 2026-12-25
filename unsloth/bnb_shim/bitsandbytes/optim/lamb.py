# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""LAMB (plain, 8-bit, 32-bit) with bitsandbytes' signatures: Adam whose step is scaled down until its norm is at most
max_unorm times the weight's. bitsandbytes builds LAMB8bit but has no CUDA kernel for its 8-bit state; here it runs the
32-bit rule on 8-bit moments."""

import torch

from ._one_state import notice_ignored, step_all, step_one
from .optimizer import Optimizer2State

__all__ = ["LAMB", "LAMB8bit", "LAMB32bit"]


class _LAMBBase(Optimizer2State):
    _NAMES = ("lamb",)

    def _build(
        self,
        params,
        lr,
        bias_correction,
        betas,
        eps,
        weight_decay,
        amsgrad,
        adam_w_mode,
        optim_bits,
        args,
        min_8bit_size,
        max_unorm,
        legacy,
    ):
        notice_ignored(
            type(self).__name__,
            bias_correction = (bias_correction, True),
            amsgrad = (amsgrad, False),
            adam_w_mode = (adam_w_mode, True),
        )
        Optimizer2State.__init__(
            self, "lamb", params, lr, betas, eps, weight_decay, optim_bits, args, min_8bit_size,
            max_unorm = max_unorm, **legacy,
        )  # fmt: skip

    @torch._disable_dynamo
    @torch.no_grad()
    def update_step(self, group, p, gindex, pindex):
        from ._one_state_lamb_torch import lamb_torch
        step_one(self, group, p, gindex, pindex, ("state1", "state2"), lamb_torch)

    @classmethod
    def _steps_all(cls):
        return (
            cls.update_step is _LAMBBase.update_step
            and cls.init_state is Optimizer2State.init_state
            and cls.get_config is Optimizer2State.get_config
        )

    def _step_all(self):
        return step_all(self)


class LAMB(_LAMBBase):
    def __init__(
        self,
        params,
        lr = 1e-3,
        bias_correction = True,
        betas = (0.9, 0.999),
        eps = 1e-8,
        weight_decay = 0,
        amsgrad = False,
        adam_w_mode = True,
        optim_bits = 32,
        args = None,
        min_8bit_size = 4096,
        max_unorm = 1.0,
        **legacy,
    ):
        self._build(
            params, lr, bias_correction, betas, eps, weight_decay, amsgrad, adam_w_mode, optim_bits, args,
            min_8bit_size, max_unorm, legacy,
        )  # fmt: skip


class LAMB8bit(_LAMBBase):
    def __init__(
        self,
        params,
        lr = 1e-3,
        bias_correction = True,
        betas = (0.9, 0.999),
        eps = 1e-8,
        weight_decay = 0,
        amsgrad = False,
        adam_w_mode = True,
        args = None,
        min_8bit_size = 4096,
        max_unorm = 1.0,
        **legacy,
    ):
        if amsgrad:
            raise ValueError("LAMB8bit does not support amsgrad=True")
        if max_unorm != 1.0:
            raise ValueError(
                "LAMB8bit only supports max_unorm=1.0 (default value for compatibility)"
            )
        self._build(
            params, lr, bias_correction, betas, eps, weight_decay, amsgrad, adam_w_mode, 8, args,
            min_8bit_size, max_unorm, legacy,
        )  # fmt: skip


class LAMB32bit(_LAMBBase):
    def __init__(
        self,
        params,
        lr = 1e-3,
        bias_correction = True,
        betas = (0.9, 0.999),
        eps = 1e-8,
        weight_decay = 0,
        amsgrad = False,
        adam_w_mode = True,
        args = None,
        min_8bit_size = 4096,
        max_unorm = 1.0,
        **legacy,
    ):
        self._build(
            params, lr, bias_correction, betas, eps, weight_decay, amsgrad, adam_w_mode, 32, args,
            min_8bit_size, max_unorm, legacy,
        )  # fmt: skip
