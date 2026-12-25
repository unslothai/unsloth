# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""RMSprop (plain, 8-bit, 32-bit) with bitsandbytes' signatures."""

from ._one_state import OneState, notice_ignored

__all__ = ["RMSprop", "RMSprop8bit", "RMSprop32bit"]


class _RMSpropBase(OneState):
    _NAMES = ("rmsprop",)
    _TORCH_STATE = "square_avg"
    _TORCH_BETAS = ("alpha", "momentum")

    def _build(
        self,
        params,
        lr,
        alpha,
        eps,
        weight_decay,
        momentum,
        centered,
        optim_bits,
        args,
        min_8bit_size,
        legacy,
    ):
        if alpha == 0:
            raise NotImplementedError("RMSprop with alpha==0.0 is not supported!")
        if centered:
            raise NotImplementedError("Centered RMSprop is not supported!")
        notice_ignored(type(self).__name__, momentum = (momentum, 0))
        OneState.__init__(
            self, "rmsprop", params, lr, (alpha, momentum), eps, weight_decay, optim_bits, args, min_8bit_size,
            **legacy,
        )  # fmt: skip


class RMSprop(_RMSpropBase):
    def __init__(
        self,
        params,
        lr = 1e-2,
        alpha = 0.99,
        eps = 1e-8,
        weight_decay = 0,
        momentum = 0,
        centered = False,
        optim_bits = 32,
        args = None,
        min_8bit_size = 4096,
        **legacy,
    ):
        self._build(
            params, lr, alpha, eps, weight_decay, momentum, centered, optim_bits, args, min_8bit_size, legacy
        )  # fmt: skip


class RMSprop8bit(_RMSpropBase):
    def __init__(
        self,
        params,
        lr = 1e-2,
        alpha = 0.99,
        eps = 1e-8,
        weight_decay = 0,
        momentum = 0,
        centered = False,
        args = None,
        min_8bit_size = 4096,
        **legacy,
    ):
        self._build(
            params, lr, alpha, eps, weight_decay, momentum, centered, 8, args, min_8bit_size, legacy
        )  # fmt: skip


class RMSprop32bit(_RMSpropBase):
    def __init__(
        self,
        params,
        lr = 1e-2,
        alpha = 0.99,
        eps = 1e-8,
        weight_decay = 0,
        momentum = 0,
        centered = False,
        args = None,
        min_8bit_size = 4096,
        **legacy,
    ):
        self._build(
            params, lr, alpha, eps, weight_decay, momentum, centered, 32, args, min_8bit_size, legacy
        )  # fmt: skip
