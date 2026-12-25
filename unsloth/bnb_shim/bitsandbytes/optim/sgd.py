# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""SGD with momentum (plain, 8-bit, 32-bit) with bitsandbytes' signatures."""

from ._one_state import OneState, notice_ignored

__all__ = ["SGD", "SGD8bit", "SGD32bit"]


class _SGDBase(OneState):
    _NAMES = ("momentum",)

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
    ):
        if momentum == 0:
            raise NotImplementedError("SGD without momentum is not supported!")
        notice_ignored(type(self).__name__, dampening = (dampening, 0), nesterov = (nesterov, False))
        OneState.__init__(
            self, self._NAMES[0], params, lr, (momentum, dampening), 0.0, weight_decay, optim_bits, args,
            min_8bit_size, **legacy,
        )  # fmt: skip


class SGD(_SGDBase):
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
        **legacy,
    ):
        self._build(
            params, lr, momentum, dampening, weight_decay, nesterov, optim_bits, args, min_8bit_size, legacy,
        )  # fmt: skip


class SGD8bit(_SGDBase):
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
        **legacy,
    ):
        self._build(
            params, lr, momentum, dampening, weight_decay, nesterov, 8, args, min_8bit_size, legacy,
        )  # fmt: skip


class SGD32bit(_SGDBase):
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
        **legacy,
    ):
        self._build(
            params, lr, momentum, dampening, weight_decay, nesterov, 32, args, min_8bit_size, legacy,
        )  # fmt: skip
