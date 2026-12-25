# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Adagrad (plain, 8-bit, 32-bit) with bitsandbytes' signatures."""

from ._one_state import OneState

__all__ = ["Adagrad", "Adagrad8bit", "Adagrad32bit"]


class _AdagradBase(OneState):
    _NAMES = ("adagrad",)
    _TORCH_STATE = "sum"
    _TORCH_BETAS = (None, None)  # always 0

    def _build(
        self,
        params,
        lr,
        lr_decay,
        weight_decay,
        initial_accumulator_value,
        eps,
        optim_bits,
        args,
        min_8bit_size,
        legacy,
    ):
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= weight_decay:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if initial_accumulator_value != 0.0:
            raise ValueError("Initial accumulator value != 0.0 not supported!")
        if lr_decay != 0.0:
            raise ValueError("Lr Decay != 0.0 not supported!")
        OneState.__init__(
            self, "adagrad", params, lr, (0.0, 0.0), eps, weight_decay, optim_bits, args, min_8bit_size, **legacy
        )  # fmt: skip


class Adagrad(_AdagradBase):
    def __init__(
        self,
        params,
        lr = 1e-2,
        lr_decay = 0,
        weight_decay = 0,
        initial_accumulator_value = 0,
        eps = 1e-10,
        optim_bits = 32,
        args = None,
        min_8bit_size = 4096,
        **legacy,
    ):
        self._build(
            params, lr, lr_decay, weight_decay, initial_accumulator_value, eps, optim_bits, args, min_8bit_size, legacy
        )  # fmt: skip


class Adagrad8bit(_AdagradBase):
    def __init__(
        self,
        params,
        lr = 1e-2,
        lr_decay = 0,
        weight_decay = 0,
        initial_accumulator_value = 0,
        eps = 1e-10,
        optim_bits = 8,
        args = None,
        min_8bit_size = 4096,
        **legacy,
    ):
        if optim_bits != 8:
            raise ValueError(
                "Adagrad8bit only supports optim_bits=8 (default value for compatibility)"
            )
        self._build(
            params, lr, lr_decay, weight_decay, initial_accumulator_value, eps, 8, args, min_8bit_size, legacy
        )  # fmt: skip


class Adagrad32bit(_AdagradBase):
    def __init__(
        self,
        params,
        lr = 1e-2,
        lr_decay = 0,
        weight_decay = 0,
        initial_accumulator_value = 0,
        eps = 1e-10,
        optim_bits = 32,
        args = None,
        min_8bit_size = 4096,
        **legacy,
    ):
        self._build(
            params, lr, lr_decay, weight_decay, initial_accumulator_value, eps, 32, args, min_8bit_size, legacy
        )  # fmt: skip
