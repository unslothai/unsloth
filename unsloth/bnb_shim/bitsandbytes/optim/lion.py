# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""bitsandbytes Lion (plain, 8-bit, 32-bit, paged) for Unsloth's bitsandbytes stand-in, with
bitsandbytes' constructor signatures and defaults. All are Optimizer1State("lion"). Paged variants
keep their state in ordinary device memory here (see optimizer.py)."""

from .optimizer import Optimizer1State

__all__ = ["Lion", "Lion8bit", "Lion32bit", "PagedLion", "PagedLion8bit", "PagedLion32bit"]


class Lion(Optimizer1State):
    def __init__(
        self,
        params,
        lr = 1e-4,
        betas = (0.9, 0.99),
        weight_decay = 0,
        optim_bits = 32,
        args = None,
        min_8bit_size = 4096,
        is_paged = False,
    ):
        super().__init__(
            "lion", params, lr, betas, 0.0, weight_decay, optim_bits, args, min_8bit_size,
            is_paged = is_paged,
        )  # fmt: skip


class Lion8bit(Optimizer1State):
    def __init__(
        self,
        params,
        lr = 1e-4,
        betas = (0.9, 0.99),
        weight_decay = 0,
        args = None,
        min_8bit_size = 4096,
        is_paged = False,
    ):
        super().__init__(
            "lion", params, lr, betas, 0.0, weight_decay, 8, args, min_8bit_size,
            is_paged = is_paged,
        )  # fmt: skip


class Lion32bit(Optimizer1State):
    def __init__(
        self,
        params,
        lr = 1e-4,
        betas = (0.9, 0.99),
        weight_decay = 0,
        args = None,
        min_8bit_size = 4096,
        is_paged = False,
    ):
        super().__init__(
            "lion", params, lr, betas, 0.0, weight_decay, 32, args, min_8bit_size,
            is_paged = is_paged,
        )  # fmt: skip


class PagedLion(Optimizer1State):
    def __init__(
        self,
        params,
        lr = 1e-4,
        betas = (0.9, 0.99),
        weight_decay = 0,
        optim_bits = 32,
        args = None,
        min_8bit_size = 4096,
    ):
        super().__init__(
            "lion", params, lr, betas, 0.0, weight_decay, optim_bits, args, min_8bit_size,
            is_paged = True,
        )  # fmt: skip


class PagedLion8bit(Optimizer1State):
    def __init__(
        self,
        params,
        lr = 1e-4,
        betas = (0.9, 0.99),
        weight_decay = 0,
        args = None,
        min_8bit_size = 4096,
    ):
        super().__init__(
            "lion", params, lr, betas, 0.0, weight_decay, 8, args, min_8bit_size, is_paged = True
        )


class PagedLion32bit(Optimizer1State):
    def __init__(
        self,
        params,
        lr = 1e-4,
        betas = (0.9, 0.99),
        weight_decay = 0,
        args = None,
        min_8bit_size = 4096,
    ):
        super().__init__(
            "lion", params, lr, betas, 0.0, weight_decay, 32, args, min_8bit_size, is_paged = True
        )
