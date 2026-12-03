# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""bitsandbytes AdEMAMix (plain, 8-bit, 32-bit, paged) for Unsloth's bitsandbytes stand-in, with
bitsandbytes' constructor signatures and defaults. All are Optimizer2State("ademamix") with
bitsandbytes' state: state1 [2, *shape] holds the fast and slow first moments (absmax1 [2, blocks]
for 8-bit state), state2 the second moment; t_alpha / t_beta3 warm alpha and beta3 up over the
first steps as bitsandbytes does. Paged variants keep their state in ordinary device memory here."""

import math

import torch

from .optimizer import Optimizer2State, _ademamix_update, _check_dtypes, _flat_state

__all__ = [
    "AdEMAMix",
    "AdEMAMix8bit",
    "AdEMAMix32bit",
    "PagedAdEMAMix",
    "PagedAdEMAMix8bit",
    "PagedAdEMAMix32bit",
]


class AdEMAMix(Optimizer2State):
    def __init__(
        self,
        params,
        lr = 1e-3,
        betas = (0.9, 0.999, 0.9999),
        alpha = 5.0,
        t_alpha = None,
        t_beta3 = None,
        eps = 1e-8,
        weight_decay = 1e-2,
        optim_bits = 32,
        min_8bit_size = 4096,
        is_paged = False,
    ):
        super().__init__(
            "ademamix",
            params = params,
            lr = lr,
            betas = betas,
            eps = eps,
            weight_decay = weight_decay,
            optim_bits = optim_bits,
            args = None,
            min_8bit_size = min_8bit_size,
            is_paged = is_paged,
            alpha = alpha,
            t_alpha = t_alpha,
            t_beta3 = t_beta3,
        )

    @torch.no_grad()
    def init_state(self, group, p, gindex, pindex):
        config = self.get_config(gindex, pindex, group)
        if config["optim_bits"] == 32:
            dtype = torch.float32
        elif config["optim_bits"] == 8:
            dtype = torch.uint8
        else:
            raise NotImplementedError(
                f"Amount of optimizer bits not supported: {config['optim_bits']}"
            )
        if p.numel() < config["min_8bit_size"]:
            dtype = torch.float32
        state = self.state[p]
        state["step"] = 0
        if dtype == torch.uint8:
            if "dynamic" not in self.name2qmap:
                self.fill_qmap()
            self.name2qmap["dynamic"] = state["qmap1"] = self.name2qmap["dynamic"].to(p.device)
            self.name2qmap["udynamic"] = state["qmap2"] = self.name2qmap["udynamic"].to(p.device)
            n = p.numel()
            blocks = (n // 256) + bool(n % 256)
            state["absmax1"] = torch.zeros((2, blocks), dtype = torch.float32, device = p.device)
            state["absmax2"] = torch.zeros((blocks,), dtype = torch.float32, device = p.device)
        state["state1"] = self._get_state_double_buffer(p, dtype = dtype)
        state["state2"] = self.get_state_buffer(p, dtype = dtype)

    @torch.no_grad()
    def update_step(self, group, p, gindex, pindex):
        config = self.get_config(gindex, pindex, group)
        if not config["t_alpha"] and not config["t_beta3"]:
            super().update_step(group, p, gindex, pindex)
            return
        p.data = p.data.contiguous()
        p.grad = p.grad.contiguous()
        state = self.state[p]
        grad = p.grad
        for key in ("state1", "state2"):
            if not state[key].is_contiguous():
                state[key] = _flat_state(state[key], p)
        _check_dtypes(self.optimizer_name, p, grad)
        state["step"] += 1
        step = state["step"]
        beta1, beta2, beta3 = config["betas"]
        alpha, t_alpha, t_beta3 = config["alpha"], config["t_alpha"], config["t_beta3"]
        # bitsandbytes' schedules, in Python floats
        alpha_t = min(step * alpha / t_alpha, alpha) if t_alpha else alpha
        if t_beta3:
            ln_beta1, ln_beta3 = math.log(beta1), math.log(beta3)
            step_scale = step / t_beta3
            beta3_t = min(
                math.exp(
                    (ln_beta1 * ln_beta3)
                    / (((1 - step_scale) * ln_beta3) + (step_scale * ln_beta1))
                ),
                beta3,
            )
        else:
            beta3_t = beta3
        _ademamix_update(p, grad, state, config, beta3_t, alpha_t)

    def _get_state_double_buffer(
        self,
        p,
        dtype = torch.float32,
    ):
        # Paged or not: ordinary memory on the parameter's device (see optimizer.py).
        return torch.zeros((2, *p.size()), dtype = dtype, device = p.device)


class AdEMAMix8bit(AdEMAMix):
    def __init__(
        self,
        params,
        lr = 1e-3,
        betas = (0.9, 0.999, 0.9999),
        alpha = 5.0,
        t_alpha = None,
        t_beta3 = None,
        eps = 1e-8,
        weight_decay = 1e-2,
        min_8bit_size = 4096,
        is_paged = False,
    ):
        super().__init__(
            params, lr = lr, betas = betas, alpha = alpha, t_alpha = t_alpha, t_beta3 = t_beta3,
            eps = eps, weight_decay = weight_decay, optim_bits = 8, min_8bit_size = min_8bit_size,
            is_paged = is_paged,
        )  # fmt: skip


class PagedAdEMAMix8bit(AdEMAMix8bit):
    def __init__(
        self,
        params,
        lr = 1e-3,
        betas = (0.9, 0.999, 0.9999),
        alpha = 5.0,
        t_alpha = None,
        t_beta3 = None,
        eps = 1e-8,
        weight_decay = 1e-2,
        min_8bit_size = 4096,
    ):
        super().__init__(
            params, lr = lr, betas = betas, alpha = alpha, t_alpha = t_alpha, t_beta3 = t_beta3,
            eps = eps, weight_decay = weight_decay, min_8bit_size = min_8bit_size, is_paged = True,
        )  # fmt: skip


class PagedAdEMAMix(AdEMAMix):
    def __init__(
        self,
        params,
        lr = 1e-3,
        betas = (0.9, 0.999, 0.9999),
        alpha = 5.0,
        t_alpha = None,
        t_beta3 = None,
        eps = 1e-8,
        weight_decay = 1e-2,
        optim_bits = 32,
        min_8bit_size = 4096,
    ):
        super().__init__(
            params, lr = lr, betas = betas, alpha = alpha, t_alpha = t_alpha, t_beta3 = t_beta3,
            eps = eps, weight_decay = weight_decay, optim_bits = optim_bits,
            min_8bit_size = min_8bit_size, is_paged = True,
        )  # fmt: skip


class AdEMAMix32bit(AdEMAMix):
    def __init__(
        self,
        params,
        lr = 1e-3,
        betas = (0.9, 0.999, 0.9999),
        alpha = 5.0,
        t_alpha = None,
        t_beta3 = None,
        eps = 1e-8,
        weight_decay = 1e-2,
        min_8bit_size = 4096,
        is_paged = False,
    ):
        super().__init__(
            params, lr = lr, betas = betas, alpha = alpha, t_alpha = t_alpha, t_beta3 = t_beta3,
            eps = eps, weight_decay = weight_decay, optim_bits = 32,
            min_8bit_size = min_8bit_size, is_paged = is_paged,
        )  # fmt: skip


class PagedAdEMAMix32bit(AdEMAMix32bit):
    def __init__(
        self,
        params,
        lr = 1e-3,
        betas = (0.9, 0.999, 0.9999),
        alpha = 5.0,
        t_alpha = None,
        t_beta3 = None,
        eps = 1e-8,
        weight_decay = 1e-2,
        min_8bit_size = 4096,
    ):
        super().__init__(
            params, lr = lr, betas = betas, alpha = alpha, t_alpha = t_alpha, t_beta3 = t_beta3,
            eps = eps, weight_decay = weight_decay, min_8bit_size = min_8bit_size, is_paged = True,
        )  # fmt: skip
