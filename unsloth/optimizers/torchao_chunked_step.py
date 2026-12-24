# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Step torchao's 4-bit Adam / AdamW on large weights in row chunks.

torchao's compiled 4-bit step holds float32 copies of weight, gradient and both moments at once (~24 bytes per
element): on a 150k-vocabulary embedding that sets the run's peak. Row slices at state block boundaries run the same
function on one chunk at a time: the state comes out identical, a bfloat16 weight within one rounding step (Inductor
fuses the two shapes differently).
UNSLOTH_TORCHAO_CHUNKED_STEP=0 turns it off; UNSLOTH_TORCHAO_CHUNK_ELEMENTS sets the chunk size.
"""

import inspect
import math
import os
import sys
import types

import torch

__all__ = ["chunk_torchao_low_bit_step", "STATS"]

STATS = {"chunked_params": 0, "chunk_calls": 0}
_MARK = "_unsloth_torchao_chunked_step"
CHUNK_ELEMENTS = 1 << 24
_SIGNATURE = (
    "p",
    "grad",
    "step",
    "exp_avg",
    "exp_avg_sq",
    "max_exp_avg_sq",
    "lr",
    "beta1",
    "beta2",
    "weight_decay",
    "eps",
    "IS_ADAMW",
    "BF16_STOCHASTIC_ROUND",
)


def _enabled():
    value = os.environ.get("UNSLOTH_TORCHAO_CHUNKED_STEP", "1").strip().lower()
    return value not in ("0", "false", "no", "off")


def _chunk_elements():
    try:
        value = int(os.environ.get("UNSLOTH_TORCHAO_CHUNK_ELEMENTS", CHUNK_ELEMENTS))
    except ValueError:
        value = CHUNK_ELEMENTS
    return max(value, 1)


def _single_param_adam(optimizer):
    module = sys.modules.get(type(optimizer).__module__)
    if module is None or not type(optimizer).__module__.startswith("torchao."):
        return None
    # Only the 4-bit state: torchao's 8-bit / fp8 steps fuse to ~0 bytes of temporaries, chunking would only cost.
    four_bit = tuple(
        c
        for c in (getattr(module, n, None) for n in ("Adam4bit", "AdamW4bit"))
        if isinstance(c, type)
    )
    fn = getattr(module, "single_param_adam", None)
    if not four_bit or fn is None or not isinstance(optimizer, four_bit):
        return None
    if not all(
        hasattr(optimizer, name)
        for name in ("_new_buffer", "is_adamw", "bf16_stochastic_round", "block_size")
    ):
        return None
    try:
        if tuple(inspect.signature(fn).parameters) != _SIGNATURE:
            return None
    except (TypeError, ValueError):
        return None
    return fn


def _rows_per_chunk(p, block_size, limit):
    """Rows per slice: at most `limit` elements, a multiple of the state's block size; 0 = do not chunk."""
    if p.dim() < 2 or p.numel() <= limit or not p.is_contiguous():
        return 0
    row = math.prod(p.shape[1:])
    step = block_size // math.gcd(row, block_size)  # rows whose elements fill whole blocks
    rows = (max(limit // row, 1) // step) * step
    if rows <= 0 or rows >= p.shape[0] or (p.shape[0] * row) % block_size:
        return 0
    return rows


def _detached_copy(state):
    """torch.compile rejects a state subclass whose inner tensors view a larger buffer: step a copy, write it back."""
    if state is None or type(state) is torch.Tensor:
        return state, None
    names, context = state.__tensor_flatten__()
    inner = {name: getattr(state, name).clone() for name in names}
    copy = type(state).__tensor_unflatten__(inner, context, state.shape, state.stride())

    def write_back():
        for name in names:
            getattr(state, name).copy_(inner[name])

    return copy, write_back


def _is_plain(t):
    return type(t) is torch.Tensor or isinstance(t, torch.nn.Parameter)


def chunk_torchao_low_bit_step(optimizer):
    if optimizer is None or not _enabled() or getattr(optimizer, _MARK, False):
        return False
    fn = _single_param_adam(optimizer)
    if fn is None:
        return False
    hooked = getattr(type(optimizer), "step", None)
    raw = getattr(hooked, "__wrapped__", None)
    profile_hook_step = getattr(torch.optim.Optimizer, "profile_hook_step", None)
    # torch's hook wrapper around torchao's step, so the pre-hooks run before any chunk is stepped.
    if "step" in vars(optimizer) or raw is None or profile_hook_step is None:
        return False

    def original(closure):
        return raw(optimizer, closure)

    compiled = torch.compile(fn, fullgraph = True, dynamic = False)

    def chunked(self, group, p, grad, rows):
        state = self.state[p]
        if len(state) == 0:
            state["step"] = torch.tensor(0.0)
            state["exp_avg"] = self._new_buffer(p, True)
            state["exp_avg_sq"] = self._new_buffer(p, False)
            if group["amsgrad"]:
                state["max_exp_avg_sq"] = self._new_buffer(p, False)
        state["step"] += 1
        if not isinstance(group["lr"], torch.Tensor):
            raise RuntimeError(
                "lr was changed to a non-Tensor object. If you want to update lr, please use "
                "optim.param_groups[0]['lr'].fill_(new_lr)"
            )
        weight = p.detach()
        maximum = state.get("max_exp_avg_sq", None)
        rounding = bool(self.bf16_stochastic_round) and p.dtype is torch.bfloat16
        for start in range(0, p.shape[0], rows):
            end = min(start + rows, p.shape[0])
            moments = [
                _detached_copy(None if s is None else s[start:end])
                for s in (state["exp_avg"], state["exp_avg_sq"], maximum)
            ]
            compiled(
                weight[start:end],
                grad[start:end],
                state["step"],
                moments[0][0],
                moments[1][0],
                moments[2][0],
                group["lr"],
                group["betas"][0],
                group["betas"][1],
                group["weight_decay"],
                group["eps"],
                self.is_adamw,
                rounding,
            )
            for _, write_back in moments:
                if write_back is not None:
                    write_back()
            STATS["chunk_calls"] += 1
        STATS["chunked_params"] += 1

    def step(self, closure = None):
        if closure is not None:
            return original(closure)
        limit = _chunk_elements()
        large = []
        for group in self.param_groups:
            for p in group["params"]:
                grad = p.grad
                if grad is None or grad.is_sparse or not _is_plain(p) or not _is_plain(grad):
                    continue
                if grad.shape != p.shape or not grad.is_contiguous():
                    continue
                rows = _rows_per_chunk(p, self.block_size, limit)
                if rows:
                    large.append((group, p, grad, rows))
        if not large:
            return original(closure)
        with torch.no_grad(), torch._dynamo.utils.disable_cache_limit():
            for group, p, grad, rows in large:
                chunked(self, group, p, grad, rows)
        # torchao's own loop steps the rest; it skips a weight without a gradient.
        for _, p, _, _ in large:
            p.grad = None
        try:
            return original(closure)
        finally:
            for _, p, grad, _ in large:
                p.grad = grad

    optimizer.step = types.MethodType(profile_hook_step(step), optimizer)
    setattr(optimizer, _MARK, True)
    # Unhooked, for chunked state offload: accelerate swaps the instance step (no __wrapped__) under a GradScaler.
    optimizer.__dict__[_MARK + "_fn"] = step
    return True
