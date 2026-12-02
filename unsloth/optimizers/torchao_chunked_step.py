# Unsloth - 2x faster, 60% less VRAM LLM training and finetuning
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Step torchao's low-bit Adam / AdamW (optim="adamw_torch_4bit" / "adamw_torch_8bit" / fp8) on large weights in
row chunks.

torchao steps each weight with one compiled call that holds float32 copies of the weight, the gradient and both
moments at once: about 24 bytes per element for the 4-bit state and 8 for the 8-bit one. On the embedding of a
150k-vocabulary model that is several GiB at the optimizer step, above the forward / backward peak (Qwen3-1.7B full
finetuning: 7.3 GiB on top of 8.1 GiB resident). Stepping that weight in row slices runs the same function on views of
the weight, gradient and state (torchao's state subclasses slice along the first dimension without a copy, at block
boundaries; each chunk's state is stepped as a contiguous copy and written back), so the update is elementwise identical and the temporaries shrink to one chunk.

Weights under CHUNK_ELEMENTS are left to torchao's own loop. UNSLOTH_TORCHAO_CHUNKED_STEP=0 turns this off;
UNSLOTH_TORCHAO_CHUNK_ELEMENTS sets the chunk size. A torchao whose step or state layout differs from the one
below is left untouched.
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
    """torchao's per-weight step function, when the optimizer is torchao's _AdamBase with the known signature."""
    module = sys.modules.get(type(optimizer).__module__)
    if module is None or not type(optimizer).__module__.startswith("torchao."):
        return None
    base = getattr(module, "_AdamBase", None)
    fn = getattr(module, "single_param_adam", None)
    if base is None or fn is None or not isinstance(optimizer, base):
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
    """A torchao state slice as its own tensor (inner tensors copied), and how to write it back.

    torch.compile cannot take a state subclass whose inner tensors are views of a larger buffer, so each chunk
    steps a contiguous copy of its slice (a few MiB for the 4-bit state) that is copied back afterwards."""
    if state is None or type(state) is torch.Tensor:
        return state, None
    names, context = state.__tensor_flatten__()
    inner = {name: getattr(state, name).clone() for name in names}
    copy = type(state).__tensor_unflatten__(inner, context, state.shape, state.stride())

    def write_back():
        for name in names:
            target = getattr(state, name)
            if target.data_ptr() != inner[name].data_ptr():
                target.copy_(inner[name])

    return copy, write_back


def _is_plain(t):
    return type(t) is torch.Tensor or isinstance(t, torch.nn.Parameter)


def chunk_torchao_low_bit_step(optimizer):
    """Make a torchao low-bit Adam / AdamW step its large weights in row chunks. True if installed."""
    if optimizer is None or not _enabled() or getattr(optimizer, _MARK, False):
        return False
    fn = _single_param_adam(optimizer)
    if fn is None:
        return False
    original = optimizer.step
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
        with torch._dynamo.utils.disable_cache_limit():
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

    optimizer.step = types.MethodType(step, optimizer)
    setattr(optimizer, _MARK, True)
    return True
