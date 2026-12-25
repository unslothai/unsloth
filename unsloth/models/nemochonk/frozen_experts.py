# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""One autograd step for the routed experts while they are frozen and packed.

Backward needs only the rows, their routing and the gate_up output, so the activation's intermediates are never saved,
and a checkpoint replay can take the output of the first pass from host RAM (unsloth_zoo.kept_outputs).
UNSLOTH_NEMOCHONK_FROZEN_EXPERTS=0 turns it off."""

import functools
import os

import torch
import torch.nn.functional as F

__all__ = ["frozen_experts", "clamped_relu2_fwd", "clamped_relu2_bwd"]

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    @triton.jit
    def _clamped(X, rows, N, SCALE, INV, DT: tl.constexpr):  # dtype the clamp is rounded to
        x = tl.load(X + rows, mask = rows < N, other = 0.0).to(tl.float32)
        t = libdevice.tanh(x * INV)
        c = (SCALE * t).to(DT).to(tl.float32)
        return t, tl.where(c > 0, c, 0.0)

    @triton.jit(do_not_specialize = ["N"])
    def _forward_kernel(X, Y, N, SCALE, INV, BLOCK: tl.constexpr):  # values per program
        DT: tl.constexpr = Y.dtype.element_ty
        rows = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        t, c = _clamped(X, rows, N, SCALE, INV, DT)
        tl.store(Y + rows, (c * c).to(DT), mask = rows < N)

    @triton.jit(do_not_specialize = ["N"])
    def _backward_kernel(X, DY, DX, N, SCALE, INV, BLOCK: tl.constexpr):  # values per program
        DT: tl.constexpr = DX.dtype.element_ty
        rows = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        t, c = _clamped(X, rows, N, SCALE, INV, DT)
        dy = tl.load(DY + rows, mask = rows < N, other = 0.0).to(tl.float32)
        tl.store(DX + rows, (2.0 * dy * c * (1.0 - t * t)).to(DT), mask = rows < N)
except Exception:
    triton = None


def _reference(x, scale):
    acc = torch.float64 if x.dtype == torch.float64 else torch.float32
    t = torch.tanh(x.to(acc) / scale)
    return acc, t, F.relu((scale * t).to(x.dtype))


def _launch(kernel, out, *args, scale):
    with torch.cuda.device(out.device):
        n = out.numel()
        if n:
            kernel[(triton.cdiv(n, 4096),)](
                *args,
                out,
                n,
                float(scale),
                1.0 / float(scale),
                BLOCK = 4096,
                num_warps = 4,
                enable_fp_fusion = False,
            )
    return out


@functools.lru_cache(maxsize = None)
def _kernel_ok(index, dtype):
    """The kernels compile on this card and give the torch reference's values."""
    if (
        triton is None
        or torch.cuda.get_device_capability(index)[0] < 8
        or getattr(torch.version, "hip", None)
    ):
        return False
    try:
        x = torch.linspace(-60, 60, 8193, device = f"cuda:{index}").to(dtype)
        dy = torch.linspace(3, -2, 8193, device = x.device).to(dtype)
        fwd = _launch(_forward_kernel, torch.empty_like(x), x, scale = 16.0)
        bwd = _launch(_backward_kernel, torch.empty_like(x), x, dy, scale = 16.0)
        want = _backward_reference(dy, x, 16.0)
        return torch.equal(fwd, _forward_reference(x, 16.0)) and torch.allclose(
            bwd.float(), want.float(), rtol = 2 * torch.finfo(dtype).eps, atol = 1e-6
        )
    except torch.OutOfMemoryError:
        raise
    except Exception:
        return False


def _fused(x):
    return (
        x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16)
        and _kernel_ok(x.device.index or 0, x.dtype)
    )


def _forward_reference(x, scale):
    rows = _reference(x, scale)[2]
    return rows * rows


def _backward_reference(grad, x, scale):
    acc, t, rows = _reference(x, scale)
    return (2.0 * grad.to(acc) * rows.to(acc) * (1.0 - t * t)).to(x.dtype)


def clamped_relu2_fwd(x, scale):
    """relu(scale * tanh(x / scale)) ** 2, the clamp and the square rounded to x's dtype."""
    if _fused(x):
        return _launch(_forward_kernel, torch.empty_like(x), x, scale = scale)
    return _forward_reference(x, scale)


def clamped_relu2_bwd(grad, x, scale):
    if _fused(x):
        return _launch(_backward_kernel, torch.empty_like(x), x, grad, scale = scale)
    return _backward_reference(grad, x, scale)


def _product(rows, param, counts, transpose):
    if getattr(param, "mxfp4_scales", None) is not None:
        from unsloth_zoo.mxfp4_stacked_experts import _grouped
        return _grouped(rows.contiguous(), param, counts, None, transpose).contiguous()
    from unsloth_zoo.packed_experts import _own_grouped_impl
    return _own_grouped_impl(rows, param, counts, transpose)


def _combine(rows, order, weights, tokens, top_k, dtype):
    from unsloth_zoo.temporary_patches import moe_utils as mu

    out = mu.weighted_unpermute(rows, order, weights, tokens, top_k, out_dtype = dtype)
    if out is None:
        out = mu.combine_permuted_moe_outputs(
            rows.to(weights.dtype) * weights.unsqueeze(-1), order, tokens, top_k, out_dtype = dtype
        )
    return out.contiguous()


class _FrozenExperts(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weights, index, gate_up, down, scale, num_experts):
        from unsloth_zoo import kept_outputs
        from unsloth_zoo.gradient_checkpointing import _current_routing_frame
        from unsloth_zoo.temporary_patches.moe_utils import moe_routing_sort

        tokens, top_k = index.shape
        scales = getattr(gate_up, "mxfp4_scales", None)
        inner = gate_up.packed_dims()[1] if scales is None else scales.shape[1]
        ctx.stacks, ctx.scale, ctx.top_k, ctx.kept = (gate_up, down), scale, top_k, None
        with torch.no_grad():
            counts, order, _ = moe_routing_sort(index, num_experts)
            counts, rows = counts.to(torch.int64), None
            ctx.weights_dtype, w = weights.dtype, weights.reshape(-1)[order]
            w = w if w.dtype == torch.float64 else w.to(torch.float32)
            # Away from zero, so <a, d(a)> / w is the weight's gradient.
            w = torch.where(w >= 0, w.clamp(min = 1e-12), w.clamp(max = -1e-12))
            out = kept_outputs.take("experts", [tuple(hidden.shape)], hidden.dtype)
            kept = kept_outputs.take("expert_gate_up", [(tokens * top_k, inner)], hidden.dtype)
            if out is not None:
                out, ctx.kept = out[0].read(), None if kept is None else kept[0]
            else:
                rows = (
                    _product(hidden[order // top_k], gate_up, counts, True)
                    if kept is None
                    else kept[0].read()
                )
                out = _product(clamped_relu2_fwd(rows, scale), down, counts, True)
                out = _combine(out, order, w, tokens, top_k, hidden.dtype)
                # torch's own checkpoint needs its replay to save the same tensors: it must run the experts again.
                frame = _current_routing_frame()
                if frame is not None and not frame.grad_forward:
                    kept_outputs.keep("experts", [out])
                    kept_outputs.keep("expert_gate_up", [rows], returned = False)
        ctx.save_for_backward(hidden, counts, order, w, rows)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        from unsloth_zoo.temporary_patches import moe_utils as mu

        hidden, counts, order, w, rows = ctx.saved_tensors
        gate_up, down = ctx.stacks
        top_k, tokens = ctx.top_k, hidden.shape[0]
        token = order // top_k
        if rows is None:
            rows = (
                ctx.kept.read()
                if ctx.kept is not None
                else _product(hidden[token], gate_up, counts, True)
            )
        ctx.kept = None
        d = _scaled(grad.contiguous(), order, token, w, top_k)
        d = _product(d, down, counts, False)
        d_weights = None
        if ctx.needs_input_grad[1]:
            a = clamped_relu2_fwd(rows, ctx.scale)
            d_w = ((a.to(w.dtype) * d.to(w.dtype)).sum(-1) / w).to(ctx.weights_dtype)
            d_weights = torch.empty_like(d_w).scatter_(0, order, d_w).view(tokens, top_k)
            del a
        d_hidden = None
        if ctx.needs_input_grad[0]:
            d = _product(clamped_relu2_bwd(d, rows, ctx.scale), gate_up, counts, False)
            d_hidden = mu.combine_permuted_moe_outputs(d, order, tokens, top_k).contiguous()
        return d_hidden, d_weights, None, None, None, None, None


def _scaled(grad, order, token, w, top_k):
    if grad.is_cuda and grad.dtype in (torch.bfloat16, torch.float16):
        try:
            from unsloth_zoo.temporary_patches.moe_frozen_experts import _scaled_rows
            return _scaled_rows(grad, order, w, top_k)
        except ImportError:
            pass
    return (grad[token].to(w.dtype) * w.unsqueeze(-1)).to(grad.dtype)


def _supported():
    if os.environ.get("UNSLOTH_NEMOCHONK_FROZEN_EXPERTS", "1").strip().lower() in (
        "0",
        "false",
        "off",
        "no",
    ):
        return False
    return _helpers_present()


@functools.lru_cache(maxsize = 1)
def _helpers_present():
    try:
        from unsloth_zoo.gradient_checkpointing import _current_routing_frame  # noqa: F401
        from unsloth_zoo.kept_outputs import keep, take  # noqa: F401
        from unsloth_zoo.temporary_patches.moe_utils import (  # noqa: F401
            combine_permuted_moe_outputs,
            moe_routing_sort,
            weighted_unpermute,
        )
    except ImportError:
        return False
    return True


def frozen_experts(module, hidden, index, weights):
    """The routed experts' output, or None where a stack is dense, trained or carries a LoRA."""
    from unsloth_zoo.temporary_patches.moe_utils import take_moe_lora_stash

    if torch.compiler.is_compiling() or not _supported():
        return None
    stacks = []
    for name in ("gate_up_proj", "down_proj"):
        param = module._parameters.get(name)
        packed = getattr(param, "mxfp4_scales", None) is not None or getattr(
            param, "packed_format", None
        )
        if not packed or param.requires_grad or take_moe_lora_stash(module, name) is not None:
            return None
        stacks.append(param)
    dtype = hidden.dtype
    with torch.autocast(hidden.device.type, enabled = False):
        return _FrozenExperts.apply(
            hidden, weights, index, *stacks, module.clamp_scale, module.num_experts
        ).to(dtype)
