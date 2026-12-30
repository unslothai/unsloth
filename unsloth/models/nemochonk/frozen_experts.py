# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""One autograd step for frozen, packed routed experts: the activation's intermediates are never saved."""

import functools
import os

import torch
import torch.nn.functional as F

from ...rocm_build import is_rocm_torch
from ...out_of_memory import out_of_memory_errors

__all__ = ["frozen_experts", "clamped_relu2_fwd", "clamped_relu2_bwd", "clamped_relu2_bwd_dot"]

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

    @triton.jit(do_not_specialize = ["N"])
    def _backward_dot_kernel(X, DY, DX, DOT, N, SCALE, INV, BLOCK: tl.constexpr):  # values per step
        DT: tl.constexpr = DX.dtype.element_ty
        row = tl.program_id(0).to(tl.int64)
        dot = tl.full((), 0.0, tl.float32)
        for start in range(0, N, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            at = row * N + cols
            t, c = _clamped(X, at, (row + 1) * N, SCALE, INV, DT)
            dy = tl.load(DY + at, mask = cols < N, other = 0.0).to(tl.float32)
            dot += tl.sum((c * c).to(DT).to(tl.float32) * dy, axis = 0)
            tl.store(DX + at, (2.0 * dy * c * (1.0 - t * t)).to(DT), mask = cols < N)
        tl.store(DOT + row, dot)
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


def _launch_dot(x, dy, scale):
    out, dot = torch.empty_like(x), x.new_empty(x.shape[0], dtype = torch.float32)
    rows, n = x.shape
    if x.numel():
        with torch.cuda.device(x.device):
            _backward_dot_kernel[(rows,)](
                x,
                dy,
                out,
                dot,
                n,
                float(scale),
                1.0 / float(scale),
                BLOCK = min(4096, 1 << (n - 1).bit_length()),
                num_warps = 4,
                enable_fp_fusion = False,
            )
    return out, dot


def kernels_fit(index):
    """NVIDIA cards, and of the Radeon cards the measured one: R9700 / RX 9070 (gfx1201)."""
    if triton is None:
        return False
    if is_rocm_torch(torch):
        name = getattr(torch.cuda.get_device_properties(index), "gcnArchName", None)
        return str(name).split(":")[0] == "gfx1201"
    return torch.cuda.get_device_capability(index)[0] >= 8


@functools.lru_cache(maxsize = None)
def _kernel_ok(index, dtype):
    """The kernels compile on this card and give the torch reference's values."""
    if not kernels_fit(index):
        return False
    try:
        x = torch.linspace(-60, 60, 8193, device = f"cuda:{index}").to(dtype)
        dy = torch.linspace(3, -2, 8193, device = x.device).to(dtype)
        fwd = _launch(_forward_kernel, torch.empty_like(x), x, scale = 16.0)
        bwd = _launch(_backward_kernel, torch.empty_like(x), x, dy, scale = 16.0)
        want = _backward_reference(dy, x, 16.0)
        rows, dot = _launch_dot(x.view(3, -1), dy.view(3, -1), 16.0)
        want_dot = _dot(_forward_reference(x, 16.0).view(3, -1), dy.view(3, -1), torch.float32)
        return (
            torch.equal(fwd, _forward_reference(x, 16.0))
            and torch.allclose(
                bwd.float(), want.float(), rtol = 2 * torch.finfo(dtype).eps, atol = 1e-6
            )
            and torch.equal(rows.view(-1), bwd)
            and torch.allclose(dot, want_dot, rtol = 1e-4)
        )
    except out_of_memory_errors():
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


def _dot(a, b, dtype):
    return (a.to(dtype) * b.to(dtype)).sum(-1)


def clamped_relu2_bwd_dot(grad, x, scale, dtype):
    if dtype == torch.float32 and _fused(x):
        return _launch_dot(x.contiguous(), grad.contiguous(), scale)
    dot = _dot(clamped_relu2_fwd(x, scale), grad, dtype)
    return clamped_relu2_bwd(grad, x, scale), dot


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
        need_hidden, need_weights = ctx.needs_input_grad[:2]
        d_hidden = d_weights = dot = None
        if need_hidden and need_weights:
            d, dot = clamped_relu2_bwd_dot(d, rows, ctx.scale, w.dtype)
        elif need_weights:
            dot = _dot(clamped_relu2_fwd(rows, ctx.scale), d, w.dtype)
        elif need_hidden:
            d = clamped_relu2_bwd(d, rows, ctx.scale)
        if need_weights:
            d_w = (dot / w).to(ctx.weights_dtype)
            d_weights = torch.empty_like(d_w).scatter_(0, order, d_w).view(tokens, top_k)
        if need_hidden:
            d = _product(d, gate_up, counts, False)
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
