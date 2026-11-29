# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""One Triton pass for the int4 tail of merged QAT-LoRA (models/_qat_lora_merged.py).

Given the fp32 merge M = W + s * B @ A (computed by the same cuBLAS addmm as save.py's _merge_lora, so the
export stays bitwise the trained weight) and the 16-bit base W, it writes the residual

    R = (Q(M16) - (M - W)) rounded to W.dtype,    M16 = M rounded to W.dtype,

where Q is _int4_export_numerics (torchao's Int4WeightOnlyConfig as the checkpoint stores it: asymmetric
groups along the input dim, scale and zero point rounded to W.dtype). Eager PyTorch makes about 15 full fp32
passes over the weight for this; here each element is read once in fp32 and once in 16 bits and written once.

The result is bitwise the eager one on CUDA: every fp32 step is the PTX of PyTorch's CUDA kernel for that op,
pinned through inline asm so Triton cannot contract it into an fma or flush subnormals:
- scale = clamp(max - min, 1e-6) / 15: PyTorch divides by a CPU scalar as a multiply by its fp32 reciprocal;
- (x - min) / scale: correctly rounded division (div.rn.f32, nvcc's default -prec-div=true);
- torch.round: round half to even (cvt.rni);
- codes * scale16 + zero16: two roundings, no fma;
- max / min / clamp propagate NaN like torch.amax / torch.clamp.
NVIDIA only (inline PTX); other devices keep the eager path."""

import torch
import triton
import triton.language as tl

__all__ = ["int4_residual", "supported"]

_RCP15 = float(torch.tensor(1.0, dtype = torch.float32) / torch.tensor(15.0, dtype = torch.float32))
_BLOCK_ROWS = 32
_OUT_DTYPES = (torch.bfloat16, torch.float16)


@triton.jit
def _bin(a, b, OP: tl.constexpr):
    return tl.inline_asm_elementwise(OP, "=r,r,r", [a, b], dtype = tl.float32, is_pure = True, pack = 1)


@triton.jit
def _max(a, b):  # NaN propagating, as torch.amax / torch.clamp
    return tl.maximum(a, b, propagate_nan = tl.PropagateNan.ALL)


@triton.jit
def _min(a, b):
    return tl.minimum(a, b, propagate_nan = tl.PropagateNan.ALL)


@triton.jit
def _int4_residual_kernel(
    M,
    W,
    OUT,
    rows,
    stride_m,
    stride_w,
    stride_o,
    RCP15: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    GROUP: tl.constexpr,
    QUANTIZED: tl.constexpr,
):
    # One program: BLOCK_ROWS rows x one quantization group. int64 offsets: a weight may pass 2**31 elements.
    row = tl.program_id(0).to(tl.int64) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS).to(tl.int64)
    col = tl.program_id(1).to(tl.int64) * GROUP + tl.arange(0, GROUP).to(tl.int64)
    mask = (row < rows)[:, None]
    m = tl.load(M + row[:, None] * stride_m + col[None, :], mask = mask, other = 0.0)
    w = tl.load(W + row[:, None] * stride_w + col[None, :], mask = mask, other = 0.0).to(tl.float32)
    x = m.to(OUT.dtype.element_ty).to(
        tl.float32
    )  # merged.to(W.dtype), then the quantizer's .to(float32)
    hi = tl.reduce(x, 1, _max)
    lo = tl.reduce(x, 1, _min)
    scale = _max(_bin(hi, lo, "sub.rn.f32 $0, $1, $2;"), 1e-6)
    scale = _bin(scale, tl.full(scale.shape, RCP15, tl.float32), "mul.rn.f32 $0, $1, $2;")
    zero = _bin(
        lo,
        _bin(scale, tl.full(scale.shape, 8.0, tl.float32), "mul.rn.f32 $0, $1, $2;"),
        "add.rn.f32 $0, $1, $2;",
    )
    q = _bin(x, tl.broadcast_to(lo[:, None], x.shape), "sub.rn.f32 $0, $1, $2;")
    q = _bin(q, tl.broadcast_to(scale[:, None], x.shape), "div.rn.f32 $0, $1, $2;")
    q = tl.inline_asm_elementwise(
        "cvt.rni.f32.f32 $0, $1;", "=r,r", [q], dtype = tl.float32, is_pure = True, pack = 1
    )
    q = _min(_max(q, 0.0), 15.0) - 8.0
    scale16 = scale.to(OUT.dtype.element_ty).to(tl.float32)
    zero16 = zero.to(OUT.dtype.element_ty).to(tl.float32)
    q = _bin(q, tl.broadcast_to(scale16[:, None], x.shape), "mul.rn.f32 $0, $1, $2;")
    q = _bin(q, tl.broadcast_to(zero16[:, None], x.shape), "add.rn.f32 $0, $1, $2;")
    q = q.to(OUT.dtype.element_ty).to(tl.float32)  # the quantizer returns W.dtype
    if QUANTIZED:
        out = q
    else:
        # merged.sub_(W).neg_().add_(quantized): -(M - W) + Q, one rounding each.
        out = _bin(q, _bin(m, w, "sub.rn.f32 $0, $1, $2;"), "sub.rn.f32 $0, $1, $2;")
    tl.store(OUT + row[:, None] * stride_o + col[None, :], out.to(OUT.dtype.element_ty), mask = mask)


_CAPABILITY = {}


def _bf16_ok(device):
    """Triton emits bf16 conversions only for sm80+ (a bf16 weight on a T4 keeps the eager path)."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _CAPABILITY:
        _CAPABILITY[index] = torch.cuda.get_device_capability(index) >= (8, 0)
    return _CAPABILITY[index]


def supported(merged, W, group_size):
    """Whether int4_residual takes these tensors: CUDA (not ROCm), fp32 merge, 16-bit 2D weight, whole groups."""
    return (
        torch.version.hip is None
        and W.is_cuda
        and merged.device == W.device
        and W.dim() == 2
        and merged.shape == W.shape
        and merged.dtype == torch.float32
        and W.dtype in _OUT_DTYPES
        and isinstance(group_size, int)
        and 16 <= group_size <= 1024
        and group_size & (group_size - 1) == 0
        and W.shape[1] % group_size == 0
        and W.shape[1] // group_size <= 65535
        and merged.stride(-1) == 1
        and W.stride(-1) == 1
        and W.numel() > 0
        and (W.dtype != torch.bfloat16 or _bf16_ok(W.device))
    )


def int4_residual(
    merged,
    W,
    group_size,
    quantized = False,
):
    """R = Q(M16) - (M - W) in W.dtype (quantized = True: Q(M16) itself), bitwise the eager PyTorch result."""
    out = torch.empty(W.shape, dtype = W.dtype, device = W.device)
    rows, cols = W.shape
    grid = (-(-rows // _BLOCK_ROWS), cols // group_size)
    with torch.cuda.device(W.device):
        _int4_residual_kernel[grid](
            merged,
            W,
            out,
            rows,
            merged.stride(0),
            W.stride(0),
            out.stride(0),
            RCP15 = _RCP15,
            BLOCK_ROWS = _BLOCK_ROWS,
            GROUP = group_size,
            QUANTIZED = quantized,
            num_warps = 4,
        )
    return out
