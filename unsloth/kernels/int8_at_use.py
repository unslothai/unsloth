# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The int8 LoRA base of an NF4 layer without room for its codes: they are made for one product and dropped after it.

Every op takes the 4-bit weight itself, so a compiled graph never keeps codes from the forward to the backward.
"""

import math
from typing import Optional

import torch
import triton
import triton.language as tl

from . import fp8_lora as _fp8
from . import int8_lora as _i8
from .fp8_lora import _launch, _opaque_under_compile
from .int8_lora import _count, _rint
from .nf4 import _HAS_TL_GATHER, _config_for, _is_pow2, _nf4_lut

__all__ = [
    "Int8NF4AtUseState",
    "nf4_at_use_refusal",
    "nf4_codes",
]

_ROWS = 16
_BLOCKS = 4  # Hadamard blocks of 128 per step
_BLOCKSIZE = 64


@triton.jit
def _nf4_blocks(
    w_ptr,
    absmax_ptr,
    code2_ptr,
    absmax2_ptr,
    offset_ptr,
    lut_ptr,
    first,
    mask,
    ROWS: tl.constexpr,  # rows per program, as in the kernel
    NB: tl.constexpr,  # Hadamard blocks per step
    NESTED: tl.constexpr,  # the scales are quantized too
    SHIFT: tl.constexpr,  # log2 of the scales' own block
    LUT_MODE: tl.constexpr,  # see _nf4_lut
):
    # first [ROWS, NB]: first element of each group of 128 -> [ROWS * NB, 128] rotated weights times sqrt(128), fp32.
    block = (first // 64)[:, :, None] + tl.arange(0, 2)[None, None, :]
    if NESTED:
        index = tl.load(absmax_ptr + block, mask = mask[:, :, None], other = 0).to(tl.int32)
        scale = tl.load(code2_ptr + index, mask = mask[:, :, None], other = 0.0)
        scale *= tl.load(absmax2_ptr + (block >> SHIFT), mask = mask[:, :, None], other = 0.0)
        scale = tl.where(mask[:, :, None], scale + tl.load(offset_ptr), 0.0)
    else:
        scale = tl.load(absmax_ptr + block, mask = mask[:, :, None], other = 0.0)
    words = tl.load(
        w_ptr.to(tl.pointer_type(tl.int32))
        + (first // 8)[:, :, None]
        + tl.arange(0, 16)[None, None, :],
        mask = mask[:, :, None],
        other = 0,
    )
    i = tl.arange(0, 8)
    shift = (i // 2) * 8 + (1 - (i % 2)) * 4
    nibbles = (tl.reshape(words, (ROWS * NB, 16))[:, :, None] >> shift[None, None, :]) & 15
    values = _nf4_lut(lut_ptr, tl.reshape(nibbles, (ROWS * NB, 128)), LUT_MODE)
    x = tl.reshape(values, (ROWS * NB, 2, 64)) * tl.reshape(scale, (ROWS * NB, 2))[:, :, None]
    x = tl.reshape(x, (ROWS * NB, 128))
    for _ in tl.static_range(7):
        a, b = tl.split(tl.reshape(x, (ROWS * NB, 64, 2)))
        x = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 2, 1)), (ROWS * NB, 128))
    return x


@triton.jit(do_not_specialize = ["N"])
def _nf4_codes_kernel(
    w_ptr,
    absmax_ptr,
    code2_ptr,
    absmax2_ptr,
    offset_ptr,
    lut_ptr,
    q_ptr,
    s_ptr,
    N,
    K,
    INV_SCALE: tl.constexpr,  # 1 / (127 * sqrt(128))
    ROWS: tl.constexpr,  # rows per program
    NB: tl.constexpr,  # Hadamard blocks per step
    NESTED: tl.constexpr,  # the scales are quantized too
    SHIFT: tl.constexpr,  # log2 of the scales' own block
    LUT_MODE: tl.constexpr,  # see _nf4_lut
):
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    b = tl.arange(0, NB)
    g = tl.arange(0, 128)
    amax = tl.zeros((ROWS,), dtype = tl.float32)
    for k in range(0, K, NB * 128):
        mask = (rows < N)[:, None] & (k + b * 128 < K)[None, :]
        first = rows[:, None] * K + (k + b * 128)[None, :]
        x = _nf4_blocks(
            w_ptr,
            absmax_ptr,
            code2_ptr,
            absmax2_ptr,
            offset_ptr,
            lut_ptr,
            first,
            mask,
            ROWS,
            NB,
            NESTED,
            SHIFT,
            LUT_MODE,
        )
        amax = tl.maximum(amax, tl.max(tl.abs(tl.reshape(x, (ROWS, NB * 128))), axis = 1))
    amax = tl.maximum(amax, 1e-30)
    for k in range(0, K, NB * 128):
        mask = (rows < N)[:, None] & (k + b * 128 < K)[None, :]
        first = rows[:, None] * K + (k + b * 128)[None, :]
        x = _nf4_blocks(
            w_ptr,
            absmax_ptr,
            code2_ptr,
            absmax2_ptr,
            offset_ptr,
            lut_ptr,
            first,
            mask,
            ROWS,
            NB,
            NESTED,
            SHIFT,
            LUT_MODE,
        )
        y = _rint(tl.reshape(x, (ROWS, NB * 128)) * (127.0 / amax)[:, None])
        y = tl.minimum(tl.maximum(y, -127.0), 127.0).to(tl.int8)
        tl.store(
            q_ptr + first[:, :, None] + g[None, None, :],
            tl.reshape(y, (ROWS, NB, 128)),
            mask = mask[:, :, None],
        )
    tl.store(s_ptr + rows, amax * INV_SCALE, mask = rows < N)


def nf4_codes(
    w: torch.Tensor,
    absmax: torch.Tensor,
    code2: Optional[torch.Tensor],
    absmax2: Optional[torch.Tensor],
    offset: Optional[torch.Tensor],
    code: torch.Tensor,
    blocksize2: int,
    N: int,
    K: int,
):
    """The rotated int8 codes and row scales of an NF4 weight [N, K] in one kernel."""
    _count("quantize_at_use")
    q = torch.empty((N, K), dtype = torch.int8, device = w.device)
    s = torch.empty((N,), dtype = torch.float32, device = w.device)
    nested = code2 is not None
    with _i8._device_ctx(w):
        _launch(
            _nf4_codes_kernel,
            (-(-N // _ROWS),),
            (
                w,
                absmax,
                code2 if nested else absmax,
                absmax2 if nested else absmax,
                offset if nested else absmax,
                code,
                q,
                s,
                N,
                K,
            ),
            8,
            {
                "INV_SCALE": 1.0 / (127.0 * math.sqrt(128)),
                "ROWS": _ROWS,
                "NB": _BLOCKS,
                "NESTED": nested,
                "SHIFT": blocksize2.bit_length() - 1 if nested else 0,
                "LUT_MODE": _lut_mode(w.device),
            },
            w.device.index,
            num_warps = 4,
        )
    return q, s


def _lut_mode(device):
    # RTX 3060: a table in registers is the fastest here, whatever the plain decode prefers.
    return 2 if _HAS_TL_GATHER else _config_for(1 << 30, _BLOCKSIZE // 2, device)[4]


def _x_fake(x, w, absmax, code2, absmax2, offset, code, blocksize2, N, K, *_):
    return x.new_empty((x.shape[0], N))


def _dy_fake(dy, w, absmax, code2, absmax2, offset, code, blocksize2, N, K, *_):
    return dy.new_empty((dy.shape[0], K))


def _mm_fake(xq, xs, w, absmax, code2, absmax2, offset, code, blocksize2, N, K, delta, like):
    return like.new_empty((xq.shape[0], N))


@_opaque_under_compile("int8_at_use_mm", _mm_fake)
def int8_at_use_mm(
    xq: torch.Tensor,
    xs: torch.Tensor,
    w: torch.Tensor,
    absmax: torch.Tensor,
    code2: Optional[torch.Tensor],
    absmax2: Optional[torch.Tensor],
    offset: Optional[torch.Tensor],
    code: torch.Tensor,
    blocksize2: int,
    N: int,
    K: int,
    delta: Optional[torch.Tensor],
    out_dtype_of: torch.Tensor,
) -> torch.Tensor:
    wq, ws = nf4_codes(w, absmax, code2, absmax2, offset, code, blocksize2, N, K)
    return _i8.int8_lora_mm(xq, xs, wq, ws, delta, out_dtype_of)


def _mm_lora_fake(
    xq, xs, w, absmax, code2, absmax2, offset, code, blocksize2, N, K, XA, Bt, alpha, like
):
    return like.new_empty((xq.shape[0], N))


@_opaque_under_compile("int8_at_use_mm_lora", _mm_lora_fake)
def int8_at_use_mm_lora(
    xq: torch.Tensor,
    xs: torch.Tensor,
    w: torch.Tensor,
    absmax: torch.Tensor,
    code2: Optional[torch.Tensor],
    absmax2: Optional[torch.Tensor],
    offset: Optional[torch.Tensor],
    code: torch.Tensor,
    blocksize2: int,
    N: int,
    K: int,
    XA: torch.Tensor,
    Bt: torch.Tensor,
    alpha: float,
    out_dtype_of: torch.Tensor,
) -> torch.Tensor:
    wq, ws = nf4_codes(w, absmax, code2, absmax2, offset, code, blocksize2, N, K)
    return _i8.int8_lora_mm_lora(xq, xs, wq, ws, XA, Bt, alpha, out_dtype_of)


def _turned_codes(*args):
    wq, ws = nf4_codes(*args)
    return _fp8.fp8_transpose(wq), ws


@_opaque_under_compile("int8_at_use_dgrad", _dy_fake)
def int8_at_use_dgrad(
    dy: torch.Tensor,
    w: torch.Tensor,
    absmax: torch.Tensor,
    code2: Optional[torch.Tensor],
    absmax2: Optional[torch.Tensor],
    offset: Optional[torch.Tensor],
    code: torch.Tensor,
    blocksize2: int,
    N: int,
    K: int,
    delta: Optional[torch.Tensor],
) -> torch.Tensor:
    wqt, ws = _turned_codes(w, absmax, code2, absmax2, offset, code, blocksize2, N, K)
    return _i8.int8_lora_dgrad(dy, wqt.t(), ws, wqt, delta)


@_opaque_under_compile("int8_at_use_dgrad_lora", _dy_fake)
def int8_at_use_dgrad_lora(
    dy: torch.Tensor,
    w: torch.Tensor,
    absmax: torch.Tensor,
    code2: Optional[torch.Tensor],
    absmax2: Optional[torch.Tensor],
    offset: Optional[torch.Tensor],
    code: torch.Tensor,
    blocksize2: int,
    N: int,
    K: int,
    L: torch.Tensor,
    Rm: torch.Tensor,
    alpha: float,
) -> torch.Tensor:
    wqt, ws = _turned_codes(w, absmax, code2, absmax2, offset, code, blocksize2, N, K)
    return _i8.int8_lora_dgrad_lora(dy, wqt.t(), ws, wqt, L, Rm, alpha)


class _AtUseLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, delta, weight, state):
        ctx.state, ctx.added = state, delta is not None
        shape = x.shape
        y = state._fwd_op(x.reshape(-1, shape[-1]), delta)
        return y.view(*shape[:-1], y.shape[-1])

    @staticmethod
    def backward(ctx, dy):
        dx = None
        if ctx.needs_input_grad[0]:
            shape = dy.shape
            dx = ctx.state._dgrad_op(dy.reshape(-1, shape[-1]))
            dx = dx.view(*shape[:-1], dx.shape[-1])
        return dx, dy if ctx.added else None, None, None


def nf4_at_use_refusal(module, device) -> Optional[str]:
    """Why this layer cannot make its int8 codes at every use on `device`, or None."""
    if not _i8._is_bnb_4bit_weight(getattr(module, "weight", None)):
        return "not a bitsandbytes 4-bit weight"
    weight = module.weight
    why = _i8.nf4_eligible_base(module, *([] if weight.device == device else [device]))
    if why is not None:
        return why
    if _i8._arch(device).cublas or _i8._ROCM:
        return "this GPU has no kernel that turns 4-bit weights into int8 codes"
    qs = weight.quant_state
    if int(getattr(qs, "blocksize", 0) or 0) != _BLOCKSIZE or weight.element_size() != 1:
        return "another 4-bit layout"
    state2 = qs.state2
    if state2 is not None and not _is_pow2(int(state2.blocksize)):
        return "another 4-bit layout"
    N, K = (int(x) for x in qs.shape)
    # A layer in host RAM leaves an empty weight on the card: its scales tell the size.
    if weight.numel() not in (0, N * K // 2) or qs.absmax.numel() * _BLOCKSIZE != N * K:
        return "another 4-bit layout"
    return None


class Int8NF4AtUseState(_i8.Int8NF4BaseState):
    _unsloth_int8_at_use = True

    def __init__(self, weight, device):
        self.weight = None
        self.card = torch.device(device)
        super().__init__(weight)

    @property
    def runs_int8(self):
        return True

    def refresh(self, weight):
        if _i8._compiling():
            return self
        quant_state = getattr(weight, "quant_state", None) or self.quant_state
        if weight is self.weight and quant_state is self.quant_state and self._key is not None:
            return self
        self.weight, self.quant_state, self._key = weight, quant_state, 0
        if self.device != self.card:
            self.device, (N, K) = self.card, self.shape
            self.proxy = torch.zeros((K,), dtype = self.dtype, device = self.card).as_strided(
                (N, K), (0, 1)
            )
        with torch.inference_mode(False), torch.no_grad():
            _i8._quant_state_on(quant_state, self.card)
            offset = quant_state.offset if quant_state.state2 is not None else None
            if offset is not None and not isinstance(offset, torch.Tensor):
                offset = torch.tensor(float(offset), dtype = torch.float32, device = self.card)
        self.offset = offset
        return self

    def _dense(self, W):
        dense = _i8._nf4_dense(self.weight, self.quant_state, self.device)
        return dense.t() if W is not None and _i8._is_transposed(W) else dense

    def _codes_shape(self):
        return self.shape

    def _packed(self):
        qs = self.quant_state
        state2 = qs.state2
        if state2 is None:
            return (self.weight, qs.absmax, None, None, None, qs.code, 0, *self.shape)
        return (
            self.weight,
            qs.absmax,
            state2.code,
            state2.absmax,
            self.offset,
            qs.code,
            state2.blocksize,
            *self.shape,
        )

    def _fwd_op(self, X, delta = None):
        xq, xs = _i8.quantize_x(X)
        return int8_at_use_mm(xq, xs, *self._packed(), delta, X)

    def _fwd_lora_op(self, X, XA, Bt, alpha):
        xq, xs = _i8.quantize_x(X)
        return int8_at_use_mm_lora(xq, xs, *self._packed(), XA, Bt, alpha, X)

    def _dgrad_op(self, dY, delta = None):
        return int8_at_use_dgrad(dY, *self._packed(), delta)

    def _dgrad_lora_op(self, dY, L, Rm, alpha):
        return int8_at_use_dgrad_lora(dY, *self._packed(), L, Rm, alpha)

    def _frozen_linear(self, x, delta = None):
        return _AtUseLinear.apply(x, delta, self.proxy, self)

    def offload(self, module):
        return False

    def resident_bytes(self, module = None):
        out = {"fp8": 0, "int8": 0, "master_device": 0, "master_host": 0}
        if module is not None:
            w = module.weight
            size = w.numel() * w.element_size()
            out["master_host" if w.device.type == "cpu" else "master_device"] = size
        return out
