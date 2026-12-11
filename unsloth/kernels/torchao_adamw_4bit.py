# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""One Triton launch for torchao's 4-bit Adam / AdamW state (torchao.optim.subclass_4bit.OptimState4bit).

torchao's layout: 128-element blocks, one float32 absmax per block, byte i holds element 2i in its high nibble and
element 2i + 1 in its low nibble; m on torchao's signed 4-bit dynamic map, v on its unsigned linear map without 0.
The arithmetic follows torchao's single_param_adam: decay first (AdamW), lerp both moments in float32, update the
weight from the unquantized moments, then requantize them with round-to-nearest on the maps."""

import torch
import triton
import triton.language as tl

from .adam8bit_blockwise import _run
from .adamw_4bit import _round_store_at
from .triton_launch import tag_compile_cache

__all__ = ["TorchaoMultiTensorPlan4bit", "BLOCK", "MAX_GROUPS"]

BLOCK = 128
MAX_GROUPS = 4
_NB = 8  # 128-value blocks per program
_E = 1024  # elements per program, unquantized state
_TL_DTYPE = {torch.float32: tl.float32, torch.bfloat16: tl.bfloat16}


@triton.jit
def _code(x, tab_ptr):
    """torchao's quantize_4bit_with_qmap: branchless binary search on the sorted map, then round to nearest."""
    c = tl.where(x >= tl.load(tab_ptr + 8), 8, 0)
    c += tl.where(x >= tl.load(tab_ptr + c + 4), 4, 0)
    c += tl.where(x >= tl.load(tab_ptr + c + 2), 2, 0)
    c += tl.where(x >= tl.load(tab_ptr + c + 1), 1, 0)
    up = tl.minimum(c + 1, 15)
    down = tl.load(tab_ptr + c)
    return tl.where(x - down >= (tl.load(tab_ptr + up) - down) * 0.5, up, c)


@triton.jit
def _lerp(a, b, w, W_HIGH: tl.constexpr):
    # torch.lerp: a + w * (b - a) for w < 0.5, else b - (b - a) * (1 - w)
    if W_HIGH:
        return b - (b - a) * (1.0 - w)
    else:
        return a + w * (b - a)


@triton.jit(do_not_specialize = ["T", "seed"])
def _torchao_adamw4bit_kernel(
    PTRS,  # int64 [6, T]: weight, gradient, m codes, m scales, v codes, v scales
    NBLOCKS,
    GROUP_OF,
    BLOCK_T,
    BLOCK_J,
    tab_ptr,  # float32 [32]: signed map [16], unsigned map [16]
    T,
    w1, w2,  # lerp weights 1 - beta
    eps, bc1, sqrt_bc2,
    LR0, LR1, LR2, LR3,
    LW0, LW1, LW2, LW3,  # lr * weight_decay (AdamW), as torchao's float32 product
    seed,
    DTYPE: tl.constexpr,
    NB: tl.constexpr,
    W1_HIGH: tl.constexpr,
    W2_HIGH: tl.constexpr,
    SR: tl.constexpr,  # stochastic rounding to bfloat16
):  # fmt: skip
    b = tl.program_id(0)
    t = tl.load(BLOCK_T + b)
    grp = tl.load(GROUP_OF + t)
    lr = tl.where(grp == 0, LR0, tl.where(grp == 1, LR1, tl.where(grp == 2, LR2, LR3)))
    lw = tl.where(grp == 0, LW0, tl.where(grp == 1, LW1, tl.where(grp == 2, LW2, LW3)))
    p_ptr = tl.load(PTRS + t).to(tl.pointer_type(DTYPE))
    g_ptr = tl.load(PTRS + T + t).to(tl.pointer_type(DTYPE))
    mc_ptr = tl.load(PTRS + 2 * T + t).to(tl.pointer_type(tl.uint8))
    ms_ptr = tl.load(PTRS + 3 * T + t).to(tl.pointer_type(tl.float32))
    vc_ptr = tl.load(PTRS + 4 * T + t).to(tl.pointer_type(tl.uint8))
    vs_ptr = tl.load(PTRS + 5 * T + t).to(tl.pointer_type(tl.float32))

    blk = tl.load(BLOCK_J + b).to(tl.int64) * NB + tl.arange(0, NB).to(tl.int64)
    bmask = blk < tl.load(NBLOCKS + t)
    mask = bmask[:, None]
    j = tl.arange(0, 64).to(tl.int64)
    coff = blk[:, None] * 64 + j[None, :]
    off0 = blk[:, None] * 128 + 2 * j[None, :]  # high nibble
    off1 = off0 + 1  # low nibble

    cm = tl.load(mc_ptr + coff, mask = mask, other = 0).to(tl.int32)
    cv = tl.load(vc_ptr + coff, mask = mask, other = 0).to(tl.int32)
    ms = tl.load(ms_ptr + blk, mask = bmask, other = 0.0)[:, None]
    vs = tl.load(vs_ptr + blk, mask = bmask, other = 0.0)[:, None]
    g0 = tl.load(g_ptr + off0, mask = mask, other = 0.0).to(tl.float32)
    g1 = tl.load(g_ptr + off1, mask = mask, other = 0.0).to(tl.float32)
    m0 = _lerp(tl.load(tab_ptr + (cm >> 4)) * ms, g0, w1, W1_HIGH)
    m1 = _lerp(tl.load(tab_ptr + (cm & 15)) * ms, g1, w1, W1_HIGH)
    v0 = _lerp(tl.load(tab_ptr + 16 + (cv >> 4)) * vs, g0 * g0, w2, W2_HIGH)
    v1 = _lerp(tl.load(tab_ptr + 16 + (cv & 15)) * vs, g1 * g1, w2, W2_HIGH)

    p0 = tl.load(p_ptr + off0, mask = mask, other = 0.0).to(tl.float32)
    p1 = tl.load(p_ptr + off1, mask = mask, other = 0.0).to(tl.float32)
    p0 = p0 - lw * p0
    p1 = p1 - lw * p1
    p0 = p0 - tl.div_rn(lr * tl.div_rn(m0, bc1), tl.div_rn(tl.sqrt_rn(v0), sqrt_bc2) + eps)
    p1 = p1 - tl.div_rn(lr * tl.div_rn(m1, bc1), tl.div_rn(tl.sqrt_rn(v1), sqrt_bc2) + eps)
    seed_t = seed + t
    _round_store_at(p_ptr, off0, off0, p0, mask, seed_t, SR)
    _round_store_at(p_ptr, off1, off1, p1, mask, seed_t, SR)

    # torchao's scale_tensor: absmax clipped at 1e-12
    msn = tl.maximum(tl.maximum(tl.max(tl.abs(m0), axis = 1), tl.max(tl.abs(m1), axis = 1)), 1e-12)
    vsn = tl.maximum(tl.maximum(tl.max(tl.abs(v0), axis = 1), tl.max(tl.abs(v1), axis = 1)), 1e-12)
    qm = (_code(tl.div_rn(m0, msn[:, None]), tab_ptr) << 4) | _code(
        tl.div_rn(m1, msn[:, None]), tab_ptr
    )
    qv = (_code(tl.div_rn(v0, vsn[:, None]), tab_ptr + 16) << 4) | _code(
        tl.div_rn(v1, vsn[:, None]), tab_ptr + 16
    )
    tl.store(mc_ptr + coff, qm.to(tl.uint8), mask = mask)
    tl.store(vc_ptr + coff, qv.to(tl.uint8), mask = mask)
    tl.store(ms_ptr + blk, msn, mask = bmask)
    tl.store(vs_ptr + blk, vsn, mask = bmask)


@triton.jit(do_not_specialize = ["T", "seed"])
def _torchao_adam_dense_kernel(
    PTRS,  # int64 [4, T]: weight, gradient, m, v (all the weight's dtype: torchao's small-weight state)
    NUMEL,
    GROUP_OF,
    BLOCK_T,
    BLOCK_J,
    T,
    w1, w2, eps, bc1, sqrt_bc2,
    LR0, LR1, LR2, LR3,
    LW0, LW1, LW2, LW3,
    seed,
    DTYPE: tl.constexpr,
    E: tl.constexpr,
    W1_HIGH: tl.constexpr,
    W2_HIGH: tl.constexpr,
    SR: tl.constexpr,
):  # fmt: skip
    b = tl.program_id(0)
    t = tl.load(BLOCK_T + b)
    grp = tl.load(GROUP_OF + t)
    lr = tl.where(grp == 0, LR0, tl.where(grp == 1, LR1, tl.where(grp == 2, LR2, LR3)))
    lw = tl.where(grp == 0, LW0, tl.where(grp == 1, LW1, tl.where(grp == 2, LW2, LW3)))
    p_ptr = tl.load(PTRS + t).to(tl.pointer_type(DTYPE))
    g_ptr = tl.load(PTRS + T + t).to(tl.pointer_type(DTYPE))
    m_ptr = tl.load(PTRS + 2 * T + t).to(tl.pointer_type(DTYPE))
    v_ptr = tl.load(PTRS + 3 * T + t).to(tl.pointer_type(DTYPE))
    offs = tl.load(BLOCK_J + b).to(tl.int64) * E + tl.arange(0, E).to(tl.int64)
    mask = offs < tl.load(NUMEL + t)
    g = tl.load(g_ptr + offs, mask = mask, other = 0.0).to(tl.float32)
    m = _lerp(tl.load(m_ptr + offs, mask = mask, other = 0.0).to(tl.float32), g, w1, W1_HIGH)
    v = _lerp(tl.load(v_ptr + offs, mask = mask, other = 0.0).to(tl.float32), g * g, w2, W2_HIGH)
    tl.store(m_ptr + offs, m.to(DTYPE), mask = mask)
    tl.store(v_ptr + offs, v.to(DTYPE), mask = mask)
    p = tl.load(p_ptr + offs, mask = mask, other = 0.0).to(tl.float32)
    p = p - lw * p
    p = p - tl.div_rn(lr * tl.div_rn(m, bc1), tl.div_rn(tl.sqrt_rn(v), sqrt_bc2) + eps)
    _round_store_at(p_ptr, offs, offs, p, mask, seed + t, SR)


tag_compile_cache(__file__)


def _chunk_table(counts, device):
    counts = torch.tensor(counts, dtype = torch.int64)
    total = int(counts.sum())
    starts = torch.cumsum(counts, 0) - counts
    ids = torch.repeat_interleave(torch.arange(len(counts), dtype = torch.int64), counts)
    j = torch.arange(total, dtype = torch.int64) - torch.repeat_interleave(starts, counts)
    return total, ids.to(torch.int32).to(device), j.to(torch.int32).to(device)


class TorchaoMultiTensorPlan4bit:
    """Pointer tables for one step over torchao 4-bit weights (dense: torchao's unquantized small-weight state, in
    the weight's dtype) of one dtype and device. Reuse needs the same
    tensors: the caller keys plans by every pointer."""

    def __init__(
        self,
        params,
        views,
        slots,
        dense = False,
    ):
        device = params[0].device
        self.device, self.dtype, self.T = device, params[0].dtype, len(params)
        self.dense = dense
        keys = ("m", "v") if dense else ("m_codes", "m_scale", "v_codes", "v_scale")
        rows = [[p.data_ptr() for p in params], [0] * self.T]
        rows += [[v[k].data_ptr() for v in views] for k in keys]
        self.grad_ptrs = None
        self.compiled = set()
        with torch.cuda.device(device):
            self.ptrs = torch.tensor(rows, dtype = torch.int64).to(device)
            self.group_of = torch.tensor(slots, dtype = torch.int32).to(device)
            if dense:
                self.nblocks = torch.tensor([p.numel() for p in params], dtype = torch.int64).to(
                    device
                )
                self.table = None
                counts = [-(p.numel() // -_E) for p in params]
            else:
                self.nblocks = torch.tensor(
                    [p.numel() // BLOCK for p in params], dtype = torch.int64
                ).to(device)
                self.table = (
                    torch.cat([views[0]["m_qmap"], views[0]["v_qmap"]]).float().contiguous()
                )
                counts = [-(p.numel() // BLOCK // -_NB) for p in params]
            self.programs, self.block_t, self.block_j = _chunk_table(counts, device)

    def set_grads(self, grads):
        ptrs = [g.data_ptr() for g in grads]
        if ptrs != self.grad_ptrs:
            # pageable host -> device copy, stream ordered; no device sync
            self.ptrs[1].copy_(torch.tensor(ptrs, dtype = torch.int64), non_blocking = True)
            self.grad_ptrs = ptrs

    def launch(
        self,
        b1,
        b2,
        eps,
        bc1,
        sqrt_bc2,
        lrs,
        lrwds,
        seed = None,
    ):
        if self.programs == 0:
            return
        lrs = list(lrs) + [0.0] * (MAX_GROUPS - len(lrs))
        lrwds = list(lrwds) + [0.0] * (MAX_GROUPS - len(lrwds))
        w1, w2 = 1.0 - b1, 1.0 - b2
        sr = seed is not None and self.dtype is torch.bfloat16
        scalars = (w1, w2, eps, bc1, sqrt_bc2, *[float(x) for x in lrs], *[float(x) for x in lrwds],
                   int(seed) if sr else 0)  # fmt: skip
        if self.dense:
            kernel = _torchao_adam_dense_kernel
            args = (
                self.ptrs,
                self.nblocks,
                self.group_of,
                self.block_t,
                self.block_j,
                self.T,
                *scalars,
            )
            size = dict(E = _E)
        else:
            kernel = _torchao_adamw4bit_kernel
            args = (self.ptrs, self.nblocks, self.group_of, self.block_t, self.block_j, self.table, self.T,
                    *scalars)  # fmt: skip
            size = dict(NB = _NB)
        constexprs = dict(
            DTYPE = _TL_DTYPE[self.dtype],
            **size,
            W1_HIGH = w1 >= 0.5,
            W2_HIGH = w2 >= 0.5,
            SR = sr,
            num_warps = 4,
        )
        key = tuple(sorted(constexprs.items()))
        with torch.cuda.device(self.device):
            if key not in self.compiled:
                # Compile before any launch: a compile failure leaves every buffer untouched for the caller's fallback.
                kernel.warmup(*args, grid = (self.programs,), **constexprs, enable_fp_fusion = True)
                self.compiled.add(key)
            _run(
                kernel,
                (self.programs,),
                args,
                **constexprs,
            )
