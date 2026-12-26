# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import triton
import triton.language as tl
import torch
from .triton_launch import launch_eager
from .utils import calculate_settings, torch_gpu_device

# signed int32 max is 2**31-1, so num_elements cannot exceed 2**31.
NUM_INT32_ELEMENTS = 2**31
SAFE_INT32_BUFFER_MULTIPLIER = 4
BLOCK_SIZE = 1024
INT32_SAFETY_BUFFER = NUM_INT32_ELEMENTS - BLOCK_SIZE * SAFE_INT32_BUFFER_MULTIPLIER


@triton.jit
def _fg_kernel(
    e,
    g,
    h,
    n_elements,
    BLOCK_SIZE: tl.constexpr,  # elements per program
    LONG_INDEXING: tl.constexpr,  # int64 offsets past 2**31
):
    block_idx = tl.program_id(0)
    if LONG_INDEXING:
        offsets = block_idx.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
        n_elements = tl.cast(n_elements, tl.int64)
    else:
        offsets = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    e_row = tl.load(e + offsets, mask = mask, other = 0).to(tl.float32)
    g_row = tl.load(g + offsets, mask = mask, other = 0)

    # f = e * sigmoid(e), h = f * g.
    f_row = e_row * tl.sigmoid(e_row)
    f_row = f_row.to(g_row.dtype)  # Exact copy from HF
    # h = f * g
    h_row = f_row * g_row

    tl.store(h + offsets, h_row, mask = mask)


def swiglu_fg_kernel(e, g):
    if e.is_cpu:
        return torch.nn.functional.silu(e.float()).to(g.dtype) * g
    e = e.contiguous()
    g = g.contiguous()
    n_elements = e.numel()
    h = torch.empty(e.shape, dtype = e.dtype, device = e.device)
    with torch_gpu_device(e.device):
        launch_eager(
            _fg_kernel,
            (triton.cdiv(n_elements, BLOCK_SIZE),),
            (e, g, h, n_elements),
            3,
            dict(
                BLOCK_SIZE = BLOCK_SIZE,
                LONG_INDEXING = 0 if n_elements <= INT32_SAFETY_BUFFER else 1,
            ),
            e.device,
            enable_fp_fusion = True,
        )
    return h


@triton.jit
def _DWf_DW_dfg_kernel(
    DW,
    e,
    g,
    n_elements,
    BLOCK_SIZE: tl.constexpr,  # elements per program
    LONG_INDEXING: tl.constexpr,  # int64 offsets past 2**31
):
    """
    e = e.float()
    se = 1.0 / (1.0 + torch.exp(-e))
    f = (se * e).to(dtype)
    h = f * g
    df = DW * f
    dg = DW * g
    de = (dg.float() * se * (1.0 + e * (1.0 - se))).to(dtype)
    """
    block_idx = tl.program_id(0)
    if LONG_INDEXING:
        offsets = block_idx.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
        n_elements = tl.cast(n_elements, tl.int64)
    else:
        offsets = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    DW_row = tl.load(DW + offsets, mask = mask, other = 0)
    e_row = tl.load(e + offsets, mask = mask, other = 0).to(tl.float32)
    g_row = tl.load(g + offsets, mask = mask, other = 0)

    # se = sigmoid(e), f = se * e, df = DW * f, dg = DW * g, de = dg * se * (1 + e * (1 - se)).
    se_row = tl.sigmoid(e_row)
    # f = (se * e).to(dtype)
    f_row = se_row * e_row
    f_row = f_row.to(DW_row.dtype)
    # h = f * g
    h_row = f_row * g_row
    # df = DW * f
    df_row = DW_row * f_row
    # dg = DW * g
    if DW.dtype.element_ty == tl.float16:
        # fp16: DW * g overflows where de is finite; keep dg in fp32.
        dg_row = DW_row.to(tl.float32) * g_row.to(tl.float32)
    else:
        dg_row = DW_row * g_row
    # de = (dg.float() * se * (1.0 + e * (1.0 - se))).to(dtype)
    de_row = dg_row.to(tl.float32) * se_row * (1.0 + e_row * (1.0 - se_row))
    de_row = de_row.to(DW_row.dtype)

    tl.store(DW + offsets, h_row, mask = mask)
    tl.store(e + offsets, df_row, mask = mask)
    tl.store(g + offsets, de_row, mask = mask)


def _DWf_DW_dfg_traced(DW, e, g):
    # Traced: Inductor fuses this in place; the in-place kernel would make it copy e and g first.
    e_float = e.float()
    se = torch.sigmoid(e_float)
    f = (se * e_float).to(DW.dtype)
    h = f * g
    df = DW * f
    dg = DW.float() * g.float() if DW.dtype == torch.float16 else DW * g
    de = (dg.float() * se * (1.0 + e_float * (1.0 - se))).to(DW.dtype)
    return h, df, de


def swiglu_DWf_DW_dfg_kernel(DW, e, g):
    if torch.compiler.is_compiling():
        return _DWf_DW_dfg_traced(DW, e, g)
    batch_seq_len, hd = e.shape  # Flattened to 2D, so 1st dim is bsz * seq_len
    DW_c = DW if DW.is_contiguous() else DW.contiguous()
    e_c = e if e.is_contiguous() else e.contiguous()
    g_c = g if g.is_contiguous() else g.contiguous()
    n_elements = e_c.numel()
    with torch_gpu_device(e_c.device):
        launch_eager(
            _DWf_DW_dfg_kernel,
            (triton.cdiv(n_elements, BLOCK_SIZE),),
            (DW_c, e_c, g_c, n_elements),
            3,
            dict(
                BLOCK_SIZE = BLOCK_SIZE,
                LONG_INDEXING = 0 if n_elements <= INT32_SAFETY_BUFFER else 1,
            ),
            e_c.device,
            enable_fp_fusion = True,
        )
    if DW_c is not DW:
        DW.copy_(DW_c)
    if e_c is not e:
        e.copy_(e_c)
    if g_c is not g:
        g.copy_(g_c)
    return DW, e, g
