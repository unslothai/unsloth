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
import os
import functools
import inspect
from contextlib import nullcontext
import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.nn import functional as F
import math
from typing import List
from unsloth_zoo.utils import Version

from .indexing import long_indexing
from ..fake_tensors import is_cpp_fake_tensor
from ..rocm_build import is_rocm_torch as _is_rocm_torch
from unsloth_zoo.log import logger
from unsloth_zoo.temporary_patches.common import torch_compile

torch_matmul = torch.matmul


# Read once for the decode GEMV: device_count() in a compiled region graph-breaks ("torch.* op returned non-Tensor").
_CUDA_MULTI_DEVICE = torch.cuda.is_available() and torch.cuda.device_count() > 1
_XPU_MULTI_DEVICE = (
    hasattr(torch, "xpu") and torch.xpu.is_available() and torch.xpu.device_count() > 1
)


def _fp8_triton_device_context(tensor: torch.Tensor, static_device_count = False):
    # static_device_count only for forward-only kernels: torch 2.11 compiles FP8BlockQuantLinear's backward to zeros.
    if tensor.device.type == "cuda" and (
        _CUDA_MULTI_DEVICE if static_device_count else torch.cuda.device_count() > 1
    ):
        return torch.cuda.device(tensor.device)
    if tensor.device.type == "xpu" and (
        _XPU_MULTI_DEVICE
        if static_device_count
        else (hasattr(torch, "xpu") and torch.xpu.device_count() > 1)
    ):
        return torch.xpu.device(tensor.device)
    return nullcontext()


# Module level: a torch.library.Library deregisters its ops once collected.
_fp8_library = None


def _opaque_under_compile(name, fake):
    # torch.compile swaps the launcher for one registered op: tracing it breaks the graph (device_count) and recompiles
    # the Triton kernel under dynamic shapes 40-80x slower. Eager calls still run the plain function, at no cost.
    # torch.library.Library, not custom_op: compiled graphs dispatch it with ~3 us per call instead of ~23 us.
    def decorator(fn):
        global _fp8_library
        substitute_in_graph = getattr(torch._dynamo, "substitute_in_graph", None)
        if substitute_in_graph is None or not hasattr(torch.library, "infer_schema"):
            return fn
        try:
            if _fp8_library is None:
                _fp8_library = torch.library.Library("unsloth", "FRAGMENT")
            _fp8_library.define(name + torch.library.infer_schema(fn, mutates_args = ()))
            _fp8_library.impl(name, fn, "CompositeExplicitAutograd")
            torch.library.register_fake(f"unsloth::{name}", fake, lib = _fp8_library)
            substitute_in_graph(fn)(
                functools.wraps(fn)(
                    lambda *args, **kwargs: getattr(torch.ops.unsloth, name)(*args, **kwargs)
                )
            )
        except (
            RuntimeError,
            TypeError,
            ValueError,
        ):  # Already registered by an earlier import of this module.
            pass
        if name not in _EAGER_COUNTED_LOWP_GEMMS:
            return fn
        from ..precision import engage

        # Eager calls launch Triton directly and never dispatch the op, so count_lowp_gemms() is told here.
        @functools.wraps(fn)
        def counted(*args, **kwargs):
            if torch.compiler.is_compiling() or not engage._active():
                return fn(*args, **kwargs)
            entered = engage.note_lowp_gemm(f"unsloth::{name}")
            try:
                return fn(*args, **kwargs)
            finally:
                engage.release_lowp_gemm(entered)

        return counted

    return decorator


_EAGER_COUNTED_LOWP_GEMMS = (
    "fp8_block_matmul_triton",
    "fp8_block_small_m_linear",
    "fp8_block_matmul_torchao",
)


try:
    from transformers.integrations.finegrained_fp8 import FP8Linear
except:
    FP8Linear = None
    logger.info(
        "Unsloth: FP8 models need importing FP8Linear from `transformers.integrations.finegrained_fp8` but we don't see it."
    )

try:
    from transformers.integrations.finegrained_fp8 import FP8GroupedLinear
except:
    FP8GroupedLinear = None

try:
    from transformers.integrations.fbgemm_fp8 import FbgemmFp8Linear
except:
    FbgemmFp8Linear = None
    logger.info(
        "Unsloth: FP8 models need importing FbgemmFP8Linear from `transformers.integrations.fbgemm_fp8` but we don't see it."
    )

try:
    from fbgemm_gpu.experimental.gemm.triton_gemm.fp8_gemm import (
        triton_quantize_fp8_block,
    )
except:
    triton_quantize_fp8_block = None
    logger.info(
        "Unsloth: Could not find fbgemm_gpu.experimental.gemm.triton_gemm.fp8_gemm.triton_quantize_fp8_block"
    )


def _import_torchao_blockwise_gemm():
    # torchao <= 0.17 ships blockwise_fp8_gemm under prototype; 0.18 moved it to torchao.kernel.
    # A class is not the kernel: on Windows ROCm without torchao, unsloth_zoo stubs every torchao
    # import with sentinel classes, and calling one raises "blockwise_fp8_gemm() takes no arguments".
    try:
        from torchao.prototype.blockwise_fp8_inference.blockwise_quantization import (
            blockwise_fp8_gemm,
        )
        if callable(blockwise_fp8_gemm) and not isinstance(blockwise_fp8_gemm, type):
            return blockwise_fp8_gemm
    except Exception:
        pass
    try:
        from torchao.kernel.blockwise_quantization import blockwise_fp8_gemm
        if callable(blockwise_fp8_gemm) and not isinstance(blockwise_fp8_gemm, type):
            return blockwise_fp8_gemm
    except Exception:
        pass
    logger.info("Unsloth: Could not find torchao blockwise_fp8_gemm")
    return None


torchao_blockwise_gemm = _import_torchao_blockwise_gemm()


# ROCm Triton fuses fp32 multiply + fp16 cast into v_fma_mixlo_f16, which drops -0.0 and rounds
# differently from the torch loop, so the dequant kernels round to fp16 with integer ops there.
_FP8_EXACT_F16_ROUND = _is_rocm_torch(torch)


def _fp8_exact_f16_round(dtype):
    flag = os.environ.get("UNSLOTH_FP8_EXACT_F16_ROUND", "")
    on = _FP8_EXACT_F16_ROUND if flag == "" else flag == "1"
    return on and dtype == torch.float16


@triton.jit
def _f32_to_f16_rne(x):
    # IEEE fp32 -> fp16, round to nearest even, subnormals kept, sign of zero kept, NaN quietened.
    u = x.to(tl.int32, bitcast = True)
    sign = (u >> 16) & 0x8000
    a = u & 0x7FFFFFFF
    c = tl.minimum(a, 0x477FF000)
    normal = (c + 0xFFF + ((c >> 13) & 1) - 0x38000000) >> 13
    # Below 2^-14, in units of 2^-24; clamped so normal lanes never shift by a negative count.
    shift = tl.minimum(tl.maximum(126 - (a >> 23), 1), 31)
    m = (a & 0x7FFFFF) | 0x800000
    q = m >> shift
    rem = m - (q << shift)
    half = 1 << (shift - 1)
    q = q + ((rem > half) | ((rem == half) & ((q & 1) == 1))).to(tl.int32)
    h = tl.where(a < 0x38800000, q, normal)
    h = tl.where(a >= 0x477FF000, 0x7C00, h)
    h = tl.where(a > 0x7F800000, 0x7E00 | ((a >> 13) & 0x3FF), h)
    return (h | sign).to(tl.uint16).to(tl.float16, bitcast = True)


@triton.jit
def weight_dequant_kernel(
    x_ptr,
    s_ptr,
    y_ptr,
    M,
    N,
    BLOCK_SIZE: tl.constexpr,  # fp8 quant block size
    EXACT_F16: tl.constexpr = False,  # exact fp16 rounding of output
):
    pid_m = tl.program_id(axis = 0)
    pid_n = tl.program_id(axis = 1)
    n = tl.cdiv(N, BLOCK_SIZE)
    offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    # tl.arange is int32, so offs_m * N overflows past 2**31 elements (flattened MoE expert stacks); index in int64.
    offs = offs_m[:, None].to(tl.int64) * N + offs_n[None, :].to(tl.int64)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    x = tl.load(x_ptr + offs, mask = mask).to(tl.float32)
    s = tl.load(s_ptr + pid_m * n + pid_n)
    y = x * s
    if EXACT_F16:
        y = _f32_to_f16_rne(y)
    tl.store(y_ptr + offs, y, mask = mask)


@_opaque_under_compile(
    "fp8_weight_dequant_block",
    lambda x, s, block_size = 128, dtype = torch.bfloat16: torch.empty_like(
        x, dtype = dtype, memory_format = torch.contiguous_format
    ),
)
def weight_dequant_block(
    x: torch.Tensor,
    s: torch.Tensor,
    block_size: int = 128,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    if not x.is_contiguous():
        x = x.contiguous()
    if not s.is_contiguous():
        s = s.contiguous()
    assert x.dim() == 2 and s.dim() == 2
    M, N = x.size()
    y = torch.empty_like(x, dtype = dtype)
    grid = lambda meta: (
        triton.cdiv(M, meta["BLOCK_SIZE"]),
        triton.cdiv(N, meta["BLOCK_SIZE"]),
    )
    with _fp8_triton_device_context(x):
        weight_dequant_kernel[grid](
            x,
            s,
            y,
            M,
            N,
            BLOCK_SIZE = block_size,
            EXACT_F16 = _fp8_exact_f16_round(dtype),
            enable_fp_fusion = True,
        )
    return y


def _is_transposed_view(x):
    return (
        x.dim() == 2 and x.shape[0] > 1 and x.shape[1] > 1 and x.stride(0) == 1 and x.stride(1) != 1
    )


def _block_size_tag(t):
    """block_size tagged on `t`, or on its base: `W.t()` is a view and keeps no Python attributes."""
    tag = getattr(t, "block_size", None)
    base = getattr(t, "_base", None)
    return tag if tag is not None or base is None else getattr(base, "block_size", None)


def _one_column_block_grid(weight, scale):
    """[b0, b1] if `scale` is a (ceil(out / b0), 1) block grid of `weight` (in_features <= b1), else None.
    Untagged, a scale as long as the weight's columns keeps the transposed per-row reading."""
    if scale.ndim != 2 or scale.shape[1] != 1 or scale.numel() == 1 or weight.dim() != 2:
        return None
    tag = _block_size_tag(scale) or _block_size_tag(weight)
    block = tag or (128, 128)
    if len(block) != 2 or int(block[0]) <= 1:
        return None
    m, n = weight.shape
    if scale.shape[0] == m or scale.shape[0] != -(-m // int(block[0])) or n > int(block[1]):
        return None
    if tag is None and scale.shape[0] == n:
        return None
    return [int(block[0]), int(block[1])]


def _has_fbgemm_rowwise():
    try:
        return hasattr(torch.ops.fbgemm, "quantize_fp8_per_row") and hasattr(
            torch.ops.fbgemm, "f8f8bf16_rowwise"
        )
    except Exception:
        return False


def _scale_mul(x, s, dtype):
    # fp16 scales go subnormal below 6.1e-5 and overflow above 65504, so multiply by the fp32 scale
    # and round once; an fp16 out= computes fp32 per element (fp8 is exact in fp16), and Dynamo
    # refuses a strided out= so Inductor fuses it under compile.
    if _scale_dequant_one_pass_ok(x, s, dtype):
        return _scale_dequant_one_pass(x, s, dtype)
    if dtype != torch.float16:
        return x.to(dtype) * s.to(dtype)
    # out= has no autograd: a trainable weight or scale takes the fp32 expression (same bits).
    if torch.compiler.is_compiling() or (
        torch.is_grad_enabled() and (x.requires_grad or s.requires_grad)
    ):
        return (x.to(torch.float32) * s.to(torch.float32)).to(dtype)
    x16 = x.to(dtype)
    return torch.mul(x16, s.to(torch.float32), out = torch.empty_like(x16))


# At or below 4M elements the launch dominates on A100 and newer, and torch's two passes are no slower.
_SCALE_DEQUANT_MIN_NUMEL = 1 << 22


def _scale_dequant_one_pass_ok(x, s, dtype):
    # NVIDIA e4m3fn only; under compile only below sm89, where Inductor cannot emit fp8e4nv.
    if torch.compiler.is_compiling():
        # bf16 below sm80: Inductor never compiles the graph, so the torch expression runs eagerly as before.
        if not _fp8_e4m3fn_unsupported_in_trace(x) or _bf16_skipped_by_inductor(x, dtype):
            return False
    elif x.numel() <= _SCALE_DEQUANT_MIN_NUMEL:
        return False
    return (
        x.is_cuda
        and not _is_rocm_torch(torch)
        and x.dtype == torch.float8_e4m3fn
        and dtype in (torch.float16, torch.bfloat16, torch.float32)
        and x.dim() == 2
        and s.device == x.device
        and s.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and not (torch.is_grad_enabled() and (x.requires_grad or s.requires_grad))
        # The kernel indexes dense rows, so a transposed view must be a dense transpose.
        and (x.is_contiguous() or (_is_transposed_view(x) and x.t().is_contiguous()))
    )


@_opaque_under_compile(
    "fp8_scale_dequant",
    lambda x, s, dtype: torch.empty_like(x, dtype = dtype),
)
def _scale_dequant_one_pass(x: torch.Tensor, s: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    transposed = _is_transposed_view(x)
    if transposed:
        x = x.t()
    m, n = x.shape
    out = torch.empty((m, n), dtype = dtype, device = x.device)
    if out.numel() == 0:
        return out.t() if transposed else out
    xb = x.view(torch.uint8)
    BLOCK_M, BLOCK_N, num_warps = _SCALE_DEQUANT_TILE
    with _fp8_triton_device_context(x):
        _e4m3fn_scale_dequant_kernel[(triton.cdiv(m, BLOCK_M), triton.cdiv(n, BLOCK_N))](
            xb,
            s,
            out,
            m,
            n,
            0 if s.numel() == 1 else s.stride(0),
            BLOCK_M = BLOCK_M,
            BLOCK_N = BLOCK_N,
            SCALE_ON_COLS = transposed,
            ROUND_SCALE = dtype != torch.float16,
            LONG_INDEXING = long_indexing(xb, out, block = BLOCK_M * n),
            num_warps = num_warps,
            enable_fp_fusion = True,
        )
    return out.t() if transposed else out


def weight_dequant(
    x: torch.Tensor,
    s: torch.Tensor,
    dtype = torch.bfloat16,
):
    # Transposed views keep scales in storage order; square weights can't be told apart by shape.
    if _is_transposed_view(x):
        return weight_dequant(x.t(), s, dtype).t()
    # Per-tensor scale: single value for entire weight matrix
    if s.numel() == 1:
        return _scale_mul(x, s.view(1, 1), dtype)
    # Block scales with one column (in_features <= block_size[1]), not per-row scales.
    elif (block := _one_column_block_grid(x, s)) is not None:
        return _blockwise_weight_dequant_any_shape(x, s, block, dtype)
    # Row quantized weight: scale shape is (m, 1) or (n, 1)
    elif s.ndim == 2 and s.shape[1] == 1:
        if x.shape[0] == s.shape[0]:
            y = _scale_mul(x, s, dtype)
        elif x.shape[1] == s.shape[0]:
            # Sometimes called with the transpose of the weight.
            y = _scale_mul(x.t(), s, dtype)
            y = y.t()
        else:
            raise ValueError(f"Incompatible shapes {x.shape = }, {s.shape = }")
        return y
    else:
        # Block scales: the any-shape helper also gives fast_dequantize callers the pre-sm89 fallback.
        return _blockwise_weight_dequant_any_shape(
            x, s, getattr(s, "block_size", None) or [128, 128], dtype
        )


# Triton lowers fp32 -> e4m3 .to() on sm89 as rz -> f16 then rn -> e4m3 (double rounding, off torch's RNE near ties).
_FP8_RN_CAST = not _is_rocm_torch(torch) and os.environ.get("UNSLOTH_FP8_RN_CAST", "1") != "0"


def _fp8_rn_cast(tensor):
    return _FP8_RN_CAST and tensor.device.type == "cuda"


_FP8_ROWWISE_RN_CAST_BY_DEVICE = {}


def _fp8_rowwise_rn_cast(device):
    # Only sm_89 lowers .to(tl.float8e4nv) through fp16 (two roundings). sm_90+ already converts fp32 with one
    # cvt.rn, so the rowwise kernel and the compiled quantizer stay as they were there.
    rn = _FP8_ROWWISE_RN_CAST_BY_DEVICE.get(device)
    if rn is None:
        rn = _FP8_RN_CAST and tuple(torch.cuda.get_device_capability(device)) == (8, 9)
        _FP8_ROWWISE_RN_CAST_BY_DEVICE[device] = rn
    return rn


if hasattr(torch._dynamo, "assume_constant_result"):
    # The compiled per-row quantizer asks at trace time; the answer is fixed per device.
    _fp8_rowwise_rn_cast = torch._dynamo.assume_constant_result(_fp8_rowwise_rn_cast)


@triton.jit
def _to_e4m3(x, RN_CAST: tl.constexpr):  # RN_CAST: one cvt.rn PTX, fixed per process
    if RN_CAST:
        packed = tl.inline_asm_elementwise(
            "cvt.rn.satfinite.e4m3x2.f32 $0, $1, $1;",
            constraints = "=h,f",
            args = [x],
            dtype = tl.uint16,
            is_pure = True,
            pack = 1,
        )
        return packed.to(tl.uint8).to(tl.float8e4nv, bitcast = True)
    else:
        return x.to(tl.float8e4nv)


@triton.jit
def _to_e4m3_paired(x, RN_CAST: tl.constexpr):  # RN_CAST: one cvt.rn PTX per two elements
    if RN_CAST:
        # cvt.e4m3x2 d, a, b puts b in the low byte: element 0 ($1) low, element 1 ($2) high.
        packed = tl.inline_asm_elementwise(
            "cvt.rn.satfinite.e4m3x2.f32 $0, $2, $1;",
            constraints = "=h,f,f",
            args = [x],
            dtype = tl.uint8,
            is_pure = True,
            pack = 2,
        )
        return packed.to(tl.float8e4nv, bitcast = True)
    else:
        return x.to(tl.float8e4nv)


# Copied from huggingface.co/deepseek-ai/DeepSeek-V3 inference/kernel.py
@triton.jit
def act_quant_kernel(
    x_ptr,
    y_ptr,
    s_ptr,
    BLOCK_SIZE: tl.constexpr,  # fp8 quant block size
    LONG_INDEXING: tl.constexpr = False,  # int64 offsets past 2**31
    RN_CAST: tl.constexpr = False,  # fp32 -> e4m3 via one cvt.rn (CUDA only; fixed per process)
):
    pid = tl.program_id(axis = 0)
    if LONG_INDEXING:
        offs = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
    else:
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offs).to(tl.float32)
    s = tl.max(tl.abs(x)) / 448.0
    # All-zero row: keep scale at 1 so LoRA's zero dY does not become NaN (a deviation from the original
    # implementation).
    s = 1.0 if s == 0 else s
    y = _to_e4m3(x / s, RN_CAST)
    tl.store(y_ptr + offs, y)
    tl.store(s_ptr + pid, s)


@_opaque_under_compile(
    "fp8_act_quant",
    lambda x, block_size = 128: (
        x.new_empty(x.shape, dtype = torch.float8_e4m3fn),
        x.new_empty(*x.shape[:-1], x.shape[-1] // block_size, dtype = torch.float32),
    ),
)
def act_quant(x: torch.Tensor, block_size: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    if not x.is_contiguous():
        x = x.contiguous()
    assert x.shape[-1] % block_size == 0
    y = torch.empty_like(x, dtype = torch.float8_e4m3fn)
    s = x.new_empty(*x.size()[:-1], x.size(-1) // block_size, dtype = torch.float32)

    def grid(meta):
        return (triton.cdiv(x.numel(), meta["BLOCK_SIZE"]),)

    with _fp8_triton_device_context(x):
        act_quant_kernel[grid](
            x,
            y,
            s,
            BLOCK_SIZE = block_size,
            LONG_INDEXING = long_indexing(x),
            RN_CAST = _fp8_rn_cast(x),
            enable_fp_fusion = True,
        )
    return y, s


# Adapted from sgl-project/sglang python/sglang/srt/layers/quantization/fp8_kernel.py
# M (token rows) runtime: BLOCK_SIZE_M already buckets it; no extra %16 / == 1 variant per prompt length.
@triton.jit(do_not_specialize = ["M"])
def _w8a8_block_fp8_matmul(
    A,
    B,
    C,
    As,
    Bs,
    M,
    N,
    K,
    # Block size for block-wise quantization
    group_n,
    group_k,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_As_m,
    stride_As_k,
    stride_Bs_k,
    stride_Bs_n,
    # Added to the product before the one rounding into C, or None.
    D,
    stride_dm,
    stride_dn,
    BLOCK_SIZE_M: tl.constexpr,  # block size along M (rows)
    BLOCK_SIZE_N: tl.constexpr,  # block size along N (out features)
    BLOCK_SIZE_K: tl.constexpr,  # block size along K (in features)
    GROUP_SIZE_M: tl.constexpr,  # M tiles per swizzle group
    LONG_INDEXING: tl.constexpr = False,  # int64 offsets past 2**31
):
    """Triton-accelerated function used to perform linear operations (dot
    product) on input tensors `A` and `B` with block-wise quantization, and
    store the result in output tensor `C`.
    """

    pid = tl.program_id(axis = 0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    if LONG_INDEXING:
        offs_am = offs_am.to(tl.int64)
        offs_bn = offs_bn.to(tl.int64)
    a_ptrs = A + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = B + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    As_ptrs = As + offs_am * stride_As_m
    offs_bsn = offs_bn // group_n
    Bs_ptrs = Bs + offs_bsn * stride_Bs_n

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype = tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        a = tl.load(a_ptrs, mask = offs_k[None, :] < K - k * BLOCK_SIZE_K, other = 0.0)
        b = tl.load(b_ptrs, mask = offs_k[:, None] < K - k * BLOCK_SIZE_K, other = 0.0)

        k_start = k * BLOCK_SIZE_K
        offs_ks = k_start // group_k
        a_s = tl.load(As_ptrs + offs_ks * stride_As_k)
        b_s = tl.load(Bs_ptrs + offs_ks * stride_Bs_k)

        accumulator += tl.dot(a, b) * a_s[:, None] * b_s[None, :]
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    if LONG_INDEXING:
        offs_cm = offs_cm.to(tl.int64)
        offs_cn = offs_cn.to(tl.int64)
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    if D is not None:
        d_ptrs = D + stride_dm * offs_cm[:, None] + stride_dn * offs_cn[None, :]
        accumulator += tl.load(d_ptrs, mask = c_mask, other = 0.0).to(tl.float32)

    if C.dtype.element_ty == tl.bfloat16:
        c = accumulator.to(tl.bfloat16)
    elif C.dtype.element_ty == tl.float16:
        c = accumulator.to(tl.float16)
    else:
        c = accumulator.to(tl.float32)

    c_ptrs = C + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    tl.store(c_ptrs, c, mask = c_mask)


try:
    from triton.tools.tensor_descriptor import TensorDescriptor as _TensorDescriptor
except Exception:
    _TensorDescriptor = None

# UNSLOTH_FP8_TMA_GEMM=0 keeps the pointer kernel above on every GPU.
_FP8_TMA_GEMM = os.environ.get("UNSLOTH_FP8_TMA_GEMM", "1").strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
)
_TL_OUT_DTYPES = {torch.bfloat16: tl.bfloat16, torch.float16: tl.float16, torch.float32: tl.float32}


@triton.jit(do_not_specialize = ["M"])
def _w8a8_block_fp8_matmul_tma(
    a_desc,
    b_desc,
    c_desc,
    As,
    Bs,
    M,
    N,
    K,
    stride_As_m,
    stride_As_k,
    stride_Bs_k,
    stride_Bs_n,
    BLOCK_SIZE_M: tl.constexpr,  # block size along M (rows)
    BLOCK_SIZE_N: tl.constexpr,  # block size along N (out features)
    BLOCK_SIZE_K: tl.constexpr,  # block size along K (in features)
    GROUP_SIZE_M: tl.constexpr,  # M tiles per swizzle group
    NUM_STAGES: tl.constexpr,  # pipeline stages
    OUT_DTYPE: tl.constexpr,  # output dtype
):
    # _w8a8_block_fp8_matmul with A, B and C moved by TMA descriptors (out-of-range rows and K tail
    # are zero filled on load, clipped on store) and a pipelined K loop; same per-tile math and order,
    # so outputs are bitwise identical. BLOCK_SIZE_N == group_n and BLOCK_SIZE_K == group_k.
    pid = tl.program_id(axis = 0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
    As_ptrs = As + offs_am * stride_As_m
    Bs_ptrs = Bs + pid_n * stride_Bs_n

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype = tl.float32)
    for k in tl.range(0, tl.cdiv(K, BLOCK_SIZE_K), num_stages = NUM_STAGES):
        a = a_desc.load([pid_m * BLOCK_SIZE_M, k * BLOCK_SIZE_K])
        b = b_desc.load([pid_n * BLOCK_SIZE_N, k * BLOCK_SIZE_K])
        a_s = tl.load(As_ptrs + k * stride_As_k)
        b_s = tl.load(Bs_ptrs + k * stride_Bs_k)
        accumulator += tl.dot(a, b.T) * a_s[:, None] * b_s
    c_desc.store([pid_m * BLOCK_SIZE_M, pid_n * BLOCK_SIZE_N], accumulator.to(OUT_DTYPE))


@functools.lru_cache(maxsize = None)
def _fp8_tma_gemm_arch_at(index):
    # Measured on B200 only (2.2-2.4x over the pointer kernel at 8192-token training shapes): 4 stages
    # of 128 x 128 fp8 A and B tiles need 128 KB of shared memory, more than sm_120 / sm_89 have.
    return not _is_rocm_torch(torch) and torch.cuda.get_device_capability(index)[0] == 10


def _fp8_tma_gemm_disable(reason):
    global _FP8_TMA_GEMM
    if _FP8_TMA_GEMM:
        _FP8_TMA_GEMM = False
        logger.warning(
            f"Unsloth: TMA block FP8 GEMM disabled ({reason}); using the pointer kernel."
        )


def _fp8_tma_gemm_ok(A, B, C, BLOCK_SIZE_M, block_n, block_k, long_idx):
    if not _FP8_TMA_GEMM or _TensorDescriptor is None or torch.compiler.is_compiling():
        return False
    if A.device.type != "cuda" or C.dtype not in _TL_OUT_DTYPES or long_idx:
        return False
    if BLOCK_SIZE_M != 128 or block_n != 128 or block_k != 128:
        return False
    K = A.shape[-1]
    N = B.shape[0]
    # TMA: 16-byte aligned bases and row pitches.
    if K % 16 != 0 or (N * C.element_size()) % 16 != 0:
        return False
    if A.data_ptr() % 16 or B.data_ptr() % 16 or C.data_ptr() % 16:
        return False
    index = A.device.index if A.device.index is not None else torch.cuda.current_device()
    if not _fp8_tma_gemm_arch_at(index):
        return False
    checked = _FP8_TMA_SELF_CHECKED.get(index)
    if checked is None:
        if torch.cuda.is_current_stream_capturing():
            return False  # the self check allocates and syncs: run it outside graph capture
        checked = _FP8_TMA_SELF_CHECKED[index] = _fp8_tma_gemm_self_check(index)
    return checked


# from_tensor re-validates every field per call (~4 us each): validate once per (dtype, block shape).
_FP8_TMA_DESC_FIELDS = {}


def _fp8_tma_descriptor(tensor, rows, cols, block_shape):
    key = (tensor.dtype, block_shape)
    fields = _FP8_TMA_DESC_FIELDS.get(key)
    if fields is None:
        proto = _TensorDescriptor.from_tensor(tensor.view(rows, cols), list(block_shape))
        # Tensor-independent fields only: caching `base` would keep the first GEMM's tensor alive.
        fields = {
            k: v
            for k, v in (getattr(proto, "__dict__", None) or {}).items()
            if k not in ("base", "shape", "strides")
        }
        _FP8_TMA_DESC_FIELDS[key] = fields
    # A sliced weight's row pitch is not its width: keep from_tensor's real strides.
    if (
        not fields
        or rows <= 0
        or cols <= 0
        or tensor.numel() != rows * cols
        or not tensor.is_contiguous()
    ):
        return _TensorDescriptor.from_tensor(tensor.view(rows, cols), list(block_shape))
    desc = _TensorDescriptor.__new__(_TensorDescriptor)
    desc.__dict__.update(fields)
    desc.base = tensor
    desc.shape = [rows, cols]
    desc.strides = [cols, 1]
    desc.block_shape = list(block_shape)
    return desc


def _launch_fp8_tma_gemm(A, B, C, As, Bs, M, N, K, block_n, block_k):
    BLOCK_SIZE_M = 128
    a_desc = _fp8_tma_descriptor(A, M, K, (BLOCK_SIZE_M, block_k))
    b_desc = _fp8_tma_descriptor(B, N, K, (block_n, block_k))
    c_desc = _fp8_tma_descriptor(C, M, N, (BLOCK_SIZE_M, block_n))
    grid = (triton.cdiv(M, BLOCK_SIZE_M) * triton.cdiv(N, block_n),)
    _w8a8_block_fp8_matmul_tma[grid](
        a_desc,
        b_desc,
        c_desc,
        As,
        Bs,
        M,
        N,
        K,
        As.stride(-2),
        As.stride(-1),
        Bs.stride(1),
        Bs.stride(0),
        BLOCK_SIZE_M = BLOCK_SIZE_M,
        BLOCK_SIZE_N = block_n,
        BLOCK_SIZE_K = block_k,
        GROUP_SIZE_M = 8,
        NUM_STAGES = 4,
        OUT_DTYPE = _TL_OUT_DTYPES[C.dtype],
        num_warps = 8,
        enable_fp_fusion = True,
    )


def _fp8_gemm_must_raise(error):
    return (
        isinstance(error, torch.cuda.OutOfMemoryError)
        or type(error).__module__.startswith(("torch._dynamo", "torch._inductor"))
        or torch.compiler.is_compiling()
    )


_FP8_TMA_SELF_CHECKED = {}


def _fp8_tma_gemm_self_check(index):
    # Once per device: the TMA kernel must reproduce the pointer kernel bit for bit (ragged M, K tail).
    from torch.utils._python_dispatch import _disable_current_modes

    device = torch.device("cuda", index)
    try:
        with _disable_current_modes(), torch.no_grad():
            g = torch.Generator(device = device).manual_seed(3407)
            M, N, K = 200, 256, 400
            A = (torch.randn(M, K, device = device, generator = g) * 4).to(torch.float8_e4m3fn)
            B = (torch.randn(N, K, device = device, generator = g) * 4).to(torch.float8_e4m3fn)
            As = torch.rand(M, 4, device = device, generator = g) + 0.5
            Bs = torch.rand(2, 4, device = device, generator = g) + 0.5
            ref = torch.empty(M, N, device = device, dtype = torch.bfloat16)
            out = torch.empty_like(ref)
        with _disable_current_modes(), torch.no_grad(), _fp8_triton_device_context(A):
            _w8a8_block_fp8_matmul[(2 * 2,)](
                A,
                B,
                ref,
                As,
                Bs,
                M,
                N,
                K,
                128,
                128,
                A.stride(-2),
                A.stride(-1),
                B.stride(1),
                B.stride(0),
                ref.stride(-2),
                ref.stride(-1),
                As.stride(-2),
                As.stride(-1),
                Bs.stride(1),
                Bs.stride(0),
                None,
                0,
                0,
                BLOCK_SIZE_M = 128,
                BLOCK_SIZE_N = 128,
                BLOCK_SIZE_K = 128,
                GROUP_SIZE_M = 8,
                LONG_INDEXING = False,
                num_warps = 8,
                enable_fp_fusion = True,
            )
            _launch_fp8_tma_gemm(A, B, out, As, Bs, M, N, K, 128, 128)
            ok = torch.equal(out.view(torch.int16), ref.view(torch.int16))
    except Exception as error:
        if _fp8_gemm_must_raise(error):
            raise
        _fp8_tma_gemm_disable(f"{type(error).__name__}: {error}")
        return False
    if not ok:
        _fp8_tma_gemm_disable("self check mismatch")
    return ok


# cuBLASLt 1x128 x 128x128 block-scaled FP8 GEMM via F.scaled_mm (torch >= 2.10, cuBLASLt >= 12.9); torch
# refuses this recipe off sm_90. Below _MIN_M rows the Triton / torchao kernels are as fast or faster.
_FP8_CUBLAS_BLOCKWISE = os.environ.get("UNSLOTH_FP8_CUBLAS_BLOCKWISE", "1").strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
)
_FP8_CUBLAS_BLOCKWISE_MIN_M = int(os.environ.get("UNSLOTH_FP8_CUBLAS_BLOCKWISE_MIN_M", "1024"))
_FP8_CUBLAS_BLOCKWISE_OFF = set()  # device indices where the cuBLASLt call failed once
_SCALING_TYPE = getattr(F, "ScalingType", None)
_HAS_CUBLAS_BLOCKWISE = callable(getattr(F, "scaled_mm", None)) and all(
    hasattr(_SCALING_TYPE, name) for name in ("BlockWise1x128", "BlockWise128x128")
)


def _fp8_cublas_blockwise_ok(A, B, As, Bs, block_size, output_dtype):
    if not (_FP8_CUBLAS_BLOCKWISE and _HAS_CUBLAS_BLOCKWISE) or _is_rocm_torch(torch):
        return False
    index = _fp8_cublas_blockwise_device(A)
    if index is None or index in _FP8_CUBLAS_BLOCKWISE_OFF:
        return False
    if block_size is None or list(block_size) != [128, 128]:
        return False
    if output_dtype not in (torch.bfloat16, torch.float16):
        return False
    if A.dtype != torch.float8_e4m3fn or B.dtype != torch.float8_e4m3fn or B.ndim != 2:
        return False
    N, K = B.shape
    M = A.numel() // K if K else 0
    # K % 512: the weight scale's column stride must be 16-byte aligned.
    if M < max(_FP8_CUBLAS_BLOCKWISE_MIN_M, 1) or K % 512 or N % 16 or A.shape[-1] != K:
        return False
    if not B.is_contiguous() or tuple(Bs.shape) != ((N + 127) // 128, K // 128):
        return False
    if tuple(As.shape) != tuple(A.shape[:-1]) + (K // 128,) or As.dtype != torch.float32:
        return False
    return Bs.dtype in (torch.float32, torch.bfloat16, torch.float16)


@functools.lru_cache(maxsize = None)
def _fp8_cublas_blockwise_arch(index):
    return torch.cuda.get_device_capability(index)[0] == 9


def _fp8_cublas_blockwise_device(A):
    # The CUDA index of A when it lives on an sm_90 GPU, else None.
    if A.device.type != "cuda":
        return None
    index = A.device.index if A.device.index is not None else torch.cuda.current_device()
    return index if _fp8_cublas_blockwise_arch(index) else None


def _fp8_cublas_blockwise_matmul(A, B, As, Bs, block_size, output_dtype):
    """cuBLASLt block-scaled FP8 GEMM where it applies (see above), else None for the caller's kernel."""
    if not _fp8_cublas_blockwise_ok(A, B, As, Bs, block_size, output_dtype):
        return None
    N, K = B.shape
    M = A.numel() // K
    A2 = A.reshape(M, K)
    As2 = As.reshape(M, K // 128)
    # cuBLASLt rejects M % 4 != 0 and wants activation scales with stride exactly M: pad rows with zeros.
    Mp = (M + 3) // 4 * 4
    if Mp != M:
        A_pad = A2.new_zeros(Mp, K)
        A_pad[:M] = A2
        A2 = A_pad
        As_t = As2.new_ones(K // 128, Mp)
        As_t[:, :M] = As2.t()
    else:
        As_t = As2.t().contiguous()
    try:
        out = F.scaled_mm(
            A2,
            B.t(),
            As_t.t(),
            _SCALING_TYPE.BlockWise1x128,
            Bs.float().contiguous().t(),
            _SCALING_TYPE.BlockWise128x128,
            output_dtype = output_dtype,
        )
    except Exception as error:
        if _fp8_gemm_must_raise(error):
            raise
        index = _fp8_cublas_blockwise_device(A)
        _FP8_CUBLAS_BLOCKWISE_OFF.add(index)
        logger.warning(
            f"Unsloth: cuBLASLt block FP8 GEMM disabled on cuda:{index} "
            f"({type(error).__name__}: {str(error)[:200]}); using the Triton kernels."
        )
        return None
    if Mp != M:
        out = out[:M]
    return out.reshape(A.shape[:-1] + (N,))


@_opaque_under_compile(
    "fp8_block_matmul_triton",
    lambda A, B, As, Bs, block_size, output_dtype = torch.float32: A.new_empty(
        A.shape[:-1] + (B.shape[0],), dtype = output_dtype
    ),
)
def w8a8_block_fp8_matmul_triton(
    A: torch.Tensor,
    B: torch.Tensor,
    As: torch.Tensor,
    Bs: torch.Tensor,
    block_size: List[int],
    output_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Block-wise FP8 matmul."""
    return _w8a8_block_matmul(A, B, As, Bs, block_size, output_dtype)


def _w8a8_block_matmul(
    A,
    B,
    As,
    Bs,
    block_size,
    output_dtype,
    delta = None,
):
    """A @ B.t(), or delta + A @ B.t() rounded once (delta [M, N])."""
    if delta is None:
        C = _fp8_cublas_blockwise_matmul(A, B, As, Bs, block_size, output_dtype)
        if C is not None:
            return C
    if block_size is None:
        block_n, block_k = 128, 128
    else:
        assert len(block_size) == 2
        block_n, block_k = block_size[0], block_size[1]

    N, K = B.shape
    assert A.shape[-1] == B.shape[-1]
    assert A.shape[:-1] == As.shape[:-1] and A.is_contiguous()
    assert triton.cdiv(A.shape[-1], block_k) == As.shape[-1]
    assert B.ndim == 2 and B.is_contiguous() and Bs.ndim == 2
    assert triton.cdiv(N, block_n) == Bs.shape[0]
    assert triton.cdiv(K, block_k) == Bs.shape[1]

    M = A.numel() // A.shape[-1]
    C_shape = A.shape[:-1] + (N,)
    C = A.new_empty(C_shape, dtype = output_dtype)

    BLOCK_SIZE_M = 128
    if M < BLOCK_SIZE_M:
        BLOCK_SIZE_M = max(triton.next_power_of_2(M), 16)
    BLOCK_SIZE_K, BLOCK_SIZE_N = block_k, block_n

    def grid(META):
        return (triton.cdiv(M, META["BLOCK_SIZE_M"]) * triton.cdiv(N, META["BLOCK_SIZE_N"]),)

    LONG_INDEXING = long_indexing(A, B, C)
    with _fp8_triton_device_context(A):
        if delta is None and _fp8_tma_gemm_ok(
            A, B, C, BLOCK_SIZE_M, block_n, block_k, LONG_INDEXING
        ):
            try:
                _launch_fp8_tma_gemm(A, B, C, As, Bs, M, N, K, block_n, block_k)
                return C
            except Exception as error:
                if _fp8_gemm_must_raise(error):
                    raise
                _fp8_tma_gemm_disable(f"{type(error).__name__}: {error}")
        _w8a8_block_fp8_matmul[grid](
            A,
            B,
            C,
            As,
            Bs,
            M,
            N,
            K,
            block_n,
            block_k,
            A.stride(-2),
            A.stride(-1),
            B.stride(1),
            B.stride(0),
            C.stride(-2),
            C.stride(-1),
            As.stride(-2),
            As.stride(-1),
            Bs.stride(1),
            Bs.stride(0),
            delta,
            0 if delta is None else delta.stride(0),
            0 if delta is None else delta.stride(1),
            BLOCK_SIZE_M = BLOCK_SIZE_M,
            BLOCK_SIZE_N = BLOCK_SIZE_N,
            BLOCK_SIZE_K = BLOCK_SIZE_K,
            GROUP_SIZE_M = 8,
            LONG_INDEXING = LONG_INDEXING,
            # Default 4 warps starve 128x128 tiles (8 is 1.3-2.1x faster from M >= 128); smaller decode tiles gain nothing.
            num_warps = 8 if BLOCK_SIZE_M == 128 else 4,
            enable_fp_fusion = True,
        )
    return C


# Decode-sized M: act_quant fused into a narrow-N w8a8 GEMM; the 128 x 128 tile above runs only N / 128 programs.
@triton.jit(do_not_specialize = ["M"])
def _w8a8_block_fp8_small_m(
    X,
    B,
    C,
    Bs,
    P,
    L,
    M,
    N,
    K,
    stride_xm,
    stride_bn,
    stride_cm,
    stride_Bs_n,
    stride_Bs_k,
    KB_PER_SPLIT,
    GROUP_N: tl.constexpr,  # weight scale block along N
    BLOCK_SIZE_M: tl.constexpr,  # block size along M (rows)
    BLOCK_SIZE_N: tl.constexpr,  # block size along N (out features)
    BLOCK_SIZE_K: tl.constexpr,  # block size along K (in features)
    SPLIT_K: tl.constexpr,  # split-K factor
    RN_CAST: tl.constexpr = False,  # fp32 -> e4m3 via one cvt.rn (CUDA only; fixed per process)
):
    pid_n = tl.program_id(axis = 0)
    pid_k = tl.program_id(axis = 1)
    offs_m = tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    m_mask = offs_m < M
    n_mask = offs_n < N
    x_ptrs = X + offs_m[:, None] * stride_xm + offs_k[None, :]
    b_ptrs = B + offs_k[:, None] + offs_n[None, :] * stride_bn
    bs_ptrs = Bs + (offs_n // GROUP_N) * stride_Bs_n
    kb_start = pid_k * KB_PER_SPLIT
    kb_end = tl.minimum(kb_start + KB_PER_SPLIT, tl.cdiv(K, BLOCK_SIZE_K))

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype = tl.float32)
    for kb in range(kb_start, kb_end):
        k0 = kb * BLOCK_SIZE_K
        # Same quantization as act_quant_kernel: per row and 128 block, scale max|x| / 448, 1 when all zero.
        x = tl.load(x_ptrs + k0, mask = m_mask[:, None], other = 0.0).to(tl.float32)
        a_s = tl.max(tl.abs(x), axis = 1) / 448.0
        a_s = tl.where(a_s == 0, 1.0, a_s)
        a = _to_e4m3(x / a_s[:, None], RN_CAST)
        b = tl.load(b_ptrs + k0, mask = n_mask[None, :], other = 0.0)
        b_s = tl.load(bs_ptrs + kb * stride_Bs_k, mask = n_mask, other = 0.0)
        accumulator += tl.dot(a, b) * a_s[:, None] * b_s[None, :]

    c_ptrs = C + offs_m[:, None] * stride_cm + offs_n[None, :]
    c_mask = m_mask[:, None] & n_mask[None, :]
    if SPLIT_K == 1:
        tl.store(c_ptrs, accumulator.to(C.dtype.element_ty), mask = c_mask)
    else:
        # Deterministic split K: every split stores its partial, the last to arrive sums them in split order.
        p_ptrs = P + offs_m[:, None] * N + offs_n[None, :]
        tl.store(p_ptrs + pid_k * M * N, accumulator, mask = c_mask)
        tl.debug_barrier()
        arrived = tl.atomic_add(L + pid_n, 1, sem = "acq_rel")
        if arrived == SPLIT_K - 1:
            total = tl.load(p_ptrs, mask = c_mask, other = 0.0, cache_modifier = ".cg")
            for s in range(1, SPLIT_K):
                total += tl.load(p_ptrs + s * M * N, mask = c_mask, other = 0.0, cache_modifier = ".cg")
            tl.store(c_ptrs, total.to(C.dtype.element_ty), mask = c_mask)


_FP8_BLOCK_SMALL_M = os.environ.get("UNSLOTH_FP8_BLOCK_SMALL_M", "1") != "0"
_SMALL_M_MAX = 16


# Fitted on full config sweeps (L4, RTX PRO 6000; checked on B200): the widest N tile that still gives
# 2 tiles per SM, then split K while the grid stays within 4 programs per SM and each split keeps 8+ K blocks.
_SMALL_M_STAGES = {16: 5, 32: 4, 64: 3, 128: 4}


def _small_m_config(M, N, K, device):
    """(BLOCK_SIZE_N, SPLIT_K, num_warps, num_stages) for the fused small-M kernel; depends on N, K only."""
    sms = _sm_count(device)
    block_n = 16
    for candidate in (128, 64, 32):
        if triton.cdiv(N, candidate) >= 2 * sms:
            block_n = candidate
            break
    tiles = triton.cdiv(N, block_n)
    k_blocks = triton.cdiv(K, 128)
    split_k = 1
    while tiles * split_k * 2 <= 4 * sms and k_blocks // (split_k * 2) >= 8:
        split_k *= 2
    return block_n, split_k, 4, _SMALL_M_STAGES[block_n]


def can_use_fp8_block_small_m(X, weight, weight_scale, block_size):
    # Eager only: under torch.compile the M bound below would guard on the symbolic M and recompile.
    # torchao writes bf16 only (fp16 falls to act_quant + Triton GEMM), so fp16 keeps the fused kernel.
    if (
        not _FP8_BLOCK_SMALL_M
        or (fp8_block_matmul is not w8a8_block_fp8_matmul_triton and X.dtype != torch.float16)
        or torch.compiler.is_compiling()
    ):
        return False
    if not X.is_cuda or X.dtype not in (torch.bfloat16, torch.float16):
        return False
    if list(block_size) != [128, 128] or weight.dtype != torch.float8_e4m3fn:
        return False
    K = X.shape[-1]
    M = X.numel() // K if K else 0
    N = weight.shape[0]
    if not (1 <= M <= _SMALL_M_MAX) or weight.shape[1] != K or K % 128 or N % 16:
        return False
    # Checkpoints store weight_scale_inv in bf16 too; the kernel promotes it exactly as the w8a8 one does.
    if weight_scale.dtype not in (torch.float32, torch.bfloat16, torch.float16) or tuple(
        weight_scale.shape
    ) != (triton.cdiv(N, 128), K // 128):
        return False
    return not long_indexing(X, weight)


@_opaque_under_compile(
    "fp8_block_small_m_linear",
    lambda X, weight, weight_scale: X.new_empty(X.shape[:-1] + (weight.shape[0],)),
)
def fp8_block_small_m_linear(X, weight, weight_scale):
    """act_quant(X) then the w8a8 block matmul in one launch, for M <= _SMALL_M_MAX rows."""
    if not X.is_contiguous():
        X = X.contiguous()
    N, K = weight.shape
    M = X.numel() // K
    out = X.new_empty(X.shape[:-1] + (N,))
    block_n, split_k, warps, stages = _small_m_config(M, N, K, X.device)
    k_blocks = triton.cdiv(K, 128)
    kb_per_split = triton.cdiv(k_blocks, split_k)
    split_k = triton.cdiv(k_blocks, kb_per_split)
    tiles = triton.cdiv(N, block_n)
    if split_k > 1:
        partial = torch.empty((split_k, M, N), device = X.device, dtype = torch.float32)
        arrivals = torch.zeros(tiles, device = X.device, dtype = torch.int32)
    else:
        partial = arrivals = out
    with _fp8_triton_device_context(X, static_device_count = True):
        _w8a8_block_fp8_small_m[(tiles, split_k)](
            X,
            weight,
            out,
            weight_scale,
            partial,
            arrivals,
            M,
            N,
            K,
            K,
            weight.stride(0),
            N,
            weight_scale.stride(0),
            weight_scale.stride(1),
            kb_per_split,
            GROUP_N = 128,
            BLOCK_SIZE_M = 16,
            BLOCK_SIZE_N = block_n,
            BLOCK_SIZE_K = 128,
            SPLIT_K = split_k,
            RN_CAST = _fp8_rn_cast(X),
            num_warps = warps,
            num_stages = stages,
            enable_fp_fusion = True,
        )
    return out


@_opaque_under_compile(
    "fp8_block_matmul_torchao",
    lambda A, B, As, Bs, block_size, output_dtype = torch.bfloat16: A.new_empty(
        A.shape[:-1] + (B.shape[0],), dtype = output_dtype
    ),
)
def torchao_block_matmul(
    act_q: torch.Tensor,
    weight_q: torch.Tensor,
    act_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    block_size: List[int],
    output_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    # torchao's kernel indexes in int32 too, so route launches past 2**31 elements to the int64 one.
    # It also reads the weight scale with block_size[1] along N, writes bf16 only (fp16 outputs would
    # round through bf16), and is slower on some GPUs (_prefer_triton_block_matmul_at).
    # Empty inputs (an MoE expert that got no tokens) too: torchao buckets M with log2(M).
    out = _fp8_cublas_blockwise_matmul(
        act_q, weight_q, act_scale, weight_scale, block_size, output_dtype
    )
    if out is not None:
        return out
    if (
        act_q.numel() == 0
        or output_dtype != torch.bfloat16
        or long_indexing(act_q, weight_q)
        or (act_q.numel() // act_q.shape[-1] * weight_q.shape[0] >= 2**31)
        or block_size[0] != block_size[1]
        or _prefer_triton_block_matmul_at(act_q.device, act_q.numel() // act_q.shape[-1])
    ):
        return w8a8_block_fp8_matmul_triton(
            act_q, weight_q, act_scale, weight_scale, block_size, output_dtype = output_dtype
        )
    with _fp8_triton_device_context(act_q):
        out = torchao_blockwise_gemm(
            act_q.contiguous(),
            act_scale.contiguous(),
            weight_q.contiguous(),
            weight_scale.contiguous(),
            block_size = block_size[1],
        )
    return out.to(output_dtype)


def _prefer_triton_block_matmul_at(device, M):
    # Outputs match bit for bit, so this is speed only (torchao 0.18, Llama-8B shapes):
    # sm_89 (L4): torchao is 1.73x slower than the pointer kernel at K = 14336, a net loss per layer.
    # sm_100: above 64 rows w8a8_block_fp8_matmul_triton takes BLOCK_SIZE_M = 128 and the TMA kernel
    # (~2x torchao); at 64 rows or fewer it runs the pointer kernel, which torchao beats by 1.1-2.3x.
    if device.type != "cuda" or _is_rocm_torch(torch):
        return False
    index = device.index if device.index is not None else torch.cuda.current_device()
    if tuple(torch.cuda.get_device_capability(index)) == (8, 9):
        return True
    return (
        M > 64 and _FP8_TMA_GEMM and _TensorDescriptor is not None and _fp8_tma_gemm_arch_at(index)
    )


def _select_fp8_block_matmul():
    # torchao_block_matmul hands each call to the Triton function where that is faster; pick Triton
    # outright only when every GPU prefers it at every M (sm_89), which also keeps the fused small-M
    # kernel there for bf16 (can_use_fp8_block_small_m), as torchao beats it on sm_90 / sm_100 / sm_120.
    if torchao_blockwise_gemm is None:
        return w8a8_block_fp8_matmul_triton
    count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if count and all(
        _prefer_triton_block_matmul_at(torch.device("cuda", i), 1) for i in range(count)
    ):
        return w8a8_block_fp8_matmul_triton
    return torchao_block_matmul


# fbgemm <= 1.3.0 silently corrupts blockwise outputs for some shapes (fixed in 1.4.0), so never
# use it for block FP8. Preference: fbgemm (>=1.4.0) > torchao > triton (similar outputs/losses),
# except where the Triton kernels beat torchao (_prefer_triton_block_matmul_at).
fp8_block_matmul = _select_fp8_block_matmul()


def _fp8_block_add_default():
    # sm_90 (cuBLAS) and sm_100 (TMA) have faster block GEMMs than the pointer kernel, and neither can add to delta.
    if _is_rocm_torch(torch) or not torch.cuda.is_available():
        return True
    count = torch.cuda.device_count()
    return all(torch.cuda.get_device_capability(i)[0] not in (9, 10) for i in range(count))


# Read once: _fp8_add_operands is traced under torch.compile.
_FP8_BLOCK_ADD = _fp8_block_add_default()


def _rocm_fp8e4nv_kernel_supported(device):
    # AMD triton's supported_fp8_dtypes (third_party/amd/backend/compiler.py): no fp8e4nv before 3.3;
    # 3.3 adds gfx940-942 / gfx950, 3.4 gfx942 / gfx950 / gfx12*, and 3.5+ lists it on every arch
    # (software-emulated without OCP fp8 hardware; ran correctly on gfx1151 with triton 3.6).
    try:
        version = Version(triton.__version__).release[:2]
        if version >= (3, 5):
            return True
        if version < (3, 3):
            return False
        arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0].lower()
    except Exception:
        return False
    if version >= (3, 4):
        return arch in ("gfx942", "gfx950") or arch.startswith("gfx12")
    return arch in ("gfx940", "gfx941", "gfx942", "gfx950")


def _triton_release():
    # Compiled decode steps trace the gates below; torch 2.7 dynamo graph breaks inside packaging's Version.
    try:
        major, minor = triton.__version__.split(".")[:2]
        return int(major), int(minor)
    except Exception:
        return Version(triton.__version__).release[:2]


@functools.lru_cache(maxsize = None)
def _fp8_gemv_miscompiles(device):
    # Triton 3.3 miscompiles this GEMV on Blackwell (garbage rows at BLOCK_N 4/8); 3.4 is exact.
    if _is_rocm_torch(torch):
        return False
    try:
        return torch.cuda.get_device_capability(device) >= (10, 0) and _triton_release() < (3, 4)
    except Exception:
        return True


@functools.lru_cache(maxsize = None)
def _fp8_device_lacks_kernel(device):
    # A device's capability cannot change, so look it up once. Tests that simulate another
    # card must call _fp8_device_lacks_kernel.cache_clear().
    if _is_rocm_torch(torch):
        return not _rocm_fp8e4nv_kernel_supported(device)
    return torch.cuda.get_device_capability(device) < (8, 9)


@functools.lru_cache(maxsize = None)
def _rocm_fp8_mma_arch(device):
    # CDNA3 / CDNA4 (gfx94x / gfx950) and RDNA4 (gfx12) have fp8 matrix cores; every other gfx arch emulates.
    try:
        arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0].lower()
    except Exception:
        return False
    return arch.startswith(("gfx94", "gfx95", "gfx12"))


def _fp8_device_lacks_mma(device):
    # Triton 3.5+ emulates fp8e4nv on every ROCm arch; torchao's block GEMM then autotunes per new row count and a
    # training step never finishes (gfx1100 / gfx1151), so these dequantize as below sm89.
    if _fp8_device_lacks_kernel(device):
        return True
    return _is_rocm_torch(torch) and not _rocm_fp8_mma_arch(device)


# gfx11: byte decoder measured 7.5x faster than the torch loop on gfx1151, bit-identical for bf16 / fp32.
_HIP_FP8_BYTES_DEQUANT = os.environ.get("UNSLOTH_FP8_HIP_BYTES_DEQUANT", "1") != "0"


@functools.lru_cache(maxsize = None)
def _rocm_bytes_dequant_arch(device):
    try:
        arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0].lower()
    except Exception:
        return False
    return arch.startswith("gfx11")


def _hip_bytes_dequant(device, out_dtype):
    # fp16 only with the integer rounding: the plain cast fuses into v_fma_mixlo_f16.
    if out_dtype == torch.float16 and not _fp8_exact_f16_round(out_dtype):
        return False
    return _HIP_FP8_BYTES_DEQUANT and _rocm_bytes_dequant_arch(device)


def _fp8_kernel_unsupported(tensor, kernel_dtype = None):
    """True when triton here cannot compile this fp8 dtype (fp8e4nv from sm89 on, compared as major
    and minor; ROCm uses gfx arch and triton version); forwards pass kernel_dtype e4m3fn since
    act_quant always emits it, even for e5m2 weights."""
    return (
        tensor.is_cuda
        and (tensor.dtype if kernel_dtype is None else kernel_dtype) == torch.float8_e4m3fn
        and _fp8_device_lacks_kernel(tensor.device)
    )


def _fp8_lacks_kernel_per_device():
    try:
        count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        return tuple(_fp8_device_lacks_kernel(torch.device("cuda", i)) for i in range(count))
    except Exception:
        return ()


# Read once: a capability query while tracing can graph-break a compiled region.
_FP8_DEVICE_LACKS_KERNEL = _fp8_lacks_kernel_per_device()


def _fp8_e4m3fn_unsupported_in_trace(tensor):
    if not tensor.is_cuda or tensor.dtype != torch.float8_e4m3fn:
        return False
    index = tensor.device.index if tensor.device.index is not None else torch.cuda.current_device()
    return index < len(_FP8_DEVICE_LACKS_KERNEL) and _FP8_DEVICE_LACKS_KERNEL[index]


def _native_bf16_per_device():
    try:
        count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        return tuple(torch.cuda.get_device_capability(i)[0] >= 8 for i in range(count))
    except Exception:
        return ()


# Inductor skips (SkipFrame) any graph with a bf16 input or output on a card without native bf16 (sm_75):
# Dynamo then traces each nested frame alone, and an opaque op's body breaks fullgraph there.
_CUDA_NATIVE_BF16 = _native_bf16_per_device()


def _bf16_skipped_by_inductor(tensor, dtype):
    if dtype != torch.bfloat16 or not tensor.is_cuda or _is_rocm_torch(torch):
        return False
    index = tensor.device.index if tensor.device.index is not None else torch.cuda.current_device()
    return index < len(_CUDA_NATIVE_BF16) and not _CUDA_NATIVE_BF16[index]


@triton.jit
def _fp8_rowwise_gemv_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    y_ptr,
    N,
    K,
    stride_wn,
    BLOCK_N: tl.constexpr,  # block size along N (out features)
    BLOCK_K: tl.constexpr,  # block size along K (in features)
    LONG_INDEXING: tl.constexpr = False,  # int64 offsets past 2**31
):
    pid = tl.program_id(0)
    # Widen before the multiply: row * stride_wn overflows int32 past 2^31 weight elements.
    if LONG_INDEXING:
        pid = pid.to(tl.int64)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_N, BLOCK_K), dtype = tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(x_ptr + offs_k, mask = offs_k < K, other = 0.0).to(tl.float32)
        w = tl.load(
            w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :],
            mask = (offs_n[:, None] < N) & (offs_k[None, :] < K),
            other = 0.0,
        ).to(tl.float32)
        acc += w * x[None, :]
    s = tl.load(s_ptr + offs_n, mask = offs_n < N, other = 0.0).to(tl.float32)
    y = tl.sum(acc, axis = 1) * s
    tl.store(y_ptr + offs_n, y.to(y_ptr.dtype.element_ty), mask = offs_n < N)


# Batched decode (2..16 rows): each weight tile is read once for every row, no 16-bit weight copy.
# UNSLOTH_FP8_GEMV_ROWS=0 restores the dequantize path.
_FP8_GEMV_MAX_ROWS = 16
_FP8_GEMV_ROWS = os.environ.get("UNSLOTH_FP8_GEMV_ROWS", "1").strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
)


@triton.jit(do_not_specialize = ["M"])
def _fp8_rowwise_gemv_rows_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    y_ptr,
    p_ptr,
    M,
    N,
    K,
    stride_wn,
    BLOCK_M: tl.constexpr,  # rows per program
    BLOCK_N: tl.constexpr,  # block size along N (out features)
    BLOCK_K: tl.constexpr,  # block size along K (in features)
    SPLIT_K: tl.constexpr,  # split-K factor
    LONG_INDEXING: tl.constexpr = False,  # int64 offsets past 2**31
):
    pid = tl.program_id(0)
    pid_k = tl.program_id(1)
    if LONG_INDEXING:
        pid = pid.to(tl.int64)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype = tl.float32)
    k_per = tl.cdiv(tl.cdiv(K, SPLIT_K), BLOCK_K) * BLOCK_K
    k_lo = pid_k * k_per
    for k0 in range(k_lo, tl.minimum(k_lo + k_per, K), BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(
            x_ptr + offs_m[:, None] * K + offs_k[None, :],
            mask = (offs_m[:, None] < M) & (offs_k[None, :] < K),
            other = 0.0,
        )
        # e4m3 values are exact in bf16 / fp16, so the dot sees the stored weights unrounded.
        w = tl.load(
            w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :],
            mask = (offs_n[:, None] < N) & (offs_k[None, :] < K),
            other = 0.0,
        ).to(x.dtype)
        acc = tl.dot(x, tl.trans(w), acc, input_precision = "ieee", out_dtype = tl.float32)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    if SPLIT_K == 1:
        s = tl.load(s_ptr + offs_n, mask = offs_n < N, other = 0.0).to(tl.float32)
        y = acc * s[None, :]
        tl.store(
            y_ptr + offs_m[:, None] * N + offs_n[None, :], y.to(y_ptr.dtype.element_ty), mask = mask
        )
    else:
        # fp32 partials, summed in a fixed order by the reduce kernel: deterministic, no atomics.
        tl.store(p_ptr + (pid_k * M + offs_m[:, None]) * N + offs_n[None, :], acc, mask = mask)


@triton.jit(do_not_specialize = ["M"])
def _fp8_rowwise_gemv_rows_reduce(
    p_ptr,
    s_ptr,
    y_ptr,
    M,
    N,
    SPLIT_K: tl.constexpr,  # split-K factor
    BLOCK: tl.constexpr,  # block size
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < M * N
    acc = tl.zeros((BLOCK,), dtype = tl.float32)
    for k in tl.static_range(SPLIT_K):
        acc += tl.load(p_ptr + k * M * N + offs, mask = mask, other = 0.0)
    s = tl.load(s_ptr + offs % N, mask = mask, other = 0.0).to(tl.float32)
    tl.store(y_ptr + offs, (acc * s).to(y_ptr.dtype.element_ty), mask = mask)


def _fp8_rows_config(N, K, dtype):
    """(BLOCK_N, BLOCK_K, SPLIT_K, num_warps, num_stages) from a sweep; split K only for long K or narrow N."""
    if _FP8_ROWS_CONFIG_OVERRIDE is not None:
        return _FP8_ROWS_CONFIG_OVERRIDE
    if K >= 8192:
        return (64 if dtype == torch.float16 else 32), 128, 8, 4, 4
    if N <= 1024 and K >= 4096:
        return 32, 128, 8, 4, 4
    block_n = 16 if N <= 2048 else (64 if N >= 12288 and dtype == torch.float16 else 32)
    return block_n, 256, 1, 4, 4


_FP8_ROWS_CONFIG_OVERRIDE = None


def _fp8_rowwise_gemv_rows(X, weight, scale, out, rows):
    N, K = weight.shape
    block_n, block_k, split_k, warps, stages = _fp8_rows_config(N, K, X.dtype)
    partials = (
        torch.empty((split_k, rows, N), device = X.device, dtype = torch.float32)
        if split_k > 1
        else out
    )
    with _fp8_triton_device_context(X, static_device_count = True):
        _fp8_rowwise_gemv_rows_kernel[(triton.cdiv(N, block_n), split_k)](
            X,
            weight,
            scale,
            out,
            partials,
            rows,
            N,
            K,
            weight.stride(0),
            BLOCK_M = _FP8_GEMV_MAX_ROWS,
            BLOCK_N = block_n,
            BLOCK_K = block_k,
            SPLIT_K = split_k,
            LONG_INDEXING = long_indexing(weight),
            num_warps = warps,
            num_stages = stages,
            enable_fp_fusion = True,
        )
        if split_k > 1:
            _fp8_rowwise_gemv_rows_reduce[(triton.cdiv(rows * N, 1024),)](
                partials, scale, out, rows, N, SPLIT_K = split_k, BLOCK = 1024, enable_fp_fusion = True
            )
    return out


def can_use_fp8_rowwise_gemv(X, weight, weight_scale):
    if not (X.is_cuda and weight.is_cuda and X.dtype in (torch.bfloat16, torch.float16)):
        return False
    if weight.dtype != torch.float8_e4m3fn or weight.dim() != 2 or not weight.is_contiguous():
        return False
    if X.shape[-1] != weight.shape[1]:
        return False
    rows = X.numel() // X.shape[-1]
    if rows != 1 and not (2 <= rows <= _FP8_GEMV_MAX_ROWS and _FP8_GEMV_ROWS):
        return False
    # Exactly one scale per output row: a block grid can have N elements by coincidence.
    if (
        tuple(weight_scale.shape) not in ((weight.shape[0], 1), (weight.shape[0],))
        or weight.shape[0] == 1
    ):
        return False
    if torch.is_grad_enabled() and (X.requires_grad or weight.requires_grad):
        return False
    if _fp8_kernel_unsupported(weight):
        return False
    if not _fp8_gemv_miscompiles(weight.device):
        return True
    if rows != 1:
        return False
    # Triton 3.3 is exact at BLOCK_N 1 (N <= 4096); beats dequant + matmul when N >= 256 or K <= 4096 (RTX PRO 6000).
    N, K = weight.shape
    return N <= 4096 and (N >= 256 or K <= 4096) and _triton_builds_blackwell()


@functools.lru_cache(maxsize = None)
def _triton_builds_blackwell():
    # Triton 3.2 bundles a ptxas without sm_100 / sm_120.
    try:
        return _triton_release() >= (3, 3)
    except Exception:
        return False


def fp8_rowwise_gemv(X, weight, weight_scale):
    """X @ (weight * weight_scale).T for up to _FP8_GEMV_MAX_ROWS tokens without a 16-bit weight copy."""
    N, K = weight.shape
    out = torch.empty((*X.shape[:-1], N), device = X.device, dtype = X.dtype)
    if not X.is_contiguous():
        X = X.contiguous()
    scale = weight_scale if weight_scale.is_contiguous() else weight_scale.contiguous()
    rows = X.numel() // K
    if rows != 1:
        return _fp8_rowwise_gemv_rows(X, weight, scale, out, rows)
    block_n = 1 if N <= 4096 else (4 if N <= 32768 else 8)
    with _fp8_triton_device_context(X, static_device_count = True):
        _fp8_rowwise_gemv_kernel[(triton.cdiv(N, block_n),)](
            X,
            weight,
            scale,
            out,
            N,
            K,
            weight.stride(0),
            BLOCK_N = block_n,
            BLOCK_K = 512,
            LONG_INDEXING = long_indexing(weight),
            num_warps = 2,
            enable_fp_fusion = True,
        )
    return out


# Block-FP8 decode GEMV (1-16 tokens): reads the fp8 weight once, unquantized activations.
# UNSLOTH_FP8_BLOCK_GEMV=0 disables it.
_FP8_BLOCK_GEMV = os.environ.get("UNSLOTH_FP8_BLOCK_GEMV", "1").strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
)
_FP8_BLOCK_GEMV_MAX_ROWS = 16


# M stays unspecialized: one compiled variant for batch 1-16.
@triton.jit(do_not_specialize = ["M", "stride_ys"])
def _fp8_block_gemv_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    y_ptr,
    M,
    N,
    K,
    K_PER_SPLIT,
    stride_xm,
    stride_wn,
    stride_sn,
    stride_sk,
    stride_ys,
    stride_ym,
    GROUP_N: tl.constexpr,  # weight scale block along N
    GROUP_K: tl.constexpr,  # weight scale block along K
    BLOCK_M: tl.constexpr,  # rows per program
    BLOCK_N: tl.constexpr,  # block size along N (out features)
    BLOCK_K: tl.constexpr,  # block size along K (in features)
    LONG_INDEXING: tl.constexpr = False,  # int64 offsets past 2**31
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    if LONG_INDEXING:
        pid_n = pid_n.to(tl.int64)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, BLOCK_M)
    mask_n = offs_n < N
    mask_m = offs_m < M
    s_rows = s_ptr + (offs_n // GROUP_N) * stride_sn
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype = tl.float32)
    k_begin = pid_k * K_PER_SPLIT
    k_end = tl.minimum(k_begin + K_PER_SPLIT, K)
    for k0 in range(k_begin, k_end, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < k_end
        x = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :],
            mask = mask_m[:, None] & mask_k[None, :],
            other = 0.0,
        )
        # e4m3 values are exact in bf16 and fp16, so the dot sees the stored weight.
        w = tl.load(
            w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :],
            mask = mask_n[:, None] & mask_k[None, :],
            other = 0.0,
        ).to(x.dtype)
        s = tl.load(s_rows + (k0 // GROUP_K) * stride_sk, mask = mask_n, other = 0.0).to(tl.float32)
        acc += tl.dot(x, tl.trans(w), out_dtype = tl.float32) * s[None, :]
    y = y_ptr + pid_k * stride_ys + offs_m[:, None] * stride_ym + offs_n[None, :]
    tl.store(y, acc.to(y_ptr.dtype.element_ty), mask = mask_m[:, None] & mask_n[None, :])


def _fp8_block_size(weight, weight_scale):
    return list(
        getattr(weight, "block_size", None)
        or getattr(weight_scale, "block_size", None)
        or [128, 128]
    )


def _fp8_block_gemv_weight_ok(weight, weight_scale):
    # Cached per (weight, scale): 0 = never, else max decode rows.
    if (
        not weight.is_cuda
        or weight.dtype != torch.float8_e4m3fn
        or weight.dim() != 2
        or not weight.is_contiguous()
    ):
        return 0
    N, K = weight.shape
    # Only where never slower than the block GEMM (L4, RTX PRO 6000; L2 flushed and hot). Small parts cap
    # rows at 8, and 2 over 8M elements (L4 2048 x 6144: 16 rows 1.98x the GEMM's time).
    small_gpu = _sm_count(weight.device) < 100
    if 2 * N > K or (small_gpu and N * K > _FP8_BLOCK_GEMV_SMALL_GPU_MAX_ELEMS):
        return 0
    max_rows = _FP8_BLOCK_GEMV_MAX_ROWS
    if small_gpu:
        max_rows = 2 if N * K > _FP8_BLOCK_GEMV_SMALL_GPU_MAX_ELEMS // 2 else 8
    if (
        weight_scale.ndim != 2
        or weight_scale.dtype not in (torch.float32, torch.bfloat16, torch.float16)
        or weight_scale.device != weight.device
    ):
        return 0
    block_size = _fp8_block_size(weight, weight_scale)
    if len(block_size) != 2:
        return 0
    group_n, group_k = int(block_size[0]), int(block_size[1])
    if tuple(weight_scale.shape) != (triton.cdiv(N, group_n), triton.cdiv(K, group_k)):
        return 0
    if group_n < 1 or group_k < 16 or group_k & (group_k - 1):
        return 0
    if _fp8_kernel_unsupported(weight):
        return 0
    # Triton 3.3 miscompiles fp8 GEMVs on Blackwell; keep the GEMM there.
    return 0 if _fp8_gemv_miscompiles(weight.device) else max_rows


def can_use_fp8_block_gemv(X, weight, weight_scale):
    # Not validated on ROCm yet.
    if not _FP8_BLOCK_GEMV or _is_rocm_torch(torch):
        return False
    cached = getattr(weight, "_unsloth_fp8_block_gemv", None)
    if cached is not None and cached[0] is weight_scale:
        weight_ok = cached[1]  # max decode rows, 0 = never
    else:
        weight_ok = _fp8_block_gemv_weight_ok(weight, weight_scale)
        if not torch.compiler.is_compiling():
            weight._unsloth_fp8_block_gemv = (weight_scale, weight_ok)
    if not weight_ok:
        return False
    if not (X.is_cuda and X.dtype in (torch.bfloat16, torch.float16)) or X.device != weight.device:
        return False
    K = weight.shape[1]
    if X.shape[-1] != K:
        return False
    rows = X.numel() // K
    if not 1 <= rows <= weight_ok or (X.dim() >= 3 and X.shape[-2] != 1):
        return False
    return not (torch.is_grad_enabled() and (X.requires_grad or weight.requires_grad))


_FP8_BLOCK_GEMV_SMALL_GPU_MAX_ELEMS = 16 * 1024 * 1024
# Read once: a device-properties query inside a compiled region graph-breaks.
_SM_COUNTS = tuple(
    torch.cuda.get_device_properties(i).multi_processor_count
    for i in range(torch.cuda.device_count() if torch.cuda.is_available() else 0)
)


def _sm_count(device):
    index = device.index if device.index is not None else torch.cuda.current_device()
    return _SM_COUNTS[index] if index < len(_SM_COUNTS) else 0


@_opaque_under_compile(
    "fp8_block_gemv",
    lambda X, weight, weight_scale, group_n, group_k: X.new_empty(
        X.shape[:-1] + (weight.shape[0],)
    ),
)
def _fp8_block_gemv(
    X: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor, group_n: int, group_k: int
) -> torch.Tensor:
    N, K = weight.shape
    x2 = X.reshape(-1, K)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    M = x2.shape[0]
    sms = _sm_count(weight.device)
    block_n, num_warps, num_stages, programs_per_sm = (16, 2, 4, 1) if sms < 100 else (32, 4, 3, 4)
    block_k = min(128, group_k)
    n_tiles = triton.cdiv(N, block_n)
    k_blocks = triton.cdiv(K, group_k)
    split = max(1, min(k_blocks, (programs_per_sm * sms + n_tiles - 1) // n_tiles, 16))
    k_per_split = triton.cdiv(k_blocks, split) * group_k
    split = triton.cdiv(K, k_per_split)
    if split == 1:
        y = torch.empty((1, M, N), device = X.device, dtype = X.dtype)
    else:
        y = torch.empty((split, M, N), device = X.device, dtype = torch.float32)
    scale = weight_scale if weight_scale.stride(-1) == 1 else weight_scale.contiguous()
    with _fp8_triton_device_context(X, static_device_count = True):
        _fp8_block_gemv_kernel[(n_tiles, split)](
            x2,
            weight,
            scale,
            y,
            M,
            N,
            K,
            k_per_split,
            x2.stride(0),
            weight.stride(0),
            scale.stride(0),
            scale.stride(1),
            y.stride(0),
            y.stride(1),
            GROUP_N = group_n,
            GROUP_K = group_k,
            BLOCK_M = 16,
            BLOCK_N = block_n,
            BLOCK_K = block_k,
            LONG_INDEXING = long_indexing(weight),
            num_warps = num_warps,
            num_stages = num_stages,
            enable_fp_fusion = True,
        )
    out = y[0] if split == 1 else y.sum(0).to(X.dtype)
    return out.reshape(*X.shape[:-1], N)


def fp8_block_gemv(X, weight, weight_scale):
    """X @ dequant(weight, weight_scale).T for 1-16 decode tokens, activations unquantized."""
    group_n, group_k = (int(b) for b in _fp8_block_size(weight, weight_scale))
    return _fp8_block_gemv(X, weight, weight_scale, group_n, group_k)


def _with_fp8_block_gemv(block_forward):
    @functools.wraps(block_forward)
    def forward(X, weight, weight_scale):
        if can_use_fp8_block_gemv(X, weight, weight_scale):
            return fp8_block_gemv(X, weight, weight_scale)
        return block_forward(X, weight, weight_scale)

    return forward


def _fp8_block_small_m_first(X, weight, weight_scale):
    # 100+ SM parts: the fused small-M kernel is faster, so try it first (eager only; compiled uses the GEMV).
    if not (torch.is_grad_enabled() and X.requires_grad):
        # torchao selected: GEMV first (skips act_quant, beat the fused kernel at K = 14336 on sm_120).
        gemv_first = fp8_block_matmul is not w8a8_block_fp8_matmul_triton
        if gemv_first and can_use_fp8_block_gemv(X, weight, weight_scale):
            return fp8_block_gemv(X, weight, weight_scale)
        if (
            can_use_fp8_block_small_m(
                X, weight, weight_scale, _fp8_block_size(weight, weight_scale)
            )
            and weight.is_contiguous()
            and not _fp8_kernel_unsupported(weight, torch.float8_e4m3fn)
        ):
            return fp8_block_small_m_linear(X, weight, weight_scale)
        if not gemv_first and can_use_fp8_block_gemv(X, weight, weight_scale):
            return fp8_block_gemv(X, weight, weight_scale)
    return fp8_torch_block_quant_forward(X, weight, weight_scale)


# Expanding the scale over the whole weight needs two m*n float32 temporaries, ~6x the triton
# kernel's peak; chunk by block-rows so the scratch stays bounded. Values are identical.
_DEQUANT_CHUNK_ELEMS = 8 * 1024 * 1024


def _torch_blockwise_dequant(weight, weight_scale, block_size, out_dtype):
    # no_grad like the triton kernel; not compiled, since per-chunk graphs were slower than eager.
    with torch.no_grad():
        m, n = weight.shape
        out = torch.empty(m, n, dtype = out_dtype, device = weight.device)
        rows = max(
            block_size[0], (_DEQUANT_CHUNK_ELEMS // max(n, 1)) // block_size[0] * block_size[0]
        )
        for i in range(0, m, rows):
            j = min(i + rows, m)
            s = weight_scale[i // block_size[0] : -(-j // block_size[0])]
            s = s.repeat_interleave(block_size[0], 0)[: j - i]
            s = s.repeat_interleave(block_size[1], 1)[:, :n]
            out[i:j] = weight[i:j].to(torch.float32) * s
        return out


@triton.jit
def _e4m3fn_byte_to_float(b):
    # No fp8e4nv before sm_89: decode E4M3FN bytes exactly (bias 7, exp 0 subnormal, 0x7F/0xFF NaN).
    exp = (b >> 3) & 15
    man = b & 7
    normal = (((exp + 120) << 23) | (man << 20)).to(tl.float32, bitcast = True)
    value = tl.where(exp == 0, man.to(tl.float32) * 0.001953125, normal)
    value = tl.where((b & 127) == 127, float("nan"), value)
    # Sign as a bit, not a negation: -x can lower to 0 - x, which turns code 0x80 (-0.0) into +0.0.
    return (value.to(tl.int32, bitcast = True) | ((b & 128) << 24)).to(tl.float32, bitcast = True)


@triton.jit
def _e4m3fn_bytes_dequant_kernel(
    x_ptr,
    s_ptr,
    y_ptr,
    M,
    N,
    stride_xm,
    stride_xn,
    stride_sm,
    stride_sn,
    BLOCK_M_Q: tl.constexpr,  # scale block rows
    BLOCK_N_Q: tl.constexpr,  # scale block cols
    BLOCK_R: tl.constexpr,  # rows per program
    BLOCK_C: tl.constexpr,  # cols per program
    LONG_INDEXING: tl.constexpr,  # int64 offsets past 2**31
    EXACT_F16: tl.constexpr = False,  # exact fp16 rounding of output
):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    if LONG_INDEXING:
        pid_r = pid_r.to(tl.int64)
        pid_c = pid_c.to(tl.int64)
    r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = (r[:, None] < M) & (c[None, :] < N)
    b = tl.load(x_ptr + r[:, None] * stride_xm + c[None, :] * stride_xn, mask = mask, other = 0)
    # Per-element scale gather: a tile spans several quant blocks (also covers ragged / rectangular ones).
    s = tl.load(
        s_ptr + (r // BLOCK_M_Q)[:, None] * stride_sm + (c // BLOCK_N_Q)[None, :] * stride_sn,
        mask = mask,
        other = 0.0,
    ).to(tl.float32)
    # One fp32 multiply then one round to the output dtype, as the torch fallback does.
    y = _e4m3fn_byte_to_float(b.to(tl.int32)) * s
    if EXACT_F16:
        y = _f32_to_f16_rne(y)
    tl.store(y_ptr + r[:, None] * N + c[None, :], y.to(y_ptr.dtype.element_ty), mask = mask)


# (rows, cols, num_warps) per program, from a tile sweep on T4 and A100.
_BYTES_DEQUANT_TILE = (8, 512, 4)


@triton.jit
def _e4m3fn_scale_dequant_kernel(
    x_ptr,
    s_ptr,
    y_ptr,
    M,
    N,
    stride_s,
    BLOCK_M: tl.constexpr,  # rows per program
    BLOCK_N: tl.constexpr,  # block size along N (out features)
    SCALE_ON_COLS: tl.constexpr,  # scale per column (transposed)
    ROUND_SCALE: tl.constexpr,  # round scale to output dtype
    LONG_INDEXING: tl.constexpr,  # int64 offsets past 2**31
):
    # Scale per tensor (stride_s 0), row or column. ROUND_SCALE mirrors x.to(dtype) * s.to(dtype) (fp16 keeps
    # the fp32 scale); e4m3 times a bf16 scale is exact in fp32, so one rounding gives torch's bits.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    if LONG_INDEXING:
        pid_m = pid_m.to(tl.int64)
        pid_n = pid_n.to(tl.int64)
    r = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    c = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (r[:, None] < M) & (c[None, :] < N)
    offs = r[:, None] * N + c[None, :]
    x = _e4m3fn_byte_to_float(tl.load(x_ptr + offs, mask = mask, other = 0).to(tl.int32))
    if SCALE_ON_COLS:
        s = tl.load(s_ptr + c * stride_s, mask = c < N, other = 0.0)
    else:
        s = tl.load(s_ptr + r * stride_s, mask = r < M, other = 0.0)
    if ROUND_SCALE:
        s = s.to(y_ptr.dtype.element_ty)
    s = s.to(tl.float32)
    y = x * (s[None, :] if SCALE_ON_COLS else s[:, None])
    tl.store(y_ptr + offs, y.to(y_ptr.dtype.element_ty), mask = mask)


_SCALE_DEQUANT_TILE = (16, 256, 4)


@_opaque_under_compile(
    "fp8_e4m3fn_bytes_dequant",
    lambda weight, weight_scale, block_m, block_n, dtype: torch.empty(
        weight.shape, dtype = dtype, device = weight.device
    ),
)
def _e4m3fn_bytes_dequant(
    weight: torch.Tensor, weight_scale: torch.Tensor, block_m: int, block_n: int, dtype: torch.dtype
) -> torch.Tensor:
    # Raw bytes, as triton has no fp8e4nv below sm89; bit-identical to _torch_blockwise_dequant.
    m, n = weight.shape
    out = torch.empty((m, n), dtype = dtype, device = weight.device)
    if out.numel() == 0:
        return out
    x = weight.view(torch.uint8)
    BLOCK_R, BLOCK_C, num_warps = _BYTES_DEQUANT_TILE
    grid = (triton.cdiv(m, BLOCK_R), triton.cdiv(n, BLOCK_C))
    with _fp8_triton_device_context(weight):
        _e4m3fn_bytes_dequant_kernel[grid](
            x,
            weight_scale,
            out,
            m,
            n,
            x.stride(0),
            x.stride(1),
            weight_scale.stride(0),
            weight_scale.stride(1),
            BLOCK_M_Q = block_m,
            BLOCK_N_Q = block_n,
            BLOCK_R = BLOCK_R,
            BLOCK_C = BLOCK_C,
            LONG_INDEXING = long_indexing(x, weight_scale, out),
            EXACT_F16 = _fp8_exact_f16_round(dtype),
            enable_fp_fusion = True,
            num_warps = num_warps,
        )
    return out


def _per_tensor_dequant_one_pass_ok(weight, weight_scale, out_dtype):
    # Same bits as (weight.float() * scale.float()).to(out_dtype): fp32 scale, one rounding (fp16 included:
    # NVIDIA Triton rounds fp32 -> fp16 to nearest even). Trainable or traced tensors keep autograd / tracing.
    if not (
        weight.is_cuda
        and not _is_rocm_torch(torch)
        and weight.dtype == torch.float8_e4m3fn
        and weight.dim() == 2
        and weight.is_contiguous()
        and weight.numel() > _SCALE_DEQUANT_MIN_NUMEL
        and out_dtype in (torch.float16, torch.bfloat16, torch.float32)
        and weight_scale.device == weight.device
        and not torch.compiler.is_compiling()
        and not (torch.is_grad_enabled() and (weight.requires_grad or weight_scale.requires_grad))
    ):
        return False
    from .nvfp4 import _raw_launch_declined
    return not _raw_launch_declined(weight, weight_scale)


def _per_tensor_dequant_one_pass(x, s, dtype):
    m, n = x.shape
    out = torch.empty((m, n), dtype = dtype, device = x.device)
    xb = x.view(torch.uint8)
    BLOCK_M, BLOCK_N, num_warps = _SCALE_DEQUANT_TILE
    with _fp8_triton_device_context(x):
        _e4m3fn_scale_dequant_kernel[(triton.cdiv(m, BLOCK_M), triton.cdiv(n, BLOCK_N))](
            xb,
            s,
            out,
            m,
            n,
            0,
            BLOCK_M = BLOCK_M,
            BLOCK_N = BLOCK_N,
            SCALE_ON_COLS = False,
            ROUND_SCALE = False,
            LONG_INDEXING = long_indexing(xb, out, block = BLOCK_M * n),
            num_warps = num_warps,
            enable_fp_fusion = True,
        )
    return out


def _blockwise_weight_dequant_any_shape(weight, weight_scale, block_size, out_dtype):
    """Blockwise fp8 weight dequant for any shape: triton when weight tiles evenly into block_size
    and this GPU can compile the fp8 dtype, else a torch scale expansion."""
    m, n = weight.shape
    if weight_scale.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        weight_scale = weight_scale.to(torch.float32)  # e.g. float8_e8m0fnu scales break triton
    # Per-tensor quant: expand scalar to (ceil(m/128), ceil(n/128)) block shape
    if weight_scale.numel() == 1:
        # Per-tensor scale: the normal forward stashes the un-expanded scalar, which repeat_interleave
        # cannot grow to (m, n). Large eager decodes take one pass (no full-size fp32 temporary).
        if _per_tensor_dequant_one_pass_ok(weight, weight_scale, out_dtype):
            return _per_tensor_dequant_one_pass(weight, weight_scale.reshape(1).float(), out_dtype)
        return (weight.to(torch.float32) * weight_scale.float()).to(out_dtype)
    # An fp8 dtype this device cannot compile: fall back instead of raising from the fallback.
    kernel_fp8_unsupported = _fp8_kernel_unsupported(weight)
    if (
        m % block_size[0] != 0
        or n % block_size[1] != 0
        or block_size[0] != block_size[1]
        or kernel_fp8_unsupported
        or not (weight.is_cuda or weight.device.type == "xpu")
    ):
        # Uneven tiling, rectangular blocks, or an uncompilable fp8 dtype: the triton kernel uses one
        # BLOCK_SIZE for both axes, so it mis-indexes when block_size[0] != [1].
        if (
            weight.is_cuda
            and weight.dtype == torch.float8_e4m3fn
            and weight_scale.ndim == 2
            and (not _is_rocm_torch(torch) or _hip_bytes_dequant(weight.device, out_dtype))
        ):
            return _e4m3fn_bytes_dequant(
                weight, weight_scale, int(block_size[0]), int(block_size[1]), out_dtype
            )
        return _torch_blockwise_dequant(weight, weight_scale, block_size, out_dtype)
    # Even tiling with square blocks: pass the real block size, since weight_dequant would silently
    # default to 128 and dequantize wrongly.
    return weight_dequant_block(weight, weight_scale, block_size = block_size[0], dtype = out_dtype)


class FP8BlockQuantLinear(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        X,
        weight,
        weight_scale,
        block_size = None,
    ):
        m, n = weight.shape

        if weight_scale.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            # Upcast (e.g. e8m0) returns a fresh tensor and drops any Python attribute, so carry block_size
            # across the cast.
            _scale_block_size = getattr(weight_scale, "block_size", None)
            weight_scale = weight_scale.to(torch.float32)  # e8m0 scales break triton dtype mapping
            if _scale_block_size is not None:
                weight_scale.block_size = _scale_block_size

        # Original scale, saved for backward before any transformation
        original_weight_scale = weight_scale

        if weight_scale.numel() == 1:
            block_size = [128, 128]
            num_blocks_m = triton.cdiv(m, block_size[0])
            num_blocks_n = triton.cdiv(n, block_size[1])
            weight_scale = weight_scale.expand(num_blocks_m, num_blocks_n).contiguous()
        else:
            # Block quantization path
            p, q = weight_scale.shape
            block_size = (
                block_size
                or getattr(weight, "block_size", None)
                or getattr(weight_scale, "block_size", [128, 128])
            )
            assert block_size is not None, "block_size is not set"
            if triton.cdiv(m, block_size[0]) != p or triton.cdiv(n, block_size[1]) != q:
                if triton.cdiv(m, block_size[0]) == q and triton.cdiv(n, block_size[1]) == p:
                    weight_scale = weight_scale.T
                    original_weight_scale = weight_scale
                else:
                    raise ValueError(
                        f"Weight shape {weight.shape} and scales shape {weight_scale.shape} is not compatible with block size {block_size}"
                    )

        if not weight.is_contiguous():
            weight = weight.contiguous()

        if (
            X.shape[-1] % block_size[1] != 0
            # The Triton block GEMMs tile by the block size, and tl.arange needs a power of two.
            or any(b & (b - 1) for b in block_size)
            or not (X.is_cuda or X.device.type == "xpu")
            or _fp8_kernel_unsupported(weight, torch.float8_e4m3fn)
            or (weight.is_cuda and _fp8_device_lacks_mma(weight.device))
        ):
            # No kernel for these: dequant plus matmul, keeping the un-expanded scale
            W_deq = _blockwise_weight_dequant_any_shape(
                weight, original_weight_scale, block_size, X.dtype
            )
            ctx.weight = weight
            ctx.weight_scale = original_weight_scale
            ctx.block_size = block_size
            output = torch_matmul(X, W_deq.T)
            return output if output.dtype == X.dtype else output.to(X.dtype)

        if can_use_fp8_block_small_m(X, weight, weight_scale, block_size):
            output = fp8_block_small_m_linear(X, weight, weight_scale)
        else:
            qinput, scale = act_quant(X, block_size[1])
            output = fp8_block_matmul(
                qinput,
                weight,
                scale,
                weight_scale,
                block_size,
                output_dtype = X.dtype,
            )
        ctx.weight = weight
        ctx.weight_scale = original_weight_scale
        ctx.block_size = block_size
        # No no-op .to(): torch 2.11's compiled autograd.Function returns zero dX when the output aliases an intermediate.
        return output if output.dtype == X.dtype else output.to(X.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        W_deq = _blockwise_weight_dequant_any_shape(
            ctx.weight, ctx.weight_scale, ctx.block_size, grad_output.dtype
        )
        grad_X = torch_matmul(grad_output, W_deq)
        del W_deq
        return (grad_X,) + (None,) * (len(ctx.needs_input_grad) - 1)


# Not torch.compiled: after a model's second weight shape, automatic dynamic shapes recompile the
# user Triton kernel into a version 40-80x slower than eager (the only work here is that kernel).
def fp8_torch_block_quant_forward(X, weight, weight_scale):
    # Read the tag out here, where torch.compile still sees it, and hand it to the autograd.Function.
    block_size = getattr(weight, "block_size", None) or getattr(weight_scale, "block_size", None)
    if not (torch.is_grad_enabled() and X.requires_grad):
        # Nothing to differentiate (decode, no_grad): skip the autograd.Function's per-call host cost.
        return FP8BlockQuantLinear.forward(_NO_CTX(), X, weight, weight_scale, block_size)
    return FP8BlockQuantLinear.apply(X, weight, weight_scale, block_size)


class _NO_CTX:
    pass


def _quantize_fp8_per_row(x, scale_ub = None):
    # Same as FBGEMM quantize_fp8_per_row: scale = max(min(row absmax, scale_ub) / 448, 1 / (448 * 512)), saturating cast.
    row_max = x.abs().amax(dim = -1, keepdim = True).float()
    if scale_ub is not None:
        row_max = torch.minimum(row_max, scale_ub.float())
    scale = torch.clamp(row_max / 448.0, min = 1.0 / (448.0 * 512.0))
    y = (x.float() / scale).clamp(-448.0, 448.0)
    # Inductor emits .to(tl.float8e4nv), which on sm_89 rounds toward zero to fp16 and then to nearest e4m3 (two
    # roundings, as the direct path's kernel did before its RN cast). Setting the fp16 sticky bit makes that first
    # step round to odd, so the pair rounds once to nearest even; any single RN cast gives the same bytes.
    if torch.compiler.is_compiling() and x.is_cuda and _fp8_rowwise_rn_cast(x.device):
        y = _fp16_sticky_bit(y)
    return y.to(torch.float8_e4m3fn), scale


def _fp16_sticky_bit(y):
    # float32 bit 13 is the fp16 last bit for |y| >= 2**-14 (smaller values cast to 0 either way). Adding 0x1FFF
    # carries into bit 13 exactly when a lower bit is set, so this ORs in (low 13 bits != 0) with three integer ops.
    bits = y.view(torch.int32)
    return (bits | ((bits + 0x1FFF) & 0x2000)).view(torch.float32)


def _clear_failed_probe(device):
    # A failed probe GEMM must not poison the context: surface any error it left (synchronize), then a kernel
    # launch check reads, and so resets, the last CUDA error.
    if torch.device(device).type != "cuda":
        return
    try:
        torch.cuda.synchronize(device)
    except Exception:
        pass
    try:
        torch.ones(1, device = device).add_(1).item()
    except Exception:
        pass


def _probe_out_of_memory(error):
    oom = getattr(torch, "OutOfMemoryError", None)
    return (isinstance(oom, type) and isinstance(error, oom)) or "out of memory" in str(
        error
    ).lower()


def _rowwise_gemm_works(gemm, device):
    # Any other failure means the kernel is missing here ("Rowwise scaling is not currently supported" on the Windows
    # wheels, cuBLASLt CUBLAS_STATUS_NOT_SUPPORTED on older ones, "cutlass cannot initialize" for FBGEMM on sm120).
    # Out of memory says nothing about the kernel: None, no verdict, so callers must not cache it.
    try:
        x = torch.ones(128, 128, dtype = torch.float8_e4m3fn, device = device)
        return bool((gemm(x) == 128).all())
    except Exception as error:
        if _probe_out_of_memory(error):
            return None
        _clear_failed_probe(device)
        return False


_FP8_ROWWISE_BACKENDS = ("fbgemm", "scaled_mm", "tensorwise", "dequant")
# Forces the rowwise FP8 backend (testing / A/B only): fbgemm, scaled_mm, tensorwise or dequant.
_FP8_ROWWISE_BACKEND_ENV = os.environ.get("UNSLOTH_FP8_ROWWISE_BACKEND", "").strip().lower()


def _select_fp8_rowwise_backend(device):
    """The first backend whose probe passes, or None when a probe ran out of memory before one did."""
    ones = lambda n: torch.ones(n, dtype = torch.float32, device = device)
    if _has_fbgemm_rowwise():
        from unsloth.import_fixes import suppress_cuda_printf
        with suppress_cuda_printf():
            works = _rowwise_gemm_works(
                lambda x: torch.ops.fbgemm.f8f8bf16_rowwise(x, x, ones(128), ones(128)), device
            )
        if works is not False:
            return "fbgemm" if works else None
    works = _rowwise_gemm_works(
        lambda x: torch._scaled_mm(
            x, x.t(), scale_a = ones((128, 1)), scale_b = ones((1, 128)), out_dtype = torch.bfloat16
        ),
        device,
    )
    if works is not False:
        return "scaled_mm" if works else None
    # Torch builds without the row-wise kernel (the Windows wheels) still run the tensorwise one.
    works = _rowwise_gemm_works(
        lambda x: torch._scaled_mm(
            x, x.t(), scale_a = ones(()), scale_b = ones(()), out_dtype = torch.float32
        ),
        device,
    )
    if works is not False:
        return "tensorwise" if works else None
    return "dequant"


# Per device; an out-of-memory probe stores nothing, so the next call probes again.
_FP8_ROWWISE_BACKEND_BY_DEVICE = {}


def _probe_fp8_rowwise_backend(device):
    """Fastest rowwise FP8 GEMM that runs correctly on this device: FBGEMM ships no sm120 kernels ("cutlass
    cannot initialize" on RTX PRO 6000 / 5090), where torch._scaled_mm keeps FBGEMM's numerics; a torch build
    without the row-wise _scaled_mm runs the tensorwise one at unit scale plus an fp32 rescale; else dequant."""
    backend = _FP8_ROWWISE_BACKEND_BY_DEVICE.get(device)
    if backend is not None:
        return backend
    if _FP8_ROWWISE_BACKEND_ENV in _FP8_ROWWISE_BACKENDS:
        backend = _FP8_ROWWISE_BACKEND_ENV
    else:
        backend = _select_fp8_rowwise_backend(device)
    if backend is None:
        # Out of memory while probing: dequantize this call and probe again on the next one.
        return "dequant"
    if backend == "tensorwise" and _FP8_ROWWISE_BACKEND_ENV != "tensorwise":
        print(
            f"Unsloth: this torch build has no row-wise fp8 _scaled_mm on {device}; FP8 layers use "
            "tensorwise _scaled_mm with the row scales applied in float32."
        )
    else:
        logger.info(f"Unsloth: FP8 rowwise backend on {device}: {backend}")
    _FP8_ROWWISE_BACKEND_BY_DEVICE[device] = backend
    return backend


_probe_fp8_rowwise_backend.cache_clear = _FP8_ROWWISE_BACKEND_BY_DEVICE.clear


def _fp8_rowwise_backend(device):
    return _probe_fp8_rowwise_backend(device)


if hasattr(torch._dynamo, "assume_constant_result"):
    # Compiled callers run the probe once at trace time and bake the answer in; an lru_cache wrapper would be traced.
    _fp8_rowwise_backend = torch._dynamo.assume_constant_result(_fp8_rowwise_backend)


# torch < 2.14 rowwise CUTLASS takes its output type from the bias dtype: no bias + fp16 out = bf16 bits (garbage).
# 2.14 dispatches on out.dtype, where a bf16 detour would lose precision and overflow 65408..65504. Pre-releases keep it.
_SCALED_MM_FP16_OUT_BROKEN = torch.__version__ < "2.14.0"
# 2.10-2.13 rowwise CUTLASS writes bf16 bits without a bias; a zero fp16 bias makes it write fp16.
_SCALED_MM_FP16_BIAS_OUT = torch.__version__ >= "2.10.0" and not _is_rocm_torch(torch)
# torch < 2.10 and ROCm < 2.14 cannot write fp16 (bf16 detour overflows to inf), so fp16 dequantizes.
_SCALED_MM_FP16_ZERO_BIAS = _SCALED_MM_FP16_OUT_BROKEN and _SCALED_MM_FP16_BIAS_OUT
_SCALED_MM_FP16_DEQUANT_ONLY = _SCALED_MM_FP16_OUT_BROKEN and not _SCALED_MM_FP16_BIAS_OUT


_SCALED_MM_FLOAT32_OUT_BY_DEVICE = {}


def _probe_scaled_mm_float32_out(device):
    # cuBLAS and older CUTLASS differ on fp32 output (ATen/native/cuda/ScaledBlas.cpp).
    works = _SCALED_MM_FLOAT32_OUT_BY_DEVICE.get(device)
    if works is not None:
        return works
    ones = lambda n: torch.ones(n, dtype = torch.float32, device = device)
    works = _rowwise_gemm_works(
        lambda x: torch._scaled_mm(
            x, x.t(), scale_a = ones((128, 1)), scale_b = ones((1, 128)), out_dtype = torch.float32
        ),
        device,
    )
    if works is None:
        return False  # out of memory: the safe answer for this call, probed again on the next
    _SCALED_MM_FLOAT32_OUT_BY_DEVICE[device] = works
    return works


_probe_scaled_mm_float32_out.cache_clear = _SCALED_MM_FLOAT32_OUT_BY_DEVICE.clear


def _scaled_mm_float32_out(device):
    return _probe_scaled_mm_float32_out(device)


if hasattr(torch._dynamo, "assume_constant_result"):
    _scaled_mm_float32_out = torch._dynamo.assume_constant_result(_scaled_mm_float32_out)


def _scaled_mm_fp16_dequant_only(dtype):
    return dtype == torch.float16 and _SCALED_MM_FP16_DEQUANT_ONLY


def _scaled_mm_dtype_supported(x):
    dtype = x.dtype
    if dtype != torch.float32:
        return not _scaled_mm_fp16_dequant_only(dtype)
    # Before torch 2.14 float32 output exists only where the device probe finds cuBLAS, not CUTLASS.
    return not _SCALED_MM_FP16_OUT_BROKEN or _scaled_mm_float32_out(x.device)


def _scaled_mm_out_dtype(dtype):
    return torch.bfloat16 if _scaled_mm_fp16_dequant_only(dtype) else dtype


# Keyed by stream (async fill); never used during CUDA graph capture (eviction under a live graph).
_SCALED_MM_FP16_ZERO_BIAS_CACHE = {}
_SCALED_MM_FP16_ZERO_BIAS_CACHE_MAX = 64


def _scaled_mm_fp16_bias(x, weight):
    if not _SCALED_MM_FP16_ZERO_BIAS or x.dtype != torch.float16:
        return None
    n = weight.shape[0]
    device = x.device
    if torch.compiler.is_compiling():
        return torch.zeros(n, dtype = torch.float16, device = device)
    # A fake tensor must not initialize CUDA.
    cuda = device.type == "cuda" and torch.cuda.is_initialized()
    if cuda and torch.cuda.is_current_stream_capturing():
        return torch.zeros(n, dtype = torch.float16, device = device)
    key = (n, device, torch.cuda.current_stream(device).cuda_stream if cuda else None)
    bias = _SCALED_MM_FP16_ZERO_BIAS_CACHE.get(key)
    if bias is None:
        with torch.inference_mode(False), torch.no_grad():
            bias = torch.zeros(n, dtype = torch.float16, device = device)
        if type(bias) is torch.Tensor and not is_cpp_fake_tensor(bias):  # never cache a fake tensor
            if len(_SCALED_MM_FP16_ZERO_BIAS_CACHE) >= _SCALED_MM_FP16_ZERO_BIAS_CACHE_MAX:
                _SCALED_MM_FP16_ZERO_BIAS_CACHE.clear()
            _SCALED_MM_FP16_ZERO_BIAS_CACHE[key] = bias
    return bias


# One float32 1.0 per device, filled and synchronized once: a dict lookup per call, no per-stream state.
_FP8_UNIT_SCALE_CACHE = {}


def _fp8_unit_scale(device):
    if torch.compiler.is_compiling():
        return torch.ones((), dtype = torch.float32, device = device)
    one = _FP8_UNIT_SCALE_CACHE.get(device)
    if one is not None:
        return one
    capturing = device.type == "cuda" and torch.cuda.is_current_stream_capturing()
    with torch.inference_mode(False), torch.no_grad():
        one = torch.ones((), dtype = torch.float32, device = device)
    # Never cache a fake or graph-pool tensor.
    if type(one) is torch.Tensor and not is_cpp_fake_tensor(one) and not capturing:
        if device.type == "cuda":
            torch.cuda.synchronize(device)  # filled before any stream reads it
        _FP8_UNIT_SCALE_CACHE[device] = one
    return one


@triton.jit
def _fp8_unit_scale_epilogue_kernel(
    acc_ptr,
    sx_ptr,
    sw_ptr,
    y_ptr,
    N,
    numel,
    BLOCK: tl.constexpr,  # elements per program
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    acc = tl.load(acc_ptr + offs, mask = mask, other = 0.0)
    sx = tl.load(sx_ptr + offs // N, mask = mask, other = 0.0)
    sw = tl.load(sw_ptr + offs % N, mask = mask, other = 0.0).to(tl.float32)
    tl.store(y_ptr + offs, ((acc * sx) * sw).to(y_ptr.dtype.element_ty), mask = mask)


# Opaque under compile, so the compiled wrapper and the direct path run this same kernel (bitwise equal outputs).
@_opaque_under_compile(
    "fp8_unit_scale_epilogue",
    lambda acc, x_scale, weight_scale, dtype: torch.empty(
        acc.shape, device = acc.device, dtype = dtype
    ),
)
def _fp8_unit_scale_epilogue(
    acc: torch.Tensor, x_scale: torch.Tensor, weight_scale: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    """(acc [M, N] * x_scale [M, 1]) * weight_scale [N, 1] in float32, rounded once to dtype."""
    if acc.device.type != "cuda" or _is_rocm_torch(torch):
        return (acc * x_scale.float() * weight_scale.to(torch.float32).view(1, -1)).to(dtype)
    acc, x_scale, weight_scale = acc.contiguous(), x_scale.contiguous(), weight_scale.contiguous()
    out = torch.empty(acc.shape, device = acc.device, dtype = dtype)
    numel = acc.numel()
    if numel:
        with _fp8_triton_device_context(acc, static_device_count = True):
            _fp8_unit_scale_epilogue_kernel[(triton.cdiv(numel, 1024),)](
                acc,
                x_scale,
                weight_scale,
                out,
                acc.shape[1],
                numel,
                BLOCK = 1024,
                num_warps = 4,
                enable_fp_fusion = True,
            )
    return out


def _fp8_unit_scale_mm(x_quantized, weight, x_scale, weight_scale, out_dtype):
    """Rowwise FP8 GEMM on the tensorwise torch._scaled_mm, for torch builds without the row-wise kernel (the
    Windows wheels): unit scales, float32 out, then the per-row and per-column scales in float32, rounded once."""
    one = _fp8_unit_scale(x_quantized.device)
    acc = torch._scaled_mm(
        x_quantized,
        weight.t(),
        scale_a = one,
        scale_b = one,
        out_dtype = torch.float32,
        use_fast_accum = True,
    )
    acc = acc[0] if isinstance(acc, tuple) else acc
    return _fp8_unit_scale_epilogue(acc, x_scale, weight_scale, out_dtype)


def _parse_fp8_dequant_max_rows(value):
    try:
        rows = int(str(value).strip())
    except (TypeError, ValueError):
        return None
    return rows if rows >= 0 else None


# The scaled_mm backend dequantizes the weight and runs a 16-bit GEMM up to this many rows, and quantizes the
# activation per row for torch._scaled_mm above it (FBGEMM quantizes at every row count).
# UNSLOTH_FP8_DEQUANT_MAX_ROWS sets it for every weight.
_FP8_DEQUANT_MAX_ROWS_ENV = _parse_fp8_dequant_max_rows(
    os.environ.get("UNSLOTH_FP8_DEQUANT_MAX_ROWS")
)
_FP8_DEQUANT_MAX_ROWS = 64 if _FP8_DEQUANT_MAX_ROWS_ENV is None else _FP8_DEQUANT_MAX_ROWS_ENV
# A 16-bit weight copy larger than L2 makes dequant memory bound (L4, Llama-8B MLP: 1180 us vs 255 us for
# _scaled_mm at 17-64 rows), while L2-resident weights stay launch bound and dequant wins (Qwen3-1.7B decode).
_FP8_LARGE_WEIGHT_DEQUANT_MAX_ROWS = 16


# Measured on sm89 only (L4); elsewhere (H100 without FBGEMM: 50 MiB L2) the 64 row default stays.
_FP8_LARGE_WEIGHT_CAPABILITIES = ((8, 9),)


@functools.lru_cache(maxsize = None)
def _probe_fp8_l2_cache_bytes(device):
    """L2 bytes for the large-weight gate, 0 (gate off) when unknown or on an unmeasured arch."""
    try:
        props = torch.cuda.get_device_properties(device)
        if (props.major, props.minor) not in _FP8_LARGE_WEIGHT_CAPABILITIES:
            return 0
        return int(getattr(props, "L2_cache_size", 0) or 0)
    except Exception:
        return 0


def _fp8_l2_cache_bytes(device):
    return _probe_fp8_l2_cache_bytes(device)


if hasattr(torch._dynamo, "assume_constant_result"):
    _fp8_l2_cache_bytes = torch._dynamo.assume_constant_result(_fp8_l2_cache_bytes)


def _fp8_dequant_max_rows(device, weight_numel):
    """Largest row count the scaled_mm backend still serves with dequant + 16-bit GEMM for this weight."""
    if _FP8_DEQUANT_MAX_ROWS_ENV is None:
        l2 = _fp8_l2_cache_bytes(device)
        if l2 > 0 and weight_numel * 2 > l2:
            return _FP8_LARGE_WEIGHT_DEQUANT_MAX_ROWS
    return _FP8_DEQUANT_MAX_ROWS


# Tensorwise backend gate, measured on L4 (bf16, 128-8192 rows): it beats dequant from 4096 x 8192 weights at
# every row count past the dequant gate (inference 0.38-0.86x, training forward + backward 0.72-0.91x) and from
# 4096 x 4096 at 2048+ rows (0.70-0.82x; training 1.03x at 512 rows, so the bar sits at 1024). Smaller weights are
# host bound there (1024 x 1024: 1.2-1.8x slower), so they keep dequant.
_FP8_TENSORWISE_MIN_NUMEL = 4096 * 4096
_FP8_TENSORWISE_ANY_ROWS_NUMEL = 4096 * 8192
_FP8_TENSORWISE_MIN_ROWS = 1024


def _fp8_tensorwise_wins(rows, weight_numel):
    if weight_numel >= _FP8_TENSORWISE_ANY_ROWS_NUMEL:
        return True
    return weight_numel >= _FP8_TENSORWISE_MIN_NUMEL and rows >= _FP8_TENSORWISE_MIN_ROWS


class FbgemmFp8Linear_matmul(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x,
        weight,
        weight_scale,
        bias = None,
        backend = None,
    ):
        if backend is None:
            backend = _fp8_rowwise_backend(x.device)
        rowwise = weight.shape[0] == weight_scale.shape[0] and not _is_transposed_view(weight)
        if (
            backend == "fbgemm"
            and rowwise
            and (weight.shape[0] % 8 == 0 and weight.shape[1] % 8 == 0)
        ):
            # The kernel needs weight dims divisible by 8 (else "cutlass cannot implement"), and padding plus
            # f8f8bf16 is slower than dequant plus bf16 matmul.

            # quantize_fp8_per_row squashes leading dims; save the shape first.
            output_shape = (*x.shape[:-1], -1)
            # x_quantized/x_scale may land on a different device than x (FBGEMM quantize.cu#L1237); moving them
            # here produces gibberish, so move the output instead.
            x_quantized, x_scale = torch.ops.fbgemm.quantize_fp8_per_row(
                x.view(-1, x.shape[-1]).contiguous(),
                scale_ub = getattr(weight, "input_scale_ub", None),
            )
            weight_scale_float32 = weight_scale.to(torch.float32)

            if not weight.is_contiguous():
                weight = weight.contiguous()
            if not weight_scale.is_contiguous():
                weight_scale = weight_scale.contiguous()

            output = torch.ops.fbgemm.f8f8bf16_rowwise(
                x_quantized, weight, x_scale, weight_scale_float32, use_fast_accum = True
            )
            output = output + bias if bias is not None else output
            # Move output back to x's device (the move-input path produced gibberish)
            output = output.to(x.device, x.dtype)
            output = output.reshape(output_shape)
            del x_quantized, x_scale
        elif (
            backend == "scaled_mm"
            and rowwise
            and (weight.shape[0] % 16 == 0 and weight.shape[1] % 16 == 0)
            and x.shape[-1] == weight.shape[1]
            # Traced, an always-dequant dtype must not guard on the row count (strict mark_dynamic).
            and (
                x.dtype == torch.bfloat16
                or not torch.compiler.is_compiling()
                or _scaled_mm_dtype_supported(x)
            )
            # Decode-sized calls: dequant + 16-bit GEMM beats quantizing the activation unless the weight
            # spills L2.
            and x.numel() > _fp8_dequant_max_rows(x.device, weight.numel()) * x.shape[-1]
            and _scaled_mm_dtype_supported(x)
        ):
            output_shape = (*x.shape[:-1], -1)
            x_quantized, x_scale = _quantize_fp8_per_row(
                x.reshape(-1, x.shape[-1]), getattr(weight, "input_scale_ub", None)
            )
            if not weight.is_contiguous():
                weight = weight.contiguous()
            output = torch._scaled_mm(
                x_quantized,
                weight.t(),
                scale_a = x_scale,
                scale_b = weight_scale.to(torch.float32).view(1, -1),
                bias = _scaled_mm_fp16_bias(x, weight),
                out_dtype = _scaled_mm_out_dtype(x.dtype),
                use_fast_accum = True,
            )
            output = output + bias if bias is not None else output
            # FbgemmFp8Linear keeps its bias in float32:
            # cast only when the dtype differs (a no-op .to() aliases).
            if output.dtype != x.dtype:
                output = output.to(x.dtype)
            output = output.reshape(output_shape)
            del x_quantized, x_scale
        elif (
            backend == "tensorwise"
            and rowwise
            and (weight.shape[0] % 16 == 0 and weight.shape[1] % 16 == 0)
            and x.shape[-1] == weight.shape[1]
            and x.numel() > _fp8_dequant_max_rows(x.device, weight.numel()) * x.shape[-1]
            and _fp8_tensorwise_wins(x.numel() // x.shape[-1], weight.numel())
        ):
            output_shape = (*x.shape[:-1], -1)
            x_quantized, x_scale = _quantize_fp8_per_row(
                x.reshape(-1, x.shape[-1]), getattr(weight, "input_scale_ub", None)
            )
            if not weight.is_contiguous():
                weight = weight.contiguous()
            output = _fp8_unit_scale_mm(x_quantized, weight, x_scale, weight_scale, x.dtype)
            output = output + bias if bias is not None else output
            if output.dtype != x.dtype:
                output = output.to(x.dtype)
            output = output.reshape(output_shape)
            del x_quantized, x_scale
        elif weight_scale.shape[0] in (weight.shape[0], weight.shape[1]):
            # Transposed, non-divisible-by-8 (Qwen 2.5 VL 7B 3420x1280), or no working FP8 GEMM here: dequant.
            W_deq = weight_dequant(weight, weight_scale, x.dtype).T
            output = torch_matmul(x, W_deq)
            output = output + bias if bias is not None else output
            if output.dtype != x.dtype:
                output = output.to(x.dtype)
            del W_deq
        else:
            raise ValueError(
                f"Shapes are incompatible {weight.shape = }, {weight_scale.shape = }, {x.shape = }"
            )

        ctx.weight = weight
        ctx.weight_scale = weight_scale
        return output

    @staticmethod
    def backward(ctx, grad_output):
        W_deq = weight_dequant(ctx.weight, ctx.weight_scale, grad_output.dtype)
        grad_X = torch_matmul(grad_output, W_deq)
        del W_deq
        return grad_X, None, None, None, None


@torch_compile
def _fbgemm_fp8_linear_compiled(
    X,
    weight,
    weight_scale,
    bias = None,
):
    return FbgemmFp8Linear_matmul.apply(
        X, weight, weight_scale, bias, _fp8_rowwise_backend(X.device)
    )


# Rowwise FP8 inference: the compiled wrapper costs 75-95 us host time vs 10-80 us GPU at decode, so launch
# Inductor's kernels directly (bitwise equal). UNSLOTH_FP8_ROWWISE_DIRECT=0 disables it.
try:
    from unsloth_zoo.temporary_patches.common import UNSLOTH_COMPILE_DISABLE as _COMPILE_DISABLED
except ImportError:
    _COMPILE_DISABLED = os.environ.get("UNSLOTH_COMPILE_DISABLE", "0") in ("1", "partial")


def _fp8_rowwise_direct_enabled(setting, compile_disabled):
    # With UNSLOTH_COMPILE_DISABLE the wrapper runs eagerly (scale rounded to the activation dtype before the
    # multiply), so the direct path, which matches the compiled numerics, would change outputs there.
    if compile_disabled:
        return False
    return setting.strip().lower() not in ("0", "false", "no", "off")


_FP8_ROWWISE_DIRECT = _fp8_rowwise_direct_enabled(
    os.environ.get("UNSLOTH_FP8_ROWWISE_DIRECT", "1"), _COMPILE_DISABLED
)
# Past this many rows the call is GPU bound and the compiled wrapper costs nothing extra; keep it there.
_FP8_ROWWISE_DIRECT_MAX_ROWS = 4096


@triton.jit
def _fp8_act_quant_per_row_kernel(
    x_ptr,
    y_ptr,
    s_ptr,
    ub_ptr,
    K,
    stride_xm,
    HAS_UB: tl.constexpr,  # scale upper bound present
    BLOCK_K: tl.constexpr,  # block size along K (in features)
    ONE_BLOCK: tl.constexpr,  # row fits one BLOCK_K
    RN_CAST: tl.constexpr = False,  # fp32 -> e4m3 via one cvt.rn (sm_89 only; fixed per device)
):
    # Same fp32 math Inductor emits for _quantize_fp8_per_row; [1, BLOCK_K] tile is faster than 1D on sm120.
    row = tl.program_id(0).to(tl.int64)
    x_row = x_ptr + row * stride_xm
    y_row = y_ptr + row * K
    offs = tl.arange(0, BLOCK_K)[None, :]
    if ONE_BLOCK:
        x = tl.load(x_row + offs, mask = offs < K, other = 0.0).to(tl.float32)
        row_max = tl.max(tl.abs(x), axis = 1)
        nans = tl.sum((x != x).to(tl.int32), axis = 1)
    else:
        amax = tl.zeros((1, BLOCK_K), dtype = tl.float32)
        nan_count = tl.zeros((1, BLOCK_K), dtype = tl.int32)
        for k in range(0, K, BLOCK_K):
            xk = tl.load(x_row + k + offs, mask = k + offs < K, other = 0.0).to(tl.float32)
            amax = tl.maximum(amax, tl.abs(xk))
            nan_count += (xk != xk).to(tl.int32)
        row_max = tl.max(amax, axis = 1)
        nans = tl.sum(nan_count, axis = 1)
    # torch.amax / clamp propagate NaN; tl.max and tl.maximum drop it by default.
    row_max = tl.where(nans > 0, float("nan"), row_max)
    if HAS_UB:
        row_max = tl.minimum(
            row_max, tl.load(ub_ptr).to(tl.float32), propagate_nan = tl.PropagateNan.ALL
        )
    scale = tl.maximum(row_max / 448.0, 1.0 / (448.0 * 512.0), propagate_nan = tl.PropagateNan.ALL)
    if ONE_BLOCK:
        y = tl.maximum(x / scale[:, None], -448.0, propagate_nan = tl.PropagateNan.ALL)
        y = tl.minimum(y, 448.0, propagate_nan = tl.PropagateNan.ALL)
        tl.store(y_row + offs, _to_e4m3_paired(y, RN_CAST), mask = offs < K)
    else:
        for k in range(0, K, BLOCK_K):
            mask = k + offs < K
            xk = tl.load(x_row + k + offs, mask = mask, other = 0.0).to(tl.float32)
            y = tl.maximum(xk / scale[:, None], -448.0, propagate_nan = tl.PropagateNan.ALL)
            y = tl.minimum(y, 448.0, propagate_nan = tl.PropagateNan.ALL)
            tl.store(y_row + k + offs, _to_e4m3_paired(y, RN_CAST), mask = mask)
    tl.store(s_ptr + row + tl.arange(0, 1), scale)


@triton.jit
def _fp8_rowwise_dequant_kernel(w_ptr, s_ptr, y_ptr, numel, K, BLOCK: tl.constexpr):  # block size
    # One fp32 multiply, one rounding, as Inductor fuses it (eager x.to(dtype) * s.to(dtype) rounds twice).
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    w = tl.load(w_ptr + offs, mask = mask, other = 0.0).to(tl.float32)
    s = tl.load(s_ptr + offs // K, mask = mask, other = 0.0).to(tl.float32)
    tl.store(y_ptr + offs, (w * s).to(y_ptr.dtype.element_ty), mask = mask)


def _fp8_rowwise_direct_route(X, weight, weight_scale):
    """The compiled branch an eager call would take, when the direct path reproduces it; else None."""
    # Training first: it never takes the direct path, so it pays only these checks.
    if torch.is_grad_enabled() and (
        X.requires_grad or weight.requires_grad or weight_scale.requires_grad
    ):
        return None
    if not (
        _FP8_ROWWISE_DIRECT
        and X.is_cuda
        and X.dtype in (torch.bfloat16, torch.float16)
        and weight.dtype == torch.float8_e4m3fn
        and weight.dim() == 2
        and weight_scale.dim() == 2
        and not _is_rocm_torch(torch)
    ):
        return None
    N, K = weight.shape
    if (
        weight_scale.shape[0] != N
        or weight_scale.shape[1] != 1
        or X.shape[-1] != K
        or N <= 1
        or X.numel() == 0
        or X.numel() > _FP8_ROWWISE_DIRECT_MAX_ROWS * K
        or weight_scale.dtype not in (torch.float32, torch.bfloat16, torch.float16)
    ):
        return None
    if (
        not weight.is_contiguous()
        or not weight_scale.is_contiguous()
        or X.device != weight.device
        or weight_scale.device != weight.device
        or _fp8_e4m3fn_unsupported_in_trace(weight)
    ):
        return None
    # The compiled path dequantizes inside autocast's GEMM; a buffer in another dtype could overflow first.
    # Checked after the cheap gates (it costs a few hundred ns per call); no-argument is_autocast_enabled is CUDA's.
    if torch.is_autocast_enabled() and torch.get_autocast_dtype("cuda") != X.dtype:
        return None
    backend = _fp8_rowwise_backend(X.device)
    if backend == "fbgemm" and N % 8 == 0 and K % 8 == 0:
        return None
    if (
        (
            (backend == "tensorwise" and _fp8_tensorwise_wins(X.numel() // K, N * K))
            or (backend == "scaled_mm" and not _scaled_mm_fp16_dequant_only(X.dtype))
        )
        and N % 16 == 0
        and K % 16 == 0
        and X.numel() > _fp8_dequant_max_rows(X.device, N * K) * K
    ):
        scale_ub = getattr(weight, "input_scale_ub", None)
        if scale_ub is not None and (
            not isinstance(scale_ub, torch.Tensor)
            or scale_ub.numel() != 1
            or scale_ub.device != X.device
        ):
            return None
        return backend
    return "dequant"


def _fp8_rowwise_direct(X, weight, weight_scale, bias, route):
    K = X.shape[-1]
    output_shape = (*X.shape[:-1], -1)
    if route in ("scaled_mm", "tensorwise"):
        x2 = X.reshape(-1, K)
        if x2.stride(-1) != 1:
            x2 = x2.contiguous()
        M = x2.shape[0]
        x_quantized = torch.empty((M, K), device = X.device, dtype = torch.float8_e4m3fn)
        x_scale = torch.empty((M, 1), device = X.device, dtype = torch.float32)
        scale_ub = getattr(weight, "input_scale_ub", None)
        block_k = min(triton.next_power_of_2(K), 16384)
        with _fp8_triton_device_context(X, static_device_count = True):
            _fp8_act_quant_per_row_kernel[(M,)](
                x2,
                x_quantized,
                x_scale,
                x_scale if scale_ub is None else scale_ub,
                K,
                x2.stride(0),
                HAS_UB = scale_ub is not None,
                BLOCK_K = block_k,
                ONE_BLOCK = block_k >= K,
                RN_CAST = _fp8_rowwise_rn_cast(X.device),  # route: CUDA, not ROCm
                num_warps = 4 if block_k <= 4096 else 16,
                enable_fp_fusion = True,
            )
        if route == "tensorwise":
            output = _fp8_unit_scale_mm(x_quantized, weight, x_scale, weight_scale, X.dtype)
        else:
            output = torch._scaled_mm(
                x_quantized,
                weight.t(),
                scale_a = x_scale,
                scale_b = (
                    weight_scale if weight_scale.dtype == torch.float32 else weight_scale.float()
                ).view(1, -1),
                bias = _scaled_mm_fp16_bias(X, weight),
                out_dtype = _scaled_mm_out_dtype(X.dtype),
                use_fast_accum = True,
            )
    else:
        W_deq = torch.empty(weight.shape, device = weight.device, dtype = X.dtype)
        numel = W_deq.numel()
        with _fp8_triton_device_context(weight, static_device_count = True):
            _fp8_rowwise_dequant_kernel[(triton.cdiv(numel, 1024),)](
                weight,
                weight_scale,
                W_deq,
                numel,
                K,
                BLOCK = 1024,
                num_warps = 4,
                enable_fp_fusion = True,
            )
        output = torch_matmul(X, W_deq.t())
    if bias is not None:
        output = output + bias
    # FbgemmFp8Linear keeps its bias in float32:
    # cast only when the dtype differs (a no-op .to() aliases).
    if output.dtype != X.dtype:
        output = output.to(X.dtype)
    return output.reshape(output_shape) if route != "dequant" else output


def fbgemm_fp8_linear(
    X,
    weight,
    weight_scale,
    bias = None,
):
    if not torch.compiler.is_compiling():
        route = _fp8_rowwise_direct_route(X, weight, weight_scale)
        if route is not None:
            return _fp8_rowwise_direct(X, weight, weight_scale, bias, route)
    return _fbgemm_fp8_linear_compiled(X, weight, weight_scale, bias)


class FP8_fbgemm_block_linear(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        X,
        weight,
        weight_scale,
        bias = None,
        block_size = None,
    ):
        orig_shape = X.shape
        X = X.reshape(-1, X.shape[-1])  # reshape, not view: X may be strided

        # block_size: the caller's tag; torch 2.10 compile drops the weight / weight_scale tags read below.
        bs_n, bs_k = (
            block_size
            or getattr(weight, "block_size", None)
            or getattr(weight_scale, "block_size", [128, 128])
        )
        bs_m = bs_n

        if weight_scale.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            weight_scale = weight_scale.to(torch.float32)  # e8m0 scales break triton

        m, n = weight.shape
        p, q = weight_scale.shape if weight_scale.ndim == 2 else (0, 0)
        fits = triton.cdiv(m, bs_n) == p and triton.cdiv(n, bs_k) == q
        # numel() == 1 like fp8_linear and the dequant helper, but a (1, 1) that really is this weight's
        # grid still fits, so only a true per-tensor scale falls back.
        per_tensor = weight_scale.numel() == 1 and not fits
        if not per_tensor:
            fits_transposed = triton.cdiv(n, bs_n) == p and triton.cdiv(m, bs_k) == q
            # Backward passes W.t() (fast_lora's downW.t()), so its block axes swap too; at m == n only the
            # stride tells the two grids apart. Transpose the scale, not W, which X still has to matmul.
            if fits_transposed and (not fits or (bs_n != bs_k and weight.stride(0) == 1)):
                weight_scale = weight_scale.T
                bs_n, bs_k = bs_k, bs_n
            elif not fits:
                raise ValueError(
                    f"Weight shape {weight.shape} and scales shape {weight_scale.shape} is not compatible with block size {bs_n, bs_k}"
                )

        # f8f8bf16_blockwise takes only 128x128x128 blocks, float32 scale grids and (measured on H800 /
        # fbgemm 1.4.0) in_features % 16 == 0, out_features % 8 == 0; anything else raises.
        kernel_supported = (
            not per_tensor
            and weight.is_cuda
            # triton_quantize_fp8_block below emits fp8e4nv, so pre-sm89 needs the dequant path too.
            and not _fp8_kernel_unsupported(weight, torch.float8_e4m3fn)
            and weight_scale.dtype == torch.float32
            and (bs_m, bs_n, bs_k) == (128, 128, 128)
            and X.shape[-1] % 16 == 0
            and m % 8 == 0
        )
        if not kernel_supported:
            W_deq = _blockwise_weight_dequant_any_shape(weight, weight_scale, [bs_n, bs_k], X.dtype)
            output = torch_matmul(X, W_deq.T)
            output = output + bias if bias is not None else output
            output = output.view(*orig_shape[:-1], -1)
            del W_deq
            ctx.weight = weight
            ctx.weight_scale = weight_scale
            ctx.block_size = [bs_m, bs_n, bs_k]
            return output

        with _fp8_triton_device_context(X):
            # X is (tokens, K): its blocks are (bs_m, bs_k), not (bs_m, bs_n).
            xq, xs = triton_quantize_fp8_block(X, bs_m, bs_k, None)
        # f8f8bf16 always returns bf16; cast so both branches return X.dtype.
        output = torch.ops.fbgemm.f8f8bf16_blockwise(
            xq, weight.contiguous(), xs, weight_scale.contiguous(), bs_m, bs_n, bs_k
        ).to(X.dtype)
        output = output + bias if bias is not None else output

        output = output.view(*orig_shape[:-1], -1)

        del xq
        del xs

        ctx.weight = weight
        ctx.weight_scale = weight_scale
        ctx.block_size = [bs_m, bs_n, bs_k]
        return output

    @staticmethod
    def backward(ctx, grad_output):
        # weight_dequant assumes 128x128 and would mis-scale other block sizes.
        bs_m, bs_n, bs_k = ctx.block_size
        W_deq = _blockwise_weight_dequant_any_shape(
            ctx.weight, ctx.weight_scale, [bs_n, bs_k], grad_output.dtype
        )
        grad_X = torch_matmul(grad_output, W_deq)
        del W_deq
        return grad_X, None, None, None, None


@torch_compile
def fp8_fbgemm_block_linear(
    X,
    weight,
    weight_scale,
    bias = None,
):
    block_size = getattr(weight, "block_size", None) or getattr(weight_scale, "block_size", None)
    return FP8_fbgemm_block_linear.apply(X, weight, weight_scale, bias, block_size)


def test_has_fbgemm(device = None):
    # Probe whether the faster FBGEMM works on this GPU: RTX 4090/5090 and SM100 (Blackwell B200/B100)
    # fail with CUTLASS SM90 kernels. None = not known yet (out of memory): the caller probes again later.
    device = _fbgemm_probe_device() if device is None else torch.device(device)
    M, N, K = 128, 128, 128
    try:
        with torch.cuda.device(device):
            xq = torch.ones(M, K, dtype = torch.float8_e4m3fn, device = device)
            block_scale = torch.ones(M // 128, K // 128, dtype = torch.float32, device = device)
    except torch.cuda.OutOfMemoryError:
        return None
    except Exception:
        return (
            False  # no usable card here: the Triton kernels, as when the import-time probe raised
        )
    wq = xq
    M, K = xq.shape
    N, _ = wq.shape
    has_fbgemm = False
    try:
        with torch.cuda.device(device):
            out = torch.ops.fbgemm.f8f8bf16_blockwise(xq, wq, block_scale, block_scale)
            assert torch.unique(out).item() == 128
        has_fbgemm = True
        del out
    except torch.cuda.OutOfMemoryError:
        has_fbgemm = None
    except Exception as e:
        error_str = str(e).lower()
        # Disable FBGEMM on any CUTLASS/CUDA error (MMA, arch mismatch, launch, etc.)
        cutlass_cuda_errors = (
            "cutlass",
            "cuda error",
            "cuda runtime error",
            "no kernel image",
            "arch conditional",
            "mma instruction",
            "compute capability",
            "cute_invalid_control_path",
            "tma",
        )
        is_cutlass_cuda_error = any(err in error_str for err in cutlass_cuda_errors)

        if is_cutlass_cuda_error:
            print("Unsloth: FBGEMM on the current GPU cannot load - will switch to Triton kernels")
        # Row/channel FP8: 2D scale shaped (n, 1)
        else:
            print(
                f"Unsloth: FBGEMM on the current GPU cannot load with error = {e} - will switch to Triton kernels"
            )
        has_fbgemm = False
    del block_scale, xq
    with torch.cuda.device(device):
        torch.cuda.empty_cache()
    return has_fbgemm


def _fbgemm_probe_device():
    """The card this process computes on: one picked with set_device, else LOCAL_RANK's under torchrun (the
    probe may run before set_device), else the current one. Never a blind GPU 0."""
    current = torch.cuda.current_device()
    if current != 0:
        return torch.device("cuda", current)
    try:
        local = int(os.environ.get("LOCAL_RANK", "0"))
    except ValueError:
        local = 0
    return torch.device("cuda", local if 0 <= local < torch.cuda.device_count() else 0)


def _fbgemm_block_installed():
    # >= 1.4.0 is fast and accurate (older versions corrupt some shapes whatever the input values) and
    # ~15% faster than torchao, but consumer GPUs fail, so it is probed before use.
    try:
        import fbgemm_gpu
        return Version(fbgemm_gpu.__version__) >= Version("1.4.0")
    except Exception:
        return False


if "UNSLOTH_HAS_FBGEMM" not in os.environ:
    os.environ["UNSLOTH_HAS_FBGEMM"] = "0"
_FBGEMM_BLOCK = []  # [probe result] once known


def fbgemm_block_fp8_available():
    """Whether FBGEMM's block FP8 GEMM works here. Probed once, on first need, on this process's own card: at
    import it ran on GPU 0, so every torchrun rank opened a CUDA context there. Sets UNSLOTH_HAS_FBGEMM."""
    if _FBGEMM_BLOCK:
        return _FBGEMM_BLOCK[0]
    if not _fbgemm_block_installed() or not torch.cuda.is_available():
        _FBGEMM_BLOCK.append(False)
        return False
    # Suppress CUDA printf during the probe: on Blackwell (SM100) FBGEMM's SM90 CUTLASS kernel floods
    # stdout with "Arch conditional MMA" before aborting.
    from unsloth.import_fixes import suppress_cuda_printf

    device = _fbgemm_probe_device()
    try:
        # The guard covers suppress_cuda_printf's synchronize too, else it syncs (and opens) the current card.
        with torch.cuda.device(device), suppress_cuda_printf():
            has_fbgemm = test_has_fbgemm(device)
    except torch.cuda.OutOfMemoryError:
        has_fbgemm = None
    except Exception:
        has_fbgemm = False
    if has_fbgemm is None:
        return False  # out of memory: not known yet, so not latched
    _FBGEMM_BLOCK.append(has_fbgemm)
    os.environ["UNSLOTH_HAS_FBGEMM"] = "1" if has_fbgemm else "0"
    if has_fbgemm:
        logger.info(f"Using fbgemm_gpu block quantized FP8 matmul")
    return has_fbgemm


def _pick_fp8_block_quant_linear(block_forward):
    # Decode-sized calls take the GEMV whichever block GEMM was selected.
    if (
        block_forward is fp8_torch_block_quant_forward
        and not _is_rocm_torch(torch)
        and _SM_COUNTS
        and min(_SM_COUNTS) >= 100
    ):
        _fp8_block_small_m_first.__wrapped__ = fp8_torch_block_quant_forward
        return _fp8_block_small_m_first
    return _with_fp8_block_gemv(block_forward)


def resolve_fp8_block_quant_linear():
    """Bind fp8_block_quant_linear (and FP8Linear.forward) to the block GEMM for this host, probing FBGEMM if it
    is installed. The loader calls it before the model is built; it is a no-op once bound."""
    global fp8_block_quant_linear
    if fp8_block_quant_linear is not _fp8_block_quant_linear_unresolved:
        return fp8_block_quant_linear
    has_fbgemm = fbgemm_block_fp8_available()
    if not _FBGEMM_BLOCK:
        # Probe ran out of memory: the Triton / torch route for now, probed again on the next call.
        return _pick_fp8_block_quant_linear(fp8_torch_block_quant_forward)
    fp8_block_quant_linear = _pick_fp8_block_quant_linear(
        fp8_fbgemm_block_linear if has_fbgemm else fp8_torch_block_quant_forward
    )
    if FP8Linear is not None and getattr(FP8Linear.forward, "_unsloth_fp8_unresolved", False):
        FP8Linear.forward = module_forward_patch(
            fp8_block_quant_linear, "weight_scale_inv", _fp8_per_row_linear
        )
    return fp8_block_quant_linear


def _fp8_block_quant_linear_unresolved(X, weight, weight_scale):
    # FBGEMM installed, not probed yet. A compiled region cannot probe: the torch route, probed when eager.
    if torch.compiler.is_compiling():
        return _pick_fp8_block_quant_linear(fp8_torch_block_quant_forward)(X, weight, weight_scale)
    return resolve_fp8_block_quant_linear()(X, weight, weight_scale)


fp8_block_quant_linear = _fp8_block_quant_linear_unresolved
if not _fbgemm_block_installed():
    # Nothing to probe: bound now, exactly as before.
    _FBGEMM_BLOCK.append(False)
    fp8_block_quant_linear = _pick_fp8_block_quant_linear(fp8_torch_block_quant_forward)


# Not torch.compiled, for the same reason as fp8_torch_block_quant_forward.
def fp8_linear(
    X,
    weight,
    weight_scale,
    bias = None,
):
    # Transposed block view (LoRA_MLP backward's downW.t()): the block kernel re-orients rectangular scale grids
    # from the shapes, but a square grid (or non-square blocks) is ambiguous, so dequantize the stored layout.
    transposed = _is_transposed_view(weight)
    # One-column block grid (in_features <= block): dequantize with the resolved block size, since a view drops it.
    stored = weight.t() if transposed else weight
    one_column = _one_column_block_grid(stored, weight_scale)
    if one_column is not None:
        W = _blockwise_weight_dequant_any_shape(stored, weight_scale, one_column, X.dtype)
        out = torch.matmul(X, W if transposed else W.t())
        # Autocast returns its own dtype: add the bias in the wider of it and X.dtype (either alone can overflow
        # fp16), then return X.dtype, where callers accumulate the LoRA term in place.
        if bias is not None:
            acc = torch.promote_types(out.dtype, X.dtype)
            out = out.to(acc) + bias.to(acc)
        return out if out.dtype == X.dtype else out.to(X.dtype)
    if transposed and (
        weight_scale.ndim == 2
        and weight_scale.shape[1] > 1
        and (
            weight_scale.shape[0] == weight_scale.shape[1]
            or len(set(getattr(weight_scale, "block_size", None) or [128, 128])) > 1
        )
    ):
        out = torch.matmul(X, weight_dequant(weight, weight_scale, X.dtype).t())
        return out if bias is None else out + bias
    # Per-tensor (scalar scale) or block FP8 (2D scale, multiple columns).
    if weight_scale.numel() == 1 or (weight_scale.ndim == 2 and weight_scale.shape[1] > 1):
        out = fp8_block_quant_linear(X, weight, weight_scale)
    # Row/channel FP8: 2D scale shaped (n, 1).
    else:
        out = fbgemm_fp8_linear(X, weight, weight_scale, bias)
    return out


def _fp8_row_add_kernel_ok(X, weight):
    """Whether X @ weight.t() runs as an FP8 GEMM here, by the rules of the row-wise linear; else dequantize."""
    N, K = weight.shape
    if not X.is_cuda or N % 16 or K % 16 or _fp8_kernel_unsupported(weight, torch.float8_e4m3fn):
        return False
    backend = _fp8_rowwise_backend(X.device)
    if backend is None or X.shape[0] <= _fp8_dequant_max_rows(X.device, N * K):
        return False
    return backend != "tensorwise" or _fp8_tensorwise_wins(X.shape[0], N * K)


@_opaque_under_compile(
    "fp8_linear_add",
    lambda X, weight, weight_scale, delta, block_n = 128, block_k = 128: delta.new_empty(delta.shape),
)
def fp8_linear_add(
    X: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    delta: torch.Tensor,
    block_n: int = 128,
    block_k: int = 128,
) -> torch.Tensor:
    """delta + X @ weight.t() for X [M, K], summed in float32 and rounded once. fp8_linear returns the base product
    already rounded: added to that, a LoRA update smaller than half a step of the base output is lost."""
    from .fp8_lora import fp8_lora_accum

    if X.shape[0] == 0:
        return delta.clone()
    if not weight.is_contiguous():
        weight, weight_scale = weight.contiguous(), weight_scale.contiguous()
    N, K = weight.shape
    if _is_per_row_scale(weight, weight_scale):
        if _fp8_row_add_kernel_ok(X, weight):
            one = _fp8_unit_scale(X.device)
            scale = weight_scale.float().view(1, -1)
            return fp8_lora_accum(X, weight, scale, delta, one, False, False)
        W = weight_dequant(weight, weight_scale, X.dtype)
    else:
        block = [block_n, block_k]
        if weight_scale.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            weight_scale = weight_scale.to(torch.float32)
        if (
            X.is_cuda
            and K % block_k == 0
            and not any(b & (b - 1) for b in block)
            and not _fp8_kernel_unsupported(weight, torch.float8_e4m3fn)
            and not _fp8_device_lacks_mma(weight.device)
        ):
            grid = (triton.cdiv(N, block_n), triton.cdiv(K, block_k))
            scale = weight_scale
            if scale.numel() == 1:
                scale = scale.view(1, 1).expand(grid).contiguous()
            codes, x_scale = act_quant(X, block_k)
            return _w8a8_block_matmul(codes, weight, x_scale, scale, block, delta.dtype, delta)
        W = _blockwise_weight_dequant_any_shape(weight, weight_scale, block, X.dtype)
    out = torch.addmm(delta, X, W.t())
    return out if out.dtype == delta.dtype else out.to(delta.dtype)


_FP8_WEIGHT_DTYPES = tuple(
    getattr(torch, n)
    for n in ("float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz")
    if hasattr(torch, n)
)


def _is_per_row_scale(weight, weight_scale):
    """A (out_features, 1) scale is per-row; a block grid has ceil(out / block) rows, equal to out only if out == 1."""
    return (
        weight.dim() == 2
        and weight_scale.dim() == 2
        and weight_scale.shape[1] == 1
        and weight.shape[0] > 1
        and weight_scale.shape[0] == weight.shape[0]
    )


def _fp8_per_row_linear(X, weight, weight_scale):
    # Looked up per call, so the rowwise route stays the module global.
    return fbgemm_fp8_linear(X, weight, weight_scale)


def module_forward_patch(
    forward_function,
    scale_attr = "weight_scale",
    per_row_function = None,
):
    def patched_forward(self, X):
        weight = self.weight
        if weight.dtype not in _FP8_WEIGHT_DTYPES:
            # bf16 layer the skip list missed: its scale was never loaded.
            bias = self._parameters.get("bias")
            return torch.nn.functional.linear(
                X, weight.to(X.dtype), None if bias is None else bias.to(X.dtype)
            )
        weight_scale = getattr(self, scale_attr)
        # Kernels read block_size off weight/scale, else assume 128x128; tagging 128x128 would only cost a recompile.
        module_block_size = getattr(self, "block_size", None)
        if (
            module_block_size is not None
            and list(module_block_size) != [128, 128]
            and getattr(weight, "block_size", None) is None
            and getattr(weight_scale, "block_size", None) is None
        ):
            # On the scale too: a weight view made under torch.compile loses the weight's tag.
            weight.block_size = weight_scale.block_size = list(module_block_size)
        if per_row_function is not None and _is_per_row_scale(weight, weight_scale):
            out = per_row_function(X, weight, weight_scale)
        else:
            out = forward_function(X, weight, weight_scale)
        # The kernels take no bias, so a biased Linear (Qwen2-style q/k/v) adds it here; fbgemm keeps it fp32.
        bias = self._parameters.get("bias")
        return out if bias is None else out + bias.to(out.dtype)

    return patched_forward


# Patch the forward functions of the layers (for compiled models)
if FbgemmFp8Linear is not None:
    FbgemmFp8Linear.forward = module_forward_patch(fbgemm_fp8_linear, "weight_scale")
if FP8Linear is not None:
    FP8Linear.forward = module_forward_patch(
        fp8_block_quant_linear, "weight_scale_inv", _fp8_per_row_linear
    )
    if fp8_block_quant_linear is _fp8_block_quant_linear_unresolved:
        FP8Linear.forward._unsloth_fp8_unresolved = True

# Fused grouped matmul has no backward: dequant for training, gate on self.training so
# the checkpoint no-grad forward and its recompute match.
if FP8GroupedLinear is not None:
    _fp8_grouped_forward_orig = FP8GroupedLinear.forward
    _assume_constant_result = getattr(torch.compiler, "assume_constant_result", None) or (
        torch._dynamo.assume_constant_result
    )

    def _fp8_to_local(t):
        dt = getattr(getattr(torch, "distributed", None), "tensor", None)
        DTensor = getattr(dt, "DTensor", None) if dt is not None else None
        return t.to_local() if DTensor is not None and isinstance(t, DTensor) else t

    def _fp8_grouped_dequant(weight, scale_inv, block_size, dtype):
        # Honor the layer's block size; weight_dequant would assume 128 and mis-scale.
        if block_size is not None and len(block_size) == 2:
            return _blockwise_weight_dequant_any_shape(weight, scale_inv.float(), block_size, dtype)
        return weight_dequant(weight, scale_inv.float()).to(dtype)

    class _FP8GroupedMM(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, weight, scale_inv, n_groups, block_size, bias):
            weight, scale_inv = _fp8_to_local(weight), _fp8_to_local(scale_inv)
            hidden = x.shape[-1]
            W = _fp8_grouped_dequant(weight, scale_inv, block_size, x.dtype)
            out_per = W.shape[0] // n_groups
            xg = x.reshape(-1, n_groups, hidden).transpose(0, 1)
            y = torch.bmm(xg, W.view(n_groups, out_per, hidden).transpose(1, 2))
            # Under autocast bmm runs in the autocast dtype, not x's: backward multiplies in the same dtype.
            mm_dtype = y.dtype
            y = y.transpose(0, 1).reshape(*x.shape[:-2], n_groups, out_per)
            if bias is not None:
                y = y + bias.view(n_groups, out_per)
            ctx.save_for_backward(weight, scale_inv)
            ctx.n_groups, ctx.out_per, ctx.x_shape = n_groups, out_per, x.shape
            ctx.dtype, ctx.has_bias, ctx.block_size = x.dtype, bias is not None, block_size
            ctx.mm_dtype = mm_dtype
            return y

        @staticmethod
        def backward(ctx, grad_y):
            weight, scale_inv = ctx.saved_tensors
            ng, out_per, hidden = ctx.n_groups, ctx.out_per, ctx.x_shape[-1]
            # Same weight bits as the forward (dequant to x.dtype, autocast to mm_dtype); fp32 or mm_dtype x is
            # one rounding of the dequant's fp32 math, so decode straight to mm_dtype in one buffer.
            if ctx.dtype == torch.float32 or ctx.dtype == ctx.mm_dtype:
                W = _fp8_grouped_dequant(weight, scale_inv, ctx.block_size, ctx.mm_dtype)
            else:
                W = _fp8_grouped_dequant(weight, scale_inv, ctx.block_size, ctx.dtype).to(
                    ctx.mm_dtype
                )
            W = W.view(ng, out_per, hidden)
            gy = grad_y.reshape(-1, ng, out_per).transpose(0, 1)
            grad_x = (
                torch.bmm(gy.to(ctx.mm_dtype), W).transpose(0, 1).reshape(ctx.x_shape).to(ctx.dtype)
            )
            grad_bias = gy.sum(1).reshape(-1) if ctx.has_bias else None
            return grad_x, None, None, None, None, grad_bias

    def _fp8_grouped_eval_kernel_loader():
        import transformers.integrations.finegrained_fp8 as _ff8

        if "lazy_load_kernel" not in inspect.getsource(_ff8):
            return None
        # 5.11+ call the public wrapper; 5.9 and 5.10.x only have the private loader, which raises on failure.
        loader = getattr(_ff8, "load_finegrained_fp8_kernel", None)
        if loader is not None:
            return lambda: loader() is not None
        loader = getattr(_ff8, "_load_finegrained_fp8_kernel", None)
        if loader is not None:

            def _load_private():
                loader()
                return True

            return _load_private
        from transformers.integrations.hub_kernels import lazy_load_kernel

        return lambda: lazy_load_kernel("finegrained-fp8") is not None

    def _fp8_hub_offline():
        try:
            import huggingface_hub

            if hasattr(huggingface_hub, "is_offline_mode"):
                return bool(huggingface_hub.is_offline_mode())
            from huggingface_hub import constants

            return bool(constants.HF_HUB_OFFLINE)
        except Exception:
            return os.environ.get("HF_HUB_OFFLINE", "0").upper() in ("1", "ON", "YES", "TRUE")

    def _fp8_grouped_eval_load_error_is_permanent(e):
        if isinstance(e, (ImportError, AttributeError)):
            return True
        if type(e).__name__ in ("OfflineModeIsEnabled", "LocalEntryNotFoundError"):
            return True
        return _fp8_hub_offline()

    _FP8_OOM_ERRORS = tuple(
        {
            t
            for t in (
                getattr(torch, "OutOfMemoryError", None),
                getattr(torch.cuda, "OutOfMemoryError", None),
            )
            if isinstance(t, type)
        }
    )

    def _fp8_grouped_eval_kernel_ok():
        try:
            loader = _fp8_grouped_eval_kernel_loader()
            if loader is None:
                return True
            from transformers.integrations.hub_kernels import is_kernels_available

            if not is_kernels_available():
                return False
            return bool(loader())
        except _FP8_OOM_ERRORS:
            # The dequant path materialises the whole grouped weight, so do not trade an OOM for a bigger one.
            raise
        except Exception as e:
            permanent = _fp8_grouped_eval_load_error_is_permanent(e)
            logger.info(
                "Unsloth: grouped FP8 eval uses the dequant path, its kernel did not load"
                f"{'' if permanent else ' (will retry)'}: {e}"
            )
            return False if permanent else None

    from threading import Lock as _fp8_lock, Timer as _fp8_timer
    from time import monotonic as _fp8_monotonic

    _FP8_KERNEL_RETRY_WAIT = "retry_wait"
    _FP8_GROUPED_EVAL_KERNEL_OK = None
    _FP8_GROUPED_EVAL_KERNEL_FAILURES = 0
    _FP8_GROUPED_EVAL_KERNEL_RETRY_AT = 0.0
    _FP8_GROUPED_EVAL_KERNEL_MAX_FAILURES = 4
    _FP8_GROUPED_EVAL_KERNEL_BACKOFF_S = 30.0
    _FP8_GROUPED_EVAL_KERNEL_LOCK = _fp8_lock()

    def _fp8_grouped_eval_kernel_rearm():
        global _FP8_GROUPED_EVAL_KERNEL_OK
        with _FP8_GROUPED_EVAL_KERNEL_LOCK:
            if _FP8_GROUPED_EVAL_KERNEL_OK == _FP8_KERNEL_RETRY_WAIT:
                _FP8_GROUPED_EVAL_KERNEL_OK = None

    # Dynamo runs this eagerly while tracing and bakes in the result, so the Hub load never lands in a graph.
    @_assume_constant_result
    def _fp8_grouped_eval_kernel_ready():
        global \
            _FP8_GROUPED_EVAL_KERNEL_OK, \
            _FP8_GROUPED_EVAL_KERNEL_FAILURES, \
            _FP8_GROUPED_EVAL_KERNEL_RETRY_AT
        state = _FP8_GROUPED_EVAL_KERNEL_OK
        if state is True or state is False:
            return state
        if state == _FP8_KERNEL_RETRY_WAIT and _fp8_monotonic() < _FP8_GROUPED_EVAL_KERNEL_RETRY_AT:
            return False
        with _FP8_GROUPED_EVAL_KERNEL_LOCK:
            state = _FP8_GROUPED_EVAL_KERNEL_OK
            # Another caller may have settled it (a success is never overwritten) or still be backing off.
            if state is True or state is False:
                return state
            if (
                state == _FP8_KERNEL_RETRY_WAIT
                and _fp8_monotonic() < _FP8_GROUPED_EVAL_KERNEL_RETRY_AT
            ):
                return False
            ok = _fp8_grouped_eval_kernel_ok()
            if ok is not None:
                _FP8_GROUPED_EVAL_KERNEL_OK = ok
                return ok
            _FP8_GROUPED_EVAL_KERNEL_FAILURES += 1
            if _FP8_GROUPED_EVAL_KERNEL_FAILURES >= _FP8_GROUPED_EVAL_KERNEL_MAX_FAILURES:
                _FP8_GROUPED_EVAL_KERNEL_OK = False
                return False
            delay = _FP8_GROUPED_EVAL_KERNEL_BACKOFF_S * 4 ** (
                _FP8_GROUPED_EVAL_KERNEL_FAILURES - 1
            )
            _FP8_GROUPED_EVAL_KERNEL_RETRY_AT = _fp8_monotonic() + delay
            _FP8_GROUPED_EVAL_KERNEL_OK = _FP8_KERNEL_RETRY_WAIT
        # Timer re-arms the probe for compiled graphs; if it cannot start, eager calls still retry by the clock.
        try:
            timer = _fp8_timer(delay, _fp8_grouped_eval_kernel_rearm)
            timer.daemon = True
            timer.start()
        except Exception:
            pass
        return False

    def _fp8_grouped_forward(self, x):
        # The upstream eval path runs its own fp8e4nv kernels (Hub kernels on newer transformers), so pre-sm89 and
        # an install without `kernels` use the dequant path here too, not only while training.
        if self.weight.element_size() > 1:
            return _fp8_grouped_forward_orig(self, x)
        if not self.training and not _fp8_kernel_unsupported(self.weight, torch.float8_e4m3fn):
            _fp8_grouped_eval_kernel_ready()
            # Read after the probe: Dynamo guards this global; a dequant graph traced in backoff is dropped on change.
            if _FP8_GROUPED_EVAL_KERNEL_OK is True:
                return _fp8_grouped_forward_orig(self, x)
        bias = self.bias if self.has_bias else None
        return _FP8GroupedMM.apply(
            x,
            self.weight,
            self.weight_scale_inv,
            self.n_groups,
            getattr(self, "block_size", None),
            bias,
        )

    FP8GroupedLinear.forward = _fp8_grouped_forward
