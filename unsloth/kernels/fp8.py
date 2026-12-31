# SPDX-License-Identifier: Apache-2.0
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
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
from typing import List, Optional
from unsloth_zoo.utils import Version

from .indexing import long_indexing
from .triton_launch import launch_eager, tma_descriptor
from ..fake_tensors import is_cpp_fake_tensor
from ..rocm_build import is_rocm_torch as _is_rocm_torch
from ..out_of_memory import is_out_of_memory, out_of_memory_errors
from unsloth_zoo.log import logger
from unsloth_zoo.temporary_patches.common import torch_compile

torch_matmul = torch.matmul


# device_count() in a compiled region breaks the graph, so read it once here.
_CUDA_MULTI_DEVICE = torch.cuda.is_available() and torch.cuda.device_count() > 1
_XPU_MULTI_DEVICE = (
    hasattr(torch, "xpu") and torch.xpu.is_available() and torch.xpu.device_count() > 1
)


def _fp8_triton_device_context(tensor: torch.Tensor, static_device_count = False):
    # static_device_count is for forward-only kernels: torch 2.11 compiles the block backward to zeros.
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
    # Tracing the launcher breaks the graph and recompiles Triton kernels, so torch.compile sees one op.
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

        # Eager calls never dispatch the op, so count_lowp_gemms() is told here.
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


# ROCm Triton fuses multiply + fp16 cast, dropping -0.0 and rounding differently, so round with integer ops.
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
    # int32 offs_m * N overflows past 2**31 elements, so index in int64.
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
    """W.t() is a view and keeps no Python attributes, so fall back to the tag on its base."""
    tag = getattr(t, "block_size", None)
    base = getattr(t, "_base", None)
    return tag if tag is not None or base is None else getattr(base, "block_size", None)


def _one_column_block_grid(weight, scale):
    """[b0, b1] if `scale` is a (ceil(out / b0), 1) block grid of `weight` with in_features <= b1, else None."""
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
    # fp16 scales go subnormal below 6.1e-5 and overflow above 65504: multiply by the fp32 scale, round once.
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
        # Below sm80 Inductor never compiles bf16 graphs, so the torch expression runs eagerly.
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
    if s.numel() == 1:
        return _scale_mul(x, s.view(1, 1), dtype)
    # Block scales with one column (in_features <= block_size[1]), not per-row scales.
    elif (block := _one_column_block_grid(x, s)) is not None:
        return _blockwise_weight_dequant_any_shape(x, s, block, dtype)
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
        # The any-shape helper also covers GPUs before sm89.
        return _blockwise_weight_dequant_any_shape(
            x, s, getattr(s, "block_size", None) or [128, 128], dtype
        )


# Triton's fp32 -> e4m3 .to() on sm89 rounds twice through fp16, unlike torch near ties.
_FP8_RN_CAST = not _is_rocm_torch(torch) and os.environ.get("UNSLOTH_FP8_RN_CAST", "1") != "0"


def _fp8_rn_cast(tensor):
    return _FP8_RN_CAST and tensor.device.type == "cuda"


_FP8_ROWWISE_RN_CAST_BY_DEVICE = {}


def _fp8_rowwise_rn_cast(device):
    # Only sm_89 lowers .to(tl.float8e4nv) through fp16; sm_90+ already converts with one cvt.rn.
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
    # All-zero row: keep scale at 1 so LoRA's zero dY does not become NaN.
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

    with _fp8_triton_device_context(x):
        launch_eager(
            act_quant_kernel,
            (triton.cdiv(x.numel(), block_size),),
            (x, y, s),
            3,
            dict(
                BLOCK_SIZE = block_size,
                LONG_INDEXING = long_indexing(x),
                RN_CAST = _fp8_rn_cast(x),
            ),
            x.device,
            enable_fp_fusion = True,
        )
    return y, s


# Adapted from sgl-project/sglang python/sglang/srt/layers/quantization/fp8_kernel.py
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
    ONTO,  # None, or a tensor laid out as C that is added before the one rounding
    BLOCK_SIZE_M: tl.constexpr,  # block size along M (rows)
    BLOCK_SIZE_N: tl.constexpr,  # block size along N (out features)
    BLOCK_SIZE_K: tl.constexpr,  # block size along K (in features)
    GROUP_SIZE_M: tl.constexpr,  # M tiles per swizzle group
    LONG_INDEXING: tl.constexpr = False,  # int64 offsets past 2**31
):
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
    offs_c = stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    if ONTO is not None:
        accumulator += tl.load(ONTO + offs_c, mask = c_mask, other = 0.0).to(tl.float32)

    if C.dtype.element_ty == tl.bfloat16:
        c = accumulator.to(tl.bfloat16)
    elif C.dtype.element_ty == tl.float16:
        c = accumulator.to(tl.float16)
    else:
        c = accumulator.to(tl.float32)
    tl.store(C + offs_c, c, mask = c_mask)


try:
    from triton.tools.tensor_descriptor import TensorDescriptor as _TensorDescriptor
except Exception:
    _TensorDescriptor = None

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
    onto_desc,  # None, or as c_desc: added before the one rounding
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
    if onto_desc is not None:
        accumulator += onto_desc.load([pid_m * BLOCK_SIZE_M, pid_n * BLOCK_SIZE_N]).to(tl.float32)
    c_desc.store([pid_m * BLOCK_SIZE_M, pid_n * BLOCK_SIZE_N], accumulator.to(OUT_DTYPE))


@functools.lru_cache(maxsize = None)
def _fp8_tma_gemm_arch_at(index):
    if _is_rocm_torch(torch):
        return False
    return torch.cuda.get_device_capability(index)[0] == 10 or _fp8_fixed_tile_at(index)


def _fp8_tma_tile(device):
    """(rows per tile, pipeline stages). (128, 4) needs 128 KB of shared memory, more than sm_120 / sm_121 have."""
    return (64, 3) if _fp8_fixed_tile_ok(device) else (128, 4)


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


def _fp8_tma_descriptor(tensor, rows, cols, block_shape):
    # A sliced weight's row pitch is not its width: keep from_tensor's real strides.
    if rows <= 0 or cols <= 0 or tensor.numel() != rows * cols or not tensor.is_contiguous():
        return _TensorDescriptor.from_tensor(tensor.view(rows, cols), list(block_shape))
    return tma_descriptor(tensor, [rows, cols], [cols, 1], block_shape)


def _launch_fp8_tma_gemm(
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
    onto = None,
):
    BLOCK_SIZE_M, stages = _fp8_tma_tile(A.device)
    a_desc = _fp8_tma_descriptor(A, M, K, (BLOCK_SIZE_M, block_k))
    b_desc = _fp8_tma_descriptor(B, N, K, (block_n, block_k))
    c_desc = _fp8_tma_descriptor(C, M, N, (BLOCK_SIZE_M, block_n))
    onto_desc = None if onto is None else _fp8_tma_descriptor(onto, M, N, (BLOCK_SIZE_M, block_n))
    grid = (triton.cdiv(M, BLOCK_SIZE_M) * triton.cdiv(N, block_n),)
    launch_eager(
        _w8a8_block_fp8_matmul_tma,
        grid,
        (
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
            onto_desc,
        ),
        0,
        dict(
            BLOCK_SIZE_M = BLOCK_SIZE_M,
            BLOCK_SIZE_N = block_n,
            BLOCK_SIZE_K = block_k,
            GROUP_SIZE_M = 8,
            NUM_STAGES = stages,
            OUT_DTYPE = _TL_OUT_DTYPES[C.dtype],
        ),
        A.device,
        num_warps = 8,
        enable_fp_fusion = True,
    )


def _fp8_gemm_must_raise(error):
    return (
        is_out_of_memory(error)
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


# cuBLASLt block-scaled FP8 GEMM needs torch >= 2.10, cuBLASLt >= 12.9 and sm_90.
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
    if A.device.type != "cuda":
        return None
    index = A.device.index if A.device.index is not None else torch.cuda.current_device()
    return index if _fp8_cublas_blockwise_arch(index) else None


def _fp8_cublas_blockwise_matmul(A, B, As, Bs, block_size, output_dtype):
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


# UNSLOTH_FP8_TORCHAO_GEMM=1 keeps torchao's block GEMM on sm_120 / sm_121, which times 48 tiles per weight shape and row bucket.
_FP8_TORCHAO_GEMM = os.environ.get("UNSLOTH_FP8_TORCHAO_GEMM", "0").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)


@functools.lru_cache(maxsize = None)
def _fp8_fixed_tile_at(index):
    return (
        not _FP8_TORCHAO_GEMM
        and not _is_rocm_torch(torch)
        and tuple(torch.cuda.get_device_capability(index)) in ((12, 0), (12, 1))
    )


def _fp8_fixed_tile_ok(device):
    if device.type != "cuda":
        return False
    return _fp8_fixed_tile_at(
        device.index if device.index is not None else torch.cuda.current_device()
    )


def _fp8_stages_that_fit(stages, tile_m, tile_n, block_k):
    # sm_120 / sm_121 refuse a launch over 99 KB of shared memory; only blocks of 256 and up get there.
    return max(2, min(stages, 1 + 96 * 1024 // ((tile_m + tile_n) * block_k)))


def _fp8_block_tile(device, M, N, K, block_n, block_k):
    """(tile rows, tile columns, launch options); a tile may span or split scale blocks on N, never span them on K"""
    tile_m = 128 if M >= 128 else max(triton.next_power_of_2(M), 16)
    if not _fp8_fixed_tile_ok(device):
        # The default 4 warps starve 128x128 tiles; smaller decode tiles gain nothing from 8.
        return tile_m, block_n, {"num_warps": 8 if tile_m == 128 else 4}
    if tile_m == 128:
        # Blocks of 128 only get here when the TMA kernel refuses the call.
        tile_n = 64 if block_k >= 128 else 128
        if tile_n % block_n and block_n % tile_n:
            tile_n = block_n
        stages = _fp8_stages_that_fit(3, 64, tile_n, block_k)
        return 64, tile_n, {"num_warps": 8, "num_stages": stages}
    if block_k == 32:
        # Up to 16 rows are bound by weight reads: narrow tiles give more programs, so more reads at once.
        return tile_m, 16 if tile_m == 16 else 64, {"num_warps": 4, "num_stages": 3}
    # A short prompt or one decoded token: as few columns per tile as give every SM work.
    tile_n, _, warps, stages = _small_m_config(M, N, 0, device)
    stages = _fp8_stages_that_fit(stages, tile_m, tile_n, block_k)
    return tile_m, tile_n, {"num_warps": warps, "num_stages": stages}


@_opaque_under_compile(
    "fp8_block_matmul_triton",
    lambda A, B, As, Bs, block_size, output_dtype = torch.float32, onto = None: A.new_empty(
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
    onto: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """A @ B.t(); with `onto` (the shape and dtype of the output) onto + A @ B.t(), rounded once."""
    if onto is None:
        C = _fp8_cublas_blockwise_matmul(A, B, As, Bs, block_size, output_dtype)
        if C is not None:
            return C
    else:
        assert onto.shape == A.shape[:-1] + (B.shape[0],) and onto.dtype == output_dtype
        assert onto.is_contiguous()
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

    BLOCK_SIZE_K = block_k
    BLOCK_SIZE_M, BLOCK_SIZE_N, launch_options = _fp8_block_tile(
        A.device, M, N, K, block_n, block_k
    )

    grid = (triton.cdiv(M, BLOCK_SIZE_M) * triton.cdiv(N, BLOCK_SIZE_N),)
    LONG_INDEXING = long_indexing(A, B, C)
    with _fp8_triton_device_context(A):
        if _fp8_tma_gemm_ok(A, B, C, 128 if M > 64 else 64, block_n, block_k, LONG_INDEXING):
            try:
                _launch_fp8_tma_gemm(A, B, C, As, Bs, M, N, K, block_n, block_k, onto)
                return C
            except Exception as error:
                if _fp8_gemm_must_raise(error):
                    raise
                _fp8_tma_gemm_disable(f"{type(error).__name__}: {error}")
        launch_eager(
            _w8a8_block_fp8_matmul,
            grid,
            (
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
                onto,
            ),
            5,
            dict(
                BLOCK_SIZE_M = BLOCK_SIZE_M,
                BLOCK_SIZE_N = BLOCK_SIZE_N,
                BLOCK_SIZE_K = BLOCK_SIZE_K,
                GROUP_SIZE_M = 8,
                LONG_INDEXING = LONG_INDEXING,
            ),
            A.device,
            enable_fp_fusion = True,
            **launch_options,
        )
    return C


# Decode-sized M: act_quant fused into a narrow-N w8a8 GEMM.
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


# Pipeline stages per BLOCK_SIZE_N, fitted on config sweeps.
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
    # Eager only: under torch.compile the M bound would guard on symbolic M and recompile.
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
    # Checkpoints may store weight_scale_inv in bf16; the kernel promotes it.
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
        launch_eager(
            _w8a8_block_fp8_small_m,
            (tiles, split_k),
            (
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
            ),
            6,
            dict(
                GROUP_N = 128,
                BLOCK_SIZE_M = 16,
                BLOCK_SIZE_N = block_n,
                BLOCK_SIZE_K = 128,
                SPLIT_K = split_k,
                RN_CAST = _fp8_rn_cast(X),
            ),
            X.device,
            num_warps = warps,
            num_stages = stages,
            enable_fp_fusion = True,
        )
    return out


@_opaque_under_compile(
    "fp8_block_matmul_torchao",
    lambda A, B, As, Bs, block_size, output_dtype = torch.bfloat16, onto = None: A.new_empty(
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
    onto: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if onto is not None:
        return w8a8_block_fp8_matmul_triton(
            act_q, weight_q, act_scale, weight_scale, block_size, output_dtype, onto
        )
    # torchao indexes in int32, writes bf16 only, uses block_size[1] along N and takes log2(M), so M > 0.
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
    # torchao and Triton outputs match bit for bit, so this choice is speed only.
    if device.type != "cuda" or _is_rocm_torch(torch):
        return False
    index = device.index if device.index is not None else torch.cuda.current_device()
    if tuple(torch.cuda.get_device_capability(index)) == (8, 9):
        return True
    if _fp8_fixed_tile_ok(device):
        return True
    return (
        M > 64 and _FP8_TMA_GEMM and _TensorDescriptor is not None and _fp8_tma_gemm_arch_at(index)
    )


def _select_fp8_block_matmul():
    # Pick Triton outright only when every GPU prefers it at every M; torchao_block_matmul chooses per call.
    if torchao_blockwise_gemm is None:
        return w8a8_block_fp8_matmul_triton
    count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if count and all(
        _prefer_triton_block_matmul_at(torch.device("cuda", i), 1) and not _fp8_fixed_tile_at(i)
        for i in range(count)
    ):
        return w8a8_block_fp8_matmul_triton
    return torchao_block_matmul


# fbgemm <= 1.3.0 silently corrupts blockwise outputs for some shapes, so never use it for block FP8.
fp8_block_matmul = _select_fp8_block_matmul()


def _rocm_fp8e4nv_kernel_supported(device):
    # Mirrors supported_fp8_dtypes in AMD triton's third_party/amd/backend/compiler.py; 3.5+ may emulate fp8.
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
    # Compiled decode steps trace this; torch 2.7 dynamo graph breaks inside packaging's Version.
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
    # Tests that simulate another card must call _fp8_device_lacks_kernel.cache_clear().
    if _is_rocm_torch(torch):
        return not _rocm_fp8e4nv_kernel_supported(device)
    return torch.cuda.get_device_capability(device) < (8, 9)


@functools.lru_cache(maxsize = None)
def _rocm_fp8_mma_arch(device):
    # CDNA3 / CDNA4 and RDNA4 have fp8 matrix cores; every other gfx arch emulates.
    try:
        arch = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0].lower()
    except Exception:
        return False
    return arch.startswith(("gfx94", "gfx95", "gfx12"))


def _fp8_device_lacks_mma(device):
    # On ROCm archs that emulate fp8, torchao's block GEMM autotunes per new row count and training stalls.
    if _fp8_device_lacks_kernel(device):
        return True
    return _is_rocm_torch(torch) and not _rocm_fp8_mma_arch(device)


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
    """True when triton cannot compile this fp8 dtype here; forwards pass e4m3fn, which act_quant always emits."""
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


# Inductor skips graphs with bf16 inputs or outputs on cards without native bf16, which breaks fullgraph.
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
    """(BLOCK_N, BLOCK_K, SPLIT_K, num_warps, num_stages); split K only for long K or narrow N."""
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
        launch_eager(
            _fp8_rowwise_gemv_rows_kernel,
            (triton.cdiv(N, block_n), split_k),
            (X, weight, scale, out, partials, rows, N, K, weight.stride(0)),
            5,
            dict(
                BLOCK_M = _FP8_GEMV_MAX_ROWS,
                BLOCK_N = block_n,
                BLOCK_K = block_k,
                SPLIT_K = split_k,
                LONG_INDEXING = long_indexing(weight),
            ),
            X.device,
            num_warps = warps,
            num_stages = stages,
            enable_fp_fusion = True,
        )
        if split_k > 1:
            launch_eager(
                _fp8_rowwise_gemv_rows_reduce,
                (triton.cdiv(rows * N, 1024),),
                (partials, scale, out, rows, N),
                3,
                dict(SPLIT_K = split_k, BLOCK = 1024),
                X.device,
                enable_fp_fusion = True,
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
    # Triton 3.3 is exact on Blackwell at BLOCK_N 1, which N <= 4096 selects.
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
        launch_eager(
            _fp8_rowwise_gemv_kernel,
            (triton.cdiv(N, block_n),),
            (X, weight, scale, out, N, K, weight.stride(0)),
            4,
            dict(BLOCK_N = block_n, BLOCK_K = 512, LONG_INDEXING = long_indexing(weight)),
            X.device,
            num_warps = 2,
            enable_fp_fusion = True,
        )
    return out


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
    # Returns 0 = never, else max decode rows.
    if (
        not weight.is_cuda
        or weight.dtype != torch.float8_e4m3fn
        or weight.dim() != 2
        or not weight.is_contiguous()
    ):
        return 0
    N, K = weight.shape
    # Limits keep the GEMV to shapes where it was never slower than the block GEMM.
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
        launch_eager(
            _fp8_block_gemv_kernel,
            (n_tiles, split),
            (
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
            ),
            4,
            dict(
                GROUP_N = group_n,
                GROUP_K = group_k,
                BLOCK_M = 16,
                BLOCK_N = block_n,
                BLOCK_K = block_k,
                LONG_INDEXING = long_indexing(weight),
            ),
            X.device,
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
    if not (torch.is_grad_enabled() and X.requires_grad):
        # With torchao selected, try the GEMV first: it skips act_quant.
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


# Expanding the scale over the whole weight needs two m*n float32 temporaries, so chunk by block-rows.
_DEQUANT_CHUNK_ELEMS = 8 * 1024 * 1024


def _torch_blockwise_dequant(weight, weight_scale, block_size, out_dtype):
    # Not compiled, since per-chunk graphs were slower than eager.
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
    # Decode E4M3FN bytes exactly: bias 7, exp 0 subnormal, 0x7F/0xFF NaN.
    exp = (b >> 3) & 15
    man = b & 7
    normal = (((exp + 120) << 23) | (man << 20)).to(tl.float32, bitcast = True)
    value = tl.where(exp == 0, man.to(tl.float32) * 0.001953125, normal)
    value = tl.where((b & 127) == 127, float("nan"), value)
    # Sign as a bit: -x can lower to 0 - x, which turns code 0x80 (-0.0) into +0.0.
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
    # Per-element scale gather: a tile spans several quant blocks, including ragged or rectangular ones.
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


# (rows, cols, num_warps) per program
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
    # Same bits as (weight.float() * scale.float()).to(out_dtype); trainable or traced tensors are declined.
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
    m, n = weight.shape
    if weight_scale.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        weight_scale = weight_scale.to(torch.float32)  # e.g. float8_e8m0fnu scales break triton
    if weight_scale.numel() == 1:
        # The forward stashes the un-expanded scalar, which repeat_interleave cannot grow to (m, n).
        if _per_tensor_dequant_one_pass_ok(weight, weight_scale, out_dtype):
            return _per_tensor_dequant_one_pass(weight, weight_scale.reshape(1).float(), out_dtype)
        return (weight.to(torch.float32) * weight_scale.float()).to(out_dtype)
    kernel_fp8_unsupported = _fp8_kernel_unsupported(weight)
    if (
        m % block_size[0] != 0
        or n % block_size[1] != 0
        or block_size[0] != block_size[1]
        or kernel_fp8_unsupported
        or not (weight.is_cuda or weight.device.type == "xpu")
    ):
        # The triton kernel uses one BLOCK_SIZE for both axes, so it mis-indexes rectangular blocks.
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
    # Pass the real block size: weight_dequant would silently default to 128 and dequantize wrongly.
    return weight_dequant_block(weight, weight_scale, block_size = block_size[0], dtype = out_dtype)


class FP8BlockQuantLinear(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        X,
        weight,
        weight_scale,
        block_size = None,
        delta = None,
    ):
        """With `delta` (rows x out_features, contiguous): delta + X @ weight.t(), rounded once; X has two dimensions."""
        ctx.adds = delta is not None
        m, n = weight.shape

        if weight_scale.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            # The cast returns a fresh tensor without Python attributes, so carry block_size across.
            _scale_block_size = getattr(weight_scale, "block_size", None)
            weight_scale = weight_scale.to(torch.float32)
            if _scale_block_size is not None:
                weight_scale.block_size = _scale_block_size

        original_weight_scale = weight_scale

        if weight_scale.numel() == 1:
            block_size = [128, 128]
            num_blocks_m = triton.cdiv(m, block_size[0])
            num_blocks_n = triton.cdiv(n, block_size[1])
            weight_scale = weight_scale.expand(num_blocks_m, num_blocks_n).contiguous()
        else:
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
            if delta is not None:
                return torch.addmm(delta, X, W_deq.T)
            output = torch_matmul(X, W_deq.T)
            return output if output.dtype == X.dtype else output.to(X.dtype)

        if delta is None and can_use_fp8_block_small_m(X, weight, weight_scale, block_size):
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
                **({} if delta is None else {"onto": delta}),
            )
        ctx.weight = weight
        ctx.weight_scale = original_weight_scale
        ctx.block_size = block_size
        # No no-op .to(): torch 2.11's compiled autograd.Function returns zero dX when output aliases an intermediate.
        return output if output.dtype == X.dtype else output.to(X.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        W_deq = _blockwise_weight_dequant_any_shape(
            ctx.weight, ctx.weight_scale, ctx.block_size, grad_output.dtype
        )
        grad_X = torch_matmul(grad_output, W_deq)
        del W_deq
        rest = (None,) * (len(ctx.needs_input_grad) - 1)
        return (grad_X, *rest[:-1], grad_output) if ctx.adds else (grad_X, *rest)


# Not torch.compiled: after a second weight shape, dynamic shapes recompile the Triton kernel far slower.
def fp8_torch_block_quant_forward(X, weight, weight_scale):
    # Read the tag here, where torch.compile still sees it, and hand it to the autograd.Function.
    block_size = getattr(weight, "block_size", None) or getattr(weight_scale, "block_size", None)
    if not (torch.is_grad_enabled() and X.requires_grad):
        # Nothing to differentiate (decode, no_grad): skip the autograd.Function's per-call host cost.
        return FP8BlockQuantLinear.forward(_NO_CTX(), X, weight, weight_scale, block_size)
    return FP8BlockQuantLinear.apply(X, weight, weight_scale, block_size)


class _NO_CTX:
    pass


def _quantize_fp8_per_row(x, scale_ub = None):
    # Matches FBGEMM quantize_fp8_per_row, including the 1 / (448 * 512) scale floor.
    row_max = x.abs().amax(dim = -1, keepdim = True).float()
    if scale_ub is not None:
        row_max = torch.minimum(row_max, scale_ub.float())
    scale = torch.clamp(row_max / 448.0, min = 1.0 / (448.0 * 512.0))
    y = (x.float() / scale).clamp(-448.0, 448.0)
    # Inductor's e4m3 cast on sm_89 rounds twice via fp16; the sticky bit makes the pair round once to nearest even.
    if torch.compiler.is_compiling() and x.is_cuda and _fp8_rowwise_rn_cast(x.device):
        y = _fp16_sticky_bit(y)
    return y.to(torch.float8_e4m3fn), scale


def _fp16_sticky_bit(y):
    # For |y| >= 2**-14 bit 13 is the fp16 last bit; adding 0x1FFF carries into it only if a lower bit is set.
    bits = y.view(torch.int32)
    return (bits | ((bits + 0x1FFF) & 0x2000)).view(torch.float32)


def _clear_failed_probe(device):
    # A failed probe GEMM must not poison the context: synchronize, then a launch reads and resets the CUDA error.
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


def _rowwise_gemm_works(gemm, device):
    # Out of memory says nothing about the kernel: return None, which callers must not cache.
    try:
        x = torch.ones(128, 128, dtype = torch.float8_e4m3fn, device = device)
        return bool((gemm(x) == 128).all())
    except Exception as error:
        if is_out_of_memory(error):
            return None
        _clear_failed_probe(device)
        return False


_FP8_ROWWISE_BACKENDS = ("fbgemm", "scaled_mm", "tensorwise", "dequant")
# Forces the rowwise FP8 backend, for testing only.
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
    """FBGEMM ships no sm120 kernels; torch._scaled_mm keeps its numerics there."""
    backend = _FP8_ROWWISE_BACKEND_BY_DEVICE.get(device)
    if backend is not None:
        return backend
    if _FP8_ROWWISE_BACKEND_ENV in _FP8_ROWWISE_BACKENDS:
        backend = _FP8_ROWWISE_BACKEND_ENV
    else:
        backend = _select_fp8_rowwise_backend(device)
    if backend is None:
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
    # Compiled callers probe once at trace time and bake the answer in; an lru_cache wrapper would be traced.
    _fp8_rowwise_backend = torch._dynamo.assume_constant_result(_fp8_rowwise_backend)


# Before torch 2.14, rowwise CUTLASS without a bias writes bf16 bits into an fp16 output.
_SCALED_MM_FP16_OUT_BROKEN = torch.__version__ < "2.14.0"
# On torch 2.10-2.13 a zero fp16 bias makes rowwise CUTLASS write fp16.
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
        return False  # out of memory: not cached, so the next call probes again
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
        if type(bias) is torch.Tensor and not is_cpp_fake_tensor(bias):
            if len(_SCALED_MM_FP16_ZERO_BIAS_CACHE) >= _SCALED_MM_FP16_ZERO_BIAS_CACHE_MAX:
                _SCALED_MM_FP16_ZERO_BIAS_CACHE.clear()
            _SCALED_MM_FP16_ZERO_BIAS_CACHE[key] = bias
    return bias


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


# Opaque under compile, so the compiled wrapper and the direct path run this kernel with bitwise equal outputs.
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
            launch_eager(
                _fp8_unit_scale_epilogue_kernel,
                (triton.cdiv(numel, 1024),),
                (acc, x_scale, weight_scale, out, acc.shape[1], numel),
                4,
                dict(BLOCK = 1024),
                acc.device,
                num_warps = 4,
                enable_fp_fusion = True,
            )
    return out


def _fp8_unit_scale_mm(
    x_quantized,
    weight,
    x_scale,
    weight_scale,
    out_dtype,
    use_fast_accum = True,
):
    """Rowwise FP8 GEMM on the tensorwise torch._scaled_mm: unit scales, then the row and column scales in float32."""
    one = _fp8_unit_scale(x_quantized.device)
    acc = torch._scaled_mm(
        x_quantized,
        weight.t(),
        scale_a = one,
        scale_b = one,
        out_dtype = torch.float32,
        use_fast_accum = use_fast_accum,
    )
    acc = acc[0] if isinstance(acc, tuple) else acc
    return _fp8_unit_scale_epilogue(acc, x_scale, weight_scale, out_dtype)


def _parse_fp8_dequant_max_rows(value):
    try:
        rows = int(str(value).strip())
    except (TypeError, ValueError):
        return None
    return rows if rows >= 0 else None


# Up to this many rows the scaled_mm backend dequantizes the weight and runs a 16-bit GEMM.
_FP8_DEQUANT_MAX_ROWS_ENV = _parse_fp8_dequant_max_rows(
    os.environ.get("UNSLOTH_FP8_DEQUANT_MAX_ROWS")
)
_FP8_DEQUANT_MAX_ROWS = 64 if _FP8_DEQUANT_MAX_ROWS_ENV is None else _FP8_DEQUANT_MAX_ROWS_ENV
# A 16-bit weight copy larger than L2 makes dequant memory bound, so _scaled_mm wins at fewer rows.
_FP8_LARGE_WEIGHT_DEQUANT_MAX_ROWS = 16


# Measured on sm89 only; other architectures keep the default row limit.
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
    if _FP8_DEQUANT_MAX_ROWS_ENV is None:
        l2 = _fp8_l2_cache_bytes(device)
        if l2 > 0 and weight_numel * 2 > l2:
            return _FP8_LARGE_WEIGHT_DEQUANT_MAX_ROWS
    return _FP8_DEQUANT_MAX_ROWS


# Tensorwise gate, measured on L4 in bf16: smaller weights are host bound, so they keep dequant.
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
            # The kernel needs weight dims divisible by 8, and padding is slower than dequant plus bf16 matmul.

            # quantize_fp8_per_row squashes leading dims; save the shape first.
            output_shape = (*x.shape[:-1], -1)
            # x_quantized and x_scale may land on another device; moving them here gives gibberish, so move the output.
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
            # Decode-sized calls: dequant + 16-bit GEMM beats quantizing the activation unless the weight spills L2.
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
            # FbgemmFp8Linear keeps its bias in float32, so the sum may need a cast back.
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
            # Transposed, dims the FP8 GEMM does not support, or no working FP8 GEMM here: dequant.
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


# Rowwise FP8 decode is host bound in the compiled wrapper: launch Inductor's kernels directly (bitwise equal).
try:
    from unsloth_zoo.temporary_patches.common import UNSLOTH_COMPILE_DISABLE as _COMPILE_DISABLED
except ImportError:
    _COMPILE_DISABLED = os.environ.get("UNSLOTH_COMPILE_DISABLE", "0") in ("1", "partial")


def _fp8_rowwise_direct_enabled(setting, compile_disabled):
    # The uncompiled wrapper rounds the scale to the activation dtype first, so the direct path would change outputs.
    if compile_disabled:
        return False
    return setting.strip().lower() not in ("0", "false", "no", "off")


_FP8_ROWWISE_DIRECT = _fp8_rowwise_direct_enabled(
    os.environ.get("UNSLOTH_FP8_ROWWISE_DIRECT", "1"), _COMPILE_DISABLED
)
# Past this many rows the call is GPU bound and the compiled wrapper costs nothing extra.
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
    LIKE_TORCHAO: tl.constexpr = False,  # scale rounded to the dtype of x, then IEEE division
    smallest = 0.0,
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
    if LIKE_TORCHAO:
        row_max = tl.maximum(row_max, smallest, propagate_nan = tl.PropagateNan.ALL)
        # On a card torch divides by a constant as a multiply with its reciprocal.
        scale = (row_max * (1.0 / 448.0)).to(x_ptr.dtype.element_ty).to(tl.float32)
    else:
        scale = tl.maximum(
            row_max / 448.0, 1.0 / (448.0 * 512.0), propagate_nan = tl.PropagateNan.ALL
        )
    if ONE_BLOCK:
        y = tl.math.div_rn(x, scale[:, None]) if LIKE_TORCHAO else x / scale[:, None]
        y = tl.maximum(y, -448.0, propagate_nan = tl.PropagateNan.ALL)
        y = tl.minimum(y, 448.0, propagate_nan = tl.PropagateNan.ALL)
        tl.store(y_row + offs, _to_e4m3_paired(y, RN_CAST), mask = offs < K)
    else:
        for k in range(0, K, BLOCK_K):
            mask = k + offs < K
            xk = tl.load(x_row + k + offs, mask = mask, other = 0.0).to(tl.float32)
            y = tl.math.div_rn(xk, scale[:, None]) if LIKE_TORCHAO else xk / scale[:, None]
            y = tl.maximum(y, -448.0, propagate_nan = tl.PropagateNan.ALL)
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


def _fp8_rowwise_direct_route(
    X,
    weight,
    weight_scale,
    max_rows = _FP8_ROWWISE_DIRECT_MAX_ROWS,
):
    """The compiled branch an eager call would take, when the direct path reproduces it; else None."""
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
        or (max_rows is not None and X.numel() > max_rows * K)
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


def _fp8_rowwise_direct(
    X,
    weight,
    weight_scale,
    bias,
    route,
    torchao = None,
):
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
            launch_eager(
                _fp8_act_quant_per_row_kernel,
                (M,),
                (
                    x2,
                    x_quantized,
                    x_scale,
                    x_scale if scale_ub is None else scale_ub,
                    K,
                    x2.stride(0),
                ),
                4,
                dict(
                    HAS_UB = scale_ub is not None,
                    BLOCK_K = block_k,
                    ONE_BLOCK = block_k >= K,
                    RN_CAST = _fp8_rowwise_rn_cast(X.device),
                    LIKE_TORCHAO = torchao is not None,
                    smallest = 0.0 if torchao is None else torchao[1],
                ),
                X.device,
                num_warps = 4 if block_k <= 4096 else 16,
                enable_fp_fusion = True,
            )
        fast = torchao is None or torchao[0]
        if route == "tensorwise":
            output = _fp8_unit_scale_mm(x_quantized, weight, x_scale, weight_scale, X.dtype, fast)
        else:
            inside = None
            if torchao is not None and bias is not None and bias.dtype == X.dtype == torch.bfloat16:
                inside, bias = bias, None
            output = torch._scaled_mm(
                x_quantized,
                weight.t(),
                scale_a = x_scale,
                scale_b = (
                    weight_scale if weight_scale.dtype == torch.float32 else weight_scale.float()
                ).view(1, -1),
                bias = _scaled_mm_fp16_bias(X, weight) if inside is None else inside,
                out_dtype = _scaled_mm_out_dtype(X.dtype),
                use_fast_accum = fast,
            )
    else:
        W_deq = torch.empty(weight.shape, device = weight.device, dtype = X.dtype)
        numel = W_deq.numel()
        with _fp8_triton_device_context(weight, static_device_count = True):
            launch_eager(
                _fp8_rowwise_dequant_kernel,
                (triton.cdiv(numel, 1024),),
                (weight, weight_scale, W_deq, numel, K),
                3,
                dict(BLOCK = 1024),
                weight.device,
                num_warps = 4,
                enable_fp_fusion = True,
            )
        output = torch_matmul(X, W_deq.t())
    if bias is not None:
        output = output + bias
    # FbgemmFp8Linear keeps its bias in float32, so the sum may need a cast back.
    if output.dtype != X.dtype:
        output = output.to(X.dtype)
    return output.reshape(output_shape) if route != "dequant" else output


@functools.lru_cache(maxsize = None)
def _in_dtype(value, dtype):
    return torch.tensor(value, dtype = dtype).item()


# Timed on RTX 40 / L4 and RTX 50 only; H100, B200 and AMD keep torchao's launches.
_FP8_EAGER_ROWS_TIMED_ON = ((8, 9), (12, 0))


@functools.lru_cache(maxsize = None)
def _fp8_eager_rows_timed(device):
    if device.type != "cuda" or _is_rocm_torch(torch):  # gfx1200 is (12, 0) as well
        return False
    return tuple(torch.cuda.get_device_capability(device)) in _FP8_EAGER_ROWS_TIMED_ON


def fp8_rowwise_eager_linear(
    X,
    weight,
    weight_scale,
    bias = None,
    use_fast_accum = False,
    smallest = None,
):
    if torch.compiler.is_compiling() or not _fp8_eager_rows_timed(X.device):
        return None
    if _fp8_rowwise_direct_route(X, weight, weight_scale, max_rows = None) is None:
        return None
    # Never "dequant": a 16-bit copy of the weight would cost memory on every short call.
    route = _fp8_rowwise_backend(X.device)
    if (
        route not in ("scaled_mm", "tensorwise")
        or weight.shape[0] % 16
        or weight.shape[1] % 16
        or (route == "scaled_mm" and not _scaled_mm_dtype_supported(X))
    ):
        return None
    settings = (bool(use_fast_accum), _in_dtype(smallest or 0.0, X.dtype))
    return _fp8_rowwise_direct(X, weight, weight_scale, bias, route, settings)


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
        # A (1, 1) scale that really is this weight's grid still fits, so only a true per-tensor scale falls back.
        per_tensor = weight_scale.numel() == 1 and not fits
        if not per_tensor:
            fits_transposed = triton.cdiv(n, bs_n) == p and triton.cdiv(m, bs_k) == q
            # Backward passes W.t(), so its block axes swap; at m == n only the stride tells the two grids apart.
            if fits_transposed and (not fits or (bs_n != bs_k and weight.stride(0) == 1)):
                weight_scale = weight_scale.T
                bs_n, bs_k = bs_k, bs_n
            elif not fits:
                raise ValueError(
                    f"Weight shape {weight.shape} and scales shape {weight_scale.shape} is not compatible with block size {bs_n, bs_k}"
                )

        # f8f8bf16_blockwise takes only 128x128x128 blocks, float32 scale grids and these shapes (fbgemm 1.4.0, H800).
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
    # None means out of memory, not known yet: the caller probes again later.
    device = _fbgemm_probe_device() if device is None else torch.device(device)
    M, N, K = 128, 128, 128
    try:
        with torch.cuda.device(device):
            xq = torch.ones(M, K, dtype = torch.float8_e4m3fn, device = device)
            block_scale = torch.ones(M // 128, K // 128, dtype = torch.float32, device = device)
    except out_of_memory_errors():
        return None
    except Exception:
        return False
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
    except out_of_memory_errors():
        has_fbgemm = None
    except Exception as e:
        error_str = str(e).lower()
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
    """The probe may run before set_device, so under torchrun fall back to LOCAL_RANK's card, not a blind GPU 0."""
    current = torch.cuda.current_device()
    if current != 0:
        return torch.device("cuda", current)
    try:
        local = int(os.environ.get("LOCAL_RANK", "0"))
    except ValueError:
        local = 0
    return torch.device("cuda", local if 0 <= local < torch.cuda.device_count() else 0)


def _fbgemm_block_installed():
    # FBGEMM before 1.4.0 corrupts some shapes whatever the input values.
    try:
        import fbgemm_gpu
        return Version(fbgemm_gpu.__version__) >= Version("1.4.0")
    except Exception:
        return False


if "UNSLOTH_HAS_FBGEMM" not in os.environ:
    os.environ["UNSLOTH_HAS_FBGEMM"] = "0"
_FBGEMM_BLOCK = []  # [probe result] once known


def fbgemm_block_fp8_available():
    """Probed on first need, not at import, where every torchrun rank would open a CUDA context on GPU 0."""
    if _FBGEMM_BLOCK:
        return _FBGEMM_BLOCK[0]
    if not _fbgemm_block_installed() or not torch.cuda.is_available():
        _FBGEMM_BLOCK.append(False)
        return False
    # On Blackwell, FBGEMM's SM90 CUTLASS kernel floods stdout with "Arch conditional MMA" before aborting.
    from unsloth.import_fixes import suppress_cuda_printf

    device = _fbgemm_probe_device()
    try:
        # The guard covers suppress_cuda_printf's synchronize too, else it syncs (and opens) the current card.
        with torch.cuda.device(device), suppress_cuda_printf():
            has_fbgemm = test_has_fbgemm(device)
    except out_of_memory_errors():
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
    """Bind fp8_block_quant_linear to this host's block GEMM; the loader calls it before the model is built."""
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
        FP8Linear.forward = FP8Linear._unsloth_own_forward = module_forward_patch(
            fp8_block_quant_linear, "weight_scale_inv", _fp8_per_row_linear
        )
    return fp8_block_quant_linear


def _fp8_block_quant_linear_unresolved(X, weight, weight_scale):
    # A compiled region cannot probe FBGEMM: it takes the torch route, and an eager call probes.
    if torch.compiler.is_compiling():
        return _pick_fp8_block_quant_linear(fp8_torch_block_quant_forward)(X, weight, weight_scale)
    return resolve_fp8_block_quant_linear()(X, weight, weight_scale)


fp8_block_quant_linear = _fp8_block_quant_linear_unresolved
if not _fbgemm_block_installed():
    _FBGEMM_BLOCK.append(False)
    fp8_block_quant_linear = _pick_fp8_block_quant_linear(fp8_torch_block_quant_forward)


# Not torch.compiled, for the same reason as fp8_torch_block_quant_forward.
def fp8_linear(
    X,
    weight,
    weight_scale,
    bias = None,
):
    # In a transposed view a square scale grid or non-square blocks are ambiguous, so dequantize the stored layout.
    transposed = _is_transposed_view(weight)
    # One-column block grid: dequantize with the resolved block size, since a view drops the tag.
    stored = weight.t() if transposed else weight
    one_column = _one_column_block_grid(stored, weight_scale)
    if one_column is not None:
        W = _blockwise_weight_dequant_any_shape(stored, weight_scale, one_column, X.dtype)
        out = torch.matmul(X, W if transposed else W.t())
        # Under autocast add the bias in the wider of out.dtype and X.dtype: either alone can overflow fp16.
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
    N, K = weight.shape
    if not X.is_cuda or N % 16 or K % 16 or _fp8_kernel_unsupported(weight, torch.float8_e4m3fn):
        return False
    backend = _fp8_rowwise_backend(X.device)
    if backend == "dequant" or X.shape[0] <= _fp8_dequant_max_rows(X.device, N * K):
        return False
    return backend != "tensorwise" or _fp8_tensorwise_wins(X.shape[0], N * K)


# RTX 5060 Ti, 1 to 8192 rows: one fused sum is never slower than two at or above these sizes.
_FP8_ADD_MIN_WIDTH = 2048
_FP8_ADD_MIN_WORK = 8_000_000_000


def _fp8_add_pays(X, N, K):
    if K < _FP8_ADD_MIN_WIDTH:
        return False
    if not torch.compiler.is_compiling():
        return X.shape[0] * N * K >= _FP8_ADD_MIN_WORK
    return not X.is_cuda or X.shape[0] > _fp8_dequant_max_rows(X.device, N * K)


def fp8_linear_add(X, weight, weight_scale, XA, Bt, s):
    """Sums in float32, rounds once: fp8_linear's rounded base drops any LoRA under half a step."""
    traced = torch.compiler.is_compiling()
    if traced:
        delta = torch.matmul(XA, Bt)
    else:
        delta = XA.new_empty((XA.shape[0], Bt.shape[1])).addmm_(XA, Bt, alpha = s, beta = 0)
        if X.shape[0] == 0:
            return delta
    return fp8_linear_onto(delta, X, weight, weight_scale, s if traced else 1)


def fp8_linear_onto(
    delta,
    X,
    weight,
    weight_scale,
    s = 1,
    product = torch.float32,
):
    """s * delta + X @ W.t() with per-row scales; a bf16 `product` keeps small deltas, added after its rounding."""
    traced = torch.compiler.is_compiling()
    if not weight.is_contiguous():
        weight, weight_scale = weight.contiguous(), weight_scale.contiguous()
    if not _fp8_row_add_kernel_ok(X, weight):
        W = weight_dequant(weight, weight_scale, X.dtype).t()
        out = torch.addmm(delta, X, W, beta = s)
        return out if out.dtype == X.dtype else out.to(X.dtype)
    one = _fp8_unit_scale(X.device)
    scale = weight_scale.float().view(1, -1)
    if not traced:
        from . import fp8_lora

        if product == torch.float32:
            return fp8_lora.fp8_lora_accum(X, weight, scale, delta, one, False, False)
        codes, x_scale = fp8_lora.quantize_rowwise(X, torch.float8_e4m3fn)
        base = torch._scaled_mm(
            codes,
            weight.t(),
            scale_a = one,
            scale_b = one,
            out_dtype = product,
            use_fast_accum = True,
        )
        return fp8_lora._fp8_accum_epilogue(base, x_scale, scale, delta)
    # As plain operations: Inductor fuses the scales, the LoRA and the rounding into one kernel.
    codes, x_scale = _quantize_fp8_per_row(X)
    base = torch._scaled_mm(
        codes,
        weight.t(),
        scale_a = one,
        scale_b = one,
        out_dtype = product,
        use_fast_accum = True,
    )
    # Not delta's dtype: the traced matmul follows an autocast.
    return (base * x_scale * scale + delta.float() * s).to(X.dtype)


_FP8_WEIGHT_DTYPES = tuple(
    getattr(torch, n)
    for n in ("float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz")
    if hasattr(torch, n)
)


def _is_per_row_scale(weight, weight_scale):
    """A (out_features, 1) scale is per-row; a block grid has as many rows as the weight only if out_features == 1."""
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
        # Kernels assume 128x128 without a block_size tag; tagging 128x128 would only cost a recompile.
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
        # The kernels are called without a bias, so a biased Linear (Qwen2-style q/k/v) adds it here.
        bias = self._parameters.get("bias")
        return out if bias is None else out + bias.to(out.dtype)

    return patched_forward


if FbgemmFp8Linear is not None:
    FbgemmFp8Linear.forward = module_forward_patch(fbgemm_fp8_linear, "weight_scale")


_FP8_BLOCK_ADD_MIN_ROWS = 768


def _fp8_block_lora_add(self, x):
    """Returns add(delta) = delta + this layer's output without bias, rounded once; None: the base output comes first."""
    weight, scale = self.weight, self.weight_scale_inv
    if (
        # Replaced on the class after the load: it must run. PEFT's LoRA forward sees one set on the layer.
        type(self).forward is not type(self)._unsloth_own_forward
        or weight.dtype is not torch.float8_e4m3fn
        or weight.requires_grad
        or weight.device != x.device
        or x.dtype is not torch.bfloat16
        or x.dim() != 2
        or _is_per_row_scale(weight, scale)
        # Layers that became narrow after __init__.
        or weight.shape[-1] < _FP8_ADD_MIN_WIDTH
        # RTX 5060 Ti: 1 x 512 took 1% longer without compile. No guard on the rows in compiled layers.
        or (not torch.compiler.is_compiling() and x.shape[0] < _FP8_BLOCK_ADD_MIN_ROWS)
        # Hopper multiplies blocks with cuBLASLt or FBGEMM, which cannot add onto a tensor.
        or (x.is_cuda and not _is_rocm_torch(torch) and _fp8_cublas_blockwise_device(x) is not None)
    ):
        return None
    block_size = getattr(self, "block_size", None)
    block_size = None if block_size is None else list(block_size)
    return lambda delta: FP8BlockQuantLinear.apply(x, weight, scale, block_size, delta)


def _narrow_layers_skip_lora_add(init):
    """RTX 5060 Ti: Qwen3-0.6B took 1% more time per step with the add, layers of 2048 inputs and wider none."""

    @functools.wraps(init)
    def __init__(self, *args, **kwargs):
        init(self, *args, **kwargs)
        # Decided once: asking costs time in every step. A width of 0 (models taken from vLLM) is filled in later.
        if 0 < self.in_features < _FP8_ADD_MIN_WIDTH:
            self._unsloth_lora_add = None

    return __init__


if FP8Linear is not None:
    FP8Linear._unsloth_lora_add = _fp8_block_lora_add
    FP8Linear.__init__ = _narrow_layers_skip_lora_add(FP8Linear.__init__)
    FP8Linear.forward = FP8Linear._unsloth_own_forward = module_forward_patch(
        fp8_block_quant_linear, "weight_scale_inv", _fp8_per_row_linear
    )
    if fp8_block_quant_linear is _fp8_block_quant_linear_unresolved:
        FP8Linear.forward._unsloth_fp8_unresolved = True

# The fused grouped matmul has no backward; gating on self.training keeps checkpoint forward and recompute equal.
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
        # weight_dequant would assume 128x128 blocks and mis-scale other block sizes.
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
            # Must give the forward's weight bits: dequant to x.dtype, then autocast to mm_dtype.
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
        # transformers 5.9 and 5.10.x only have the private loader, which raises on failure.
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

    def _fp8_grouped_eval_kernel_ok():
        try:
            loader = _fp8_grouped_eval_kernel_loader()
            if loader is None:
                return True
            from transformers.integrations.hub_kernels import is_kernels_available

            if not is_kernels_available():
                return False
            return bool(loader())
        except out_of_memory_errors():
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
            # Another caller may have settled it or still be backing off; a success is never overwritten.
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
        # The upstream eval path runs fp8e4nv kernels, so pre-sm89 or an install without `kernels` must dequantize.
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
