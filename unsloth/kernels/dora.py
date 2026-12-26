# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""DoRA's per-row weight norm without building the dense B @ A update.

PEFT's DoraLinearLayer.forward rebuilds the dense update at every call: torch.eye(d_in) pushed through lora_A and
lora_B, then W + s * (B @ A) and its row norm. That is several weight-sized passes and temporaries per DoRA module
per forward, twice per step under gradient checkpointing. The norm only needs rank-sized work
(arXiv 2603.22276, "Scaling DoRA: High-Rank Adaptation via Factored Norms and Fused Kernels"):

    ||W_i + s B_i A||^2 = ||W_i||^2 + 2 s (W A^T)_i . B_i + s^2 B_i (A A^T) B_i^T

so one d_out x d_in x r GEMM and one row reduction of W replace the dense update. PEFT detaches the norm (DoRA
paper section 4.3), so no gradient changes. The cross term is a float32 GEMM output and the rank-sized terms are
float64, so the norm is closer to an fp64 reference than PEFT's W + s * (B @ A) rounded to the weight dtype element
by element. The norm reads the 16-bit (or dequantized) base weight as stored, never a float32 copy of it. The rest
of the forward (magnitude / norm scale, bias, dropout path) is PEFT's own, line for line.

Anything this does not cover runs PEFT's original forward: float32 / float64 base weights, subclasses (embedding, conv),
PEFT's eval-time DoRA cache, DTensor / sharded weights, weights on another device (ephemeral offload), non-2D or
mismatched shapes. UNSLOTH_DORA_FACTORED_NORM=0 turns it off; UNSLOTH_DORA_TRITON=0 keeps the factored norm but
computes the CUDA cross term with cuBLAS instead of the Triton kernel.

On NVIDIA GPUs dora_norm.py sums the norm of a packed NF4 weight (up to rank 32) or a 16-bit weight (up to rank 16)
directly in one pass, and the factored norm is the fallback (UNSLOTH_DORA_ONE_PASS_NORM=0 always uses it).

The norm is cached per lora_A and recomputed only when the optimizer step count (fused optimizers skip _version),
version / storage of lora_A, lora_B, base weight or fp8 scales, scaling or dtype changes; .data writes bump no version.
"""

import functools
import os
import typing
import weakref

import torch
import torch.nn.functional as F

try:
    from ..rocm_build import is_rocm_torch
except ImportError:
    import importlib.util as _importlib_util

    _spec = _importlib_util.spec_from_file_location(
        "_unsloth_rocm_build",
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "rocm_build.py"),
    )
    _rocm_build = _importlib_util.module_from_spec(_spec)
    _spec.loader.exec_module(_rocm_build)
    is_rocm_torch = _rocm_build.is_rocm_torch

__all__ = [
    "STATS",
    "patch_peft_dora_factored_norm",
    "factored_dora_weight_norm",
    "invalidate_dora_norm_cache",
]

STATS = {
    "factored": 0,
    "fallback": 0,
    "norm": 0,
    "norm_cached": 0,
    "dequant_skipped": 0,
    "one_pass": 0,
}


def _count(key):
    # Eager only: a traced += on a module-level int guards on its value, so every call would recompile
    # (Unsloth's per-block compile then gives up and runs the block eagerly).
    if not torch.compiler.is_compiling():
        STATS[key] += 1


def _plain_2d(t):
    # DTensor and other wrapper subclasses keep PEFT's path; nn.Parameter is a plain tensor here.
    return (
        isinstance(t, torch.Tensor)
        and type(t) in (torch.Tensor, torch.nn.Parameter)
        and t.ndim == 2
    )


_HALF = (torch.float16, torch.bfloat16)
# aten::mm.dtype (16-bit inputs, float32 output) exists on CUDA in recent torch only.
_MM_OUT_DTYPE = hasattr(torch.ops.aten.mm, "dtype") and not is_rocm_torch(torch)
_CHUNK_BYTES = 64 * 1024 * 1024


# Largest rank whose float64 rank terms stay cheap on GPUs with 1/64-rate float64 (T4, L4, RTX): 4 r^2 (d_in + d_out)
# float64 FLOPs per call, 34 us on an L4 at r = 32 and d = 4096, but 2.2 ms at r = 256 (an RTX 3090 rank-256 DoRA step
# went from 95 to 261 ms).
_FP64_MAX_RANK_GPU = 32


def _rank_dtype(device, rank = 0):
    # Rank-sized terms in float64 on CPU, and on CUDA / ROCm up to _FP64_MAX_RANK_GPU: a float32 matmul may run as TF32
    # (only if the user enabled it) and round A / B to 10 bits. Other devices may have no float64 (MPS; Intel Arc XPUs
    # raise "Required aspect fp64"): float32. rank is a static weight shape, so the choice adds no runtime guard.
    if device.type == "cpu":
        return torch.float64
    if device.type == "cuda" and rank <= _FP64_MAX_RANK_GPU:
        return torch.float64
    return torch.float32


triton = None
if torch.version.cuda is not None and os.environ.get("UNSLOTH_DORA_TRITON", "1") != "0":
    try:
        import triton
        import triton.language as tl
        from triton.language.extra.cuda import libdevice
    except Exception:
        triton = None


if triton is not None:
    # SPLITS varies per projection shape; unspecialized, so shapes whose sizes share alignment share one variant.
    @triton.jit(do_not_specialize = ["SPLITS"])
    def _dora_cross_kernel(
        A,
        W,
        OUT,
        M,
        N,
        K,
        AM,
        AK,
        WN,
        WK,
        BM: tl.constexpr,  # adapter rows per dot-product tile
        BN: tl.constexpr,  # weight rows per dot-product tile
        BK: tl.constexpr,  # columns accumulated before each separately rounded add
        SPLITS,  # number of interleaved K partitions in the reduction
    ):
        m = (tl.program_id(0) * BM + tl.arange(0, BM)).to(tl.int64)
        n = (tl.program_id(1) * BN + tl.arange(0, BN)).to(tl.int64)
        k = (tl.program_id(2) * BK + tl.arange(0, BK)).to(tl.int64)
        acc = tl.full((BM, BN), 0, tl.float32)
        for _ in range(tl.cdiv(K, BK * SPLITS)):
            a = tl.load(
                A + m[:, None] * AM + k[None, :] * AK, (m[:, None] < M) & (k[None, :] < K), 0
            )
            w = tl.load(
                W + k[:, None] * WK + n[None, :] * WN, (k[:, None] < K) & (n[None, :] < N), 0
            )
            a_hi = a.to(w.dtype)
            part = tl.dot(a_hi, w)
            if a.dtype != w.dtype:
                a_lo = (a.to(tl.float32) - a_hi.to(tl.float32)).to(w.dtype)
                part = libdevice.add_rn(part, tl.dot(a_lo, w))
            # A plain += lets Triton fold the running sum back into the tensor-core accumulator.
            acc = libdevice.add_rn(acc, part)
            k += BK * SPLITS
        dest = OUT + (tl.program_id(2) * M + m[:, None]) * N + n[None, :]
        tl.store(dest, acc, (m[:, None] < M) & (n[None, :] < N))

    # M (token rows) only masks rows; the vectorized axis is N, so no M variant (== 1, % 16) is worth a compile.
    @triton.jit(do_not_specialize = ["M"])
    def _dora_scale_backward_kernel(
        DY,
        Z,
        C,
        DZ,
        PART,
        M,
        N,
        SDY,
        SZ,
        SDZ,
        BM: tl.constexpr,  # rows per program
        BN: tl.constexpr,  # columns per program
    ):
        # dZ = dY * c and this row block's sum of dY * Z per column (float32), one read of dY and Z.
        m = (tl.program_id(0) * BM + tl.arange(0, BM)).to(tl.int64)
        n = tl.program_id(1) * BN + tl.arange(0, BN)
        mask = (m[:, None] < M) & (n[None, :] < N)
        dy = tl.load(DY + m[:, None] * SDY + n[None, :], mask, 0).to(tl.float32)
        z = tl.load(Z + m[:, None] * SZ + n[None, :], mask, 0).to(tl.float32)
        c = tl.load(C + n, n < N, 0)
        tl.store(
            DZ + m[:, None] * SDZ + n[None, :], (dy * c[None, :]).to(DZ.dtype.element_ty), mask
        )
        tl.store(PART + tl.program_id(0) * N + n, tl.sum(dy * z, axis = 0), n < N)

    @triton.jit(do_not_specialize = ["M"])
    def _dora_scale_forward_kernel(
        Z,
        C,
        Y,
        M,
        N,
        SZ,
        SY,
        BM: tl.constexpr,  # rows per program
        BN: tl.constexpr,  # columns per program
    ):
        # Y = Z * c with the product in float32, rounded once.
        m = (tl.program_id(0) * BM + tl.arange(0, BM)).to(tl.int64)
        n = tl.program_id(1) * BN + tl.arange(0, BN)
        mask = (m[:, None] < M) & (n[None, :] < N)
        z = tl.load(Z + m[:, None] * SZ + n[None, :], mask, 0).to(tl.float32)
        c = tl.load(C + n, n < N, 0)
        tl.store(Y + m[:, None] * SY + n[None, :], (z * c[None, :]).to(Y.dtype.element_ty), mask)

    @triton.jit(do_not_specialize = ["M"])
    def _dora_glu_forward_kernel(
        EZ,
        GZ,
        CG,
        CU,
        H,
        M,
        N,
        BM: tl.constexpr,  # rows per program
        BN: tl.constexpr,  # columns per program
    ):
        # h = silu(ez * cg) * (gz * cu), all in float32, rounded once into H.
        m = (tl.program_id(0) * BM + tl.arange(0, BM)).to(tl.int64)
        n = tl.program_id(1) * BN + tl.arange(0, BN)
        mask = (m[:, None] < M) & (n[None, :] < N)
        idx = m[:, None] * N + n[None, :]
        e = tl.load(EZ + idx, mask, 0).to(tl.float32) * tl.load(CG + n, n < N, 0)[None, :]
        g = tl.load(GZ + idx, mask, 0).to(tl.float32) * tl.load(CU + n, n < N, 0)[None, :]
        tl.store(H + idx, (e * tl.sigmoid(e) * g).to(H.dtype.element_ty), mask)

    @triton.jit(do_not_specialize = ["M"])
    def _dora_glu_backward_kernel(
        DH,
        EZ,
        GZ,
        CG,
        CU,
        H,
        DEZ,
        DGZ,
        PART_G,
        PART_U,
        M,
        N,
        BM: tl.constexpr,  # rows per program
        BN: tl.constexpr,  # columns per program
    ):
        # From dh: h (for the down LoRA grads), dz of gate / up (scaled by c) and the per-column sums of
        # d(e) * ez and d(g) * gz that give the magnitude gradients. Outputs may alias DH / EZ / GZ.
        m = (tl.program_id(0) * BM + tl.arange(0, BM)).to(tl.int64)
        n = tl.program_id(1) * BN + tl.arange(0, BN)
        mask = (m[:, None] < M) & (n[None, :] < N)
        idx = m[:, None] * N + n[None, :]
        cg = tl.load(CG + n, n < N, 0)[None, :]
        cu = tl.load(CU + n, n < N, 0)[None, :]
        dh = tl.load(DH + idx, mask, 0).to(tl.float32)
        ez = tl.load(EZ + idx, mask, 0).to(tl.float32)
        gz = tl.load(GZ + idx, mask, 0).to(tl.float32)
        e = ez * cg
        g = gz * cu
        se = tl.sigmoid(e)
        f = e * se
        dg = dh * f
        de = dh * g * se * (1.0 + e * (1.0 - se))
        tl.store(H + idx, (f * g).to(H.dtype.element_ty), mask)
        tl.store(DEZ + idx, (de * cg).to(DEZ.dtype.element_ty), mask)
        tl.store(DGZ + idx, (dg * cu).to(DGZ.dtype.element_ty), mask)
        tl.store(PART_G + tl.program_id(0) * N + n, tl.sum(de * ez, axis = 0), n < N)
        tl.store(PART_U + tl.program_id(0) * N + n, tl.sum(dg * gz, axis = 0), n < N)


_KERNEL_OK = True


def _disable_kernel(error):
    global _KERNEL_OK
    _KERNEL_OK = False
    import warnings

    warnings.warn(f"Unsloth: DoRA Triton cross term failed ({error!r}); using cuBLAS from now on.")


def _cuda_cross_term(A, weight):
    m, k = A.shape
    n = weight.shape[0]
    if not (m and n and k):
        return A.new_zeros((m, n), dtype = torch.float32)
    bm, bn, bk = 16, 64, 32
    grid_m, grid_n = triton.cdiv(m, bm), triton.cdiv(n, bn)
    # Small ranks expose few output tiles. Split K only until there are enough blocks to run.
    splits = min(triton.cdiv(k, bk), triton.cdiv(128, grid_m * grid_n))
    out = A.new_empty((splits, m, n), dtype = torch.float32)
    with torch.cuda.device(A.device):
        _dora_cross_kernel[(grid_m, grid_n, splits)](
            A,
            weight,
            out,
            m,
            n,
            k,
            *A.stride(),
            *weight.stride(),
            bm,
            bn,
            bk,
            splits,
            enable_fp_fusion = True,
        )
    return out.sum(0) if splits > 1 else out[0]


def _cross_term_fp32(weight, lora_A_weight):
    """(W A^T)^T as (r, d_out) float32 with float32 accumulation, A at its stored precision.

    Split a float32 adapter into high and low parts so the 16-bit dot products retain its precision.
    """
    if (
        _KERNEL_OK
        and triton is not None
        and weight.device.type == "cuda"
        and torch.cuda.get_device_capability(weight.device)[0] >= 8
    ):
        if torch.compiler.is_compiling():
            return _cuda_cross_term(lora_A_weight, weight)
        try:
            return _cuda_cross_term(lora_A_weight, weight)
        except torch.OutOfMemoryError:
            raise
        except Exception as e:
            if type(e).__module__.startswith("torch._dynamo"):
                raise
            _disable_kernel(e)
    lowp = weight.dtype
    r = lora_A_weight.shape[0]
    split = lora_A_weight.dtype != lowp
    if split:
        # Round to lowp by masking the float32 bits: Inductor elides a lowp -> float32 cast pair, which zeroed A_lo.
        A_f = lora_A_weight.float()
        drop = 16 if lowp == torch.bfloat16 else 13
        hi = ((A_f.view(torch.int32) + (1 << (drop - 1))) & -(1 << drop)).view(torch.float32)
        A_2 = torch.cat((hi.to(lowp), (A_f - hi).to(lowp)))
    else:
        A_2 = lora_A_weight.to(lowp)
    if _MM_OUT_DTYPE and weight.is_cuda and not (lowp == torch.float16 and _fp16_accumulation()):
        WA = torch.mm(A_2, weight.t(), out_dtype = torch.float32)
    else:
        # 16-bit values are exact in float32 (and in TF32); upcast W in bounded row chunks.
        A_f = A_2.float()
        rows = max(1, _CHUNK_BYTES // (4 * weight.shape[1]))
        WA = torch.cat(
            [F.linear(A_f, weight[i : i + rows].float()) for i in range(0, weight.shape[0], rows)],
            dim = 1,
        )
    return WA[:r] + WA[r:] if split else WA


def _fp16_accumulation():
    # cuBLAS refuses float16 inputs with a float32 output under allow_fp16_accumulation (CUDABlas.cpp,
    # gemm_internal<at::Half, float>). Reading the flag is a graph break, so a trace takes it as a constant.
    return bool(getattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", False))


_assume_constant = getattr(torch.compiler, "assume_constant_result", None)
if _assume_constant is not None:
    _fp16_accumulation = _assume_constant(_fp16_accumulation)


@torch.no_grad()
def factored_dora_weight_norm(
    weight,
    lora_A_weight,
    lora_B_weight,
    scaling,
    dtype,
    base_norm = None,
):
    """Row norm of weight + scaling * lora_B_weight @ lora_A_weight, without forming the product.

    weight: (d_out, d_in), float16 / bfloat16. lora_A_weight: (r, d_in). lora_B_weight: (d_out, r).
    Returns (d_out,) in dtype. The squared norm is a difference of large terms when s B A nearly cancels W, so
    the cross term is kept in float32 (exact products, float32 accumulation), the rank-sized terms in float64,
    autocast is off, and the squared norm is floored at the float32 rounding level of its terms instead of 0.
    """
    with torch.autocast(device_type = weight.device.type, enabled = False):
        acc = _rank_dtype(weight.device, lora_A_weight.shape[0])
        A = lora_A_weight.to(acc)
        B = lora_B_weight.to(acc)
        WA = _cross_term_fp32(weight, lora_A_weight).to(acc)
        if base_norm is None:
            base_norm = torch.linalg.vector_norm(weight, ord = 2, dim = 1, dtype = torch.float32)
        # Out of place: base_norm may be a cached tensor.
        base = base_norm.to(acc).square()
        cross = (WA.t() * B).sum(1).mul_(2.0 * scaling)
        quad = ((B @ (A @ A.t())) * B).sum(1).mul_(scaling * scaling)
        norm_sq = base + cross + quad
        floor = (base + cross.abs() + quad).mul_(torch.finfo(torch.float32).eps)
        return torch.maximum(norm_sq, floor).sqrt_().to(dtype)


_OPTIMIZER_STEPS = 0


def _count_optimizer_step(optimizer, args, kwargs):
    global _OPTIMIZER_STEPS
    _OPTIMIZER_STEPS += 1


_NORM_CACHE = os.environ.get("UNSLOTH_DORA_NORM_CACHE", "1") != "0"
if _NORM_CACHE:
    try:
        from torch.optim.optimizer import register_optimizer_step_post_hook
        _count_optimizer_step._unsloth_step_observer = True
        register_optimizer_step_post_hook(_count_optimizer_step)
    except Exception:
        _NORM_CACHE = False

_PEEK_BEFORE_DEQUANT = os.environ.get("UNSLOTH_DORA_PEEK_NORM_CACHE", "1") != "0"
_BASE_NORM_CACHE = os.environ.get("UNSLOTH_DORA_BASE_NORM_CACHE", "1") != "0"

_NORM_ENTRIES = {}
_BASE_NORM_ENTRIES = {}
_NORM_EPOCH = 0


def _bump_norm_epoch():
    global _NORM_EPOCH
    _NORM_EPOCH += 1


def invalidate_dora_norm_cache():
    """Invalidate all cached DoRA weight norms after a write that skips the version counter (.data, other streams)."""
    # Every loaded copy of this file (the CPU backend loads its own) keeps its own cache.
    for bump in list(_NORM_EPOCH_BUMPS):
        bump()


# A scale-only reload leaves weight._version unchanged, so the scales must be part of the cache key.
_SCALE_NAMES = ("weight_scale_inv", "weight_scale", "weight_global_scale")


def _scale_tensors(base_layer):
    return [
        t
        for t in (getattr(base_layer, name, None) for name in _SCALE_NAMES)
        if isinstance(t, torch.Tensor)
    ]


def _version_key(t):
    return (t.untyped_storage().data_ptr(), t.data_ptr(), t._version)


# make_fx, export and FakeTensorMode use their own dispatch-mode slots; the stack length misses them.
_MODE_KEYS = getattr(torch._C, "_TorchDispatchModeKey", None)
_INFRA_MODES = tuple(_MODE_KEYS.__members__.values()) if _MODE_KEYS is not None else ()
try:
    from torch.utils._device import DeviceContext as _DeviceContext
except Exception:
    _DeviceContext = ()


def _uncacheable(device):
    if torch.jit.is_tracing() or device.type == "meta":
        return True
    if torch._C._len_torch_dispatch_stack() or any(
        torch._C._get_dispatch_mode(k) is not None for k in _INFRA_MODES
    ):
        return True
    if torch._C._is_torch_function_mode_enabled() and any(
        not isinstance(m, _DeviceContext)
        for m in torch.overrides._get_current_function_mode_stack()
    ):
        return True
    if torch._C._functorch.maybe_current_level() is not None:
        return True
    return device.type == "cuda" and torch.cuda.is_current_stream_capturing()


def _norm_cache_key(
    shape, wdtype, device, lora_A_weight, lora_B_weight, base_weight, scales, scaling, dtype
):
    if (
        lora_A_weight.is_inference()
        or lora_B_weight.is_inference()
        or base_weight.is_inference()
        or any(t.is_inference() for t in scales)
        or _uncacheable(device)
    ):
        return None
    try:
        return (
            _OPTIMIZER_STEPS,
            _NORM_EPOCH,
            _version_key(lora_A_weight),
            _version_key(lora_B_weight),
            _version_key(base_weight),
            tuple(_version_key(t) for t in scales),
            tuple(shape),
            wdtype,
            device,
            float(scaling),
            dtype,
            # Dequant output dtype is quant_state.dtype, which can change in place with no version bump.
            getattr(getattr(base_weight, "quant_state", None), "dtype", None),
        )
    except RuntimeError:  # storage-less wrappers (DTensor, torchao's Float8Tensor)
        return None


_WDTYPE_SLOT = 7


def _cache_lookup(key, lora_A_weight, lora_B_weight, base_weight, scales):
    entry = _NORM_ENTRIES.get(id(lora_A_weight))
    if entry is not None and key[_WDTYPE_SLOT] is None:
        wdtype = entry[0][_WDTYPE_SLOT]
        key = (
            key[:_WDTYPE_SLOT]
            + (wdtype if wdtype in _HALF else object(),)
            + key[_WDTYPE_SLOT + 1 :]
        )
    if (
        entry is not None
        and entry[0] == key
        and entry[1]() is lora_A_weight
        and entry[2]() is lora_B_weight
        and entry[3]() is base_weight
        and len(entry[4]) == len(scales)
        and all(ref() is t for ref, t in zip(entry[4], scales))
        # A norm cached under inference_mode cannot be saved for backward outside it.
        and (torch.is_inference_mode_enabled() or not entry[5].is_inference())
    ):
        return entry
    return None


def _peek_cached_norm(
    shape, wdtype, device, lora_A_weight, lora_B_weight, base_layer, scaling, dtype
):
    """Cached norm without the weight; wdtype None matches any half dtype. None on a miss."""
    if not _NORM_CACHE or not _PEEK_BEFORE_DEQUANT or torch.compiler.is_compiling():
        return None
    base_weight = getattr(base_layer, "weight", None)
    if not isinstance(base_weight, torch.Tensor):
        return None
    scales = _scale_tensors(base_layer)
    try:
        key = _norm_cache_key(
            shape, wdtype, device, lora_A_weight, lora_B_weight, base_weight, scales, scaling, dtype
        )
    except RuntimeError:  # storage-less wrappers (DTensor): dequantize instead
        return None
    if key is None:
        return None
    entry = _cache_lookup(key, lora_A_weight, lora_B_weight, base_weight, scales)
    if entry is None:
        return None
    STATS["norm_cached"] += 1
    STATS["dequant_skipped"] += 1
    return entry[5]


def _cached_base_norm(weight, base_weight, scales):
    # Row norm of a frozen base, kept across optimizer steps; a trainable base can change without a version bump.
    if base_weight.requires_grad:
        _BASE_NORM_ENTRIES.pop(id(base_weight), None)
        return None
    if (
        not _BASE_NORM_CACHE
        or base_weight.is_inference()
        or any(t.is_inference() for t in scales)
        or _uncacheable(weight.device)
    ):
        return None
    try:
        key = (
            _NORM_EPOCH,
            _version_key(base_weight),
            tuple(_version_key(t) for t in scales),
            tuple(weight.shape),
            weight.dtype,
            weight.device,
            getattr(getattr(base_weight, "quant_state", None), "dtype", None),
        )
    except RuntimeError:
        return None
    bw_id = id(base_weight)
    entry = _BASE_NORM_ENTRIES.get(bw_id)
    if (
        entry is not None
        and entry[0] == key
        and entry[1]() is base_weight
        and len(entry[2]) == len(scales)
        and all(ref() is t for ref, t in zip(entry[2], scales))
        and (torch.is_inference_mode_enabled() or not entry[3].is_inference())
    ):
        return entry[3]
    base_norm = torch.linalg.vector_norm(weight, ord = 2, dim = 1, dtype = torch.float32)
    if entry is None or entry[1]() is not base_weight:
        weakref.finalize(base_weight, _BASE_NORM_ENTRIES.pop, bw_id, None)
    _BASE_NORM_ENTRIES[bw_id] = (
        key,
        weakref.ref(base_weight),
        tuple(weakref.ref(t) for t in scales),
        base_norm,
    )
    return base_norm


def _nf4_parts(quant_state):
    """(tensors, [blocksize, blocksize2]) of an NF4 quant state: what a custom op can take."""
    _, _, _, blocksize, code, code2, absmax2, offset, blocksize2 = _NF4[1]._unpack_quant_state(
        quant_state
    )
    tensors = [quant_state.absmax, code]
    if code2 is not None:
        tensors += [offset, absmax2, code2]
    return tensors, [int(blocksize), int(blocksize2)]


@torch.no_grad()
def _unpack_nf4(base_weight, shape, tensors, sizes, dtype):
    O, U = _NF4 or _nf4_helpers()
    QuantState = U.bnb_functional.QuantState
    absmax, code, *nested = tensors
    offset, state2 = None, None
    if nested:
        offset = nested[0]
        state2 = QuantState(nested[1], code = nested[2], blocksize = sizes[1], dtype = torch.float32)
    state = QuantState(
        absmax, torch.Size(shape), code, sizes[0], "nf4", dtype, offset = offset, state2 = state2
    )
    return U.fast_dequantize(O._float_packed_as_uint8(base_weight), state)


_ONE_PASS_NORM = os.environ.get("UNSLOTH_DORA_ONE_PASS_NORM", "1") != "0"
_ROW_NORM = None  # dora_norm.dora_row_norm, imported at the first use; False where it cannot run


def _one_pass_norm(weight, lora_A_weight, lora_B_weight, base_weight, scaling, dtype, packed):
    """The norm in one pass over the packed or 16-bit weight, None where the kernel does not apply."""
    global _ROW_NORM
    device = base_weight.device if weight is None else weight.device
    if not _ONE_PASS_NORM or triton is None or device.type != "cuda" or _ROW_NORM is False:
        return None
    if _ROW_NORM is None:
        try:
            from .dora_norm import dora_row_norm
        except Exception:  # loaded as a standalone file (tests)
            _ROW_NORM = False
            return None
        _ROW_NORM = dora_row_norm
    nf4 = None
    if weight is None:
        (absmax, code, *nested), sizes, wdtype = packed
        nf4 = (absmax, code, *(nested or (None, None, None)), *sizes, wdtype)
        weight = base_weight
    try:
        norm = _ROW_NORM(weight, lora_A_weight, lora_B_weight, scaling, dtype, nf4)
    except torch.OutOfMemoryError:
        raise
    except Exception as e:
        _ROW_NORM = False
        import warnings

        warnings.warn(
            f"Unsloth: DoRA one pass norm failed ({e!r}); using the factored norm from now on."
        )
        return None
    if norm is not None:
        STATS["one_pass"] += 1
    return norm


def _cached_norm(
    weight,
    lora_A_weight,
    lora_B_weight,
    base_weight,
    scales,
    scaling,
    dtype,
    packed = None,
):
    # packed = (quantization tensors, sizes, dtype) of an NF4 base: weight is None and unpacked here on a miss only.
    # Entries are replaced, never written in place, so a saved graph stays valid.
    if packed is None:
        shape, wdtype = weight.shape, weight.dtype
    else:
        shape, wdtype = (lora_B_weight.shape[0], lora_A_weight.shape[1]), packed[2]
    key = _norm_cache_key(
        shape,
        wdtype,
        base_weight.device if weight is None else weight.device,
        lora_A_weight,
        lora_B_weight,
        base_weight,
        scales,
        scaling,
        dtype,
    )
    if key is None:
        STATS["norm"] += 1
        if weight is None:
            weight = _unpack_nf4(base_weight, shape, *packed)
        return factored_dora_weight_norm(weight, lora_A_weight, lora_B_weight, scaling, dtype)
    a_id = id(lora_A_weight)
    entry = _NORM_ENTRIES.get(a_id)
    hit = _cache_lookup(key, lora_A_weight, lora_B_weight, base_weight, scales)
    if hit is not None:
        STATS["norm_cached"] += 1
        return hit[5]
    STATS["norm"] += 1
    norm = _one_pass_norm(weight, lora_A_weight, lora_B_weight, base_weight, scaling, dtype, packed)
    if norm is None:
        if weight is None:
            weight = _unpack_nf4(base_weight, shape, *packed)
        base_norm = _cached_base_norm(weight, base_weight, scales)
        norm = factored_dora_weight_norm(
            weight, lora_A_weight, lora_B_weight, scaling, dtype, base_norm = base_norm
        )
    if entry is None or entry[1]() is not lora_A_weight:
        weakref.finalize(lora_A_weight, _NORM_ENTRIES.pop, a_id, None)
    _NORM_ENTRIES[a_id] = (
        key,
        weakref.ref(lora_A_weight),
        weakref.ref(lora_B_weight),
        weakref.ref(base_weight),
        tuple(weakref.ref(t) for t in scales),
        norm,
    )
    return norm


# The custom op runs _cached_norm of the most recently loaded copy of this file (tests reload it).
_OPS = torch.ops.unsloth.__dict__ if hasattr(torch, "ops") else {}
_NORM_EPOCH_BUMPS = _OPS.setdefault("_dora_norm_epoch_bumps", weakref.WeakSet())
_NORM_EPOCH_BUMPS.add(_bump_norm_epoch)
if _NORM_CACHE or "_dora_norm_impl" not in _OPS:
    # A cache-off copy has no optimizer step hook: never rebind a caching copy's impl to it.
    _OPS["_dora_norm_impl"] = _cached_norm
_HAS_NORM_OP = bool(_OPS.get("_dora_norm_ready", False))
# A CUDA graph replay would skip the Python check and keep returning the norm of the captured step, so the op is
# tagged cudagraph_unsafe (cudagraph trees partition around it or run that graph without one). Older torch has no
# such tag: a traced forward then recomputes the norm in the graph as before, and only eager calls are cached.
if (
    not _HAS_NORM_OP
    and hasattr(torch.library, "custom_op")
    and hasattr(torch.Tag, "cudagraph_unsafe")
):
    try:

        @torch.library.custom_op(
            "unsloth::dora_cached_weight_norm",
            mutates_args = (),
            tags = (torch.Tag.cudagraph_unsafe,),
        )
        def _dora_norm_op(
            weight: typing.Optional[torch.Tensor],
            lora_A_weight: torch.Tensor,
            lora_B_weight: torch.Tensor,
            base_weight: torch.Tensor,
            scales: typing.List[torch.Tensor],
            scaling: float,
            dtype: torch.dtype,
            nf4: typing.List[torch.Tensor],
            nf4_sizes: typing.List[int],
            nf4_dtype: torch.dtype,
        ) -> torch.Tensor:
            args = (weight, lora_A_weight, lora_B_weight, base_weight, scales, scaling, dtype)
            if weight is None:
                args += ((nf4, nf4_sizes, nf4_dtype),)
            norm = torch.ops.unsloth.__dict__["_dora_norm_impl"](*args)
            return norm.clone()  # op outputs must be fresh tensors

        @_dora_norm_op.register_fake
        def _(
            weight,
            lora_A_weight,
            lora_B_weight,
            base_weight,
            scales,
            scaling,
            dtype,
            nf4,
            nf4_sizes,
            nf4_dtype,
        ):
            return lora_B_weight.new_empty((lora_B_weight.shape[0],), dtype = dtype)

        _OPS["_dora_norm_ready"] = True
        _HAS_NORM_OP = True
    except Exception:
        _HAS_NORM_OP = False


def _dora_weight_norm(weight, lora_A_weight, lora_B_weight, base_layer, scaling, dtype):
    base_weight = getattr(base_layer, "weight", None)
    if not isinstance(base_weight, torch.Tensor):
        base_weight = weight  # keyed on the (possibly dequantized) weight itself
    if not torch.compiler.is_compiling():
        if not _NORM_CACHE:
            _count("norm")
            return factored_dora_weight_norm(weight, lora_A_weight, lora_B_weight, scaling, dtype)
        return _cached_norm(
            weight,
            lora_A_weight,
            lora_B_weight,
            base_weight,
            _scale_tensors(base_layer),
            scaling,
            dtype,
        )
    # torchao's FP8 weight refuses ops it does not know: its norm is computed in the graph.
    if _NORM_CACHE and _HAS_NORM_OP and not hasattr(type(base_weight), "__tensor_flatten__"):
        with torch.no_grad():
            return torch.ops.unsloth.dora_cached_weight_norm(
                weight,
                lora_A_weight,
                lora_B_weight,
                base_weight,
                _scale_tensors(base_layer),
                float(scaling),
                dtype,
                [],
                [],
                dtype,
            )
    return factored_dora_weight_norm(weight, lora_A_weight, lora_B_weight, scaling, dtype)


def _traced_nf4_norm(base_layer, x, lora_A_weight, lora_B_weight, scaling, dtype):
    """Norm over an NF4 base in a traced forward, None where it does not apply.

    The op gets the packed weight and unpacks it itself when the cached norm is stale (once per optimizer step). A
    weight unpacked in the graph would be unpacked at every forward, and it cuts a CUDA graph into pieces around the
    op. In passes without gradients Inductor then let the results of a piece overwrite each other: a NaN loss.
    """
    if not (_NORM_CACHE and _HAS_NORM_OP):
        return None
    nf4 = _traced_nf4(base_layer, x)
    if nf4 is None or nf4[0].shape[0] == 1:
        return None
    quant_state = nf4[1]
    shape = quant_state.shape
    if (
        quant_state.dtype not in _HALF
        or shape[0] != lora_B_weight.shape[0]
        or shape[1] != lora_A_weight.shape[1]
        # The norm reads a weight cast to x's 16-bit dtype: only equal dtypes need no cast.
        or (dtype in _HALF and dtype is not quant_state.dtype)
    ):
        return None
    tensors, sizes = _nf4_parts(quant_state)
    with torch.no_grad():
        return torch.ops.unsloth.dora_cached_weight_norm(
            None,
            lora_A_weight,
            lora_B_weight,
            base_layer.weight,
            [],
            float(scaling),
            dtype,
            tensors,
            sizes,
            quant_state.dtype,
        )


def _dora_combine(
    magnitude, weight_norm, x, lora_A, lora_B, scaling, base_layer, base_result, weight
):
    mag_norm_scale = (magnitude / weight_norm).view(1, -1)

    lora_result = lora_B(lora_A(x))

    bias = None
    if base_result is not None:
        bias = base_layer.bias
        if bias is not None:
            base_result = base_result - bias
    else:
        base_result = F.linear(x, weight.to(x.dtype))
    base_result = _pad_mm_copy(base_result)
    lora_result = _pad_mm_copy(lora_result)

    return (mag_norm_scale - 1) * base_result + mag_norm_scale * lora_result * scaling


# PEFT's dequantize_module_weight graph-breaks under Dynamo, so NF4 uses fast_dequantize.
_TRACED_DEQUANT = os.environ.get("UNSLOTH_DORA_TRACED_DEQUANT", "1") != "0"
_NF4 = None  # set by patch_peft_dora_factored_norm so tracing never imports


def _nf4_helpers():
    try:
        from . import bnb_override, utils
    except Exception:  # loaded as a standalone file (tests)
        return None
    return bnb_override, utils


def _traced_base_weight(base_layer, x):
    if not _TRACED_DEQUANT or not torch.compiler.is_compiling():
        return None
    weight = getattr(base_layer, "weight", None)
    if (
        type(weight) in (torch.Tensor, torch.nn.Parameter)
        and weight.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and not hasattr(base_layer, "W_q")
    ):
        # Exact types (HQQ's W_q, torchao/bnb subclasses are out); float only (packed int4/fp8 are plain Parameters).
        return weight
    nf4 = _traced_nf4(base_layer, x)
    return None if nf4 is None else _NF4[1].fast_dequantize(*nf4)


def _traced_nf4(base_layer, x):
    """(packed bytes, quant state) of an NF4 base whose kernels a traced forward can run, else None."""
    if not _TRACED_DEQUANT or not torch.compiler.is_compiling():
        return None
    weight = getattr(base_layer, "weight", None)
    quant_state = getattr(weight, "quant_state", None)
    if quant_state is None or type(quant_state) is list:
        return None
    if _NF4 is None:
        return None
    O = _NF4[0]
    if not O._TRACE or (quant_state.dtype is torch.bfloat16 and not O._TRACE_BF16):
        return None
    if weight.dtype is not torch.uint8:
        weight = O._float_packed_as_uint8(weight)
    if not O._eligible(base_layer, x, weight, quant_state):
        return None
    return weight, quant_state


def _pad_mm_slices(base_result):
    """True when Inductor's pad_mm would pad this output's columns (16-bit: multiples of 8, float32: of 4)."""
    if not isinstance(base_result, torch.Tensor) or base_result.dim() == 0:
        return False
    align = 4 if base_result.dtype == torch.float32 else 8
    return int(base_result.shape[-1]) % align != 0


# Dynamic-shape compiled backward asserts the stride of saved pad_mm-padded slices; copy them via an opaque op.
_HAS_BASE_COPY_OP = bool(_OPS.get("_dora_base_copy_ready", False))
if not _HAS_BASE_COPY_OP and hasattr(torch.library, "custom_op"):
    try:

        @torch.library.custom_op("unsloth::dora_contiguous_base", mutates_args = ())
        def _dora_base_copy_op(base_result: torch.Tensor) -> torch.Tensor:
            return base_result.clone(memory_format = torch.contiguous_format)

        @_dora_base_copy_op.register_fake
        def _(base_result):
            return torch.empty_like(base_result, memory_format = torch.contiguous_format)

        def _dora_base_copy_backward(ctx, grad):
            return grad

        _dora_base_copy_op.register_autograd(_dora_base_copy_backward)
        _OPS["_dora_base_copy_ready"] = True
        _HAS_BASE_COPY_OP = True
    except Exception:
        _HAS_BASE_COPY_OP = False


_COPY_ON_CPU = False


def _torch_minor():
    try:
        return tuple(int(v) for v in torch.__version__.split("+")[0].split(".")[:2])
    except Exception:
        return (0, 0)


# torch 2.15+ compiles saved slices with symbolic strides (CUDA tests pass there with pad_mm forced), so no copies.
_PAD_MM_SLICE_BUG = _torch_minor() < (2, 15)


def _pad_mm_device(t):
    if not _PAD_MM_SLICE_BUG:
        return False
    device = t.device.type
    # pad_mm pads CUDA (ROCm included) and XPU matmuls only.
    return device == "cuda" or device == "xpu" or _COPY_ON_CPU


def _graph_break_is_fatal_now():
    # fullgraph=True / error_on_graph_break on the tracing root; unknown (no tracer API) counts as fatal.
    try:
        from torch._dynamo.symbolic_convert import InstructionTranslator
        tx = InstructionTranslator.current_tx()
    except Exception:
        return True
    if tx is None:
        return True
    return bool(getattr(tx, "one_graph", True)) or bool(getattr(tx, "error_on_graph_break", False))


# Evaluated at trace time (Dynamo cannot trace the tracer lookup); fullgraph is fixed per compile call.
_graph_break_is_fatal = (
    torch.compiler.assume_constant_result(_graph_break_is_fatal_now)
    if hasattr(torch.compiler, "assume_constant_result")
    else _graph_break_is_fatal_now
)


def _pad_mm_copy(t):
    """Under compile, a contiguous copy of a matmul output whose columns pad_mm may pad (it is saved for backward)."""
    if (
        _HAS_BASE_COPY_OP
        and torch.compiler.is_compiling()
        and _pad_mm_slices(t)
        and _pad_mm_device(t)
    ):
        return torch.ops.unsloth.dora_contiguous_base(t)
    return t


def patch_peft_dora_factored_norm():
    if os.environ.get("UNSLOTH_DORA_FACTORED_NORM", "1") == "0":
        return False
    global _NF4
    if _NF4 is None and _TRACED_DEQUANT:
        _NF4 = _nf4_helpers()
    try:
        from peft.tuners.lora import dora as peft_dora
    except Exception:
        return False
    cls = getattr(peft_dora, "DoraLinearLayer", None)
    forward = getattr(cls, "forward", None)
    if forward is None:
        return False
    if getattr(forward, "_unsloth_factored_norm", False):
        return True

    @functools.wraps(forward)
    def dora_forward(
        self,
        x,
        *,
        lora_A,
        lora_B,
        scaling,
        base_layer,
        base_result = None,
        **kwargs,
    ):
        # Misaligned layers go eager without the copy op or in PEFT's fallback; fullgraph=True keeps them traced.
        misaligned = (
            base_result is not None
            and torch.compiler.is_compiling()
            and _pad_mm_slices(base_result)
            and _pad_mm_device(base_result)
            and not _graph_break_is_fatal()
        )
        if misaligned and not _HAS_BASE_COPY_OP:
            return _eager_dora_forward(
                self,
                x,
                lora_A = lora_A,
                lora_B = lora_B,
                scaling = scaling,
                base_layer = base_layer,
                base_result = base_result,
                **kwargs,
            )
        lora_A_weight = getattr(lora_A, "weight", None)
        lora_B_weight = getattr(lora_B, "weight", None)
        weight = nf4_norm = None
        if (
            type(self) is cls
            and not (getattr(peft_dora, "ENABLE_DORA_CACHING", False) and not self.training)
            and _plain_2d(lora_A_weight)
            and _plain_2d(lora_B_weight)
            and lora_A_weight.device == x.device
            and lora_B_weight.device == x.device
        ):
            # Without base_result, _dora_combine reads the weight, which the peek skips.
            if base_result is not None:
                cached_norm = _peek_cached_norm(
                    (lora_B_weight.shape[0], lora_A_weight.shape[1]),
                    x.dtype if x.dtype in _HALF else None,
                    x.device,
                    lora_A_weight,
                    lora_B_weight,
                    base_layer,
                    scaling,
                    x.dtype,
                )
                if cached_norm is not None:
                    _count("factored")
                    return _dora_combine(
                        self.weight,
                        cached_norm,
                        x,
                        lora_A,
                        lora_B,
                        scaling,
                        base_layer,
                        base_result,
                        None,
                    )
            if not self.fan_in_fan_out:
                nf4_norm = _traced_nf4_norm(
                    base_layer, x, lora_A_weight, lora_B_weight, scaling, x.dtype
                )
                if nf4_norm is not None and base_result is not None:
                    return _dora_combine(
                        self.weight,
                        nf4_norm,
                        x,
                        lora_A,
                        lora_B,
                        scaling,
                        base_layer,
                        base_result,
                        None,
                    )
            weight = _traced_base_weight(base_layer, x)
            if weight is None:
                weight = peft_dora.dequantize_module_weight(base_layer)
            # 16-bit (or dequantized to 16-bit) base weights only: a float32 base keeps PEFT's float32 dense sum.
            if _plain_2d(weight) and weight.dtype in _HALF:
                weight = peft_dora.transpose(weight, self.fan_in_fan_out)
                if x.dtype in _HALF:
                    weight = weight.to(x.dtype)
                if weight.device != x.device or weight.shape != (
                    lora_B_weight.shape[0],
                    lora_A_weight.shape[1],
                ):
                    weight = None
            else:
                weight = None
        if weight is None:
            if misaligned:
                return _eager_dora_forward(
                    self,
                    x,
                    lora_A = lora_A,
                    lora_B = lora_B,
                    scaling = scaling,
                    base_layer = base_layer,
                    base_result = base_result,
                    **kwargs,
                )
            _count("fallback")
            return forward(
                self,
                x,
                lora_A = lora_A,
                lora_B = lora_B,
                scaling = scaling,
                base_layer = base_layer,
                base_result = base_result,
                **kwargs,
            )
        _count("factored")
        magnitude = self.weight
        weight_norm = nf4_norm
        if weight_norm is None:
            weight_norm = _dora_weight_norm(
                weight,
                lora_A_weight,
                lora_B_weight,
                base_layer,
                scaling,
                x.dtype,
            )
        return _dora_combine(
            magnitude, weight_norm, x, lora_A, lora_B, scaling, base_layer, base_result, weight
        )

    _eager_dora_forward = torch.compiler.disable(dora_forward)

    dora_forward._unsloth_factored_norm = True
    dora_forward._unsloth_original = forward
    cls.forward = dora_forward
    return True


_SCALE_KERNEL_OK = True


def _scale_kernel_failed(what, e):
    global _SCALE_KERNEL_OK
    _SCALE_KERNEL_OK = False
    import warnings

    warnings.warn(f"Unsloth: DoRA Triton {what} failed ({e!r}); using PyTorch from now on.")


def dora_scale_backward(
    dY,
    Z,
    c,
    out = None,
):
    """Backward of Y = Z * c (c per column, float32): returns (dY * c, sum over rows of dY * Z in float32).

    dY and Z are 2D (rows, N). out may alias dY or Z (each element is read before it is written)."""
    M, N = Z.shape
    if (
        _SCALE_KERNEL_OK
        and triton is not None
        and Z.is_cuda
        and not torch.compiler.is_compiling()
        and dY.stride(-1) == 1
        and Z.stride(-1) == 1
        and (out is None or out.stride(-1) == 1)
        and M > 0
        and N > 0
    ):
        if out is None:
            out = torch.empty(Z.shape, dtype = Z.dtype, device = Z.device)
        bm, bn = 64, 128
        grid = (triton.cdiv(M, bm), triton.cdiv(N, bn))
        part = torch.empty((grid[0], N), dtype = torch.float32, device = Z.device)
        try:
            with torch.cuda.device(Z.device):
                _dora_scale_backward_kernel[grid](
                    dY,
                    Z,
                    c.contiguous(),
                    out,
                    part,
                    M,
                    N,
                    dY.stride(0),
                    Z.stride(0),
                    out.stride(0),
                    bm,
                    bn,
                    enable_fp_fusion = True,
                )
            return out, part.sum(0)
        except torch.OutOfMemoryError:
            raise
        except Exception as e:
            _scale_kernel_failed("scale backward", e)
    acc = c.dtype
    dY_acc = dY.to(acc)
    dm = (dY_acc * Z.to(acc)).sum(0)
    dZ = (dY_acc * c).to(Z.dtype)
    if out is not None:
        out.copy_(dZ)
        dZ = out
    return dZ, dm


def dora_scale_forward(
    Z,
    c,
    out_dtype = None,
):
    """Z * c (c per column, float32), the product in float32, returned in out_dtype (default Z's dtype)."""
    out_dtype = Z.dtype if out_dtype is None else out_dtype
    shape = Z.shape
    N = shape[-1]
    if (
        _SCALE_KERNEL_OK
        and triton is not None
        and Z.is_cuda
        and not torch.compiler.is_compiling()
        and Z.is_contiguous()
        and Z.numel() > 0
    ):
        Z2 = Z.view(-1, N)
        M = Z2.shape[0]
        Y = torch.empty(Z2.shape, dtype = out_dtype, device = Z.device)
        bm, bn = 64, 128
        try:
            with torch.cuda.device(Z.device):
                _dora_scale_forward_kernel[(triton.cdiv(M, bm), triton.cdiv(N, bn))](
                    Z2,
                    c.contiguous(),
                    Y,
                    M,
                    N,
                    Z2.stride(0),
                    Y.stride(0),
                    bm,
                    bn,
                    enable_fp_fusion = True,
                )
            return Y.view(shape)
        except torch.OutOfMemoryError:
            raise
        except Exception as e:
            _scale_kernel_failed("scale forward", e)
    return (Z.to(c.dtype) * c).to(out_dtype)


def _glu_ok(*tensors):
    return (
        _SCALE_KERNEL_OK
        and triton is not None
        and tensors[0].is_cuda
        and not torch.compiler.is_compiling()
        and all(t.is_contiguous() for t in tensors)
        and tensors[0].numel() > 0
    )


def dora_glu_forward(ez, gz, cg, cu):
    """silu(ez * cg) * (gz * cu) in float32, rounded once to ez's dtype (PEFT's float32 DoRA gate / up)."""
    N = ez.shape[-1]
    if _glu_ok(ez, gz):
        h = torch.empty_like(ez)
        M = ez.numel() // N
        bm, bn = 32, 128
        try:
            with torch.cuda.device(ez.device):
                _dora_glu_forward_kernel[(triton.cdiv(M, bm), triton.cdiv(N, bn))](
                    ez, gz, cg.contiguous(), cu.contiguous(), h, M, N, bm, bn, enable_fp_fusion = True
                )
            return h
        except torch.OutOfMemoryError:
            raise
        except Exception as e:
            _scale_kernel_failed("GLU forward", e)
    e = ez.to(cg.dtype) * cg
    return (F.silu(e) * (gz.to(cu.dtype) * cu)).to(ez.dtype)


def dora_glu_backward(
    dh,
    ez,
    gz,
    cg,
    cu,
    inplace = True,
):
    """(h, dz_up, dz_gate, sum(d_e * ez), sum(d_g * gz)) for dora_glu_forward; 2D inputs. inplace writes h into dh,
    dz_gate into ez and dz_up into gz."""
    M, N = ez.shape
    if _glu_ok(dh, ez, gz):
        h, dez, dgz = (
            (dh, ez, gz)
            if inplace
            else (torch.empty_like(ez), torch.empty_like(ez), torch.empty_like(gz))
        )
        bm, bn = 32, 128
        grid = (triton.cdiv(M, bm), triton.cdiv(N, bn))
        part_g = torch.empty((grid[0], N), dtype = torch.float32, device = ez.device)
        part_u = torch.empty_like(part_g)
        try:
            with torch.cuda.device(ez.device):
                _dora_glu_backward_kernel[grid](
                    dh,
                    ez,
                    gz,
                    cg.contiguous(),
                    cu.contiguous(),
                    h,
                    dez,
                    dgz,
                    part_g,
                    part_u,
                    M,
                    N,
                    bm,
                    bn,
                    enable_fp_fusion = True,
                )
            return h, dgz, dez, part_g.sum(0), part_u.sum(0)
        except torch.OutOfMemoryError:
            raise
        except Exception as e:
            # A launch error is raised before the kernel writes, so the inputs are intact.
            _scale_kernel_failed("GLU backward", e)
    acc = cg.dtype
    dh_ = dh.to(acc)
    ez_, gz_ = ez.to(acc), gz.to(acc)
    e, g = ez_ * cg, gz_ * cu
    se = torch.sigmoid(e)
    f = e * se
    dg = dh_ * f
    de = dh_ * g * se * (1.0 + e * (1.0 - se))
    return (
        (f * g).to(ez.dtype),
        (dg * cu).to(gz.dtype),
        (de * cg).to(ez.dtype),
        (de * ez_).sum(0),
        (dg * gz_).sum(0),
    )
