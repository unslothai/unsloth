# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Weight-only int8 decode linear on int8_lora's rotated codes: X @ W^T = ((X @ H) @ Q^T) * s / sqrt(128)."""

import functools
import os

import torch

from ..fake_tensors import cpp_is_fake, dispatch_modes_active as _dispatch_depth
from ..rocm_build import is_rocm_torch

try:
    import triton
    import triton.language as tl
    if getattr(triton, "__name__", None) != "triton":
        triton = None
except Exception:
    triton = None

__all__ = [
    "enabled",
    "int8_decode_linear",
    "decode_linear_for_state",
    "STATS",
]

GROUP = 128
MAX_ROWS = 64
STATS = {"calls": 0, "rejected": 0}
_INT32 = 2**31


def enabled() -> bool:
    return os.environ.get("UNSLOTH_INT8_ROLLOUT_DECODE", "0") == "1"


# Devices where the kernel does not compile. A shape's shared-memory overflow is recorded in _PLANS instead.
_UNSUPPORTED = set()


@functools.lru_cache(maxsize = 16)
def _capability_ok(index) -> bool:
    try:
        return not is_rocm_torch(torch) and torch.cuda.get_device_capability(index) >= (8, 0)
    except Exception:
        return False


def device_supported(device) -> bool:
    """Tuned and tested on sm_80+ CUDA; sm_75 needs more shared memory than it has (T4: 112 KB vs 64 KB)."""
    if triton is None or device.type != "cuda":
        return False
    index = device.index if device.index is not None else torch.cuda.current_device()
    return index not in _UNSUPPORTED and _capability_ok(index)


def _launch_errors():
    # Written-out imports: each class may be missing on some Triton release, so each is tried on its own.
    errors = []
    try:
        from triton.runtime.errors import OutOfResources
        errors.append(OutOfResources)
    except Exception:
        pass
    try:
        from triton.compiler.errors import CompilationError
        errors.append(CompilationError)
    except Exception:
        pass
    return tuple(errors)


_LAUNCH_ERRORS = _launch_errors() if triton is not None else ()
_OUT_OF_RESOURCES = tuple(e for e in _LAUNCH_ERRORS if e.__name__ == "OutOfResources")


if triton is not None:

    @triton.jit(do_not_specialize = ["M"])
    def _int8_decode_kernel(
        X,
        H,
        Q,
        S,
        A,
        B,
        Y,
        P,
        M,
        N,
        K,
        R,
        stride_xm,
        stride_qn,
        stride_ar,
        stride_bn,
        stride_ym,
        stride_yn,
        k_per_split,
        scale,
        inv_norm,
        HAS_LORA: tl.constexpr,  # 1: add the rank-R LoRA delta (A, B) to the output
        SPLIT_K: tl.constexpr,  # K splits; > 1 writes fp32 partials for the reduce kernel
        BLOCK_M: tl.constexpr,  # decode rows M padded to a power of two, >= 16 (3 values up to MAX_ROWS)
        BLOCK_N: tl.constexpr,  # output features per program
        BLOCK_R: tl.constexpr,  # LoRA rank padded to a power of two, >= 16
        GROUP_K: tl.constexpr,  # K per scale group (GROUP = 128), the Hadamard block size
    ):
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        rm = tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rg = tl.arange(0, GROUP_K)
        m_mask = rm < M
        n_mask = rn < N
        # 64 bit row offsets: (N - 1) * stride_qn passes 2**31 on wide projections.
        q_rows = Q + rn.to(tl.int64)[None, :] * stride_qn
        h = tl.load(H + rg[:, None] * GROUP_K + rg[None, :])
        rr = tl.arange(0, BLOCK_R)
        r_mask = rr < R
        k_start = pid_k * k_per_split
        k_end = tl.minimum(k_start + k_per_split, K)
        if SPLIT_K == 1:
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype = tl.float32)
            xa = tl.zeros((BLOCK_M, BLOCK_R), dtype = tl.float32)
            for k0 in range(k_start, k_end, GROUP_K):
                rk = k0 + rg
                x = tl.load(
                    X + rm[:, None] * stride_xm + rk[None, :], mask = m_mask[:, None], other = 0.0
                )
                q = tl.load(q_rows + rk[:, None], mask = n_mask[None, :], other = 0)
                xr = tl.dot(x, h, out_dtype = tl.float32)
                acc = tl.dot(xr, q.to(tl.float32), acc)
                if HAS_LORA:
                    a = tl.load(
                        A + rr[None, :] * stride_ar + rk[:, None], mask = r_mask[None, :], other = 0.0
                    )
                    xa = tl.dot(x, a, xa)
            s = tl.load(S + rn, mask = n_mask, other = 0.0)
            out = acc * (s * inv_norm)[None, :]
            if HAS_LORA:
                b = tl.load(
                    B + rn[None, :] * stride_bn + rr[:, None],
                    mask = n_mask[None, :] & r_mask[:, None],
                    other = 0.0,
                )
                out += scale * tl.dot(xa, b.to(tl.float32), input_precision = "ieee")
            tl.store(
                Y + rm[:, None] * stride_ym + rn[None, :] * stride_yn,
                out.to(Y.dtype.element_ty),
                mask = m_mask[:, None] & n_mask[None, :],
            )
        else:
            # The extra program past the last N tile computes X @ A^T once for all N tiles; they run base only.
            lora_program = False
            if HAS_LORA:
                lora_program = pid_n * BLOCK_N >= N
            if lora_program:
                xa = tl.zeros((BLOCK_M, BLOCK_R), dtype = tl.float32)
                for k0 in range(k_start, k_end, GROUP_K):
                    rk = k0 + rg
                    x = tl.load(
                        X + rm[:, None] * stride_xm + rk[None, :], mask = m_mask[:, None], other = 0.0
                    )
                    a = tl.load(
                        A + rr[None, :] * stride_ar + rk[:, None], mask = r_mask[None, :], other = 0.0
                    )
                    xa = tl.dot(x, a, xa)
                tl.store(
                    P
                    + SPLIT_K * (BLOCK_M * N)
                    + pid_k * (BLOCK_M * BLOCK_R)
                    + rm[:, None] * BLOCK_R
                    + rr[None, :],
                    xa,
                )
            else:
                acc = tl.zeros((BLOCK_M, BLOCK_N), dtype = tl.float32)
                for k0 in range(k_start, k_end, GROUP_K):
                    rk = k0 + rg
                    x = tl.load(
                        X + rm[:, None] * stride_xm + rk[None, :], mask = m_mask[:, None], other = 0.0
                    )
                    q = tl.load(q_rows + rk[:, None], mask = n_mask[None, :], other = 0)
                    xr = tl.dot(x, h, out_dtype = tl.float32)
                    acc = tl.dot(xr, q.to(tl.float32), acc)
                tl.store(
                    P + pid_k * (BLOCK_M * N) + rm[:, None] * N + rn[None, :],
                    acc,
                    mask = n_mask[None, :] & (rm[:, None] < BLOCK_M),
                )

    @triton.jit(do_not_specialize = ["M"])
    def _int8_decode_reduce_kernel(
        P,
        S,
        B,
        Y,
        M,
        N,
        R,
        stride_bn,
        stride_ym,
        stride_yn,
        scale,
        inv_norm,
        HAS_LORA: tl.constexpr,  # 1: add the rank-R LoRA delta (A, B) to the output
        SPLIT_K: tl.constexpr,  # K splits; > 1 writes fp32 partials for the reduce kernel
        BLOCK_M: tl.constexpr,  # decode rows M padded to a power of two, >= 16 (3 values up to MAX_ROWS)
        BLOCK_N: tl.constexpr,  # output features per program
        BLOCK_R: tl.constexpr,  # LoRA rank padded to a power of two, >= 16
    ):
        pid_n = tl.program_id(0)
        rm = tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = rn < N
        offs = rm[:, None] * N + rn[None, :]
        mask = (rm[:, None] < BLOCK_M) & n_mask[None, :]
        acc = tl.load(P + offs, mask = mask, other = 0.0)
        for s in tl.static_range(1, SPLIT_K):
            acc += tl.load(P + s * (BLOCK_M * N) + offs, mask = mask, other = 0.0)
        sc = tl.load(S + rn, mask = n_mask, other = 0.0)
        acc = acc * (sc * inv_norm)[None, :]
        if HAS_LORA:
            rr = tl.arange(0, BLOCK_R)
            xa_ptr = P + SPLIT_K * (BLOCK_M * N) + rm[:, None] * BLOCK_R + rr[None, :]
            xa = tl.load(xa_ptr)
            for s in tl.static_range(1, SPLIT_K):
                xa += tl.load(xa_ptr + s * (BLOCK_M * BLOCK_R))
            b = tl.load(
                B + rn[None, :] * stride_bn + rr[:, None],
                mask = n_mask[None, :] & (rr[:, None] < R),
                other = 0.0,
            )
            acc += scale * tl.dot(xa, b.to(tl.float32), input_precision = "ieee")
        tl.store(
            Y + rm[:, None] * stride_ym + rn[None, :] * stride_yn,
            acc.to(Y.dtype.element_ty),
            mask = (rm[:, None] < M) & n_mask[None, :],
        )


_H = {}
# X is on CUDA here, so CUDA is initialized; skip current_device()'s lazy-init check.
_current_device = getattr(torch._C, "_cuda_getDevice", None) or torch.cuda.current_device
_CONFIG_ENV = os.environ.get("UNSLOTH_INT8_DECODE_CONFIG", "")


def _hadamard(device, dtype):
    key = (device, dtype)
    h = _H.get(key)
    if h is None:
        m = torch.ones((1, 1), dtype = torch.float32)
        while m.shape[0] < GROUP:
            m = torch.cat([torch.cat([m, m], 1), torch.cat([m, -m], 1)], 0)
        h = _H[key] = m.to(device = device, dtype = dtype).contiguous()
    return h


@functools.lru_cache(maxsize = 256)
def _pick_config(N, K, device_index):
    """(BLOCK_N, num_warps, SPLIT_K, num_stages)."""
    if _CONFIG_ENV:
        try:
            v = tuple(int(x) for x in _CONFIG_ENV.split(","))
            if len(v) == 4:
                return v
        except Exception:
            pass
    sms = 58
    try:
        sms = torch.cuda.get_device_properties(device_index).multi_processor_count
    except Exception:
        pass
    bn = 64
    tiles = -(-N // bn)
    split = 1
    groups = K // GROUP
    # Enough programs to fill every SM about twice over, each keeping at least 4 input blocks.
    while tiles * split < 2 * sms and groups // (split * 2) >= 4:
        split *= 2
    return bn, 4, split, 3


def pick_config(
    N,
    K,
    device = None,
):
    index = (
        device.index
        if device is not None and device.index is not None
        else torch.cuda.current_device()
    )
    return _pick_config(N, K, index)


def int8_decode_linear(
    X,
    Q,
    S,
    A = None,
    B = None,
    scale = 1.0,
    out = None,
    config = None,
):
    """X [M, K] (16 bit, M <= MAX_ROWS) @ W^T (+ scale * (X @ A^T) @ B^T) -> [M, N]; W from the rotated codes Q, S."""
    M, K = X.shape
    N = Q.shape[0]
    device = X.device
    if out is None:
        out = torch.empty((M, N), dtype = X.dtype, device = device)
    has_lora = A is not None
    R = A.shape[0] if has_lora else 0
    block_r = max(16, 1 << (R - 1).bit_length()) if has_lora else 16
    block_m = max(16, 1 << (M - 1).bit_length())
    index = device.index
    current = _current_device()
    if index is None:
        index = current
    key = (N, K, index, block_m, block_r, has_lora, config)
    plan = _PLANS.get(key)
    if plan is None:
        plan = _PLANS[key] = config or _pick_config(N, K, index)
    elif plan is _NO_FIT:
        raise NoTileFits(key)
    bn, warps, sk, stages = plan
    if not has_lora:
        A = B = X
        scale = 0.0
    groups = K // GROUP
    k_per_split = -(-groups // sk) * GROUP
    sk = -(-K // k_per_split)
    partials = (
        torch.empty(
            sk * block_m * (N + (block_r if has_lora else 0)), dtype = torch.float32, device = device
        )
        if sk > 1
        else out
    )
    h = _hadamard(device, X.dtype)
    inv_norm = 1.0 / (GROUP**0.5)
    try:
        # Triton launches on the current device; a layer on another GPU (device_map) switches to its own.
        if index != current:
            with torch.cuda.device(index):
                _launch(X, h, Q, S, A, B, out, partials, M, N, K, R, k_per_split, scale, inv_norm,
                        has_lora, sk, block_m, bn, block_r, warps, stages)  # fmt: skip
        else:
            _launch(X, h, Q, S, A, B, out, partials, M, N, K, R, k_per_split, scale, inv_norm,
                    has_lora, sk, block_m, bn, block_r, warps, stages)  # fmt: skip
    except _OUT_OF_RESOURCES:
        # Raised at kernel load, before anything has run.
        _PLANS[key] = _NO_FIT
        raise NoTileFits(key) from None
    STATS["calls"] += 1
    return out


_PLANS = {}
_NO_FIT = "no_fit"


class NoTileFits(RuntimeError):
    """This shape's tile needs more shared memory than the device has: the caller keeps its other path."""


def _launch(X, h, Q, S, A, B, out, partials, M, N, K, R, k_per_split, scale, inv_norm,
            has_lora, sk, block_m, bn, block_r, warps, stages):  # fmt: skip
    _int8_decode_kernel[(triton.cdiv(N, bn) + (1 if has_lora and sk > 1 else 0), sk)](
        X,
        h,
        Q,
        S,
        A,
        B,
        out,
        partials,
        M,
        N,
        K,
        R,
        X.stride(0),
        Q.stride(0),
        A.stride(0),
        B.stride(0),
        out.stride(0),
        out.stride(1),
        k_per_split,
        float(scale),
        inv_norm,
        HAS_LORA = has_lora,
        SPLIT_K = sk,
        BLOCK_M = block_m,
        BLOCK_N = bn,
        BLOCK_R = block_r,
        GROUP_K = GROUP,
        num_warps = warps,
        num_stages = stages,
        enable_fp_fusion = True,
    )
    if sk > 1:
        _int8_decode_reduce_kernel[(triton.cdiv(N, bn),)](
            partials,
            S,
            B,
            out,
            M,
            N,
            R,
            B.stride(0),
            out.stride(0),
            out.stride(1),
            float(scale),
            inv_norm,
            HAS_LORA = has_lora,
            SPLIT_K = sk,
            BLOCK_M = block_m,
            BLOCK_N = bn,
            BLOCK_R = block_r,
            num_warps = 4,
            enable_fp_fusion = True,
        )


def _plain(t):
    return (
        type(t) is torch.Tensor
        and t.layout == torch.strided
        and not t.is_neg()
        and not (cpp_is_fake is not None and cpp_is_fake(t))
    )


_functorch_active = getattr(torch._C, "_are_functorch_transforms_active", lambda: False)
_function_mode_on = getattr(torch._C, "_is_torch_function_mode_enabled", lambda: False)
_jit_state = getattr(torch._C, "_get_tracing_state", lambda: None)
_forward_ad = torch.autograd.forward_ad


def _tracing():
    """Function/dispatch modes, torch.func, forward AD or JIT trace never see the raw-pointer write."""
    return bool(
        _function_mode_on()
        or _dispatch_depth()
        or _functorch_active()
        or _jit_state() is not None
        or _forward_ad._current_level >= 0
    )


def state_supported(state) -> bool:
    wq = getattr(state, "wq", None)
    if triton is None or wq is None or not wq.is_cuda or wq.dim() != 2:
        return False
    N, K = wq.shape
    return (
        wq.stride(1) == 1
        and K % GROUP == 0
        and (N + 128) * MAX_ROWS * 64 < _INT32
        and device_supported(wq.device)
    )


def decode_linear_for_state(state, X, A, B, scale, out):
    if triton is None or X.dim() != 3 or X.shape[1] != 1 or not _plain(X):
        return None
    bsz, _, K = X.shape
    wq, ws = state.wq, state.ws
    device = X.device
    if (
        wq is None
        or not (1 <= bsz <= MAX_ROWS)
        or X.dtype not in (torch.bfloat16, torch.float16)
        or device.type != "cuda"
        or wq.device != device
        or not device_supported(device)
        or wq.shape[1] != K
        or K % GROUP
        or wq.stride(1) != 1
        or (
            ws is not None
            and (
                not isinstance(ws, torch.Tensor)
                or ws.dim() != 1
                or ws.shape[0] != wq.shape[0]
                or not ws.is_contiguous()
                or ws.device != device
                or ws.dtype not in (torch.float32, torch.float16, torch.bfloat16)
            )
        )
    ):
        STATS["rejected"] += 1
        return None
    if torch.is_grad_enabled() and X.requires_grad:
        STATS["rejected"] += 1
        return None
    # _tracing() inlined: this runs per projection per token, so C-level reads only.
    if (
        _function_mode_on()
        or _dispatch_depth()
        or _functorch_active()
        or _jit_state() is not None
        or _forward_ad._current_level >= 0
    ):
        STATS["rejected"] += 1
        return None
    N = wq.shape[0]
    if (N + 128) * MAX_ROWS * 64 >= _INT32:
        STATS["rejected"] += 1
        return None
    X2 = X.view(bsz, K) if X.is_contiguous() else X.reshape(bsz, K).contiguous()
    if A is not None:
        # Scale 0 drops the adapters like BLAS does (0 * a NaN or fp16 overflow in X @ A is NaN); same base as no adapter.
        if scale == 0:
            A = B = None
        elif A.stride(1) != 1 or B.stride(1) != 1 or A.dtype != X.dtype or B.dtype != X.dtype:
            A, B = A.to(X.dtype).contiguous(), B.to(X.dtype).contiguous()
    o2 = None
    if out is not None:
        o2 = out.view(bsz, N) if out.is_contiguous() else None
    try:
        result = int8_decode_linear(X2, wq, ws, A, B, scale, o2)
    except NoTileFits:
        STATS["rejected"] += 1
        return None
    except _LAUNCH_ERRORS:
        # The kernel does not build here: every later call on this GPU keeps the existing int8 path.
        _UNSUPPORTED.add(
            X.device.index if X.device.index is not None else torch.cuda.current_device()
        )
        STATS["rejected"] += 1
        return None
    if out is not None and o2 is None:
        out.view(-1, N).copy_(result) if out.is_contiguous() else out.copy_(result.view(bsz, 1, N))
        return out
    return result.view(bsz, 1, N) if out is None else out
