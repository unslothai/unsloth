# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

# Streams W once and sums base and LoRA in fp32, so the result is rounded to W's dtype once.

import os
import re

import torch

try:
    from ..fake_tensors import cpp_is_fake, dispatch_modes_active as _dispatch_depth
    from ..rocm_build import is_rocm_torch
except ImportError:
    import importlib.util as _importlib_util

    def _load_sibling(name):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        spec = _importlib_util.spec_from_file_location(
            "_unsloth_" + name, os.path.join(root, name + ".py")
        )
        module = _importlib_util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    is_rocm_torch = _load_sibling("rocm_build").is_rocm_torch
    _fake_tensors = _load_sibling("fake_tensors")
    cpp_is_fake = _fake_tensors.cpp_is_fake
    _dispatch_depth = _fake_tensors.dispatch_modes_active

__all__ = [
    "skinny_linear",
    "skinny_linear_supported",
    "skinny_decode_linear",
    "pick_config",
    "routed",
    "STATS",
]

MAX_ROWS = 16
STATS = {"calls": 0}
_SUPPORTED = {}
_RDNA4 = {}
_ENV = os.environ.get("UNSLOTH_ROCM_SKINNY_LINEAR", "1")
_CONFIG_ENV = os.environ.get("UNSLOTH_ROCM_SKINNY_LINEAR_CONFIG", "")
_CUDA_ENV = os.environ.get("UNSLOTH_CUDA_SKINNY_LINEAR", "1")
_HIP = is_rocm_torch(torch)
triton = None
if (_ENV != "0") if _HIP else (_CUDA_ENV != "0" and torch.version.cuda is not None):
    try:
        import triton
        import triton.language as tl

        # Without Triton, `import unsloth` binds unsloth_zoo's triton_stub here, which cannot launch.
        if getattr(triton, "__name__", None) != "triton":
            triton = None
    except Exception:
        triton = None

if triton is not None:
    # M is not specialized: Triton would otherwise compile extra variants for M == 1 and M % 16 == 0.
    @triton.jit(do_not_specialize = ["M"])
    def _skinny_linear_kernel(
        X,
        W,
        A,
        B,
        Y,
        P,
        M,
        N,
        K,
        R,
        stride_xm,
        stride_xk,
        stride_wn,
        stride_wk,
        stride_ar,
        stride_ak,
        stride_bn,
        stride_br,
        stride_ym,
        stride_yn,
        k_per_split,
        scale,
        HAS_LORA: tl.constexpr,  # add scale * (X @ A^T) @ B^T
        SPLIT_K: tl.constexpr,  # K splits; > 1 writes fp32 partials for the reduce kernel
        LORA_IN_REDUCE: tl.constexpr,  # split K: store X @ A^T partials, the reduce kernel adds the LoRA term
        BLOCK_M: tl.constexpr,  # all decode rows (MAX_ROWS) in one tile
        BLOCK_N: tl.constexpr,  # output columns per program
        BLOCK_K: tl.constexpr,  # reduction step
        BLOCK_R: tl.constexpr,  # LoRA rank padded to a power of 2 (>= 16)
    ):
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        rm = tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        m_mask = rm < M
        n_mask = rn < N
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype = tl.float32)
        rr = tl.arange(0, BLOCK_R)
        r_mask = rr < R
        xa = tl.zeros((BLOCK_M, BLOCK_R), dtype = tl.float32)
        k_start = pid_k * k_per_split
        for k0 in range(k_start, k_start + k_per_split, BLOCK_K):
            rk = k0 + tl.arange(0, BLOCK_K)
            k_mask = rk < K
            x = tl.load(
                X + rm[:, None] * stride_xm + rk[None, :] * stride_xk,
                mask = m_mask[:, None] & k_mask[None, :],
                other = 0.0,
            )
            w = tl.load(
                W + rn[None, :] * stride_wn + rk[:, None] * stride_wk,
                mask = n_mask[None, :] & k_mask[:, None],
                other = 0.0,
            )
            acc = tl.dot(x, w, acc)
            if HAS_LORA:
                a = tl.load(
                    A + rr[None, :] * stride_ar + rk[:, None] * stride_ak,
                    mask = r_mask[None, :] & k_mask[:, None],
                    other = 0.0,
                )
                xa = tl.dot(x, a, xa)
        if LORA_IN_REDUCE:
            # Every N tile computes the same X @ A^T slice, so only the first stores it, after the base partials.
            tl.store(
                P
                + SPLIT_K * (BLOCK_M * N)
                + pid_k * (BLOCK_M * BLOCK_R)
                + rm[:, None] * BLOCK_R
                + rr[None, :],
                xa,
                mask = (rm[:, None] + pid_n * BLOCK_M < BLOCK_M) & (rr[None, :] < BLOCK_R),
            )
        elif HAS_LORA:
            b = tl.load(
                B + rn[None, :] * stride_bn + rr[:, None] * stride_br,
                mask = n_mask[None, :] & r_mask[:, None],
                other = 0.0,
            ).to(tl.float32)
            acc += scale * tl.dot(xa, b, input_precision = "ieee")
        if SPLIT_K == 1:
            tl.store(
                Y + rm[:, None] * stride_ym + rn[None, :] * stride_yn,
                acc.to(Y.dtype.element_ty),
                mask = m_mask[:, None] & n_mask[None, :],
            )
        else:
            tl.store(
                P + pid_k * (BLOCK_M * N) + rm[:, None] * N + rn[None, :],
                acc,
                mask = n_mask[None, :] & (rm[:, None] < BLOCK_M),
            )

    @triton.jit(do_not_specialize = ["M"])
    def _splitk_reduce_kernel(
        P,
        B,
        Y,
        M,
        N,
        R,
        stride_bn,
        stride_br,
        stride_ym,
        stride_yn,
        scale,
        LORA_IN_REDUCE: tl.constexpr,  # add scale * (sum of the X @ A^T partials) @ B^T once, in fp32
        SPLIT_K: tl.constexpr,  # partial slices to sum
        BLOCK_M: tl.constexpr,  # rows per partial slice (MAX_ROWS)
        BLOCK_N: tl.constexpr,  # output columns per program
        BLOCK_R: tl.constexpr,  # LoRA rank padded as in the main kernel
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
        if LORA_IN_REDUCE:
            # Sum base partials first: large ones that cancel would round away a small LoRA term.
            rr = tl.arange(0, BLOCK_R)
            xa_ptr = P + SPLIT_K * (BLOCK_M * N) + rm[:, None] * BLOCK_R + rr[None, :]
            xa = tl.load(xa_ptr)
            for s in tl.static_range(1, SPLIT_K):
                xa += tl.load(xa_ptr + s * (BLOCK_M * BLOCK_R))
            b = tl.load(
                B + rn[None, :] * stride_bn + rr[:, None] * stride_br,
                mask = n_mask[None, :] & (rr[:, None] < R),
                other = 0.0,
            ).to(tl.float32)
            acc += scale * tl.dot(xa, b, input_precision = "ieee")
        tl.store(
            Y + rm[:, None] * stride_ym + rn[None, :] * stride_yn,
            acc.to(Y.dtype.element_ty),
            mask = (rm[:, None] < M) & n_mask[None, :],
        )


def _pow2(value, low, high):
    return low <= value <= high and value & (value - 1) == 0


def _parse_config(text):
    """BLOCK_N,BLOCK_K,num_warps,SPLIT_K[,num_stages]; anything the kernel cannot launch is ignored."""
    try:
        values = tuple(int(x) for x in text.split(","))
    except Exception:
        return None
    if len(values) not in (4, 5):
        return None
    block_n, block_k, warps, split = values[:4]
    if not (_pow2(block_n, 16, 256) and _pow2(block_k, 16, 256) and _pow2(warps, 1, 16)):
        return None
    if not 1 <= split <= 64 or (len(values) == 5 and not 1 <= values[4] <= 8):
        return None
    return values


# ROCm tuning only: the CUDA schedule ignores the forced config.
_FORCED = _parse_config(_CONFIG_ENV) if _HIP and _CONFIG_ENV else None


def _rdna4(device):
    if device.type != "cuda":
        return False
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _RDNA4:
        _RDNA4[index] = torch.cuda.get_device_properties(index).gcnArchName.startswith("gfx120")
    return _RDNA4[index]


def pick_config(
    N,
    K,
    rdna4 = False,
):
    """(BLOCK_N, BLOCK_K, num_warps, SPLIT_K, num_stages), tuned on gfx1151 and RDNA 4."""
    if _FORCED is not None:
        return _FORCED
    if not _HIP:
        # Tuned on L4 with weights streamed from DRAM.
        return 64, 128, 4, 2, 2
    split = max(1, min(8, round(K / 256)))
    tiles = -(-N // 64)
    while split > 1 and tiles * split > 512:
        split //= 2
    if rdna4 and N * K > 2**22:
        split = 1 if N >= 8192 else min(split, 4)
    elif not rdna4 and N * K >= 2**22:
        return 16, 256, 2, 2 if K > N else 1, 2
    return 64, 64, 2, split, 2


def routed(
    N,
    K,
    rdna4 = False,
):
    """Shapes the kernel takes: all on ROCm; on NVIDIA, cuBLAS keeps weights from 48M elements on."""
    if not _HIP:
        return N * K < 48 * 2**20
    return True


# On L4, one row gains little for small weights and is slower for 8B ones, so cuBLAS keeps it.
CUDA_MIN_ROWS = 2


# Archs with a measured decode win; others need UNSLOTH_ROCM_SKINNY_LINEAR=all.
_ARCHS = ("gfx1151", "gfx1200", "gfx1201")
_ALL_ARCHS = ("gfx103", "gfx11", "gfx120")


def _triton_version():
    m = re.match(
        r"(\d+)\.(\d+)(?:\.(\d+))?",
        getattr(triton, "__version__", "") if triton is not None else "",
    )
    return (int(m.group(1)), int(m.group(2)), int(m.group(3) or 0)) if m else (0, 0, 0)


def _blackwell_triton_floor(cc):
    """Oldest Triton building tl.dot for sm_10x+: < 3.3 aborts the process, 3.3.0 fails sm_110 / sm_12x."""
    return (3, 3) if cc[0] == 10 else (3, 3, 1)


# Compute capabilities with a measured decode win (L4, A100); other sm80+ need =all.
_CUDA_ARCHS = ((8, 9), (8, 0))


def skinny_linear_supported(device):
    if triton is None or device.type != "cuda":
        return False
    index = device.index if device.index is not None else torch.cuda.current_device()
    ok = _SUPPORTED.get(index)
    if ok is None and not _HIP:
        try:
            cc = tuple(torch.cuda.get_device_capability(index))
        except Exception:
            cc = (0, 0)
        ok = _SUPPORTED[index] = cc in _CUDA_ARCHS or (
            _CUDA_ENV == "all"
            and cc[0] >= 8
            and (cc[0] < 10 or _triton_version() >= _blackwell_triton_floor(cc))
        )
    if ok is None:
        try:
            arch = torch.cuda.get_device_properties(index).gcnArchName.split(":")[0]
        except Exception:
            arch = ""
        ok = _SUPPORTED[index] = arch in _ARCHS or (_ENV == "all" and arch.startswith(_ALL_ARCHS))
    return ok


def skinny_linear(
    X,
    W,
    A = None,
    B = None,
    scale = 1.0,
    out = None,
    config = None,
):
    """X @ W.T + scale * (X @ A.T) @ B.T through raw pointers: plain dense tensors on one device only."""
    if triton is None:
        raise RuntimeError(
            "skinny_linear needs Triton (missing, or disabled by the backend's kill switch)"
        )
    M, K = X.shape
    N = W.shape[0]
    if not (1 <= M <= MAX_ROWS) or K < 1 or N < 1 or W.shape[1] != K:
        raise ValueError(
            f"skinny_linear: X {tuple(X.shape)} @ W {tuple(W.shape)}.T needs 1 <= M <= 16"
        )
    if A is not None and (
        B is None or A.shape[1] != K or B.shape[0] != N or B.shape[1] != A.shape[0]
    ):
        raise ValueError("skinny_linear: A must be [R, K] and B [N, R]")
    if out is not None and tuple(out.shape) != (M, N):
        raise ValueError(f"skinny_linear: out must be [{M}, {N}]")
    if A is not None and out is not None and out.numel() and B.numel():
        # The reduce launch reads B while it writes out: an out sharing B's bytes reads a copy.
        b_start, o_start = B.data_ptr(), out.data_ptr()
        b_end = (
            b_start
            + ((N - 1) * B.stride(0) + (B.shape[1] - 1) * B.stride(1) + 1) * B.element_size()
        )
        o_end = (
            o_start + ((M - 1) * out.stride(0) + (N - 1) * out.stride(1) + 1) * out.element_size()
        )
        if b_start < o_end and o_start < b_end:
            B = B.clone()
    return _launch(X, W, A, B, scale, out, config)


def _launch(
    X,
    W,
    A,
    B,
    scale,
    out,
    config = None,
):
    M, K = X.shape
    N = W.shape[0]
    if out is None:
        out = torch.empty((M, N), dtype = X.dtype, device = X.device)
    config = config or pick_config(N, K, _HIP and _rdna4(X.device))
    bn, bk, nw, sk = config[:4]
    stages = config[4] if len(config) > 4 else 2
    has_lora = A is not None
    R = A.shape[0] if has_lora else 0
    block_r = max(16, triton.next_power_of_2(R)) if has_lora else 16
    if not has_lora:
        A = B = W
    # Every split covers whole BLOCK_K steps; the last split's tail is masked.
    k_per_split = triton.cdiv(triton.cdiv(K, sk), bk) * bk
    sk = triton.cdiv(K, k_per_split)
    # On gfx1151, adding the LoRA term in the reduce kernel is slower below padded rank 64.
    lora_in_reduce = has_lora and sk > 1 and (not _HIP or block_r >= 64)
    partials = (
        torch.empty(
            sk * MAX_ROWS * (N + (block_r if lora_in_reduce else 0)),
            dtype = torch.float32,
            device = X.device,
        )
        if sk > 1
        else out
    )
    grid = (triton.cdiv(N, bn), sk)
    _skinny_linear_kernel[grid](
        X,
        W,
        A,
        B,
        out,
        partials,
        M,
        N,
        K,
        R,
        X.stride(0),
        X.stride(1),
        W.stride(0),
        W.stride(1),
        A.stride(0),
        A.stride(1),
        B.stride(0),
        B.stride(1),
        out.stride(0),
        out.stride(1),
        k_per_split,
        float(scale),
        HAS_LORA = has_lora,
        SPLIT_K = sk,
        LORA_IN_REDUCE = lora_in_reduce,
        BLOCK_M = MAX_ROWS,
        BLOCK_N = bn,
        BLOCK_K = bk,
        BLOCK_R = block_r,
        num_warps = nw,
        num_stages = stages,
        enable_fp_fusion = True,
    )
    if sk > 1:
        # The LoRA dot in the reduce needs more programs, so each takes fewer columns.
        reduce_n = 32 if lora_in_reduce else 128
        # A sum-only reduce gets fixed LoRA arguments, so ranks and B layouts share one compiled variant.
        _splitk_reduce_kernel[(triton.cdiv(N, reduce_n),)](
            partials,
            B if lora_in_reduce else partials,
            out,
            M,
            N,
            R if lora_in_reduce else 0,
            B.stride(0) if lora_in_reduce else 0,
            B.stride(1) if lora_in_reduce else 0,
            out.stride(0),
            out.stride(1),
            float(scale) if lora_in_reduce else 0.0,
            LORA_IN_REDUCE = lora_in_reduce,
            SPLIT_K = sk,
            BLOCK_M = MAX_ROWS,
            BLOCK_N = reduce_n,
            BLOCK_R = block_r if lora_in_reduce else 16,
            num_warps = 4,
            enable_fp_fusion = True,
        )
    return out


_INT32 = 2**31
# Device indexes whose kernel failed to compile: they keep the BLAS path.
_BROKEN = set()
_DEVICE_ERRORS = tuple(
    e for e in (torch.OutOfMemoryError, getattr(torch, "AcceleratorError", None)) if e is not None
)
# Runtime errors from the driver rather than from compiling the kernel.
_DEVICE_ERROR_TEXT = ("Triton Error [", "HIP error", "hipError", "CUDA error", "cudaError")
_TritonError = None
if triton is not None:
    try:
        from triton.errors import TritonError as _TritonError
    except Exception:
        pass


def _compile_failure(error):
    """Whether the kernel failed to build (safe to fall back: nothing ran), rather than the device."""
    if isinstance(error, _DEVICE_ERRORS):
        return False
    if _TritonError is not None and isinstance(error, _TritonError):
        return True
    text = str(error)
    return not any(marker in text for marker in _DEVICE_ERROR_TEXT)


def _warn_broken(error):
    import warnings
    backend, blas, flag = (
        ("ROCm", "rocBLAS", "UNSLOTH_ROCM_SKINNY_LINEAR")
        if _HIP
        else ("CUDA", "cuBLAS", "UNSLOTH_CUDA_SKINNY_LINEAR")
    )
    warnings.warn(
        f"Unsloth: the {backend} skinny decode linear failed to compile ({type(error).__name__}: {error}); "
        f"decode uses {blas} on this device ({flag}=0 skips the kernel).",
        stacklevel = 3,
    )


_PLAIN = (torch.Tensor, torch.nn.Parameter)
_STRIDED = torch.strided
_functorch_active = getattr(torch._C, "_are_functorch_transforms_active", lambda: False)
_forward_ad = torch.autograd.forward_ad
_increment_version = torch.autograd.graph.increment_version
_function_mode_on = getattr(torch._C, "_is_torch_function_mode_enabled", lambda: False)
_jit_tracing = torch.jit.is_tracing


def _autocast_changes(dtype):
    # The BLAS path's matmul / mm follow a different autocast dtype; this kernel would not.
    try:
        return torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") != dtype
    except Exception:
        return torch.is_autocast_enabled()


def skinny_decode_linear(X, W, A, B, scale, out):
    """Returns None when the kernel does not apply: the caller must then run the BLAS path."""
    if triton is None:
        return None
    if type(X) is not torch.Tensor or X.dim() != 3 or X.shape[1] != 1:
        return None
    bsz, _, K = X.shape
    if not (1 <= bsz <= MAX_ROWS):
        return None
    dtype = X.dtype
    if dtype not in (torch.bfloat16, torch.float16) or type(W) not in _PLAIN or W.dim() != 2:
        return None
    N = W.shape[0]
    # int32 scratch offsets: up to 64 splits of [16, N] base partials plus [16, <= 128] rank partials.
    if W.dtype != dtype or K < 1 or N < 1 or W.shape[1] != K or (N + 128) * MAX_ROWS * 64 >= _INT32:
        return None
    if X.layout != _STRIDED or W.layout != _STRIDED or X.is_neg() or W.is_neg():
        return None
    device = X.device
    if W.device != device or not skinny_linear_supported(device):
        return None
    if not routed(N, K, _HIP and _rdna4(device)) or (not _HIP and bsz < CUDA_MIN_ROWS):
        return None
    if device.index is not None and device.index != torch.cuda.current_device():
        return None
    if device.index in _BROKEN:
        return None
    grad = torch.is_grad_enabled()
    if grad and (X.requires_grad or W.requires_grad):
        return None
    # Function / dispatch modes and JIT traces would never see the raw-pointer write.
    if (
        getattr(_forward_ad, "_current_level", -1) >= 0
        or _functorch_active()
        or _function_mode_on()
        or _dispatch_depth() != 0
        or (cpp_is_fake is not None and cpp_is_fake(X))
        or _jit_tracing()
        or _autocast_changes(dtype)
    ):
        return None
    xs0, _, xs1 = X.stride()
    ws0, ws1 = W.stride()
    # [first, last + 1) element spans; strides are never negative.
    spans = [(X, (bsz - 1) * xs0 + (K - 1) * xs1 + 1), (W, (N - 1) * ws0 + (K - 1) * ws1 + 1)]
    if A is None:
        if not _HIP:
            # NVIDIA was measured against cuBLAS base + LoRA only, so a plain GEMM keeps cuBLAS.
            return None
        B, scale = None, 1.0
    else:
        if (
            type(A) not in _PLAIN
            or type(B) not in _PLAIN
            or type(scale) not in (int, float)
            # BLAS never reads the adapters at alpha = 0; here 0 * NaN or inf would give NaN.
            or scale == 0
            or A.dtype != dtype
            or B.dtype != dtype
            or A.dim() != 2
            or B.dim() != 2
            or A.layout != _STRIDED
            or B.layout != _STRIDED
            or A.is_neg()
            or B.is_neg()
            or A.device != device
            or B.device != device
        ):
            return None
        R = A.shape[0]
        if A.shape[1] != K or B.shape[0] != N or B.shape[1] != R or not 1 <= R <= 128:
            return None
        if grad and (A.requires_grad or B.requires_grad):
            return None
        as0, as1 = A.stride()
        bs0, bs1 = B.stride()
        spans.append((A, (R - 1) * as0 + (K - 1) * as1 + 1))
        spans.append((B, (N - 1) * bs0 + (R - 1) * bs1 + 1))
    supplied = False
    if out is None:
        out = torch.empty((bsz, 1, N), dtype = dtype, device = device)
    else:
        if (
            type(out) is not torch.Tensor
            or out.shape != (bsz, 1, N)
            or out.dtype != dtype
            or out.layout != _STRIDED
            or out.is_neg()
            or out.device != device
            or (grad and out.requires_grad)
            or (out.is_inference() and not torch.is_inference_mode_enabled())
        ):
            return None
        os0, _, os1 = out.stride()
        # out[:, 0, :] must not write an element twice (expanded / as_strided views).
        if (bsz > 1 and os0 == 0) or (N > 1 and os1 == 0):
            return None
        if bsz > 1 and N > 1 and os0 < N * os1 and os1 < bsz * os0:
            return None
        o_span = (bsz - 1) * os0 + (N - 1) * os1 + 1
        if o_span >= _INT32:
            return None
        # The kernel reads operands while it writes out, so any byte range overlap is rejected.
        size = X.element_size()
        o_start = out.data_ptr()
        o_end = o_start + o_span * size
        for t, span in spans:
            t_start = t.data_ptr()
            if t_start < o_end and o_start < t_start + span * size:
                return None
        # Inference tensors have no version counter.
        supplied = not out.is_inference()
    for _, span in spans:
        if span >= _INT32:
            # The kernel's pointer offsets are int32.
            return None
    try:
        _launch(X[:, 0, :], W, A, B, scale, out[:, 0, :])
    except Exception as error:
        if not _compile_failure(error):
            # OOM goes to the caller's recovery; after other device errors the device state may be bad.
            raise
        # A compile failure happens before out is written, so falling back to BLAS is safe.
        _BROKEN.add(device.index)
        _warn_broken(error)
        return None
    if supplied:
        # Autograd cannot see the raw-pointer write: bump the version as torch.matmul(out = out) does.
        _increment_version(out)
    STATS["calls"] += 1
    return out
