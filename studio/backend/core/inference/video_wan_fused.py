# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Fused Triton kernels for diffusers' WanTransformerBlock: the float32 norm / modulation / gated-residual chains in one
pass each, so no [B, L, D] float32 temporaries. Bit-identical to stock float32 rounding, self-checked per device; fp16
(T4) or bf16 (eager loads) CUDA or ROCm, no grad, not compiling."""

from __future__ import annotations

import functools
import os
import threading
from typing import Any, Callable, Optional
from .rocm_bf16 import is_rocm_torch
from .triton_closure_globals import publishes_closure_globals
from .diffusion_compiling import is_compiling as _thread_compiling

WAN_FUSED_ENV = "UNSLOTH_DIFFUSION_WAN_FUSED_ADALN"
# rotary only (the block fusion stays): UNSLOTH_DIFFUSION_WAN_FUSED_ROPE=0
WAN_FUSED_ROPE_ENV = "UNSLOTH_DIFFUSION_WAN_FUSED_ROPE"
WAN_FUSED_ANY_LENGTH_ENV = "UNSLOTH_DIFFUSION_WAN_FUSED_ANY_LENGTH"
# bf16 loads only (fp16 stays on): UNSLOTH_DIFFUSION_WAN_FUSED_BF16=0
WAN_FUSED_BF16_ENV = "UNSLOTH_DIFFUSION_WAN_FUSED_BF16"
WAN_LEAN_TEMB_ENV = "UNSLOTH_DIFFUSION_WAN_LEAN_TEMB"
# Self-check tokens (the full stock reference at 1280x704x121 needs ~4 GiB of float32 modulation); a multiple of 16.
_VERIFY_TOKENS = 4096
_MODULE = "diffusers.models.transformers.transformer_wan"
_CLASS = "WanTransformerBlock"
# ``_digest(WanTransformerBlock.forward)``: identical in diffusers 0.36.0, 0.37.0, 0.40.0 and main (80c7ed26).
_FINGERPRINTS = frozenset({"69aa0565fb00eeae"})
# _digest(WanAttnProcessor.__call__): diffusers 0.37.0+; 0.36.0 keeps stock attention.
_ATTN_FINGERPRINTS = frozenset({"6c5a5095338dfe67"})

_LOCK = threading.Lock()
_STATE: dict = {}
# (device index, temb rank, has norm2 affine) -> True once the fused block matched the stock block bit for bit
_VERIFIED: dict = {}
_VERIFY_OOM: set = set()
# key -> numel whose self-check OOMed twice: stock from that size up. OOM is not a verdict: never in _VERIFIED.
_VERIFY_OOM_NUMEL: dict = {}
# fused block calls since install (engagement evidence for tests and the A/B harness)
_COUNTS = {"fused": 0, "stock": 0}
_LEAN_COUNTS = {"lean": 0}


def disabled() -> bool:
    return (os.environ.get(WAN_FUSED_ENV) or "").strip().lower() in ("0", "off", "false", "no")


def _bf16_disabled() -> bool:
    return (os.environ.get(WAN_FUSED_BF16_ENV) or "").strip().lower() in ("0", "off", "false", "no")


def _dtypes() -> tuple:
    """Activation dtypes the fused block takes: fp16, and bf16 unless UNSLOTH_DIFFUSION_WAN_FUSED_BF16=0."""
    import torch
    return (torch.float16,) if _bf16_disabled() else (torch.float16, torch.bfloat16)


def wanted(dtype: Any, device: Any = "cuda") -> bool:
    """A compiled block traces stock (see _make_forward), so on bf16 this only changes eager blocks."""
    if disabled():
        return False
    try:
        import torch
    except Exception:  # noqa: BLE001
        return False
    if dtype not in _dtypes() or not str(device).startswith("cuda"):
        return False
    if is_rocm_torch(torch) and not _rocm_wanted(device):
        return False
    return _kernels() is not None


@functools.lru_cache(maxsize = 1)
@publishes_closure_globals
def _kernels() -> Optional[dict]:
    """Build the Triton kernels once; None when Triton is unavailable (the stock forward then stays)."""
    try:
        import triton
        import triton.language as tl
    except Exception:  # noqa: BLE001
        return None

    # L only splits the row id into (sample, token): no alignment depends on it.
    any_length = (os.environ.get(WAN_FUSED_ANY_LENGTH_ENV) or "").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )
    unspec = ["L"] if any_length else []

    @triton.jit
    def _mul_rn(a, b):
        # enable_fp_fusion=False is not enough (ptxas forms FFMA2 on sm_100), hence inline PTX.
        return tl.inline_asm_elementwise(
            "mul.rn.f32 $0, $1, $2;", "=r,r,r", [a, b], dtype = tl.float32, is_pure = True, pack = 1
        )

    @triton.jit(do_not_specialize = unspec)
    def _modnorm(
        X,
        MEAN,
        RSTD,
        T,
        TBL,
        OUT,
        D,
        L,
        stb,
        stl,
        stk,
        sbk,
        K_SHIFT: tl.constexpr,  # modulation index of shift
        K_SCALE: tl.constexpr,  # modulation index of scale
        BLOCK: tl.constexpr,  # block size along hidden
    ):
        # int64: l * 6 * D passes 2**31 on long clips; int32 wraps to an out-of-bounds temb read.
        row = tl.program_id(0).to(tl.int64)
        col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = col < D
        b = row // L
        l = row - b * L
        x = tl.load(X + row * D + col, mask = mask, other = 0.0).to(tl.float32)
        mean = tl.load(MEAN + row)
        rstd = tl.load(RSTD + row)
        trow = T + b * stb + l * stl + col
        t_sh = tl.load(trow + K_SHIFT * stk, mask = mask, other = 0.0).to(tl.float32)
        t_sc = tl.load(trow + K_SCALE * stk, mask = mask, other = 0.0).to(tl.float32)
        g_sh = tl.load(TBL + K_SHIFT * sbk + col, mask = mask, other = 0.0).to(tl.float32)
        g_sc = tl.load(TBL + K_SCALE * sbk + col, mask = mask, other = 0.0).to(tl.float32)
        ln = _mul_rn(rstd, x - mean)
        scale = 1.0 + (g_sc + t_sc)
        shift = g_sh + t_sh
        y = _mul_rn(ln, scale)
        y = y + shift
        tl.store(OUT + row * D + col, y.to(OUT.dtype.element_ty), mask = mask)

    @triton.jit(do_not_specialize = unspec)
    def _gate_residual(
        X,
        A,
        T,
        TBL,
        OUT,
        D,
        L,
        stb,
        stl,
        stk,
        sbk,
        K_GATE: tl.constexpr,
        BLOCK: tl.constexpr,  # K_GATE modulation index of gate, BLOCK block size along hidden
    ):
        # out = fp16(x.float() + a.float() * (tbl[gate] + temb[gate]))
        row = tl.program_id(0).to(tl.int64)  # int64 temb offset, as in _modnorm
        col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = col < D
        b = row // L
        l = row - b * L
        x = tl.load(X + row * D + col, mask = mask, other = 0.0).to(tl.float32)
        a = tl.load(A + row * D + col, mask = mask, other = 0.0).to(tl.float32)
        t_g = tl.load(T + b * stb + l * stl + K_GATE * stk + col, mask = mask, other = 0.0).to(
            tl.float32
        )
        g_g = tl.load(TBL + K_GATE * sbk + col, mask = mask, other = 0.0).to(tl.float32)
        gate = g_g + t_g
        y = _mul_rn(a, gate)
        y = x + y
        tl.store(OUT + row * D + col, y.to(OUT.dtype.element_ty), mask = mask)

    @triton.jit
    def _affine_norm(
        X, MEAN, RSTD, W, BIAS, OUT, D, BLOCK: tl.constexpr
    ):  # block size along hidden
        # Matches PyTorch's gamma * (...) + beta, which nvcc contracts to one fma.
        # int64: int32 row * D wraps past 2**31 (row 419,431 at D=5120).
        row = tl.program_id(0).to(tl.int64)
        col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = col < D
        x = tl.load(X + row * D + col, mask = mask, other = 0.0).to(tl.float32)
        mean = tl.load(MEAN + row)
        rstd = tl.load(RSTD + row)
        w = tl.load(W + col, mask = mask, other = 0.0).to(tl.float32)
        bb = tl.load(BIAS + col, mask = mask, other = 0.0).to(tl.float32)
        y = tl.fma(w, _mul_rn(rstd, x - mean), bb)
        tl.store(OUT + row * D + col, y.to(OUT.dtype.element_ty), mask = mask)

    @triton.jit(do_not_specialize = unspec)
    def _rope(
        X,
        COS,
        SIN,
        OUT,
        L,
        scl,
        ssl,
        PAIRS: tl.constexpr,
        HALF: tl.constexpr,
        BLOCK: tl.constexpr,  # PAIRS rotary pairs per row, HALF hd // 2, BLOCK block size along hidden
    ):
        # Each product a separately rounded fp32 multiply, then one fp16 rounding, matching stock.
        row = tl.program_id(0).to(tl.int64)
        l = row % L
        idx = tl.arange(0, BLOCK)
        mask = idx < PAIRS
        i = idx % HALF
        xo = X + row * (2 * PAIRS) + 2 * idx
        x1 = tl.load(xo, mask = mask, other = 0.0).to(tl.float32)
        x2 = tl.load(xo + 1, mask = mask, other = 0.0).to(tl.float32)
        c = tl.load(COS + l * scl + 2 * i, mask = mask, other = 0.0).to(tl.float32)
        sn = tl.load(SIN + l * ssl + 2 * i + 1, mask = mask, other = 0.0).to(tl.float32)
        even = _mul_rn(x1, c) - _mul_rn(x2, sn)
        odd = _mul_rn(x1, sn) + _mul_rn(x2, c)
        oo = OUT + row * (2 * PAIRS) + 2 * idx
        tl.store(oo, even.to(OUT.dtype.element_ty), mask = mask)
        tl.store(oo + 1, odd.to(OUT.dtype.element_ty), mask = mask)

    import torch

    if is_rocm_torch(torch):
        # AMDGPU has no PTX. With enable_fp_fusion=False the AMD backend keeps each multiply and add separately rounded
        # (no v_fma), which the per-device self-check confirms bit for bit. Rebound after the kernels (they resolve it
        # at compile time), so the NVIDIA kernels' source lines and Triton cache keys stay as they were.
        @triton.jit
        def _mul_rn(a, b):  # noqa: F811
            return a * b

    block = 1024

    def _grid(rows: int, d: int) -> tuple:
        return (rows, triton.cdiv(d, block))

    def _temb_strides(temb: Any, L: int) -> tuple:
        """The kernels' (L, stb, stl, stk)."""
        # [B, 6, D]: one modulation per sample (L stride 0)
        if temb.dim() == 3:
            return L, temb.stride(0), 0, temb.stride(1)
        # Wan2.2-TI2V: [B, L, 6, D], or [B, frames, 6, D] read as B * frames samples (contiguous, see _eligible)
        rows, D = temb.shape[1], temb.shape[3]
        if rows == L:
            return L, temb.stride(0), temb.stride(1), temb.stride(2)
        return L // rows, 6 * D, 0, D

    def modnorm(x, mean, rstd, temb, table, k_shift: int, k_scale: int):
        import torch

        B, L, D = x.shape
        out = torch.empty_like(x)
        span, stb, stl, stk = _temb_strides(temb, L)
        _modnorm[_grid(B * L, D)](
            x,
            mean,
            rstd,
            temb,
            table,
            out,
            D,
            span,
            stb,
            stl,
            stk,
            table.stride(-2),
            K_SHIFT = k_shift,
            K_SCALE = k_scale,
            BLOCK = block,
            num_warps = 4,
            enable_fp_fusion = False,
        )
        return out

    def gate_residual(x, a, temb, table, k_gate: int):
        import torch

        B, L, D = x.shape
        out = torch.empty_like(x)
        span, stb, stl, stk = _temb_strides(temb, L)
        _gate_residual[_grid(B * L, D)](
            x,
            a,
            temb,
            table,
            out,
            D,
            span,
            stb,
            stl,
            stk,
            table.stride(-2),
            K_GATE = k_gate,
            BLOCK = block,
            num_warps = 4,
            enable_fp_fusion = False,
        )
        return out

    def affine_norm(x, mean, rstd, weight, bias):
        import torch

        B, L, D = x.shape
        out = torch.empty_like(x)
        _affine_norm[_grid(B * L, D)](
            x,
            mean,
            rstd,
            weight,
            bias,
            out,
            D,
            BLOCK = block,
            num_warps = 4,
            enable_fp_fusion = False,
        )
        return out

    def rope(x, cos, sin):
        import torch

        B, L, H, D = x.shape
        out = torch.empty_like(x)
        pairs = H * (D // 2)
        _rope[(B * L,)](
            x,
            cos,
            sin,
            out,
            L,
            cos.stride(1),
            sin.stride(1),
            PAIRS = pairs,
            HALF = D // 2,
            BLOCK = triton.next_power_of_2(pairs),
            num_warps = 4 if pairs <= 2048 else 8,
            enable_fp_fusion = False,
        )
        return out

    return {
        "modnorm": modnorm,
        "gate_residual": gate_residual,
        "affine_norm": affine_norm,
        "rope": rope,
    }


# ROCm only (NVIDIA unchanged): UNSLOTH_DIFFUSION_WAN_FUSED_ROCM=0
WAN_FUSED_ROCM_ENV = "UNSLOTH_DIFFUSION_WAN_FUSED_ROCM"
# Measured faster than stock. Not gfx1200 (16 GB render: no gain), not gfx1030 (fp16 fused norm != HIP layer norm).
_ROCM_ARCHS = frozenset({"gfx1151", "gfx1201"})
# Measured stacks: Triton 3.6 (Linux ROCm wheels) and 3.8+ (Windows ROCm). 3.7.x miscompiles on gfx1151
# (triton#11378, fixed in 3.8), so it keeps stock.
_ROCM_TRITON_MEASURED = ((3, 6), (3, 8))


def _rocm_disabled() -> bool:
    return (os.environ.get(WAN_FUSED_ROCM_ENV) or "").strip().lower() in ("0", "off", "false", "no")


def _triton_version() -> tuple:
    try:
        import re

        import triton

        m = re.match(r"(\d+)\.(\d+)", str(triton.__version__))
        return (int(m.group(1)), int(m.group(2))) if m else (0, 0)
    except Exception:  # noqa: BLE001
        return (0, 0)


def _rocm_triton_ok() -> bool:
    import sys
    v = _triton_version()
    # Windows triton 3.6 wheels ship no HIP headers (setup.ps1 pairs ROCm torch with 3.8+)
    return (
        v == _ROCM_TRITON_MEASURED[0] and sys.platform != "win32"
    ) or v >= _ROCM_TRITON_MEASURED[1]


def _rocm_toolchain_ok() -> bool:
    """Windows Triton builds its launcher with MSVC: without the CRT headers every JIT fails, so keep stock."""
    import sys

    if sys.platform != "win32":
        return True
    try:
        from .._msvc_env import crt_headers_reachable
        return bool(crt_headers_reachable())
    except Exception:  # noqa: BLE001
        return True


def _gfx_arch(index: Optional[int] = None) -> str:
    """gfx name of card ``index`` (None: the current one), "" when unreadable."""
    try:
        import torch

        if not torch.cuda.is_available():
            return ""
        from .rocm_bf16 import _device_gfx_arch

        return _device_gfx_arch(torch, index)
    except Exception:  # noqa: BLE001
        return ""


@functools.lru_cache(maxsize = 16)
def _rocm_card_ok(index: Optional[int]) -> bool:
    """Card ``index`` (None: the current one) is a measured arch; a mixed-GPU host may hold others."""
    return _gfx_arch(index) in _ROCM_ARCHS


def _rocm_call_ok(x: Any) -> bool:
    """Per call on ROCm: a kill switch set after load, or a block on an unmeasured card of a mixed host, keeps stock."""
    return not _rocm_disabled() and _rocm_card_ok(getattr(x.device, "index", None))


def _is_rocm() -> bool:
    try:
        import torch
    except Exception:  # noqa: BLE001
        return False
    return is_rocm_torch(torch)


def _device_index(device: Any) -> Optional[int]:
    """Card index of ``device``; a bare "cuda" is the current card (the per-arch cache is keyed by index)."""
    try:
        import torch
        index = torch.device(device).index
        return torch.cuda.current_device() if index is None else index
    except Exception:  # noqa: BLE001
        return None


def _rocm_wanted(device: Any) -> bool:
    return (
        not _rocm_disabled()
        and _rocm_triton_ok()
        and _rocm_toolchain_ok()
        and _rocm_card_ok(_device_index(device))
    )


def _stats(x: Any, eps: float) -> tuple:
    """Per-row (mean, rstd) from PyTorch's own layer norm on the fp16 / bf16 rows: bit-identical to ``layer_norm(x.float())``."""
    import torch

    D = x.shape[-1]
    _, mean, rstd = torch.native_layer_norm(x, (D,), None, None, eps)
    return mean.reshape(-1).contiguous(), rstd.reshape(-1).contiguous()


def _plain_fp32_norm(norm: Any) -> bool:
    """diffusers' FP32LayerNorm over the last dim without affine params (norm1 / norm3)."""
    return (
        type(norm).__name__ == "FP32LayerNorm"
        and getattr(norm, "weight", None) is None
        and getattr(norm, "bias", None) is None
        and len(tuple(getattr(norm, "normalized_shape", ()))) == 1
    )


def _affine_fp32_norm(norm: Any, dim: int) -> bool:
    import torch
    w, b = getattr(norm, "weight", None), getattr(norm, "bias", None)
    return (
        type(norm).__name__ == "FP32LayerNorm"
        and len(tuple(getattr(norm, "normalized_shape", ()))) == 1
        and torch.is_tensor(w)
        and torch.is_tensor(b)
        and w.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and b.dtype in (torch.float32, torch.float16, torch.bfloat16)
        and tuple(w.shape) == (dim,)
        and tuple(b.shape) == (dim,)
        and w.is_contiguous()
        and b.is_contiguous()
    )


def _eligible(block: Any, x: Any, enc: Any, temb: Any) -> bool:
    import torch

    if not torch.is_tensor(x) or x.dtype not in _dtypes() or not x.is_cuda or x.dim() != 3:
        return False
    # ROCm: per call, a kill switch set after load or an unmeasured card keeps stock; any grad mode too (the kernels'
    # outputs carry no autograd graph, so a trainable attn / ffn child would lose its gradient), and a row start off
    # 16 bytes (an offset view can take PyTorch's rowwise HIP layer norm instead of the vectorized one checked).
    if is_rocm_torch(torch) and (
        _traced(x)
        or not _rocm_call_ok(x)
        or torch.is_grad_enabled()
        or x.data_ptr() % 16
        or _hooked_attention(block)
    ):
        return False
    if torch.is_grad_enabled() and (
        x.requires_grad or any(p.requires_grad for p in block.parameters(recurse = False))
    ):
        return False
    if _thread_compiling():
        return False
    B, L, D = x.shape
    if D % 4 or not x.is_contiguous() or x.numel() == 0:
        return False
    table = getattr(block, "scale_shift_table", None)
    # float32 as diffusers keeps it (_keep_in_fp32_modules); an fp16 / bf16 table upcasts exactly in both paths
    if (
        not torch.is_tensor(table)
        or table.dtype not in (torch.float32, x.dtype)
        or tuple(table.shape) != (1, 6, D)
    ):
        return False
    if table.device != x.device or table.stride(-1) != 1:
        return False
    if not torch.is_tensor(temb) or temb.device != x.device or temb.stride(-1) != 1:
        return False
    if temb.dtype not in (x.dtype, torch.float32):
        return False
    if temb.dim() == 4:
        rows = temb.shape[1]
        if tuple(temb.shape) != (B, rows, 6, D):
            return False
        if rows != L and (not rows or L % rows or not temb.is_contiguous()):
            return False
    elif temb.dim() == 3:
        if tuple(temb.shape) != (B, 6, D):
            return False
    else:
        return False
    if not (_plain_fp32_norm(block.norm1) and _plain_fp32_norm(block.norm3)):
        return False
    norm2 = block.norm2
    if not (isinstance(norm2, torch.nn.Identity) or _affine_fp32_norm(norm2, D)):
        return False
    if (
        is_rocm_torch(torch)
        and not isinstance(norm2, torch.nn.Identity)
        and not _rocm_affine_ok(norm2, x)
    ):
        return False
    return True


def _traced(x: Any) -> bool:
    """Compiling, FX / fake tracing (make_fx, export), a functorch wrapper (vmap) or forward-mode AD: no real pointer
    to check, the kernels drop tangents, and the self-check must not cache a verdict."""
    import torch

    # This thread only: a background compile on another thread must not drop this render to the stock path.
    if _thread_compiling():
        return True
    try:
        functorch = getattr(torch._C, "_functorch", None)
        # any active transform (vmap / grad / jvp), also when only temb or enc is batched
        if functorch is not None and functorch.peek_interpreter_stack() is not None:
            return True
        wrapped = getattr(functorch, "is_functorch_wrapped_tensor", None)
        if wrapped is not None and wrapped(x):
            return True
        if getattr(torch.autograd.forward_ad, "_current_level", -1) >= 0:
            return True
        from torch._subclasses.fake_tensor import is_fake
        from torch.fx.experimental.proxy_tensor import get_proxy_mode
        from torch.utils._python_dispatch import _get_current_dispatch_mode

        # any active dispatch mode (FakeTensorMode with real inputs, proxy, counters): outputs may not be real memory
        return (
            bool(is_fake(x))
            or get_proxy_mode() is not None
            or _get_current_dispatch_mode() is not None
        )
    except Exception:  # noqa: BLE001
        return False


def _hooked_attention(block: Any) -> bool:
    """A global module hook, or any child (the fused path skips the norms, calls attention around its module, and
    the first-call self-check runs the children twice more) carrying a hook (torch, diffusers, accelerate) or a
    sequence-parallel processor: stock, so every hook runs exactly as diffusers would run it."""
    import torch

    m = torch.nn.modules.module
    if getattr(m, "_global_forward_hooks", None) or getattr(m, "_global_forward_pre_hooks", None):
        return True
    children = getattr(block, "modules", None)
    mods = (
        list(children())[1:]
        if callable(children)
        else [getattr(block, n, None) for n in ("norm1", "norm2", "norm3", "attn1", "attn2", "ffn")]
    )
    for mod in mods:
        if mod is None:
            continue
        if (
            getattr(getattr(mod, "_diffusers_hook", None), "hooks", None)
            or getattr(mod, "_hf_hook", None) is not None
        ):
            return True
        if getattr(mod, "_forward_hooks", None) or getattr(mod, "_forward_pre_hooks", None):
            return True
        if getattr(getattr(mod, "processor", None), "_parallel_config", None) is not None:
            return True
    return False


def _rocm_affine_ok(norm: Any, x: Any) -> bool:
    """ROCm: norm2's gamma / beta on x's card, 16-byte aligned (the stock HIP layer norm keeps its vectorized path, the one
    the self-check saw) and not owned by an offload hook (the kernel reads them directly, skipping the hook's onload)."""
    hooks = getattr(getattr(norm, "_diffusers_hook", None), "hooks", None) or {}
    if getattr(norm, "_hf_hook", None) is not None or any("offload" in str(name) for name in hooks):
        return False
    return all(t.device == x.device and t.data_ptr() % 16 == 0 for t in (norm.weight, norm.bias))


def _rope_ok(x: Any, freqs: Any) -> bool:
    import torch
    B, L, H, D = x.shape
    return (
        torch.is_tensor(freqs)
        and freqs.dtype is torch.float32
        and freqs.device == x.device
        and freqs.dim() == 4
        and tuple(freqs.shape) == (1, L, 1, D)
        and freqs.stride(-1) == 1
    )


def _self_attention(attn: Any, hidden_states: Any, rotary_emb: Any) -> Any:
    """Fused self-attention matching WanAttnProcessor; None when unsupported, so the stock module runs."""
    import torch

    if (os.environ.get(WAN_FUSED_ROPE_ENV) or "").strip().lower() in ("0", "off", "false", "no"):
        return None
    stock_call = _STATE.get("attn_call")
    proc = getattr(attn, "processor", None)
    if stock_call is None or type(proc).__call__ is not stock_call:
        return None
    if (
        getattr(attn, "add_k_proj", None) is not None
        or not isinstance(rotary_emb, (tuple, list))
        or len(rotary_emb) != 2
    ):
        return None
    cos, sin = rotary_emb
    L = hidden_states.shape[1]
    for f in (cos, sin):
        if (
            not torch.is_tensor(f)
            or f.dtype is not torch.float32
            or f.dim() != 4
            or f.shape[1] != L
        ):
            return None
    mod = _STATE.get("module")
    query, key, value = mod._get_qkv_projections(attn, hidden_states, None)
    query = attn.norm_q(query)
    key = attn.norm_k(key)
    query = query.unflatten(2, (attn.heads, -1))
    key = key.unflatten(2, (attn.heads, -1))
    value = value.unflatten(2, (attn.heads, -1))
    if (
        query.dtype is not hidden_states.dtype
        or key.dtype is not hidden_states.dtype
        or not query.is_contiguous()
        or not key.is_contiguous()
        or query.shape[-1] % 2
        or not _rope_ok(query, cos)
        or not _rope_ok(query, sin)
    ):
        return None
    k = _kernels()
    query = k["rope"](query, cos, sin)
    key = k["rope"](key, cos, sin)
    out = mod.dispatch_attention_fn(
        query,
        key,
        value,
        attn_mask = None,
        dropout_p = 0.0,
        is_causal = False,
        backend = proc._attention_backend,
        parallel_config = proc._parallel_config,
    )
    out = out.flatten(2, 3)
    out = out.type_as(query)
    out = attn.to_out[0](out)
    out = attn.to_out[1](out)
    return out


def _fused_forward(
    block: Any, hidden_states: Any, encoder_hidden_states: Any, temb: Any, rotary_emb: Any
) -> Any:
    import torch

    # Triton launches on the current device's stream; a load on another GPU (cuda:1 of a T4x2) must switch to it
    with torch.cuda.device(hidden_states.device):
        return _fused_block(block, hidden_states, encoder_hidden_states, temb, rotary_emb)


def _fused_block(
    block: Any, hidden_states: Any, encoder_hidden_states: Any, temb: Any, rotary_emb: Any
) -> Any:
    """The stock block, step for step, with the float32 elementwise chains replaced by the kernels above."""
    import torch

    k = _kernels()
    table = block.scale_shift_table
    x = hidden_states
    # 1. self-attention: norm1 + (shift, scale) = chunks 0, 1; gate = chunk 2
    mean, rstd = _stats(x, block.norm1.eps)
    n = k["modnorm"](x, mean, rstd, temb, table, 0, 1)
    attn = _self_attention(block.attn1, n, rotary_emb) if rotary_emb is not None else None
    if attn is None:
        attn = block.attn1(n, None, None, rotary_emb)
    attn = attn if attn.dtype is x.dtype and attn.is_contiguous() else None
    if attn is None:
        raise _Fallback()
    x = k["gate_residual"](x, attn, temb, table, 2)
    # 2. cross-attention: norm2 (affine FP32LayerNorm, or Identity), plain fp16 residual add
    norm2 = block.norm2
    if isinstance(norm2, torch.nn.Identity):
        n = x
    else:
        mean, rstd = _stats(x, norm2.eps)
        n = k["affine_norm"](x, mean, rstd, norm2.weight, norm2.bias)
    attn = block.attn2(n, encoder_hidden_states, None, None)
    dtype = x.dtype
    x = x + attn
    if x.dtype is not dtype or not x.is_contiguous():
        raise _Fallback()
    # 3. feed-forward: norm3 + (c_shift, c_scale) = chunks 3, 4; c_gate = chunk 5
    mean, rstd = _stats(x, block.norm3.eps)
    n = k["modnorm"](x, mean, rstd, temb, table, 3, 4)
    ff = block.ffn(n)
    if ff.dtype is not dtype or not ff.is_contiguous() or ff.shape != x.shape:
        raise _Fallback()
    return k["gate_residual"](x, ff, temb, table, 5)


class _Fallback(Exception):
    """A sub-module returned a layout the kernels do not take; recompute the block on the stock path."""


def lean_temb_enabled() -> bool:
    return (os.environ.get(WAN_LEAN_TEMB_ENV) or "").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def _lean_ok(block: Any, temb: Any) -> bool:
    import torch

    if (
        not lean_temb_enabled()
        or not torch.is_tensor(temb)
        or temb.dim() != 4
        or temb.shape[2] != 6
    ):
        return False
    table = getattr(block, "scale_shift_table", None)
    return (
        torch.is_tensor(table)
        and table.dim() == 3
        and tuple(table.shape[:2]) == (1, 6)
        and table.shape[-1] == temb.shape[-1]
    )


def _short_table(temb: Any, hidden_states: Any) -> bool:
    """[B, frames, 6, D] (video_wan_time_rows): each row covers the tokens of one latent frame."""
    return getattr(temb, "ndim", 0) == 4 and temb.shape[1] != hidden_states.shape[1]


def _lean_block(
    block: Any, hidden_states: Any, encoder_hidden_states: Any, temb: Any, rotary_emb: Any
) -> Any:
    table = block.scale_shift_table
    x = hidden_states
    short = _short_table(temb, x)

    def by_row(value: Any) -> Any:
        return value.unflatten(1, (temb.shape[1], -1)) if short else value

    def modulation(k: int) -> Any:
        value = table[:, k].unsqueeze(1) + temb[:, :, k].float()
        return value.unsqueeze(2) if short else value

    def tokens(value: Any) -> Any:
        return value.flatten(1, 2) if short else value

    scale, shift = modulation(1), modulation(0)
    n = tokens((by_row(block.norm1(x.float())) * (1 + scale) + shift).type_as(x))
    del scale, shift
    attn = block.attn1(n, None, None, rotary_emb)
    del n
    gate = modulation(2)
    x = tokens((by_row(x.float()) + by_row(attn) * gate).type_as(x))
    del attn, gate
    n = block.norm2(x.float()).type_as(x)
    attn = block.attn2(n, encoder_hidden_states, None, None)
    del n
    x = x + attn
    del attn
    scale, shift = modulation(4), modulation(3)
    n = tokens((by_row(block.norm3(x.float())) * (1 + scale) + shift).type_as(x))
    del scale, shift
    ff = block.ffn(n)
    del n
    gate = modulation(5)
    return tokens((by_row(x.float()) + by_row(ff.float()) * gate).type_as(x))


def _takes_short_tables(stock: Callable) -> Callable:
    def call(
        block: Any, hidden_states: Any, encoder_hidden_states: Any, temb: Any, rotary_emb: Any
    ) -> Any:
        run = _lean_block if _short_table(temb, hidden_states) else stock
        return run(block, hidden_states, encoder_hidden_states, temb, rotary_emb)

    return call


def _stock_call(stock: Callable, block: Any, *args: Any) -> Any:
    # ROCm: every fallback is the exact diffusers forward ROCm ran before (the lean variant reads the modulation
    # after attention, which a hook could observe)
    if _lean_ok(block, args[2]) and not _is_rocm():
        _LEAN_COUNTS["lean"] += 1
        return _lean_block(block, *args)
    return stock(block, *args)


def _verify_slice(args: tuple) -> tuple:
    import torch

    x, enc, temb, rotary = args
    L = int(x.shape[1]) if torch.is_tensor(x) and x.dim() == 3 else 0
    if L <= _VERIFY_TOKENS:
        return args
    n = _VERIFY_TOKENS
    short = _short_table(temb, x)
    if short:
        # whole rows: at least the start frame's and the next one's
        span = L // temb.shape[1]
        kept = min(temb.shape[1], max(2, n // span))
        n, temb = kept * span, temb[:, :kept].contiguous()
    if isinstance(rotary, (tuple, list)):
        if len(rotary) != 2 or not all(
            torch.is_tensor(f) and f.dim() == 4 and f.shape[0] == 1 and f.shape[1] == L
            for f in rotary
        ):
            return args
        rotary = tuple(f[:, :n].contiguous() for f in rotary)
    elif rotary is not None:
        return args
    if torch.is_tensor(temb) and temb.dim() == 4 and not short:
        temb = temb[:, :n].contiguous()
    return x[:, :n].contiguous(), enc, temb, rotary


def _verify(block: Any, args: tuple, stock: Callable) -> Optional[bool]:
    """Fused vs stock on the same inputs, trusted only on a bit-for-bit match; None on OOM (retried next call)."""
    import torch
    try:
        # a streamed group's onload can still be in flight on the copy stream: a half-copied reference fails the check
        torch.cuda.synchronize(args[0].device)
        sliced = _verify_slice(args)
        with torch.no_grad():
            ref = stock(block, *sliced)
            got = _fused_forward(block, *sliced)
        return bool(torch.equal(ref, got))
    except torch.OutOfMemoryError:
        return None
    except Exception:  # noqa: BLE001
        return False


def _make_forward(original: Callable) -> Callable:
    # The source of ``forward`` is part of the built-in float seeds' key (diffusion_bg_compile): kept as it is.
    stock = _takes_short_tables(original)

    def forward(self, hidden_states, encoder_hidden_states, temb, rotary_emb):
        import torch

        # Under compile, trace stock and skip counters: dynamo guards globals, so bumps recompile.
        if _thread_compiling():
            return stock(self, hidden_states, encoder_hidden_states, temb, rotary_emb)
        if _kernels() is None or not _eligible(self, hidden_states, encoder_hidden_states, temb):
            _COUNTS["stock"] += 1
            return _stock_call(stock, self, hidden_states, encoder_hidden_states, temb, rotary_emb)
        key = (
            hidden_states.device.index,
            hidden_states.dtype,
            temb.dim(),
            temb.dtype,
            not hasattr(self.norm2, "weight") or self.norm2.weight is None,
        )
        if _is_rocm():
            # ROCm: the width picks PyTorch's HIP layer norm launch, so a verdict covers one width only
            key = key + (hidden_states.shape[-1],)
        ok = _VERIFIED.get(key)
        if ok is None:
            numel = hidden_states.numel()
            limit = _VERIFY_OOM_NUMEL.get(key)
            if limit is not None and numel >= limit:
                _COUNTS["stock"] += 1
                return _stock_call(
                    stock, self, hidden_states, encoder_hidden_states, temb, rotary_emb
                )
            ok = _verify(self, (hidden_states, encoder_hidden_states, temb, rotary_emb), stock)
            if ok is None:
                if key in _VERIFY_OOM:
                    _VERIFY_OOM_NUMEL[key] = numel
                _VERIFY_OOM.add(key)
                _COUNTS["stock"] += 1
                return _stock_call(
                    stock, self, hidden_states, encoder_hidden_states, temb, rotary_emb
                )
            ok = bool(ok)
            _VERIFIED[key] = ok
            logger = _STATE.get("logger")
            if logger is not None:
                try:
                    if ok:
                        logger.info(
                            "video.wan_fused: fused %s modulation matched the stock block bit for bit",
                            str(hidden_states.dtype).replace("torch.", ""),
                        )
                    else:
                        logger.warning(
                            "video.wan_fused: fused %s modulation did not match the stock block; keeping stock",
                            str(hidden_states.dtype).replace("torch.", ""),
                        )
                except Exception:  # noqa: BLE001
                    pass
        if not ok:
            _COUNTS["stock"] += 1
            return _stock_call(stock, self, hidden_states, encoder_hidden_states, temb, rotary_emb)
        try:
            out = _fused_forward(self, hidden_states, encoder_hidden_states, temb, rotary_emb)
        except _Fallback:
            _COUNTS["stock"] += 1
            return _stock_call(stock, self, hidden_states, encoder_hidden_states, temb, rotary_emb)
        except torch.OutOfMemoryError:
            raise
        except Exception as exc:  # noqa: BLE001
            # JIT / launch failure on a specialization the self-check missed: stock for this key, not a failed render
            _VERIFIED[key] = False
            logger = _STATE.get("logger")
            if logger is not None:
                try:
                    logger.warning("video.wan_fused: fused block failed (%s); keeping stock", exc)
                except Exception:  # noqa: BLE001
                    pass
            _COUNTS["stock"] += 1
            return _stock_call(stock, self, hidden_states, encoder_hidden_states, temb, rotary_emb)
        _COUNTS["fused"] += 1
        return out

    forward._unsloth_wan_fused = True  # type: ignore[attr-defined]
    forward.__wrapped__ = original  # type: ignore[attr-defined]
    return forward


def _attn_supported(cls: Any) -> bool:
    try:
        from .diffusion_qwenimage21_rope import _digest
    except Exception:  # noqa: BLE001
        return False
    return _digest(cls.__call__) in _ATTN_FINGERPRINTS


def _stock_supported(cls: Any) -> bool:
    try:
        from .diffusion_qwenimage21_rope import _digest
    except Exception:  # noqa: BLE001
        return False
    return _digest(cls.forward) in _FINGERPRINTS


def install(
    dtype: Any,
    device: Any = "cuda",
    logger: Any = None,
) -> bool:
    """Point ``WanTransformerBlock.forward`` at the fused version for an fp16 / bf16 load. Idempotent; False (and nothing
    patched) when not wanted, disabled, or the installed diffusers block is not the one this was built for. Must run
    before group-offload hooks are attached: they capture the block's bound forward at registration."""
    if not wanted(dtype, device):
        uninstall()
        return False
    import importlib

    with _LOCK:
        if "forward" in _STATE:
            if logger is not None:
                _STATE["logger"] = logger
            return True
        try:
            mod = importlib.import_module(_MODULE)
        except Exception:  # noqa: BLE001
            return False
        cls = getattr(mod, _CLASS, None)
        if cls is None or getattr(cls.forward, "_unsloth_wan_fused", False):
            return False
        if not _stock_supported(cls):
            if logger is not None:
                try:
                    logger.info(
                        "video.wan_fused: diffusers' WanTransformerBlock changed; keeping the stock forward"
                    )
                except Exception:  # noqa: BLE001
                    pass
            return False
        stock = cls.forward
        _STATE["forward"] = stock
        _STATE["cls"] = cls
        _STATE["module"] = mod
        # the rotary rides along only while WanAttnProcessor.__call__ is the version reproduced in _self_attention
        proc_cls = getattr(mod, "WanAttnProcessor", None)
        if (
            proc_cls is not None
            and _attn_supported(proc_cls)
            and hasattr(mod, "_get_qkv_projections")
        ):
            _STATE["attn_call"] = proc_cls.__call__
        _STATE["logger"] = logger
        _VERIFIED.clear()
        _VERIFY_OOM.clear()
        _VERIFY_OOM_NUMEL.clear()
        _COUNTS["fused"] = _COUNTS["stock"] = _LEAN_COUNTS["lean"] = 0
        cls.forward = _make_forward(stock)
    if logger is not None:
        try:
            logger.info(
                "video.wan_fused: fused norm / modulation / gated-residual kernels installed"
            )
        except Exception:  # noqa: BLE001
            pass
    return True


def install_for_pipe(
    pipe: Any,
    dtype: Any,
    device: Any = "cuda",
    logger: Any = None,
) -> bool:
    """Per-load entry: install for an fp16 / bf16 Wan denoiser, otherwise make sure the stock forward is back."""
    dits = [getattr(pipe, name, None) for name in ("transformer", "transformer_2")]
    if not any(d is not None and type(d).__module__ == _MODULE for d in dits):
        uninstall()
        return False
    return install(dtype, device, logger)


def uninstall() -> None:
    """Restore the stock forward (idempotent)."""
    with _LOCK:
        stock = _STATE.pop("forward", None)
        cls = _STATE.pop("cls", None)
        for key in ("logger", "module", "attn_call"):
            _STATE.pop(key, None)
        _VERIFIED.clear()
        _VERIFY_OOM.clear()
        _VERIFY_OOM_NUMEL.clear()
        if stock is None or cls is None:
            return
        if getattr(cls.forward, "_unsloth_wan_fused", False):
            cls.forward = stock


def is_installed() -> bool:
    return "forward" in _STATE


def counts() -> dict:
    return dict(_COUNTS)


def lean_count() -> int:
    return int(_LEAN_COUNTS["lean"])
