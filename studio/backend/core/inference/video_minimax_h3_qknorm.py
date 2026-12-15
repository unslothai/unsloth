# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Fused per-head q/k RMSNorm + partial RoPE, bit-identical to the stock eager chain. Off with ``UNSLOTH_H3_QK_ROPE=0``.

``fused`` reproduces torch's ``_fused_rms_norm`` row-kernel reduction order; ``rope`` keeps ``F.rms_norm`` and
fuses only the rotation. ``UNSLOTH_H3_QK_ROPE_MODE=fused|rope`` forces one. Unchecked shapes / alignments and a
first call during CUDA graph capture take the stock math. A passed form that loses its first race to the stock
chain keeps running while the race is timed again over the next seconds; stock is final only after every race
(``UNSLOTH_DIFFUSION_RACE_RECHECK=0``: the first race is final).

Rotation rounding: ``eager`` is diffusers' chain (each product and the sum rounded to the activation dtype);
``once`` is the MiniMax-H3 reference kernel's (the normed values and the rotation table in the activation dtype,
the rotation ``fma(x1, f01, x0 * f00)`` in float32, one rounding). The video and image denoisers take ``once``
(``UNSLOTH_H3_QK_ROPE_ROUNDING=eager`` restores the diffusers chain); every other caller keeps ``eager``.

ROCm (bf16, on unless ``UNSLOTH_H3_QK_ROPE_ROCM=0``): not held to bit-exact, a form passes within the float64-oracle bound.
"""

from __future__ import annotations

import copy
import os
import threading
from functools import lru_cache
from typing import Any, Optional

from .diffusion_flux2_rope import exact_rounding_ptx
from .rocm_bf16 import is_rocm_torch
from .triton_closure_globals import publishes_closure_globals
from .diffusion_probe_cache import (
    TRITON_KERNEL_ENVS,
    CardStore,
    RaceRecheck,
    race_clear,
    race_recheck_enabled,
)

QK_ROPE_ENV = "UNSLOTH_H3_QK_ROPE"
QK_ROPE_MODE_ENV = "UNSLOTH_H3_QK_ROPE_MODE"
QK_ROPE_BATCHED_ENV = "UNSLOTH_H3_QK_ROPE_BATCHED"
QK_ROPE_ROCM_ENV = "UNSLOTH_H3_QK_ROPE_ROCM"
_OP = "unsloth_h3::qk_norm_rope"
MODES = ("fused", "rope")
ROUNDING_EAGER = "eager"
ROUNDING_ONCE = "once"
ROUNDINGS = (ROUNDING_EAGER, ROUNDING_ONCE)
QK_ROPE_ROUNDING_ENV = "UNSLOTH_H3_QK_ROPE_ROUNDING"
_OP_ONCE = "unsloth_h3::qk_norm_rope_once"

_LOCK = threading.Lock()
_VERDICTS: dict = {}
_RECHECK = (
    RaceRecheck()
)  # keys whose exact forms lost the first race to stock: raced again before stock is final
_BATCH_VERDICTS: dict = {}
STATS = {"fused": 0, "rope": 0, "stock": 0, "once_fused": 0, "once_rope": 0, "once_stock": 0}
# Bump when the check changes in a way the source digest does not see.
_PERSIST_VERSION = 1
PERSIST_SOURCES = (
    "video_minimax_h3_qknorm.py",
    "diffusion_flux2_rope.py",
    "rocm_bf16.py",
    "triton_closure_globals.py",
)
_CHECK_ERRORS = [0]  # launch / JIT / timing failure in _check: the verdict is never stored
_FUSED_SLACK = 1.05


def qk_rope_enabled() -> bool:
    return (os.environ.get(QK_ROPE_ENV) or "1").strip().lower() not in ("0", "off", "false", "no")


def rocm_refused(torch: Any) -> bool:
    return is_rocm_torch(torch) and (os.environ.get(QK_ROPE_ROCM_ENV) or "1").strip().lower() in (
        "0",
        "off",
        "false",
        "no",
    )


def rocm_qk_rope_enabled() -> bool:
    try:
        import torch
        import triton
    except Exception:  # noqa: BLE001
        return False
    return (
        qk_rope_enabled()
        and is_rocm_torch(torch)
        and not rocm_refused(torch)
        and callable(getattr(triton, "jit", None))
    )


def qk_rope_batched_enabled() -> bool:
    """One launch for a ``B > 1`` batch (where its own device check passed); ``0`` keeps one launch per row."""
    return (os.environ.get(QK_ROPE_BATCHED_ENV) or "1").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def video_qk_rope_rounding() -> str:
    """The rotation rounding the video denoiser installs: the reference kernel's unless overridden."""
    value = (os.environ.get(QK_ROPE_ROUNDING_ENV) or ROUNDING_ONCE).strip().lower()
    return value if value in ROUNDINGS else ROUNDING_ONCE


def allowed_modes() -> tuple:
    value = (os.environ.get(QK_ROPE_MODE_ENV) or "auto").strip().lower()
    return (value,) if value in MODES else MODES


def reference_qk_norm_rope(
    x: Any,
    weight: Any,
    cos: Any,
    sin: Any,
    eps: float,
    rounding: str = ROUNDING_EAGER,
    exact: bool = False,
) -> Any:
    """The unfused math, contiguous: RMSNorm, then diffusers' ``_apply_rotary_emb`` (``eager``) or the reference
    kernel's single-rounding rotation (``once``; ``exact`` emulates its fma bit for bit, which the device check
    compares against, while the runtime fallback stays in float32)."""
    import torch.nn.functional as F

    normed = F.rms_norm(x, (x.shape[-1],), weight, eps)
    if rounding == ROUNDING_ONCE:
        return _reference_rope_once(normed, cos, sin, exact = exact)
    return _reference_rope(normed, cos, sin)


def _reference_rope(x: Any, cos: Any, sin: Any) -> Any:
    import torch

    rotary_dim = cos.shape[-1]
    xr = x[..., :rotary_dim]
    xp = x[..., rotary_dim:]
    cos = cos.to(x.dtype)[None, :, None, :]
    sin = sin.to(x.dtype)[None, :, None, :]
    x1, x2 = xr.chunk(2, dim = -1)
    rot = torch.cat((-x2, x1), dim = -1)
    xr = xr * cos + rot * sin
    return torch.cat((xr, xp), dim = -1).contiguous()


def _reference_rope_once(
    x: Any,
    cos: Any,
    sin: Any,
    exact: bool = False,
) -> Any:
    """Split-half rotation as the reference CUDA kernel computes it: table and inputs in ``x.dtype``, then per pair
    ``y0 = fma(x1, -sin, x0 * cos)`` and ``y1 = fma(x1, cos, x0 * sin)`` in float32, rounded once to ``x.dtype``.
    ``exact``: the fma through float64 (a float32 product fits in 48 bits). Otherwise ``addcmul`` in float32: the
    fallback where the kernel does not run, which can differ from the fma in the last float32 bit."""
    import torch

    rotary_dim = cos.shape[-1]
    half = rotary_dim // 2
    work = torch.float64 if exact and x.device.type != "mps" else torch.float32
    x0 = x[..., :half].float()
    x1 = x[..., half:rotary_dim].float()
    c = cos.to(x.dtype).float()[None, :, None, :]
    s = sin.to(x.dtype).float()[None, :, None, :]
    lo = torch.addcmul((x0 * c[..., :half]).to(work), x1.to(work), (-s[..., :half]).to(work))
    hi = torch.addcmul((x0 * s[..., half:]).to(work), x1.to(work), c[..., half:].to(work))
    # float64 -> float32 -> x.dtype: the fma's own float32 result, then the kernel's single store rounding
    return torch.cat(
        (lo.float().to(x.dtype), hi.float().to(x.dtype), x[..., rotary_dim:]), dim = -1
    ).contiguous()


@lru_cache(maxsize = None)
@publishes_closure_globals
def _kernels() -> Any:
    import triton
    import triton.language as tl

    try:
        from triton.language.extra import libdevice
    except Exception:  # noqa: BLE001 -- older Triton layout
        from triton.language.extra.cuda import libdevice

    # torch's row kernel: ::rsqrtf (MUFU), an IEEE division by N, an fp32 add of eps
    _rsqrt = libdevice.rsqrt
    if exact_rounding_ptx():
        _div = libdevice.div_rn
        _add = libdevice.add_rn
    else:
        # ROCm's libdevice lacks div_rn / add_rn; a plain fp32 add rounds to nearest with no product to contract into
        @triton.jit
        def _div(a, b):
            return tl.math.div_rn(a, b)

        @triton.jit
        def _add(a, b):
            return a + b

    # Explicit-rounding PTX: plain ops get contracted into one bf16 FMA (skips eager's per-product rounding),
    # and libdevice *_rn flushes subnormals.
    @triton.jit
    def _mul_rn(a, b):
        return tl.inline_asm_elementwise(
            "mul.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype = tl.float32, is_pure = True, pack = 1
        )

    @triton.jit
    def _add_rn(a, b):
        return tl.inline_asm_elementwise(
            "add.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype = tl.float32, is_pure = True, pack = 1
        )

    @triton.jit(do_not_specialize = ["n_rows", "n_heads"])
    def _qk_norm_rope_kernel(
        x_ptr,
        w_ptr,
        cos_ptr,
        sin_ptr,
        out_ptr,
        n_rows,
        n_heads,
        stride_s,
        stride_h,
        cos_stride,
        eps,
        D: tl.constexpr,  # head dim
        HALF: tl.constexpr,  # rotary dim // 2
        ROWS: tl.constexpr,  # (token, head) rows per program
        NORM: tl.constexpr,  # False: x is already normed (the stock norm ran), rotate only
        G: tl.constexpr,  # warps of torch's row kernel that hold data: max(1, D // 128)
        ONCE: tl.constexpr,  # True: the reference kernel's float32 fma rotation, one rounding
        TREE: tl.constexpr,
        RN: tl.constexpr,
    ):
        odt = out_ptr.dtype.element_ty
        pid = tl.program_id(0).to(tl.int64)
        rows = pid * ROWS + tl.arange(0, ROWS).to(tl.int64)
        row_ok = rows < n_rows
        s = rows // n_heads
        h = rows % n_heads
        cols = tl.arange(0, D)
        partner = tl.where(cols < HALF, cols + HALF, tl.where(cols < 2 * HALF, cols - HALF, cols))
        base = s * stride_s + h * stride_h
        mask = row_ok[:, None]
        x = tl.load(x_ptr + base[:, None] + cols[None, :], mask = mask, other = 0.0).to(tl.float32)
        xpart = tl.load(x_ptr + base[:, None] + partner[None, :], mask = mask, other = 0.0).to(
            tl.float32
        )
        if NORM:
            # torch's order: lane l of warp g sums elements 4(32g+l)..+3 with explicit adds (tl.sum may
            # reassociate), tl.sum folds the 32 lanes, then warps in order. The device check proves the layout.
            lane = tl.arange(0, 32)
            for g in tl.static_range(G):
                vec = 32 * g + lane
                vmask = row_ok[:, None] & (vec < D // 4)[None, :]
                vptr = x_ptr + base[:, None] + 4 * vec[None, :]
                acc = tl.zeros([ROWS, 32], dtype = tl.float32)
                for j in tl.static_range(4):
                    v = tl.load(vptr + j, mask = vmask, other = 0.0).to(tl.float32)
                    acc = (
                        acc + v * v
                    )  # a bf16 / fp16 square is exact in fp32: fma or not, the same sum
                if TREE:
                    # torch's warp shuffle tree: lane l adds lane l + 16, then l + 8, 4, 2, 1
                    lo, hi = tl.split(tl.permute(tl.reshape(acc, [ROWS, 2, 16]), [0, 2, 1]))
                    part = lo + hi
                    lo, hi = tl.split(tl.permute(tl.reshape(part, [ROWS, 2, 8]), [0, 2, 1]))
                    part = lo + hi
                    lo, hi = tl.split(tl.permute(tl.reshape(part, [ROWS, 2, 4]), [0, 2, 1]))
                    part = lo + hi
                    lo, hi = tl.split(tl.permute(tl.reshape(part, [ROWS, 2, 2]), [0, 2, 1]))
                    part = lo + hi
                    lo, hi = tl.split(tl.permute(tl.reshape(part, [ROWS, 2, 1]), [0, 2, 1]))
                    part = tl.reshape(lo + hi, [ROWS])
                    if g == 0:
                        total = part
                    else:
                        total = total + part
                else:
                    if g == 0:
                        total = tl.sum(acc, axis = 1)
                    else:
                        total = total + tl.sum(acc, axis = 1)
            rstd = _rsqrt(_add(_div(total, D * 1.0), eps))
            w = tl.load(w_ptr + cols).to(tl.float32)
            wpart = tl.load(w_ptr + partner).to(tl.float32)
            xn = (w[None, :] * (rstd[:, None] * x)).to(odt)
            pn = (wpart[None, :] * (rstd[:, None] * xpart)).to(odt)
        else:
            xn = x.to(odt)
            pn = xpart.to(odt)
        rot_cols = cols < 2 * HALF
        cmask = mask & rot_cols[None, :]
        c = tl.load(cos_ptr + s[:, None] * cos_stride + cols[None, :], mask = cmask, other = 0.0)
        sn = tl.load(sin_ptr + s[:, None] * cos_stride + cols[None, :], mask = cmask, other = 0.0)
        c = c.to(odt).to(tl.float32)
        sn = sn.to(odt).to(tl.float32)
        if ONCE:
            # reference kernel: y0 = fma(x1, -sin, x0 * cos), y1 = fma(x1, cos, x0 * sin), rounded once
            lo = (cols < HALF)[None, :]
            xf = xn.to(tl.float32)
            pf = pn.to(tl.float32)
            if RN:
                first = tl.where(lo, _mul_rn(xf, c), _mul_rn(pf, sn))
            else:
                first = tl.where(lo, xf * c, pf * sn)
            roped = tl.fma(tl.where(lo, pf, xf), tl.where(lo, -sn, c), first).to(odt)
        else:
            sign = tl.where(cols < HALF, -1.0, 1.0)
            if RN:
                a = _mul_rn(xn.to(tl.float32), c).to(odt).to(tl.float32)
                b = _mul_rn(pn.to(tl.float32) * sign[None, :], sn).to(odt).to(tl.float32)
                roped = _add_rn(a, b).to(odt)
            else:
                a = (xn.to(tl.float32) * c).to(odt).to(tl.float32)
                b = ((pn.to(tl.float32) * sign[None, :]) * sn).to(odt).to(tl.float32)
                roped = (a + b).to(odt)
        y = tl.where(rot_cols[None, :], roped, xn)
        tl.store(out_ptr + rows[:, None] * D + cols[None, :], y, mask = mask)

    @triton.jit(do_not_specialize = ["n_rows", "n_heads"])
    def _qk_norm_rope_batched_kernel(
        x_ptr,
        w_ptr,
        cos_ptr,
        sin_ptr,
        out_ptr,
        n_rows,
        n_heads,
        stride_s,
        stride_h,
        cos_stride,
        eps,
        stride_b,
        D: tl.constexpr,
        HALF: tl.constexpr,
        ROWS: tl.constexpr,
        NORM: tl.constexpr,
        G: tl.constexpr,
        ONCE: tl.constexpr,
        TREE: tl.constexpr,
        RN: tl.constexpr,
    ):
        # grid axis 1 is the batch row: the batch-1 kernel's (token, head) row math on that row's input and output
        bid = tl.program_id(1).to(tl.int64)
        _qk_norm_rope_kernel(
            x_ptr + bid * stride_b,
            w_ptr,
            cos_ptr,
            sin_ptr,
            out_ptr + bid * n_rows * D,
            n_rows,
            n_heads,
            stride_s,
            stride_h,
            cos_stride,
            eps,
            D,
            HALF,
            ROWS,
            NORM,
            G,
            ONCE,
            TREE,
            RN,
        )

    return _qk_norm_rope_kernel, _qk_norm_rope_batched_kernel


def _triton_ok(x: Any) -> bool:
    try:
        import torch

        if not x.is_cuda or rocm_refused(torch):
            return False
        import triton

        # a ``triton`` stub without ``jit`` (e.g. some Windows ROCm installs) is not Triton
        if not callable(getattr(triton, "jit", None)):
            return False
        # ROCm: bf16 only. gfx1151 fp16 misses the stock chain's double rounding (fp16 conversions fuse into
        # v_fma_mix*), and H3 runs bf16 there
        if x.dtype != torch.bfloat16 and is_rocm_torch(torch):
            return False
    except Exception:  # noqa: BLE001
        return False
    return (
        x.dim() == 4
        and x.dtype in (torch.bfloat16, torch.float16)
        and x.stride(-1) == 1
        and x.shape[0] == 1
        and x.shape[-1] in (64, 128, 256)
    )


_ROWS = 16
_WARPS = 4


def _build_args() -> dict:
    """NVIDIA: inline PTX rounding and tl.sum. ROCm (and the interpreter): plain ops, no FMA contraction."""
    rn = exact_rounding_ptx()
    if rn:
        return {"TREE": False, "RN": True}
    return {"TREE": True, "RN": False, "enable_fp_fusion": False}


def _launch(
    x: Any,
    weight: Any,
    cos: Any,
    sin: Any,
    eps: float,
    rows_per_program: int = 0,
    warps: int = 0,
    norm: bool = True,
    rounding: str = ROUNDING_EAGER,
) -> Any:
    """One launch: ``norm=True`` the fused form on raw ``x``, ``norm=False`` the rotation of an already-normed ``x``.
    A ``B > 1`` batch is one launch of the batched kernel (grid axis 1, one packed output); batch 1 launches the
    batch-1 kernel with its own arguments."""
    import torch

    batch, seq, heads, dim = x.shape
    half = cos.shape[-1] // 2
    out = torch.empty((batch, seq, heads, dim), device = x.device, dtype = x.dtype)
    cos = cos.contiguous()
    sin = sin.contiguous()
    rows = seq * heads
    block = int(rows_per_program or _ROWS)
    with torch.cuda.device(x.device):
        if batch > 1:
            # one launch over the batch: grid axis 1 is the batch row, x moves by its batch stride
            _kernels()[1][(triton_cdiv(rows, block), batch)](
                x,
                weight.contiguous() if norm else x,
                cos,
                sin,
                out,
                rows,
                heads,
                x.stride(1),
                x.stride(2),
                cos.stride(0),
                float(eps),
                x.stride(0),
                D = dim,
                HALF = half,
                ROWS = block,
                NORM = bool(norm),
                G = max(1, dim // 128),
                ONCE = rounding == ROUNDING_ONCE,
                num_warps = int(warps or _WARPS),
                **_build_args(),
            )
            return out
        _kernels()[0][(triton_cdiv(rows, block),)](
            x,
            weight.contiguous() if norm else x,
            cos,
            sin,
            out,
            rows,
            heads,
            x.stride(1),
            x.stride(2),
            cos.stride(0),
            float(eps),
            D = dim,
            HALF = half,
            ROWS = block,
            NORM = bool(norm),
            G = max(1, dim // 128),
            ONCE = rounding == ROUNDING_ONCE,
            num_warps = int(warps or _WARPS),
            **_build_args(),
        )
    return out


def triton_cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _supported_layout(x: Any, weight: Any, cos: Any) -> bool:
    return (
        cos.dim() == 2
        and cos.shape[0] == x.shape[1]
        and cos.shape[-1] % 2 == 0
        and cos.shape[-1] <= x.shape[-1]
        and weight is not None
        and weight.shape == (x.shape[-1],)
    )


def torch_fused_rms_norm_on_cuda() -> bool:
    """``F.rms_norm`` on CUDA runs ``_fused_rms_norm`` (the row kernel ``fused`` reproduces) on this torch."""
    try:
        import torch
        return bool(torch._C._dispatch_has_kernel_for_dispatch_key("aten::_fused_rms_norm", "CUDA"))
    except Exception:  # noqa: BLE001
        return False


def _fused_row_path(x: Any, weight: Any) -> bool:
    """Inputs hit torch's vectorized row kernel and the 16-byte-aligned specialization the device check proved."""
    align = 4 * x.element_size()
    if weight.dtype != x.dtype or weight.data_ptr() % align or not weight.is_contiguous():
        return False
    if x.data_ptr() % 16 or x.stride(1) % 16 or x.stride(2) % 16:
        return False
    return not (x.is_contiguous() and x.data_ptr() % align)


def _probe_inputs(device: Any, dtype: Any, dim: int, rot: int, seed: int) -> list:
    import torch

    g = torch.Generator(device = "cpu").manual_seed(seed)
    out = []
    for seq, heads, strided in ((257, 6, True), (64, 3, False)):
        if strided:
            qkv = torch.randn(1, seq, 3 * heads * dim, generator = g)
            base = qkv[..., : heads * dim].unflatten(-1, (heads, dim))
        else:
            base = torch.randn(1, seq, heads, dim, generator = g)
        # per-row scales from 1e-3 to 1e3, DC offsets, a few outliers: every rounding branch of the sum
        scale = 10.0 ** torch.randint(-3, 4, (1, seq, heads, 1), generator = g).float()
        base.mul_(scale).add_(torch.randn(1, seq, heads, 1, generator = g) * scale * 0.5)
        base[..., :3] *= 40
        # Keep fp16 probes finite (row scale 1e3 x outlier 40 passes 65504): an inf input makes NaN on both sides.
        cap = torch.finfo(dtype).max / 8
        base.clamp_(-cap, cap)
        if strided:
            qkv = qkv.to(dtype).to(device)
            x = qkv[..., : heads * dim].unflatten(-1, (heads, dim))
        else:
            x = base.to(dtype).to(device)
        w = (1 + 0.2 * torch.randn(dim, generator = g)).to(dtype).to(device)
        ang = torch.rand(seq, rot // 2, generator = g) * 60
        ang = torch.cat((ang, ang), dim = -1).to(device)
        out.append((x, w, ang.cos(), ang.sin(), 1e-5 if seed % 2 else 1e-6))
    return out


def _run_form(
    form: str,
    x: Any,
    w: Any,
    cos: Any,
    sin: Any,
    eps: float,
    rounding: str = ROUNDING_EAGER,
) -> Any:
    import torch.nn.functional as F

    if form == "fused":
        return _launch(x, w, cos, sin, eps, rounding = rounding)
    if form == "rope":
        return _launch(
            F.rms_norm(x, (x.shape[-1],), w, eps), w, cos, sin, eps, norm = False, rounding = rounding
        )
    return reference_qk_norm_rope(x, w, cos, sin, eps, rounding)


def _race_ms(
    form: str,
    x: Any,
    w: Any,
    cos: Any,
    sin: Any,
    eps: float,
    reps: int = 7,
    rounding: str = ROUNDING_EAGER,
) -> float:
    import torch

    for _ in range(2):
        _run_form(form, x, w, cos, sin, eps, rounding)
    times = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
        a.record()
        _run_form(form, x, w, cos, sin, eps, rounding)
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b))
    return sorted(times)[len(times) // 2]


def oracle_qk_norm_rope(x: Any, weight: Any, cos: Any, sin: Any, eps: float) -> Any:
    """The float64 math both roundings approximate; the table is rounded to ``x.dtype`` as both chains read it."""
    import torch

    xd = x.double()
    normed = xd * torch.rsqrt(xd.pow(2).mean(-1, keepdim = True) + eps) * weight.double()
    rotary_dim = cos.shape[-1]
    half = rotary_dim // 2
    c = cos.to(x.dtype).double()[None, :, None, :]
    s = sin.to(x.dtype).double()[None, :, None, :]
    x0 = normed[..., :half]
    x1 = normed[..., half:rotary_dim]
    lo = x0 * c[..., :half] - x1 * s[..., :half]
    hi = x1 * c[..., half:] + x0 * s[..., half:]
    return torch.cat((lo, hi, normed[..., rotary_dim:]), dim = -1)


def _oracle_errors(got: Any, ref: Any, x: Any, w: Any, cos: Any, sin: Any, eps: float) -> tuple:
    """(kernel, stock) worst error to the float64 oracle in rounding steps of ``x.dtype`` at each element's magnitude
    (floored at its row's RMS, so a cancelled sum is not held to its own tiny step); inf when ``got`` is not finite.
    Per element, not one global max-abs: the probe's 40x outlier columns would otherwise hide a wrong unit column."""
    import torch

    oracle = oracle_qk_norm_rope(x, w, cos, sin, eps)
    rms = oracle.pow(2).mean(-1, keepdim = True).sqrt()
    step = torch.finfo(x.dtype).eps * torch.maximum(oracle.abs(), rms).clamp_min(
        torch.finfo(x.dtype).tiny
    )
    err_ref = ((ref.double() - oracle).abs() / step).max().item()
    if not bool(torch.isfinite(got).all().item()):
        return float("inf"), err_ref
    return ((got.double() - oracle).abs() / step).max().item(), err_ref


def within_oracle(err_got: float, err_ref: float) -> bool:
    """ROCm's acceptance (errors in rounding steps): within 1.5x the stock chain's worst error plus one step."""
    return err_got <= err_ref * 1.5 + 1.0


def _check(
    device: Any,
    dtype: Any,
    dim: int,
    rot: int,
    rounding: str = ROUNDING_EAGER,
) -> dict:
    import torch

    tolerant = is_rocm_torch(torch)
    passed = {m: True for m in MODES}
    exact = {m: True for m in MODES}
    oracle = {m: [0.0, 0.0] for m in MODES}
    for seed in (11, 12, 13):
        for x, w, cos, sin, eps in _probe_inputs(device, dtype, dim, rot, seed):
            ref = reference_qk_norm_rope(x, w, cos, sin, eps, rounding, exact = True)
            for form in MODES:
                if not passed[form]:
                    continue
                if form == "fused" and not (
                    _fused_row_path(x, w) and torch_fused_rms_norm_on_cuda()
                ):
                    passed[form] = exact[form] = False
                    continue
                try:
                    got = _run_form(form, x, w, cos, sin, eps, rounding)
                except torch.OutOfMemoryError:
                    raise
                except Exception:  # noqa: BLE001 -- a JIT / launch failure keeps the stock math
                    got = None
                    _CHECK_ERRORS[0] += 1
                if got is None:
                    passed[form] = exact[form] = False
                elif not torch.equal(got, ref):
                    exact[form] = False
                    if tolerant:
                        err_got, err_ref = _oracle_errors(got, ref, x, w, cos, sin, eps)
                        oracle[form] = [
                            max(oracle[form][0], err_got),
                            max(oracle[form][1], err_ref),
                        ]
                        passed[form] = within_oracle(err_got, err_ref)
                    else:
                        passed[form] = False
    ms = {}
    if any(passed.values()):
        g = torch.Generator(device = "cpu").manual_seed(29)
        x = torch.randn(1, 2048, 24, dim, generator = g).to(dtype).to(device)
        w = (1 + 0.2 * torch.randn(dim, generator = g)).to(dtype).to(device)
        ang = (torch.rand(2048, rot // 2, generator = g) * 60).to(device)
        cos, sin = torch.cat((ang, ang), -1).cos(), torch.cat((ang, ang), -1).sin()
        for form in ("stock", *[m for m in MODES if passed[m]]):
            try:
                ms[form] = round(_race_ms(form, x, w, cos, sin, 1e-5, rounding = rounding), 5)
            except torch.OutOfMemoryError:
                raise
            except Exception:  # noqa: BLE001
                ms[form] = float("inf")
                _CHECK_ERRORS[0] += 1
    found = {**passed, "order": _pick_order(passed, ms), "ms": ms}
    if tolerant:
        found.update(exact = exact, oracle = oracle)
    return found


def _pick_order(passed: dict, ms: dict) -> list:
    order = sorted(
        (m for m in MODES if passed[m] and ms.get(m, float("inf")) < 0.98 * ms["stock"]), key = ms.get
    )
    # fused does strictly less work (rope adds an rms_norm launch): only a clear win on the small probe outranks it
    if "fused" in order and ms["fused"] <= _FUSED_SLACK * ms[order[0]]:
        order.remove("fused")
        order.insert(0, "fused")
    return order


def _persist_extra() -> dict:
    envs = (
        QK_ROPE_ENV,
        QK_ROPE_MODE_ENV,
        QK_ROPE_BATCHED_ENV,
        QK_ROPE_ROCM_ENV,
        QK_ROPE_ROUNDING_ENV,
        *TRITON_KERNEL_ENVS,
    )
    return {"version": _PERSIST_VERSION, "env": {k: os.environ.get(k) for k in envs}}


_STORE = CardStore("h3_qknorm", PERSIST_SOURCES, extra = _persist_extra)


def _race_settled(found: dict) -> bool:
    """Each race the pick read is clear: each form against stock, fused against rope x ``_FUSED_SLACK``."""
    ms = found.get("ms")
    passed = [m for m in MODES if found.get(m)]
    if not passed:
        return True
    if not isinstance(ms, dict) or not all(race_clear(ms.get(m), ms.get("stock")) for m in passed):
        return False
    order = found.get("order")
    if not isinstance(order, list):
        return False
    if "fused" in order and "rope" in order:
        return race_clear(ms["fused"], _FUSED_SLACK * ms["rope"])
    return True


def _stored(index: int, slot: str) -> Optional[dict]:
    got = _STORE.get(index, slot)
    if not isinstance(got, dict) or not all(isinstance(got.get(m), bool) for m in MODES):
        return None
    if not _race_settled(got):
        return None
    ms = got.get("ms")
    want = _pick_order(got, ms) if any(got[m] for m in MODES) else []
    if got.get("order") != want:
        return None
    return copy.deepcopy(got)


def _persisted_check(
    index: int, device: Any, dtype: Any, dim: int, rot: int, rounding: str
) -> dict:
    slot = f"{dtype}|{int(dim)}|{int(rot)}|{rounding}"
    try:
        found = _stored(index, slot)
    except Exception:  # noqa: BLE001 - a malformed stored entry is a miss
        found = None
    if found is None:
        errors = _CHECK_ERRORS[0]
        found = _check(device, dtype, dim, rot, rounding)
        if _CHECK_ERRORS[0] == errors and isinstance(found, dict):
            if _lost_exact(found) and race_recheck_enabled():
                # one race under host load is not trusted: the passed forms run until verdict() times them again
                return {**found, "order": _optimistic_order(found), "recheck": True}
            if _race_settled(found):
                _STORE.put(index, slot, found)
    return found


def _lost_exact(found: Any) -> bool:
    """A passed form with a finite time lost to the stock chain."""
    if not isinstance(found, dict):
        return False
    return _optimistic_order(found) != list(found.get("order") or [])


def _optimistic_order(found: dict) -> list:
    """The race order with stock left out: every passed form that timed, fused first unless rope clearly wins."""
    ms = found.get("ms")
    if not isinstance(ms, dict):
        return []
    return _pick_order({m: bool(found.get(m)) for m in MODES}, {**ms, "stock": float("inf")})


def _recheck(key: tuple, x: Any, found: dict) -> dict:
    """Race a provisional (lost-once) verdict again once due, outside a CUDA graph capture. A clear win of a
    passed form settles on the race order; a loss in every race settles on stock; either is then stored as usual."""
    import torch

    if not _RECHECK.due(key):
        return found
    with torch.cuda.device(x.device):
        if torch.cuda.is_current_stream_capturing():
            return found
        with _LOCK:
            found = _VERDICTS.get(key, found)
            if not (found.get("recheck") and _RECHECK.due(key)):
                return found
            index, dtype, dim, rot, rounding = key
            errors = _CHECK_ERRORS[0]
            try:
                again = _check(x.device, dtype, dim, rot, rounding)
            except torch.OutOfMemoryError:
                # the render must not die on an optional probe: the first race's order, never stored
                _RECHECK.clear(key)
                again = {k: v for k, v in found.items() if k != "recheck"}
                again["order"] = _pick_order(again, again["ms"])
                _VERDICTS[key] = again
                return again
            if _CHECK_ERRORS[0] != errors:
                _RECHECK.clear(
                    key
                )  # as a failed cold check: this verdict for the process, never stored
            elif _lost_exact(again) and _RECHECK.lost_again(key):
                again = {**again, "order": _optimistic_order(again), "recheck": True}
            else:
                _RECHECK.clear(key)
                if _race_settled(again):
                    _STORE.put(index, f"{dtype}|{int(dim)}|{int(rot)}|{rounding}", again)
            _VERDICTS[key] = again
            return again


def verdict(
    x: Any,
    rot: int,
    rounding: str = ROUNDING_EAGER,
) -> Optional[dict]:
    """``_check`` cached per (device, dtype, head dim, rotary dim, rounding); None while capturing a CUDA graph before
    it ran."""
    import torch

    index = x.device.index if x.device.index is not None else torch.cuda.current_device()
    key = (index, x.dtype, int(x.shape[-1]), int(rot), rounding)
    found = _VERDICTS.get(key)
    if found is not None:
        if _RECHECK and found.get("recheck"):
            return _recheck(key, x, found)
        return found
    # capture query reads the current device: ask on the operand's card
    with torch.cuda.device(x.device):
        if torch.cuda.is_current_stream_capturing():
            return None
    with _LOCK:
        if key not in _VERDICTS:
            with torch.cuda.device(x.device):
                found = _persisted_check(
                    index, x.device, x.dtype, int(x.shape[-1]), int(rot), rounding
                )
            if found.get("recheck") and not _RECHECK.arm(key):
                found = {k: v for k, v in found.items() if k != "recheck"}
                found["order"] = _pick_order(found, found["ms"])
            _VERDICTS[key] = found
    return _VERDICTS[key]


def _batch_probe_inputs(device: Any, dtype: Any, dim: int, rot: int, seed: int) -> list:
    """``_probe_inputs`` stacked three rows deep (a strided q/k/v slice and a contiguous tensor), rows scaled apart."""
    import torch

    out = []
    for x, w, cos, sin, eps in _probe_inputs("cpu", torch.float32, dim, rot, seed):
        seq, heads = int(x.shape[1]), int(x.shape[2])
        rows = torch.cat((x, x.flip(1) * 1e-2, -x * 7))
        cap = torch.finfo(dtype).max / 8
        rows.clamp_(-cap, cap)
        if x.is_contiguous():
            xb = rows.to(dtype).to(device)
        else:
            qkv = torch.randn(
                3, seq, 3 * heads * dim, generator = torch.Generator().manual_seed(seed)
            )
            qkv[..., : heads * dim] = rows.flatten(-2)
            xb = qkv.to(dtype).to(device)[..., : heads * dim].unflatten(-1, (heads, dim))
        out.append((xb, w.to(dtype).to(device), cos.to(device), sin.to(device), eps))
    return out


def _check_batch(device: Any, dtype: Any, dim: int, rot: int, form: str, rounding: str) -> bool:
    """``form`` on a whole batch in one launch equals its per-row launches (today's batched output), every row."""
    import torch

    ran = 0
    try:
        for seed in (31, 32):
            for x, w, cos, sin, eps in _batch_probe_inputs(device, dtype, dim, rot, seed):
                if form == "fused" and not (x.stride(0) % 16 == 0 and _fused_row_path(x[:1], w)):
                    continue
                rows = torch.cat(
                    [
                        _run_form(form, x[i : i + 1], w, cos, sin, eps, rounding)
                        for i in range(x.shape[0])
                    ]
                )
                got = _run_form(form, x, w, cos, sin, eps, rounding)
                # bytes, not values: torch.equal takes -0.0 for +0.0
                if (
                    got.shape != rows.shape
                    or got.dtype != rows.dtype
                    or not torch.equal(got.view(torch.uint8), rows.view(torch.uint8))
                ):
                    return False
                ran += 1
    except torch.OutOfMemoryError:
        raise
    except Exception:  # noqa: BLE001 -- a JIT / launch failure keeps the per-row launches
        return False
    return ran > 0


def _batch_key(x: Any, rot: int, form: str, rounding: str) -> tuple:
    import torch

    index = x.device.index
    if index is None:
        index = torch.cuda.current_device() if x.device.type == "cuda" else -1
    return (index, x.dtype, int(x.shape[-1]), int(rot), rounding, form)


def batch_verdict(
    x: Any,
    rot: int,
    form: str,
    rounding: str = ROUNDING_EAGER,
) -> Optional[bool]:
    """``_check_batch`` cached per (device, dtype, head dim, rotary dim, rounding, form): the batch-1 verdict proves
    only batch-1 launches. None while capturing a CUDA graph before it ran."""
    import torch

    if getattr(x.device, "type", None) != "cuda":
        return None
    key = _batch_key(x, rot, form, rounding)
    found = _BATCH_VERDICTS.get(key)
    if found is not None:
        return found
    with torch.cuda.device(x.device):
        if torch.cuda.is_current_stream_capturing():
            return None
    with _LOCK:
        if key not in _BATCH_VERDICTS:
            with torch.cuda.device(x.device):
                _BATCH_VERDICTS[key] = _check_batch(
                    x.device, x.dtype, int(x.shape[-1]), int(rot), form, rounding
                )
    return _BATCH_VERDICTS[key]


def _batch_mode(
    x: Any,
    weight: Any,
    cos: Any,
    rounding: str = ROUNDING_EAGER,
) -> Optional[str]:
    """The form every row of a ``B > 1`` batch takes on its own, when one launch over the batch is proven to equal
    those per-row launches; None keeps the per-row loop. Every row 16-byte aligned (base pointer and batch stride),
    else per row: rows of different alignment can take different forms, and the ``rope`` form's ``F.rms_norm`` picks
    its reduction by pointer alignment (a misaligned contiguous row would not reduce as the whole batch's copy does)."""
    if not qk_rope_batched_enabled() or x.dim() != 4 or x.stride(0) % 16 or x.data_ptr() % 16:
        return None
    mode = _mode(x[:1], weight, cos, rounding)
    if mode is None:
        return None
    if _BATCH_VERDICTS.get(_batch_key(x, int(cos.shape[-1]), mode, rounding)) is False:
        return None
    try:
        proven = batch_verdict(x, int(cos.shape[-1]), mode, rounding)
    except Exception as exc:  # noqa: BLE001 -- the check cannot run here: per-row launches
        import torch
        if isinstance(exc, torch.OutOfMemoryError):
            raise
        return None
    return mode if proven else None


def _mode(
    x: Any,
    weight: Any,
    cos: Any,
    rounding: str = ROUNDING_EAGER,
) -> Optional[str]:
    if not (_triton_ok(x) and _supported_layout(x, weight, cos)):
        return None
    passed = verdict(x, int(cos.shape[-1]), rounding)
    if not passed:
        return None
    allowed = allowed_modes()
    # a forced form (UNSLOTH_H3_QK_ROPE_MODE) runs whenever it is exact; otherwise the race order decides
    candidates = allowed if len(allowed) == 1 else passed.get("order", ())
    for form in candidates:
        if passed.get(form) and (form != "fused" or _fused_row_path(x, weight)):
            return form
    return None


def _launch_form(
    mode: str, x: Any, weight: Any, cos: Any, sin: Any, eps: float, rounding: str
) -> Any:
    """``mode``'s launch on ``x``; None when it fails (the caller keeps the slower exact path)."""
    import torch
    try:
        if mode == "fused":
            return _launch(x, weight, cos, sin, eps, rounding = rounding)
        import torch.nn.functional as F
        return _launch(
            F.rms_norm(x, (x.shape[-1],), weight, eps),
            weight,
            cos,
            sin,
            eps,
            norm = False,
            rounding = rounding,
        )
    except torch.OutOfMemoryError:
        raise
    except Exception:  # noqa: BLE001
        return None


def qk_norm_rope_impl(
    x: Any,
    weight: Any,
    cos: Any,
    sin: Any,
    eps: float,
    rounding: str = ROUNDING_EAGER,
) -> Any:
    """The exact Triton form the device check passed, the unfused math elsewhere."""
    import torch

    # a batch: one launch where its device check passed, else the kernel per row (never the unfused math there)
    if x.dim() == 4 and x.shape[0] > 1:
        mode = _batch_mode(x, weight, cos, rounding)
        if mode is not None:
            out = _launch_form(mode, x, weight, cos, sin, eps, rounding)
            if out is not None:
                STATS[("once_" if rounding == ROUNDING_ONCE else "") + mode] += int(x.shape[0])
                return out
            # latch the key off on a non-OOM failure, else every later q / k call retries the failing launch
            with _LOCK:
                _BATCH_VERDICTS[_batch_key(x, int(cos.shape[-1]), mode, rounding)] = False
        if _mode(x[:1], weight, cos, rounding) is not None:
            return torch.cat(
                [
                    qk_norm_rope_impl(x[i : i + 1], weight, cos, sin, eps, rounding)
                    for i in range(x.shape[0])
                ]
            )
    mode = _mode(x, weight, cos, rounding)
    try:
        if mode == "fused":
            out = _launch(x, weight, cos, sin, eps, rounding = rounding)
        elif mode == "rope":
            import torch.nn.functional as F
            out = _launch(
                F.rms_norm(x, (x.shape[-1],), weight, eps),
                weight,
                cos,
                sin,
                eps,
                norm = False,
                rounding = rounding,
            )
        else:
            out = None
    except torch.OutOfMemoryError:
        raise
    except Exception:  # noqa: BLE001 -- a failed launch keeps the stock math
        mode, out = None, None
    STATS[("once_" if rounding == ROUNDING_ONCE else "") + (mode or "stock")] += 1
    return out if out is not None else reference_qk_norm_rope(x, weight, cos, sin, eps, rounding)


@lru_cache(maxsize = None)
def qk_norm_rope_op() -> Any:
    """Registered once per process."""
    import torch

    # explicit schema: the annotations here are strings
    @torch.library.custom_op(
        _OP,
        mutates_args = (),
        schema = "(Tensor x, Tensor weight, Tensor cos, Tensor sin, float eps) -> Tensor",
    )
    def qk_norm_rope(x, weight, cos, sin, eps):
        return qk_norm_rope_impl(x, weight, cos, sin, eps)

    @qk_norm_rope.register_fake
    def _(x, weight, cos, sin, eps):
        return x.new_empty(x.shape)

    @torch.library.custom_op(
        _OP_ONCE,
        mutates_args = (),
        schema = "(Tensor x, Tensor weight, Tensor cos, Tensor sin, float eps) -> Tensor",
    )
    def qk_norm_rope_once(x, weight, cos, sin, eps):
        return qk_norm_rope_impl(x, weight, cos, sin, eps, ROUNDING_ONCE)

    @qk_norm_rope_once.register_fake
    def _(x, weight, cos, sin, eps):
        return x.new_empty(x.shape)

    return qk_norm_rope


def qk_norm_rope(x: Any, weight: Any, cos: Any, sin: Any, eps: float) -> Any:
    """Eager only: compiled code calls ``torch.ops.unsloth_h3.qk_norm_rope`` (dynamo graph-breaks in here)."""
    import torch

    qk_norm_rope_op()
    return torch.ops.unsloth_h3.qk_norm_rope(x, weight, cos, sin, eps)
