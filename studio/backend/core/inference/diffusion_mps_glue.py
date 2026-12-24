# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import inspect
import logging
import os
import threading
import weakref
from typing import Any, Callable, Optional

from .diffusion_autoopt.patches import source_digest
from .diffusion_compiling import is_compiling as _thread_compiling

MPS_GLUE_ENV = "UNSLOTH_DIFFUSION_MPS_GLUE"
# On by default: passed the fp32-reference LPIPS gate at n=48 on Apple M5.
MPS_GLUE_Q21_ENV = "UNSLOTH_DIFFUSION_MPS_GLUE_QWEN21"
MPS_GLUE_FLUX3_ENV = "UNSLOTH_DIFFUSION_MPS_GLUE_FLUX3"
MPS_GLUE_ZIMAGE_ENV = "UNSLOTH_DIFFUSION_MPS_GLUE_ZIMAGE"

_FLUX2_MODULE = "diffusers.models.transformers.transformer_flux2"
_Q21_MODULE = "diffusers.models.transformers.transformer_qwenimage21"
_FLUX3_MODULE = "diffusers.models.transformers.transformer_flux3"
_ZIMAGE_MODULE = "diffusers.models.transformers.transformer_z_image"
_FLUX2_CLASS = "Flux2Transformer2DModel"
_Q21_CLASS = "QwenImage21Transformer2DModel"
_FLUX3_CLASS = "Flux3Transformer2DModel"
_ZIMAGE_CLASS = "ZImageTransformer2DModel"

_FINGERPRINTS: dict[str, frozenset] = {
    "flux2.apply_rotary_emb": frozenset({"bc906783c8746f59"}),
    "flux2.Flux2TransformerBlock.forward": frozenset({"a87cbb93bf2fd084"}),
    "flux2.Flux2SingleTransformerBlock.forward": frozenset({"185b53d535ec7c3f"}),
    "q21._qwenimage21_prepare_qkv": frozenset({"574bacc8f355456d", "4c3830595aef56a0"}),
    "q21.QwenImage21TransformerBlock.forward": frozenset({"f2cdd58b41ad3441"}),
    "q21.QwenImage21TransformerBlock._modulate": frozenset({"3bf1998487634f22"}),
    "q21.apply_rotary_emb_qwen": frozenset({"ba81dd3fc907c23a"}),
    "q21.RMSNorm.forward": frozenset({"2633294611ed3bdf"}),
    "flux3.apply_rotary_emb": frozenset({"bc906783c8746f59"}),
    "flux3.Flux3AttnProcessor.__call__": frozenset({"e3282b2e03be05d8"}),
    "flux3.Flux3ModeTransformerBlock.forward": frozenset({"efcf2e51088ca685"}),
    "flux3.Flux3SingleTransformerBlock.forward": frozenset({"513fde718187d7f2"}),
    "zimage.ZSingleStreamAttnProcessor.__call__": frozenset({"c87f9c27d7df695f"}),
}

STATS = {"adaln": 0, "rope": 0, "qk_norm_rope": 0, "fallback": 0}

_LOCK = threading.RLock()
_INSTALLED: dict = {}
# [lib or None, error reason or None, compiled-and-checked flag]
_LIB: list = [None, None, False]
_FAILED = [False]
_PARAMS: dict = {}
_PARAMS_MAX = 512
_AUDITED: dict = {}

_MAX_ROW = 65536
_MAX_HEAD_DIM = 4096


def disabled() -> bool:
    return (os.environ.get(MPS_GLUE_ENV) or "").strip().lower() in ("0", "off", "false", "no")


def q21_enabled() -> bool:
    return (os.environ.get(MPS_GLUE_Q21_ENV) or "").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def flux3_enabled() -> bool:
    return (os.environ.get(MPS_GLUE_FLUX3_ENV) or "").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def zimage_enabled() -> bool:
    return (os.environ.get(MPS_GLUE_ZIMAGE_ENV) or "").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


def _log() -> logging.Logger:
    return logging.getLogger(__name__)


METAL_SRC = r"""
#include <metal_stdlib>
using namespace metal;

// LayerNorm (no affine) over the last dim, then * (1 + scale) [+ shift]; float32 inside, one rounding.
// One threadgroup per row of x viewed as [B, N, C] (row = b * N + n). out is contiguous [B * N, C].
// p: C, rows, N, x_sb, x_sn, scale_sb, scale_sn, shift_sb, shift_sn, has_shift (element strides; last dim stride 1).
template <typename T>
kernel void ln_mod(device const T* x [[buffer(0)]],
                   device const T* scale [[buffer(1)]],
                   device const T* shift [[buffer(2)]],
                   device T* out [[buffer(3)]],
                   device const long* p [[buffer(4)]],
                   device const float* epsp [[buffer(5)]],
                   uint row [[threadgroup_position_in_grid]],
                   uint tid [[thread_position_in_threadgroup]],
                   uint tgsize [[threads_per_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]],
                   uint nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float red[32];
    const long C = p[0];
    const long rows = p[1];
    const long N = p[2];
    if (long(row) >= rows) return;
    const long b = long(row) / N;
    const long n = long(row) - b * N;
    device const T* xr = x + b * p[3] + n * p[4];
    device const T* sc = scale + b * p[5] + n * p[6];
    device const T* sh = shift + b * p[7] + n * p[8];
    const bool has_shift = p[9] != 0;
    device T* o = out + long(row) * C;
    float s = 0.0f;
    for (long e = long(tid); e < C; e += long(tgsize)) s += float(xr[e]);
    s = simd_sum(s);
    if (lane == 0) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = 0.0f;
    for (uint i = 0; i < nsg; ++i) t += red[i];
    const float mean = t / float(C);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float q = 0.0f;
    for (long e = long(tid); e < C; e += long(tgsize)) { const float v = float(xr[e]) - mean; q += v * v; }
    q = simd_sum(q);
    if (lane == 0) red[sg] = q;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float qt = 0.0f;
    for (uint i = 0; i < nsg; ++i) qt += red[i];
    const float rstd = rsqrt(qt / float(C) + epsp[0]);
    for (long e = long(tid); e < C; e += long(tgsize)) {
        float v = (float(xr[e]) - mean) * rstd * (1.0f + float(sc[e]));
        if (has_shift) v += float(sh[e]);
        o[e] = T(v);
    }
}

// Interleaved RoPE (pair i = elements 2i, 2i+1) on rows of x [B, S, H, D] (row = (b * S + s) * H + h), optionally
// after an RMSNorm over D (norm 1: no weight, norm 2: float32 weight w[D]). One simdgroup per row; out is contiguous.
// mode 0: ta / tb = float32 cos / sin [S, D] (FLUX.2's repeat-interleaved real tables, row stride p[7] / p[8]).
// mode 1: ta = float32 view_as_real of a complex64 [S, D / 2] table (c, s pairs, row stride p[7]).
// p: D, H, S, rows, x_sb, x_ss, x_sh, ta_ss, tb_ss, mode, norm.
template <typename T>
kernel void rope(device const T* x [[buffer(0)]],
                 device const float* ta [[buffer(1)]],
                 device const float* tb [[buffer(2)]],
                 device const float* w [[buffer(3)]],
                 device T* out [[buffer(4)]],
                 device const long* p [[buffer(5)]],
                 device const float* epsp [[buffer(6)]],
                 uint tg [[threadgroup_position_in_grid]],
                 uint sg [[simdgroup_index_in_threadgroup]],
                 uint nsg [[simdgroups_per_threadgroup]],
                 uint lane [[thread_index_in_simdgroup]]) {
    const long D = p[0];
    const long H = p[1];
    const long S = p[2];
    const long rows = p[3];
    const long row = long(tg) * long(nsg) + long(sg);
    if (row >= rows) return;
    const long h = row % H;
    const long bs = row / H;
    const long s = bs % S;
    const long b = bs / S;
    device const T* xr = x + b * p[4] + s * p[5] + h * p[6];
    device T* o = out + row * D;
    const long mode = p[9];
    const long norm = p[10];
    float r = 1.0f;
    if (norm != 0) {
        float ss = 0.0f;
        for (long e = long(lane); e < D; e += 32) { const float v = float(xr[e]); ss += v * v; }
        r = rsqrt(simd_sum(ss) / float(D) + epsp[0]);
    }
    device const float* fa = ta + s * p[7];
    device const float* fb = tb + s * p[8];
    const long P = D / 2;
    for (long i = long(lane); i < P; i += 32) {
        float a = float(xr[2 * i]);
        float bb = float(xr[2 * i + 1]);
        if (norm != 0) {
            a *= r;
            bb *= r;
            if (norm == 2) { a *= w[2 * i]; bb *= w[2 * i + 1]; }
        }
        float re;
        float im;
        if (mode == 0) {
            re = a * fa[2 * i] - bb * fb[2 * i];
            im = bb * fa[2 * i + 1] + a * fb[2 * i + 1];
        } else {
            const float c = fa[2 * i];
            const float sn = fa[2 * i + 1];
            re = a * c - bb * sn;
            im = a * sn + bb * c;
        }
        o[2 * i] = T(re);
        o[2 * i + 1] = T(im);
    }
}

#define UNSLOTH_INST(T, N) \
template [[host_name("ln_mod_" #N)]] kernel void ln_mod<T>(device const T*, device const T*, device const T*, device T*, device const long*, device const float*, uint, uint, uint, uint, uint, uint); \
template [[host_name("rope_" #N)]] kernel void rope<T>(device const T*, device const float*, device const float*, device const float*, device T*, device const long*, device const float*, uint, uint, uint, uint);
UNSLOTH_INST(bfloat, bf16)
UNSLOTH_INST(half, f16)
UNSLOTH_INST(float, f32)
"""

_ROPE_ROWS_PER_GROUP = 8


def metal_available() -> bool:
    try:
        import torch
        return bool(torch.backends.mps.is_available()) and callable(
            getattr(getattr(torch, "mps", None), "compile_shader", None)
        )
    except Exception:  # noqa: BLE001
        return False


def _suffix(dtype: Any) -> Optional[str]:
    import torch
    return {torch.bfloat16: "bf16", torch.float16: "f16", torch.float32: "f32"}.get(dtype)


def _const(vals: tuple, dtype: Any, device: Any) -> Any:
    import torch

    key = (str(dtype), str(device), vals)
    t = _PARAMS.get(key)
    if t is None:
        if len(_PARAMS) >= _PARAMS_MAX:
            _PARAMS.clear()
        t = _PARAMS[key] = torch.tensor(vals, dtype = dtype, device = device)
    return t


def _launch_ln_mod(x: Any, scale: Any, shift: Any, eps: float) -> Any:
    """Needs stride(-1) == 1 on x and the expanded scale / shift: the kernel reads raw memory."""
    import torch

    B, N, C = x.shape
    out = torch.empty((B, N, C), dtype = x.dtype, device = x.device)
    rows = B * N
    sh = scale if shift is None else shift
    params = (
        C,
        rows,
        N,
        x.stride(0),
        x.stride(1),
        scale.stride(0),
        scale.stride(1),
        sh.stride(0),
        sh.stride(1),
        int(shift is not None),
    )
    tg = 256 if C >= 256 else 32 * max(1, min(8, (C + 31) // 32))
    fn = getattr(_LIB[0], "ln_mod_" + _suffix(x.dtype))
    fn(
        x,
        scale,
        sh,
        out,
        _const(params, torch.int64, x.device),
        _const((float(eps),), torch.float32, x.device),
        threads = rows * tg,
        group_size = tg,
    )
    return out


def _launch_rope(
    x: Any, ta: Any, tb: Any, ta_ss: int, tb_ss: int, mode: int, weight: Any, norm: int, eps: float
) -> Any:
    """Needs stride(-1) == 1 on x; the caller validates the tables (the kernel reads raw memory)."""
    import torch

    B, S, H, D = x.shape
    out = torch.empty((B, S, H, D), dtype = x.dtype, device = x.device)
    rows = B * S * H
    dummy = _const((0.0,), torch.float32, x.device)
    params = (D, H, S, rows, x.stride(0), x.stride(1), x.stride(2), ta_ss, tb_ss, mode, norm)
    groups = (rows + _ROPE_ROWS_PER_GROUP - 1) // _ROPE_ROWS_PER_GROUP
    fn = getattr(_LIB[0], "rope_" + _suffix(x.dtype))
    fn(
        x,
        ta,
        dummy if tb is None else tb,
        dummy if weight is None else weight,
        out,
        _const(params, torch.int64, x.device),
        _const((float(eps),), torch.float32, x.device),
        threads = groups * _ROPE_ROWS_PER_GROUP * 32,
        group_size = _ROPE_ROWS_PER_GROUP * 32,
    )
    return out


def _self_check() -> Optional[str]:
    import torch
    import torch.nn.functional as F

    dev = "mps"
    g = torch.Generator().manual_seed(0)
    for dtype, tol in ((torch.float32, 1e-4), (torch.bfloat16, 2e-2), (torch.float16, 4e-3)):
        base = torch.randn(2, 5, 80, generator = g).to(dev, dtype)
        x = base[:, 1:, 3:67]
        mod = (torch.randn(2, 1, 192, generator = g) * 0.3).to(dev, dtype)
        scale, shift = mod[..., 64:128], mod[..., 128:]
        got = _launch_ln_mod(x, scale.expand(x.shape), shift.expand(x.shape), 1e-6).float()
        ref = (1 + scale.float()) * F.layer_norm(x.float(), (64,), eps = 1e-6) + shift.float()
        if not torch.allclose(got, ref, rtol = tol, atol = tol):
            return f"ln_mod self-check mismatch ({dtype}, max {float((got - ref).abs().max()):.3g})"
        q = torch.randn(2, 3, 2, 4, 40, generator = g).to(dev, dtype)[:, :, 1, :, 4:36]
        ang = torch.rand(3, 16, generator = g) * 6.2831853
        cos = torch.cos(ang).repeat_interleave(2, -1).to(dev)
        sin = torch.sin(ang).repeat_interleave(2, -1).to(dev)
        qf = q.float()
        rot = torch.stack([-qf[..., 1::2], qf[..., 0::2]], -1).flatten(3)
        ref = qf * cos[None, :, None, :] + rot * sin[None, :, None, :]
        got = _launch_rope(q, cos, sin, cos.stride(0), sin.stride(0), 0, None, 0, 0.0).float()
        if not torch.allclose(got, ref, rtol = tol, atol = tol):
            return f"rope self-check mismatch ({dtype}, max {float((got - ref).abs().max()):.3g})"
        freqs = torch.polar(torch.ones_like(ang), ang).to(dev)
        w = (1 + 0.1 * torch.randn(32, generator = g)).to(dev)
        normed = qf * torch.rsqrt(qf.pow(2).mean(-1, keepdim = True) + 1e-6) * w
        rot = torch.stack([-normed[..., 1::2], normed[..., 0::2]], -1).flatten(3)
        ref = normed * cos[None, :, None, :] + rot * sin[None, :, None, :]
        got = _launch_rope(q, cos, sin, cos.stride(0), sin.stride(0), 0, w, 2, 1e-6).float()
        if not torch.allclose(got, ref, rtol = tol, atol = tol):
            return f"norm+real rope self-check mismatch ({dtype}, max {float((got - ref).abs().max()):.3g})"
        ref = torch.view_as_real(
            torch.view_as_complex(normed.reshape(*normed.shape[:-1], -1, 2).contiguous())
            * freqs[None, :, None, :]
        ).flatten(3)
        table = torch.view_as_real(freqs)
        got = _launch_rope(q, table, None, table.stride(0), 0, 1, w, 2, 1e-6).float()
        if not torch.allclose(got, ref, rtol = tol, atol = tol):
            return (
                f"norm+rope self-check mismatch ({dtype}, max {float((got - ref).abs().max()):.3g})"
            )
    return None


def _library() -> Any:
    if _LIB[2]:
        return _LIB[0]
    with _LOCK:
        if _LIB[2]:
            return _LIB[0]
        try:
            import torch
            _LIB[0] = torch.mps.compile_shader(METAL_SRC)
            why = _self_check()
        except Exception as exc:  # noqa: BLE001
            if _is_oom(exc):
                _LIB[0] = None
                return None  # OOM: retry on the next load; don't mark unavailable
            why = f"{type(exc).__name__}: {exc}"
        if why is not None:
            _LIB[0] = None
            _LIB[1] = why
            _log().warning(
                "diffusion.mps_glue: Metal glue kernels unavailable (%s); stock ops", why
            )
        _LIB[2] = True
    return _LIB[0]


def _is_oom(exc: BaseException) -> bool:
    import torch
    oom = getattr(torch, "OutOfMemoryError", None)
    return (oom is not None and isinstance(exc, oom)) or "out of memory" in str(exc).lower()


def _launch_failed(
    what: str,
    exc: BaseException,
    raise_oom: bool = False,
) -> None:
    if _is_oom(exc):
        # FLUX.3 re-raises (stock ops would allocate more on this device); no latch either way.
        if raise_oom:
            raise exc
        _log().info(
            "diffusion.mps_glue: %s launch ran out of memory; stock ops for this call", what
        )
        return
    _FAILED[0] = True
    _log().warning(
        "diffusion.mps_glue: %s launch failed (%s: %s); stock ops for the rest of this process",
        what,
        type(exc).__name__,
        exc,
    )


def _is_mps(t: Any) -> bool:
    return t.device.type == "mps"


def _modes() -> bool:
    """A torch function / dispatch mode is active (DeviceContext aside): raw shader writes are invisible to it."""
    import torch

    depth = getattr(torch._C, "_len_torch_dispatch_stack", None)
    if depth is not None and depth():
        return True
    on = getattr(torch._C, "_is_torch_function_mode_enabled", None)
    if on is None or not on():
        return False
    try:
        from torch.overrides import _get_current_function_mode_stack
        from torch.utils._device import DeviceContext
        return any(type(m) is not DeviceContext for m in _get_current_function_mode_stack())
    except Exception:  # noqa: BLE001
        return True


def _active(x: Any) -> bool:
    import torch

    if not _INSTALLED or _FAILED[0] or not torch.is_tensor(x) or not _is_mps(x):
        return False
    if _thread_compiling() or torch.jit.is_tracing() or type(x) is not torch.Tensor or _modes():
        return False
    # No autograd graph is recorded: trainable inputs would silently get no gradient.
    if torch.is_grad_enabled():
        return False
    try:
        if torch.is_autocast_enabled("mps"):
            return False
    except (TypeError, RuntimeError):
        pass
    return _suffix(x.dtype) is not None and _library() is not None


def _hooked(module: Any) -> bool:
    from torch.nn.modules import module as nn_module
    d = module.__dict__
    return bool(
        d.get("_forward_hooks")
        or d.get("_forward_pre_hooks")
        or "forward" in d
        or "_hf_hook" in d
        or "_diffusers_hook" in d
        or nn_module._global_forward_hooks
        or nn_module._global_forward_pre_hooks
    )


def _plain_layer_norm(norm: Any) -> Optional[float]:
    import torch

    if type(norm) is not torch.nn.LayerNorm or _hooked(norm):
        return None
    if getattr(norm, "weight", None) is not None or getattr(norm, "bias", None) is not None:
        return None
    if len(tuple(norm.normalized_shape)) != 1:
        return None
    return float(norm.eps)


def _mod_operand(t: Any, x: Any) -> Optional[Any]:
    import torch

    if not torch.is_tensor(t) or t.dtype != x.dtype or t.device != x.device or t.dim() > 3:
        return None
    try:
        if torch.broadcast_shapes(tuple(t.shape), tuple(x.shape)) != tuple(x.shape):
            return None
        e = t.expand(x.shape)
    except RuntimeError:
        return None
    if e.stride(-1) != 1 and e.shape[-1] != 1:
        return None
    if e.shape[-1] == 1 and x.shape[-1] != 1:
        return None  # broadcast over C (stride 0): the kernel needs stride 1
    return e


def _fused_ln_mod(
    norm: Any,
    x: Any,
    scale: Any,
    shift: Any,
    raise_oom: bool = False,
) -> Optional[Any]:
    eps = _plain_layer_norm(norm)
    if (
        eps is None
        or x.dim() != 3
        or not _is_mps(x)
        or _suffix(x.dtype) is None
        or x.stride(-1) != 1
        or x.numel() == 0
    ):
        return None
    C = x.shape[-1]
    if C > _MAX_ROW or tuple(norm.normalized_shape) != (C,):
        return None
    sc = _mod_operand(scale, x)
    sh = None if shift is None else _mod_operand(shift, x)
    if sc is None or (shift is not None and sh is None):
        return None
    try:
        out = _launch_ln_mod(x, sc, sh, eps)
    except Exception as exc:  # noqa: BLE001
        _launch_failed("ln_mod", exc, raise_oom)
        return None
    STATS["adaln"] += 1
    return out


def _rope_input_ok(x: Any) -> bool:
    return (
        _is_mps(x)
        and _suffix(x.dtype) is not None
        and x.dim() == 4
        and x.stride(-1) == 1
        and x.numel() > 0
        and x.shape[-1] % 2 == 0
        and x.shape[-1] <= _MAX_HEAD_DIM
    )


def _real_tables(x: Any, freqs_cis: Any) -> Optional[tuple]:
    import torch

    if not isinstance(freqs_cis, (tuple, list)) or len(freqs_cis) != 2:
        return None
    S, D = x.shape[1], x.shape[3]
    for f in freqs_cis:
        if (
            not torch.is_tensor(f)
            or f.dtype != torch.float32
            or f.device != x.device
            or tuple(f.shape) != (S, D)
            or f.stride(1) != 1
        ):
            return None
    return tuple(freqs_cis)


def _complex_table(x: Any, freqs: Any) -> Optional[Any]:
    import torch

    if (
        not torch.is_tensor(freqs)
        or freqs.dtype != torch.complex64
        or freqs.device != x.device
        or freqs.dim() != 2
        or tuple(freqs.shape) != (x.shape[1], x.shape[3] // 2)
        or freqs.stride(1) != 1
    ):
        return None
    table = torch.view_as_real(freqs.resolve_conj())
    if table.stride(1) != 2 or table.stride(2) != 1:
        return None
    return table


def _make_flux2_rope(prev: Callable) -> Callable:
    def apply_rotary_emb(
        x,
        freqs_cis,
        use_real: bool = True,
        use_real_unbind_dim: int = -1,
        sequence_dim: int = 2,
    ):
        if (
            use_real
            and use_real_unbind_dim == -1
            and sequence_dim == 1
            and _active(x)
            and _rope_input_ok(x)
        ):
            tables = _real_tables(x, freqs_cis)
            if tables is not None:
                cos, sin = tables
                try:
                    out = _launch_rope(x, cos, sin, cos.stride(0), sin.stride(0), 0, None, 0, 0.0)
                except Exception as exc:  # noqa: BLE001
                    _launch_failed("rope", exc)
                else:
                    STATS["rope"] += 1
                    return out
            STATS["fallback"] += 1
        return prev(
            x,
            freqs_cis,
            use_real = use_real,
            use_real_unbind_dim = use_real_unbind_dim,
            sequence_dim = sequence_dim,
        )

    apply_rotary_emb.__unsloth_mps_glue__ = True
    apply_rotary_emb.__wrapped_original__ = prev
    return apply_rotary_emb


def _addcmul_form(cls: type) -> bool:
    try:
        from . import diffusion_arch_patches as arch
    except Exception:  # noqa: BLE001
        return False
    fn = inspect.unwrap(cls.__dict__.get("forward"))
    code = getattr(fn, "__code__", None)
    return code is not None and code in (
        arch._flux2_double_forward.__code__,
        arch._flux2_single_forward.__code__,
    )


def _ln_mod(
    norm: Any,
    x: Any,
    scale: Any,
    shift: Any,
    addcmul: bool,
    raise_oom: bool = False,
) -> Any:
    out = _fused_ln_mod(norm, x, scale, shift, raise_oom)
    if out is not None:
        return out
    STATS["fallback"] += 1
    import torch

    if addcmul:
        return torch.addcmul(shift, norm(x), 1 + scale)
    return (1 + scale) * norm(x) + shift


def _residual(h: Any, gate: Any, y: Any, addcmul: bool) -> Any:
    import torch
    return torch.addcmul(h, gate, y) if addcmul else h + gate * y


def _make_flux2_double(prev: Callable, split: Callable, addcmul: bool) -> Callable:
    def forward(
        self,
        hidden_states,
        encoder_hidden_states,
        temb_mod_img,
        temb_mod_txt,
        image_rotary_emb = None,
        joint_attention_kwargs = None,
    ):
        if not _active(hidden_states):
            return prev(
                self,
                hidden_states,
                encoder_hidden_states,
                temb_mod_img,
                temb_mod_txt,
                image_rotary_emb = image_rotary_emb,
                joint_attention_kwargs = joint_attention_kwargs,
            )
        import torch

        joint_attention_kwargs = joint_attention_kwargs or {}
        (shift_msa, scale_msa, gate_msa), (shift_mlp, scale_mlp, gate_mlp) = split(temb_mod_img, 2)
        (c_shift_msa, c_scale_msa, c_gate_msa), (c_shift_mlp, c_scale_mlp, c_gate_mlp) = split(
            temb_mod_txt, 2
        )
        norm_hidden_states = _ln_mod(self.norm1, hidden_states, scale_msa, shift_msa, addcmul)
        norm_encoder_hidden_states = _ln_mod(
            self.norm1_context, encoder_hidden_states, c_scale_msa, c_shift_msa, addcmul
        )
        attn_output, context_attn_output = self.attn(
            hidden_states = norm_hidden_states,
            encoder_hidden_states = norm_encoder_hidden_states,
            image_rotary_emb = image_rotary_emb,
            **joint_attention_kwargs,
        )
        hidden_states = _residual(hidden_states, gate_msa, attn_output, addcmul)
        norm_hidden_states = _ln_mod(self.norm2, hidden_states, scale_mlp, shift_mlp, addcmul)
        ff_output = self.ff(norm_hidden_states)
        hidden_states = _residual(hidden_states, gate_mlp, ff_output, addcmul)
        encoder_hidden_states = _residual(
            encoder_hidden_states, c_gate_msa, context_attn_output, addcmul
        )
        norm_encoder_hidden_states = _ln_mod(
            self.norm2_context, encoder_hidden_states, c_scale_mlp, c_shift_mlp, addcmul
        )
        context_ff_output = self.ff_context(norm_encoder_hidden_states)
        encoder_hidden_states = _residual(
            encoder_hidden_states, c_gate_mlp, context_ff_output, addcmul
        )
        if encoder_hidden_states.dtype == torch.float16:
            encoder_hidden_states = encoder_hidden_states.clip(-65504, 65504)
        return encoder_hidden_states, hidden_states

    forward.__unsloth_mps_glue__ = True
    forward.__wrapped_original__ = prev
    return forward


def _make_flux2_single(prev: Callable, split: Callable, addcmul: bool) -> Callable:
    def forward(
        self,
        hidden_states,
        encoder_hidden_states,
        temb_mod,
        image_rotary_emb = None,
        joint_attention_kwargs = None,
        split_hidden_states = False,
        text_seq_len = None,
    ):
        if not _active(hidden_states):
            return prev(
                self,
                hidden_states,
                encoder_hidden_states,
                temb_mod,
                image_rotary_emb = image_rotary_emb,
                joint_attention_kwargs = joint_attention_kwargs,
                split_hidden_states = split_hidden_states,
                text_seq_len = text_seq_len,
            )
        import torch

        if encoder_hidden_states is not None:
            text_seq_len = encoder_hidden_states.shape[1]
            hidden_states = torch.cat([encoder_hidden_states, hidden_states], dim = 1)
        mod_shift, mod_scale, mod_gate = split(temb_mod, 1)[0]
        norm_hidden_states = _ln_mod(self.norm, hidden_states, mod_scale, mod_shift, addcmul)
        joint_attention_kwargs = joint_attention_kwargs or {}
        attn_output = self.attn(
            hidden_states = norm_hidden_states,
            image_rotary_emb = image_rotary_emb,
            **joint_attention_kwargs,
        )
        hidden_states = _residual(hidden_states, mod_gate, attn_output, addcmul)
        if hidden_states.dtype == torch.float16:
            hidden_states = hidden_states.clip(-65504, 65504)
        if split_hidden_states:
            encoder_hidden_states, hidden_states = (
                hidden_states[:, :text_seq_len],
                hidden_states[:, text_seq_len:],
            )
            return encoder_hidden_states, hidden_states
        return hidden_states

    forward.__unsloth_mps_glue__ = True
    forward.__wrapped_original__ = prev
    return forward


def _audited(key: str, fn: Any) -> bool:
    """Memoised source_digest(fn) in _FINGERPRINTS[key]: this runs on every q / k call."""
    memo = (key, fn)
    try:
        hit = _AUDITED.get(memo)
    except TypeError:
        return source_digest(fn) in _FINGERPRINTS[key]
    if hit is None:
        if len(_AUDITED) >= _PARAMS_MAX:
            _AUDITED.clear()
        hit = _AUDITED[memo] = source_digest(fn) in _FINGERPRINTS[key]
    return hit


def _stock_rmsnorm(norm: Any, mod: Any) -> bool:
    if type(norm) is not getattr(mod, "RMSNorm", None) or _hooked(norm):
        return False
    return _rmsnorm_class_ok(mod)


def _rmsnorm_class_ok(mod: Any) -> bool:
    cls = getattr(mod, "RMSNorm", None)
    if cls is None:
        return False
    forward = inspect.unwrap(cls.forward)
    if _audited("q21.RMSNorm.forward", forward):
        return True
    try:
        from .diffusion_eager_patches import _rmsnorm_forward
    except Exception:  # noqa: BLE001
        return False
    return getattr(forward, "__code__", None) is _rmsnorm_forward.__code__


def _rmsnorm_weight(norm: Any, x: Any) -> tuple:
    import torch

    if getattr(norm, "bias", None) is not None:
        return None, None
    weight = getattr(norm, "weight", None)
    D = x.shape[-1]
    if weight is None:
        return 1, None
    if tuple(weight.shape) != (D,) or weight.device != x.device:
        return None, None
    # Cached per module: a [D] cast per call would be one more launch per q / k.
    try:
        version = weight._version
    except RuntimeError:
        # Inference tensors have no version counter but can change in place: recast each call, don't cache
        return 2, weight.detach().to(torch.float32).contiguous()
    # A swapped-in storage can keep the address and version: key on the storage too.
    key = (
        id(weight),
        weakref.ref(weight.untyped_storage()),
        weight.data_ptr(),
        version,
        weight.dtype,
    )
    cached = norm.__dict__.get("_unsloth_mps_glue_w32")
    if cached is None or cached[0] != key:
        cached = (key, weight.detach().to(torch.float32).contiguous())
        norm.__dict__["_unsloth_mps_glue_w32"] = cached
    return 2, cached[1]


def _fused_norm_rope(x: Any, norm: Any, table: Any, mod: Any) -> Optional[Any]:
    if not _rope_input_ok(x) or not _stock_rmsnorm(norm, mod):
        return None
    mode, weight = _rmsnorm_weight(norm, x)
    if mode is None:
        return None
    try:
        out = _launch_rope(x, table, None, table.stride(0), 0, 1, weight, mode, float(norm.eps))
    except Exception as exc:  # noqa: BLE001
        _launch_failed("norm+rope", exc)
        return None
    STATS["qk_norm_rope"] += 1
    return out


def _stock_q21_rope(fn: Any) -> bool:
    """Stock apply_rotary_emb_qwen, or Studio's per-row wrapper while it is not armed."""
    if getattr(fn, "__unsloth_real_rope__", False):
        from . import diffusion_qwenimage21_rope as q21_rope
        return not q21_rope._ARMED[0]
    return _audited("q21.apply_rotary_emb_qwen", fn)


def _make_q21_prepare(mod: Any, stock: Callable) -> Callable:
    def _qwenimage21_prepare_qkv(
        attn, hidden_states, rotary_emb, layer_cache, kv_cache_mode, cache_write_slice
    ):
        if rotary_emb is None or not _active(hidden_states):
            return stock(
                attn, hidden_states, rotary_emb, layer_cache, kv_cache_mode, cache_write_slice
            )
        import torch

        query = attn.to_q(hidden_states)
        key = attn.to_k(hidden_states)
        value = attn.to_v(hidden_states)
        head_dim = attn.inner_dim // attn.heads
        query = query.unflatten(-1, (-1, head_dim))
        key = key.unflatten(-1, (-1, head_dim))
        value = value.unflatten(-1, (-1, head_dim))
        rope = mod.apply_rotary_emb_qwen  # read per call: Studio's per-row wrapper may replace it
        fused_q = fused_k = None
        table = _complex_table(query, rotary_emb)
        if (
            table is not None
            and query.dtype == value.dtype
            and key.dtype == value.dtype
            and _stock_q21_rope(rope)
            and _stock_rmsnorm(attn.norm_q, mod)
            and _stock_rmsnorm(attn.norm_k, mod)
        ):
            fused_q = _fused_norm_rope(query, attn.norm_q, table, mod)
            if fused_q is not None:
                fused_k = _fused_norm_rope(key, attn.norm_k, table, mod)
        if fused_k is None:
            STATS["fallback"] += 1
            query = rope(attn.norm_q(query).to(value.dtype), rotary_emb, use_real = False)
            key = rope(attn.norm_k(key).to(value.dtype), rotary_emb, use_real = False)
        else:
            query, key = fused_q, fused_k

        if layer_cache is not None:
            if kv_cache_mode == "extract" and cache_write_slice is not None:
                layer_cache.store(
                    key[:, cache_write_slice].clone(), value[:, cache_write_slice].clone()
                )
            elif kv_cache_mode == "cached":
                cached_k, cached_v = layer_cache.get()
                key = torch.cat([cached_k, key], dim = 1)
                value = torch.cat([cached_v, value], dim = 1)
        return query, key, value, query.shape[1]

    _qwenimage21_prepare_qkv.__unsloth_mps_glue__ = True
    _qwenimage21_prepare_qkv.__wrapped_original__ = stock
    return _qwenimage21_prepare_qkv


def _make_q21_block(mod: Any, prev: Callable) -> Callable:
    select = mod._select_modulation_rows

    def modulate(block, norm, x, mod_params, target_token_mask):
        scale, gate = mod_params.chunk(2, dim = -1)
        scale = select(scale, target_token_mask)
        out = _fused_ln_mod(norm, x, scale, None)
        if out is None:
            STATS["fallback"] += 1
            return block._modulate(norm(x), mod_params, target_token_mask)
        return out, select(gate, target_token_mask)

    def forward(
        self,
        hidden_states,
        modulation,
        rotary_emb = None,
        attention_mask = None,
        target_token_mask = None,
        layer_cache = None,
        kv_cache_mode = None,
        cache_write_slice = None,
        segments = None,
        key_valid = None,
    ):
        if not _active(hidden_states):
            return prev(
                self,
                hidden_states,
                modulation,
                rotary_emb = rotary_emb,
                attention_mask = attention_mask,
                target_token_mask = target_token_mask,
                layer_cache = layer_cache,
                kv_cache_mode = kv_cache_mode,
                cache_write_slice = cache_write_slice,
                segments = segments,
                key_valid = key_valid,
            )
        import torch

        mod1, mod2 = modulation.chunk(2, dim = -1)
        img_modulated, img_gate1 = modulate(
            self, self.img_norm1, hidden_states, mod1, target_token_mask
        )
        attn_output = self.attn(
            hidden_states = img_modulated,
            attention_mask = attention_mask,
            rotary_emb = rotary_emb,
            layer_cache = layer_cache,
            kv_cache_mode = kv_cache_mode,
            cache_write_slice = cache_write_slice,
            segments = segments,
            key_valid = key_valid,
        )
        hidden_states = hidden_states + img_gate1.tanh() * attn_output
        img_modulated2, img_gate2 = modulate(
            self, self.img_norm2, hidden_states, mod2, target_token_mask
        )
        hidden_states = hidden_states + img_gate2.tanh() * self.img_mlp(img_modulated2)
        if hidden_states.dtype == torch.float16:
            hidden_states = hidden_states.clip(-65504, 65504)
        return hidden_states

    forward.__unsloth_mps_glue__ = True
    forward.__wrapped_original__ = prev
    return forward


def _torch_rmsnorm(norm: Any, x: Any) -> Optional[tuple]:
    import torch

    cls = getattr(torch.nn, "RMSNorm", None)
    if cls is None or type(norm) is not cls or _hooked(norm):
        return None
    if getattr(cls.forward, "__module__", None) != cls.__module__:
        return None
    if tuple(norm.normalized_shape) != (x.shape[-1],):
        return None
    mode, weight = _rmsnorm_weight(norm, x)
    if mode is None:
        return None
    eps = norm.eps if norm.eps is not None else torch.finfo(torch.float32).eps
    return mode, weight, float(eps)


def _fused_norm_real_rope(x: Any, norm: Any, cos: Any, sin: Any) -> Optional[Any]:
    if not _rope_input_ok(x):
        return None
    got = _torch_rmsnorm(norm, x)
    if got is None:
        return None
    mode, weight, eps = got
    try:
        out = _launch_rope(x, cos, sin, cos.stride(0), sin.stride(0), 0, weight, mode, eps)
    except Exception as exc:  # noqa: BLE001
        _launch_failed("norm+rope", exc, raise_oom = True)
        return None
    STATS["qk_norm_rope"] += 1
    return out


def _zimage_tables(x: Any, freqs_cis: Any) -> Optional[list]:
    """Per batch row, the float32 (cos, sin) pair view of Z-Image's complex64 freqs_cis [B, S, D / 2], else None."""
    import torch

    if not torch.is_tensor(freqs_cis) or freqs_cis.dim() != 3 or freqs_cis.shape[0] != x.shape[0]:
        return None
    tables = []
    for b in range(x.shape[0]):
        table = _complex_table(x, freqs_cis[b])
        if table is None:
            return None
        tables.append(table)
    return tables


def _zimage_norm_rope(x: Any, norm: Any, tables: list, mod: Any) -> Optional[Any]:
    """RMSNorm over the head dim + Z-Image's complex RoPE in one launch per batch row (fp32 math, one rounding)."""
    import torch

    if x.shape[0] == 1:
        return _fused_norm_rope(x, norm, tables[0], mod)
    rows = []
    for b, table in enumerate(tables):
        out = _fused_norm_rope(x[b : b + 1], norm, table, mod)
        if out is None:
            return None
        rows.append(out)
    return torch.cat(rows, 0)


def _make_zimage_processor(mod: Any, prev: Callable) -> Callable:
    def __call__(
        self,
        attn,
        hidden_states,
        encoder_hidden_states = None,
        attention_mask = None,
        freqs_cis = None,
    ):
        if (
            freqs_cis is None
            or attn.norm_q is None
            or attn.norm_k is None
            or not _active(hidden_states)
            or not _stock_rmsnorm(attn.norm_q, mod)
            or not _stock_rmsnorm(attn.norm_k, mod)
        ):
            return prev(self, attn, hidden_states, encoder_hidden_states, attention_mask, freqs_cis)
        query = attn.to_q(hidden_states)
        key = attn.to_k(hidden_states)
        value = attn.to_v(hidden_states)
        query = query.unflatten(-1, (attn.heads, -1))
        key = key.unflatten(-1, (attn.heads, -1))
        value = value.unflatten(-1, (attn.heads, -1))
        fused_q = fused_k = None
        tables = _zimage_tables(query, freqs_cis)
        if tables is not None and query.dtype == key.dtype:
            fused_q = _zimage_norm_rope(query, attn.norm_q, tables, mod)
            if fused_q is not None:
                fused_k = _zimage_norm_rope(key, attn.norm_k, tables, mod)
        if fused_k is None:
            # Stock math (diffusers' Z-Image processor): RMSNorm, then the complex RoPE in float32.
            STATS["fallback"] += 1
            query, key = attn.norm_q(query), attn.norm_k(key)
            f = freqs_cis.unsqueeze(2)
            query = torch_view_rope(query, f)
            key = torch_view_rope(key, f)
        else:
            query, key = fused_q, fused_k
        dtype = query.dtype
        if attention_mask is not None and attention_mask.ndim == 2:
            attention_mask = attention_mask[:, None, None, :]
        # Looked up per call like stock: Studio reroutes the module's dispatch_attention_fn after install.
        hidden_states = mod.dispatch_attention_fn(
            query,
            key,
            value,
            attn_mask = attention_mask,
            dropout_p = 0.0,
            is_causal = False,
            backend = self._attention_backend,
            parallel_config = self._parallel_config,
        )
        hidden_states = hidden_states.flatten(2, 3).to(dtype)
        output = attn.to_out[0](hidden_states)
        if len(attn.to_out) > 1:
            output = attn.to_out[1](output)
        return output

    __call__.__unsloth_mps_glue__ = True
    __call__.__wrapped_original__ = prev
    return __call__


def torch_view_rope(x: Any, freqs: Any) -> Any:
    """diffusers' Z-Image apply_rotary_emb: x as complex pairs in float32 times freqs, cast back to x's dtype."""
    import torch

    xc = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    return torch.view_as_real(xc * freqs).flatten(3).type_as(x)


def _make_flux3_processor(mod: Any, prev: Callable) -> Callable:
    def __call__(
        self,
        attn,
        hidden_states,
        attention_mask = None,
        image_rotary_emb = None,
    ):
        if image_rotary_emb is None or not _active(hidden_states):
            return prev(self, attn, hidden_states, attention_mask, image_rotary_emb)
        query, key, value = mod._get_qkv_projections(attn, hidden_states)
        query = query.unflatten(-1, (attn.heads, -1))
        key = key.unflatten(-1, (attn.heads, -1))
        value = value.unflatten(-1, (attn.heads, -1))
        rope = mod.apply_rotary_emb  # read per call: another layer may replace it
        fused_q = fused_k = None
        tables = _real_tables(query, image_rotary_emb)
        if (
            tables is not None
            and query.dtype == value.dtype
            and key.dtype == value.dtype
            and _audited("flux3.apply_rotary_emb", rope)
        ):
            cos, sin = tables
            fused_q = _fused_norm_real_rope(query, attn.norm_q, cos, sin)
            if fused_q is not None:
                fused_k = _fused_norm_real_rope(key, attn.norm_k, cos, sin)
        if fused_k is None:
            fused_q = None  # free fused Q before stock's fp32 copies
            STATS["fallback"] += 1
            query = attn.norm_q(query.float())
            key = attn.norm_k(key.float())
            query = rope(query, image_rotary_emb, sequence_dim = 1)
            key = rope(key, image_rotary_emb, sequence_dim = 1)
            query, key = query.to(value.dtype), key.to(value.dtype)
        else:
            query, key = fused_q, fused_k
        hidden_states = mod.dispatch_attention_fn(
            query,
            key,
            value,
            attn_mask = attention_mask,
            backend = self._attention_backend,
            parallel_config = self._parallel_config,
        )
        hidden_states = hidden_states.flatten(2, 3)
        hidden_states = hidden_states.to(query.dtype)
        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)
        return hidden_states

    __call__.__unsloth_mps_glue__ = True
    __call__.__wrapped_original__ = prev
    return __call__


def _make_flux3_mode(prev: Callable) -> Callable:
    def forward(self, hidden_states, temb_mod, image_rotary_emb):
        if not _active(hidden_states):
            return prev(self, hidden_states, temb_mod, image_rotary_emb)
        import torch

        mod_shift, mod_scale, mod_gate = torch.chunk(temb_mod, 3, dim = -1)
        norm_hidden_states = _ln_mod(
            self.norm, hidden_states, mod_scale, mod_shift, False, raise_oom = True
        )
        attn_output = self.attn(hidden_states = norm_hidden_states, image_rotary_emb = image_rotary_emb)
        ff_output = self.ff(norm_hidden_states)
        return hidden_states + mod_gate * (attn_output + ff_output)

    forward.__unsloth_mps_glue__ = True
    forward.__wrapped_original__ = prev
    return forward


def _make_flux3_single(prev: Callable) -> Callable:
    def forward(
        self,
        hidden_states,
        encoder_hidden_states,
        temb_mod,
        temb_mod_context,
        image_rotary_emb,
        unsloth_cond_mod = None,
        unsloth_cond_span = None,
    ):
        spanned = unsloth_cond_mod is not None or unsloth_cond_span is not None
        if spanned or not _active(hidden_states):
            extra = (
                {"unsloth_cond_mod": unsloth_cond_mod, "unsloth_cond_span": unsloth_cond_span}
                if spanned
                else {}
            )
            return prev(
                self,
                hidden_states = hidden_states,
                encoder_hidden_states = encoder_hidden_states,
                temb_mod = temb_mod,
                temb_mod_context = temb_mod_context,
                image_rotary_emb = image_rotary_emb,
                **extra,
            )
        import torch

        mod_shift, mod_scale, mod_gate = torch.chunk(temb_mod, 3, dim = -1)
        c_mod_shift, c_mod_scale, c_mod_gate = torch.chunk(temb_mod_context, 3, dim = -1)
        norm_hidden_states = _ln_mod(
            self.norm, hidden_states, mod_scale, mod_shift, False, raise_oom = True
        )
        norm_encoder_hidden_states = _ln_mod(
            self.norm, encoder_hidden_states, c_mod_scale, c_mod_shift, False, raise_oom = True
        )
        combined = torch.cat([norm_encoder_hidden_states, norm_hidden_states], dim = 1)
        attn_output = self.attn(hidden_states = combined, image_rotary_emb = image_rotary_emb)
        ff_output = self.ff(combined)
        output = attn_output + ff_output
        context_output, content_output = torch.split(
            output, [encoder_hidden_states.shape[1], hidden_states.shape[1]], dim = 1
        )
        encoder_hidden_states = encoder_hidden_states + c_mod_gate * context_output
        hidden_states = hidden_states + mod_gate * content_output
        return encoder_hidden_states, hidden_states

    forward.__unsloth_mps_glue__ = True
    forward.__wrapped_original__ = prev
    return forward


def _span_stock(cls: type, current: Any) -> Optional[Any]:
    try:
        from . import diffusion_cond_blocks as cond
    except Exception:  # noqa: BLE001
        return None
    if getattr(current, "__code__", None) is not cond._flux3_span_single_forward.__code__:
        return None
    for klass in cls.__mro__:
        stock = cond._PATCHED_SINGLE.get(klass)
        if stock is not None:
            return stock
    return None


def _digest_ok(key: str, fn: Any) -> bool:
    return fn is not None and source_digest(fn) in _FINGERPRINTS[key]


def _set(key: str, owner: Any, attr: str, new: Any) -> None:
    current = owner.__dict__.get(attr) if isinstance(owner, type) else getattr(owner, attr)
    _INSTALLED[key] = (owner, attr, current)
    setattr(owner, attr, new)


def _ours(owner: Any, attr: str) -> bool:
    current = owner.__dict__.get(attr) if isinstance(owner, type) else getattr(owner, attr, None)
    return bool(getattr(current, "__unsloth_mps_glue__", False))


def _install_flux2(logger: Any) -> dict:
    from diffusers.models.transformers import transformer_flux2 as mod

    got = {"rope": False, "adaln": False}
    if _ours(mod, "apply_rotary_emb"):
        got["rope"] = True
    elif _digest_ok("flux2.apply_rotary_emb", mod.apply_rotary_emb):
        _set("flux2.rope", mod, "apply_rotary_emb", _make_flux2_rope(mod.apply_rotary_emb))
        got["rope"] = True
    split = mod.Flux2Modulation.split
    for key, cls, make in (
        ("flux2.Flux2TransformerBlock.forward", mod.Flux2TransformerBlock, _make_flux2_double),
        (
            "flux2.Flux2SingleTransformerBlock.forward",
            mod.Flux2SingleTransformerBlock,
            _make_flux2_single,
        ),
    ):
        if _ours(cls, "forward"):
            got["adaln"] = True
            continue
        current = cls.__dict__.get("forward")
        addcmul = _addcmul_form(cls)
        if current is None or not (addcmul or _digest_ok(key, current)):
            if logger is not None:
                logger.info("diffusion.mps_glue: %s differs from the audited source; kept", key)
            continue
        _set(key, cls, "forward", make(current, split, addcmul))
        got["adaln"] = True
    return got


def _install_q21(logger: Any) -> dict:
    from diffusers.models.transformers import transformer_qwenimage21 as mod

    got = {"adaln": False, "qk_norm_rope": False}
    if _ours(mod, "_qwenimage21_prepare_qkv"):
        got["qk_norm_rope"] = True
    elif _digest_ok(
        "q21._qwenimage21_prepare_qkv", mod._qwenimage21_prepare_qkv
    ) and _rmsnorm_class_ok(mod):
        _set(
            "q21.prepare",
            mod,
            "_qwenimage21_prepare_qkv",
            _make_q21_prepare(mod, mod._qwenimage21_prepare_qkv),
        )
        got["qk_norm_rope"] = True
    elif logger is not None:
        logger.info(
            "diffusion.mps_glue: Qwen-Image-2.1 q/k prepare differs from the audited source; kept"
        )
    cls = mod.QwenImage21TransformerBlock
    if _ours(cls, "forward"):
        got["adaln"] = True
    elif _digest_ok(
        "q21.QwenImage21TransformerBlock.forward", cls.__dict__.get("forward")
    ) and _digest_ok("q21.QwenImage21TransformerBlock._modulate", cls.__dict__.get("_modulate")):
        _set("q21.block", cls, "forward", _make_q21_block(mod, cls.__dict__["forward"]))
        got["adaln"] = True
    elif logger is not None:
        logger.info(
            "diffusion.mps_glue: Qwen-Image-2.1 block forward differs from the audited source; kept"
        )
    return got


def _install_flux3(logger: Any) -> dict:
    from diffusers.models.transformers import transformer_flux3 as mod

    got = {"adaln": False, "qk_norm_rope": False}
    proc = mod.Flux3AttnProcessor
    if _ours(proc, "__call__"):
        got["qk_norm_rope"] = True
    elif _digest_ok(
        "flux3.Flux3AttnProcessor.__call__", proc.__dict__.get("__call__")
    ) and _digest_ok("flux3.apply_rotary_emb", mod.apply_rotary_emb):
        _set(
            "flux3.processor",
            proc,
            "__call__",
            _make_flux3_processor(mod, proc.__dict__["__call__"]),
        )
        got["qk_norm_rope"] = True
    elif logger is not None:
        logger.info("diffusion.mps_glue: FLUX.3 attention differs from the audited source; kept")
    cls = mod.Flux3ModeTransformerBlock
    if _ours(cls, "forward"):
        got["adaln"] = True
    elif _digest_ok("flux3.Flux3ModeTransformerBlock.forward", cls.__dict__.get("forward")):
        _set("flux3.mode", cls, "forward", _make_flux3_mode(cls.__dict__["forward"]))
        got["adaln"] = True
    elif logger is not None:
        logger.info(
            "diffusion.mps_glue: FLUX.3 per-mode block differs from the audited source; kept"
        )
    cls = mod.Flux3SingleTransformerBlock
    current = cls.__dict__.get("forward")
    if _ours(cls, "forward"):
        got["adaln"] = True
    elif _digest_ok("flux3.Flux3SingleTransformerBlock.forward", current) or _digest_ok(
        "flux3.Flux3SingleTransformerBlock.forward", _span_stock(cls, current)
    ):
        _set("flux3.single", cls, "forward", _make_flux3_single(current))
        got["adaln"] = True
    elif logger is not None:
        logger.info("diffusion.mps_glue: FLUX.3 joint block differs from the audited source; kept")
    return got


def _install_zimage(logger: Any) -> dict:
    from diffusers.models.transformers import transformer_z_image as mod

    got = {"qk_norm_rope": False}
    proc = mod.ZSingleStreamAttnProcessor
    if _ours(proc, "__call__"):
        got["qk_norm_rope"] = True
    elif _digest_ok(
        "zimage.ZSingleStreamAttnProcessor.__call__", proc.__dict__.get("__call__")
    ) and _rmsnorm_class_ok(mod):
        _set(
            "zimage.processor",
            proc,
            "__call__",
            _make_zimage_processor(mod, proc.__dict__["__call__"]),
        )
        got["qk_norm_rope"] = True
    elif logger is not None:
        logger.info("diffusion.mps_glue: Z-Image attention differs from the audited source; kept")
    return got


def _explicit_off(speed_mode: Optional[str], explicit_off: Optional[bool]) -> bool:
    if explicit_off is not None:
        return bool(explicit_off)
    return str(speed_mode or "").strip().lower() == "off"


def install_for_pipe(
    pipe: Any,
    device: Any = None,
    speed_mode: Optional[str] = None,
    logger: Any = None,
    *,
    explicit_off: Optional[bool] = None,
) -> dict:
    """Install on an MPS load (else restore stock); returns {part: engaged}. Never raises."""
    transformer = getattr(pipe, "transformer", None)
    name = type(transformer).__name__
    module = type(transformer).__module__
    family = {
        (_FLUX2_CLASS, _FLUX2_MODULE): "flux2",
        (_Q21_CLASS, _Q21_MODULE): "q21",
        (_FLUX3_CLASS, _FLUX3_MODULE): "flux3",
        (_ZIMAGE_CLASS, _ZIMAGE_MODULE): "zimage",
    }.get((name, module))
    if (
        family is None
        or (family == "q21" and not q21_enabled())
        or (family == "flux3" and not flux3_enabled())
        or (family == "zimage" and not zimage_enabled())
        or disabled()
        or _explicit_off(speed_mode, explicit_off)
        or not str(device or "").startswith("mps")
        or not metal_available()
        or _library() is None
    ):
        uninstall()
        return {}
    with _LOCK:
        for key in [k for k in _INSTALLED if not k.startswith(family + ".")]:
            _restore(key)
        try:
            install = {
                "flux2": _install_flux2,
                "q21": _install_q21,
                "flux3": _install_flux3,
                "zimage": _install_zimage,
            }[family]
            got = install(logger)
        except Exception as exc:  # noqa: BLE001
            uninstall()
            if logger is not None:
                logger.warning("diffusion.mps_glue: install failed: %s", exc)
            return {}
    if logger is not None and any(got.values()):
        logger.info(
            "diffusion.mps_glue: fused Metal glue kernels installed (%s)",
            ", ".join(k for k, v in got.items() if v),
        )
    return got


def _restore(key: str) -> None:
    owner, attr, prev = _INSTALLED.pop(key)
    if not _ours(owner, attr):
        return  # another layer replaced it since; leave theirs
    if isinstance(owner, type) and prev is None:
        try:
            delattr(owner, attr)
        except AttributeError:
            pass
    else:
        setattr(owner, attr, prev)


def uninstall() -> None:
    with _LOCK:
        for key in reversed(list(_INSTALLED)):
            _restore(key)


def is_installed() -> bool:
    return bool(_INSTALLED)


def reset_stats() -> None:
    for k in STATS:
        STATS[k] = 0


def status() -> dict:
    return {
        "installed": sorted(_INSTALLED),
        "counts": dict(STATS),
        "kernels": None if not _LIB[2] else (_LIB[0] is not None),
        "reason": _LIB[1] or ("launch failed" if _FAILED[0] else None),
    }
