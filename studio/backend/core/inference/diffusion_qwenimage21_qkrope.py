# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import threading
import weakref
from functools import lru_cache
from typing import Any, Optional

from .rocm_bf16 import is_rocm_torch
from .triton_closure_globals import publishes_closure_globals

QK_ROPE_ENV = "UNSLOTH_QWEN21_FUSED_QKROPE"
_NS = "unsloth_q21"
_OP_PACK = f"{_NS}::qk_norm_rope_pack"
_OP_QK = f"{_NS}::qk_norm_rope"
_MARK = "_unsloth_q21_qkrope"
_HEAD_DIM = 128
_ROWS = 16
_WARPS = 4

_LOCK = threading.Lock()
_VERDICTS: dict = {}
_ARMED: list = [()]
_MARKED: list = []
_PENDING: list = []
_ROPE: list = [None, None]
STATS = {"fused": 0, "stock": 0, "failed": 0}


def enabled() -> bool:
    return (os.environ.get(QK_ROPE_ENV) or "1").strip().lower() not in ("0", "off", "false", "no")


def _complex_rope(x: Any, freqs: Any) -> Any:
    import torch
    rotated = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    return torch.view_as_real(rotated * freqs.unsqueeze(1)).flatten(3).type_as(x)


def reference(
    q: Any,
    k: Any,
    v: Any,
    wq: Any,
    wk: Any,
    freqs: Any,
    cached_k: Any,
    cached_v: Any,
    eps_q: float,
    eps_k: float,
) -> tuple:
    import torch
    import torch.nn.functional as F

    if not freqs.is_complex():
        freqs = torch.view_as_complex(freqs.contiguous())
    d = q.shape[-1]
    qn = F.rms_norm(q, (d,), wq, eps_q).to(v.dtype)
    kn = F.rms_norm(k, (d,), wk, eps_k).to(v.dtype)
    qo = _complex_rope(qn, freqs)
    ko = _complex_rope(kn, freqs)
    if cached_k is not None:
        ko = torch.cat([cached_k, ko], dim = 1)
        v = torch.cat([cached_v, v], dim = 1)
    return qo.contiguous(), ko.contiguous(), v


@lru_cache(maxsize = None)
@publishes_closure_globals
def _kernel() -> Any:
    import triton
    import triton.language as tl

    try:
        from triton.language.extra import libdevice
    except Exception:  # noqa: BLE001
        from triton.language.extra.cuda import libdevice

    # match torch: rsqrtf, IEEE div by N, fp32 add of eps
    _rsqrt = libdevice.rsqrt
    _div = libdevice.div_rn
    _add = libdevice.add_rn

    # inline mul.rn: libdevice mul_rn flushes subnormals
    @triton.jit
    def _mul_rn(a, b):
        return tl.inline_asm_elementwise(
            "mul.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype = tl.float32, is_pure = True, pack = 1
        )

    @triton.jit
    def _normed(x_ptr, base, w_ptr, cols, partner, row_ok, eps, ROWS: tl.constexpr):
        odt = x_ptr.dtype.element_ty
        mask = row_ok[:, None]
        x = tl.load(x_ptr + base[:, None] + cols[None, :], mask = mask, other = 0.0).to(tl.float32)
        xp = tl.load(x_ptr + base[:, None] + partner[None, :], mask = mask, other = 0.0).to(tl.float32)
        # torch's order: lane l sums 4l..4l+3, then a 32-lane butterfly
        lane = tl.arange(0, 32)
        vptr = x_ptr + base[:, None] + 4 * lane[None, :]
        acc = tl.zeros([ROWS, 32], dtype = tl.float32)
        for j in tl.static_range(4):
            v = tl.load(vptr + j, mask = mask, other = 0.0).to(tl.float32)
            acc = acc + v * v
        total = tl.sum(acc, axis = 1)
        rstd = _rsqrt(_add(_div(total, 128.0), eps))
        w = tl.load(w_ptr + cols).to(tl.float32)
        wp = tl.load(w_ptr + partner).to(tl.float32)
        xn = (w[None, :] * (rstd[:, None] * x)).to(odt).to(tl.float32)
        pn = (wp[None, :] * (rstd[:, None] * xp)).to(odt).to(tl.float32)
        return xn, pn

    @triton.jit
    def _rope(xn, pn, fc, fp, even, EVEN_X: tl.constexpr, ODD_X: tl.constexpr):
        # "x" = fma(xn, q1, rn(p2 * q2)), "s" = fma(p2, q2, rn(xn * q1)); p2 = partner, negated on even lanes
        q1 = tl.where(even, fc, fp)
        p2 = tl.where(even, -pn, pn)
        q2 = tl.where(even, fp, fc)
        fx = tl.fma(xn, q1, _mul_rn(p2, q2))
        fs = tl.fma(p2, q2, _mul_rn(xn, q1))
        if EVEN_X:
            e = fx
        else:
            e = fs
        if ODD_X:
            o = fx
        else:
            o = fs
        return tl.where(even, e, o)

    @triton.jit(do_not_specialize = ["n_rows", "n_heads", "seq", "prefix", "n_main", "n_pre_rows"])
    def _q21_qk_norm_rope_pack(
        q_ptr,
        k_ptr,
        v_ptr,
        wq_ptr,
        wk_ptr,
        f_ptr,
        kc_ptr,
        vc_ptr,
        qo_ptr,
        ko_ptr,
        vo_ptr,
        n_rows,
        n_heads,
        seq,
        prefix,
        n_main,
        n_pre_rows,
        q_sb,
        q_ss,
        q_sh,
        k_sb,
        k_ss,
        k_sh,
        v_sb,
        v_ss,
        v_sh,
        kc_sb,
        kc_ss,
        kc_sh,
        vc_sb,
        vc_ss,
        vc_sh,
        f_ss,
        eps_q,
        eps_k,
        ROWS: tl.constexpr,
        PACK: tl.constexpr,
        EVEN_X: tl.constexpr,
        ODD_X: tl.constexpr,
    ):
        odt = qo_ptr.dtype.element_ty
        pid = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, 128)
        total = prefix + seq
        if pid < n_main:
            rows = pid * ROWS + tl.arange(0, ROWS).to(tl.int64)
            row_ok = rows < n_rows
            mask = row_ok[:, None]
            h = rows % n_heads
            t = rows // n_heads
            s = t % seq
            b = t // seq
            partner = cols ^ 1
            even = ((cols % 2) == 0)[None, :]
            fc = tl.load(f_ptr + s[:, None] * f_ss + cols[None, :], mask = mask, other = 0.0)
            fp = tl.load(f_ptr + s[:, None] * f_ss + partner[None, :], mask = mask, other = 0.0)
            out_kv = (((b * total + prefix + s) * n_heads + h) * 128)[:, None] + cols[None, :]
            xn, pn = _normed(
                q_ptr, b * q_sb + s * q_ss + h * q_sh, wq_ptr, cols, partner, row_ok, eps_q, ROWS
            )
            y = _rope(xn, pn, fc, fp, even, EVEN_X, ODD_X)
            tl.store(qo_ptr + rows[:, None] * 128 + cols[None, :], y.to(odt), mask = mask)
            xn, pn = _normed(
                k_ptr, b * k_sb + s * k_ss + h * k_sh, wk_ptr, cols, partner, row_ok, eps_k, ROWS
            )
            y = _rope(xn, pn, fc, fp, even, EVEN_X, ODD_X)
            tl.store(ko_ptr + out_kv, y.to(odt), mask = mask)
            if PACK:
                vb = (b * v_sb + s * v_ss + h * v_sh)[:, None] + cols[None, :]
                tl.store(vo_ptr + out_kv, tl.load(v_ptr + vb, mask = mask), mask = mask)
        else:
            if PACK:
                rows = (pid - n_main) * ROWS + tl.arange(0, ROWS).to(tl.int64)
                row_ok = rows < n_pre_rows
                mask = row_ok[:, None]
                h = rows % n_heads
                t = rows // n_heads
                p = t % prefix
                b = t // prefix
                out_kv = (((b * total + p) * n_heads + h) * 128)[:, None] + cols[None, :]
                kb = (b * kc_sb + p * kc_ss + h * kc_sh)[:, None] + cols[None, :]
                vb = (b * vc_sb + p * vc_ss + h * vc_sh)[:, None] + cols[None, :]
                tl.store(ko_ptr + out_kv, tl.load(kc_ptr + kb, mask = mask), mask = mask)
                tl.store(vo_ptr + out_kv, tl.load(vc_ptr + vb, mask = mask), mask = mask)

    return _q21_qk_norm_rope_pack


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


def launch(
    q: Any,
    k: Any,
    v: Any,
    wq: Any,
    wk: Any,
    freqs_real: Any,
    cached_k: Any,
    cached_v: Any,
    eps_q: float,
    eps_k: float,
    fusion: tuple,
    rows: int = 0,
    warps: int = 0,
) -> tuple:
    import torch

    B, S, H, D = q.shape
    pack = cached_k is not None
    T = int(cached_k.shape[1]) if pack else 0
    qo = torch.empty((B, S, H, D), device = q.device, dtype = q.dtype)
    ko = torch.empty((B, T + S, H, D), device = q.device, dtype = q.dtype)
    vo = torch.empty((B, T + S, H, D), device = q.device, dtype = q.dtype) if pack else qo
    kc = cached_k if pack else k
    vc = cached_v if pack else v
    block = int(rows or _ROWS)
    n_rows = B * S * H
    n_main = _cdiv(n_rows, block)
    n_pre_rows = B * T * H
    grid = (n_main + _cdiv(n_pre_rows, block),)
    with torch.cuda.device(q.device):
        _kernel()[grid](
            q,
            k,
            v,
            wq,
            wk,
            freqs_real,
            kc,
            vc,
            qo,
            ko,
            vo,
            n_rows,
            H,
            S,
            T,
            n_main,
            n_pre_rows,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            v.stride(0),
            v.stride(1),
            v.stride(2),
            kc.stride(0),
            kc.stride(1),
            kc.stride(2),
            vc.stride(0),
            vc.stride(1),
            vc.stride(2),
            freqs_real.stride(0),
            float(eps_q),
            float(eps_k),
            ROWS = block,
            PACK = pack,
            EVEN_X = fusion[0] == "x",
            ODD_X = fusion[1] == "x",
            num_warps = int(warps or _WARPS),
        )
    return qo, ko, (vo if pack else v)


def _triton_available() -> bool:
    try:
        import triton  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


def _rows_ok(x: Any, like: Any) -> bool:
    return (
        x.dim() == 4
        and x.dtype == like.dtype
        and x.device == like.device
        and x.shape[0] == like.shape[0]
        and x.shape[2] == like.shape[2]
        and x.shape[3] == like.shape[3]
        and x.stride(3) == 1
    )


def eligible(
    q: Any,
    k: Any,
    v: Any,
    wq: Any,
    wk: Any,
    freqs: Any,
    cached_k: Any = None,
    cached_v: Any = None,
) -> bool:
    import torch

    if q.dim() != 4 or q.shape[-1] != _HEAD_DIM or q.dtype not in (torch.bfloat16, torch.float16):
        return False
    if (
        q.device.type != "cuda"
        or tuple(k.shape) != tuple(q.shape)
        or tuple(v.shape) != tuple(q.shape)
    ):
        return False
    if not all(_rows_ok(t, q) for t in (q, k, v)):
        return False
    for w in (wq, wk):
        if not torch.is_tensor(w) or tuple(w.shape) != (_HEAD_DIM,) or w.dtype != q.dtype:
            return False
        if w.device != q.device or w.stride(0) != 1:
            return False
    if not torch.is_tensor(freqs) or freqs.dtype != torch.complex64 or freqs.dim() != 2:
        return False
    if tuple(freqs.shape) != (q.shape[1], _HEAD_DIM // 2) or freqs.stride(1) != 1:
        return False
    if freqs.device != q.device:
        return False
    if (cached_k is None) != (cached_v is None):
        return False
    if cached_k is not None:
        if not (_rows_ok(cached_k, q) and _rows_ok(cached_v, q)):
            return False
        if cached_k.shape[1] != cached_v.shape[1]:
            return False
    if torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (q, k, v, wq, wk, freqs, cached_k, cached_v)
    ):
        return False
    return True


def _fusion_for(device: Any) -> Optional[tuple]:
    from . import diffusion_qwenimage21_rope as rope

    index = device.index
    if index not in rope._FUSION:
        rope._FUSION[index] = rope.probe_fusion(device)
    return rope._FUSION[index]


def _probe_inputs(device: Any, dtype: Any, seed: int) -> list:
    import torch

    g = torch.Generator(device = "cpu").manual_seed(seed)
    D = _HEAD_DIM
    out = []
    for batch, seq, heads, prefix, strided, shared in (
        (1, 257, 6, 37, True, False),
        (2, 96, 3, 21, True, True),
        (2, 64, 4, 0, False, False),
        (1, 33, 5, None, True, False),
    ):
        qkv = torch.randn(batch, seq, 3, heads, D, generator = g)
        scale = 10.0 ** torch.randint(-3, 4, (batch, seq, 3, heads, 1), generator = g).float()
        qkv.mul_(scale).add_(torch.randn(batch, seq, 3, heads, 1, generator = g) * scale * 0.5)
        qkv[..., :3] *= 40
        cap = torch.finfo(dtype).max / 8
        qkv.clamp_(-cap, cap)
        qkv = qkv.to(dtype).to(device)
        if strided:
            flat = qkv.flatten(2)
            q, k, v = (t.unflatten(-1, (heads, D)) for t in flat.chunk(3, dim = -1))
        else:
            q, k, v = (qkv[:, :, i].contiguous() for i in range(3))
        wq = (1 + 0.2 * torch.randn(D, generator = g)).to(dtype).to(device)
        wk = (1 + 0.2 * torch.randn(D, generator = g)).to(dtype).to(device)
        ang = torch.rand(seq, D // 2, generator = g, dtype = torch.float64) * 120 - 60
        freqs = torch.polar(torch.ones_like(ang), ang).to(torch.complex64).to(device)
        ck = cv = None
        if prefix is not None:
            rows = 1 if shared else batch
            ck = torch.randn(rows, prefix, heads, D, generator = g).to(dtype).to(device)
            cv = torch.randn(rows, prefix, heads, D, generator = g).to(dtype).to(device)
            if shared:
                ck, cv = ck.expand(batch, -1, -1, -1), cv.expand(batch, -1, -1, -1)
        eps = 1e-6 if seed % 2 else 1e-5
        out.append((q, k, v, wq, wk, freqs, ck, cv, eps))
    return out


def _check(device: Any, dtype: Any) -> dict:
    import torch

    fusion = _fusion_for(device)
    if fusion is None:
        return {"exact": False, "fusion": None, "why": "complex multiply is not a known fma form"}
    for seed in (11, 12, 13):
        for q, k, v, wq, wk, freqs, ck, cv, eps in _probe_inputs(device, dtype, seed):
            if not eligible(q, k, v, wq, wk, freqs, ck, cv):
                return {"exact": False, "fusion": fusion, "why": "probe layout not eligible"}
            ref = reference(q, k, v, wq, wk, freqs, ck, cv, eps, eps)
            try:
                got = launch(q, k, v, wq, wk, torch.view_as_real(freqs), ck, cv, eps, eps, fusion)
            except torch.OutOfMemoryError:
                raise
            except Exception as exc:  # noqa: BLE001
                return {
                    "exact": False,
                    "fusion": fusion,
                    "why": f"{type(exc).__name__}: {exc}"[:200],
                    "error": True,  # never persisted
                }
            for name, a, b in zip("qkv", got, ref):
                if tuple(a.shape) != tuple(b.shape) or not torch.equal(a, b):
                    return {
                        "exact": False,
                        "fusion": fusion,
                        "why": f"{name} differs (seed {seed})",
                    }
    return {"exact": True, "fusion": fusion, "why": ""}


def _capturing(device: Any) -> bool:
    import torch
    try:
        with torch.cuda.device(device):
            return bool(torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001
        return True


# Bump when the check changes in a way the source digest does not see.
_PERSIST_VERSION = 1


def _store() -> Any:
    from .diffusion_probe_cache import CardStore
    return CardStore(
        "qwenimage21_qkrope",
        ("diffusion_qwenimage21_qkrope.py", "diffusion_qwenimage21_rope.py"),
        extra = lambda: {"version": _PERSIST_VERSION},
    )


# ``_check`` verdicts per card across processes (card, driver, torch, Triton, env and both files in the key).
_STORE = _store()


def _stored(index: int, dtype: Any) -> Optional[dict]:
    found = _STORE.get(index, str(dtype).replace("torch.", ""))
    if not isinstance(found, dict) or not isinstance(found.get("exact"), bool):
        return None
    fusion = found.get("fusion")
    if fusion is not None and not (
        isinstance(fusion, list) and all(isinstance(f, str) for f in fusion)
    ):
        return None
    if found["exact"] and fusion is None:
        return None
    return {
        "exact": found["exact"],
        "fusion": None if fusion is None else tuple(fusion),
        "why": str(found.get("why") or ""),
        "persisted": True,
    }


def verdict(device: Any, dtype: Any) -> Optional[dict]:
    import torch

    index = device.index if device.index is not None else torch.cuda.current_device()
    key = (int(index), dtype)
    found = _VERDICTS.get(key)
    if found is not None:
        return found
    dev = torch.device("cuda", int(index))
    if _capturing(dev):
        return None
    with _LOCK:
        found = _VERDICTS.get(key)
        if found is None:
            found = _stored(int(index), dtype)
        if found is None:
            try:
                with torch.no_grad(), torch.inference_mode(False), torch.cuda.device(dev):
                    found = _check(dev, dtype)
                if not found.get("error"):
                    _STORE.put(
                        int(index),
                        str(dtype).replace("torch.", ""),
                        {
                            "exact": bool(found.get("exact")),
                            "fusion": None
                            if found.get("fusion") is None
                            else list(found["fusion"]),
                            "why": str(found.get("why") or "")[:200],
                        },
                    )
            except torch.OutOfMemoryError:
                return None
            except Exception as exc:  # noqa: BLE001
                found = {
                    "exact": False,
                    "fusion": None,
                    "why": f"{type(exc).__name__}: {exc}"[:200],
                }
            _VERDICTS[key] = found
    return found


def _impl(q, k, v, wq, wk, freqs_real, cached_k, cached_v, eps_q, eps_k) -> tuple:
    import torch

    out = None
    if q.is_cuda and not is_rocm_torch(torch) and _triton_available():
        found = verdict(q.device, q.dtype)
        if found is not None and found.get("exact"):
            try:
                out = launch(
                    q, k, v, wq, wk, freqs_real, cached_k, cached_v, eps_q, eps_k, found["fusion"]
                )
            except torch.OutOfMemoryError:
                raise
            except Exception:  # noqa: BLE001
                STATS["failed"] += 1
                out = None
    if out is not None:
        STATS["fused"] += 1
        return out
    STATS["stock"] += 1
    return reference(q, k, v, wq, wk, freqs_real, cached_k, cached_v, eps_q, eps_k)


@lru_cache(maxsize = None)
def register_ops() -> bool:
    import torch

    @torch.library.custom_op(
        _OP_PACK,
        mutates_args = (),
        schema = (
            "(Tensor q, Tensor k, Tensor v, Tensor wq, Tensor wk, Tensor freqs, Tensor cached_k, "
            "Tensor cached_v, float eps_q, float eps_k) -> (Tensor, Tensor, Tensor)"
        ),
    )
    def qk_norm_rope_pack(q, k, v, wq, wk, freqs, cached_k, cached_v, eps_q, eps_k):
        qo, ko, vo = _impl(q, k, v, wq, wk, freqs, cached_k, cached_v, eps_q, eps_k)
        return qo, ko, vo

    @qk_norm_rope_pack.register_fake
    def _q21_pack_fake(q, k, v, wq, wk, freqs, cached_k, cached_v, eps_q, eps_k):
        B, S, H, D = q.shape
        total = cached_k.shape[1] + S
        return (
            q.new_empty((B, S, H, D)),
            q.new_empty((B, total, H, D)),
            q.new_empty((B, total, H, D)),
        )

    @torch.library.custom_op(
        _OP_QK,
        mutates_args = (),
        schema = (
            "(Tensor q, Tensor k, Tensor wq, Tensor wk, Tensor freqs, float eps_q, float eps_k) -> (Tensor, Tensor)"
        ),
    )
    def qk_norm_rope(q, k, wq, wk, freqs, eps_q, eps_k):
        # k stands in for v: only shapes the launch, unread without a prefix
        qo, ko, _ = _impl(q, k, k, wq, wk, freqs, None, None, eps_q, eps_k)
        return qo, ko

    @qk_norm_rope.register_fake
    def _q21_qk_fake(q, k, wq, wk, freqs, eps_q, eps_k):
        return q.new_empty(q.shape), q.new_empty(q.shape)

    return True


def _norm_args(norm: Any) -> Optional[tuple]:
    weight = getattr(norm, "weight", None)
    eps = getattr(norm, "eps", None)
    if weight is None or getattr(norm, "bias", None) is not None or not isinstance(eps, float):
        return None
    return weight, eps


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


def prepare(
    attn, query, key, value, rotary_emb, layer_cache, kv_cache_mode, cache_write_slice
) -> Optional[tuple]:
    import torch

    if not _ARMED[0] or query.dtype not in _ARMED[0] or not attn.__dict__.get(_MARK, False):
        return None
    if rotary_emb is None or _hooked(attn.norm_q) or _hooked(attn.norm_k):
        return None
    from . import diffusion_qwenimage21_rope as q21_rope

    rope = getattr(_ROPE[0], "apply_rotary_emb_qwen", None)
    if rope is not _ROPE[1] and rope is not q21_rope._LIVE[0]:
        return None  # replaced after install: the stock body calls the replacement
    nq, nk = _norm_args(attn.norm_q), _norm_args(attn.norm_k)
    if nq is None or nk is None:
        return None
    cached_k = cached_v = None
    if layer_cache is not None and kv_cache_mode == "cached":
        cached_k, cached_v = layer_cache.get()
    elif layer_cache is not None and kv_cache_mode not in ("extract", None):
        return None
    if not eligible(query, key, value, nq[0], nk[0], rotary_emb, cached_k, cached_v):
        return None
    freqs = torch.view_as_real(rotary_emb.resolve_conj())
    if cached_k is not None:
        query, key, value = torch.ops.unsloth_q21.qk_norm_rope_pack(
            query, key, value, nq[0], nk[0], freqs, cached_k, cached_v, nq[1], nk[1]
        )
    else:
        query, key = torch.ops.unsloth_q21.qk_norm_rope(
            query, key, nq[0], nk[0], freqs, nq[1], nk[1]
        )
        if layer_cache is not None and kv_cache_mode == "extract" and cache_write_slice is not None:
            layer_cache.store(
                key[:, cache_write_slice].clone(),
                value[:, cache_write_slice].clone(),
            )
    return query, key, value, query.shape[1]


def wants(attn: Any, hidden_states: Any, rotary_emb: Any) -> bool:
    import torch

    if not _ARMED[0] or hidden_states.dtype not in _ARMED[0] or not attn.__dict__.get(_MARK, False):
        return False
    if not torch.is_tensor(rotary_emb) or rotary_emb.dim() != 2 or hidden_states.dim() != 3:
        return False
    if rotary_emb.shape[0] != hidden_states.shape[1] or not hidden_states.is_cuda:
        return False
    return not (torch.is_grad_enabled() and hidden_states.requires_grad)


def _rms_norm_semantics(norm: Any, device: Any, dtype: Any) -> bool:
    import torch
    import torch.nn.functional as F

    args = _norm_args(norm)
    if args is None or args[0].dtype != dtype or tuple(args[0].shape) != (_HEAD_DIM,):
        return False
    g = torch.Generator(device = "cpu").manual_seed(5)
    x = (torch.randn(2, 7, 3, _HEAD_DIM, generator = g) * 3).to(dtype).to(device)
    with torch.no_grad():
        return bool(torch.equal(norm(x), F.rms_norm(x, (_HEAD_DIM,), args[0], args[1])))


def _attention_modules(transformer: Any) -> list:
    return [m for m in transformer.modules() if type(m).__name__ == "QwenImage21Attention"]


def install_modules(transformer: Any, logger: Any = None) -> int:
    import torch

    if (
        not enabled()
        or not _triton_available()
        or is_rocm_torch(torch)
        or not torch.cuda.is_available()
    ):
        return 0
    modules = _attention_modules(transformer)
    if not modules:
        return 0
    from . import diffusion_qwenimage21_fused as q21f

    # The hook lives in the QKV helper, which fusion patches only on one resident card.
    if q21f.q21_convrot_fused_disabled() or not q21f._patch_prepare(logger, "qkrope"):
        if logger is not None:
            logger.info("diffusion.q21_qkrope: stock prologue kept (QKV helper differs)")
        return 0
    from diffusers.models.transformers import transformer_qwenimage21 as mod

    from . import diffusion_qwenimage21_rope as q21_rope

    rope = getattr(mod, "apply_rotary_emb_qwen", None)
    # Studio's wrapper by identity; else undecorated stock only (source_digest unwraps __wrapped__)
    if rope is not q21_rope._LIVE[0] and (
        getattr(rope, "__wrapped__", None) is not None
        or q21_rope._digest(rope) not in q21_rope._FINGERPRINTS["apply_rotary_emb_qwen"]
    ):
        rope = None
    register_ops()
    armed = set()
    marked = 0
    for attn in modules:
        weight = getattr(getattr(attn, "norm_q", None), "weight", None)
        if weight is None or weight.device.type != "cuda":
            continue
        dtype = weight.dtype
        found = verdict(weight.device, dtype)
        if not found or not found.get("exact"):
            continue
        if not (
            _rms_norm_semantics(attn.norm_q, weight.device, dtype)
            and _rms_norm_semantics(attn.norm_k, weight.device, dtype)
        ):
            continue
        attn.__dict__[_MARK] = True
        _MARKED.append(attn)
        armed.add(dtype)
        marked += 1
    with _LOCK:
        _ARMED[0] = tuple(sorted(set(_ARMED[0]) | armed, key = str))
        _ROPE[:] = [mod, rope]
        idle = not _ARMED[0]
    if idle:
        q21f.release_prepare("qkrope")
    if logger is not None:
        if marked:
            logger.info(
                "diffusion.q21_qkrope: q / k RMSNorm + RoPE + K / V pack in one kernel for %d attention module(s)",
                marked,
            )
        else:
            why = "; ".join(
                sorted({str(v.get("why")) for v in _VERDICTS.values() if not v.get("exact")})
            )
            logger.info(
                "diffusion.q21_qkrope: stock prologue kept (%s)", why or "norms are not F.rms_norm"
            )
    return marked


def install(
    transformer: Any,
    logger: Any = None,
    offload_active: bool = False,
) -> Any:
    if not enabled():
        uninstall()
        return 0
    if type(transformer).__name__ != "QwenImage21Transformer2DModel" or offload_active:
        return 0
    try:
        import torch
        if not torch.cuda.is_available() or is_rocm_torch(torch) or not _triton_available():
            return 0
    except Exception:  # noqa: BLE001
        return 0
    from .diffusion_int8_fused import resident_cuda_cards, run_on_first_call

    if resident_cuda_cards(transformer):
        return install_modules(transformer, logger)
    # One critical section: an uninstall between the hook and the _PENDING entry would miss the hook.
    with _LOCK:
        run_on_first_call(transformer, "q21_qkrope", lambda t: install_modules(t, logger))
        _PENDING.append(weakref.ref(transformer))
    return None


def uninstall() -> None:
    from .diffusion_int8_fused import cancel_first_call

    with _LOCK:
        while _PENDING:
            module = _PENDING.pop()()
            if module is not None:
                cancel_first_call(module, "q21_qkrope")
        _ARMED[0] = ()
        _ROPE[:] = [None, None]
        while _MARKED:
            attn = _MARKED.pop()
            attn.__dict__.pop(_MARK, None)
    from . import diffusion_qwenimage21_fused as q21f

    q21f.release_prepare("qkrope")


def engagement_stats() -> dict:
    return {
        **STATS,
        "armed": [str(d) for d in _ARMED[0]],
        "verdicts": {str(k): v for k, v in _VERDICTS.items()},
    }


__all__ = [
    "QK_ROPE_ENV",
    "STATS",
    "enabled",
    "eligible",
    "engagement_stats",
    "install",
    "install_modules",
    "launch",
    "prepare",
    "reference",
    "register_ops",
    "uninstall",
    "verdict",
]
