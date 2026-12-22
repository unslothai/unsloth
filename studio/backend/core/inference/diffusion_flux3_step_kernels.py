# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""FLUX.3 int8 ConvRot blocks with passes around the GEMMs fused into one kernel each (CUDA).

Per block today: norm + modulation, rotate + quantise, Q / K / V and MLP GEMMs, RMSNorm + RoPE, attention, SwiGLU +
rotate + quantise, two output GEMMs, residual. Each arrow between them is a bf16 tensor written and read back. Here:
  * ``pre``: LayerNorm, modulation, rotation and act quant in one launch (compiled by NVRTC at load);
  * ``qkv``: one GEMM for Q / K / V whose epilogue applies the RMSNorm and the RoPE (int8 GEMM wheel);
  * ``gate``: the MLP input GEMM's epilogue applies SwiGLU (int8 GEMM wheel); the rotation + act quant pass stays.
Weights are read as stored. Only batch 1, one modulation row per stream, no hooks / LoRA / mask; anything else runs
today's path. ``UNSLOTH_DIFFUSION_FLUX3_STEP_KERNELS=0`` turns all off, ``..._PRE`` / ``..._QKV`` / ``..._GATE`` one."""

from __future__ import annotations

import os
import threading
from functools import lru_cache
from typing import Any, Optional

ENV = "UNSLOTH_DIFFUSION_FLUX3_STEP_KERNELS"
LEVERS = ("pre", "qkv", "gate")
REC = "_unsloth_f3_step"
REC_QKV = REC + "_qkv"
GROUP = 256
DIM, HEAD = 3072, 128  # klein's widths: the ``pre`` kernel is built for them
_NS = "unsloth_studio"
_OFF = ("0", "off", "false", "no")
_EPS = 1e-6

# {capability: levers measured to win there}
ARCH: dict = {(8, 9): LEVERS}
# levers whose kernel is built ahead of time (diffusion_int8_cutlass's library, from version 1.0.2): its export
_EXPORT = {"qkv": "ui8_qkv_rope", "gate": "ui8_swiglu"}

CALLS = {name: [0] for name in LEVERS}
_FAILED: set = set()  # (device index, lever)
_LOCK = threading.Lock()


def _on(name: str) -> bool:
    return (os.environ.get(name) or "1").strip().lower() not in _OFF


def enabled(lever: str) -> bool:
    return _on(ENV) and _on(f"{ENV}_{lever.upper()}")


def _capability(index: int) -> tuple:
    import torch
    return tuple(torch.cuda.get_device_capability(index))


@lru_cache(maxsize = 1)
def _native() -> dict:
    """{lever: bound export} of the int8 GEMM library; empty without it or with one older than these kernels."""
    import ctypes as c
    from . import diffusion_int8_cutlass as cut

    lib, out = cut.library(), {}
    if lib is None or not all(hasattr(lib, name) for name in _EXPORT.values()):
        return out
    for lever, name in _EXPORT.items():
        fn = getattr(lib, name)
        fn.restype = c.c_int
        pointers = [c.c_void_p] * (8 if lever == "qkv" else 5)
        eps = [c.c_float] if lever == "qkv" else []
        fn.argtypes = [c.c_int, *pointers, *[c.c_int64] * 3, *eps, c.c_void_p]
        out[lever] = fn
    return out


def levers(index: int) -> tuple:
    """The levers this card runs."""
    table = ARCH.get(_capability(index)) or ()
    return tuple(
        v
        for v in LEVERS
        if v in table
        and enabled(v)
        and (index, v) not in _FAILED
        and (v not in _EXPORT or v in _native())
    )


def _launch_native(like: Any, lever: str, tensors: tuple, *scalars: Any) -> None:
    import torch
    from . import diffusion_int8_cutlass as cut

    index = like.device.index
    with torch.cuda.device(index):
        stream = torch.cuda.current_stream(index).cuda_stream
        family = cut.family(_capability(index))
        rc = _native()[lever](family, *(t.data_ptr() for t in tensors), *scalars, stream)
    if rc:
        raise RuntimeError(f"{_EXPORT[lever]}: status {rc}")


def _launch_pre(like: Any, m: int, tensors: tuple, scalars: tuple) -> None:
    import torch

    from . import diffusion_int8_attention_cuda as cuda
    from .diffusion_flux3_step_kernels_cuda import SOURCE

    index = like.device.index
    fn = cuda.load_module(index, _capability(index), SOURCE["pre"], ("i8x_pre",), {"RPB": 1})[
        "i8x_pre"
    ]
    values = tuple(0 if t is None else t.data_ptr() for t in tensors) + scalars
    with torch.cuda.device(index):
        fn.launch((m, 1), 96, values, 0, torch.cuda.current_stream(index).cuda_stream)


def _guarded(like: Any, lever: str, run: Any, reference: Any) -> Any:
    """``run()`` on a card whose lever holds, else (or once a launch failed) the torch reference."""
    index = like.device.index if like.is_cuda else None
    if index is not None and lever in levers(index):
        try:
            return run()
        except Exception as exc:  # noqa: BLE001
            from .diffusion_convrot_quant import _is_oom
            if _is_oom(exc):
                raise
            _FAILED.add((index, lever))
    return reference()


# ---- torch references: the fallback, the load-time check and the tests


def _bf(x: Any) -> Any:
    import torch
    return x.to(torch.bfloat16).float()


def _rotate(x: Any) -> Any:
    from .diffusion_convrot import build_convrot_hadamard
    h = build_convrot_hadamard(GROUP).to(device = x.device, dtype = x.dtype)
    return (x.reshape(x.shape[0], -1, GROUP) @ h).reshape(x.shape)


def _sums(codes: Any, weight: Any) -> Any:
    """Exact integer products as fp32: float64 holds every partial sum."""
    return (codes.double() @ weight.double().T).float()


def _row_quant(z: Any) -> tuple:
    """torchao Int8Tensor's symmetric per-row act quant of a bf16-valued ``z``, as ``rotq_h16`` computes it."""
    import torch

    scale = _bf(_bf(z.abs().amax(1) / 127.5).clamp_min(torch.finfo(torch.float32).eps))
    return (z * (1 / scale)[:, None]).round().clamp(-128, 127).to(torch.int8), scale


def pre_reference(ctx: Any, x: Any, cmod: Any, mod: Any) -> tuple:
    import torch
    import torch.nn.functional as F

    def stream(h, m):
        shift, scale, _ = m.float().chunk(3, dim = -1)
        # fp32 throughout: no worse than the compiled block, which rounds the result to bf16 before the rotation
        return (1 + scale) * F.layer_norm(h.float(), (h.shape[-1],), eps = _EPS) + shift

    rows = torch.cat([stream(h, m) for h, m in ((ctx, cmod), (x, mod)) if h is not None])
    return _row_quant(_rotate(rows))


def qkv_reference(
    codes: Any, xs: Any, w: Any, ws: Any, nq: Any, nk: Any, cos: Any, sin: Any
) -> Any:
    import torch
    import torch.nn.functional as F

    y = _bf(_bf(_sums(codes, w) * xs[:, None]) * ws.float()[None])
    d, hd = y.shape[1] // 3, cos.shape[-1]
    c, s = cos.float()[:, None], sin.float()[:, None]
    out = []
    for part, weight in ((y[:, :d], nq), (y[:, d : 2 * d], nk)):
        z = F.rms_norm(part.reshape(part.shape[0], -1, hd), (hd,), weight.float(), _EPS)
        turned = torch.stack([-z[..., 1::2], z[..., ::2]], -1).flatten(2)
        out.append((z * c + turned * s).flatten(1))
    return torch.cat([*out, y[:, 2 * d :]], 1).to(torch.bfloat16)


def gate_reference(codes: Any, xs: Any, w: Any, ws: Any) -> Any:
    import torch

    y = _bf(_bf(_sums(codes, w) * xs[:, None]) * ws.float()[None])
    gate, value = y.chunk(2, dim = -1)
    return (_bf(gate * torch.sigmoid(gate)) * value).to(torch.bfloat16)


# ---- op bodies


def _pre(ctx: Any, x: Any, cmod: Any, mod: Any) -> tuple:
    import torch
    from .diffusion_int8_attention_cuda import float_bits, int_bits

    CALLS["pre"][0] += 1

    def run():
        n, (m, d) = 0 if ctx is None else ctx.shape[0], x.shape
        codes = x.new_empty((n + m, d), dtype = torch.int8)
        xs = x.new_empty((n + m,), dtype = torch.float32)
        shift, scale, _ = mod.contiguous().chunk(3, dim = -1)
        cshift, cscale = (shift, scale) if ctx is None else cmod.contiguous().chunk(3, dim = -1)[:2]
        tensors = (ctx, x, cscale, cshift, scale, shift, codes, xs)
        scalars = (int_bits(n + m), int_bits(d), int_bits(n), float_bits(_EPS))
        _launch_pre(x, n + m, tensors, scalars)
        return codes, xs

    return _guarded(x, "pre", run, lambda: pre_reference(ctx, x, cmod, mod))


def _qkv(codes: Any, xs: Any, w: Any, ws: Any, nq: Any, nk: Any, cos: Any, sin: Any) -> Any:
    import torch

    CALLS["qkv"][0] += 1

    def run():
        (m, k), n = codes.shape, w.shape[0]
        out = codes.new_empty((m, n), dtype = torch.bfloat16)
        tensors = (codes, w, xs, ws, out, torch.cat([nq, nk]).float(), cos, sin)
        _launch_native(codes, "qkv", tensors, m, n, k, _EPS)
        return out

    return _guarded(codes, "qkv", run, lambda: qkv_reference(codes, xs, w, ws, nq, nk, cos, sin))


def _gate(codes: Any, xs: Any, w: Any, ws: Any) -> Any:
    import torch

    CALLS["gate"][0] += 1

    def run():
        (m, k), n = codes.shape, w.shape[0]
        out = codes.new_empty((m, n // 2), dtype = torch.bfloat16)
        _launch_native(codes, "gate", (codes, w, xs, ws, out), m, n, k)
        return out

    return _guarded(codes, "gate", run, lambda: gate_reference(codes, xs, w, ws))


@lru_cache(maxsize = 1)
def ops() -> Any:
    """The three ops, registered once: opaque to torch.compile, launched into a capturing CUDA graph like any kernel."""
    import torch

    op = torch.library.custom_op
    pre = op(
        f"{_NS}::flux3_pre",
        _pre,
        mutates_args = (),
        schema = "(Tensor? ctx, Tensor x, Tensor? cmod, Tensor mod) -> (Tensor, Tensor)",
    )
    qkv = op(
        f"{_NS}::flux3_qkv",
        _qkv,
        mutates_args = (),
        schema = "(Tensor codes, Tensor xs, Tensor w, Tensor ws, Tensor nq, Tensor nk, Tensor cos, Tensor sin) -> Tensor",
    )
    gate = op(
        f"{_NS}::flux3_gate",
        _gate,
        mutates_args = (),
        schema = "(Tensor codes, Tensor xs, Tensor w, Tensor ws) -> Tensor",
    )

    @pre.register_fake
    def _(ctx, x, cmod, mod):
        m = x.shape[0] + (0 if ctx is None else ctx.shape[0])
        return x.new_empty((m, x.shape[1]), dtype = torch.int8), x.new_empty(
            (m,), dtype = torch.float32
        )

    @qkv.register_fake
    def _(codes, xs, w, ws, nq, nk, cos, sin):
        return codes.new_empty((codes.shape[0], w.shape[0]), dtype = torch.bfloat16)

    @gate.register_fake
    def _(codes, xs, w, ws):
        return codes.new_empty((codes.shape[0], w.shape[0] // 2), dtype = torch.bfloat16)

    return getattr(torch.ops, _NS)


def bind_ops() -> None:
    """Resolve the ops before any trace: ``run`` reads plain globals (Dynamo cannot inline the registration)."""
    global _PRE_OP, _QKV_OP, _GATE_OP
    ns = ops()
    _PRE_OP, _QKV_OP, _GATE_OP = ns.flux3_pre, ns.flux3_qkv, ns.flux3_gate


_PRE_OP = _QKV_OP = _GATE_OP = None


# ---- the block


def _layers(block: Any) -> tuple:
    attn, ff = block.attn, block.ff
    return attn.to_q, attn.to_k, attn.to_v, ff.linear_in, ff.linear_out, attn.to_out[0]


def _plain_rec(linear: Any) -> Optional[tuple]:
    """A swapped rotated int8 Linear in torchao's fp32-scale form without a bias."""
    from . import diffusion_int8_gemm as gemm

    rec = gemm._swapped_rec(linear)
    if rec is None or rec[0] != "v2" or rec[1] != GROUP or not rec[2] or linear.bias is not None:
        return None
    return rec


def _klein_shaped(block: Any, weights: tuple) -> bool:
    attn = block.attn
    q, k, v, up, _, out = (tuple(w.shape) for w in weights)
    return (
        all(shape == (DIM, DIM) for shape in (q, k, v, out))
        and up[1] == DIM
        and up[0] % (2 * GROUP) == 0
        and attn.heads * HEAD == DIM
        and all(m.eps == _EPS for m in (block.norm, attn.norm_q, attn.norm_k))
    )


def _card(x: Any) -> bool:
    return x.is_cuda


def run(block: Any, ctx: Any, x: Any, cmod: Any, mod: Any, rope: Any) -> Optional[tuple]:
    """(text rows or None, image rows) after ``block``, or None for today's path. Traced: attribute reads only."""
    import torch

    from . import diffusion_int8_attention as i8
    from . import diffusion_int8_gemm as gemm
    from .diffusion_convrot_quant import convrot_act_quant
    from .diffusion_flux3_qk_rope import qk_norm_rope

    active = block.__dict__.get(REC)
    if (
        not active
        or x.dtype != torch.bfloat16
        or not _card(x)
        or x.shape[0] != 1
        or mod.shape[1] != 1
    ):
        return None
    if ctx is not None and (cmod.shape[1] != 1 or ctx.dtype != x.dtype):
        return None
    if torch.is_grad_enabled() and x.requires_grad:
        return None
    attn, recs = block.attn, [_plain_rec(m) for m in _layers(block)]
    if any(r is None for r in recs) or gemm._hooked(attn) or gemm._hooked(block.ff):
        return None
    proc = attn.processor
    tokens = x.shape[1] + (0 if ctx is None else ctx.shape[1])
    route = getattr(proc, "_unsloth_route", None)
    if route is None:
        return None
    route = route(tokens, device = x.device)
    if route is None or not route[1]:
        return None
    parts = [gemm._payload(r[0], r[3]) for r in recs]
    merged = block.__dict__[REC_QKV] if "qkv" in active else ()
    if any(w.device != x.device for w in (*merged, *(p[0] for p in parts))):
        return None
    (wq, sq), (wk, sk), (wv, sv), (wi, si), (wo, so), _ = parts
    c0, x0 = None if ctx is None else ctx[0], x[0]
    m0, m1 = None if cmod is None else cmod[0, 0], mod[0, 0]
    if "pre" in active:
        codes, xs = _PRE_OP(c0, x0, m0, m1)
    else:
        rows = []
        for h, m in ((ctx, cmod), (x, mod)):
            if h is not None:
                shift, scale, _ = m.chunk(3, dim = -1)
                rows.append((1 + scale) * block.norm(h) + shift)
        quant = convrot_act_quant(torch.cat(rows, dim = 1)[0], GROUP, True)
        if quant is None:
            return None
        codes, xs = quant
    cos, sin = rope
    if "qkv" in active:
        y = _QKV_OP(
            codes, xs, merged[0], merged[1], attn.norm_q.weight, attn.norm_k.weight, cos, sin
        )
        q, k, v = (t.unflatten(-1, (attn.heads, -1))[None] for t in y.chunk(3, dim = -1))
    else:
        dq = [
            gemm._OP_HANDLE(codes, w, xs, s, None).unflatten(-1, (attn.heads, -1))[None]
            for w, s in ((wq, sq), (wk, sk), (wv, sv))
        ]
        from diffusers.models.transformers import transformer_flux3 as f3

        q, k = qk_norm_rope(attn, dq[0], dq[1], dq[2].dtype, rope, f3.apply_rotary_emb)
        v = dq[2]
    mode = proc._unsloth_int8_sinks
    h = i8.int8_attention_call(q, k, v, mode) if mode else i8.int8_attention_call(q, k, v)
    h = h.flatten(2, 3)
    if "gate" in active:
        quant = convrot_act_quant(_GATE_OP(codes, xs, wi, si), GROUP, True)
        if quant is None:
            return None
        ff = gemm._OP_HANDLE(quant[0], wo, quant[1], so, None)[None]
    else:
        up = gemm._OP_HANDLE(codes, wi, xs, si, None)[None]
        half = up.shape[-1] // 2
        ff = gemm.producer_linear(block.ff.linear_out, None, up[..., :half], up[..., half:])
        if ff is None:
            ff = block.ff.linear_out(block.ff.act_fn(up))
    y = attn.to_out[0](h) + ff
    n = 0 if ctx is None else ctx.shape[1]
    image = x + mod.chunk(3, dim = -1)[2] * y[:, n:]
    return (None if ctx is None else ctx + cmod.chunk(3, dim = -1)[2] * y[:, :n]), image


def install(transformer: Any, logger: Any = None) -> int:
    """Mark the blocks whose Linears qualify; after the int8 swap and the Q / K / V merge, before compile. Idempotent."""
    import torch
    from . import diffusion_int8_gemm as gemm
    from .diffusion_int8_fused import resident_cuda_cards

    uninstall(transformer)
    if type(transformer).__name__ != "Flux3Transformer2DModel" or not _on(ENV):
        return 0
    cards = resident_cuda_cards(transformer)
    active = tuple(v for v in LEVERS if cards and all(v in levers(i) for i in cards))
    active = tuple(v for v in active if all(_check(i, v, logger) for i in cards))
    if not active:
        return 0
    bind_ops()
    from .diffusion_flux_convrot_fused import _QKV_ATTR

    count = 0
    for block in transformer.modules():
        if type(block).__name__ not in ("Flux3ModeTransformerBlock", "Flux3SingleTransformerBlock"):
            continue
        attn = getattr(block, "attn", None)
        if attn is None or getattr(attn, "fused_projections", False):
            continue
        recs = [_plain_rec(m) for m in _layers(block)]
        if any(r is None for r in recs):
            continue
        weights, scales = zip(*(gemm._payload(r[0], r[3]) for r in recs))
        if any(s.dtype != torch.float32 for s in scales) or not _klein_shaped(block, weights):
            continue
        mine = active
        if "qkv" in mine:
            held = attn.__dict__.get(_QKV_ATTR)
            merged = (
                held[3] if held else gemm.merge_payloads((attn.to_q, attn.to_k, attn.to_v), logger)
            )
            if merged is None:
                mine = tuple(v for v in mine if v != "qkv")
            else:
                block.__dict__[REC_QKV] = (merged[0], merged[1])
        if mine:
            block.__dict__[REC] = mine
            count += 1
    if logger is not None:
        logger.info("diffusion.flux3_step_kernels: %s on %d FLUX.3 blocks", "+".join(active), count)
    return count


def try_install(transformer: Any, logger: Any = None) -> int:
    try:
        return install(transformer, logger)
    except Exception as exc:  # noqa: BLE001 - optimisation only: today's kernels stay
        uninstall(transformer)
        if logger is not None:
            logger.info("diffusion.flux3_step_kernels: not installed (%s)", exc)
        return 0


def installed(transformer: Any) -> bool:
    return any(REC in m.__dict__ for m in transformer.modules())


def uninstall(transformer: Any) -> None:
    for block in transformer.modules():
        block.__dict__.pop(REC, None)
        block.__dict__.pop(REC_QKV, None)


_CHECKED: dict = {}


def _check(
    index: int,
    lever: str,
    logger: Any = None,
) -> bool:
    """The lever's kernels against their torch references on this card, once per process."""
    import torch

    key = (index, lever)
    if key in _CHECKED:
        return _CHECKED[key]
    with _LOCK, torch.no_grad():
        try:
            ok = _matches(torch.device("cuda", index), lever) and key not in _FAILED
        except Exception as exc:  # noqa: BLE001
            from .diffusion_convrot_quant import _is_oom

            if _is_oom(exc):
                return False  # not a verdict
            ok = False
            if logger is not None:
                logger.info(
                    "diffusion.flux3_step_kernels: %s off on cuda:%d (%s)", lever, index, exc
                )
        _CHECKED[key] = ok
    return ok


def _matches(dev: Any, lever: str) -> bool:
    import torch

    g = torch.Generator(device = dev).manual_seed(0)
    m, d, n = 141, 1024 * 3, 13  # rows and text rows that end inside a tile

    def codes(rows, cols):
        return torch.randint(-128, 128, (rows, cols), dtype = torch.int8, device = dev, generator = g)

    def real(
        *shape,
        scale = 1.0,
        dtype = torch.float32,
    ):
        return (torch.randn(shape, device = dev, generator = g) * scale).to(dtype)

    bf = torch.bfloat16
    c, xs = codes(m, d), real(m).abs() * 0.01 + 0.005
    ctx, x, cmod, mod = (
        real(n, d, dtype = bf),
        real(m - n, d, dtype = bf),
        real(3 * d, scale = 0.3, dtype = bf),
        real(3 * d, scale = 0.3, dtype = bf),
    )
    if lever == "pre":
        args = (ctx, x, cmod, mod)
        (q, s), (rq, rs) = _pre(*args), pre_reference(*args)
        off = (q.int() - rq.int()).abs()
        return bool(
            ((s - rs).abs() <= rs * 2**-7).all()
            and off.max() <= 2
            and (off > 0).float().mean() < 0.02
        )
    if lever == "qkv":
        ang = real(m, 64, scale = 3).repeat_interleave(2, 1)
        args = (
            c,
            xs,
            codes(3 * 512, d),
            real(3 * 512).abs() * 1e-4 + 1e-5,
            real(128) + 2,
            real(128) + 2,
            ang.cos(),
            ang.sin(),
        )
        y, r = _qkv(*args).float(), qkv_reference(*args).float()
        return bool((y - r).abs().max() <= r.abs().max() * 2**-7 and (y != r).float().mean() < 0.01)
    args = (c, xs, codes(2 * 512, d), real(2 * 512).abs() * 1e-4 + 1e-5)
    y, r = _gate(*args).float(), gate_reference(*args).float()
    return bool((y - r).abs().max() <= r.abs().max() * 2**-7 and (y != r).float().mean() < 0.01)


def call_counts() -> dict:
    return {k: v[0] for k, v in CALLS.items()}
