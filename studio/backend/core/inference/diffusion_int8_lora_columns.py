# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Baked LoRA as extra int8 GEMM columns, [W | B] [x ; s A x]; Ada (compute 8.9) only unless the env forces it."""

from __future__ import annotations

import logging
import math
import os
import types
import weakref
from functools import lru_cache
from typing import Any, Optional
from .triton_closure_globals import publishes_closure_globals

ENV = "UNSLOTH_DIFFUSION_INT8_LORA_COLUMNS"
REC = "_unsloth_lora_columns"
_NS = "unsloth_studio"
_OP_NAME = "int8_lora_codes"
_QUANT_OP_NAME = "int8_lora_rotq"
STEP = 64  # the native kernels take K in steps of 64
MAX_COPIES = 4
CAPS = ((8, 9),)
_CODES_RMS = 40.0
CALLS = [0]
# a column's ``index``: its strength in the low bits, the copies its rank is split into above them
_COUNT = 16
_OFF_CARDS: set = set()
# widened K -> the layer's own K, whose raced tile the GEMM keeps
WIDE_K: dict = {}
_WIDE_HELD: dict = {}


def _forget_width(widths: dict, held: dict, wide: int) -> None:
    held[wide] -= 1
    if not held[wide]:
        del held[wide], widths[wide]


def _hold_width(group: Any) -> None:
    """``WIDE_K`` for as long as ``group`` lives: the next model may have layers of that very K (3072 + 768 = Z-Image's)."""
    wide = group.k + group.width
    WIDE_K[wide] = group.k
    _WIDE_HELD[wide] = _WIDE_HELD.get(wide, 0) + 1
    weakref.finalize(group, _forget_width, WIDE_K, _WIDE_HELD, wide).atexit = False


def enabled() -> bool:
    return (os.environ.get(ENV) or "").strip().lower() not in ("0", "off", "false", "no")


def on_card(x: Any) -> bool:
    return x.is_cuda


def _measured(index: int) -> bool:
    if (os.environ.get(ENV) or "").strip().lower() in ("1", "on", "force", "true", "yes"):
        return True
    import torch
    return tuple(torch.cuda.get_device_capability(index)) in CAPS


class Group:
    def __init__(self, **kw: Any):
        self.__dict__.update(kw)


@lru_cache(maxsize = 1)
@publishes_closure_globals
def _kernel() -> Optional[types.SimpleNamespace]:
    try:
        import triton
        import triton.language as tl
        from triton.language.extra import libdevice
    except Exception:  # noqa: BLE001
        return None

    @triton.jit(do_not_specialize = ["M"])
    def lora_codes(
        a_ptr,
        q_ptr,
        beta_ptr,
        part_ptr,
        index_ptr,
        s_ptr,
        o_ptr,
        M,
        P,
        K,
        KW,
        SA,
        BLOCK_M: tl.constexpr,
        BLOCK_P: tl.constexpr,
        BLOCK_K: tl.constexpr,
        COPY: tl.constexpr,
    ):
        pid_p = tl.program_id(1)
        rows = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
        live = rows < M
        rm = tl.max_contiguous(tl.multiple_of(tl.where(live, rows, 0), BLOCK_M), BLOCK_M)
        cols = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        offs_k = tl.arange(0, BLOCK_K)
        a_ptrs = a_ptr + rm[:, None] * SA + offs_k[None, :]
        o_ptrs = o_ptr + rows[:, None] * KW + offs_k[None, :]
        q_ptrs = q_ptr + cols[None, :] * K + offs_k[:, None]
        acc = tl.zeros((BLOCK_M, BLOCK_P), dtype = tl.int32)
        for _ in range(0, K // BLOCK_K):
            a = tl.load(a_ptrs)
            if COPY:
                if pid_p == 0:
                    tl.store(o_ptrs, a, mask = live[:, None])
            acc = tl.dot(a, tl.load(q_ptrs), acc, out_dtype = tl.int32)
            a_ptrs += BLOCK_K
            q_ptrs += BLOCK_K
            o_ptrs += BLOCK_K
        index = tl.load(index_ptr + cols)
        scale = tl.load(beta_ptr + cols) * tl.load(s_ptr + (index & 0xFFFF))
        p = libdevice.rint(acc.to(tl.float32) * scale[None, :])
        split = (index >> 16).to(tl.float32)
        p = libdevice.floor((p + tl.load(part_ptr + cols)[None, :]) / split[None, :])
        p = tl.minimum(tl.maximum(p, -127.0), 127.0).to(tl.int8)
        tl.store(o_ptr + rows[:, None] * KW + K + cols[None, :], p, mask = live[:, None])

    return types.SimpleNamespace(triton = triton, lora_codes = lora_codes)


def reference(codes: Any, aq: Any, beta: Any, part: Any, index: Any, scales: Any) -> Any:
    import torch

    acc = (codes.double() @ aq.double().t()).float()
    p = (acc * (beta * scales[index & 0xFFFF])[None]).round()
    p = ((p + part[None]) / (index >> _COUNT)[None]).floor()
    return torch.cat([codes, p.clamp(-127, 127).to(torch.int8)], 1)


_TILE = (64, 128, 64, 4, 3)  # RTX 4070 Ti Super, 3072 x 128: 0.031 ms, with 128 rows 0.098


def _launch(
    codes: Any,
    aq: Any,
    beta: Any,
    part: Any,
    index: Any,
    scales: Any,
    tile: tuple = _TILE,
    out: Any = None,
) -> Any:
    import torch

    k = _kernel()
    (m, kk), pp = codes.shape, aq.shape[0]
    bm, bp, bk, warps, stages = tile
    bp = bp if pp % bp == 0 else STEP
    bk = bk if kk % bk == 0 else STEP
    copy = out is None
    if copy:
        out = codes.new_empty((m, kk + pp))
    with torch.cuda.device(codes.device):
        k.lora_codes[(k.triton.cdiv(m, bm), pp // bp)](
            codes,
            aq,
            beta,
            part,
            index,
            scales,
            out,
            m,
            pp,
            kk,
            kk + pp,
            codes.stride(0),
            BLOCK_M = bm,
            BLOCK_P = bp,
            BLOCK_K = bk,
            COPY = copy,
            num_warps = warps,
            num_stages = stages,
            enable_fp_fusion = False,
        )
    return out


def _run(
    codes: Any,
    aq: Any,
    beta: Any,
    part: Any,
    index: Any,
    scales: Any,
    copies: int,
    out: Any = None,
) -> Any:
    CALLS[0] += 1
    if not copies:
        if out is None:
            out = codes.new_empty((codes.shape[0], codes.shape[1] + aq.shape[0]))
            out[:, : codes.shape[1]] = codes
        out[:, codes.shape[1] :] = 0
        return out
    card = codes.device.index if codes.is_cuda else None
    if card is not None and card not in _OFF_CARDS and codes.shape[0]:
        try:
            return _launch(codes, aq, beta, part, index, scales, out = out)
        except Exception as exc:  # noqa: BLE001
            from .diffusion_convrot_quant import _is_oom

            if _is_oom(exc):
                raise
            _OFF_CARDS.add(card)
            logging.getLogger(__name__).warning(
                "diffusion.int8_lora_columns: the kernel failed on cuda:%d, slow path (%r)",
                card,
                exc,
            )
    return reference(codes, aq, beta, part, index, scales)


@lru_cache(maxsize = 1)
def _op() -> Any:
    try:
        import torch

        @torch.library.custom_op(
            f"{_NS}::{_OP_NAME}",
            mutates_args = (),
            schema = "(Tensor codes, Tensor aq, Tensor beta, Tensor part, Tensor index, Tensor scales, int copies) -> Tensor",
        )
        def _codes(codes, aq, beta, part, index, scales, copies):
            return _run(codes, aq, beta, part, index, scales, copies)

        @_codes.register_fake
        def _(codes, aq, beta, part, index, scales, copies):
            return codes.new_empty((codes.shape[0], codes.shape[1] + aq.shape[0]))
    except Exception:  # noqa: BLE001
        return None
    return getattr(getattr(torch.ops, _NS), _OP_NAME)


def _quant_run(
    act: int, x: Any, value: Any, prefix: Any, group: int, v2: bool, columns: tuple
) -> tuple:
    from . import diffusion_convrot_quant as rotq

    k, tail = columns[0].shape[1], columns[0].shape[0]
    if act < 0:
        q, s = rotq._rotq_run(x, group, v2, value, tail = tail)
    else:
        q, s = rotq._producer_run(prefix, x, x if value is None else value, group, v2, act, tail)
    if q.shape[1] == k:
        return _run(q, *columns), s
    return _run(q[:, :k], *columns, out = q), s


@lru_cache(maxsize = 1)
def _quant_op() -> Any:
    try:
        import torch

        @torch.library.custom_op(
            f"{_NS}::{_QUANT_OP_NAME}",
            mutates_args = (),
            schema = "(int act, Tensor x, Tensor? value, Tensor? prefix, int group, bool v2, Tensor aq, Tensor beta, "
            "Tensor part, Tensor index, Tensor scales, int copies) -> (Tensor, Tensor)",
        )
        def _quant(act, x, value, prefix, group, v2, aq, beta, part, index, scales, copies):
            return _quant_run(
                act, x, value, prefix, group, v2, (aq, beta, part, index, scales, copies)
            )

        @_quant.register_fake
        def _(act, x, value, prefix, group, v2, aq, beta, part, index, scales, copies):
            from .diffusion_convrot_quant import _fake_quant
            return x.new_empty(
                (x.shape[0], aq.shape[1] + aq.shape[0]), dtype = torch.int8
            ), _fake_quant(x, v2)[1]
    except Exception:  # noqa: BLE001
        return None
    return getattr(getattr(torch.ops, _NS), _QUANT_OP_NAME)


_HANDLE = None
_QUANT_HANDLE = None


def quantize(
    a: Any,
    b: Any,
    ws: Any,
    strength: float,
    copies: Optional[int] = None,
    keep: bool = False,
) -> Optional[tuple]:
    """``a`` is in the codes' basis. ``keep``: exactly ``copies``; a rank they cannot hold keeps its whole B and gives up room for p."""
    import torch

    a, bs = a.double(), b.double() / ws.double()[:, None]
    top = a.abs().amax(1).clamp_min(1e-30)
    aq = (a * (127.0 / top)[:, None]).round()
    s = max(abs(float(strength)), 1e-6)
    norm = a.norm(dim = 1).clamp_min(1e-30) * s
    # alpha splits a product's 14 bits between p and q
    hi = 2 * 127.0 / (_CODES_RMS * math.sqrt(a.shape[1]) * norm)
    lo = bs.abs().amax(0) / 127.0
    need = float((lo / hi).max())
    if not keep:
        if not need <= MAX_COPIES:  # also NaN / inf in an adapter or a zero scale
            return None
        copies = max(1, math.ceil(need - 1e-9), copies or 1)
    want = (bs.pow(2).mean(0).sqrt() / (_CODES_RMS * norm)).sqrt()
    alpha = torch.maximum(torch.minimum(want, hi * copies), lo).clamp_min(1e-30)
    q = (bs / alpha[None]).round().clamp(-127, 127)
    beta = (top / 127.0 * alpha).float()
    return aq.to(torch.int8), beta, q.to(torch.int8), copies


def _rotated(a: Any, group: Optional[int]) -> Any:
    import torch

    if not group:
        return a.double()
    from .diffusion_convrot import build_convrot_hadamard

    h = build_convrot_hadamard(group).to(device = a.device, dtype = torch.float64)
    return (a.double().reshape(a.shape[0], -1, group) @ h).reshape(a.shape)


def _plain(layer: Any) -> Optional[tuple]:
    import torch

    from . import diffusion_int8_gemm as gemm

    split = gemm.lora_split(layer)
    if split is None or split[0] is layer:
        return None
    base = split[0]
    rec = gemm._swapped_rec(base)
    if rec is None or rec[0] != "v2" or not rec[2] or not rec[4] or base.__dict__.get(gemm._F16):
        return None
    if base.__dict__.get(gemm._EXACT):  # an eager load takes bit-identical routes only
        return None
    names = list(layer.scaling)
    if not names or list(layer.active_adapters) != names:
        return None
    for n in names:
        if n not in layer.lora_A or not isinstance(layer.lora_dropout[n], torch.nn.Identity):
            return None
        if (getattr(layer, "use_dora", None) or {}).get(n) or (
            getattr(layer, "lora_bias", None) or {}
        ).get(n):
            return None
        s = layer.scaling[n]
        if not isinstance(s, torch.Tensor) or s.dim() != 0 or s.dtype != torch.float32:
            return None
    return base, rec


def _room(layer: Any, name: str, scale: float) -> float:
    r = layer.r[name]
    rslora = getattr(layer, "use_rslora", {}).get(name)
    full = abs(layer.lora_alpha[name] / (math.sqrt(r) if rslora else r))
    return (
        abs(scale) if abs(scale) > full * (1 + 1e-6) else full
    )  # float32 can round 1.0 above full


def make_group(
    layers: tuple,
    fused: Any = None,
    held: Optional[int] = None,
) -> Optional[Group]:
    import torch

    from . import diffusion_int8_gemm as gemm

    found, rec0 = [], None
    for layer in layers:
        hit = _plain(layer)
        if hit is None:
            rec = gemm._swapped_rec(layer)
            if rec is None or rec[0] != "v2" or not rec[2] or not rec[4]:
                return None
            hit = (layer, rec)
        found.append((layer, *hit))
        if rec0 is not None and hit[1][1] != rec0[1]:
            return None
        rec0 = hit[1]
    if all(layer is base for layer, base, _ in found):
        return None
    parts, copies, ranks = [], 1, 0
    for li, (layer, base, rec) in enumerate(found):
        if layer is base:
            continue
        wq, ws = gemm._payload("v2", rec[3])
        for name in layer.scaling:
            a, b, scale = layer.lora_A[name].weight, layer.lora_B[name].weight, layer.scaling[name]
            if a.device != wq.device or a.shape[1] != wq.shape[1] or b.shape[0] != wq.shape[0]:
                return None
            full = _room(layer, name, float(scale))
            args = (_rotated(a.detach(), rec[1]), b.detach(), ws, full)
            got = quantize(*args, held, keep = held is not None)
            if got is None:
                return None
            parts.append((li, layer, name, args))
            copies, ranks = max(copies, got[3]), ranks + a.shape[0]
    k = found[0][2][3].qdata.shape[1]
    dev = found[0][2][3].qdata.device
    width = -(-ranks * copies // STEP) * STEP
    if width > k // 4:
        return None
    copies = min(MAX_COPIES, width // ranks)
    parts = [(*p[:3], *quantize(*p[3], copies, keep = held is not None)) for p in parts]
    aq = torch.zeros((width, k), dtype = torch.int8, device = dev)
    beta, part = (torch.zeros(width, device = dev) for _ in range(2))
    index = torch.full((width,), 1 << _COUNT, dtype = torch.int32, device = dev)
    scales = torch.stack([p[1].scaling[p[2]] for p in parts]).clone()
    spans, at, fits = [], 0, []
    for i, p in enumerate(parts):
        r = p[3].shape[0]
        fits.append([p[0], p[1], p[2], at, _room(p[1], p[2], float(scales[i])), r])
        for c in range(copies):
            aq[at : at + r], beta[at : at + r] = p[3], p[4]
            part[at : at + r], index[at : at + r] = float(c), i | copies << _COUNT
            spans.append((p[0], at, p[5]))
            at += r
    # Q / K / V side by side where ``_runs`` allows, so one GEMM reads them as one weight, also where the load-time merge left them apart.
    n = [f[2][3].qdata.shape[0] for f in found]
    wide = []
    merged = None
    for run in _runs(found, fused or {}):
        w = torch.zeros((sum(n[i] for i in run), k + width), dtype = torch.int8, device = dev)
        row = 0
        for i in run:
            w[row : row + n[i], :k] = found[i][2][3].qdata
            for li, at, q in spans:
                if li == i:
                    w[row : row + n[i], k + at : k + at + q.shape[1]] = q
            found[i][2][3].qdata = w[row : row + n[i], :k]
            wide.append(w[row : row + n[i]])
            row += n[i]
        lin = (fused or {}).get(tuple(id(found[i][0]) for i in run))
        if lin is not None:
            lin.weight.qdata = w[:, :k]
        if len(run) == 3:
            merged = w, torch.cat([found[i][2][3].scale.reshape(-1) for i in run])
    for i, p in enumerate(parts):
        p[1].scaling[p[2]] = scales[i]  # a view: a strength written into it is read by the kernel
    group = Group(
        layers = tuple(f[0] for f in found),
        wide = tuple(wide),
        merged = merged and merged[0],
        merged_scales = merged and merged[1],
        args = (aq, beta, part, index),
        scales = scales,
        copies = copies,  # traced: 0 turns the columns off, else as at the load
        split = copies,
        k = k,
        width = width,
        fits = fits,
    )
    for f in found:
        f[0].__dict__[REC] = group
    return group


def _factors(
    layer: Any,
    name: str,
    rank: int,
    a: Any = None,
    b: Any = None,
) -> tuple:
    """(A in the codes' basis, B, the weight's scales) of the ``rank`` rows a LoRA file has; the rest is filled up."""
    from . import diffusion_int8_gemm as gemm

    rec = gemm._swapped_rec(gemm.lora_base(layer))
    ws = gemm._payload("v2", rec[3])[1]
    a = layer.lora_A[name].weight if a is None else a
    b = layer.lora_B[name].weight if b is None else b
    a, b = a[:rank].detach().to(ws.device), b[:, :rank].detach().to(ws.device)
    return _rotated(a, rec[1]), b, ws


def _split_of(
    group: Any,
    new: dict,
    weights: Optional[dict] = None,
) -> Optional[int]:
    """The copies a load with these LoRAs would choose (``new``: (id(layer), adapter) -> (A, B, scale at strength 1, rank);
    ``weights``: adapter -> strength, the present ones without it), or None: too wide."""
    ranks, copies = 0, 1
    for _li, layer, name, _at, room, rank in group.fits:
        a = b = None
        if weights is not None:
            room = float(_room(layer, name, 0.0))
        if (id(layer), name) in new:
            a, b, room, rank = new[id(layer), name]
        if weights is not None:
            room = room * max(1.0, abs(weights.get(name, 0.0)))
        if not rank:
            continue
        got = quantize(*_factors(layer, name, rank, a, b), abs(room))
        if got is None:
            return None
        ranks, copies = ranks + rank, max(copies, got[3])
    width = -(-ranks * copies // STEP) * STEP
    return None if width > group.width else min(MAX_COPIES, width // max(ranks, 1))


def can_take(transformer: Any, new: dict, weights: dict) -> bool:
    """Whether the columns of ``transformer`` hold other factors, split as a load with them would (see ``_split_of``)."""
    return all(
        _split_of(g, new, weights) is not None
        for g in _groups(transformer)
        if any((id(f[1]), f[2]) in new for f in g.fits)
    )


def _groups(transformer: Any) -> list:
    return list({id(g): g for m in transformer.modules() if (g := m.__dict__.get(REC))}.values())


def _write(group: Any, split: int) -> None:
    """Every column of ``group`` from its factors, at the places and in the ``split`` copies that a load gives them."""
    aq, beta, part, index = group.args
    for t in (aq, beta, part, *(w[:, group.k :] for w in group.wide)):
        t.zero_()
    index.fill_(1 << _COUNT)
    at = 0
    for i, fit in enumerate(group.fits):
        li, layer, name, _at, room, rank = fit
        fit[3] = at
        if not rank:
            continue
        codes, new, q, _c = quantize(*_factors(layer, name, rank), room, split, keep = True)
        for c in range(split):
            aq[at : at + rank], beta[at : at + rank] = codes, new
            part[at : at + rank], index[at : at + rank] = float(c), i | split << _COUNT
            group.wide[li][:, group.k + at : group.k + at + rank] = q
            at += rank
    group.split = split


def refit(
    transformer: Any,
    swapped: Optional[dict] = None,
    weights: Optional[dict] = None,
) -> int:
    """Call after an in-place strength write; keeps shapes and tensors. ``swapped``: (id(layer), adapter) with new factors -> their
    rank; ``weights``: adapter -> the strength that is written next, which a load would split for."""
    import torch

    if transformer is None or not hasattr(transformer, "modules"):
        return 0
    swapped, done = swapped or {}, 0
    with torch.inference_mode(False), torch.no_grad():
        for g in _groups(transformer):
            mine, stale = [], []
            for fit, scale in zip(g.fits, g.scales.tolist()):
                if weights is not None:
                    scale = weights.get(fit[2], 0.0) * float(_room(fit[1], fit[2], 0.0))
                room = _room(fit[1], fit[2], scale)
                if (id(fit[1]), fit[2]) in swapped:
                    fit[4], fit[5] = room, swapped[id(fit[1]), fit[2]]
                    mine.append(fit)
                elif room != fit[4]:
                    fit[4] = room
                    stale.append(fit)
            done += len(mine) + len(stale)
            if mine:
                ranks = sum(f[5] for f in g.fits)
                _write(g, _split_of(g, {}) or min(MAX_COPIES, g.width // max(ranks, 1)))
                continue
            for li, layer, name, at, room, rank in stale:
                if not rank:
                    continue
                _a, new, q, _c = quantize(*_factors(layer, name, rank), room, g.split, keep = True)
                for i in range(at, at + g.split * rank, rank):
                    g.args[1][i : i + rank] = new
                    g.wide[li][:, g.k + i : g.k + i + rank] = q
    return done


def _fused_linears(transformer: Any) -> dict:
    from .diffusion_int8_fused import _OFF_TREE_RECORDS

    out = {}
    for m in transformer.modules():
        for attr, kind in _OFF_TREE_RECORDS:
            rec = m.__dict__.get(attr)
            if rec is None or (kind == "swiglu" and len(rec[1]) != 3):
                continue
            parts = [p for _n, p in rec[1][:2]] if kind == "swiglu" else rec[1:4]
            out[tuple(id(p) for p in parts)] = rec[0]
    return out


def _runs(found: list, fused: dict) -> list:
    from .diffusion_int8_gemm import _payload

    for size in (2, 3):
        if tuple(id(f[0]) for f in found[:size]) in fused:
            return [list(range(size)), *([i] for i in range(size, len(found)))]
    head = found[:3]
    scales = [_payload("v2", f[2][3])[1] for f in head]
    if (
        len(head) == 3
        and all(f[1].bias is None for f in head)
        and len({tuple(f[2][3].qdata.shape) for f in head}) == 1
        and len({s.dtype for s in scales}) == 1
    ):
        return [[0, 1, 2], *([i] for i in range(3, len(found)))]
    return [[i] for i in range(len(found))]


def group_of(linears: Any) -> Optional[Group]:
    import torch

    group = linears[0].__dict__.get(REC)
    if group is None:
        return None
    for m in linears:
        if m.__dict__.get(REC) is not group:
            return None
    from . import diffusion_int8_gemm as gemm

    for m in group.layers:
        split = gemm.lora_split(m)
        if split is None:
            return None
        if split[0] is not m:
            if split[1] and len(split[1]) != len(m.scaling):
                return None
            for scale in m.scaling.values():
                if not isinstance(scale, torch.Tensor):
                    return None
    return group


def _off(group: Group) -> bool:
    for m in group.layers:
        if "scaling" in m.__dict__ and not m.__dict__.get("_disable_adapters", False):
            return False
    return True


def active_group(linears: Any) -> Optional[Group]:
    group = group_of(linears)
    return None if group is None or _off(group) else group


def widen(codes: Any, group: Group) -> Any:
    return _HANDLE(codes, *group.args, group.scales, 0 if _off(group) else group.copies)


def quant(
    act: int, x: Any, value: Any, prefix: Any, rotation: int, v2: bool, group: Group
) -> tuple:
    """act: -1 x, -2 and 0 silu(x) * value (0 also behind prefix), 2 gelu_tanh(x)"""
    copies = 0 if _off(group) else group.copies
    return _QUANT_HANDLE(act, x, value, prefix, rotation, v2, *group.args, group.scales, copies)


def weight_of(group: Group, linear: Any) -> Any:
    for m, w in zip(group.layers, group.wide):
        if m is linear:
            return w
    return None


def forward(layer: Any, x: Any) -> Any:
    import torch

    if REC not in layer.__dict__:
        return None
    from . import diffusion_int8_gemm as gemm

    group = active_group((layer,))
    if group is None or x.dtype != torch.bfloat16 or not on_card(x):
        return None
    base = gemm.lora_base(layer)
    rec = gemm._swapped_rec(base)
    if rec is None or x.numel() < gemm._MIN_ROWS * x.shape[-1] or torch.is_grad_enabled():
        return None
    from .diffusion_convrot_quant import convrot_act_quant

    q = convrot_act_quant(x.reshape(-1, x.shape[-1]), rec[1], True, columns = group)
    if q is None:
        return None
    y = gemm._OP_HANDLE(
        q[0],
        weight_of(group, layer),
        q[1].reshape(-1),
        gemm._payload("v2", rec[3])[1],
        base.bias,
    )
    return y.reshape(*x.shape[:-1], y.shape[-1])


_SHARED = (
    ("to_q", "to_k", "to_v", "to_gate"),
    ("to_q", "to_k", "to_v"),
    ("add_q_proj", "add_k_proj", "add_v_proj"),
    ("gate_layer", "proj"),
    ("gate", "up"),
    ("w1", "w3"),
)


def _families(transformer: Any) -> list:
    out, taken = [], set()

    def take(parts: tuple) -> None:
        if all(p is not None and id(p) not in taken for p in parts):
            taken.update(id(p) for p in parts)
            out.append(parts)

    for m in transformer.modules():
        attn, ff = getattr(m, "attn", None), getattr(m, "ff", None)
        if type(m).__name__ in ("Flux3ModeTransformerBlock", "Flux3SingleTransformerBlock"):
            if not getattr(attn, "fused_projections", False):
                take((attn.to_q, attn.to_k, attn.to_v, ff.linear_in))
    for m in transformer.modules():
        kids = m.__dict__.get("_modules") or {}
        for names in _SHARED:
            if all(kids.get(n) is not None for n in names):
                take(tuple(kids[n] for n in names))
    for m in transformer.modules():
        if (
            isinstance(m.__dict__.get("scaling"), dict)
            and (m.__dict__.get("_modules") or {}).get("base_layer") is not None
        ):
            take((m,))
    return out


def install(
    transformer: Any,
    logger: Any = None,
    like: Any = None,
) -> int:
    """After the scales are pinned, before the first trace; ``like``: the denoiser this one copies, which gets the same columns."""
    global _HANDLE, _QUANT_HANDLE
    import torch

    from . import diffusion_int8_gemm as gemm
    from .diffusion_int8_fused import resident_cuda_cards

    if not enabled() or transformer is None:
        return 0
    cards = resident_cuda_cards(
        transformer
    )  # none on ROCm: Radeon has its own (diffusion_rdna_lora)
    if not cards or not all(_measured(i) for i in cards):
        return 0
    _HANDLE, _QUANT_HANDLE = _op(), _quant_op()
    if _HANDLE is None or _QUANT_HANDLE is None:
        return 0
    from .diffusion_convrot_quant import _is_oom

    count = extra = 0
    real = {w.shape[1] for w in _weights(transformer)}
    fused = _fused_linears(transformer)
    with torch.inference_mode(False), torch.no_grad():
        families = _families(transformer)
        models = families if like is None else _families(like)
        for parts, model in zip(families, models):
            if any(REC in p.__dict__ for p in parts):
                continue
            held = None
            if like is not None:
                source = model[0].__dict__.get(REC)
                if source is None:
                    continue
                held = source.copies
            try:
                g = make_group(parts, fused, held)
            except Exception as exc:  # noqa: BLE001
                if not _is_oom(exc):
                    raise
                if logger is not None:
                    logger.warning("diffusion.int8_lora_columns: no memory for more columns")
                break
            if g is None:  # one layer that cannot: all that share its input stay as they were
                continue
            if held is not None:
                for fit, its in zip(g.fits, source.fits):
                    fit[5] = its[5]
                _write(g, source.split)
            if g.k + g.width not in real:
                _hold_width(g)
            count += sum("scaling" in m.__dict__ for m in g.layers)
            extra += g.width * sum(w.shape[0] for w in g.wide) + g.args[0].numel()
    _refresh_merged(transformer, logger)
    if count and logger is not None:
        logger.info(
            "diffusion.int8_lora_columns: %d LoRA layers run inside their int8 GEMM (%.0f MiB of extra columns)",
            count,
            extra / 2**20,
        )
    return count


def _weights(transformer: Any) -> list:
    from . import diffusion_int8_gemm as gemm
    recs = (m.__dict__.get(gemm._REC) for m in transformer.modules())
    return [gemm._payload(r[0], r[3])[0] for r in recs if r is not None]


def _refresh_merged(transformer: Any, logger: Any = None) -> None:
    from . import diffusion_flux3_step_kernels as step
    from . import diffusion_flux_convrot_fused as flux

    blocks = [m for m in transformer.modules() if step.REC in m.__dict__]
    levers = {v for m in blocks for v in m.__dict__[step.REC]}
    for m in transformer.modules():
        kids = m.__dict__.get("_modules") or {}
        parts = tuple(kids.get(n) for n in ("to_q", "to_k", "to_v"))
        group = None if None in parts else parts[0].__dict__.get(REC)
        if group is None:
            continue
        held = m.__dict__.pop(flux._QKV_ATTR, None)
        if group.merged is not None and (
            held or ("qkv" in levers and type(m).__name__ == "Flux3Attention")
        ):
            narrow = group.merged[:, : group.k]
            m.__dict__[flux._QKV_ATTR] = (*parts, (narrow, group.merged_scales, 3, True))
    dropped = 0
    for m in blocks:
        layers = step._layers(m)
        group = layers[0].__dict__.get(REC)
        if group is None and all(REC not in p.__dict__ for p in layers):
            continue
        if group is None or layers[3].__dict__.get(REC) is not group or group.merged is None:
            step.drop(m)
            dropped += 1
            continue
        if "qkv" in levers:
            m.__dict__[step.REC] = tuple(v for v in step.LEVERS if v in levers)
            m.__dict__[step.REC_QKV] = (group.merged, group.merged_scales)
    if dropped and logger is not None:
        logger.info(
            "diffusion.int8_lora_columns: %d block(s) leave their fused step kernels", dropped
        )


def is_replica_record(key: str, value: Any) -> bool:
    """The widened weights lie outside the module tree: a copy on another card builds its own."""
    return key == REC


def _installed(transformer: Any) -> bool:
    return any(REC in m.__dict__ for m in transformer.modules())


def before_replica_rebuild(source: Any, replica: Any) -> None:
    """Make the copied weights contiguous again so that the replica can merge them."""
    if not _installed(source):
        return
    import torch

    from . import diffusion_int8_gemm as gemm

    with torch.inference_mode(False), torch.no_grad():
        for m in replica.modules():
            rec = m.__dict__.get(gemm._REC)
            w = None if rec is None or rec[0] != "v2" else rec[3]
            if w is not None and not w.qdata.is_contiguous():
                w.qdata = w.qdata.contiguous()


def rebuild_replica(source: Any, replica: Any) -> int:
    return install(replica, like = source) if _installed(source) else 0
