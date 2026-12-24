# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""optim = "adamw_4bit_unsloth": AdamW with 4-bit m and v state, 1.0625 bytes per element.
v is sqrt(v) / N on 16 geometric levels from 2**-5 to 1. A linear map (torchao's AdamW4bit) rounds small v
up, which shrinks the update.
transformers validates `optim` against OptimizerNames, so the config stores `adamw_torch` plus an
`unsloth_adamw_4bit` token in `optim_args`. State is plain tensors, so state_dict() moves between devices and paths.
Switches: UNSLOTH_ADAMW_4BIT_TRITON=0 (torch path), UNSLOTH_ADAMW_4BIT_MULTI=0 (one launch per weight),
UNSLOTH_ADAMW_4BIT_COLUMNS=0 (block max only).
Embeddings / lm_head keep 8-bit blockwise state by default (bitsandbytes' dynamic maps, 2 bytes per element): 4-bit
state on a tied embedding cost Qwen3-0.6B full finetuning ~0.001 eval loss on every seed, 8-bit does not.
optim_args embedding_bits=4|8|32 (embedding_32bit=true is 32); UNSLOTH_ADAMW_4BIT_EMBEDDING_BITS sets the default.
An explicit embedding precision (either optim_args key or the env var) also covers the LoRA factors of a LoRA
input embedding, whose base table is frozen; unasked, those factors keep 4-bit state."""

import math
import os

import torch

__all__ = [
    "AdamW4bit",
    "ADAMW_4BIT_NAME",
    "is_adamw_4bit",
    "is_adamw_4bit_marked",
    "mark_adamw_4bit",
    "unmark_adamw_4bit",
    "get_adamw_4bit_cls_and_kwargs",
]

ADAMW_4BIT_NAME = "adamw_4bit_unsloth"
_PLACEHOLDER = "adamw_torch"
_MARKER = "unsloth_adamw_4bit"
BLOCK = 128
_NF4 = (
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635,
    -0.18477343022823334, -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725,
    0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0,
)  # fmt: skip
_CHUNK_ROWS_ELEMS = 1 << 20
_V_RANGE_LOG2 = 5
_F32_MAX = torch.finfo(torch.float32).max
_MAX_PLANS = 8
_MAX_GROUPS = 4  # must match MAX_GROUPS in kernels/adamw_4bit.py (not imported here: that module needs triton)
BLOCK_8BIT = (
    256  # elements per absmax of the 8-bit (embedding) state, as kernels/adam8bit_blockwise.py
)
_EMBEDDING_BITS = (4, 8, 32)
_BNB_WRAPPED = "__bnb_optimizer_quant_state__"  # bitsandbytes >= 0.48 Optimizer8bit.state_dict()
_CHUNK_8BIT = BLOCK_8BIT * 4096
_MAPS_8BIT = {}


def _dynamic_map(signed):
    """bitsandbytes' 8-bit dynamic tree map (create_dynamic_map, sorted; same float32 values)."""
    data = []
    for i in range(7):
        items = int(2**i + 1 if signed else 2 ** (i + 1) + 1)
        bounds = torch.linspace(0.1, 1, items, dtype = torch.float32, device = "cpu")
        means = (bounds[:-1] + bounds[1:]) / 2.0
        data += ((10 ** (-6 + i)) * means).tolist()
        if signed:
            data += (-(10 ** (-6 + i)) * means).tolist()
    data += [0.0, 1.0]
    return torch.tensor(sorted(data), dtype = torch.float32, device = "cpu")


def _maps_8bit(device):
    """(signed map for m, unsigned map for v) on `device`."""
    key = str(device)
    maps = _MAPS_8BIT.get(key)
    if maps is None:
        maps = _MAPS_8BIT[key] = (_dynamic_map(True).to(device), _dynamic_map(False).to(device))
    return maps


def embedding_numels(model):
    """Element counts of the input / output embedding weights (none where the model has no such getter)."""
    found = []
    for name in ("get_input_embeddings", "get_output_embeddings"):
        try:
            # transformers' base getters raise NotImplementedError on models without embeddings (CLIP, wav2vec2)
            found.append(getattr(model, name)())
        except Exception:
            pass
    counts = []
    for module in found:
        # Base shape only: PEFT's merged .weight is built from sharded rows and fails outside FSDP2 forward.
        adapter = getattr(module, "token_adapter", None)
        weight = getattr(getattr(adapter, "base_layer", module), "weight", None)
        if weight is not None:
            counts.append(weight.numel())
    return tuple(counts)


def _input_embedding_factor_ids(model):
    # PEFT's LoRA embedding keeps the frozen table as .weight; its trainable A / B are separate ParameterDicts.
    ids = set()
    for owner in (model, getattr(model, "module", None)):
        try:
            module = owner.get_input_embeddings()
        except Exception:
            continue
        for name in ("lora_embedding_A", "lora_embedding_B"):
            factors = getattr(module, name, None)
            if isinstance(factors, torch.nn.ParameterDict):
                ids.update(id(p) for p in factors.values() if p.requires_grad)
    return ids


def _token_row_ids(model, settings = None):
    # Match by name, not numel: row count often equals LoRA rank, so numel would also promote LoRA adapters.
    if not isinstance(model, torch.nn.Module):
        return frozenset()
    rows = {
        id(p) for name, p in model.named_parameters() if "trainable_tokens_delta" in name.split(".")
    }
    # Keep the default state size for LoRA unless the caller requested embedding precision.
    settings = settings or {}
    if (
        settings.get("embedding_32bit")
        or settings.get("embedding_bits") is not None
        or os.environ.get("UNSLOTH_ADAMW_4BIT_EMBEDDING_BITS", "").strip()
    ):
        rows.update(_input_embedding_factor_ids(model))
    return frozenset(rows)


_TOKEN_ROW_TAG = "_unsloth_token_row_keys"


def _tag_token_row(p, key):
    keys = getattr(p, _TOKEN_ROW_TAG, None)
    if keys is None:
        keys = set()
        setattr(p, _TOKEN_ROW_TAG, keys)
    keys.add(key)


def _on_cuda(params):
    return any(_local(p).is_cuda for p in params)


def cpu_keeps_4bit(params):
    """Default (unasked) embedding precision off CUDA: the 8-bit step has no native CPU kernel (its torch path is
    ~7x slower than the native 4-bit one), so CPU embeddings keep 4-bit state."""
    return not os.environ.get("UNSLOTH_ADAMW_4BIT_EMBEDDING_BITS", "").strip() and not _on_cuda(
        params
    )


def default_embedding_bits():
    value = os.environ.get("UNSLOTH_ADAMW_4BIT_EMBEDDING_BITS", "").strip() or "8"
    try:
        bits = int(value)
    except ValueError:
        bits = -1
    if bits not in _EMBEDDING_BITS:
        raise ValueError(
            f"Unsloth: UNSLOTH_ADAMW_4BIT_EMBEDDING_BITS must be 4, 8 or 32, got {value!r}."
        )
    return bits


def resolve_embedding_bits(embedding_32bit = False, embedding_bits = None):
    """State bits of the embeddings / lm_head: embedding_32bit=True wins, then embedding_bits, then the default."""
    if embedding_32bit:
        return 32
    if embedding_bits is None:
        return default_embedding_bits()
    if int(embedding_bits) not in _EMBEDDING_BITS:
        raise ValueError(
            f"Unsloth: AdamW4bit embedding_bits must be 4, 8 or 32, got {embedding_bits!r}."
        )
    return int(embedding_bits)


def _dequantize_8bit(codes, absmax, code):
    """float32 values of 8-bit blockwise codes (flat), decoded in chunks to bound the index scratch."""
    codes, code = codes.reshape(-1), code.to(codes.device)
    out = torch.empty(codes.numel(), dtype = torch.float32, device = codes.device)
    for e0, e1 in _chunks_8bit(codes.numel()):
        scale = (
            absmax[e0 // BLOCK_8BIT : -(e1 // -BLOCK_8BIT)].float().repeat_interleave(BLOCK_8BIT)
        )
        out[e0:e1] = code[codes[e0:e1].long()] * scale[: e1 - e0].to(codes.device)
    return out


def _recover_signed_8bit(padded, code, mids, normed, q, absmax):
    """Undo the signed map's missing -1 when restoring decoded first moments."""
    # A negative peak was stored as code[0] * scale. Taking its magnitude as the
    # new scale shrinks that block again. Undo the multiply, allowing one ulp of
    # rounding. Only replace a block if every decoded float is reproduced.
    negative = (absmax > 0) & (padded.amin(1) == -absmax)
    guess = absmax / -code[0]
    other = torch.searchsorted(mids, normed * -code[0], out_int32 = True).view_as(padded)
    levels = code[other]
    exact = torch.zeros_like(negative)
    for scale in (
        guess,
        torch.nextafter(guess, torch.zeros_like(guess)),
        torch.nextafter(guess, torch.full_like(guess, float("inf"))),
    ):
        match = negative & ~exact & (levels * scale[:, None] == padded).all(1)
        absmax = torch.where(match, scale, absmax)
        exact |= match
    return torch.where(exact[:, None], other, q.view_as(padded)).reshape(-1), absmax


def _quantize_8bit(
    x,
    code,
    floor = False,
    recover_signed = False,
):
    """(uint8 codes, float32 absmax per 256) of flat float32 x: nearest map value of x / absmax. floor: positive
    values keep the smallest positive code (v: a zero code under a live m makes the update m / eps)."""
    x = x.reshape(-1).float()
    n = x.numel()
    blocks = -(n // -BLOCK_8BIT)
    padded = torch.zeros(blocks * BLOCK_8BIT, dtype = torch.float32, device = x.device)
    padded[:n] = x
    padded = padded.view(blocks, BLOCK_8BIT)
    absmax = padded.abs().amax(1)
    normed = padded / absmax.clamp(min = torch.finfo(torch.float32).tiny)[:, None]
    code = code.to(x.device)
    mids = (code[1:] + code[:-1]) * 0.5
    normed = normed.reshape(-1).contiguous()
    q = torch.searchsorted(mids, normed)
    if recover_signed:
        q, absmax = _recover_signed_8bit(padded, code, mids, normed, q, absmax)
    if floor:
        q = torch.where((normed > 0) & (q == 0), torch.ones_like(q), q)
    return q[:n].to(torch.uint8), absmax


def _chunks_8bit(n):
    """Element ranges aligned to the 256 blocks: the torch path's scratch stays bounded on large embeddings."""
    return [(e0, min(n, e0 + _CHUNK_8BIT)) for e0 in range(0, n, _CHUNK_8BIT)]


def _store_8bit(
    st,
    key,
    x,
    e0,
    e1,
    code,
    recover_signed = False,
):
    codes, absmax = _quantize_8bit(x, code, floor = key == "2", recover_signed = recover_signed)
    st["state" + key].view(-1)[e0:e1].copy_(codes)
    st["absmax" + key][e0 // BLOCK_8BIT : -(e1 // -BLOCK_8BIT)].copy_(absmax)


def _floor_8bit_v(st):
    """Imported 8-bit state (bitsandbytes rounds v to the zero code): a zero v code under a live m makes the
    update m / eps, so it takes the smallest positive code, as this optimizer's own step stores it."""
    s1, s2 = st["state1"].view(-1), st["state2"].view(-1)
    zero_m = (st["qmap1"].to(s1.device) == 0).nonzero().view(-1)
    absmax1 = st["absmax1"].reshape(-1).to(s1.device)
    for e0, e1 in _chunks_8bit(s1.numel()):
        scale = absmax1[e0 // BLOCK_8BIT : -(e1 // -BLOCK_8BIT)].repeat_interleave(BLOCK_8BIT)[
            : e1 - e0
        ]
        live_m = ~torch.isin(s1[e0:e1], zero_m.to(s1.dtype)) & (scale != 0)
        s2[e0:e1].masked_fill_((s2[e0:e1] == 0) & live_m, 1)


def _saved_bits(st):
    if "m_codes" in st:
        return 4
    return 8 if "state1" in st and "absmax1" in st and "qmap1" in st else None


def _step_8bit_torch(
    p,
    g,
    st,
    b1,
    b2,
    eps,
    wd_factor,
    step_size,
    inv_sqrt_bc2,
    seed,
    base = 0,
):
    """8-bit blockwise state step, as the Triton kernel: a non-finite gradient element keeps its weight and resets
    its moments."""
    code1, code2 = st["qmap1"].float(), st["qmap2"].float()
    work = p if p.is_contiguous() else p.contiguous()
    pf, gf = work.view(-1), g.reshape(-1)
    s1, s2 = st["state1"].view(-1), st["state2"].view(-1)
    for e0, e1 in _chunks_8bit(p.numel()):
        b0, b1_ = e0 // BLOCK_8BIT, -(e1 // -BLOCK_8BIT)
        m = _dequantize_8bit(s1[e0:e1], st["absmax1"][b0:b1_], code1)
        v = _dequantize_8bit(s2[e0:e1], st["absmax2"][b0:b1_], code2)
        gg = gf[e0:e1].float()
        finite = torch.isfinite(gg)
        gg = torch.where(finite, gg, torch.zeros_like(gg))
        m = torch.where(finite, m * b1 + gg * (1.0 - b1), torch.zeros_like(m))
        v = torch.where(finite, v * b2 + gg * gg * (1.0 - b2), torch.zeros_like(v))
        chunk = pf[e0:e1]
        x = chunk.float() * wd_factor - step_size * m / (v.sqrt() * inv_sqrt_bc2 + eps)
        x = torch.where(finite, x, chunk.float())
        idx = torch.arange(base + e0, base + e1, dtype = torch.int64, device = p.device)
        _round_to(chunk, x, idx, seed)
        _store_8bit(st, "1", m, e0, e1, code1)
        _store_8bit(st, "2", v, e0, e1, code2)
    if work is not p:
        p.copy_(work)


def _table():
    nf4 = torch.tensor(_NF4, dtype = torch.float64)
    lv = torch.tensor(
        [2.0 ** (-_V_RANGE_LOG2 * (15 - c) / 15) for c in range(16)], dtype = torch.float64
    )
    out = torch.zeros(64, dtype = torch.float64)
    out[0:16] = nf4
    out[16:31] = (nf4[1:] + nf4[:-1]) / 2
    out[32:48] = lv
    out[31] = float("inf")
    return out.float()


_M32 = 0xFFFFFFFF


def _hash(idx, seed):
    x = (idx & _M32) ^ ((seed * 0x9E3779B9) & _M32)
    x = x ^ (x >> 16)
    x = (x * 0x7FEB352D) & _M32
    x = x ^ (x >> 15)
    x = (x * 0x846CA68B) & _M32
    return x ^ (x >> 16)


def _unpack(codes):
    c = codes.view(-1, 64).to(torch.int64)
    return torch.cat([c & 15, c >> 4], 1)


def _pack(q):
    q = q.view(-1, 2, 64).to(torch.uint8)
    return (q[:, 0] | (q[:, 1] << 4)).reshape(-1)


def _round_to(p, x, idx, seed):
    if p.dtype == torch.bfloat16:
        noise = (_hash(idx, seed) & 0xFFFF).to(torch.int32)
        p.copy_(((x.view(torch.int32) + noise) & -65536).view(torch.float32))
    else:
        p.copy_(x)


def _sr_code_loop(s, n, lv):
    k = torch.zeros(s.shape, dtype = torch.int64, device = s.device)
    for c in range(1, 16):
        k += (s >= n * lv[c]).to(torch.int64)
    return k


def _sr_level(s, n, lv):
    """Count of c in 1..15 with s >= n * lv[c], as _sr_code_loop wherever n > 0 (callers zero n <= 0). n * lv[c]
    rises with c, so the count is the last such c: estimate c = 15 + 3 * log2(s / n), then correct it by exact
    comparisons, instead of 15 full-size compares (the CPU / torch path cost)."""
    # n * lv[c] subnormal (n < 2 ** -121) can be several levels off the estimate; n inf / nan keeps the loop too.
    # The range check reads a tensor value: a graph break under torch.compile, so compiled calls take the loop.
    if (
        s.device.type != "cpu"
        or torch.compiler.is_compiling()
        or not bool(((n >= 2.0**-121) & (n <= _F32_MAX) | (n == 0)).all())
    ):
        return _sr_code_loop(s, n, lv)
    # s = 0 (zero-grad rows) gives -inf, s = inf gives inf; float32 rounding leaves it at most one level off.
    est = torch.log2(s / n).mul_(15.0 / _V_RANGE_LOG2).add_(15.0)
    k = est.nan_to_num_(0.0, 15.0, 0.0).floor_().clamp_(0, 15).to(torch.int64)
    k += ((k < 15) & (s >= n * lv[(k + 1).clamp_(max = 15)])).to(torch.int64)
    k -= ((k > 0) & (s < n * lv[k])).to(torch.int64)
    return k


def _sr_code(s, n, lv, idx, seed):
    k = _sr_level(s, n, lv)
    k = torch.where(n > 0, k, torch.zeros_like(k))
    lo, hi = n * lv[k], n * lv[(k + 1).clamp(max = 15)]
    u = (_hash(idx, seed) >> 8).to(torch.float32) * (1.0 / 16777216.0)
    return k + ((hi > lo) & (u * (hi - lo) < s - lo)).to(torch.int64)


def _nf4_code(r, rmax, mids):
    if (
        r.device.type == "cpu"
        and r.dim() == 2
        and not torch.compiler.is_compiling()  # the finite check reads a tensor value: keep the loop's one graph
        and bool(torch.isfinite(rmax).all())
    ):
        # Count of k with r > rmax * mids[k], as the loop below: the per-row bounds are sorted, so one
        # searchsorted (left: bounds strictly below r) replaces 15 full-size compares.
        bounds = (rmax * mids[None, :]).contiguous()
        return torch.searchsorted(bounds, r.contiguous(), right = False)
    c = torch.zeros(r.shape, dtype = torch.int64, device = r.device)
    for k in range(15):
        c += (r > rmax * mids[k]).to(torch.int64)
    return c


def _cols(p):
    return p.shape[-1] if p.dim() >= 2 and p.shape[-1] % BLOCK == 0 else 0


def _step_4bit_torch(p, g, st, table, b1, b2, eps, wd_factor, step_size, inv_sqrt_bc2, seed):
    tab = table.to(p.device)
    nf4, lv = tab[0:16], tab[32:48]
    n = p.numel()
    work = p if p.is_contiguous() else p.contiguous()
    pf, gf = work.view(-1), g.reshape(-1)
    cols = _cols(p) if "v_col" in st else 0
    width = cols if cols else BLOCK
    rows = n // width
    col_old = st["v_col"].clone() if cols else None
    step_rows = max(1, _CHUNK_ROWS_ELEMS // width)

    def new_s(r0, r1):
        e0, e1 = r0 * width, r1 * width
        b0, b1_ = e0 // BLOCK, e1 // BLOCK
        nb = st["v_scale"][b0:b1_].repeat_interleave(BLOCK)
        if cols:
            nb = torch.minimum(nb.view(-1, cols), col_old[None, :]).reshape(-1)
        sq = lv[_unpack(st["v_codes"][e0 // 2 : e1 // 2])].reshape(-1) * nb
        gg = gf[e0:e1].float()
        return sq, gg, (b2 * (sq * sq) + (1.0 - b2) * (gg * gg)).sqrt()

    if cols:
        col_new = torch.zeros(cols, dtype = torch.float32, device = p.device)
        for r0 in range(0, rows, step_rows):
            col_new = torch.maximum(
                col_new, new_s(r0, min(rows, r0 + step_rows))[2].view(-1, cols).amax(0)
            )
    for r0 in range(0, rows, step_rows):
        r1 = min(rows, r0 + step_rows)
        e0, e1 = r0 * width, r1 * width
        b0, b1_ = e0 // BLOCK, e1 // BLOCK
        sq, gg, s = new_s(r0, r1)
        idx = torch.arange(e0, e1, dtype = torch.int64, device = p.device)
        m = nf4[_unpack(st["m_codes"][e0 // 2 : e1 // 2])].reshape(-1) * st["m_scale"][
            b0:b1_
        ].repeat_interleave(BLOCK)
        m = b1 * (m * (sq + eps)) + (1.0 - b1) * gg
        x = pf[e0:e1].float() * wd_factor - step_size * m / (s * inv_sqrt_bc2 + eps)
        _round_to(pf[e0:e1], x, idx, seed + 1)
        vsn = s.view(-1, BLOCK).amax(1)
        nn = vsn.repeat_interleave(BLOCK)
        if cols:
            nn = torch.minimum(nn.view(-1, cols), col_new[None, :]).reshape(-1)
        q = _sr_code(s, nn, lv, idx, seed)
        st["v_codes"][e0 // 2 : e1 // 2] = _pack(q)
        st["v_scale"][b0:b1_] = vsn
        r = (m / (lv[q] * nn + eps)).view(-1, BLOCK)
        msn = r.abs().amax(1)
        qm = _nf4_code(r, msn[:, None], tab[16:31])
        st["m_codes"][e0 // 2 : e1 // 2] = _pack(qm)
        st["m_scale"][b0:b1_] = msn
    if cols:
        st["v_col"].copy_(col_new)
    if work is not p:
        p.copy_(work)


_NATIVE_CPU_STEP = []


def _native_cpu_step(p, g, st, table, b1, b2, eps, wd_factor, step_size, inv_sqrt_bc2, seed):
    """unsloth_zoo's fused C++ step, same results as _step_4bit_torch; False (torch path) when unavailable."""
    if not _NATIVE_CPU_STEP:
        try:
            from unsloth_zoo.cpu.stochastic_rounding_native import native_adamw4bit_step
        except Exception:
            native_adamw4bit_step = None
        _NATIVE_CPU_STEP.append(native_adamw4bit_step)
    step = _NATIVE_CPU_STEP[0]
    if step is None:
        return False
    cols = _cols(p) if "v_col" in st else 0
    return step(p, g, st, table, b1, b2, eps, wd_factor, step_size, inv_sqrt_bc2, seed, cols)


def _step_32bit_torch(
    p,
    g,
    m,
    v,
    b1,
    b2,
    eps,
    wd_factor,
    step_size,
    inv_sqrt_bc2,
    seed,
    base = 0,
):
    # Keep the same global BF16 rounding stream across the local tiles.
    tile = 1 << 18
    if (
        p.device.type == "cpu"
        and p.numel() > tile
        and not torch.compiler.is_compiling()
        and all(t.is_contiguous() for t in (p, g, m, v))
    ):
        for start in range(0, p.numel(), tile):
            part = slice(start, start + tile)
            _step_32bit_torch(
                p.view(-1)[part],
                g.view(-1)[part],
                m.view(-1)[part],
                v.view(-1)[part],
                b1,
                b2,
                eps,
                wd_factor,
                step_size,
                inv_sqrt_bc2,
                seed,
                base + start,
            )
        return
    gg = g.float()
    m.mul_(b1).add_(gg, alpha = 1.0 - b1)
    v.mul_(b2).addcmul_(gg, gg, value = 1.0 - b2)
    x = p.float() * wd_factor - step_size * m / (v.sqrt() * inv_sqrt_bc2 + eps)
    if p.dtype == torch.bfloat16:
        idx = torch.arange(base, base + p.numel(), dtype = torch.int64, device = p.device)
        _round_to(p, x, idx.view(p.shape), seed)
    else:
        p.copy_(x)


_DTENSOR = []


def _dtensor_class():
    if not _DTENSOR:
        try:
            from torch.distributed.tensor import DTensor
        except ImportError:
            DTensor = None
        _DTENSOR.append(DTensor)
    return _DTENSOR[0]


def _is_dtensor(t):
    DTensor = _dtensor_class()
    return DTensor is not None and isinstance(t, DTensor)


def _bump_versions(tensors):
    """Advance autograd versions as an in-place op would (kernels/adam8bit_blockwise.bump_versions, without its
    Triton import: the torch path runs here too)."""
    increment = getattr(torch.autograd.graph, "increment_version", None)
    if increment is None:
        return
    for t in tensors:
        try:
            increment(t)
        except Exception:  # no counter (inference tensor)
            pass


def _shard_ordinal(p):
    """Which shard of a DTensor this rank steps: its coordinate over the mesh dims that shard p (0 for a plain or
    replicated tensor, so replicas draw the same rounding). Folded into the rounding seed so shards of one weight
    draw distinct noise instead of repeating one sequence."""
    if not _is_dtensor(p):
        return 0
    try:
        from torch.distributed.tensor import Shard

        coord = p.device_mesh.get_coordinate()
        if coord is None:
            return 0
        ordinal = 0
        for dim, placement in enumerate(p.placements):
            # FSDP2 over TP gives the dp dim a _StridedShard, not a Shard subclass on newer torch.
            if isinstance(placement, Shard) or any(
                c.__name__ in ("_StridedShard", "StridedShard") for c in type(placement).__mro__
            ):
                ordinal = ordinal * p.device_mesh.size(dim) + coord[dim]
        return ordinal
    except Exception:
        return 0


def _seed_index(base, count, p):
    """The rounding seed index of weight `base` (of `count`) for this rank's shard of p: shards of one weight
    and different weights never share an index, replicas do."""
    return base + count * _shard_ordinal(p)


def _local(t):
    """The plain local tensor of a DTensor (shares its storage), else t."""
    DTensor = _dtensor_class()
    if DTensor is not None and isinstance(t, DTensor):
        return t._local_tensor
    return t


def _overlapping(spans):
    """Positions of the spans (device, start byte, end byte) that share a byte with another span."""
    hit, last, end = set(), None, None  # last: the span reaching furthest so far on this device
    for i in sorted(range(len(spans)), key = spans.__getitem__):
        dev, start, stop = spans[i]
        if start == stop:
            continue
        if last is not None and spans[last][0] == dev and start < end:
            hit.update((i, last))
        if last is None or spans[last][0] != dev or stop > end:
            last, end = i, stop
    return frozenset(hit)


_PLAIN_TENSORS = (torch.nn.Parameter, torch.Tensor)


def _span(t):
    """(device, first byte, one past the last byte) that t can address."""
    n = t.numel()
    if n == 0:
        return (t.get_device(), 0, 0)
    if t.is_contiguous():
        extent = n
    else:
        extent = 1 + sum((s - 1) * abs(st) for s, st in zip(t.shape, t.stride()))
    start = t.data_ptr()
    return (t.get_device(), start, start + extent * t.element_size())


def _chunks(n, cols):
    width = cols if cols else BLOCK
    rows = n // width
    step_rows = max(1, _CHUNK_ROWS_ELEMS // width)
    for r0 in range(0, rows, step_rows):
        yield r0 * width, min(rows, r0 + step_rows) * width


def _dequantize_4bit(st, n, table, eps):
    tab = table.to(st["m_scale"].device)
    nf4, lv = tab[0:16], tab[32:48]
    cols = st["v_col"].numel() if "v_col" in st else 0
    m = torch.empty(n, dtype = torch.float32, device = tab.device)
    v = torch.empty(n, dtype = torch.float32, device = tab.device)
    for e0, e1 in _chunks(n, cols):
        b0, b1 = e0 // BLOCK, e1 // BLOCK
        nb = st["v_scale"][b0:b1].repeat_interleave(BLOCK)
        if cols:
            nb = torch.minimum(nb.view(-1, cols), st["v_col"][None, :]).reshape(-1)
        sq = lv[_unpack(st["v_codes"][e0 // 2 : e1 // 2])].reshape(-1) * nb
        mq = nf4[_unpack(st["m_codes"][e0 // 2 : e1 // 2])].reshape(-1)
        m[e0:e1] = mq * st["m_scale"][b0:b1].repeat_interleave(BLOCK) * (sq + eps)
        v[e0:e1] = sq * sq
    return m, v


def _quantize_4bit(m, v, st, table, eps, seed):
    tab = table.to(st["m_scale"].device)
    lv = tab[32:48]
    n = m.numel()
    # Chunked so a dense restore never materializes a whole float32 copy of m or sqrt(v).
    m, v = m.reshape(-1), v.reshape(-1)
    cols = st["v_col"].numel() if "v_col" in st else 0
    if cols:
        # clamp and sqrt are monotone, so sqrt(max) == max(sqrt).
        col = torch.zeros(cols, dtype = torch.float32, device = v.device)
        for e0, e1 in _chunks(n, cols):
            col = torch.maximum(col, v[e0:e1].view(-1, cols).amax(0).float())
        st["v_col"].copy_(col.to(tab.device).clamp_min_(0).sqrt_())
    for e0, e1 in _chunks(n, cols):
        b0, b1 = e0 // BLOCK, e1 // BLOCK
        sc = (
            v[e0:e1].to(device = tab.device, dtype = torch.float32).clamp_min(0).sqrt_()
        )  # never in place on v
        vsn = sc.view(-1, BLOCK).amax(1)
        nn = vsn.repeat_interleave(BLOCK)
        if cols:
            nn = torch.minimum(nn.view(-1, cols), st["v_col"][None, :]).reshape(-1)
        idx = torch.arange(e0, e1, dtype = torch.int64, device = tab.device)
        q = _sr_code(sc, nn, lv, idx, seed)
        st["v_codes"][e0 // 2 : e1 // 2] = _pack(q)
        st["v_scale"][b0:b1] = vsn
        r = (m[e0:e1].to(device = tab.device, dtype = torch.float32) / (lv[q] * nn + eps)).view(
            -1, BLOCK
        )
        msn = r.abs().amax(1)
        st["m_codes"][e0 // 2 : e1 // 2] = _pack(_nf4_code(r, msn[:, None], tab[16:31]))
        st["m_scale"][b0:b1] = msn


_CAPABILITY = {}


def _triton_dtype_ok(p):
    """bfloat16 needs sm80+ on Triton 3.2, which emits sm80-only bf16 conversions (a T4 is sm75)."""
    if p.dtype != torch.bfloat16:
        return True
    index = p.device.index if p.device.index is not None else torch.cuda.current_device()
    if index not in _CAPABILITY:
        _CAPABILITY[index] = torch.cuda.get_device_capability(index)[0]
    return _CAPABILITY[index] >= 8


def _launch_failed(error):
    # Other errors fall back to the torch path; OOM, torch._dynamo errors and an already applied step re-raise.
    if type(error).__name__ == "StepAppliedError":
        return False
    if isinstance(
        error, torch.OutOfMemoryError if hasattr(torch, "OutOfMemoryError") else MemoryError
    ):
        return False
    return not type(error).__module__.startswith("torch._dynamo")


class _Seeds:
    def __call__(self, step, index):
        return ((int(step) * 0x9E3779B1) & 0x3FFFFFFF) + 2 * int(index)


def _from_local_keep_device(local, mesh, placements, shape, stride):
    """DTensor.from_local, except a local shard off the mesh's device type (FSDP2 CPUOffloadPolicy keeps
    shards on the host under a GPU mesh) stays where it is; from_local would move it to the mesh device."""
    DTensor = _dtensor_class()
    if local.device.type == mesh.device_type:
        return DTensor.from_local(
            local, mesh, placements, run_check = False, shape = shape, stride = stride
        )
    try:
        from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
    except ImportError:
        from torch.distributed._tensor._dtensor_spec import DTensorSpec, TensorMeta
    spec = DTensorSpec(
        mesh,
        tuple(placements),
        tensor_meta = TensorMeta(torch.Size(shape), tuple(stride), local.dtype),
    )
    return DTensor(local, spec, requires_grad = False)


class AdamW4bit(torch.optim.Optimizer):
    # Every step path rounds bfloat16 weights stochastically: automatic bfloat16 LoRA adapters stay bfloat16.
    _unsloth_rounds_bf16 = True

    def __init__(
        self,
        params,
        lr = 1e-3,
        betas = (0.9, 0.999),
        eps = 1e-8,
        weight_decay = 1e-2,
        min_4bit_numel = 4096,
    ):
        if not 0.0 <= lr:
            raise ValueError(f"Unsloth: AdamW4bit needs lr >= 0, got {lr}.")
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Unsloth: AdamW4bit betas must be in [0, 1), got {betas}.")
        if not 0.0 <= eps:
            raise ValueError(f"Unsloth: AdamW4bit needs eps >= 0, got {eps}.")
        super().__init__(params, dict(lr = lr, betas = betas, eps = eps, weight_decay = weight_decay))
        self.min_4bit_numel = int(min_4bit_numel)
        self._table = _table()
        self._tables = {}
        self._plans = {}
        # Seeds depend on step and weight position only: resumes and data-parallel replicas draw the same bits.
        self._seed = _Seeds()
        self._columns = os.environ.get("UNSLOTH_ADAMW_4BIT_COLUMNS", "1") != "0"
        self._use_triton = os.environ.get("UNSLOTH_ADAMW_4BIT_TRITON", "1") != "0"
        self._use_multi = os.environ.get("UNSLOTH_ADAMW_4BIT_MULTI", "1") != "0"
        self.kernel_calls = 0  # _step_launch calls, not CUDA kernels (engagement count)
        self.kernel_32bit_calls = 0
        self.kernel_8bit_calls = 0  # 8-bit state (embedding) kernel launches (engagement count)
        self.native_cpu_calls = 0  # engagement count
        self._numels_8bit = (
            frozenset()
        )  # weights (by full element count) with 8-bit state, set by FromTrainer

    def _bits(
        self,
        p,
        group,
        full_numel = None,
        outer = None,
    ):
        """State bits of p: a group's optim_bits 32 / 8 (embeddings), else 4 where the weight fits 4-bit blocks."""
        bits = int(group.get("optim_bits", 4))
        if bits in (8, 32):
            return bits
        full = p.numel() if full_numel is None else full_numel
        if full in self.__dict__.get("_numels_8bit", ()):
            return 8
        quantized = full >= self.min_4bit_numel and p.numel() % BLOCK == 0
        # Only rows that would take 4-bit move: smaller ones keep their fp32 state.
        if quantized and self._is_token_row(p if outer is None else outer):
            return self.embedding_bits
        return 4 if quantized else 32

    def _is_token_row(self, t):
        # A tag on the parameter, not its position or id: in-backward subset steps and state offload rebuild
        # param_groups, and FSDP2 replaces a DTensor's local tensor at lazy init.
        key = self.__dict__.get("_token_row_key")
        if key is None:
            return False
        origin = getattr(t, "_unsloth_flat_origin", None)
        return key in getattr(t, _TOKEN_ROW_TAG, ()) or key in getattr(origin, _TOKEN_ROW_TAG, ())

    def _unsloth_retag_token_rows(self):
        """Tag the token rows again by their construction positions: accelerate's FSDP2 prepare swaps the
        parameters in place after the optimizer is built."""
        key, groups = self.__dict__.get("_token_row_key"), self.param_groups
        for i, j in self.__dict__.get("_token_row_slots", ()):
            if i < len(groups) and j < len(groups[i]["params"]):
                _tag_token_row(groups[i]["params"][j], key)

    def _quantized(
        self,
        p,
        group,
        full_numel = None,
    ):
        return self._bits(p, group, full_numel) == 4

    def _init_state(
        self,
        p,
        st,
        group,
        full_numel = None,
        dense = False,
        outer = None,
    ):
        st["step"] = torch.zeros((), dtype = torch.float32)
        dev, n = p.device, p.numel()
        bits = 32 if dense else self._bits(p, group, full_numel, outer)
        if bits == 32:
            st["exp_avg"] = torch.zeros(p.shape, dtype = torch.float32, device = dev)
            st["exp_avg_sq"] = torch.zeros(p.shape, dtype = torch.float32, device = dev)
            return
        if bits == 8:
            # bitsandbytes' blockwise 8-bit Adam layout and keys (portable resume reads them as it does bnb's).
            blocks = -(n // -BLOCK_8BIT)
            st["state1"] = torch.zeros(p.shape, dtype = torch.uint8, device = dev)
            st["state2"] = torch.zeros(p.shape, dtype = torch.uint8, device = dev)
            st["absmax1"] = torch.zeros(blocks, dtype = torch.float32, device = dev)
            st["absmax2"] = torch.zeros(blocks, dtype = torch.float32, device = dev)
            st["qmap1"], st["qmap2"] = (t.clone() for t in _maps_8bit(dev))
            return
        st["m_codes"] = torch.full((n // 2,), 0x77, dtype = torch.uint8, device = dev)
        st["m_scale"] = torch.zeros(n // BLOCK, dtype = torch.float32, device = dev)
        st["v_codes"] = torch.zeros(n // 2, dtype = torch.uint8, device = dev)
        st["v_scale"] = torch.zeros(n // BLOCK, dtype = torch.float32, device = dev)
        if self._columns and _cols(p):
            st["v_col"] = torch.zeros(_cols(p), dtype = torch.float32, device = dev)

    def _table_on(self, device):
        table = self._tables.get(device)
        if table is None:
            table = self._tables[device] = self._table.to(device)
        return table

    def _scalars(self, group, t):
        b1, b2 = group["betas"]
        lr = group["lr"]
        return lr / (1.0 - b1**t), 1.0 / math.sqrt(1.0 - b2**t), 1.0 - lr * group["weight_decay"]

    def _step_one(self, p, g, st, group, index):
        base = getattr(p, "_unsloth_flat_offset", 0)
        b1, b2 = group["betas"]
        eps = group["eps"]
        step_size, inv_sqrt_bc2, wd_factor = self._scalars(group, float(st["step"]))
        if "state1" in st:
            self._step_8bit(p, g, st, group, index, base, step_size, inv_sqrt_bc2, wd_factor)
            return
        if "exp_avg" in st:
            done = False
            if self._use_triton and p.is_cuda and p.is_contiguous() and _triton_dtype_ok(p):
                from ..kernels.adamw_4bit import adamw_32bit_sr_step
                try:
                    adamw_32bit_sr_step(p, g, st["exp_avg"], st["exp_avg_sq"], b1, b2, eps, wd_factor,
                                        step_size, inv_sqrt_bc2, self._seed(st["step"], index), base)  # fmt: skip
                    done = True
                except Exception as error:
                    if not _launch_failed(error):
                        raise
                    print(
                        f"Unsloth: AdamW4bit Triton kernels failed ({type(error).__name__}); using the torch path."
                    )
                    self._use_triton = False
            if not done:
                _step_32bit_torch(p, g, st["exp_avg"], st["exp_avg_sq"], b1, b2, eps, wd_factor,
                                  step_size, inv_sqrt_bc2, self._seed(st["step"], index), base)  # fmt: skip
            return
        table, seed = self._table_on(p.device), self._seed(st["step"], index)
        if p.device.type == "cpu" and _native_cpu_step(p, g, st, table, b1, b2, eps, wd_factor, step_size,
                                                        inv_sqrt_bc2, seed):  # fmt: skip
            self.native_cpu_calls += 1
            return
        _step_4bit_torch(p, g, st, table, b1, b2, eps, wd_factor, step_size, inv_sqrt_bc2, seed)

    def _step_8bit(self, p, g, st, group, index, base, step_size, inv_sqrt_bc2, wd_factor):
        b1, b2 = group["betas"]
        eps = group["eps"]
        seed = self._seed(st["step"], index)
        if (
            self._use_triton
            and p.is_cuda
            and p.is_contiguous()
            and g.dtype == p.dtype
            and p.dtype in (torch.float32, torch.float16, torch.bfloat16)
            and _triton_dtype_ok(p)
            and base == 0
        ):
            try:
                from ..kernels.adam8bit_blockwise import MultiTensorPlan, bump_versions

                # Built per step (one or two embeddings): a cached plan would pin state offload's staged views.
                plan = MultiTensorPlan([p], [{**st, "step": int(st["step"]) - 1}], [0], True)
                plan.set_grads([g])
                plan.set_seeds([seed] if p.dtype is torch.bfloat16 else None)
                plan.launch(
                    [(group["lr"], b1, b2, eps, group["weight_decay"])],
                    decay_before = True,
                    own = True,
                )
                bump_versions([p])
                self.kernel_8bit_calls = getattr(self, "kernel_8bit_calls", 0) + 1
                return
            except Exception as error:
                if not _launch_failed(error):
                    raise
                print(
                    f"Unsloth: AdamW4bit 8-bit Triton kernel failed ({type(error).__name__}); using the torch path."
                )
                self._use_triton = False
        _step_8bit_torch(p, g, st, b1, b2, eps, wd_factor, step_size, inv_sqrt_bc2, seed, base)

    def _step_launch(self, items):
        from ..kernels.adamw_4bit import MultiTensorPlan4bit

        groups = sorted({it[3] for it in items})
        slot = {gi: k for k, gi in enumerate(groups)}
        key = tuple(
            (p.data_ptr(), p.numel(), st["m_codes"].data_ptr(), st["m_scale"].data_ptr(),
             st["v_codes"].data_ptr(), st["v_scale"].data_ptr(),
             st["v_col"].data_ptr() if "v_col" in st else 0, slot[gi], index)
            for p, _, st, gi, index in items
        )  # fmt: skip
        plan = self._plans.get(key)
        if plan is None:
            if len(self._plans) >= _MAX_PLANS:
                self._plans.clear()
            plan = self._plans[key] = MultiTensorPlan4bit(
                [it[0] for it in items],
                [it[2] for it in items],
                [slot[it[3]] for it in items],
                [it[4] for it in items],
            )
        plan.set_grads([it[1] for it in items])
        first = self.param_groups[groups[0]]
        b1, b2 = first["betas"]
        t = float(items[0][2]["step"])
        step_sizes, wd_factors = [0.0] * 4, [1.0] * 4
        for gi in groups:
            step_sizes[slot[gi]], inv_sqrt_bc2, wd_factors[slot[gi]] = self._scalars(
                self.param_groups[gi], t
            )
        plan.launch(self._table_on(items[0][0].device), b1, b2, first["eps"], inv_sqrt_bc2, step_sizes,
                    wd_factors, self._seed(t, 0))  # fmt: skip
        from ..kernels.adam8bit_blockwise import bump_versions

        bump_versions([it[0] for it in items])
        self.kernel_calls += 1

    def _launch_4bit(self, chunk_items):
        try:
            self._step_launch(chunk_items)
        except Exception as error:
            # Compile errors raise before the launch, so no state was written yet.
            if not _launch_failed(error):
                raise
            if self._use_triton:
                print(
                    f"Unsloth: AdamW4bit Triton kernels failed ({type(error).__name__}); using the torch path."
                )
            self._use_triton = False
            for p, g, st, gi, index in chunk_items:
                self._step_one(p, g, st, self.param_groups[gi], index)

    def _step_launch_32bit(self, items):
        from ..kernels.adamw_4bit import MultiTensorPlan32bit
        from ..kernels.adam8bit_blockwise import bump_versions

        groups = sorted({it[3] for it in items})
        slot = {gi: k for k, gi in enumerate(groups)}
        key = tuple(
            (
                p.data_ptr(),
                p.numel(),
                st["exp_avg"].data_ptr(),
                st["exp_avg_sq"].data_ptr(),
                slot[gi],
            )
            for p, _, st, gi, _ in items
        )
        # Own cache: a float32 plan that keeps missing never evicts the 4-bit plans.
        plans = self.__dict__.setdefault("_plans_32bit", {})
        plan = plans.get(key)
        if plan is None:
            if len(plans) >= _MAX_PLANS:
                plans.clear()
            plan = plans[key] = MultiTensorPlan32bit(
                [it[0] for it in items], [it[2] for it in items], [slot[it[3]] for it in items]
            )
        plan.set_grads([it[1] for it in items])
        first = self.param_groups[groups[0]]
        b1, b2 = first["betas"]
        t = float(items[0][2]["step"])
        step_sizes, wd_factors = [0.0] * 4, [1.0] * 4
        for gi in groups:
            step_sizes[slot[gi]], inv_sqrt_bc2, wd_factors[slot[gi]] = self._scalars(
                self.param_groups[gi], t
            )
        plan.launch(b1, b2, first["eps"], inv_sqrt_bc2, step_sizes, wd_factors,
                    [self._seed(t, it[4]) for it in items])  # fmt: skip
        bump_versions([it[0] for it in items])
        self.kernel_32bit_calls = getattr(self, "kernel_32bit_calls", 0) + 1

    def _overlap_positions(self):
        """Positions (among weights with a gradient, in step order) of weights sharing bytes with another one,
        repeats included, across both state kinds. The batched launches run after the loop, so such a weight steps
        alone, in step order. Swept again only when a pointer, shape or stride changes (set_ can restride a view
        in place). None (no float32-state batch this step) when a weight has no addressable storage."""
        try:
            local = [
                p if type(p) in _PLAIN_TENSORS else _local(p)
                for group in self.param_groups
                for p in group["params"]
                if p.grad is not None
            ]
            # A contiguous tensor's span is its pointer and size; any other's also needs its shape and stride.
            key = tuple(
                (t.data_ptr(), t.nbytes)
                if t.is_contiguous()
                else (t.data_ptr(), t.shape, t.stride())
                for t in local
            )
            cached = self.__dict__.get("_overlap_cache")
            if cached is not None and cached[0] == key:
                return cached[1]
            hit = _overlapping([_span(t) for t in local])
        except Exception:
            return None
        self.__dict__["_overlap_cache"] = (key, hit)
        return hit

    @torch.no_grad()
    def step(self, closure = None):
        if torch.cuda.is_initialized() and torch.cuda.is_current_stream_capturing():
            # The step count, bias corrections and seeds are host values baked into the launches: a replayed
            # graph would repeat one step's scalars and never advance the state's step.
            raise RuntimeError(
                "Unsloth: AdamW4bit cannot be captured in a CUDA graph; call step() eagerly."
            )
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        batches, batches32 = {}, {}
        base = -1
        order = self.__dict__.get("_param_order", {})
        # A shard's seed index moves by a multiple of the weight count: no two weights or shards share one.
        # State offload's element ranges stand in for their weight: count each weight once.
        count = max(
            len(order),
            sum(
                getattr(p, "_unsloth_flat_offset", 0) == 0
                for g in self.param_groups
                for p in g["params"]
            ),
        )
        outer = []  # DTensor weights: their versions advance too (autograd may have saved the DTensor itself)
        # Traced (torch.compile) steps skip the pointer sweep, which Dynamo cannot trace: float32-state weights then
        # step one by one.
        overlap = (
            self._overlap_positions()
            if self._use_triton and not torch.compiler.is_compiling()
            else None
        )
        pos = -1
        for gi, group in enumerate(self.param_groups):
            for p in group["params"]:
                if p.grad is None:
                    continue
                pos += 1
                # Position among all weights, so a subset step (in-backward tier) seeds as the full step does.
                origin = getattr(p, "_unsloth_flat_origin", None)
                base = order.get(id(p if origin is None else origin), base + 1)
                index = base
                if p.grad.is_sparse:
                    raise RuntimeError("Unsloth: AdamW4bit does not support sparse gradients.")
                st = self.state[p]
                full_numel = p.numel()
                # A pending Partial grad is placed like its weight first, or the replicas would step apart.
                grad = p.grad
                if (
                    _is_dtensor(grad)
                    and _is_dtensor(p)
                    and tuple(grad.placements) != tuple(p.placements)
                ):
                    grad = grad.redistribute(p.device_mesh, p.placements)
                if _is_dtensor(p):
                    outer.append(p)
                    index = _seed_index(base, count, p)
                param = p
                p, grad = _local(p), _local(grad)
                if not st:
                    # Ranges exist only for float32-state weights (_unsloth_tile_state).
                    self._init_state(p, st, group, full_numel, origin is not None, param)
                st["step"] += 1
                if p.numel() == 0:
                    continue
                g = grad if grad.is_contiguous() else grad.contiguous()
                if (
                    "v_codes" in st
                    and self._use_triton
                    and p.is_cuda
                    and p.is_contiguous()
                    and g.dtype == p.dtype
                    and p.dtype in (torch.float32, torch.float16, torch.bfloat16)
                    and _triton_dtype_ok(p)
                ):
                    key = (
                        p.device,
                        p.dtype,
                        float(st["step"]),
                        tuple(group["betas"]),
                        group["eps"],
                    )
                    if overlap is not None and pos in overlap:
                        # Shares bytes with another stepped weight: launch now, in step order.
                        self._launch_4bit([(p, g, st, gi, index)])
                        continue
                    if not self._use_multi:
                        key += (id(p),)
                    batches.setdefault(key, []).append((p, g, st, gi, index))
                elif (
                    "exp_avg" in st
                    and self._use_triton
                    and self._use_multi
                    and not self.__dict__.get("_no_multi_32bit")
                    and overlap is not None
                    and pos not in overlap
                    and origin is None
                    and getattr(p, "_unsloth_flat_offset", 0) == 0
                    and p.is_cuda
                    and p.is_contiguous()
                    and g.dtype == p.dtype
                    and p.dtype in (torch.float32, torch.float16, torch.bfloat16)
                    and _triton_dtype_ok(p)
                ):
                    key = (
                        p.device,
                        p.dtype,
                        float(st["step"]),
                        tuple(group["betas"]),
                        group["eps"],
                    )
                    batches32.setdefault(key, []).append((p, g, st, gi, index))
                else:
                    self._step_one(p, g, st, group, index)
        for items in batches32.values():
            groups = sorted({it[3] for it in items})
            for k in range(0, len(groups), _MAX_GROUPS):
                chunk = set(groups[k : k + _MAX_GROUPS])
                chunk_items = [item for item in items if item[3] in chunk]
                if len(chunk_items) > 1:
                    try:
                        self._step_launch_32bit(chunk_items)
                        continue
                    except Exception as error:
                        # Compile errors raise before the launch, so no state was written yet.
                        if not _launch_failed(error):
                            raise
                        self.__dict__["_no_multi_32bit"] = True
                for p, g, st, gi, index in chunk_items:
                    self._step_one(p, g, st, self.param_groups[gi], index)
        for items in batches.values():
            groups = sorted({it[3] for it in items})
            for k in range(0, len(groups), _MAX_GROUPS):
                chunk = set(groups[k : k + _MAX_GROUPS])
                self._launch_4bit([item for item in items if item[3] in chunk])
        if outer:
            _bump_versions(outer)
        return loss

    _unsloth_per_weight_step = True

    # Float32-state weights step in element ranges (state offload); 4-bit state can't: its scales span the weight.
    _unsloth_tileable_step = True

    def _unsloth_tile_state(self, p, group):
        if self._bits(p, group) != 32:
            return None
        return [("exp_avg", torch.float32), ("exp_avg_sq", torch.float32)]

    def add_param_group(self, param_group):
        super().add_param_group(param_group)
        order = self.__dict__.setdefault("_param_order", {})
        for p in self.param_groups[-1]["params"]:
            order.setdefault(id(p), len(order))

    def state_bytes(self):
        return sum(
            t.numel() * t.element_size()
            for st in self.state.values()
            for k, t in st.items()
            if torch.is_tensor(t) and k != "step"
        )

    # Read by fsdp2_bnb_optim.full_cpu_state_export: state_dict() exports each DTensor param's state per shard.
    _unsloth_exports_local_shards = True

    def _slots(self):
        return [(p, group) for group in self.param_groups for p in group["params"]]

    def state_dict(self):
        """DTensor params export float32 moments sharded like the param (not tied to the world size)."""
        state_dict = super().state_dict()
        DTensor = _dtensor_class()
        slots = self._slots()
        if DTensor is None or not any(isinstance(p, DTensor) for p, _ in slots):
            return state_dict
        to_cpu = getattr(self, "_unsloth_full_cpu_export", False)
        writer_rank = getattr(self, "_unsloth_full_cpu_export_rank", 0)
        packed = (
            not to_cpu
            and getattr(self, "_unsloth_dcp_export", False)
            and os.environ.get("UNSLOTH_ADAMW_4BIT_DCP_PACKED", "1") != "0"
        )
        exported = {}
        for index, raw in state_dict["state"].items():
            p, group = slots[index]
            if packed and _packed_shard_dim(p, raw) is not None:
                raw = self._export_packed(p, raw)
            elif isinstance(p, DTensor):
                shape = _full_m_scale_shape(p, raw) if to_cpu else None
                if shape is not None:
                    scale = raw["m_scale"]
                    if scale.numel() < shape[1]:
                        scale = torch.nn.functional.pad(scale, (0, shape[1] - scale.numel()))
                raw = self._export_shard(p, raw, group, self._table)
                if to_cpu:
                    from ..models.fsdp2_bnb_optim import _gather_to_cpu
                    if shape is not None:
                        # One row per shard. Keep the scale lost to roundoff in m * (sqrt(v) + eps).
                        raw["_unsloth_m_scale"] = _from_local_keep_device(
                            scale.reshape(1, -1), p.device_mesh, p.placements, shape, (shape[1], 1)
                        )
                    raw = _gather_to_cpu(raw, writer_rank)
            exported[index] = raw
        state_dict["state"] = exported
        return state_dict

    @staticmethod
    def _export_shard(p, raw, group, codebook):
        local = p._local_tensor
        if "m_codes" in raw:
            m, v = _dequantize_4bit(raw, local.numel(), codebook, group["eps"])
        elif "state1" in raw:
            m = _dequantize_8bit(raw["state1"], raw["absmax1"], raw["qmap1"].float())
            v = _dequantize_8bit(raw["state2"], raw["absmax2"], raw["qmap2"].float())
        elif "exp_avg" in raw:
            m, v = raw["exp_avg"], raw["exp_avg_sq"]
        else:
            m = v = torch.zeros(local.numel(), dtype = torch.float32, device = local.device)
        # CPUOffloadPolicy keeps shards on the host: from_local would move every moment to the GPU.
        out = {"step": raw["step"]}
        for key, value in (("exp_avg", m), ("exp_avg_sq", v)):
            out[key] = _from_local_keep_device(
                value.reshape(local.shape).to(local.device),
                p.device_mesh,
                p.placements,
                p.shape,
                p.stride(),
            )
        return out

    _unsloth_dcp_per_shard_keys = ("v_col",)

    def _export_packed(self, p, raw):
        local = p._local_tensor
        rows, width = local.shape[0], math.prod(p.shape[1:])
        total = p.shape[0]
        if width % BLOCK:
            # Width not a block multiple (LoRA B): shards own whole blocks, so scale per block, not per row.
            total, rows, width = p.numel() // BLOCK, local.numel() // BLOCK, BLOCK
        mesh = p.device_mesh

        def sharded(
            t,
            cols,
            total_rows = total,
            local_rows = rows,
        ):
            return _from_local_keep_device(
                t.reshape(local_rows, cols).to(local.device),
                mesh,
                p.placements,
                torch.Size((total_rows, cols)),
                (cols, 1),
            )

        out = {k: v for k, v in raw.items() if not torch.is_tensor(v) or k == "step"}
        for key, cols in (
            ("m_codes", width // 2), ("v_codes", width // 2),
            ("m_scale", width // BLOCK), ("v_scale", width // BLOCK),
        ):  # fmt: skip
            out[key] = sharded(raw[key], cols)
        if "v_col" in raw:
            shards = mesh.size(_packed_shard_dim(p, raw))
            out["v_col"] = sharded(raw["v_col"], p.shape[-1], shards, 1)
        return out

    @staticmethod
    def _import_packed(p, st, eps, codebook):
        local = _local(p)
        width = math.prod(p.shape[1:])
        rows = local.shape[0]
        offset = (0,) * p.dim()
        if _is_dtensor(p):
            from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
            offset = compute_local_shape_and_global_offset(p.shape, p.device_mesh, p.placements)[1]
        r0 = offset[0]
        whole_rows = local.shape[1:] == p.shape[1:]
        tail = tuple(slice(o, o + n) for o, n in zip(offset[1:], local.shape[1:]))
        if width % BLOCK:
            start, n = r0 * width, rows * width
            if not whole_rows or start % BLOCK or n % BLOCK:
                # Layout cuts through blocks. DCP reads whole tensors, so decode only the covering blocks.
                first, stop = start // BLOCK, (start + n + BLOCK - 1) // BLOCK
                keys = ("m_codes", "v_codes", "m_scale", "v_scale")
                raw = {k: st[k][first:stop].reshape(-1) for k in keys}
                out = {k: v for k, v in st.items() if k not in keys}
                m, v = _dequantize_4bit(raw, (stop - first) * BLOCK, codebook, eps)
                skip = start % BLOCK
                for k, t in (("exp_avg", m), ("exp_avg_sq", v)):
                    out[k] = t[skip : skip + n].view(rows, width)[(slice(None), *tail)].contiguous()
                return out
            r0, rows, width = start // BLOCK, n // BLOCK, BLOCK
        flat = {}
        for key, cols in (
            ("m_codes", width // 2), ("v_codes", width // 2),
            ("m_scale", width // BLOCK), ("v_scale", width // BLOCK),
        ):  # fmt: skip
            value = st[key]
            value = _local(value) if _is_dtensor(value) else value[r0 : r0 + rows]
            if value.numel() != rows * cols:
                raise ValueError(
                    f"Unsloth: AdamW4bit packed state '{key}' has {value.numel()} elements for {rows} rows of "
                    f"{width} on this rank."
                )
            flat[key] = value.reshape(-1)
        out = {k: v for k, v in st.items() if k not in flat and k != "v_col"}
        col = st.get("v_col")
        if _is_dtensor(col) and _local(col).shape[0] == 1 and _is_dtensor(st["m_codes"]):
            # Target made like this one: same shards, so the row is this shard's own.
            out.update(flat)
            out["v_col"] = _local(col).reshape(-1)
            return out
        if col is None:
            table, spans = None, [(None, 0, rows)]
        else:
            table = col.full_tensor() if _is_dtensor(col) else col
            per = -(-p.shape[0] // table.shape[0])  # torch's Shard(0) row split at save time
            spans = []
            for k in range(table.shape[0]):
                a, b = max(r0, k * per), min(r0 + rows, (k + 1) * per)
                if a < b:
                    spans.append((k, a - r0, b - r0))
        if whole_rows and table is None:
            out.update(flat)
            return out
        if whole_rows and len(spans) == 1 and spans[0][1:] == (0, rows):
            k = spans[0][0]
            if k * per == r0 and min(p.shape[0], (k + 1) * per) == r0 + rows:
                out.update(flat)
                out["v_col"] = table[k].reshape(-1).to(flat["m_scale"].device).clone()
                return out
        m = torch.empty(rows, width, dtype = torch.float32)
        v = torch.empty(rows, width, dtype = torch.float32)
        half, nb = width // 2, width // BLOCK
        for k, a, b in spans:
            sub = {
                "m_codes": flat["m_codes"][a * half : b * half].cpu(),
                "v_codes": flat["v_codes"][a * half : b * half].cpu(),
                "m_scale": flat["m_scale"][a * nb : b * nb].cpu(),
                "v_scale": flat["v_scale"][a * nb : b * nb].cpu(),
            }
            if k is not None:
                sub["v_col"] = table[k].reshape(-1).cpu()
            dm, dv = _dequantize_4bit(sub, (b - a) * width, codebook, eps)
            m[a:b], v[a:b] = dm.view(b - a, width), dv.view(b - a, width)
        for key, t in (("exp_avg", m), ("exp_avg_sq", v)):
            out[key] = t.view(rows, *p.shape[1:])[(slice(None), *tail)].contiguous()
        return out

    def _load_dense(self, p, group, index, m, v):
        local = _local(p)
        m, v = _local(m), _local(v)
        if m.numel() != local.numel() or v.numel() != local.numel():
            raise ValueError(
                f"Unsloth: AdamW4bit state for a parameter of {local.numel()} elements on this rank has "
                f"{m.numel()} / {v.numel()} elements (exp_avg / exp_avg_sq)."
            )
        step = float(self.state[p].get("step", 0))
        self.state[p]["step"] = torch.tensor(step, dtype = torch.float32)
        # Returned unplaced: the caller's state policy (state offload) decides where they live.
        bits = self._bits(local, group, p.numel(), p)
        if bits == 8:
            st = {}
            self._init_state(local, st, group, p.numel(), outer = p)
            st.pop("step")
            for key, value in (("1", m), ("2", v)):
                value = value.reshape(-1)
                for e0, e1 in _chunks_8bit(local.numel()):
                    chunk = value[e0:e1].to(local.device, torch.float32)
                    _store_8bit(
                        st, key, chunk, e0, e1, st["qmap" + key].float(), recover_signed = key == "1"
                    )
            _floor_8bit_v(st)
            return st
        if bits == 32:
            return {
                "exp_avg": m.reshape(local.shape).to(
                    torch.float32, copy = True, memory_format = torch.contiguous_format
                ),
                "exp_avg_sq": v.reshape(local.shape).to(
                    torch.float32, copy = True, memory_format = torch.contiguous_format
                ),
            }
        st = {}
        self._init_state(local, st, group, p.numel(), outer = p)
        st.pop("step")
        if local.numel():
            _quantize_4bit(m, v, st, self._table, group["eps"], self._seed(step, index))
        return st

    def load_state_dict(self, state_dict):
        """float32 moments are copied or requantized (not bitwise: v rounds stochastically)."""
        # torch would cast float32 scales / moments to the weight dtype: load only the steps, then place each
        # tensor via torch's state policy (state offload swaps it to keep state on the host). Hooks run here so
        # pre hooks see the full dict and post hooks the full state.
        pre_hooks = self.__dict__.get("_optimizer_load_state_dict_pre_hooks") or {}
        post_hooks = self.__dict__.get("_optimizer_load_state_dict_post_hooks") or {}
        state_dict = state_dict.copy()
        for hook in list(pre_hooks.values()):
            result = hook(self, state_dict)
            if result is not None:
                state_dict = result
        ids = [i for g in state_dict["param_groups"] for i in g["params"]]
        id_set = set(ids)
        saved, dense = {}, {}
        saved_eps = {i: g.get("eps", 1e-8) for g in state_dict["param_groups"] for i in g["params"]}
        bits = {}
        for saved_group, group in zip(state_dict["param_groups"], self.param_groups):
            if "optim_bits" not in group and "optim_bits" in saved_group:
                group = {
                    **group,
                    "optim_bits": saved_group["optim_bits"],
                }  # what the load below keeps
            for i, p in zip(saved_group["params"], group["params"]):
                bits[i] = self._bits(_local(p), group, p.numel(), p)
        light = dict(state_dict)
        light["state"] = {}
        slot_of = dict(zip(ids, self._slots()))
        for key, st in state_dict["state"].items():
            if isinstance(st, dict) and isinstance(st.get(_BNB_WRAPPED), dict):
                st = {**{k: v for k, v in st.items() if k != _BNB_WRAPPED}, **st[_BNB_WRAPPED]}
            if key in slot_of and isinstance(st, dict) and _is_packed_dcp_entry(st):
                st = self._import_packed(slot_of[key][0], st, saved_eps[key], self._table)
            if key in id_set and isinstance(st, dict) and "exp_avg" in st and "exp_avg_sq" in st:
                if "exp_avg_absmax" in st or "exp_avg_sq_absmax" in st:
                    # UNSLOTH_CPU_OPTIMIZER_STEP's 8-bit moments (codes + per-block absmax): decode on the host.
                    dense[key] = (st, saved_eps[key])
                else:
                    dense[key] = (st["exp_avg"], st["exp_avg_sq"])
                light["state"][key] = {k: v for k, v in st.items() if k == "step"}
            elif (
                key in id_set
                and isinstance(st, dict)
                and _saved_bits(st) is None
                and all(
                    torch.is_tensor(st.get(k)) and st[k].is_floating_point()
                    for k in ("state1", "state2")
                )
            ):
                # bitsandbytes 32-bit state (small weights of its 8-bit optimizers): state1 / state2 are m / v
                dense[key] = (st["state1"], st["state2"])
                light["state"][key] = {k: v for k, v in st.items() if k == "step"}
            elif key in bits and isinstance(st, dict) and _saved_bits(st) not in (None, bits[key]):
                # Saved at another embedding precision: requantize, as from float32 moments (decoded one weight
                # at a time, 4-bit with the eps it was encoded with).
                dense[key] = (st, saved_eps[key])
                light["state"][key] = {k: v for k, v in st.items() if k == "step"}
            elif key in id_set and isinstance(st, dict):
                saved[key] = {k: v for k, v in st.items() if torch.is_tensor(v) and k != "step"}
                light["state"][key] = {k: v for k, v in st.items() if k not in saved[key]}
            else:
                light["state"][key] = st  # torch keeps state not mapped to a parameter as is
        names = ("_optimizer_load_state_dict_pre_hooks", "_optimizer_load_state_dict_post_hooks")
        held = {n: self.__dict__[n] for n in names if n in self.__dict__}
        for n in held:
            setattr(self, n, type(held[n])())
        # torch copies the saved group options over the live ones: the live state precision (optim_bits) stays.
        live_bits = [group.get("optim_bits") for group in self.param_groups]
        try:
            super().load_state_dict(light)
        finally:
            for n, hooks in held.items():
                setattr(self, n, hooks)
        for group, value in zip(self.param_groups, live_bits):
            # an unset live precision keeps the saved one, as torch does for every group option
            if value is not None:
                group["optim_bits"] = value
        policy = torch.optim.Optimizer._process_value_according_to_param_policy
        slots = self._slots()
        count = max(len(self.__dict__.get("_param_order", {})), len(slots))
        for index, (i, (p, group)) in enumerate(zip(ids, slots)):
            if i in dense:
                moments = dense.pop(i)
                if isinstance(moments[0], dict):
                    # Decoded on the host: the dense moments are 8 B per element where the packed state was ~1.
                    raw = {k: v.cpu() if torch.is_tensor(v) else v for k, v in moments[0].items()}
                    eps = moments[1]
                    if "m_codes" in raw:
                        moments = _dequantize_4bit(raw, _local(p).numel(), self._table, eps)
                    elif "exp_avg_absmax" in raw or "exp_avg_sq_absmax" in raw:
                        from .cpu_offload_step import float_moments
                        raw = float_moments(raw)
                        moments = (raw["exp_avg"], raw["exp_avg_sq"])
                    else:
                        code1, code2 = raw["qmap1"].float(), raw["qmap2"].float()
                        moments = (_dequantize_8bit(raw["state1"], raw["absmax1"], code1),
                                   _dequantize_8bit(raw["state2"], raw["absmax2"], code2))  # fmt: skip
                values = self._load_dense(p, group, _seed_index(index, count, p), *moments)
                del moments
            else:
                # Own a copy: in-place step increments must not write through to the source state dict.
                step = self.state.get(p, {}).get("step")
                if torch.is_tensor(step):
                    self.state[p]["step"] = step.detach().clone()
                # The steps index codes flat, so a strided copy would be read in the wrong order.
                values = {
                    k: v.clone(memory_format = torch.contiguous_format)
                    for k, v in saved.get(i, {}).items()
                }
                if _saved_bits(values) == 8:
                    _floor_8bit_v(values)
            for k, v in values.items():
                # Fresh copies: the step writes in place, and state offload tracks the object the policy returns.
                stand_in = torch.empty(0, dtype = v.dtype, device = p.device)
                out = policy(stand_in, v, i, state_dict["param_groups"], k)
                if out.dtype != v.dtype:
                    out = v.to(device = out.device, dtype = v.dtype)
                self.state[p][k] = out
        self._plans.clear()
        self.__dict__.pop("_plans_32bit", None)
        for hook in list(post_hooks.values()):
            hook(self)


_TRUE = ("1", "true", "yes")
_FALSE = ("0", "false", "no")


def _packed_shard_dim(p, raw):
    if not _is_dtensor(p) or p.dim() not in (2, 3) or "m_codes" not in raw:
        return None
    from torch.distributed.tensor import Replicate, Shard

    dims = []
    for dim, placement in enumerate(p.placements):
        if type(placement) is Shard and placement.dim == 0:
            dims.append(dim)
        elif not isinstance(placement, Replicate):
            return None
    local = p._local_tensor
    if len(dims) != 1 or raw["m_codes"].numel() * 2 != local.numel():
        return None
    if p.shape[-1] % BLOCK:
        # Decide from the global shape so all ranks agree; shards must split on block boundaries.
        shards = p.device_mesh.size(dims[0])
        if p.dim() != 2 or p.shape[0] % shards or p.numel() % (shards * BLOCK) or "v_col" in raw:
            return None
    return dims[0]


def _full_m_scale_shape(p, raw):
    """One scale per block, padding the shorter last shard to a whole row for the gather."""
    dim = _packed_shard_dim(p, raw)
    if dim is None:
        return None
    shards = p.device_mesh.size(dim)
    rows = (p.shape[0] + shards - 1) // shards
    return torch.Size((shards, rows * math.prod(p.shape[1:]) // BLOCK))


def _is_packed_dcp_entry(st):
    codes = st.get("m_codes")
    return torch.is_tensor(codes) and codes.dim() == 2


def is_adamw_4bit(optim):
    return str(getattr(optim, "value", optim)).strip().lower() == ADAMW_4BIT_NAME


def _items(optim_args):
    return [i for i in str(optim_args or "").replace(" ", "").split(",") if i]


def _has_marker(args):
    return any(i.partition("=")[0] == _MARKER for i in _items(getattr(args, "optim_args", None)))


def is_adamw_4bit_marked(args):
    """The optim_args token counts while optim is still the placeholder, so a later optim change wins."""
    optim = getattr(args, "optim", None)
    optim = str(getattr(optim, "value", optim)).strip().lower()
    # CPU backend: unsloth_zoo re-normalizes the placeholder to adamw_torch_fused (SFTTrainer legacy kwargs).
    cpu_fused = optim == "adamw_torch_fused" and getattr(args, "use_cpu", False) is True
    return (optim == _PLACEHOLDER or cpu_fused) and _has_marker(args)


def _strip_marker(optim_args):
    return ",".join(i for i in _items(optim_args) if i.partition("=")[0] != _MARKER) or None


def _parse_optim_args(optim_args):
    parsed = {}
    for item in _items(optim_args):
        key, _, value = item.partition("=")
        if key == _MARKER:
            continue
        if key == "embedding_32bit":
            if value.lower() not in _TRUE + _FALSE:
                raise ValueError(
                    f"Unsloth: optim = '{ADAMW_4BIT_NAME}' optim_args {key}={value!r} is not a boolean."
                )
            parsed[key] = value.lower() in _TRUE
        elif key == "embedding_bits":
            if value not in ("4", "8", "32"):
                raise ValueError(
                    f"Unsloth: optim = '{ADAMW_4BIT_NAME}' optim_args {key}={value!r} must be 4, 8 or 32."
                )
            parsed[key] = int(value)
        elif key == "min_4bit_numel":
            parsed[key] = int(value)
        else:
            raise ValueError(
                f"Unsloth: optim = '{ADAMW_4BIT_NAME}' does not understand optim_args key {key!r}. "
                "Supported: embedding_bits=4|8|32, embedding_32bit=true|false, min_4bit_numel=<int>."
            )
    return parsed


def get_adamw_4bit_cls_and_kwargs(args):
    kwargs = {
        "lr": args.learning_rate,
        "betas": (args.adam_beta1, args.adam_beta2),
        "eps": args.adam_epsilon,
    }
    kwargs.update(_parse_optim_args(getattr(args, "optim_args", None)))
    return AdamW4bitFromTrainer, kwargs


class AdamW4bitFromTrainer(AdamW4bit):
    """The Trainer passes unnamed param groups, so embeddings are matched by element count."""

    _embedding_numels = ()

    def __init__(
        self,
        params,
        embedding_32bit = False,
        embedding_bits = None,
        embedding_numels = None,
        token_row_ids = (),
        **kwargs,
    ):
        params = list(params)
        if embedding_numels is not None:
            self._embedding_numels = tuple(embedding_numels)
        bits = resolve_embedding_bits(embedding_32bit, embedding_bits)
        self.embedding_bits = bits
        # 8-bit embedding state is routed per weight, so the Trainer's groups (and checkpoints, schedulers) keep
        # their layout; embedding_32bit keeps its own group as before.
        if bits == 32 and self._embedding_numels:
            moved = []
            for group in params:
                if not isinstance(group, dict):
                    continue
                keep = [p for p in group["params"] if p.numel() not in self._embedding_numels]
                emb = [p for p in group["params"] if p.numel() in self._embedding_numels]
                if emb:
                    group["params"] = keep
                    moved.append({**group, "params": emb, "optim_bits": bits})
            params = [g for g in params if not isinstance(g, dict) or g["params"]] + moved
        super().__init__(params, **kwargs)
        if bits == 8 and not embedding_32bit and embedding_bits is None:
            emb = [
                p
                for p, _ in self._slots()
                if p.numel() in self._embedding_numels or id(p) in token_row_ids
            ]
            if emb and cpu_keeps_4bit(emb):
                bits = self.embedding_bits = 4
        if bits == 8:
            self._numels_8bit = frozenset(self._embedding_numels)
        if token_row_ids and bits in (8, 32):
            self._token_row_key = object()
            self._token_row_slots = tuple(
                (i, j)
                for i, group in enumerate(self.param_groups)
                for j, p in enumerate(group["params"])
                if id(p) in token_row_ids
            )
            self._unsloth_retag_token_rows()


def _patch_trainer_get_optimizer_cls_and_kwargs():
    from transformers import Trainer

    original = Trainer.__dict__["get_optimizer_cls_and_kwargs"]
    original = getattr(original, "__func__", original)
    seen, fn = set(), original
    while fn is not None and id(fn) not in seen:
        seen.add(id(fn))
        if getattr(fn, "_unsloth_adamw_4bit", False):
            return
        fn = getattr(fn, "__wrapped__", None)

    def get_optimizer_cls_and_kwargs(args, *other, **kwargs):
        if is_adamw_4bit_marked(args):
            model = other[0] if other else kwargs.get("model", None)
            cls, found = get_adamw_4bit_cls_and_kwargs(args)
            # per call, not on the class: another Trainer's lookup must not change this optimizer's routing
            return cls, {
                **found,
                "embedding_numels": embedding_numels(model),
                "token_row_ids": _token_row_ids(model, found),
            }
        if _has_marker(args):
            import copy
            args = copy.copy(args)
            args.optim_args = _strip_marker(args.optim_args)
        return original(args, *other, **kwargs)

    get_optimizer_cls_and_kwargs._unsloth_adamw_4bit = True
    # Carry the flash_adamw mark over: its patch checks this attribute on the installed function.
    get_optimizer_cls_and_kwargs._unsloth_flash_adamw = getattr(
        original, "_unsloth_flash_adamw", False
    )
    get_optimizer_cls_and_kwargs.__wrapped__ = original
    get_optimizer_cls_and_kwargs.__doc__ = original.__doc__
    Trainer.get_optimizer_cls_and_kwargs = staticmethod(get_optimizer_cls_and_kwargs)


def mark_adamw_4bit(training_args):
    training_args._unsloth_adamw_4bit = True
    optim = getattr(training_args, "optim", None)
    if str(getattr(optim, "value", optim)).strip().lower() == "adamw_torch_fused":
        # CPU backend normalization swapped the placeholder; restore it so saved configs keep it.
        training_args.optim = type(optim)(_PLACEHOLDER) if hasattr(optim, "value") else _PLACEHOLDER
    if not is_adamw_4bit_marked(training_args):
        optim_args = getattr(training_args, "optim_args", None)
        marker = f"{_MARKER}=1"  # key=value: transformers' optim_args parser splits on "="
        training_args.optim_args = f"{marker},{optim_args}" if optim_args else marker
    _patch_trainer_get_optimizer_cls_and_kwargs()
    return training_args


def unmark_adamw_4bit(training_args):
    if getattr(training_args, "_unsloth_adamw_4bit", False):
        training_args._unsloth_adamw_4bit = False
    if _has_marker(training_args):
        training_args.optim_args = _strip_marker(training_args.optim_args)
    return training_args


def _patch_hf_argument_parser():
    try:
        from transformers import HfArgumentParser
    except ImportError:
        return
    original = getattr(HfArgumentParser, "_add_dataclass_arguments", None)
    if original is None or getattr(original, "_unsloth_adamw_4bit", False):
        return

    def _add_dataclass_arguments(self, dtype, *args, **kwargs):
        result = original(self, dtype, *args, **kwargs)
        accepts = getattr(dtype, "_unsloth_accepts_adamw_flash", False)
        if not (accepts or getattr(dtype, "_unsloth_accepts_adamw_4bit", False)):
            return result
        for action in self._actions:
            if action.dest != "optim" or not action.choices or ADAMW_4BIT_NAME in action.choices:
                continue
            action.choices = list(action.choices) + [ADAMW_4BIT_NAME]
            convert = action.type
            if callable(convert):
                action.type = lambda value, convert = convert: (
                    ADAMW_4BIT_NAME if is_adamw_4bit(value) else convert(value)
                )
        return result

    _add_dataclass_arguments._unsloth_adamw_4bit = True
    for attr in ("_unsloth_flash_adamw",):
        if getattr(original, attr, False):
            setattr(_add_dataclass_arguments, attr, True)
    HfArgumentParser._add_dataclass_arguments = _add_dataclass_arguments


_patch_hf_argument_parser()
