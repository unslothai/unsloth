# SPDX-License-Identifier: AGPL-3.0-or-later

"""8-bit Muon momentum: int8 codes, one float32 absmax per 256 values; blocks never span two matrices."""

import os

import torch

try:
    import triton
    import triton.language as tl
except Exception:
    triton = None

BLOCK = 256
_LEVELS = 127.0
_OK = {}
_KERNEL_DEVICES = ("cuda", "xpu")

__all__ = [
    "BLOCK",
    "q8_state",
    "q8_dequantize",
    "q8_update",
    "q8_row_absmax",
    "q8_row_absmax_state",
]


def q8_blocks(matrix_numel):
    return (matrix_numel + BLOCK - 1) // BLOCK


def _matrices(t):
    return t.shape[0] if t.ndim == 3 else 1


def q8_row_absmax(codes, absmax):
    """absmax laid out as q8_state lays it out now: a 2-D weight whose rows are whole blocks keeps one absmax row per
    weight row. Momentum saved before that layout holds the same blocks in one row; other states pass through."""
    if (
        type(codes) is torch.Tensor
        and type(absmax) is torch.Tensor
        and codes.ndim == 2
        and codes.shape[0] > 1
        and codes.shape[1] % BLOCK == 0
        and absmax.ndim == 2
        and absmax.shape[0] == 1
        and absmax.shape[1] * BLOCK == codes.numel()
    ):
        return absmax.reshape(codes.shape[0], codes.shape[1] // BLOCK)
    return absmax


def q8_row_absmax_state(state_dict):
    """q8_row_absmax over an optimizer state dict's entries (a copy where any changes)."""
    entries = state_dict.get("state") if isinstance(state_dict, dict) else None
    if not isinstance(entries, dict):
        return state_dict
    changed = {}
    for key, entry in entries.items():
        if isinstance(entry, dict) and "momentum_absmax" in entry:
            absmax = q8_row_absmax(entry.get("momentum_q"), entry["momentum_absmax"])
            if absmax is not entry["momentum_absmax"]:
                changed[key] = {**entry, "momentum_absmax": absmax}
    if not changed:
        return state_dict
    return {**state_dict, "state": {**entries, **changed}}


def q8_state(like):
    codes = torch.zeros(like.shape, dtype = torch.int8, device = like.device)
    if like.ndim == 2 and like.shape[1] % BLOCK == 0:
        # Rows of whole blocks: one absmax row per weight row (the same blocks), so FSDP2 row shards tile it and a
        # sharded checkpoint loads into one process and back.
        absmax = torch.zeros(
            (like.shape[0], like.shape[1] // BLOCK), dtype = torch.float32, device = like.device
        )
        return codes, absmax
    k = _matrices(like)
    n = like[0].numel() if like.ndim == 3 else like.numel()
    absmax = torch.zeros((k, q8_blocks(n)), dtype = torch.float32, device = like.device)
    return codes, absmax


def _blocked(t, k, n, nb):
    flat = t.reshape(k, n)
    pad = nb * BLOCK - n
    if pad:
        flat = torch.nn.functional.pad(flat, (0, pad))
    return flat.view(k, nb, BLOCK)


def q8_dequantize(
    codes,
    absmax,
    dtype = torch.float32,
):
    k = absmax.shape[0]
    n = codes.numel() // k
    blocks = _blocked(codes.to(torch.float32), k, n, absmax.shape[1])
    values = blocks * (absmax / _LEVELS).unsqueeze(-1)
    return values.reshape(k, -1)[:, :n].reshape(codes.shape).to(dtype)


def q8_quantize_(
    codes,
    absmax,
    values,
    generator = None,
):
    k = absmax.shape[0]
    n = codes.numel() // k
    blocks = _blocked(values.to(torch.float32), k, n, absmax.shape[1])
    amax = blocks.abs().amax(-1)
    scale = torch.where(amax > 0, _LEVELS / amax, torch.zeros_like(amax))
    x = blocks * scale.unsqueeze(-1)
    if generator is not None:
        x = torch.floor(x + torch.rand(x.shape, generator = generator, device = x.device))
    else:
        x = torch.floor(x + 0.5)
    x = x.clamp_(-_LEVELS, _LEVELS)
    codes.copy_(x.reshape(k, -1)[:, :n].reshape(codes.shape).to(torch.int8))
    absmax.copy_(amax)
    return x, amax


if triton is not None:

    @triton.jit(do_not_specialize = ["N", "NB", "SEED", "OFFSET"])
    def _q8_kernel(
        G, Q, S, X, N, NB, SEED, OFFSET, BETA, ONE_MINUS_BETA,
        NESTEROV: tl.constexpr,  # compile-time: drops the lookahead branch when False
        WRITE_X: tl.constexpr,  # compile-time: drops the update store when False
        SR: tl.constexpr,  # compile-time: stochastic vs round-to-nearest rounding
        BLOCK: tl.constexpr,  # tl.arange extent, one fixed value per process
    ):  # fmt: skip
        pid = tl.program_id(0)
        mat = pid // NB
        blk = pid - mat * NB
        inner = blk * BLOCK + tl.arange(0, BLOCK)
        mask = inner < N
        offs = mat.to(tl.int64) * N + inner
        g = tl.load(G + offs, mask = mask, other = 0.0).to(tl.float32)
        q = tl.load(Q + offs, mask = mask, other = 0).to(tl.float32)
        s = tl.load(S + pid)
        old = q * (s / 127.0)
        m = old + ONE_MINUS_BETA * (g - old)
        m = tl.where(mask, m, 0.0)
        amax = tl.max(tl.abs(m), axis = 0)
        scale = tl.where(amax > 0, 127.0 / amax, 0.0)
        x = m * scale
        if SR:
            # Global block index in the 64-bit seed: a 32-bit offset would wrap on large expert stacks.
            key = SEED.to(tl.int64) + (OFFSET + pid).to(tl.int64) * 0x9E3779B1
            x = tl.floor(x + tl.rand(key, tl.arange(0, BLOCK)))
        else:
            x = tl.floor(x + 0.5)
        x = tl.minimum(tl.maximum(x, -127.0), 127.0)
        tl.store(Q + offs, x.to(tl.int8), mask = mask)
        tl.store(S + pid, amax)
        if WRITE_X:
            stored = x * (amax / 127.0)
            if NESTEROV:
                u = g + BETA * (stored - g)
            else:
                u = stored
            tl.store(X + offs, u.to(X.dtype.element_ty), mask = mask)


def _sr_enabled():
    return os.environ.get("UNSLOTH_MUON_8BIT_SR", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _kernel_ok(device):
    if triton is None or device.type not in _KERNEL_DEVICES:
        return False
    key = str(device)
    if key not in _OK:
        try:
            backend = getattr(torch, device.type)
            with backend.device(device):
                g = torch.ones(2, 3, device = device)
                q, s = q8_state(g)
                x = torch.empty(2, 3, dtype = torch.bfloat16, device = device)
                _q8_kernel[(1,)](
                    g, q, s, x, 6, 1, 1 << 30, 0, 0.5, 0.5,
                    NESTEROV = True, WRITE_X = True, SR = False, BLOCK = BLOCK,
                    enable_fp_fusion = True,
                )  # fmt: skip
                backend.synchronize(device)
            _OK[key] = bool(q.eq(127).all().item()) and abs(float(s[0, 0]) - 0.5) < 1e-6
        except torch.cuda.OutOfMemoryError:
            return False
        except Exception as exc:
            print(f"Unsloth: the 8-bit Muon momentum kernel is unavailable on {device} ({exc}).")
            _OK[key] = False
    return _OK[key]


def _generator(device, seed):
    g = torch.Generator(device = device)
    g.manual_seed(seed & 0x7FFFFFFFFFFFFFFF)
    return g


_FALLBACK_BLOCKS = 4096


_PACK_BLOCKS = 16384


def q8_pack_momentum_(codes, absmax, values):
    """q8_quantize_ (round to nearest) of a dense momentum buffer into its 8-bit state, bitwise equal, in tiles of
    whole blocks: float32 work stays at one tile instead of several full-size copies."""
    if (
        absmax.numel() <= _PACK_BLOCKS
        or codes.numel() != absmax.numel() * BLOCK
        or not all(t.is_contiguous() for t in (codes, absmax, values))
    ):
        q8_quantize_(codes, absmax, values.to(codes.device))
        return
    # Rows are whole blocks here, so the flat run of blocks is the same blocks q8_quantize_ sees.
    dst, scales, src = codes.view(-1, BLOCK), absmax.view(-1), values.view(-1, BLOCK)
    for b0 in range(0, dst.shape[0], _PACK_BLOCKS):
        b1 = min(dst.shape[0], b0 + _PACK_BLOCKS)
        blocks = src[b0:b1].to(device = codes.device, dtype = torch.float32)
        amax = torch.linalg.vector_norm(blocks, float("inf"), dim = -1)
        scale = torch.where(amax > 0, _LEVELS / amax, torch.zeros_like(amax))
        x = blocks * scale.unsqueeze(-1)
        dst[b0:b1].copy_(x.add_(0.5).floor_().clamp_(-_LEVELS, _LEVELS))
        scales[b0:b1].copy_(amax)


def _torch_update(grad, codes, absmax, beta, nesterov, gen, out):
    if grad.ndim == 2 and absmax.shape[0] > 1 and absmax.is_contiguous():
        # Rows of whole blocks (q8_state): one pass over all rows, the same chunks and draws as one absmax row.
        absmax = absmax.view(1, -1)
    k, nb = absmax.shape
    n = grad.numel() // k
    g_all, c_all = grad.reshape(k, n), codes.view(k, n)
    o_all = out.view(k, n)
    for j in range(k):
        for b0 in range(0, nb, _FALLBACK_BLOCKS):
            b1 = min(nb, b0 + _FALLBACK_BLOCKS)
            lo, hi = b0 * BLOCK, min(n, b1 * BLOCK)
            g = g_all[j, lo:hi].to(torch.float32)
            c = c_all[j, lo:hi]
            pad = (b1 - b0) * BLOCK - (hi - lo)
            gb = torch.nn.functional.pad(g, (0, pad)).view(-1, BLOCK)
            old = torch.nn.functional.pad(c.to(torch.float32), (0, pad)).view(-1, BLOCK)
            old = old * (absmax[j, b0:b1] / _LEVELS).unsqueeze(-1)
            m = old + (1 - beta) * (gb - old)
            amax = m.abs().amax(-1)
            scale = torch.where(amax > 0, _LEVELS / amax, torch.zeros_like(amax))
            x = m * scale.unsqueeze(-1)
            if gen is not None:
                x = torch.floor(x + torch.rand(x.shape, generator = gen, device = x.device))
            else:
                x = torch.floor(x + 0.5)
            x = x.clamp_(-_LEVELS, _LEVELS)
            c.copy_(x.flatten()[: hi - lo].to(torch.int8))
            absmax[j, b0:b1] = amax
            stored = (x * (amax / _LEVELS).unsqueeze(-1)).flatten()[: hi - lo]
            o_all[j, lo:hi] = (
                gb.flatten()[: hi - lo] + beta * (stored - gb.flatten()[: hi - lo])
                if nesterov
                else stored
            )
    return out


# q8_read's pass: 256K values, about 1 MiB per float32 temporary (an out of memory retry is short on memory).
_READ_BLOCKS = 1024


def _flat_range(t, lo, hi):
    """t.reshape(-1)[lo:hi] as a view if t flattens in place, else copying only the rows it spans, never all of t."""
    try:
        return t.view(-1)[lo:hi]
    except RuntimeError:
        pass
    if t.ndim == 2:
        cols = t.shape[1]
        r0, r1 = lo // cols, -(-hi // cols)
        return t[r0:r1].reshape(-1)[lo - r0 * cols : hi - r0 * cols]
    inner = t[0].numel()
    pieces = [
        _flat_range(t[r], max(lo - r * inner, 0), min(hi - r * inner, inner))
        for r in range(lo // inner, -(-hi // inner))
    ]
    return pieces[0] if len(pieces) == 1 else torch.cat(pieces)


def _row(t, k, j):
    if k == 1:
        return t
    if t.shape[0] == k:
        return t[j]
    return t.reshape(k, -1)[j]


def q8_read(grad, codes, absmax, beta, nesterov, out):
    """q8_update's output from momentum it already advanced, written into out in bounded passes: the stored value,
    Nesterov-mixed with the gradient, in the same float32 math as q8_update, so results match it exactly."""
    if grad.ndim == 2 and absmax.shape[0] > 1 and absmax.is_contiguous():
        absmax = absmax.view(1, -1)
    k, nb = absmax.shape
    n = grad.numel() // k
    o_all = out.view(k, n)
    for j in range(k):
        g_row, c_row = _row(grad, k, j), _row(codes, k, j)
        for b0 in range(0, nb, _READ_BLOCKS):
            b1 = min(nb, b0 + _READ_BLOCKS)
            lo, hi = b0 * BLOCK, min(n, b1 * BLOCK)
            pad = (b1 - b0) * BLOCK - (hi - lo)
            scale = (absmax[j, b0:b1].to(grad.device) / _LEVELS).unsqueeze(-1)
            stored = _flat_range(c_row, lo, hi).to(grad.device, torch.float32)
            stored = torch.nn.functional.pad(stored, (0, pad)).view(-1, BLOCK).mul_(scale)
            stored = stored.view(-1)[: hi - lo]
            if nesterov:
                g = _flat_range(g_row, lo, hi).to(torch.float32)
                stored = stored.sub_(g).mul_(beta).add_(g)
            o_all[j, lo:hi] = stored
    return out


def q8_update(
    grad,
    codes,
    absmax,
    beta,
    nesterov,
    seed,
    out = None,
    block_offset = 0,
):
    if grad.device.type in _KERNEL_DEVICES:
        backend = getattr(torch, grad.device.type)
        with backend.device(grad.device):
            if getattr(backend, "is_current_stream_capturing", lambda: False)():
                # The seed is a launch argument: a replayed graph would draw the same rounding every step.
                raise RuntimeError(
                    f"Unsloth: Muon 8-bit momentum cannot run inside {grad.device.type.upper()} graph capture."
                )
    sr = _sr_enabled()
    k = absmax.shape[0]
    n = grad.numel() // k
    target = (
        out if out is not None else torch.empty(grad.shape, dtype = torch.float32, device = grad.device)
    )
    if (
        _kernel_ok(grad.device)
        and grad.is_contiguous()
        and codes.is_contiguous()
        and absmax.is_contiguous()
        and target.is_contiguous()
    ):
        with getattr(torch, grad.device.type).device(grad.device):
            _q8_kernel[(k * absmax.shape[1],)](
                grad, codes, absmax, target, n, absmax.shape[1], seed & 0x7FFFFFFF, block_offset,
                float(beta), float(1 - beta),
                NESTEROV = bool(nesterov), WRITE_X = True, SR = sr, BLOCK = BLOCK,
                enable_fp_fusion = True,
            )  # fmt: skip
        return target
    gen = _generator(grad.device, seed + block_offset * 0x632BE59BD9B4E019) if sr else None
    if target.is_contiguous() and codes.is_contiguous():
        return _torch_update(grad, codes, absmax, beta, nesterov, gen, target)
    scratch = torch.empty(grad.shape, dtype = torch.float32, device = grad.device)
    dense = codes.contiguous()
    _torch_update(grad, dense, absmax, beta, nesterov, gen, scratch)
    codes.copy_(dense)
    target.copy_(scratch)
    return target
