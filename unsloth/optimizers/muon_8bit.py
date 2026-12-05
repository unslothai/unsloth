# SPDX-License-Identifier: AGPL-3.0-or-later

"""8-bit Muon momentum: int8 codes with one float32 absmax per 256 values of each matrix, updated with
stochastic rounding so the stored momentum stays unbiased. Blocks never straddle two matrices of an expert
stack, so a stack split across Newton-Schulz chunks updates whole blocks."""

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

__all__ = ["BLOCK", "q8_state", "q8_dequantize", "q8_update"]


def q8_blocks(matrix_numel):
    return (matrix_numel + BLOCK - 1) // BLOCK


def _matrices(t):
    return t.shape[0] if t.ndim == 3 else 1


def q8_state(like):
    """Zero codes and absmax for a 2-D matrix or 3-D stack of matrices shaped like `like`."""
    k = _matrices(like)
    n = like[0].numel() if like.ndim == 3 else like.numel()
    codes = torch.zeros(like.shape, dtype = torch.int8, device = like.device)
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
    """Store float values (shaped like codes) into codes / absmax; stochastic rounding with a generator."""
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
        NESTEROV: tl.constexpr, WRITE_X: tl.constexpr, SR: tl.constexpr, BLOCK: tl.constexpr,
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
            # The weight's block index goes into the 64-bit Philox seed (a 32-bit offset would wrap on large
            # expert stacks); a stack split across chunks draws the same numbers.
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
    if triton is None or device.type != "cuda":
        return False
    key = str(device)
    if key not in _OK:
        try:
            with torch.cuda.device(device):
                g = torch.ones(2, 3, device = device)
                q, s = q8_state(g)
                x = torch.empty(2, 3, dtype = torch.bfloat16, device = device)
                _q8_kernel[(1,)](
                    g, q, s, x, 6, 1, 1 << 30, 0, 0.5, 0.5,
                    NESTEROV = True, WRITE_X = True, SR = False, BLOCK = BLOCK,
                )  # fmt: skip
                torch.cuda.synchronize(device)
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


_FALLBACK_BLOCKS = 4096  # torch route: 1M values per pass bounds its float32 temporaries


def _torch_update(grad, codes, absmax, beta, nesterov, gen, out):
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
    """momentum <- lerp(momentum, grad, 1 - beta) in 8 bits. Writes the Newton-Schulz input (the Nesterov
    update or the stored momentum) into `out` when given, else returns it as float32."""
    if grad.is_cuda and torch.cuda.is_current_stream_capturing():
        # The seed is a launch argument: a replayed graph would draw the same rounding every step.
        raise RuntimeError("Unsloth: Muon 8-bit momentum cannot run inside a CUDA graph capture.")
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
        with torch.cuda.device(grad.device):
            _q8_kernel[(k * absmax.shape[1],)](
                grad, codes, absmax, target, n, absmax.shape[1], seed & 0x7FFFFFFF, block_offset,
                float(beta), float(1 - beta),
                NESTEROV = bool(nesterov), WRITE_X = True, SR = sr, BLOCK = BLOCK,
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
