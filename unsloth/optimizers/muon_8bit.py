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


def q8_dequantize(codes, absmax, dtype = torch.float32):
    k = absmax.shape[0]
    n = codes.numel() // k
    blocks = _blocked(codes.to(torch.float32), k, n, absmax.shape[1])
    values = blocks * (absmax / _LEVELS).unsqueeze(-1)
    return values.reshape(k, -1)[:, :n].reshape(codes.shape).to(dtype)


def q8_quantize_(codes, absmax, values, generator = None):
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
            # Random stream by block position in the whole weight: a stack split across chunks draws the same.
            x = tl.floor(x + tl.rand(SEED, (OFFSET + pid) * BLOCK + tl.arange(0, BLOCK)))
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
    return os.environ.get("UNSLOTH_MUON_8BIT_SR", "1").strip().lower() not in ("0", "false", "no", "off")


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


def q8_update(grad, codes, absmax, beta, nesterov, seed, out = None, block_offset = 0):
    """momentum <- lerp(momentum, grad, 1 - beta) in 8 bits. Writes the Newton-Schulz input (the Nesterov
    update or the stored momentum) into `out` when given, else returns it as float32."""
    sr = _sr_enabled()
    k = absmax.shape[0]
    n = grad.numel() // k
    if (
        _kernel_ok(grad.device)
        and grad.is_contiguous()
        and codes.is_contiguous()
        and absmax.is_contiguous()
        and (out is None or out.is_contiguous())
    ):
        target = out if out is not None else torch.empty(grad.shape, dtype = torch.float32, device = grad.device)
        with torch.cuda.device(grad.device):
            _q8_kernel[(k * absmax.shape[1],)](
                grad, codes, absmax, target, n, absmax.shape[1], seed & 0x7FFFFFFF, block_offset,
                float(beta), float(1 - beta),
                NESTEROV = bool(nesterov), WRITE_X = True, SR = sr, BLOCK = BLOCK,
            )  # fmt: skip
        return target
    old = q8_dequantize(codes, absmax)
    g = grad.to(torch.float32)
    m = old + (1 - beta) * (g - old)
    gen = _generator(grad.device, seed + block_offset * 0x632BE59BD9B4E019) if sr else None
    x, amax = q8_quantize_(codes, absmax, m, gen)
    stored = (x * (amax / _LEVELS).unsqueeze(-1)).reshape(k, -1)[:, :n].reshape(grad.shape)
    update = g + beta * (stored - g) if nesterov else stored
    if out is not None:
        out.copy_(update)
        return out
    return update
