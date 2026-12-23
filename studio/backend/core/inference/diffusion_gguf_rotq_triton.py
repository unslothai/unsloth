# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""One kernel from packed GGUF super-blocks to rotated INT8 rows (``diffusion_gguf_w8a8``): decodes 256 codes as
llama.cpp does, applies the ConvRot Hadamard as four radix-4 sums in fp32 instead of a 256 x 256 product, and
row-quantises like ``NativeWeightOnlyLinear``. No bf16 copy of the weight is written or read. bf16 rows (the
activations) go through the same kernel."""

from __future__ import annotations

import os
import types
from functools import lru_cache
from typing import Any, Optional

from .triton_closure_globals import publishes_closure_globals

_GROUP = 256
# format -> (kernel id, bytes per 256 weights)
_BF16 = 0
_FORMATS = {
    "Q2_K": (2, 84),
    "Q3_K": (3, 110),
    "Q4_K": (4, 144),
    "Q5_K": (5, 176),
    "Q6_K": (6, 210),
    "Q8_0": (8, 272),
}
# byte offsets of the fp16 block scales, for the check
_SCALE_BYTES = {
    "Q2_K": (80, 82),
    "Q3_K": (108,),
    "Q4_K": (0, 2),
    "Q5_K": (0, 2),
    "Q6_K": (208,),
    "Q8_0": (0,),
}
_READY: dict = {}  # card index -> the (format name, row width) pairs whose kernel passed there


@lru_cache(maxsize = 1)
@publishes_closure_globals
def _kernels() -> Optional[types.SimpleNamespace]:
    try:
        import triton
        import triton.language as tl
        from triton.language.extra import libdevice
    except Exception:  # noqa: BLE001 - no Triton: the caller unpacks first
        return None

    @triton.jit
    def _decode(p8, p16, p32, g, live, SB: tl.constexpr, TY: tl.constexpr, NB: tl.constexpr):
        """fp32 [SB, 256] of super-blocks g (llama.cpp's dequantize_row_*)."""
        b = g * NB
        l1 = live[:, None]
        l2 = live[:, None, None]
        if TY == 0:
            x = tl.load(p16 + (g * 256)[:, None] + tl.arange(0, 256)[None, :], mask = l1, other = 0.0)
            return x.to(tl.float32)
        elif TY == 8:
            bk = tl.arange(0, 8)
            d = tl.load(p16 + (b // 2)[:, None] + bk[None, :] * 17, mask = l1, other = 0.0).to(
                tl.float32
            )
            q = tl.load(
                p8
                + b[:, None, None]
                + bk[None, :, None] * 34
                + 2
                + tl.arange(0, 32)[None, None, :],
                mask = l2,
                other = 0,
            )
            return tl.reshape(q.to(tl.int8).to(tl.float32) * d[:, :, None], (SB, 256))
        elif (TY == 4) or (TY == 5):
            w = p32 + g * (NB // 4)
            d = tl.load(p16 + b // 2, mask = live, other = 0.0).to(tl.float32)
            dm = tl.load(p16 + b // 2 + 1, mask = live, other = 0.0).to(tl.float32)
            u0 = tl.load(w + 1, mask = live, other = 0).to(tl.uint32)
            u1 = tl.load(w + 2, mask = live, other = 0).to(tl.uint32)
            u2 = tl.load(w + 3, mask = live, other = 0).to(tl.uint32)
            s = tl.arange(0, 8)
            sh = ((s % 4) * 8)[None, :].to(tl.uint32)
            lo = (s < 4)[None, :]
            a0 = u0[:, None] >> sh
            a1 = u1[:, None] >> sh
            a2 = u2[:, None] >> sh
            sc = (
                tl.where(lo, a0 & 63, (a2 & 15) | (((a0 >> 6) & 3) << 4)).to(tl.float32)
                * d[:, None]
            )
            mn = (
                tl.where(lo, a1 & 63, ((a2 >> 4) & 15) | (((a1 >> 6) & 3) << 4)).to(tl.float32)
                * dm[:, None]
            )
            l = tl.arange(0, 32)
            c = tl.arange(0, 4)
            at = b[:, None, None] + (NB - 128) + (c[:, None] * 32 + l[None, :])[None, :, :]
            by = tl.load(p8 + at, mask = l2, other = 0).to(tl.int32)
            h = tl.arange(0, 2)[None, None, :, None]
            q = (by[:, :, None, :] >> (h * 4)) & 15
            if TY == 5:
                hb = tl.load(p8 + (b + 16)[:, None] + l[None, :], mask = l1, other = 0).to(tl.int32)
                q = q | (((hb[:, None, None, :] >> (c[None, :, None, None] * 2 + h)) & 1) << 4)
            q = tl.reshape(q, (SB, 8, 32)).to(tl.float32)
            return tl.reshape(q * sc[:, :, None] - mn[:, :, None], (SB, 256))
        elif TY == 6:
            d = tl.load(p16 + b // 2 + 104, mask = live, other = 0.0).to(tl.float32)
            s = (
                tl.load(p8 + (b + 192)[:, None] + tl.arange(0, 16)[None, :], mask = l1, other = 0)
                .to(tl.int8)
                .to(tl.float32)
            )
            ds = s * d[:, None]
            c = tl.arange(0, 2)[:, None]
            lw = tl.load(
                p8 + b[:, None, None] + (c * 64 + tl.arange(0, 64)[None, :])[None, :, :],
                mask = l2,
                other = 0,
            ).to(tl.int32)
            hi = tl.load(
                p8 + (b + 128)[:, None, None] + (c * 32 + tl.arange(0, 32)[None, :])[None, :, :],
                mask = l2,
                other = 0,
            ).to(tl.int32)
            ql = (lw[:, :, None, :] >> (tl.arange(0, 2)[None, None, :, None] * 4)) & 15
            qh = (hi[:, :, None, :] >> (tl.arange(0, 4)[None, None, :, None] * 2)) & 3
            q = tl.reshape(ql, (SB, 256)) | (tl.reshape(qh, (SB, 256)) << 4)
            q = tl.reshape((q - 32).to(tl.float32), (SB, 16, 16))
            return tl.reshape(q * ds[:, :, None], (SB, 256))
        else:  # Q2_K, Q3_K: 2 low bits in 64 bytes at 16 / 32
            c = tl.arange(0, 2)[:, None]
            at = 16 if TY == 2 else 32
            by = tl.load(
                p8 + (b + at)[:, None, None] + (c * 32 + tl.arange(0, 32)[None, :])[None, :, :],
                mask = l2,
                other = 0,
            ).to(tl.int32)
            q = (by[:, :, None, :] >> (tl.arange(0, 4)[None, None, :, None] * 2)) & 3
            s16 = tl.arange(0, 16)
            if TY == 2:
                d = tl.load(p16 + b // 2 + 40, mask = live, other = 0.0).to(tl.float32)
                dm = tl.load(p16 + b // 2 + 41, mask = live, other = 0.0).to(tl.float32)
                sb = tl.load(p8 + b[:, None] + s16[None, :], mask = l1, other = 0).to(tl.int32)
                sc = (sb & 15).to(tl.float32) * d[:, None]
                mn = (sb >> 4).to(tl.float32) * dm[:, None]
                v = tl.reshape(q, (SB, 16, 16)).to(tl.float32) * sc[:, :, None] - mn[:, :, None]
            else:
                d = tl.load(p16 + b // 2 + 54, mask = live, other = 0.0).to(tl.float32)
                s0 = tl.load(p8 + (b + 96)[:, None] + (s16 % 8)[None, :], mask = l1, other = 0).to(
                    tl.int32
                )
                s1 = tl.load(p8 + (b + 104)[:, None] + (s16 % 4)[None, :], mask = l1, other = 0).to(
                    tl.int32
                )
                sc = (
                    ((s0 >> ((s16 // 8) * 4)[None, :]) & 15)
                    | (((s1 >> ((s16 // 4) * 2)[None, :]) & 3) << 4)
                ) - 32
                sc = sc.to(tl.float32) * d[:, None]
                hm = tl.load(p8 + b[:, None] + tl.arange(0, 32)[None, :], mask = l1, other = 0).to(
                    tl.int32
                )
                hb = (hm[:, None, :] >> tl.arange(0, 8)[None, :, None]) & 1
                q = tl.reshape(q, (SB, 8, 32)) - ((hb ^ 1) << 2)
                v = tl.reshape(q, (SB, 16, 16)).to(tl.float32) * sc[:, :, None]
            return tl.reshape(v, (SB, 256))

    @triton.jit
    def _radix4(x, SB: tl.constexpr, A: tl.constexpr, B: tl.constexpr):
        # x[.., i, ..] -> sum / 2 - x[.., i, ..]: row 3 - i of the 4 x 4 ConvRot Hadamard
        y = tl.reshape(x, (SB, A, 4, B))
        half = 0.5 * tl.sum(y, axis = 2)
        return tl.reshape(half[:, :, None, :] - y, (SB, 256))

    @triton.jit
    def _rotated(p8, p16, p32, g, live, SB: tl.constexpr, TY: tl.constexpr, NB: tl.constexpr):
        # the 256 x 256 Hadamard is the Kronecker product of four 4 x 4 ones; output i is row 255 - i
        v = _decode(p8, p16, p32, g, live, SB, TY, NB)
        v = _radix4(v, SB, 1, 64)
        v = _radix4(v, SB, 4, 16)
        v = _radix4(v, SB, 16, 4)
        return _radix4(v, SB, 64, 1)

    @triton.jit
    def _store_codes(z, inv, q_ptr, g, live, SB: tl.constexpr, ROWS: tl.constexpr):
        q = tl.reshape(tl.reshape(z, (ROWS, SB // ROWS * 256)) * inv[:, None], (SB, 256))
        q = tl.minimum(tl.maximum(libdevice.rint(q), -127.0), 127.0).to(tl.int8)
        tl.store(
            q_ptr + (g * 256 + 255)[:, None] - tl.arange(0, 256)[None, :], q, mask = live[:, None]
        )

    @triton.jit(do_not_specialize = ["N"])
    def gguf_rotq_i8(
        p8,
        p16,
        p32,
        q_ptr,
        s_ptr,
        N,
        NG: tl.constexpr,  # 256-groups per row, any count
        CG: tl.constexpr,  # groups per chunk, a power of two; a row's last chunk may be partly empty
        ROWS: tl.constexpr,  # rows per program, a power of two
        PASSES: tl.constexpr,  # chunks per row: 1 keeps the whole rows in registers, else scale first, codes second
        TY: tl.constexpr,  # source format
        NB: tl.constexpr,  # bytes per group
    ):
        SB: tl.constexpr = ROWS * CG
        pid = tl.program_id(0)
        t = tl.arange(0, SB)
        row = pid * ROWS + t // CG
        part = t % CG
        amax = tl.zeros((ROWS,), tl.float32)
        if PASSES == 1:
            live = (row < N) & (part < NG)
            g = tl.where(live, row * NG + part, 0)
            z = _rotated(p8, p16, p32, g, live, SB, TY, NB)
            amax = tl.max(tl.reshape(tl.abs(z), (ROWS, CG * 256)), axis = 1)
        else:
            for c in range(PASSES):
                live = (row < N) & (c * CG + part < NG)
                g = tl.where(live, row * NG + c * CG + part, 0)
                z = _rotated(p8, p16, p32, g, live, SB, TY, NB)
                amax = tl.maximum(amax, tl.max(tl.reshape(tl.abs(z), (ROWS, CG * 256)), axis = 1))
        s = tl.maximum(amax, 1e-12) * 0.007874015718698502
        inv = 1.0 / s
        if PASSES == 1:
            _store_codes(z, inv, q_ptr, g, live, SB, ROWS)
        else:
            for c in range(PASSES):
                live = (row < N) & (c * CG + part < NG)
                g = tl.where(live, row * NG + c * CG + part, 0)
                z = _rotated(p8, p16, p32, g, live, SB, TY, NB)
                _store_codes(z, inv, q_ptr, g, live, SB, ROWS)
        out = pid * ROWS + tl.arange(0, ROWS)
        tl.store(s_ptr + out, s, mask = out < N)

    return types.SimpleNamespace(gguf_rotq_i8 = gguf_rotq_i8, triton = triton)


# (groups in registers at a time, warps) by the most 256-groups a row may have; the last entry serves wider rows too
_TILES = ((16, 16, 8), (128, 16, 8))


def _plan(k: int) -> tuple:
    """(groups per chunk, rows per program, passes, warps) for rows of ``k`` values, any multiple of 256."""
    groups = k // _GROUP
    held, warps = next(((h, w) for most, h, w in _TILES if groups <= most), _TILES[-1][1:])
    if groups > held:
        return held, 1, -(-groups // held), warps
    chunk = 1 << (groups - 1).bit_length()
    return chunk, held // chunk, 1, warps


def _arguments(raw: Any, fmt: int, nbytes: int, k: int, out: tuple) -> tuple:
    import torch

    half = raw if fmt == _BF16 else raw.view(torch.float16)
    word = raw.view(torch.int32) if nbytes % 4 == 0 and fmt != _BF16 else half
    chunk, rows, passes, warps = _plan(k)
    n = int(raw.shape[0])
    kern = _kernels()
    args = (raw, half, word, *out, n)
    options = dict(
        NG = k // _GROUP,
        CG = chunk,
        ROWS = rows,
        PASSES = passes,
        TY = fmt,
        NB = nbytes,
        num_warps = warps,
        num_stages = 1,
    )
    return (kern.triton.cdiv(n, rows),), args, options


def _launch(raw: Any, fmt: int, nbytes: int, k: int) -> tuple:
    import torch

    n = int(raw.shape[0])
    out = (
        torch.empty((n, k), device = raw.device, dtype = torch.int8),
        torch.empty((n,), device = raw.device, dtype = torch.float32),
    )
    grid, args, options = _arguments(raw, fmt, nbytes, k, out)
    with torch.cuda.device(raw.device):
        _kernels().gguf_rotq_i8[grid](*args, **options)
    return out


def _launch_or_drop(raw: Any, fmt: int, nbytes: int, k: int, name: str) -> Optional[tuple]:
    """``_launch``; a kernel that fails after its check (not out of memory) is not used on this card again: None."""
    import torch
    try:
        return _launch(raw, fmt, nbytes, k)
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:  # noqa: BLE001 - the caller takes the older kernels
        index = raw.device.index
        _READY[index] = frozenset(_READY.get(index, ())) - {(name, k)}
        from .diffusion_native_w8a8_cuda import _log

        _log().warning("diffusion.gguf_w8a8: the %s kernel failed (%s); unpacking first", name, exc)
        return None


def _format(quant_type: Any) -> Optional[str]:
    name = getattr(quant_type, "name", None)
    return name if name in _FORMATS else None


def convert(raw: Any, quant_type: Any) -> Optional[tuple]:
    """(int8 [out, in], fp32 [out]) of a packed [out, bytes] weight, or None: no kernel for it on this card."""
    name = _format(quant_type)
    if name is None or raw.dim() != 2 or not raw.is_contiguous():
        return None
    fmt, nbytes = _FORMATS[name]
    groups, rest = divmod(int(raw.shape[1]), nbytes)
    k = groups * _GROUP
    if rest or raw.data_ptr() % 4 or (name, k) not in _READY.get(raw.device.index, ()):
        return None
    return _launch_or_drop(raw, fmt, nbytes, k, name)


def convert_rows(x: Any) -> tuple:
    """(int8 [rows, k], fp32 [rows, 1]) of bf16 rows, as ``diffusion_native_w8a8_cuda._launch`` returns them."""
    from . import diffusion_native_w8a8_cuda as cuda_rotq

    if ("bf16", int(x.shape[1])) not in _READY.get(x.device.index, ()):
        return cuda_rotq._launch(x, _GROUP)
    x = x if x.is_contiguous() else x.contiguous()
    out = _launch_or_drop(x, _BF16, 2 * _GROUP, int(x.shape[1]), "bf16")
    return cuda_rotq._launch(x, _GROUP) if out is None else (out[0], out[1].view(-1, 1))


def _check_input(name: str, k: int, device: Any) -> tuple:
    """(rows the kernel takes, their fp32 values): random codes, every scale a small positive number."""
    import torch

    rows = 5
    g = torch.Generator(device = "cpu").manual_seed(29)
    if name == "bf16":
        x = (torch.randn(rows, k, generator = g) * 0.5).to(torch.bfloat16)
        x[:, 3] *= 60
        return x.to(device), x.to(device, torch.float32)
    import gguf

    from . import diffusion_gguf_exact as gguf_exact

    nbytes = _FORMATS[name][1]
    raw = torch.randint(0, 256, (rows, k // _GROUP * nbytes), generator = g, dtype = torch.uint8)
    _, type_size = gguf.GGML_QUANT_SIZES[getattr(gguf.GGMLQuantizationType, name)]
    blocks = raw.view(-1, type_size)
    scales = (torch.rand(blocks.shape[0], generator = g) * 1e-3 + 1e-4).to(torch.float16)
    for at in _SCALE_BYTES[name]:
        blocks[:, at : at + 2] = scales.view(-1, 1).view(torch.uint8)
    raw = raw.to(device)
    fn = gguf_exact._FUNCTIONS[name]
    values = fn(raw.view(-1, type_size), None, type_size, torch.float32)
    return raw, values.reshape(rows, k)


def _matches(name: str, k: int, device: Any) -> bool:
    """The kernel against the same rotation and quant in fp64: at most one code in 10^3 off, by one."""
    import torch

    from .diffusion_convrot import build_convrot_hadamard

    raw, values = _check_input(name, k, device)
    fmt, nbytes = (_BF16, 2 * _GROUP) if name == "bf16" else _FORMATS[name]
    codes, scale = _launch(raw, fmt, nbytes, k)
    h = build_convrot_hadamard(_GROUP, device = device, dtype = torch.float32).double()
    z = (values.double().reshape(-1, _GROUP) @ h).reshape(values.shape)
    want_scale = z.abs().amax(1).clamp_min(1e-12) / 127.0
    want = (z / want_scale[:, None]).round()
    off = (codes.double() - want).abs()
    return (
        bool((off <= 1).all())
        and int((off > 0).sum()) <= off.numel() // 1000 + 1
        and bool(((scale.double() - want_scale).abs() <= want_scale * 1e-5).all())
    )


def _jobs(linears: list, index: int) -> list:
    """The (format, row width) pairs these ``GGUFLinear`` weights need and card ``index`` has not passed yet."""
    names = {(_format(getattr(m.weight, "quant_type", None)), int(m.in_features)) for m in linears}
    jobs = {(n, k) for n, k in names if n} | {("bf16", k) for _, k in names}
    return sorted(jobs - _READY.get(index, frozenset()))


def start_builds(
    linears: list,
    index: int,
    stopped: Any = None,
    threads: int = 8,
) -> Any:
    """Compile the kernels ``prepare`` will check, several at a time and outside the GIL, while the caller goes on. No
    launch: nothing else on the card is disturbed. ``stopped()`` true skips what has not started. Returns the pool to
    hand to ``prepare``, or None."""
    from concurrent.futures import ThreadPoolExecutor

    import torch

    jobs = _jobs(linears, index) if _kernels() is not None else []
    if not jobs:
        return None

    def build(job: tuple) -> None:
        if stopped is not None and stopped():
            return
        name, k = job
        fmt, nbytes = (_BF16, 2 * _GROUP) if name == "bf16" else _FORMATS[name]
        device = torch.device("cuda", index)
        size, dtype = (k, torch.bfloat16) if name == "bf16" else (k // _GROUP * nbytes, torch.uint8)
        try:
            with torch.inference_mode(False), torch.cuda.device(index):
                raw = torch.empty((2, size), device = device, dtype = dtype)
                out = (
                    torch.empty((2, k), device = device, dtype = torch.int8),
                    torch.empty((2,), device = device, dtype = torch.float32),
                )
                grid, args, options = _arguments(raw, fmt, nbytes, k, out)
                _kernels().gguf_rotq_i8.warmup(*args, grid = grid, **options)
        except Exception:  # noqa: BLE001 - ``prepare`` launches it and decides
            pass

    workers = max(1, min(threads, os.cpu_count() or 1, len(jobs)))
    pool = ThreadPoolExecutor(max_workers = workers, thread_name_prefix = "unsloth-gguf-rotq")
    for job in jobs:
        pool.submit(build, job)
    return pool


def prepare(
    linears: list,
    index: int,
    builds: Any = None,
) -> tuple:
    """Check the kernels these ``GGUFLinear`` weights need on card ``index``, once ``builds`` (``start_builds``) is
    through; the format names that passed at one width or more. A pair that fails is unpacked first, as before."""
    import torch

    from .diffusion_triton_build import stop_point

    if builds is not None:
        builds.shutdown(wait = True)
    if _kernels() is None:
        return ()
    device = torch.device("cuda", index)
    passed = set()
    for job in _jobs(linears, index):
        stop_point()
        try:
            with torch.inference_mode(False), torch.no_grad(), torch.cuda.device(index):
                if _matches(*job, device):
                    passed.add(job)
                    _READY[index] = _READY.get(index, frozenset()) | {job}
        except Exception:  # noqa: BLE001 - no verdict: this load unpacks that format first
            continue
    _READY[index] = ready = _READY.get(index, frozenset()) | passed
    formats = {
        (_format(getattr(m.weight, "quant_type", None)), int(m.in_features)) for m in linears
    }
    return tuple(sorted({n for n, k in formats if n and (n, k) in ready}))
