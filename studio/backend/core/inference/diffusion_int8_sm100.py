# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""B200 (sm_100) int8 ConvRot Linears on the prebuilt library's sm_100 kernels.

On B200 every Studio int8 fast path used to stand down (the Triton tiles lost to cuBLAS there), so each ConvRot Linear
ran a dense bf16 rotation GEMM, a separate act quant, cuBLAS ``_int_mm`` with an int32 output and a separate scale
epilogue. The prebuilt library (``diffusion_int8_cutlass``, ``unsloth_studio_i8gemm``) now carries family 100:
  * a tcgen05 int8 GEMM (CUTLASS 3.x) whose TMA epilogue applies torchao's dequant bit for bit and writes bf16, so the
    int32 product never reaches memory (``gemm``);
  * ``ui8_rotq``: the ConvRot group-256 Hadamard as a register butterfly fused with the per-row int8 act quant (and
    optionally the SwiGLU product before it), one read of the bf16 activation (``rotq``).
Routes come from a static per-shape tile table measured on B200 (``_TILE_RULES``): nothing is compiled, raced or timed
at load or per request. A card arms the GEMM only after every tile it serves passes the bit-exact probe of the other
families (``diffusion_int8_cutlass._probe_tile``: random operands plus bf16-midpoint ties, every scale / bias variant),
and the rotation only after it passes ``codes_close`` against the stock rotation + quant (the same tolerance probe as
``rotq_h16``). B300 (sm_103) keeps main's path: its int8 tensor-core rate is a fraction of its bf16 rate.
``UNSLOTH_DIFFUSION_INT8_SM100=0`` keeps main's path exactly (cuBLAS, the stock rotation, no fused route)."""

from __future__ import annotations

import ctypes
import os
import threading
from functools import lru_cache
from typing import Any, Optional

SM100_ENV = "UNSLOTH_DIFFUSION_INT8_SM100"
FAMILY = 100
# ``diffusion_convrot_quant._H16_DEVICE`` value on a card whose rotation runs here (truthy: every rotq_h16 caller
# sees an armed rotation; ``_h16_launch`` routes it to ``rotq``)
ROTQ_MODE = "sm100"
_ARCHS = ((10, 0),)
_LOCK = threading.Lock()
_GEMM_OK: dict = {}  # card index -> every served tile passed the bit-exact probe
_ROTQ_OK: dict = {}  # card index -> (plain ok, SwiGLU ok)
_CALLS = {"gemm": [0], "rotq": [0]}

# (tile M, tile N, tile K, cluster M, cluster N, SMs per MMA): the family-100 tiles the table names (build.py's order)
T128x128 = (128, 128, 128, 1, 1, 1)
T128x256 = (128, 256, 128, 1, 1, 1)
T256x128 = (256, 128, 128, 2, 1, 2)
T256x256 = (256, 256, 128, 2, 1, 2)
T128x64 = (128, 64, 128, 1, 1, 1)
# First match wins: (min M, max M, min N, max N, min K, max K, tile). Measured on B200 (CUDA-graph replays of every
# tile at the FLUX.3 klein / MiniMax-H3-Image / LTX-2.5 / Qwen-Image-2.1 Linear shapes; scripts kcheck bench), the
# fastest tile per shape class; every row is at least 1.1x faster than cuBLAS _int_mm + the torchao epilogue there.
_BIG = 1 << 30
_TILE_RULES = (
    (0, 2047, 0, 4096, 0, 4096, T128x64),  # text rows, LTX audio projections
    (0, 2047, 0, _BIG, 0, _BIG, T128x128),  # LTX audio FF
    (2048, _BIG, 8192, _BIG, 0, _BIG, T256x256),  # fused QKV, FF in (FLUX.3, H3, Qwen)
    (2048, _BIG, 0, 8191, 0, 4096, T256x128),  # FLUX.3 Q / K / V / out, LTX attention projections
    (2048, _BIG, 0, 4096, 12288, _BIG, T128x256),  # LTX FF out
    (2048, _BIG, 0, 8191, 0, _BIG, T256x256),  # FLUX.3 FF out, H3 out / FFN down
)


# Denoisers whose int8 Linears were measured on these kernels (FLUX.3 klein, MiniMax-H3-Image / H3, LTX-2.5); any
# other family keeps main's B200 path (Qwen-Image-2.1 keeps its own fused int8 MLP route) unless forced with ``=1``.
FAMILIES = (
    "Flux3Transformer2DModel",
    "MiniMaxH3ImageTransformer2DModel",
    "MiniMaxH3Transformer3DModel",
    "LTX2VideoTransformer3DModel",
)


def mode() -> str:
    raw = (os.environ.get(SM100_ENV) or "").strip().lower()
    if raw in ("0", "off", "false", "no"):
        return "off"
    return "force" if raw in ("1", "on", "true", "yes", "force") else "auto"


def family_ok(transformer: Any) -> bool:
    """``transformer`` is one of the measured denoisers (any denoiser under ``UNSLOTH_DIFFUSION_INT8_SM100=1``)."""
    return mode() == "force" or type(transformer).__name__ in FAMILIES


def arch_ok(capability: Optional[tuple]) -> bool:
    if capability is None:
        return False
    return (int(capability[0]), int(capability[1])) in _ARCHS


def _cut():
    from . import diffusion_int8_cutlass as cut
    return cut


@lru_cache(maxsize = 1)
def _rotq_fn() -> Any:
    """``ui8_rotq`` of the loaded library (an older wheel has none), bound once."""
    lib = _cut().library()
    fn = getattr(lib, "ui8_rotq", None) if lib is not None else None
    if fn is None:
        return None
    c = ctypes
    fn.restype = c.c_int
    fn.argtypes = [
        c.c_int,
        c.c_int,
        c.c_void_p,
        c.c_void_p,
        c.c_int64,
        c.c_int64,
        c.c_void_p,
        c.c_void_p,
    ]
    fn.argtypes += [c.c_int64, c.c_int64, c.c_int, c.c_void_p]
    return fn


@lru_cache(maxsize = 1)
def tile_ids() -> dict:
    """tile geometry -> index in the loaded library's family-100 table ({} without one)."""
    cut = _cut()
    if cut.mode() == "off" or cut.library() is None:
        return {}
    return {tuple(t[:6]): i for i, t in enumerate(cut.tiles(FAMILY))}


def tile_for(m: int, n: int, k: int) -> Optional[int]:
    """The library tile serving an [m, k] x [n, k] GEMM (static table), None when the library lacks it."""
    ids = tile_ids()
    for m_lo, m_hi, n_lo, n_hi, k_lo, k_hi, tile in _TILE_RULES:
        if m_lo <= m <= m_hi and n_lo <= n <= n_hi and k_lo <= k <= k_hi:
            return ids.get(tile)
    return None


def wanted(capability: Optional[tuple]) -> bool:
    """This card could take the sm_100 GEMM (switches, arch, library with family 100); before any probe."""
    try:
        from .diffusion_int8_gemm import int8_gemm_mode
        return (
            mode() != "off"
            and int8_gemm_mode() != "off"
            and _cut().mode() != "off"
            and arch_ok(capability)
            and bool(tile_ids())
        )
    except Exception:  # noqa: BLE001
        return False


def rotq_wanted(capability: Optional[tuple]) -> bool:
    return wanted(capability) and _rotq_fn() is not None


def _pairs() -> tuple:
    import torch
    bf, f32 = torch.bfloat16, torch.float32
    return ((bf, bf), (bf, f32), (f32, bf), (f32, f32))


def gemm_ok(index: int) -> bool:
    """Once per card, outside any trace: every tile of the table passes the bit-exact probe on every scale pair."""
    if index in _GEMM_OK:
        return _GEMM_OK[index]
    with _LOCK:
        if index in _GEMM_OK:
            return _GEMM_OK[index]
        ok = False
        try:
            import torch
            if wanted(torch.cuda.get_device_capability(index)):
                ids = tile_ids()
                tiles = sorted({ids[t[6]] for t in _TILE_RULES if t[6] in ids})
                ok = len(tiles) == len({t[6] for t in _TILE_RULES}) and all(
                    _cut()._probe_tile(index, FAMILY, t, _pairs()) for t in tiles
                )
        except Exception:  # noqa: BLE001 - main's path stays
            ok = False
        _GEMM_OK[index] = ok
        return ok


def gemm_armed(index: Any) -> bool:
    return bool(_GEMM_OK.get(index))


# (card, M, N, K, xs dtype, ws dtype, bias dtype) -> (tile, xs kind, ws kind) or None: the per-shape part of the route,
# read once (the denoiser calls a handful of shapes thousands of times; the GEMM runs on the host path of each)
_SHAPES: dict = {}
_SHAPES_MAX = 4096


def _shape_route(index: int, a: Any, w: Any, xs: Any, ws: Any, bias: Any) -> Optional[tuple]:
    import torch

    m, k = a.shape
    n = w.shape[0]
    key = (index, m, n, k, xs.dtype, ws.dtype, None if bias is None else bias.dtype)
    hit = _SHAPES.get(key, False)
    if hit is not False:
        return hit
    cut = _cut()
    tile = tile_for(m, n, k)
    route = None
    if tile is not None and cut.has_kernel(
        FAMILY, tile, torch.bfloat16, xs.dtype, ws.dtype, bias is not None
    ):
        route = (tile, cut._kind(xs.dtype), cut._kind(ws.dtype))
    if len(_SHAPES) >= _SHAPES_MAX:
        _SHAPES.clear()
    _SHAPES[key] = route
    return route


def _raw_stream(index: int) -> int:
    import torch

    raw = getattr(torch._C, "_cuda_getCurrentRawStream", None)
    if raw is not None:
        return raw(index)
    return torch.cuda.current_stream(index).cuda_stream


def gemm(a: Any, w: Any, xs: Any, ws: Any, bias: Any) -> Optional[Any]:
    """bf16 ``dequant(a @ w.T)`` on the card's sm_100 kernel, or None (not armed / not eligible: the caller keeps its
    path). Safe inside a traced op body: no host sync, the probe ran at install. Raises when the library refuses."""
    import torch

    index = a.device.index
    if not _GEMM_OK.get(index) or a.dim() != 2 or w.dim() != 2:
        return None
    if not (a.is_contiguous() and w.is_contiguous()):
        return None
    cut = _cut()
    if not cut.eligible(a, w, xs, ws, bias, torch.bfloat16):
        return None
    route = _shape_route(index, a, w, xs, ws, bias)
    if route is None:
        return None
    if torch.cuda.current_device() != index:
        with torch.cuda.device(index):
            return _launch(a, w, xs, ws, bias, route, index)
    return _launch(a, w, xs, ws, bias, route, index)


def _launch(a: Any, w: Any, xs: Any, ws: Any, bias: Any, route: tuple, index: int) -> Any:
    import torch

    tile, kxs, kws = route
    m, k = a.shape
    n = w.shape[0]
    out = torch.empty((m, n), device = a.device, dtype = torch.bfloat16)
    status = (
        _cut()
        .library()
        .ui8_gemm(
            FAMILY,
            tile,
            1,  # bf16 out
            kxs,
            kws,
            0,  # torchao epilogue
            a.data_ptr(),
            w.data_ptr(),
            xs.data_ptr(),
            ws.data_ptr(),
            bias.data_ptr() if bias is not None else None,
            out.data_ptr(),
            m,
            n,
            k,
            k,
            k,
            n,
            _raw_stream(index),
        )
    )
    if status != 0:
        raise RuntimeError(f"ui8_gemm sm_100 tile {tile}: {_cut()._STATUS.get(status, status)}")
    _CALLS["gemm"][0] += 1
    return out


def _kind(kind: str) -> Optional[int]:
    if kind == "v1":
        return 0
    if kind == "v2":
        from .diffusion_convrot_quant import _rotq_scale_fp32
        return 1 if _rotq_scale_fp32("v2") else 2
    return None


def rotq_supported(x2d: Any, v2d: Any = None) -> bool:
    import torch

    if x2d.dim() != 2 or x2d.dtype != torch.bfloat16 or not x2d.is_cuda:
        return False
    m, k = x2d.shape
    if (
        k % 256
        or k < 256
        or k > 32768
        or m < 1
        or x2d.stride(-1) != 1
        or x2d.stride(0) % 8
        or x2d.data_ptr() % 16
    ):
        return False
    if v2d is not None:
        if v2d.shape != x2d.shape or v2d.dtype != x2d.dtype or v2d.device != x2d.device:
            return False
        if v2d.stride(-1) != 1 or v2d.stride(0) % 8 or v2d.data_ptr() % 16:
            return False
    return True


def rotq(
    x2d: Any,
    kind: str,
    v2d: Any = None,
) -> tuple:
    """(int8 [M, K], scale [M]) of ``x2d`` (or ``silu(x2d) * v2d``) rotated by the group-256 ConvRot Hadamard and
    quantized like torchao ``kind`` ("v1" / "v2"). Raises when the library refuses the call."""
    import torch

    fn = _rotq_fn()
    code = _kind(kind)
    if fn is None or code is None or not rotq_supported(x2d, v2d):
        raise RuntimeError("ui8_rotq: not available for this call")
    index = x2d.device.index
    if torch.cuda.current_device() != index:
        with torch.cuda.device(index):
            return rotq(x2d, kind, v2d)
    m, k = x2d.shape
    q = torch.empty((m, k), device = x2d.device, dtype = torch.int8)
    s = torch.empty((m,), device = x2d.device, dtype = torch.float32 if code == 1 else torch.bfloat16)
    status = fn(
        FAMILY,
        code,
        x2d.data_ptr(),
        v2d.data_ptr() if v2d is not None else None,
        x2d.stride(0),
        v2d.stride(0) if v2d is not None else 0,
        q.data_ptr(),
        s.data_ptr(),
        m,
        k,
        256,
        _raw_stream(index),
    )
    if status != 0:
        raise RuntimeError(f"ui8_rotq: status {status}")
    _CALLS["rotq"][0] += 1
    return q, s


def _rotq_probe(index: int, swiglu: bool) -> bool:
    """``rotq`` vs the stock rotation + quant (``codes_close``), v1 and v2, on the ``rotq_h16`` probe shapes (plain)
    or the SwiGLU probe's gates (saturated tails, zero, tiny) and values."""
    import torch

    from . import diffusion_convrot_quant as cq

    dev = torch.device("cuda", index)
    g = torch.Generator(device = "cpu").manual_seed(4 if swiglu else 3)
    shapes = cq._SWIGLU_PROBE_SHAPES if swiglu else cq._H16_PROBE_SHAPES
    for m, k in shapes:
        if swiglu:
            x = (cq._probe_input(m, k, g).float() * 0.05).to(torch.bfloat16).to(dev)
            x[0, :7] = torch.tensor([-90.0, -20.0, -1e-3, 0.0, 1e-3, 20.0, 90.0])
            v = cq._probe_input(m, k, g).to(dev)
        else:
            x, v = cq._probe_input(m, k, g).to(dev), None
        if not rotq_supported(x, v):
            continue  # a call the kernel does not cover runs the stock rotation + quant (``_h16_launch``)
        for kind in ("v1", "v2"):
            q, s = rotq(x, kind, v)
            rq, rs = cq.rotquant_reference(x, 256, kind, v)
            if not cq.codes_close(q, s, rq, rs):
                return False
    from .diffusion_cuda_graph import synchronize_outside_capture

    synchronize_outside_capture(dev)
    return True


def rotq_ok(index: int) -> tuple:
    """Once per card, outside any trace: (plain rotation ok, SwiGLU prologue ok)."""
    if index in _ROTQ_OK:
        return _ROTQ_OK[index]
    with _LOCK:
        if index in _ROTQ_OK:
            return _ROTQ_OK[index]
        res = (False, False)
        try:
            import torch
            if rotq_wanted(torch.cuda.get_device_capability(index)):
                plain = _rotq_probe(index, False)
                res = (plain, plain and _rotq_probe(index, True))
        except Exception:  # noqa: BLE001 - main's path stays
            res = (False, False)
        _ROTQ_OK[index] = res
        return res


def call_counts() -> dict:
    return {k: v[0] for k, v in _CALLS.items()}


def status(index: int) -> dict:
    """What card ``index`` runs (never probes)."""
    rot = _ROTQ_OK.get(index)
    return {
        "gemm": bool(_GEMM_OK.get(index)),
        "rotation": None if rot is None else bool(rot[0]),
        "swiglu": None if rot is None else bool(rot[1]),
        "library": _cut().library_path(),
    }
