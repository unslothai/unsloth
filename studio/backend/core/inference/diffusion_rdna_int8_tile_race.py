# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Per-shape tile race for the RDNA W8A8 int8 GEMM (``diffusion_native_w8a8_rdna``) on gfx1151.

The first large call (>= ``_RACE_MIN_M`` rows) of each (card, N, K, row bucket, output dtype, bias) runs today's tile
and every candidate in ``RACE_TILES`` on the call's own operands. A candidate is admitted only when its output is
``torch.equal`` to today's (the int32 accumulation is exact for any K order and the epilogue is the same fp32
``(acc * xs) * ws (+ bias)`` with fp fusion off, so a correct tile is bit-identical), and kept only when its median
time beats today's by ``_RACE_MARGIN``; otherwise the key keeps today's tile. Verdicts persist per card / toolchain /
this file's source (``diffusion_probe_cache.Namespace``); a stored winner is re-checked for equality once per process
before it serves a call. Never inside stream capture; any failure keeps today's tile for that key.

The candidates are the fastest bit-identical tiles of a 110-tile sweep on gfx1151 (Triton 3.6, ROCm 7.13) at the
Qwen-Image-2.1 / FLUX.3 klein 1024^2 shapes: 8 waves over 128x64 / 64x128 outputs with a 128-deep K step and a short
GROUP_M (2-4 row blocks share the weight tiles in L2) ran the large-N GEMMs 7-20% faster than today's tiles. 256-row tiles
(two 128-row activation tiles per weight tile, as hand-written HIP kernels use) were 7-40% slower than today's under
Triton, so none is raced.

Linux only by default: on Windows (torch 2.11 + ROCm 7.14, Triton 3.8) a prototype of this race sped Qwen-Image-2.1 up
5% but 2 of 9 renders were not byte-identical to today's, so Windows keeps today's tiles until that is explained.

``UNSLOTH_NATIVE_INT8_RDNA_TILE_RACE=0`` keeps today's tiles everywhere; ``=1`` also races on Windows and on RDNA cards
other than gfx1151 (unmeasured there)."""

from __future__ import annotations

import os
import statistics
import sys
import threading
from typing import Any, Optional

TILE_RACE_ENV = "UNSLOTH_NATIVE_INT8_RDNA_TILE_RACE"
# Cards and platforms the race was measured on; others keep today's tiles unless TILE_RACE_ENV=1.
_RACE_ARCHS = ("gfx1151",)
_RACE_PLATFORMS = ("linux",)
_RACE_MIN_M = 1024
_RACE_MARGIN = 0.03
_ROUNDS, _REPS = 3, 3
# (BLOCK_M, BLOCK_N, BLOCK_K, GROUP_M, warps, stages)
RACE_TILES = (
    (128, 64, 128, 4, 8, 2),
    (64, 128, 128, 4, 8, 2),
    (64, 128, 128, 2, 8, 2),
    (128, 64, 128, 2, 8, 2),
    (128, 128, 128, 4, 4, 2),
)
_SOURCES = ("diffusion_rdna_int8_tile_race.py", "diffusion_native_w8a8_rdna.py")

_MISSING = object()
_LOCK = threading.Lock()
_LOCAL = (
    threading.local()
)  # .suspended: the per-card parity probe's synthetic shapes are never raced
# key -> tile tuple or None (today's); "info": key -> race record (str keys, for the status / harness)
_STATE: dict = {
    "picks": {},
    "info": {},
    "tile_calls": 0,
    "today_calls": 0,
    "races": 0,
    "stored": 0,
    "rejected": 0,
}
_STORE: list = [None]


def race_mode() -> str:
    raw = (os.environ.get(TILE_RACE_ENV) or "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return "off"
    if raw in ("1", "true", "yes", "on", "force"):
        return "force"
    return "auto"


def row_bucket(m: int) -> int:
    """Power-of-two row bucket (4118 rows -> 4096): text-length changes do not re-race inside a render."""
    return 1 << (max(int(m), 1).bit_length() - 1)


def _store() -> Any:
    if _STORE[0] is None:
        from .diffusion_probe_cache import Namespace
        _STORE[0] = Namespace("rdna_int8_tiles", _SOURCES)
    return _STORE[0]


def _arch_ok(index: int) -> bool:
    if race_mode() == "force":
        return True
    if not sys.platform.startswith(_RACE_PLATFORMS):
        return False
    try:
        import torch

        from .rocm_bf16 import _device_gfx_arch
        return _device_gfx_arch(torch, int(index)) in _RACE_ARCHS
    except Exception:  # noqa: BLE001
        return False


def _skey(key: tuple, today_cfg: tuple) -> str:
    """Store key; today's tile is part of it (``UNSLOTH_NATIVE_INT8_RDNA_TILES`` can move it)."""
    _, n, k, bucket, dtype, bias = key
    return f"{n}x{k}|m{bucket}|{dtype}|bias{int(bias)}|today{'x'.join(map(str, today_cfg))}"


def _valid_tile(t: Any) -> Optional[tuple]:
    if not isinstance(t, (list, tuple)) or len(t) != 6:
        return None
    try:
        t = tuple(int(v) for v in t)
    except Exception:  # noqa: BLE001
        return None
    return t if t in RACE_TILES else None


def _time_ms(torch, fns: dict) -> dict:
    """Median ms per arm: one warm call each, then _ROUNDS rounds of _REPS calls, the arm order reversed every round.
    Waits only on the current stream (a device-wide sync would also wait on, and can break, a sibling capture)."""
    stream = torch.cuda.current_stream()
    for f in fns.values():
        f()
    stream.synchronize()
    names = list(fns)
    got: dict = {nm: [] for nm in names}
    for r in range(_ROUNDS):
        for nm in names if r % 2 == 0 else names[::-1]:
            e0 = torch.cuda.Event(enable_timing = True)
            e1 = torch.cuda.Event(enable_timing = True)
            e0.record(stream)
            for _ in range(_REPS):
                fns[nm]()
            e1.record(stream)
            e1.synchronize()
            got[nm].append(e0.elapsed_time(e1) / _REPS)
    return {nm: statistics.median(v) for nm, v in got.items()}


def _bits(torch, t):
    """Same-size integer view: bit equality (a float compare takes -0.0 == 0.0 and NaN != NaN)."""
    return t.view({1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()])


def _validate(torch, launch, tile, ref, scratch, xq, xs, wq, ws, bias, m, n, k) -> bool:
    """``tile`` reproduces ``ref`` bit for bit. The scratch starts as the bitwise complement of ``ref``, so an output
    element the tile does not write can never match."""
    torch.bitwise_not(_bits(torch, ref), out = _bits(torch, scratch))
    launch(tile, xq, xs, wq, ws, bias, scratch, m, n, k)
    return bool(torch.equal(_bits(torch, scratch), _bits(torch, ref)))


def _is_oom(torch, exc: BaseException) -> bool:
    # Triton's HIP launcher reports hipErrorOutOfMemory as a RuntimeError
    return isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()


def _capturing(torch) -> bool:
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001 - an unanswerable query is treated as a capture: no race now
        return True


def _race(torch, launch, today_cfg, xq, xs, wq, ws, bias, out, m, n, k) -> tuple:
    """(winning tile or None, record). ``record["errors"]`` counts candidates that raised (such a race is not stored)."""
    rec: dict = {"m": int(m), "today": list(today_cfg), "equal": {}, "ms": {}, "errors": 0}
    ref = torch.empty_like(out)
    launch(today_cfg, xq, xs, wq, ws, bias, ref, m, n, k)
    scratch = torch.empty_like(out)
    fns = {"today": lambda: launch(today_cfg, xq, xs, wq, ws, bias, scratch, m, n, k)}
    for tile in RACE_TILES:
        if tile == tuple(today_cfg):
            continue
        name = "x".join(map(str, tile))
        try:
            ok = _validate(torch, launch, tile, ref, scratch, xq, xs, wq, ws, bias, m, n, k)
        except Exception as exc:  # noqa: BLE001 - a tile that does not build here is out of the race
            if _is_oom(torch, exc):
                raise torch.cuda.OutOfMemoryError(str(exc)[:200]) from exc
            rec["equal"][name] = f"{type(exc).__name__}: {str(exc)[:120]}"
            rec["errors"] += 1
            continue
        rec["equal"][name] = ok
        if ok:
            fns[tile] = lambda t = tile: launch(t, xq, xs, wq, ws, bias, scratch, m, n, k)
    del ref
    if len(fns) == 1:
        rec["pick"] = None
        return None, rec
    ms = _time_ms(torch, fns)
    rec["ms"] = {
        ("today" if nm == "today" else "x".join(map(str, nm))): round(v, 4) for nm, v in ms.items()
    }
    best = min((t for t in fns if t != "today"), key = lambda t: ms[t])
    win = best if ms[best] < ms["today"] * (1.0 - _RACE_MARGIN) else None
    rec["pick"] = None if win is None else list(win)
    return win, rec


def _key(index: int, out, m: int, n: int, k: int, bias) -> tuple:
    return (int(index), int(n), int(k), row_bucket(m), str(out.dtype), bias is not None)


def pick(
    index: Optional[int],
    launch,
    today_cfg: tuple,
    xq,
    xs,
    wq,
    ws,
    bias,
    out,
    m: int,
    n: int,
    k: int,
) -> Optional[tuple]:
    """Tile for this call (None = today's). ``launch(cfg, xq, xs, wq, ws, bias, out, m, n, k)`` runs one tile."""
    if index is None or m < _RACE_MIN_M or getattr(_LOCAL, "suspended", 0) or race_mode() == "off":
        return None
    key = _key(index, out, m, n, k, bias)
    got = _STATE["picks"].get(key, _MISSING)
    if got is not _MISSING:
        return got
    if not _arch_ok(index):
        _STATE["picks"][key] = None
        return None
    import torch

    # the operand's card, not the caller's current one: its capture state, its stream, its timing events
    with torch.cuda.device(int(index)):
        if _capturing(torch):
            return None  # decided at a later eager call
        with _LOCK:
            got = _STATE["picks"].get(key, _MISSING)
            if got is not _MISSING:
                return got
            if _capturing(torch):  # a capture that began while this thread waited for the lock
                return None
            win, rec = _decide(torch, launch, today_cfg, key, xq, xs, wq, ws, bias, out, m, n, k)
            _STATE["picks"][key] = win
            _STATE["info"][f"cuda:{int(index)}|{_skey(key, today_cfg)}"] = rec
    return win


def _decide(torch, launch, today_cfg, key, xq, xs, wq, ws, bias, out, m, n, k) -> tuple:
    card, skey = f"cuda:{key[0]}", _skey(key, today_cfg)
    try:
        stored = _store().get(card, skey)
        if isinstance(stored, dict) and "pick" in stored:
            tile = _valid_tile(stored.get("pick"))
            if stored.get("pick") is None:
                return None, dict(stored, source = "stored")
            if tile is not None:
                # a stored winner serves only after it reproduces today's output on this process's operands
                ref = torch.empty_like(out)
                launch(today_cfg, xq, xs, wq, ws, bias, ref, m, n, k)
                same = _validate(
                    torch, launch, tile, ref, torch.empty_like(out), xq, xs, wq, ws, bias, m, n, k
                )
                del ref
                if same:
                    return tile, dict(stored, source = "stored", recheck_equal = True)
        win, rec = _race(torch, launch, today_cfg, xq, xs, wq, ws, bias, out, m, n, k)
        _STATE["races"] += 1
        # a race where a candidate raised may have lost to a transient failure: decided for this process only
        if not rec["errors"] and _store().put(
            card, skey, {k_: rec[k_] for k_ in ("m", "today", "ms", "pick")}
        ):
            _STATE["stored"] += 1
        _log(skey, rec, win)
        return win, rec
    except Exception as exc:  # noqa: BLE001 - a failed race keeps today's tile for this key, nothing stored
        if _is_oom(torch, exc):
            return None, {"error": "out of memory during the race (not stored; today's tile)"}
        return None, {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}


def reject(index: Optional[int], tile: tuple, out, m: int, n: int, k: int, bias) -> None:
    """A raced tile failed to launch: its key takes today's tile for the rest of this process."""
    if index is None:
        return
    key = _key(index, out, m, n, k, bias)
    with _LOCK:
        if _STATE["picks"].get(key) == tile:
            _STATE["picks"][key] = None
            _STATE["rejected"] += 1


def _log(skey: str, rec: dict, win: Optional[tuple]) -> None:
    try:
        from loggers import get_logger
        log = get_logger(__name__)
    except Exception:  # noqa: BLE001
        import logging
        log = logging.getLogger(__name__)
    ms = rec.get("ms") or {}
    log.info(
        "diffusion.native_quant: RDNA int8 GEMM tile race %s: %s (ms %s)",
        skey,
        "today's tile" if win is None else "tile " + "x".join(map(str, win)),
        ms,
    )


class suspended:
    """Context: calls in this thread take today's tile without racing (the per-card parity probe)."""

    def __enter__(self):
        _LOCAL.suspended = getattr(_LOCAL, "suspended", 0) + 1
        return self

    def __exit__(self, *exc):
        _LOCAL.suspended -= 1
        return False


def count(tile: Optional[tuple]) -> None:
    if tile is None:
        _STATE["today_calls"] += 1
    else:
        _STATE["tile_calls"] += 1


def report() -> dict:
    with _LOCK:
        info = {k: dict(v) for k, v in _STATE["info"].items()}
    return {
        "keys": info,
        "tile_calls": int(_STATE["tile_calls"]),
        "today_calls": int(_STATE["today_calls"]),
        "races": int(_STATE["races"]),
        "stored": int(_STATE["stored"]),
        "rejected": int(_STATE["rejected"]),
        "mode": race_mode(),
    }


def reset() -> None:
    """Tests: forget every in-process pick and counter (the persisted store is untouched)."""
    with _LOCK:
        _STATE["picks"].clear()
        _STATE["info"].clear()
        for c in ("tile_calls", "today_calls", "races", "stored", "rejected"):
            _STATE[c] = 0
        _STORE[0] = None
