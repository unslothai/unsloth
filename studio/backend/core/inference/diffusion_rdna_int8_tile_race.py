# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Per-shape tile race for the RDNA W8A8 int8 GEMM (``diffusion_native_w8a8_rdna``) on gfx1151.

The first large call of each (card, N, K, row bucket, dtype, bias) runs today's tile and every ``RACE_TILES``
candidate on its own operands. A candidate is admitted only if ``torch.equal`` to today's (exact int32 accumulation,
same fp32 epilogue with fp fusion off) and kept only if it beats today's by ``_RACE_MARGIN``. Verdicts persist per
card / toolchain / source; a stored winner is re-checked once per process. Never inside capture; failures keep today's.

Candidates: fastest bit-identical tiles of a 110-tile gfx1151 sweep (7-20% faster on large-N GEMMs); 256-row tiles
were 7-40% slower under Triton. Linux only by default: on Windows a prototype gave 2 of 9 non-identical renders.
``UNSLOTH_NATIVE_INT8_RDNA_TILE_RACE=0`` disables; ``=1`` also races on Windows and other RDNA cards.

A call of ``2 * _RACE_MAX_M`` rows or more (video: 1344x768, 10 s, a reference clip) shares the verdict of
``_RACE_MAX_M`` rows and races on that many of its own. A race runs 11 launches per tile and holds two more outputs: on
all 58,815 rows of a MiniMax-H3 clip with one reference video that was 73 s and 7 GB inside the first step.
``UNSLOTH_NATIVE_INT8_RDNA_TILE_RACE_MAX_ROWS=0`` races every row bucket on all rows, as before.

On an image render or load (``diffusion_int8_cutlass_defer.allow``) nothing races on the request path: a key with no
in-process pick serves today's tile and queues one unit (its shape, today's tile, never its operands) on the deferred
CUTLASS race thread, which runs it once a render has ended and Studio has been idle (a client busy past
``_DEFER_TRICKLE_AFTER`` renders: one unit per render end). A unit races the tiles on seeded synthetic operands of the
key's shape (exact int32 accumulation and the same fp32 epilogue, so the verdict does not depend on the values), stores
the verdict as an inline race would, and publishes the winner before the next render is let in; that render re-records
its CUDA graphs. A stored winner is re-checked the same way in a unit, on today's tile until it passes. A render that
arrives stops a unit after its step in flight (one tile's check or one timing round; a unit between back-to-back
renders: once that render waited ``diffusion_int8_cutlass_defer._QUOTA_SLICE_S``); the steps it finished stay in memory
and it goes on from them later. Not armed
(video) or ``UNSLOTH_NATIVE_INT8_RDNA_TILE_RACE_DEFER=0``: the race runs inline as before."""

from __future__ import annotations

import os
import statistics
import sys
import threading
from typing import Any, Optional

TILE_RACE_ENV = "UNSLOTH_NATIVE_INT8_RDNA_TILE_RACE"
DEFER_ENV = "UNSLOTH_NATIVE_INT8_RDNA_TILE_RACE_DEFER"
MAX_ROWS_ENV = "UNSLOTH_NATIVE_INT8_RDNA_TILE_RACE_MAX_ROWS"
# back-to-back renders before a never-idle client's queued keys race one per render end (the sm75 native defer's)
_DEFER_TRICKLE_AFTER = 3
_UNIT_SEED = 1234
# free memory a unit leaves on the card beyond its operands and outputs
_UNIT_HEADROOM = 512 << 20
_RACE_ARCHS = ("gfx1151",)
_RACE_PLATFORMS = ("linux",)
_RACE_MIN_M = 1024
_RACE_MAX_M = 16384
# most rows one tile covers: a race on fewer rows keeps the call's partly filled last tile
_TILE_ROWS = 128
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
# MiniMax-H3 video is not armed for the deferred race: these raced inline in render 1 (~24 s), today kept 437 of 440
_H3_VIDEO_PRERACED = tuple(
    f"{nk}|m{rows}|torch.bfloat16|bias0|today128x128x128x8x8x2"
    for nk in ("7168x5376", "5376x7168", "28672x5376", "5376x14336")
    for rows in (8192, 16384)
)
# its text rows with one or two reference videos: they run once per render, so no race pays there
_H3_VIDEO_TEXT_PRERACED = (
    "7168x5376|m4096|torch.bfloat16|bias0|today128x128x128x8x8x2",
    "5376x7168|m4096|torch.bfloat16|bias0|today128x128x128x8x8x2",
    "5376x14336|m4096|torch.bfloat16|bias0|today128x128x128x8x8x2",
    "5376x5120|m4096|torch.bfloat16|bias1|today128x128x128x8x8x2",
    "5376x5120|m8192|torch.bfloat16|bias1|today128x128x128x8x8x2",
)
# LTX-2.5's feed-forward at 1280x704, 121 frames (3520 and 14080 tokens) held up the first clip for up to 12 s: today
# kept in both of two first starts, the best other tile 0 to 2.0% faster
_LTX25_PRERACED = (
    "16384x4096|m2048|torch.bfloat16|bias0|today64x128x128x8x4x2",
    "16384x4096|m8192|torch.bfloat16|bias0|today64x128x128x8x4x2",
    "4096x16384|m8192|torch.bfloat16|bias0|today128x128x128x8x8x2",
)
# arch -> store keys whose race keeps today's tile (gfx1151 FLUX.3 Klein, rows 4096 / 8192; MiniMax-H3 video, rows
# 8192 / 16384 and up, its text rows; LTX-2.5): no first-session race. Today's tile is the default build, so output is unchanged;
# UNSLOTH_NATIVE_INT8_RDNA_TILE_RACE=1 races them.
PRERACED_TODAY: dict = {
    "gfx1151": frozenset(
        {
            "3072x3072|m4096|torch.bfloat16|bias0|today64x128x128x8x4x2",
            "3072x3072|m8192|torch.bfloat16|bias0|today64x128x128x8x4x2",
            "18432x3072|m4096|torch.bfloat16|bias0|today64x128x128x8x4x2",
            "18432x3072|m8192|torch.bfloat16|bias0|today64x128x128x8x4x2",
            "3072x9216|m4096|torch.bfloat16|bias0|today128x128x128x8x8x2",
            "3072x9216|m8192|torch.bfloat16|bias0|today128x128x128x8x8x2",
            *_H3_VIDEO_PRERACED,
            *_H3_VIDEO_TEXT_PRERACED,
            *_LTX25_PRERACED,
        }
    ),
}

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
    "deferred": 0,
    "published": 0,
}
_STORE: list = [None]
# key -> the deferred race job holding its unit (None until scheduled)
_DEFERRED: dict = {}


class _Preempted(Exception):
    """A render arrived while a unit was timing: its finished steps stay in the unit's ``part``."""


def race_mode() -> str:
    raw = (os.environ.get(TILE_RACE_ENV) or "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return "off"
    if raw in ("1", "true", "yes", "on", "force"):
        return "force"
    return "auto"


def defer_enabled() -> bool:
    raw = (os.environ.get(DEFER_ENV) or "").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _defer_armed() -> bool:
    """An image render / load armed the deferred race (video and unarmed callers race inline)."""
    if not defer_enabled():
        return False
    try:
        from . import diffusion_int8_cutlass_defer as defer
        return bool(defer.allowed())
    except Exception:  # noqa: BLE001
        return False


def _max_rows() -> Optional[int]:
    raw = (os.environ.get(MAX_ROWS_ENV) or "").strip().lower()
    return None if raw in ("0", "false", "no", "off") else _RACE_MAX_M


def row_bucket(m: int) -> int:
    """Power-of-two row bucket so text-length changes do not re-race; ``_RACE_MAX_M`` is the last one."""
    bucket = 1 << (max(int(m), 1).bit_length() - 1)
    limit = _max_rows()
    return bucket if limit is None else min(bucket, limit)


def _race_rows(m: int) -> int:
    """Rows a race of an ``m``-row call runs on: all of them inside its bucket, else ``_RACE_MAX_M`` and the part of
    a tile that the call ends with."""
    limit = _max_rows()
    return m if limit is None or m < 2 * limit else limit + m % _TILE_ROWS


def _store() -> Any:
    if _STORE[0] is None:
        from .diffusion_probe_cache import Namespace
        _STORE[0] = Namespace("rdna_int8_tiles", _SOURCES, quant_sources = False)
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


def _card_arch(index: int) -> Optional[str]:
    try:
        import torch

        from .rocm_bf16 import _device_gfx_arch
        return _device_gfx_arch(torch, int(index))
    except Exception:  # noqa: BLE001
        return None


def _preraced_today(index: int, skey: str) -> bool:
    """Whether this card's arch ships a pre-raced "today's tile" verdict for ``skey`` (auto mode only)."""
    if race_mode() != "auto":
        return False
    # redirected lanes only make today's tile faster: a race it won without them it wins with them
    skey = skey[: -len(_ZERO_TAIL_SUFFIX)] if skey.endswith(_ZERO_TAIL_SUFFIX) else skey
    return skey in PRERACED_TODAY.get(str(_card_arch(index) or ""), frozenset())


_ZERO_TAIL_SUFFIX = "|zero_tail"


def _skey(key: tuple, today_cfg: tuple) -> str:
    """Store key; today's tile is part of it (``UNSLOTH_NATIVE_INT8_RDNA_TILES`` can move it)."""
    from .diffusion_native_w8a8_rdna import zero_tail

    _, n, k, bucket, dtype, bias = key
    suffix = _ZERO_TAIL_SUFFIX if zero_tail(today_cfg) else ""
    return f"{n}x{k}|m{bucket}|{dtype}|bias{int(bias)}|today{'x'.join(map(str, today_cfg))}{suffix}"


def _valid_tile(t: Any) -> Optional[tuple]:
    if not isinstance(t, (list, tuple)) or len(t) != 6:
        return None
    try:
        t = tuple(int(v) for v in t)
    except Exception:  # noqa: BLE001
        return None
    return t if t in RACE_TILES else None


def _time_ms(
    torch,
    fns: dict,
    stop = None,
    got: Optional[dict] = None,
) -> dict:
    """Median ms per arm. Syncs only the current stream: a device-wide sync can break a sibling capture. ``stop()``
    true between rounds (a render arrived) raises ``_Preempted``; ``got`` keeps the finished rounds for the next try."""
    stream = torch.cuda.current_stream()
    for f in fns.values():
        f()
    stream.synchronize()
    names = list(fns)
    got = {} if got is None else got
    if set(got) != set(names):
        got.clear()
        got.update({nm: [] for nm in names})
    for r in range(min(len(v) for v in got.values()), _ROUNDS):
        if stop is not None and stop():
            raise _Preempted()
        took: dict = {}
        for nm in names if r % 2 == 0 else names[::-1]:
            e0 = torch.cuda.Event(enable_timing = True)
            e1 = torch.cuda.Event(enable_timing = True)
            e0.record(stream)
            for _ in range(_REPS):
                fns[nm]()
            e1.record(stream)
            e1.synchronize()
            took[nm] = e0.elapsed_time(e1) / _REPS
        for nm, ms in took.items():
            got[nm].append(ms)
    return {nm: statistics.median(v) for nm, v in got.items()}


def _bits(torch, t):
    """Same-size integer view: bit equality (a float compare takes -0.0 == 0.0 and NaN != NaN)."""
    return t.view({1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()])


def _validate(torch, launch, tile, ref, scratch, xq, xs, wq, ws, bias, m, n, k) -> bool:
    """Bit-exact check; scratch starts as ~ref so unwritten elements can never match."""
    torch.bitwise_not(_bits(torch, ref), out = _bits(torch, scratch))
    launch(tile, xq, xs, wq, ws, bias, scratch, m, n, k)
    return bool(torch.equal(_bits(torch, scratch), _bits(torch, ref)))


def _is_oom(torch, exc: BaseException) -> bool:
    # Triton's HIP launcher reports hipErrorOutOfMemory as a RuntimeError
    text = str(exc).lower()
    return (
        isinstance(exc, torch.cuda.OutOfMemoryError)
        or "out of memory" in text
        or "hiperroroutofmemory" in text
    )


def _capturing(torch) -> bool:
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001 - an unanswerable query is treated as a capture: no race now
        return True


def _race(
    torch,
    launch,
    today_cfg,
    xq,
    xs,
    wq,
    ws,
    bias,
    out,
    m,
    n,
    k,
    stop = None,
    part: Optional[dict] = None,
) -> tuple:
    """(winning tile or None, record). ``record["errors"]`` counts candidates that raised (such a race is not stored).
    ``part``: the checked tiles and timed rounds of an earlier try that ``stop`` ended; the race goes on from them."""
    part = {} if part is None else part
    rec: dict = part.setdefault(
        "rec", {"m": int(m), "today": list(today_cfg), "equal": {}, "ms": {}, "errors": 0}
    )
    ref = torch.empty_like(out)
    launch(today_cfg, xq, xs, wq, ws, bias, ref, m, n, k)
    scratch = torch.empty_like(out)
    fns = {"today": lambda: launch(today_cfg, xq, xs, wq, ws, bias, scratch, m, n, k)}
    for tile in RACE_TILES:
        if tile == tuple(today_cfg):
            continue
        name = "x".join(map(str, tile))
        arm = lambda t = tile: launch(t, xq, xs, wq, ws, bias, scratch, m, n, k)  # noqa: E731
        if name in rec["equal"]:
            if rec["equal"][name] is True:
                fns[tile] = arm
            continue
        if stop is not None and stop():
            raise _Preempted()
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
            fns[tile] = arm
    del ref
    if len(fns) == 1:
        rec["pick"] = None
        return None, rec
    ms = (
        _time_ms(torch, fns)
        if stop is None
        else _time_ms(torch, fns, stop, part.setdefault("rounds", {}))
    )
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
    if got is not _MISSING and not (got is None and key in _DEFERRED and _dropped(key)):
        return got
    got = _STATE["picks"].get(key, _MISSING)
    if got is not _MISSING:
        return got
    if not _arch_ok(index):
        _STATE["picks"][key] = None
        return None
    if _preraced_today(index, _skey(key, today_cfg)):
        with _LOCK:
            _STATE["picks"][key] = None
            _STATE["info"][f"cuda:{int(index)}|{_skey(key, today_cfg)}"] = {
                "pick": None,
                "source": "preraced",
            }
        return None
    rows = _race_rows(m)
    if rows < m:  # views of the first rows, no copy
        xq, out, m = xq[:rows], out[:rows], rows
        xs = None if xs is None else xs[:rows]
    if _defer_armed():
        return _defer(index, launch, today_cfg, key, out, bias, m, n, k)
    import torch

    # the operand's card, not the caller's current one: its capture state, its stream, its timing events
    with torch.cuda.device(int(index)):
        if _capturing(torch):
            return None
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


def _defer(
    index: int, launch, today_cfg: tuple, key: tuple, out, bias, m: int, n: int, k: int
) -> None:
    """Request path, armed: serve today's tile (None) and queue the key's unit; a stored loss serves at once."""
    from functools import partial

    from . import diffusion_int8_cutlass_defer as defer

    card, skey = f"cuda:{key[0]}", _skey(key, today_cfg)
    ikey = f"{card}|{skey}"
    with _LOCK:
        got = _STATE["picks"].get(key, _MISSING)
        if got is not _MISSING:
            return got  # another thread queued or decided it meanwhile
        _STATE["picks"][key] = None
    kind, tile, stored = "race", None, None
    try:
        stored = _store().get(card, skey)
    except Exception:  # noqa: BLE001 - an unreadable store races again in the unit
        stored = None
    if isinstance(stored, dict) and "pick" in stored:
        if stored.get("pick") is None:
            with _LOCK:
                _STATE["info"][ikey] = dict(stored, source = "stored")
            return None
        tile = _valid_tile(stored.get("pick"))
        if tile is not None:
            kind = "recheck"
    spec = {
        "kind": kind,
        "tile": tile,
        "stored": dict(stored) if kind == "recheck" else None,
        "today": tuple(today_cfg),
        "m": int(m),
        "n": int(n),
        "k": int(k),
        "dtype": out.dtype,
        "bias": None if bias is None else bias.dtype,
    }
    owner = defer.current_owner() or 0
    with _LOCK:
        _DEFERRED[key] = None
        _STATE["deferred"] += 1
        _STATE["info"][ikey] = {"pick": None, "source": "deferred", "kind": kind}
    try:
        defer.schedule(
            int(index),
            [partial(_defer_unit, key, spec, launch)],
            _logger(),
            before = _defer_before,
            after = _defer_after,
            owner = owner,
            # idle spells first: only a client busy past this many renders waits for one key per render
            drain = False,
            promote_after = _DEFER_TRICKLE_AFTER,
            resumable = True,
        )
        with defer._COND:
            job = defer._JOBS.get((int(index), owner, "idle"))
        with _LOCK:
            if key in _DEFERRED:
                _DEFERRED[key] = job
    except Exception:  # noqa: BLE001 - never queued: the next call tries again, on today's tile meanwhile
        with _LOCK:
            _DEFERRED.pop(key, None)
            _STATE["info"].pop(ikey, None)
            if _STATE["picks"].get(key, _MISSING) is None:
                _STATE["picks"].pop(key, None)
    return None


def _defer_before() -> bool:
    return True


def _defer_after() -> int:
    return 0


def _unit_device(torch, card: int):
    return torch.device("cuda", int(card))


def _free_bytes(torch, card: int) -> Optional[int]:
    try:
        return int(torch.cuda.mem_get_info(int(card))[0])
    except Exception:  # noqa: BLE001
        return None


def _unit_operands(torch, spec: dict, card: int) -> tuple:
    """Seeded synthetic operands of the key's shape on its card: int8 codes, positive fp32 row scales, a bias."""
    dev = _unit_device(torch, card)
    m, n, k = spec["m"], spec["n"], spec["k"]
    gen = torch.Generator(device = dev)
    gen.manual_seed(_UNIT_SEED)
    xq = torch.randint(-127, 128, (m, k), generator = gen, dtype = torch.int8, device = dev)
    wq = torch.randint(-127, 128, (n, k), generator = gen, dtype = torch.int8, device = dev)
    xs = torch.rand((m, 1), generator = gen, dtype = torch.float32, device = dev) * 0.05 + 1e-3
    ws = torch.rand((n,), generator = gen, dtype = torch.float32, device = dev) * 1e-2 + 1e-4
    bias = None
    if spec["bias"] is not None:
        bias = torch.randn((n,), generator = gen, dtype = torch.float32, device = dev).to(spec["bias"])
    out = torch.empty((m, n), dtype = spec["dtype"], device = dev)
    return xq, xs, wq, ws, bias, out


def _unit_bytes(torch, spec: dict) -> int:
    m, n, k = spec["m"], spec["n"], spec["k"]
    out = torch.empty((), dtype = spec["dtype"]).element_size()
    # operands, scales, the output and the race's two (today's reference, scratch)
    return m * k + n * k + 4 * (m + 2 * n) + 3 * m * n * out


def _run_unit(torch, launch, spec: dict, key: tuple, stop) -> tuple:
    """(winning tile or None, record) of one queued key on synthetic operands; raises ``_Preempted``."""
    card, skey = f"cuda:{key[0]}", _skey(key, spec["today"])
    m, n, k, today = spec["m"], spec["n"], spec["k"], spec["today"]
    free = _free_bytes(torch, key[0])
    need = _unit_bytes(torch, spec) + _UNIT_HEADROOM
    if free is not None and free < need:
        return None, {
            "pick": None,
            "error": f"skipped: {free >> 20} MiB free, {need >> 20} MiB needed",
        }
    xq, xs, wq, ws, bias, out = _unit_operands(torch, spec, key[0])
    if spec["kind"] == "recheck":
        tile = spec["tile"]
        ref = torch.empty_like(out)
        launch(today, xq, xs, wq, ws, bias, ref, m, n, k)
        same = _validate(
            torch, launch, tile, ref, torch.empty_like(out), xq, xs, wq, ws, bias, m, n, k
        )
        del ref
        if same:
            return tile, dict(spec["stored"] or {}, source = "stored", recheck_equal = True)
        # a stored winner that no longer reproduces today's output is never served: race the key again
        spec["kind"] = "race"
    win, rec = _race(
        torch, launch, today, xq, xs, wq, ws, bias, out, m, n, k, stop, spec.setdefault("part", {})
    )
    with _LOCK:
        _STATE["races"] += 1
    if not rec["errors"] and _store().put(
        card, skey, {k_: rec[k_] for k_ in ("m", "today", "ms", "pick")}
    ):
        with _LOCK:
            _STATE["stored"] += 1
    _log(skey, rec, win)
    return win, rec


def _defer_unit(key: tuple, spec: dict, launch) -> Any:
    """One queued key on the deferred race thread, between renders. False = held off or a render arrived (runs again
    later, nothing stored); 1 = a winner was published (the next render re-records its CUDA graphs); 0 = today's."""
    with _LOCK:
        if key not in _DEFERRED:
            return 0  # cancelled meanwhile
    ikey = f"cuda:{key[0]}|{_skey(key, spec['today'])}"
    if race_mode() == "off":
        with _LOCK:
            _DEFERRED.pop(key, None)
        return 0
    import threading as _threading

    import torch

    from . import diffusion_int8_cutlass_defer as defer
    from .diffusion_cuda_graph import hold_device_off_capture

    card = int(key[0])
    # idle-only (``defer.race_idle``): a render arriving stops the unit at its next timing round
    stop = defer.unit_stop()
    win, rec = None, None
    with hold_device_off_capture(card) as safe:
        if not safe:
            return False
        try:
            with torch.cuda.device(card):
                win, rec = _run_unit(torch, launch, spec, key, stop)
        except _Preempted:
            return False
        except Exception as exc:  # noqa: BLE001 - a failed unit keeps today's tile for this key, nothing stored
            win = None
            rec = {
                "pick": None,
                "error": "out of memory during the race (not stored; today's tile)"
                if _is_oom(torch, exc)
                else f"{type(exc).__name__}: {str(exc)[:200]}",
            }
    rec = dict(rec, deferred = True, thread = _threading.current_thread().name)
    with _LOCK:
        if _DEFERRED.pop(key, _MISSING) is _MISSING or race_mode() == "off":
            return 0  # cancelled (an unload) while it ran: nothing of it serves
        # published between renders: a render arriving now waits for this unit in ``render_begin``
        _STATE["picks"][key] = win
        _STATE["info"][ikey] = rec
        if win is not None:
            _STATE["published"] += 1
    return 1 if win is not None else 0


def _dropped(key: tuple) -> bool:
    """A queued key whose unit the deferred race no longer holds (an unload or a failed load cancelled it): the next
    call queues it again."""
    job = _DEFERRED.get(key)
    try:
        from . import diffusion_int8_cutlass_defer as defer

        # its own job, not any job on the card: requeuing one cancelled key must not hide the others
        if (not job.cancelled) if job is not None else defer.pending(key[0]):
            return False
    except Exception:  # noqa: BLE001
        return False
    with _LOCK:
        if _DEFERRED.pop(key, _MISSING) is _MISSING:
            return False
        if _STATE["picks"].get(key, _MISSING) is None:
            _STATE["picks"].pop(key, None)
        return True


def _logger() -> Any:
    try:
        from loggers import get_logger
        return get_logger(__name__)
    except Exception:  # noqa: BLE001
        import logging
        return logging.getLogger(__name__)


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
        "deferred": int(_STATE["deferred"]),
        "published": int(_STATE["published"]),
        "pending": len(_DEFERRED),
        "defer": defer_enabled(),
        "mode": race_mode(),
    }


def reset() -> None:
    """Tests: forget every in-process pick and counter (the persisted store is untouched)."""
    with _LOCK:
        _STATE["picks"].clear()
        _STATE["info"].clear()
        for c in (
            "tile_calls",
            "today_calls",
            "races",
            "stored",
            "rejected",
            "deferred",
            "published",
        ):
            _STATE[c] = 0
        _DEFERRED.clear()
        _STORE[0] = None
