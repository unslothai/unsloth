# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Per-card choice between one packed SwiGLU gate + value GEMM (N = 2 x mlp width) and two GEMMs of the parts for
dense Qwen-Image-2.1 (``diffusion_qwenimage21_dense_fused``). cuBLAS can pick a slower kernel for the packed shape
(sglang#41339 measured +462 us per block-step on sm120), so neither choice is right on every card.

Raced once per (card, dtype, N, K) at load, on the model's own weights and random rows at ``RACE_ROWS`` (one image at
1024^2 and a batch of four), L2 flushed before every timed GEMM. Split is kept only if it wins by ``_WIN`` at one row
count and loses by at most ``_LOSS`` at the other: one choice serves every batch size, so a winner at one image never
reaches batched rows unmeasured. Verdicts persist per card / toolchain / driver (``diffusion_probe_cache``). Never
raced inside a request or a capture: those take a stored or in-process verdict, else the packed GEMM.
``UNSLOTH_DIFFUSION_Q21_DENSE_GATE_UP=1`` always packs, ``=0`` always splits."""

from __future__ import annotations

import contextlib
import contextvars
import os
import statistics
import threading
from typing import Any, Iterator

GATE_UP_ENV = "UNSLOTH_DIFFUSION_Q21_DENSE_GATE_UP"
RACE_ROWS = (4096, 16384)
_WIN = 0.02
_LOSS = 0.01
_ROUNDS, _REPS = 5, 3
_SOURCES = ("diffusion_qwenimage21_gate_up_race.py",)

PACKED = "packed"
SPLIT = "split"

_LOCK = threading.Lock()
# (device index, dtype, n, k) -> PACKED / SPLIT; "info": str key -> race record (status / harness)
_STATE: dict = {"picks": {}, "info": {}, "races": 0, "stored": 0}
_STORE: list = [None]
# Set while a user's request waits on the caller (the deferred speed profile at the 3rd image): no race there.
_IN_REQUEST: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "unsloth_q21_gate_up_in_request", default = False
)


@contextlib.contextmanager
def request_scope() -> Iterator[None]:
    token = _IN_REQUEST.set(True)
    try:
        yield
    finally:
        _IN_REQUEST.reset(token)


def mode() -> str:
    raw = (os.environ.get(GATE_UP_ENV) or "").strip().lower()
    if raw in ("0", "off", "false", "no", SPLIT):
        return SPLIT
    if raw in ("1", "on", "true", "yes", PACKED):
        return PACKED
    return "auto"


def _store() -> Any:
    if _STORE[0] is None:
        from .diffusion_probe_cache import Namespace
        _STORE[0] = Namespace("q21_gate_up", _SOURCES)
    return _STORE[0]


def _key(index: int, dtype: Any, n: int, k: int) -> tuple:
    return (int(index), str(dtype), int(n), int(k))


def _skey(key: tuple) -> str:
    _, dtype, n, k = key
    return f"{dtype}|n{n}|k{k}|rows{'x'.join(map(str, RACE_ROWS))}"


def _capturing(torch: Any) -> bool:
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001 - unanswerable: treated as a capture, no race now
        return True


def _time_ms(torch: Any, fns: dict, flush: Any) -> dict:
    """Median ms per arm, arms interleaved (order flipped each round), L2 flushed before every timed call. Syncs only
    the current stream."""
    stream = torch.cuda.current_stream()
    for f in fns.values():
        f()
    stream.synchronize()
    names = list(fns)
    events: dict = {nm: [] for nm in names}
    for r in range(_ROUNDS):
        for nm in names if r % 2 == 0 else names[::-1]:
            for _ in range(_REPS):
                flush.zero_()
                e0 = torch.cuda.Event(enable_timing = True)
                e1 = torch.cuda.Event(enable_timing = True)
                e0.record(stream)
                fns[nm]()
                e1.record(stream)
                events[nm].append((e0, e1))
    stream.synchronize()
    return {nm: statistics.median(a.elapsed_time(b) for a, b in v) for nm, v in events.items()}


def _verdict(ms: dict) -> str:
    """SPLIT only if it wins by ``_WIN`` at some row count and loses by no more than ``_LOSS`` at any."""
    ratios = [ms[m][SPLIT] / ms[m][PACKED] for m in RACE_ROWS]
    if min(ratios) <= 1.0 - _WIN and max(ratios) <= 1.0 + _LOSS:
        return SPLIT
    return PACKED


def _race(torch: Any, gate_w: Any, proj_w: Any) -> dict:
    import torch.nn.functional as F

    device = gate_w.device
    n, k = int(gate_w.shape[0]), int(gate_w.shape[1])
    rows = max(RACE_ROWS)
    esize = gate_w.element_size()
    try:
        l2 = int(getattr(torch.cuda.get_device_properties(device), "L2_cache_size", 0) or 0)
    except Exception:  # noqa: BLE001
        l2 = 0
    flush_bytes = max(2 * l2, 64 << 20)
    # packed weight + input + packed output + both split outputs + the flush buffer, with headroom
    need = (2 * n * k + rows * k + 4 * rows * n) * esize + flush_bytes
    free, _total = torch.cuda.mem_get_info(device)
    if free < int(need * 1.25):
        return {"pick": PACKED, "error": f"not enough free memory to race ({free >> 20} MiB free)"}
    rec: dict = {"n": n, "k": k, "ms": {}}
    with torch.no_grad():
        packed_w = torch.cat([gate_w.detach(), proj_w.detach()], dim = 0)
        flush = torch.empty(flush_bytes // 4, dtype = torch.int32, device = device)
        gen = torch.Generator(device = device)
        gen.manual_seed(0)
        x_all = torch.randn(rows, k, generator = gen, device = device, dtype = torch.float32).to(
            gate_w.dtype
        )
        gw, pw = gate_w.detach(), proj_w.detach()
        for m in RACE_ROWS:
            x = x_all[:m]
            fns = {
                PACKED: lambda x = x: F.linear(x, packed_w),
                SPLIT: lambda x = x: (F.linear(x, gw), F.linear(x, pw)),
            }
            rec["ms"][m] = {nm: round(v, 4) for nm, v in _time_ms(torch, fns, flush).items()}
        del packed_w, flush, x_all
    rec["pick"] = _verdict(rec["ms"])
    return rec


def decide(gate_w: Any, proj_w: Any, *, allow_race: bool) -> str:
    """PACKED or SPLIT for a dense gate / value pair on ``gate_w``'s card. ``allow_race`` only at load, never inside a
    request: otherwise the stored or in-process verdict, else PACKED (the GEMM shipped before this race)."""
    forced = mode()
    if forced != "auto":
        return forced
    try:
        import torch
    except Exception:  # noqa: BLE001
        return PACKED
    device = gate_w.device
    if device.type != "cuda" or not torch.cuda.is_available():
        return PACKED
    index = device.index if device.index is not None else torch.cuda.current_device()
    key = _key(index, gate_w.dtype, gate_w.shape[0], gate_w.shape[1])
    got = _STATE["picks"].get(key)
    if got is not None:
        return got
    card, skey = f"cuda:{index}", _skey(key)
    with _LOCK:
        got = _STATE["picks"].get(key)
        if got is not None:
            return got
        try:
            stored = _store().get(card, skey)
        except Exception:  # noqa: BLE001
            stored = None
        if isinstance(stored, dict) and stored.get("pick") in (PACKED, SPLIT):
            _STATE["picks"][key] = stored["pick"]
            _STATE["info"][f"{card}|{skey}"] = dict(stored, source = "stored")
            return stored["pick"]
        if not allow_race or _IN_REQUEST.get():
            return PACKED
        with torch.cuda.device(index):
            if _capturing(torch):
                return PACKED
            try:
                rec = _race(torch, gate_w, proj_w)
            except Exception as exc:  # noqa: BLE001 - a failed race keeps the packed GEMM, nothing stored
                rec = {"pick": PACKED, "error": f"{type(exc).__name__}: {str(exc)[:200]}"}
        _STATE["picks"][key] = rec["pick"]
        _STATE["info"][f"{card}|{skey}"] = rec
        if "error" not in rec:
            _STATE["races"] += 1
            if _store().put(card, skey, {"pick": rec["pick"], "ms": rec["ms"]}):
                _STATE["stored"] += 1
        _log(card, skey, rec)
        return rec["pick"]


def prime_at_load(transformer: Any) -> Any:
    """Race the first resident dense gate / value pair of a dense Qwen-Image-2.1 at load, so a compile deferred to a
    later request finds the verdict. None when there is nothing to race."""
    if type(transformer).__name__ != "QwenImage21Transformer2DModel":
        return None
    from .diffusion_qwenimage21_dense_fused import _FF_CLASS, _plain_dense, disabled

    if disabled():
        return None
    for module in transformer.modules():
        if type(module).__name__ != _FF_CLASS:
            continue
        gate, proj = getattr(module, "gate_layer", None), getattr(module, "proj", None)
        if not (_plain_dense(gate) and _plain_dense(proj)):
            continue
        if gate.weight.shape != proj.weight.shape or gate.weight.device.type != "cuda":
            continue
        return decide(gate.weight, proj.weight, allow_race = True)
    return None


def _log(card: str, skey: str, rec: dict) -> None:
    try:
        from loggers import get_logger
        log = get_logger(__name__)
    except Exception:  # noqa: BLE001
        import logging
        log = logging.getLogger(__name__)
    log.info(
        "diffusion.q21_dense_fused: gate + value GEMM race on %s %s: %s (ms %s%s)",
        card,
        skey,
        rec.get("pick"),
        rec.get("ms"),
        f", {rec['error']}" if rec.get("error") else "",
    )


def report() -> dict:
    with _LOCK:
        info = {k: dict(v) for k, v in _STATE["info"].items()}
    return {
        "keys": info,
        "races": int(_STATE["races"]),
        "stored": int(_STATE["stored"]),
        "mode": mode(),
    }


def reset() -> None:
    """Tests: forget every in-process pick and counter (the persisted store is untouched)."""
    with _LOCK:
        _STATE["picks"].clear()
        _STATE["info"].clear()
        _STATE["races"] = 0
        _STATE["stored"] = 0
        _STORE[0] = None
