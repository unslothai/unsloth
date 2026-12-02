# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Per-card race for the VAE upsample fold (``diffusion_vae_strips._fold_upsample``), run while Studio is idle.

The fold (nearest 2x + 3x3 conv as one ConvTranspose2d(k4, s2, p1)) is on for a fixed set of compute capabilities
(``diffusion_vae_strips._FOLD_CAPS``, measured 1.05-1.14x per decode there). Those cards keep it with no race and no
lookup. Any other NVIDIA card (B200, H100, RTX 3090, GB10) decodes with that rule (no fold) until a race says
otherwise:

- At load (``prepare_at_load``) the verdicts an earlier race stored for this card are read (a lookup, no GPU work)
  and applied; shapes with none are queued (``queue_after_load``) for an idle race.
- The idle race (one low-priority daemon thread) starts only after ``IDLE_S`` seconds with no generation, load,
  non-GET request or deferred CUTLASS work. It times one upsample shape per idle spell: the production fold arm
  against the production 2x arm on synthetic weights of the VAE's shapes at 1024 px, ABBA, median of each arm. Any
  request aborts the shape in flight (checked before every call), which re-runs in a later idle spell. Its verdict
  is stored for the NEXT load; the current one keeps its rule.

A shape folds only when the fold is within this card's decode floor: its error against an fp32 reference of the same
conv is at most ``_FLOOR_RMS`` x (RMS) and ``_FLOOR_MAX`` x (max abs) the 2x path's own error against that reference,
measured on the same card and operands (an exact match also passes), and only when it is ``_MARGIN`` faster.

Verdicts persist with the probe cache (``diffusion_probe_cache.Namespace``: card UUID, driver, torch / CUDA / Triton,
cuDNN, this file and both VAE kernel files). ``UNSLOTH_VAE_UPSAMPLE_FOLD_RACE=0`` keeps the capability list only (no
lookup, no race); ``UNSLOTH_VAE_UPSAMPLE_FOLD`` ``0`` / ``1`` still turns the fold off / on everywhere."""

from __future__ import annotations

import os
import statistics
import threading
import time
import types
from typing import Any, Optional

RACE_ENV = "UNSLOTH_VAE_UPSAMPLE_FOLD_RACE"
# Decode the race prices: the most common Studio resolution.
RACE_PIXELS = 1024
_MARGIN = 0.03
_ROUNDS, _REPS, _WARM = 4, 2, 2
# Floor: the fold's error vs fp32 may exceed the 2x path's own error vs fp32 by these factors (rounding of the summed
# taps; measured 1.0-1.3x RMS on B200 bf16).
_FLOOR_RMS = 1.5
_FLOOR_MAX = 2.0
# Rows / columns of the accuracy check (the fp32 reference of a full 1024 px map would cost GiBs).
_CHECK_SIDE = 64
# Free memory the race needs beyond its own tensors.
_FREE_SLACK = 1.5
_SOURCES = ("diffusion_vae_fold_race.py", "diffusion_vae_strips.py", "diffusion_vae_fused.py")

_LOCK = threading.Lock()
# (device index, dtype str, cin, cout) -> bool: the fold verdict this process applies
_VERDICTS: dict = {}
_STATE: dict = {"races": 0, "stored_hits": 0, "stored": 0, "skipped": 0, "errors": 0, "last": {}}
_STORE: list = [None]


def race_disabled() -> bool:
    return (os.environ.get(RACE_ENV) or "").strip().lower() in ("0", "false", "no", "off")


def _torch() -> Any:
    import torch
    return torch


def _cudnn_extra() -> dict:
    torch = _torch()
    try:
        cudnn = torch.backends.cudnn.version()
    except Exception:  # noqa: BLE001
        cudnn = None
    return {"cudnn": cudnn}


def _store() -> Any:
    if _STORE[0] is None:
        from .diffusion_probe_cache import Namespace
        _STORE[0] = Namespace("vae_upsample_fold", _SOURCES, extra = _cudnn_extra)
    return _STORE[0]


def _index(device: Any) -> int:
    torch = _torch()
    return int(device.index) if device.index is not None else int(torch.cuda.current_device())


def _vkey(device: Any, dtype: Any, cin: int, cout: int) -> tuple:
    return (_index(device), str(dtype), int(cin), int(cout))


def verdict(x: Any, conv: Any) -> Optional[bool]:
    """The raced fold verdict for ``conv`` on ``x``'s card, or None (not raced: the capability list decides)."""
    if not _VERDICTS or conv is None:
        return None
    try:
        w = conv.weight
        return _VERDICTS.get(_vkey(x.device, x.dtype, w.shape[1], w.shape[0]))
    except Exception:  # noqa: BLE001
        return None


def _family(vae: Any) -> Optional[str]:
    from . import diffusion_vae_fused as fused

    name = type(vae).__name__
    if name in fused._WAN_VAES:
        return "wan"
    if name in ("AutoencoderKL", "AutoencoderKLFlux2") or getattr(
        vae, "_unsloth_vae_fused_structural", False
    ):
        return "strips"
    return None


def upsample_convs(vae: Any) -> list:
    """[(conv, input side at a ``RACE_PIXELS`` decode)] in decode order: the 3x3 convs the fold can replace."""
    from . import diffusion_vae_fused as fused

    torch = _torch()
    fam = _family(vae)
    decoder = getattr(vae, "decoder", None)
    if fam is None or decoder is None:
        return []
    convs: list = []
    if fam == "wan":
        for m in decoder.modules():
            if fused._wan_resample_ok(m):
                convs.append(m.resample[1])
    else:
        for block in getattr(decoder, "up_blocks", None) or ():
            for up in getattr(block, "upsamplers", None) or ():
                conv = getattr(up, "conv", None)
                if isinstance(conv, torch.nn.Conv2d) and not getattr(
                    up, "use_conv_transpose", False
                ):
                    convs.append(conv)
    if not convs:
        return []
    cfg = getattr(vae, "config", None)
    patch = 1
    try:
        patch = int(
            (cfg.get("patch_size") if hasattr(cfg, "get") else getattr(cfg, "patch_size", None))
            or 1
        )
    except Exception:  # noqa: BLE001
        patch = 1
    out_side = RACE_PIXELS // max(1, patch)
    n = len(convs)
    sides = [out_side >> (n - i) for i in range(n)]
    return [(c, s) for c, s in zip(convs, sides) if s >= 8]


def _strips_by_default(vae: Any, device: Any) -> bool:
    from . import diffusion_vae_strips as strips
    if type(vae).__name__ in strips.STRIP_VAES:
        return bool(strips.always_on(device))
    return bool(strips.kl_always_on(device))


def _today(device: Any) -> bool:
    from . import diffusion_vae_strips as strips
    torch = _torch()
    return tuple(torch.cuda.get_device_capability(device)) in strips._FOLD_CAPS


def _device_conv(conv: Any, device: Any, dtype: Any) -> Any:
    """``conv`` itself when it already lives on ``device`` in ``dtype``, else a plain copy there (offloaded VAEs)."""
    torch = _torch()
    w = conv.weight
    if w.device == device and w.dtype == dtype:
        return conv
    c = torch.nn.Conv2d(
        conv.in_channels, conv.out_channels, 3, padding = 1, bias = conv.bias is not None,
        device = "meta",
    )  # fmt: skip
    c.weight = torch.nn.Parameter(
        w.detach().to(device = device, dtype = dtype).contiguous(memory_format = torch.channels_last),
        requires_grad = False,
    )
    if conv.bias is not None:
        c.bias = torch.nn.Parameter(
            conv.bias.detach().to(device = device, dtype = dtype), requires_grad = False
        )
    return c


class RaceAborted(Exception):
    """A request arrived: the shape in flight is dropped and re-raced in a later idle spell."""


def _arms(
    fam: str,
    conv: Any,
    abort: Any = None,
) -> tuple:
    """(two_x, fold): each maps a channels-last (1, C, H, W) input to the (1, C', 2H, 2W) output a decode writes,
    through the production code with the fold forced off / on for this thread. ``abort()`` is checked before every
    call (RaceAborted)."""
    from . import diffusion_vae_fused as fused
    from . import diffusion_vae_strips as strips

    up = types.SimpleNamespace(conv = conv)

    def run(x: Any, fold: bool) -> Any:
        if abort is not None and abort():
            raise RaceAborted
        prev = getattr(strips._LOCAL, "fold_race", None)
        strips._LOCAL.fold_race = fold
        try:
            if fam == "wan":
                out, _ = fused._wan_upsample_conv(conv, x.unsqueeze(2))
                return out
            return strips._upsample(up, x)[0]
        finally:
            strips._LOCAL.fold_race = prev

    return (lambda x: run(x, False)), (lambda x: run(x, True))


def _input(cin: int, side: int, device: Any, dtype: Any, seed: int) -> Any:
    torch = _torch()
    g = torch.Generator(device = device).manual_seed(seed)
    x = torch.randn((1, cin, side, side), generator = g, device = device, dtype = torch.float32)
    return x.to(dtype).contiguous(memory_format = torch.channels_last)


def _errors(torch: Any, y: Any, ref: Any) -> tuple:
    d = (y.double() - ref).abs()
    return float(d.pow(2).mean().sqrt()), float(d.max())


def _accuracy(conv: Any, two_x: Any, fold: Any, device: Any, dtype: Any, side: int) -> dict:
    """Errors of both arms against the fp32 reference of the same conv on the same operands."""
    torch = _torch()
    F = torch.nn.functional
    s = min(side, _CHECK_SIDE)
    x = _input(conv.in_channels, s, device, dtype, 7)
    from .diffusion_speed import cudnn_benchmark_scope

    # No autotune for these one-off shapes (15 s of a cold B200 race). The flag is process-wide: go through Studio's
    # scope so a render starting meanwhile keeps its value. fp64 ref: TF32 can't touch it, no global toggle needed.
    with cudnn_benchmark_scope(False):
        ref = F.conv2d(
            F.interpolate(x.double(), scale_factor = 2, mode = "nearest"),
            conv.weight.double(),
            None if conv.bias is None else conv.bias.double(),
            padding = 1,
        )
        y2, yf = two_x(x), fold(x)
    if tuple(yf.shape) != tuple(ref.shape) or tuple(y2.shape) != tuple(ref.shape):
        raise RuntimeError(f"shape {tuple(yf.shape)} / {tuple(y2.shape)} vs {tuple(ref.shape)}")
    exact = bool(torch.equal(y2, yf))
    rms2, max2 = _errors(torch, y2, ref)
    rmsf, maxf = _errors(torch, yf, ref)
    finite = bool(torch.isfinite(yf).all())
    floor_ok = finite and (
        exact or (rmsf <= _FLOOR_RMS * rms2 + 1e-12 and maxf <= _FLOOR_MAX * max2 + 1e-12)
    )
    return {
        "exact": exact,
        "within_floor": bool(floor_ok),
        "rms": {"2x": rms2, "fold": rmsf},
        "max": {"2x": max2, "fold": maxf},
    }


def _time_ms(torch: Any, fns: dict, x: Any) -> dict:
    """Median ms per arm, ABBA rounds on the current stream (no device-wide sync)."""
    stream = torch.cuda.current_stream()
    for _ in range(_WARM):
        for f in fns.values():
            f(x)
    stream.synchronize()
    names = list(fns)
    got: dict = {nm: [] for nm in names}
    for r in range(_ROUNDS):
        for nm in names if r % 2 == 0 else names[::-1]:
            e0 = torch.cuda.Event(enable_timing = True)
            e1 = torch.cuda.Event(enable_timing = True)
            e0.record(stream)
            for _ in range(_REPS):
                fns[nm](x)
            e1.record(stream)
            e1.synchronize()
            got[nm].append(e0.elapsed_time(e1) / _REPS)
    return {nm: statistics.median(v) for nm, v in got.items()}


def _need_bytes(cin: int, cout: int, side: int, dtype: Any) -> int:
    torch = _torch()
    el = torch.empty((), dtype = dtype).element_size()
    # input + the 2x map (strip or whole) + output, plus cuDNN workspace headroom
    return int(
        (cin * side * side + cin * 4 * side * side + 2 * cout * 4 * side * side) * el * _FREE_SLACK
    )


def decide(today: bool, acc: dict, ms: dict) -> bool:
    """Fold verdict from one race: within the floor, then the margin in today's favour."""
    if not acc.get("within_floor"):
        return False
    two_x, fold = float(ms["2x"]), float(ms["fold"])
    if today:
        return not fold > two_x * (1.0 + _MARGIN)
    return fold < two_x * (1.0 - _MARGIN)


def _skey(fam: str, dtype: Any, cin: int, cout: int, side: int) -> str:
    return f"{fam}|{str(dtype).replace('torch.', '')}|{cin}x{cout}|{side}"


def _synthetic_conv(cin: int, cout: int, bias: bool, device: Any, dtype: Any) -> Any:
    """A conv of the VAE's shape with default-scale weights: the race holds no part of the loaded model. A local
    generator, never ``torch.manual_seed`` (this runs on a background thread)."""
    torch = _torch()
    c = torch.nn.Conv2d(cin, cout, 3, padding = 1, bias = bias, device = "meta")
    g = torch.Generator(device = device).manual_seed(0)
    bound = 1.0 / (cin * 9) ** 0.5  # nn.Conv2d's default init range

    def param(*shape: int) -> Any:
        t = torch.empty(shape, device = device, dtype = torch.float32).uniform_(
            -bound, bound, generator = g
        )
        return torch.nn.Parameter(t.to(dtype), requires_grad = False)

    c.weight = param(cout, cin, 3, 3)
    c.weight.data = c.weight.data.contiguous(memory_format = torch.channels_last)
    if bias:
        c.bias = param(cout)
    return c


def _race_one(
    fam: str,
    conv: Any,
    side: int,
    device: Any,
    dtype: Any,
    today: bool = False,
    abort: Any = None,
) -> dict:
    torch = _torch()
    from . import diffusion_vae_strips as strips

    c = _device_conv(conv, device, dtype)
    if not strips._fold_ok(c, _input(c.in_channels, 8, device, dtype, 0)) or not strips.fold_finite(
        c
    ):
        return {"fold": False, "reason": "not foldable here", "today": today}
    free, _ = torch.cuda.mem_get_info(device)
    need = _need_bytes(c.in_channels, c.out_channels, side, dtype)
    if free < need:
        return {"skip": f"free {free >> 20} MiB < {need >> 20} MiB"}
    two_x, fold = _arms(fam, c, abort)
    acc = _accuracy(c, two_x, fold, device, dtype, side)
    rec: dict = {"today": today, **acc}
    if not acc["within_floor"]:
        rec["fold"] = False
        return rec
    x = _input(c.in_channels, side, device, dtype, 11)
    ms = _time_ms(torch, {"2x": two_x, "fold": fold}, x)
    del x
    rec["ms"] = {k: round(v, 4) for k, v in ms.items()}
    rec["fold"] = decide(today, acc, ms)
    return rec


def _race_device(vae: Any, pipe: Any) -> Any:
    torch = _torch()
    try:
        w = next(p for p in vae.decoder.parameters() if p.is_floating_point())
    except Exception:  # noqa: BLE001
        return None, None
    if w.device.type == "cuda":
        return w.device, w.dtype
    dev = getattr(pipe, "_execution_device", None) if pipe is not None else None
    try:
        dev = torch.device(dev) if dev is not None else None
    except Exception:  # noqa: BLE001
        dev = None
    if dev is None or dev.type != "cuda" or w.device.type == "meta":
        return None, None
    return dev, w.dtype


def prepare_at_load(
    pipe_or_vae: Any,
    logger: Any = None,
    start: bool = True,
) -> dict:
    """Load path, lookup only: a card on the capability list returns at once; any other card applies the verdicts an
    earlier idle race stored and queues the shapes without one for the next idle spell. Never races, never raises."""
    vae = getattr(pipe_or_vae, "vae", None) or pipe_or_vae
    pipe = pipe_or_vae if vae is not pipe_or_vae else None
    out: dict = {"shapes": {}}
    try:
        plan = _plan(vae, pipe, out)
        if plan is None:
            return out
        fam, device, dtype, card, shapes = plan
        missing = []
        for skey, (cin, cout, side, bias) in shapes.items():
            try:
                stored = _store().get(card, skey)
            except Exception:  # noqa: BLE001
                stored = None
            if isinstance(stored, dict) and isinstance(stored.get("fold"), bool):
                _STATE["stored_hits"] += 1
                _VERDICTS[_vkey(device, dtype, cin, cout)] = bool(stored["fold"])
                out["shapes"][skey] = dict(stored, source = "stored")
            else:
                missing.append((skey, cin, cout, side, bias))
                out["shapes"][skey] = {"source": "queued for an idle race"}
        if missing:
            out["queued"] = (
                queue_after_load(fam, device, dtype, card, missing, logger, start = start) is not None
            )
        _STATE["last"] = out
        _log(logger, out)
    except Exception as exc:  # noqa: BLE001 - no verdict keeps the capability list, never a failed load
        _STATE["errors"] += 1
        out["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    return out


def _plan(vae: Any, pipe: Any, out: dict) -> Optional[tuple]:
    """(family, device, dtype, card, {store key: (cin, cout, side, bias)}) for an unlisted NVIDIA card, else None
    with ``out["skip"]`` saying why."""
    from . import diffusion_vae_strips as strips

    torch = _torch()
    if race_disabled():
        out["skip"] = "race disabled"
        return None
    if strips._fold_mode() != "auto":
        out["skip"] = f"fold forced {strips._fold_mode()}"
        return None
    if vae is None or not torch.cuda.is_available():
        out["skip"] = "no CUDA VAE"
        return None
    from .rocm_bf16 import is_rocm_torch

    if is_rocm_torch(torch):
        out["skip"] = "ROCm keeps its arch list"
        return None
    fam = _family(vae)
    if fam is None or not getattr(vae, "_unsloth_vae_fused_installed", 0):
        out["skip"] = "VAE not fused"
        return None
    device, dtype = _race_device(vae, pipe)
    if device is None:
        out["skip"] = "VAE not on a CUDA card"
        return None
    if _today(device):
        out["skip"] = "card on the capability list: folds, no race"
        return None
    if fam == "strips" and not _strips_by_default(vae, device):
        # this card decodes the KL family fused, not in strips, so the fold would not run: nothing to decide
        out["skip"] = "no strip decode by default on this card"
        return None
    shapes: dict = {}
    for conv, side in upsample_convs(vae):
        cin, cout = int(conv.in_channels), int(conv.out_channels)
        shapes.setdefault(
            _skey(fam, dtype, cin, cout, side), (cin, cout, side, conv.bias is not None)
        )
    return fam, device, dtype, f"cuda:{_index(device)}", shapes


# Seconds of quiet before a shape is raced (as the idle precision race): a back-to-back client never waits on it.
IDLE_S = 10.0
_POLL_S = 0.25
_JOB: list = [None]


class _IdleJob:
    def __init__(self, fam, device, dtype, card, shapes, logger) -> None:
        self.fam = fam
        self.device = device
        self.dtype = dtype
        self.card = card
        self.left = list(shapes)  # [(skey, cin, cout, side, bias)]
        self.logger = logger
        self.cancelled = False
        self.aborts = 0
        self.done: dict = {}
        self.thread: Optional[threading.Thread] = None


def studio_busy() -> bool:
    """A generation or load runs or waits, a non-GET request is in flight, or the deferred CUTLASS race has work."""
    try:
        from . import diffusion_gc_settle as settle
        if settle._busy():
            return True
        with settle._LOCK:
            if settle._WORK[0] > 0:
                return True
    except Exception:  # noqa: BLE001
        pass
    try:
        from . import diffusion_int8_cutlass_defer as defer
        with defer._COND:
            if defer._STATE["active"] or defer._STATE["running"] or defer._JOBS:
                return True
    except Exception:  # noqa: BLE001
        pass
    return False


def _last_request() -> float:
    try:
        from . import diffusion_gc_settle as settle
        with settle._LOCK:
            return float(settle._WORK[1] or 0.0)
    except Exception:  # noqa: BLE001
        return 0.0


def _wait_idle(job: _IdleJob) -> bool:
    """Blocks until Studio has been quiet for ``IDLE_S``; False once the job is cancelled."""
    quiet_since: Optional[float] = None
    while not job.cancelled:
        now = time.monotonic()
        if studio_busy():
            quiet_since = None
        elif quiet_since is None:
            quiet_since = now
        elif now - max(quiet_since, _last_request()) >= IDLE_S:
            return True
        time.sleep(_POLL_S)
    return False


def _lower_thread_priority() -> None:
    try:
        os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 10)
    except Exception:  # noqa: BLE001
        pass


def run_idle_job(job: _IdleJob) -> None:
    """One shape per idle spell; a request aborts the shape in flight, which re-runs in the next idle spell. Each
    finished verdict is stored for the next load; this process keeps its rule."""
    from . import diffusion_vae_strips as strips

    _lower_thread_priority()
    torch = _torch()
    abort = lambda: job.cancelled or studio_busy()  # noqa: E731
    try:
        while job.left and not job.cancelled:
            if not _wait_idle(job):
                return
            skey, cin, cout, side, bias = job.left[0]
            try:
                with torch.no_grad(), torch.cuda.device(job.device):
                    strips._LOCAL.strip = strips.strip_elems(job.device)
                    conv = _synthetic_conv(cin, cout, bias, job.device, job.dtype)
                    rec = _race_one(job.fam, conv, side, job.device, job.dtype, False, abort)
                    del conv
            except RaceAborted:
                job.aborts += 1
                continue
            except Exception as exc:  # noqa: BLE001 - an OOM or a failing arm: no verdict, nothing stored
                _STATE["errors"] += 1
                rec = {"error": f"{type(exc).__name__}: {str(exc)[:160]}"}
            finally:
                try:
                    torch.cuda.empty_cache()
                except Exception:  # noqa: BLE001
                    pass
            job.left.pop(0)
            if job.cancelled:
                return
            if "fold" in rec:
                _STATE["races"] += 1
                if _store().put(job.card, skey, rec):
                    _STATE["stored"] += 1
            else:
                _STATE["skipped"] += 1
            job.done[skey] = rec
        if job.done:
            _log(job.logger, {"shapes": job.done, "aborts": job.aborts, "idle": True})
    except Exception as exc:  # noqa: BLE001
        _STATE["errors"] += 1
        job.done["error"] = repr(exc)[:200]


def queue_after_load(
    fam,
    device,
    dtype,
    card,
    shapes,
    logger = None,
    start: bool = True,
) -> Optional[_IdleJob]:
    """Replace any queued idle race with one for these shapes. Never raises."""
    try:
        job = _IdleJob(fam, device, dtype, card, shapes, logger)
        cancel_idle()
        with _LOCK:
            _JOB[0] = job
        if start:
            job.thread = threading.Thread(
                target = run_idle_job, args = (job,), name = "unsloth-vae-fold-race", daemon = True
            )
            job.thread.start()
        return job
    except Exception:  # noqa: BLE001
        return None


def cancel_idle(timeout: float = 0.0) -> None:
    """Stop the idle race (unload / a new load); the shape in flight sees the flag before its next call."""
    with _LOCK:
        job, _JOB[0] = _JOB[0], None
    if job is None:
        return
    job.cancelled = True
    thread = job.thread
    if timeout > 0 and thread is not None and thread is not threading.current_thread():
        thread.join(timeout)


def _log(logger: Any, out: dict) -> None:
    if logger is None:
        return
    parts = []
    for k, r in out.get("shapes", {}).items():
        if "fold" in r:
            ms = r.get("ms") or {}
            parts.append(
                f"{k}: {'fold' if r['fold'] else '2x'} ({r.get('source', 'raced')}, ms {ms})"
            )
        else:
            parts.append(f"{k}: none ({r.get('skip') or r.get('error') or r.get('source')})")
    try:
        if out.get("idle"):
            logger.info(
                "diffusion.vae_fold_race: measured while idle (%d abort(s)), applies from the next load: %s",
                out.get("aborts", 0),
                "; ".join(parts),
            )
        else:
            logger.info("diffusion.vae_fold_race: %s", "; ".join(parts))
    except Exception:  # noqa: BLE001
        pass


def report() -> dict:
    job = _JOB[0]
    return {
        "verdicts": {"|".join(map(str, k)): v for k, v in _VERDICTS.items()},
        **{k: v for k, v in _STATE.items() if k != "last"},
        "last": _STATE.get("last"),
        "idle_job": None
        if job is None
        else {"left": [s[0] for s in job.left], "done": dict(job.done), "aborts": job.aborts},
        "mode": "off" if race_disabled() else "auto",
    }


def reset() -> None:
    """Tests / unload: forget the in-process verdicts and the idle job (the persisted store is untouched)."""
    cancel_idle()
    with _LOCK:
        _VERDICTS.clear()
        _STATE.update(races = 0, stored_hits = 0, stored = 0, skipped = 0, errors = 0, last = {})
        _STORE[0] = None
