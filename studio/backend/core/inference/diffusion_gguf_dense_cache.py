# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Keep each GGUF linear's dequantised weight after its first forward on Apple MPS, so later steps and images skip
the per-step dequant. The kept tensor is the one the layer's own forward handed to ``F.linear`` (captured, not
recomputed), so every later output is bit-identical.

Memory: on MPS the llama.cpp-exact dequant computes each weight in fp32 (2x the kept bf16) beside uint8 code
temporaries, and the fill interleaves one long-lived weight per layer with that short-lived scratch, so the MPS
caching allocator pooled about one more kept-size of freed scratch (M5 Max: footprint +2x kept on torch 2.10,
+1.2-1.35x on 2.14.1). Each kept layer therefore hands the pool back with ``torch.mps.empty_cache()``, and the guard
prices a fill at the measured footprint per kept byte (``footprint_multiplier``) against available memory, keeping
max(8 GiB, 25% of RAM) free. Auto turns the cache off with a status reason when the whole priced fill does not fit.
UNSLOTH_DIFFUSION_GGUF_DENSE_CACHE: auto (MPS only) / 0 / 1 (any device, fills layer by layer while it fits);
UNSLOTH_DIFFUSION_GGUF_DENSE_CACHE_GB caps the kept bytes; ..._FOOTPRINT overrides the multiplier;
..._TRIM=0 keeps the pool (no empty_cache).

Video DiTs fill partially (``install(partial = True)``): layer by layer down to the same reserve. That memory is given
back when it is needed elsewhere: before a decode short of room, on a decode out-of-memory, before another model loads
beside this one, when free memory falls under half the reserve, and on unload."""

from __future__ import annotations

import os
import threading
import time
import types
import weakref
from typing import Any, Callable, Optional
from .diffusion_compiling import is_compiling as _thread_compiling

ENV = "UNSLOTH_DIFFUSION_GGUF_DENSE_CACHE"
CAP_ENV = "UNSLOTH_DIFFUSION_GGUF_DENSE_CACHE_GB"
FOOTPRINT_ENV = "UNSLOTH_DIFFUSION_GGUF_DENSE_CACHE_FOOTPRINT"
TRIM_ENV = "UNSLOTH_DIFFUSION_GGUF_DENSE_CACHE_TRIM"
MODE_OFF, MODE_ON, MODE_AUTO = "off", "on", "auto"
_GIB = 1024**3
# Unified memory left free after a fill: decode, activations and other apps live there.
_RESERVE_MIN_BYTES = 8 * _GIB
_RESERVE_FRACTION = 0.25
_ENTRY = "_unsloth_gguf_dense"
_STATE_ATTR = "_unsloth_gguf_dense_state"
_FORWARD_ATTR = "forward_native"
# Process footprint added per kept byte on MPS, worst measured arm (M5 Max, task 0042, before the pool trim):
# torch 2.10 klein +18.3 GB / 7.36 GB kept = 2.49, Z-Image 2.18; torch 2.14.1 klein 1.36, Z-Image 1.22.
_MPS_FOOTPRINT = ((2, 14), 1.4)
_MPS_FOOTPRINT_OLD = 2.5
_WATERMARK_ENV = "PYTORCH_MPS_HIGH_WATERMARK_RATIO"

# A partial (video) fill is given back for the rest of the load once free memory falls under this share of its reserve.
_GUARD_FRACTION = 0.5
_GUARD_INTERVAL_S = 1.0
# Free memory a decode of a 1280x704x121 clip starts with, else the kept weights go first. The whole LTX-2.5 process,
# weights included, peaked at 36.1 GiB on an M5 Max without the cache.
_DECODE_ROOM_BYTES = 24 * _GIB
_DECODE_ROOM_VOXELS = 1280 * 704 * 121

# Models whose fill is partial: their kept weights are handed back when a decode or another model needs the memory.
_GUARDED: weakref.WeakSet = weakref.WeakSet()
_GUARDED_LOCK = threading.Lock()

COUNTS = {"installs": 0, "layers": 0, "cached": 0, "hits": 0, "declined": 0, "bytes": 0, "trims": 0}
STATUS: dict = {}


def mode() -> str:
    raw = (os.environ.get(ENV) or "").strip().lower()
    if raw in ("0", "off", "false", "no"):
        return MODE_OFF
    if raw in ("1", "on", "true", "yes", "force"):
        return MODE_ON
    return MODE_AUTO


def _cap_bytes() -> Optional[int]:
    raw = (os.environ.get(CAP_ENV) or "").strip()
    if not raw:
        return None
    try:
        return max(0, int(float(raw) * _GIB))
    except ValueError:
        return None


def footprint_multiplier(device: Any = "mps", torch_version: Optional[str] = None) -> float:
    """Footprint per kept byte: measured on MPS per torch version, 1.0 elsewhere; the env overrides."""
    raw = (os.environ.get(FOOTPRINT_ENV) or "").strip()
    if raw:
        try:
            return max(1.0, float(raw))
        except ValueError:
            pass
    if str(getattr(device, "type", device) or "").split(":", 1)[0] != "mps":
        return 1.0
    if torch_version is None:
        import torch
        torch_version = torch.__version__
    import re

    parts = re.match(r"\s*(\d+)\.(\d+)", str(torch_version))
    if parts is None:
        return _MPS_FOOTPRINT_OLD
    version = (int(parts.group(1)), int(parts.group(2)))
    return _MPS_FOOTPRINT[1] if version >= _MPS_FOOTPRINT[0] else _MPS_FOOTPRINT_OLD


def trim_enabled() -> bool:
    return (os.environ.get(TRIM_ENV) or "").strip().lower() not in ("0", "off", "false", "no")


def mps_budget_bytes(recommended: int, ratio: Optional[str] = None) -> int:
    """The MPS allocator's limit: the recommended working set, lowered by a high-watermark ratio below 1
    (``set_per_process_memory_fraction`` / the env); 0 means no limit, above 1 the working set binds first."""
    raw = os.environ.get(_WATERMARK_ENV) if ratio is None else ratio
    try:
        r = float(raw) if raw not in (None, "") else None
    except ValueError:
        r = None
    if r is None or r <= 0 or r >= 1:
        return int(recommended)
    return int(recommended * r)


def _total_ram_bytes() -> int:
    try:
        import psutil
        return int(psutil.virtual_memory().total)
    except Exception:  # noqa: BLE001
        return 0


def _device_kind(device: Any) -> str:
    return str(getattr(device, "type", device) or "").split(":", 1)[0]


def device_memory(device: Any) -> Optional[tuple[int, int]]:
    """(free, total) of a discrete CUDA / ROCm / XPU device; None for MPS / CPU or when unreadable."""
    kind = _device_kind(device)
    if kind not in ("cuda", "xpu"):
        return None
    try:
        import torch

        backend = getattr(torch, kind, None)
        if backend is None or not backend.is_available():
            return None
        free, total = backend.mem_get_info(device)
        return int(free), int(total)
    except Exception:  # noqa: BLE001
        return None


def free_bytes(device: Any = None, *, shared: bool = True) -> Optional[int]:
    """Memory a fill may still use: a discrete device's own free memory, else available RAM capped by Metal and
    chat-worker headroom. None when unreadable (nothing is kept). ``shared = False`` skips the chat-worker reading,
    which starts subprocesses."""
    if _device_kind(device) in ("cuda", "xpu"):
        reading = device_memory(device)
        return None if reading is None else reading[0]
    readings = []
    try:
        import psutil
        readings.append(int(psutil.virtual_memory().available))
    except Exception:  # noqa: BLE001
        pass
    try:
        import torch
        mps = getattr(torch, "mps", None)
        if mps is not None and torch.backends.mps.is_available():
            budget = mps_budget_bytes(int(mps.recommended_max_memory()))
            if budget > 0:
                readings.append(budget - int(mps.driver_allocated_memory()))
    except Exception:  # noqa: BLE001
        pass
    if shared:
        beside_chat = _chat_headroom_bytes()
        if beside_chat is not None:
            readings.append(beside_chat)
    return min(readings) if readings else None


def _chat_headroom_bytes() -> Optional[int]:
    """Metal memory left beside chat models kept loaded; None when none may be. Starts two subprocesses."""
    try:
        from core.inference.gpu_residency import shared_metal_headroom_bytes
        shared = shared_metal_headroom_bytes()
        return None if shared is None else int(shared)
    except Exception:  # noqa: BLE001
        return None


class _FillReader:
    """``free_bytes`` for a fill, which asks before every layer. The reading beside chat models costs about 50 ms (a
    minute over LTX-2.5's 1344 layers), so it is taken once a second and lowered in between by what free memory lost."""

    def __init__(self, device: Any) -> None:
        self.device = device
        self.shared: Optional[int] = None
        self.free_then = 0
        self.next_read = 0.0

    def __call__(self) -> Optional[int]:
        free = free_bytes(self.device, shared = False)
        if free is None or _device_kind(self.device) in ("cuda", "xpu"):
            return free
        now = time.monotonic()
        if now >= self.next_read:
            self.shared, self.free_then = _chat_headroom_bytes(), free
            self.next_read = time.monotonic() + _GUARD_INTERVAL_S
        if self.shared is None:
            return free
        return min(free, self.shared - max(0, self.free_then - free))


def reserve_bytes(total: Optional[int] = None) -> int:
    total = _total_ram_bytes() if total is None else int(total)
    return max(_RESERVE_MIN_BYTES, int(total * _RESERVE_FRACTION))


def plan_fill(
    dense_bytes: int,
    *,
    available: Optional[int],
    total: Optional[int] = None,
    multiplier: float = 1.0,
    cap: Optional[int] = None,
    reserve: Optional[int] = None,
) -> dict:
    """Whether keeping every weight (``dense_bytes``) fits: ``available - dense_bytes * multiplier`` must stay at or
    above the reserve (max(8 GiB, 25% of ``total`` RAM)). Pure, so a smaller Mac can be emulated."""
    reserve = reserve_bytes(total) if reserve is None else int(reserve)
    want = dense_bytes if cap is None else min(dense_bytes, cap)
    priced = int(want * multiplier)
    plan = {
        "dense_bytes": int(dense_bytes),
        "priced_bytes": priced,
        "multiplier": multiplier,
        "available_bytes": available,
        "reserve_bytes": reserve,
        "total_bytes": total,
    }
    if available is None:
        return dict(plan, on = False, reason = "auto: available memory unreadable")
    left = available - priced
    plan["left_bytes"] = left
    if left < reserve:
        return dict(
            plan,
            on = False,
            reason = (
                f"auto: priced footprint {priced / _GIB:.1f} GiB ({want / _GIB:.1f} GiB kept x {multiplier:g}) would "
                f"leave {left / _GIB:.1f} GiB of {available / _GIB:.1f} GiB available, under the {reserve / _GIB:.1f} GiB "
                "reserve"
            ),
        )
    return dict(plan, on = True, reason = None)


class _State:
    """Shared by one transformer's layers: the byte count kept and the gate a fill must pass."""

    def __init__(
        self,
        *,
        cap: Optional[int],
        free: Callable[[], Optional[int]],
        reserve: int,
        multiplier: float = 1.0,
        dense_bytes: Optional[int] = None,
        target_bytes: Optional[int] = None,
        auto: bool = False,
        total: Optional[int] = None,
        logger: Any = None,
        guard: Optional[Callable[[], Optional[int]]] = None,
    ) -> None:
        self.guard = guard
        self.next_guard = 0.0
        self.cap = cap
        self.free = free
        self.reserve = reserve
        self.multiplier = multiplier
        # set in auto: the whole priced fill must fit at the first forward, else nothing is kept
        self.dense_bytes = dense_bytes
        self.target_bytes = dense_bytes if target_bytes is None else target_bytes
        self.auto = auto
        self.total = total
        self.logger = logger
        self.kept = 0
        self.full = False
        self.refused = (
            False  # the auto plan said off: nothing is kept on this load, invalidate() included
        )
        self.lock = threading.Lock()

    def _plan_once(self) -> bool:
        if self.dense_bytes is None:
            return True
        plan = plan_fill(
            self.dense_bytes,
            available = self.free(),
            total = self.total,
            multiplier = self.multiplier,
            cap = self.cap,
            reserve = self.reserve,
        )
        self.dense_bytes = None
        STATUS.update(plan, state = "on" if plan["on"] else "off")
        if self.logger is not None:
            if plan["on"]:
                self.logger.info(
                    "diffusion.gguf_dense_cache: filling (priced %.1f GiB of %.1f GiB available)",
                    plan["priced_bytes"] / _GIB,
                    (plan["available_bytes"] or 0) / _GIB,
                )
            else:
                self.logger.info("diffusion.gguf_dense_cache: off (%s)", plan["reason"])
        return plan["on"]

    def admit(self, nbytes: int) -> bool:
        with self.lock:
            if self.full:
                return False
            if not self._plan_once():
                self.full = self.refused = True
                return False
            if self.cap is not None and self.kept + nbytes > self.cap:
                return self._stop("byte cap")
            free = self.free()
            if free is None or free - int(nbytes * self.multiplier) < self.reserve:
                return self._stop("reserve")
            self.kept += nbytes
            if STATUS.get("state") == "pending":
                STATUS["state"] = "on"
            return True

    def tight(self) -> bool:
        """Whether free memory fell under half the reserve since the fill (partial fills only)."""
        if self.guard is None or not self.kept:
            return False
        free = self.guard()
        return free is not None and free < int(self.reserve * _GUARD_FRACTION)

    def guard_due(self) -> bool:
        if self.guard is None:
            return False
        now = time.monotonic()
        if now < self.next_guard:
            return False
        self.next_guard = now + _GUARD_INTERVAL_S
        return True

    def _stop(self, why: str) -> bool:
        self.full = True
        if self.kept:
            STATUS.update(
                state = "partial",
                reason = f"fill stopped at the {why} after {self.kept / _GIB:.2f} GiB",
            )
        else:
            STATUS.update(state = "off", reason = f"fill stopped at the {why} before any layer")
        return False


def _release_pool(device: Any) -> None:
    """Hands the fill's freed dequant scratch back to Metal, so the next layer's weight and scratch reuse it instead
    of the pool growing by about one kept-size (MPS only; one sync per kept layer, first forward only)."""
    if getattr(device, "type", None) != "mps" or not trim_enabled():
        return
    import torch

    torch.mps.empty_cache()
    COUNTS["trims"] += 1


def _storage_bytes(t: Any) -> int:
    try:
        return int(t.untyped_storage().nbytes())
    except Exception:  # noqa: BLE001
        return int(t.numel() * t.element_size())


def _capture_linear(call: Callable[[], Any]) -> tuple[Any, list]:
    """Runs ``call`` and records the arguments of every ``F.linear`` it makes (thread-local mode)."""
    import torch
    from torch.overrides import TorchFunctionMode

    seen: list = []
    linear = torch.nn.functional.linear

    class _Capture(TorchFunctionMode):
        def __torch_function__(
            self,
            func,
            types,
            args = (),
            kwargs = None,
        ):
            kwargs = kwargs or {}
            if func is linear or func is torch._C._nn.linear:
                seen.append((args, kwargs))
            return func(*args, **kwargs)

    with _Capture():
        out = call()
    # The mode's class is a reference cycle that holds ``seen``: left filled, a released weight stays until a collection.
    captured = seen[:]
    seen.clear()
    return out, captured


_TABLE: dict = {}


def _dequant_table() -> Any:
    table = _TABLE.get("t")
    if table is None:
        try:
            from diffusers.quantizers.gguf import utils as gguf_utils
            table = getattr(gguf_utils, "dequantize_functions", None)
        except Exception:  # noqa: BLE001
            table = None
        _TABLE["t"] = table if isinstance(table, dict) else {}
        table = _TABLE["t"]
    return table


def _version(t: Any) -> Optional[int]:
    """The autograd version, or None for an inference tensor (it has no version counter and raises on read)."""
    if t is None:
        return None
    try:
        return int(t._version)
    except Exception:  # noqa: BLE001
        return None


def _data_ptr(t: Any) -> Optional[int]:
    if t is None:
        return None
    try:
        return int(t.data_ptr())
    except Exception:  # noqa: BLE001
        return None


def _key(module: Any) -> tuple:
    """Weight / bias objects, storages, versions, dtype, forward and dequant fn. In-place writes the version cannot see
    (``.data.copy_``, inference tensors) are not detected: such paths must call ``invalidate``."""
    weight, bias = module.weight, module.bias
    return (
        type(module).__dict__.get(_FORWARD_ATTR),
        _dequant_table().get(getattr(weight, "quant_type", None)),
        id(weight),
        _data_ptr(weight),
        _version(weight),
        id(bias) if bias is not None else None,
        _data_ptr(bias),
        _version(bias),
        module.compute_dtype,
    )


def invalidate(model: Any) -> int:
    """Drops every kept weight; returns the count. Required after any in-place GGUF weight rewrite (``.data.copy_``,
    LoRA bake, inference-tensor write): the key cannot see those."""
    dropped = 0
    for module in getattr(model, "modules", lambda: ())():
        d = getattr(module, "__dict__", {})
        entry = d.pop(_ENTRY, None)
        if entry is None:
            continue
        dropped += 1
        state = d.get(_STATE_ATTR)
        if state is not None:
            with state.lock:
                state.kept = max(0, state.kept - _storage_bytes(entry[1]))
                # a fill stopped at its cap or reserve admits again; a load the plan refused stays off
                state.full = state.refused
    return dropped


def release_kept(reason: str, *, refill: bool = True) -> int:
    """Hands every partial fill's kept weights back; returns the bytes freed. Output is unchanged: a layer without a
    kept weight dequantises again. ``refill = False`` keeps the cache off until the model is reloaded."""
    with _GUARDED_LOCK:
        models = list(_GUARDED)
    freed = 0
    for model in models:
        state = _installed_state(model)
        if state is None:
            continue
        if not refill:
            with state.lock:
                state.full = state.refused = True
        nbytes = kept_bytes(model)
        if not nbytes:
            continue
        invalidate(model)
        freed += nbytes
        STATUS.update(state = "pending" if refill else "off", reason = f"released: {reason}")
        if state.logger is not None:
            state.logger.info(
                "diffusion.gguf_dense_cache: released %.1f GiB (%s)%s",
                nbytes / _GIB,
                reason,
                "" if refill else "; off until the model is reloaded",
            )
    if freed:
        _empty_mps_cache()
    return freed


def _empty_mps_cache() -> None:
    try:
        import torch
        if torch.backends.mps.is_available():
            from .diffusion_vae_oom import _empty_cache
            _empty_cache(torch.device("mps"))
    except Exception:  # noqa: BLE001 - the weights are dropped either way
        pass


def release_if_tight(reason: str) -> int:
    """Releases the kept weights when free memory has fallen under half of a fill's reserve."""
    with _GUARDED_LOCK:
        models = list(_GUARDED)
    states = [state for state in map(_installed_state, models) if state is not None]
    return release_kept(reason) if any(state.tight() for state in states) else 0


def decode_room_bytes(vae: Any, z: Any) -> int:
    """Free memory to have before ``vae`` decodes ``z``, growing with the clip past 1280x704x121."""
    shape = tuple(int(v) for v in getattr(z, "shape", ()))
    if len(shape) != 5:
        return _DECODE_ROOM_BYTES
    config = getattr(vae, "config", None)
    space = getattr(vae, "spatial_compression_ratio", None) or getattr(
        config, "scale_factor_spatial", None
    )
    frames = getattr(vae, "temporal_compression_ratio", None) or getattr(
        config, "scale_factor_temporal", None
    )
    space, frames = int(space or 8), int(frames or 4)
    batch, _, t, height, width = shape
    voxels = batch * ((t - 1) * frames + 1) * height * width * space * space
    return int(_DECODE_ROOM_BYTES * max(1.0, voxels / _DECODE_ROOM_VOXELS))


def make_room_for_decode(vae: Any, z: Any) -> int:
    """Before an MPS decode: releases the kept weights unless the decode still has its room. Never raises."""
    try:
        if _device_kind(getattr(z, "device", None)) != "mps" or not _GUARDED:
            return 0
        free = free_bytes("mps", shared = False)
        if free is not None and free >= decode_room_bytes(vae, z):
            return 0
        return release_kept("the video decode needs the memory")
    except Exception:  # noqa: BLE001 - the decode has its own out-of-memory ladder
        return 0


def _forward_native(self: Any, inputs: Any) -> Any:
    import torch

    stock = type(self).forward_native
    entry = self.__dict__.get(_ENTRY)
    if _thread_compiling() or inputs.requires_grad:
        # compiled: the graph fuses the dequant itself; autograd: a kept inference tensor cannot be saved for backward
        return stock(self, inputs)
    if entry is not None:
        key, dense, bias = entry
        if key == _key(self) and dense.device == inputs.device:
            COUNTS["hits"] += 1
            state = self.__dict__.get(_STATE_ATTR)
            if state is not None and state.guard_due() and state.tight():
                # This layer's weight goes too: one still in use pins the whole Metal heap it shares with the others.
                entry = dense = bias = None
                release_kept("free memory is low", refill = False)
                return stock(self, inputs)
            return torch.nn.functional.linear(inputs, dense, bias)
        self.__dict__.pop(_ENTRY, None)
        stale = self.__dict__.get(_STATE_ATTR)
        if stale is not None:
            # the stale weight is released, so its bytes no longer count against the cap
            with stale.lock:
                stale.kept = max(0, stale.kept - _storage_bytes(dense))
    state = self.__dict__.get(_STATE_ATTR)
    if state is None or state.full or self.__dict__.get("_unsloth_gguf_dense_declined"):
        return stock(self, inputs)
    out, seen = _capture_linear(lambda: stock(self, inputs))
    kept = False
    if len(seen) == 1:
        args, kwargs = seen[0]
        args = tuple(args) + tuple(kwargs.get(k) for k in ("weight", "bias") if k in kwargs)
        x = args[0] if args else None
        dense = args[1] if len(args) > 1 else None
        bias = args[2] if len(args) > 2 else None
        if (
            x is inputs
            and isinstance(dense, torch.Tensor)
            and dense is not self.weight
            and not dense.requires_grad
            and dense.device == inputs.device
        ):
            nbytes = _storage_bytes(dense)
            if state.admit(nbytes):
                self.__dict__[_ENTRY] = (_key(self), dense, bias)
                COUNTS["cached"] += 1
                COUNTS["bytes"] += nbytes
                kept = True
                _release_pool(dense.device)
    if not kept and not state.full:
        # a forward that does not reduce to one F.linear on its input never will
        self.__dict__["_unsloth_gguf_dense_declined"] = True
        COUNTS["declined"] += 1
    return out


def _gguf_linears(model: Any) -> list:
    try:
        from diffusers.quantizers.gguf.utils import GGUFLinear
    except Exception:  # noqa: BLE001 - no GGUF support in this diffusers
        return []
    found = []
    for module in getattr(model, "modules", lambda: ())():
        if not isinstance(module, GGUFLinear):
            continue
        weight = getattr(module, "weight", None)
        if getattr(weight, "quant_type", None) is None or getattr(weight, "dim", lambda: 0)() != 2:
            continue
        if getattr(module, "compute_dtype", None) is None:
            continue
        found.append(module)
    return found


def decline_reason(
    device: Any,
    requested: Optional[str] = None,
    *,
    offloaded: bool = False,
) -> Optional[str]:
    m = requested or mode()
    if m == MODE_OFF:
        return "off"
    kind = str(getattr(device, "type", device) or "").split(":", 1)[0]
    if m == MODE_AUTO and kind != "mps":
        return f"auto: {kind or 'unknown'} device (MPS only)"
    if m == MODE_AUTO and offloaded:
        # kept dense weights would stay resident and undo the offload's memory saving
        return "auto: offloaded transformer"
    return None


def install(
    model: Any,
    *,
    device: Any,
    logger: Any = None,
    free: Optional[Callable[[], Optional[int]]] = None,
    reserve: Optional[int] = None,
    offloaded: bool = False,
    partial: bool = False,
) -> int:
    """Marks ``model``'s GGUF linears to keep their dequantised weight; returns how many. Idempotent.

    ``partial``: auto keeps layers one at a time while the reserve holds instead of pricing the whole fill up front
    (video DiTs, whose dense copy is 2-3x a Mac's free memory share, still get most of their layers kept)."""
    requested = mode()
    reason = decline_reason(device, requested, offloaded = offloaded)
    if reason is not None:
        STATUS.clear()
        STATUS.update(state = "off", reason = reason)
        if logger is not None:
            logger.info("diffusion.gguf_dense_cache: off (%s)", reason)
        return 0
    layers = _gguf_linears(model)
    if not layers:
        return 0
    total = _total_ram_bytes()
    reading = device_memory(device)
    if reading is not None:
        # kept weights live on the discrete device: price against its memory, not the host's
        total = reading[1]
    multiplier = footprint_multiplier(device)
    full_dense = dense_bytes(layers)
    guard = None
    if partial and _device_kind(device) == "mps":
        guard = free or (lambda: free_bytes(device, shared = False))
    state = _State(
        guard = guard,
        cap = _cap_bytes(),
        free = free or _FillReader(device),
        reserve = reserve_bytes(total) if reserve is None else int(reserve),
        multiplier = multiplier,
        # auto prices the whole fill at the first forward (the pipeline is placed by then); partial: per layer only
        dense_bytes = full_dense if requested == MODE_AUTO and not partial else None,
        target_bytes = full_dense,
        auto = requested == MODE_AUTO,
        total = total,
        logger = logger,
    )
    STATUS.clear()
    STATUS.update(state = "pending", reason = None, multiplier = multiplier, reserve_bytes = state.reserve)
    for module in layers:
        if isinstance(module.__dict__.get(_FORWARD_ATTR), types.MethodType):
            continue
        module.__dict__[_STATE_ATTR] = state
        module.__dict__[_FORWARD_ATTR] = types.MethodType(_forward_native, module)
    if guard is not None:
        with _GUARDED_LOCK:
            _GUARDED.add(model)
    COUNTS["installs"] += 1
    COUNTS["layers"] += len(layers)
    if logger is not None:
        logger.info(
            "diffusion.gguf_dense_cache: on (%d GGUF linears keep their dequantised weight while %.1f GiB stays "
            "free, priced at %gx the kept bytes)",
            len(layers),
            state.reserve / _GIB,
            multiplier,
        )
    return len(layers)


def dense_bytes(layers: list) -> int:
    """Bytes the kept weights and biases take once every layer is filled, in each layer's compute dtype."""
    import torch

    total = 0
    for module in layers:
        size = torch.empty((), dtype = module.compute_dtype).element_size()
        total += int(module.in_features) * int(module.out_features) * size
        if module.bias is not None:
            total += int(module.out_features) * size
    return total


def uninstall(model: Any) -> int:
    """Drops every kept weight and restores the class forward. Returns how many layers it touched."""
    touched = 0
    for module in getattr(model, "modules", lambda: ())():
        d = getattr(module, "__dict__", {})
        if _STATE_ATTR not in d:
            continue
        for attr in (_ENTRY, _STATE_ATTR, _FORWARD_ATTR, "_unsloth_gguf_dense_declined"):
            d.pop(attr, None)
        touched += 1
    with _GUARDED_LOCK:
        _GUARDED.discard(model)
    return touched


def kept_bytes(model: Any) -> int:
    total = 0
    for module in getattr(model, "modules", lambda: ())():
        entry = getattr(module, "__dict__", {}).get(_ENTRY)
        if entry is not None:
            total += _storage_bytes(entry[1])
    return total


def _installed_state(model: Any) -> Optional[_State]:
    for module in getattr(model, "modules", lambda: ())():
        state = getattr(module, "__dict__", {}).get(_STATE_ATTR)
        if isinstance(state, _State):
            return state
    return None


def has_installed_cache(model: Any) -> bool:
    return _installed_state(model) is not None


def needs_extra_bytes(model: Any, extra_bytes: int) -> tuple[bool, str]:
    """Whether freeing ``extra_bytes`` before denoise unlocks a GGUF dense-cache fill or eases a reserve breach."""
    state = _installed_state(model)
    extra = int(extra_bytes or 0)
    if state is None or extra <= 0:
        return False, ""
    with state.lock:
        if state.refused:
            return False, ""
        avail = state.free()
        if avail is None:
            return False, ""
        if state.kept > 0:
            if avail < state.reserve:
                return (
                    True,
                    f"kept GGUF dense cache ({state.kept / _GIB:.1f} GiB) leaves "
                    f"{avail / _GIB:.1f} GiB free, below the {state.reserve / _GIB:.1f} GiB reserve",
                )
            return False, ""
        if state.full:
            return False, ""
        target = state.dense_bytes if state.dense_bytes is not None else state.target_bytes
        if not target:
            return False, ""
        without = plan_fill(
            target,
            available = avail,
            total = state.total,
            multiplier = state.multiplier,
            cap = state.cap,
            reserve = state.reserve,
        )
        if without["on"]:
            return False, ""
        with_extra = plan_fill(
            target,
            available = avail + extra,
            total = state.total,
            multiplier = state.multiplier,
            cap = state.cap,
            reserve = state.reserve,
        )
        if with_extra["on"]:
            return (
                True,
                f"priced GGUF dense cache ({with_extra['priced_bytes'] / _GIB:.1f} GiB + "
                f"{state.reserve / _GIB:.1f} GiB reserve) fits with {extra / _GIB:.1f} GiB freed "
                f"({avail / _GIB:.1f} -> {(avail + extra) / _GIB:.1f} GiB available)",
            )
        if not state.auto and avail + extra > state.reserve:
            return (
                True,
                f"forced GGUF dense cache gains {extra / _GIB:.1f} GiB above the "
                f"{state.reserve / _GIB:.1f} GiB reserve",
            )
        return False, ""
