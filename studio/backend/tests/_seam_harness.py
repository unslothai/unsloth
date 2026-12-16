# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""CPU harness for the VAE split-decode seam matrix (test_vae_seam_matrix.py).

Three tools, all on CPU tensors:

- ``fake_device("mps" | "cuda")``: tensors and parameters report that device (``t.device``, ``t.is_mps``,
  ``t.is_cuda``), factories and ``.to()`` calls naming it land on the CPU, and the backend's memory / capability
  queries answer. Every ``device.type == "mps"`` style predicate in Studio then takes its device branch while the data
  stays on the CPU, so a branch no hosted runner has is still executed by CI.
- ``mps_fault``: a model of the Metal defect behind unsloth#23730 (diagnosed in #23744): a dtype-converting read of,
  or a dtype-converting ``copy_`` into, a row band that is not contiguous in the default layout and does not start at
  storage offset 0 (``narrow(2, a, n)`` of a channels-last map, ``a > 0``) ignores the storage offset. Same-dtype
  copies and dense tensors are exact, as on the real device. ``"read"`` is the torch 2.10 / 2.11 behaviour,
  ``"write"`` the torch 2.14 one.
- ``poison_empty``: ``torch.empty`` and friends return NaN-filled float buffers, so a band or tile a decode never
  writes shows up as non-finite output instead of whatever the allocator happened to hold.

``check`` compares a split decode with the whole-map reference: parity within a tolerance, a seam score (a row or
column of the error map that stands out of the median row or column), and coverage (every output pixel finite).
"""

from __future__ import annotations

import contextlib
import math
import types
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Optional

import torch
from torch.overrides import TorchFunctionMode
from torch.utils._pytree import tree_map

_PLAIN = torch.device("cpu")


class _FakeDeviceTensor(torch.Tensor):
    """CPU data reporting another device type; the subclass survives every op (``__torch_function__`` rewraps)."""

    FAKE: torch.device = _PLAIN

    @classmethod
    def __torch_function__(
        cls,
        func,
        types_,
        args = (),
        kwargs = None,
    ):
        getter = _GETTERS.get(func)
        if getter is not None:
            return getter(cls.FAKE)
        return super().__torch_function__(func, types_, args, kwargs or {})


class FakeMPSTensor(_FakeDeviceTensor):
    FAKE = torch.device("mps", 0)


class FakeCUDATensor(_FakeDeviceTensor):
    FAKE = torch.device("cuda", 0)


_GETTERS = {
    torch.Tensor.device.__get__: lambda d: d,
    torch.Tensor.is_mps.__get__: lambda d: d.type == "mps",
    torch.Tensor.is_cuda.__get__: lambda d: d.type == "cuda",
    torch.Tensor.is_cpu.__get__: lambda d: False,
}
_FAKE_CLASSES = {"mps": FakeMPSTensor, "cuda": FakeCUDATensor}


def plain(t: Any) -> Any:
    """A fake-device tensor (or a tree of them) as plain CPU tensors."""

    def one(x):
        if isinstance(x, _FakeDeviceTensor):
            return x.as_subclass(torch.Tensor)
        return x

    return tree_map(one, t)


def _band_view(t: torch.Tensor) -> bool:
    """A view the Metal conversion defect hits (#23744): a band of a channels-last map (channels innermost) that does
    not start at storage offset 0. Dense default-layout tensors and offset-0 bands are exact on the real device."""
    try:
        return (
            t.dim() >= 4
            and t.shape[1] > 1
            and t.stride(1) == 1
            and t.storage_offset() != 0
            and not t.is_contiguous()
        )
    except Exception:  # noqa: BLE001
        return False


def _offset_ignored(t: torch.Tensor) -> torch.Tensor:
    return torch.as_strided(t, t.size(), t.stride(), 0)


_CONVERTERS = {
    torch.Tensor.float: torch.float32,
    torch.Tensor.half: torch.float16,
    torch.Tensor.bfloat16: torch.bfloat16,
    torch.Tensor.double: torch.float64,
}


def _target_dtype(func, args, kwargs) -> Optional[torch.dtype]:
    if func in _CONVERTERS:
        return _CONVERTERS[func]
    if func in (torch.Tensor.to, torch.Tensor.type):
        for a in (*args[1:], *kwargs.values()):
            if isinstance(a, torch.dtype):
                return a
            if isinstance(a, torch.Tensor) and func is torch.Tensor.to:
                return a.dtype
    if func is torch.Tensor.type_as:
        return args[1].dtype
    return None


@dataclass
class FaultLog:
    reads: int = 0
    writes: int = 0


class _Mode(TorchFunctionMode):
    def __init__(self, fake: Optional[type], fault: Optional[str], poison: bool, log: FaultLog):
        super().__init__()
        self.fake, self.fault, self.poison, self.log = fake, fault, poison, log

    def _dev(self, v: Any) -> Any:
        if self.fake is None:
            return v
        kind = self.fake.FAKE.type
        if isinstance(v, torch.device) and v.type == kind:
            return _PLAIN
        if isinstance(v, str) and v.split(":")[0] == kind:
            return "cpu"
        return v

    def __torch_function__(
        self,
        func,
        types_,
        args = (),
        kwargs = None,
    ):
        kwargs = dict(kwargs or {})
        if func in _GETTERS:
            return func(*args, **kwargs)
        if self.fake is not None:
            args = tuple(self._dev(a) for a in args)
            kwargs = {k: self._dev(v) for k, v in kwargs.items()}
        out = _UNHANDLED
        if self.fault is not None:
            out = self._faulty(func, args, kwargs)
        if out is _HANDLED:
            out = None
        elif out is _UNHANDLED:
            out = func(*args, **kwargs)
        if self.poison and func in _EMPTIES:
            if isinstance(out, torch.Tensor) and out.is_floating_point():
                with torch._C.DisableTorchFunction():
                    out.fill_(float("nan"))
        if self.fake is not None:
            out = tree_map(self._wrap, out)
        return out

    def _wrap(self, t: Any) -> Any:
        if type(t) is torch.Tensor:
            return t.as_subclass(self.fake)
        return t

    def _faulty(self, func, args, kwargs) -> Any:
        if self.fault in ("read", "both") and args and isinstance(args[0], torch.Tensor):
            dtype = _target_dtype(func, args, kwargs)
            src = args[0]
            if dtype is not None and dtype != src.dtype and _band_view(src):
                self.log.reads += 1
                with torch._C.DisableTorchFunction():
                    return _offset_ignored(src).to(dtype)
        if (
            self.fault in ("write", "both")
            and func is torch.Tensor.__setitem__
            and isinstance(args[2], torch.Tensor)
            and args[2].dtype != args[0].dtype
        ):
            with torch._C.DisableTorchFunction():
                view = args[0][args[1]]
            if (
                isinstance(view, torch.Tensor)
                and _band_view(view)
                and view.data_ptr() != args[0].data_ptr()
            ):
                self.log.writes += 1
                with torch._C.DisableTorchFunction():
                    _offset_ignored(view).copy_(args[2])
                return _HANDLED
        if (
            self.fault in ("write", "both")
            and func is torch.Tensor.copy_
            and isinstance(args[1], torch.Tensor)
            and args[1].dtype != args[0].dtype
            and _band_view(args[0])
        ):
            self.log.writes += 1
            dst = args[0]
            with torch._C.DisableTorchFunction():
                _offset_ignored(dst).copy_(args[1])
            return dst
        return _UNHANDLED


_UNHANDLED, _HANDLED = object(), object()
_EMPTIES = {
    torch.empty,
    torch.empty_like,
    torch.empty_strided,
    torch.Tensor.new_empty,
    torch.Tensor.new_empty_strided,
}


def to_fake(module_or_tensor: Any, kind: str) -> Any:
    """Move a module's parameters / buffers (or a tensor) onto the fake ``kind`` device, in place for a module."""
    cls = _FAKE_CLASSES[kind]
    if isinstance(module_or_tensor, torch.nn.Module):
        prev = torch.__future__.get_overwrite_module_params_on_conversion()
        torch.__future__.set_overwrite_module_params_on_conversion(True)
        try:
            module_or_tensor._apply(lambda t: t if isinstance(t, cls) else t.as_subclass(cls))
        finally:
            torch.__future__.set_overwrite_module_params_on_conversion(prev)
        return module_or_tensor
    return module_or_tensor.as_subclass(cls)


def _mps_patches(mp: Any, free_mib: int) -> None:
    total = 64 * 1024 * 2**20
    mp.setattr(torch.backends.mps, "is_available", lambda: True)
    mp.setattr(torch.backends.mps, "is_built", lambda: True)
    for name, value in (
        ("synchronize", lambda *a, **k: None),
        ("empty_cache", lambda *a, **k: None),
        ("current_allocated_memory", lambda: total - free_mib * 2**20),
        ("driver_allocated_memory", lambda: total - free_mib * 2**20),
        ("recommended_max_memory", lambda: total),
        ("is_available", lambda: True),
    ):
        mp.setattr(torch.mps, name, value, raising = False)


def _cuda_patches(mp: Any, free_mib: int, capability: tuple, rocm: Optional[str]) -> None:
    total = 48 * 1024 * 2**20
    props = types.SimpleNamespace(
        total_memory = total,
        name = "Fake ROCm" if rocm else "Fake CUDA",
        major = capability[0],
        minor = capability[1],
        multi_processor_count = 64,
        gcnArchName = "gfx1151" if rocm else "",
    )
    for name, value in (
        ("is_available", lambda: True),
        ("device_count", lambda: 1),
        ("current_device", lambda: 0),
        ("synchronize", lambda *a, **k: None),
        ("empty_cache", lambda *a, **k: None),
        ("mem_get_info", lambda *a, **k: (free_mib * 2**20, total)),
        ("memory_allocated", lambda *a, **k: 0),
        ("memory_reserved", lambda *a, **k: 0),
        ("max_memory_allocated", lambda *a, **k: 0),
        ("reset_peak_memory_stats", lambda *a, **k: None),
        ("get_device_capability", lambda *a, **k: capability),
        ("get_device_properties", lambda *a, **k: props),
        ("get_device_name", lambda *a, **k: props.name),
        ("is_bf16_supported", lambda *a, **k: True),
    ):
        mp.setattr(torch.cuda, name, value, raising = False)
    mp.setattr(torch.version, "hip", rocm, raising = False)


@contextlib.contextmanager
def fake_device(
    kind: Optional[str],
    mp: Any,
    *,
    fault: Optional[str] = None,
    poison: bool = True,
    free_mib: int = 32 * 1024,
    capability: tuple = (8, 9),
    rocm: Optional[str] = None,
) -> Iterator[FaultLog]:
    """Run the body with tensors on the fake ``kind`` device (None: plain CPU), the MPS conversion ``fault`` model and
    NaN-poisoned empty buffers. ``mp`` is a pytest MonkeyPatch for the backend queries."""
    if kind == "mps":
        _mps_patches(mp, free_mib)
    elif kind == "cuda":
        _cuda_patches(mp, free_mib, capability, rocm)
    log = FaultLog()
    with _Mode(_FAKE_CLASSES.get(kind), fault, poison, log):
        yield log


# --- checks -------------------------------------------------------------------------------------------------------


def _err_map(out: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """(H, W) mean |out - ref| over every leading dim (batch, channel, frame)."""
    d = (plain(out).float() - plain(ref).float()).abs()
    return d.reshape(-1, d.shape[-2], d.shape[-1]).mean(0)


def line_error(out: torch.Tensor, ref: torch.Tensor) -> float:
    """Worst full-width row / full-height column mean |out - ref|: what a seam line looks like."""
    d = _err_map(out, ref)
    return max(float(d.mean(1).max()), float(d.mean(0).max()))


def seam_score(out: torch.Tensor, ref: torch.Tensor, floor: float) -> float:
    """How far the worst row or column of the error map stands out of the median row / column; 0 when its error is
    under ``floor`` (no visible line, whatever the ratio)."""
    d = _err_map(out, ref)
    worst = 0.0
    for prof in (d.mean(1), d.mean(0)):
        if prof.numel() < 4 or float(prof.max()) <= floor:
            continue
        worst = max(worst, float(prof.max()) / (float(prof.median()) + floor))
    return worst


@dataclass
class Verdict:
    ok: bool
    max_err: float
    line_err: float
    seam: float
    nonfinite: int
    tol: float
    why: list = field(default_factory = list)

    def row(self) -> dict:
        return {
            "ok": self.ok,
            "max_err": self.max_err,
            "line_err": self.line_err,
            "seam": self.seam,
            "nonfinite": self.nonfinite,
            "tol": self.tol,
            "why": "; ".join(self.why),
        }


def check(
    out: torch.Tensor,
    ref: torch.Tensor,
    *,
    tol: float,
    line_tol: Optional[float] = None,
    seam_k: float = 8.0,
) -> Verdict:
    """Parity (max |out - ref| <= tol), seam (worst row / column error <= line_tol and no row / column standing out
    ``seam_k`` x over the median, above ``line_tol``), coverage (every pixel finite)."""
    out, ref = plain(out), plain(ref)
    why = []
    if tuple(out.shape) != tuple(ref.shape):
        return Verdict(
            False,
            math.inf,
            math.inf,
            math.inf,
            -1,
            tol,
            [f"shape {tuple(out.shape)} != {tuple(ref.shape)}"],
        )
    bad = int((~torch.isfinite(out.float())).sum())
    if bad:
        why.append(f"{bad} non-finite pixels (unwritten band / tile)")
    clean = torch.nan_to_num(out.float(), nan = 1e6, posinf = 1e6, neginf = -1e6)
    max_err = float((clean - ref.float()).abs().max())
    line_tol = tol if line_tol is None else line_tol
    lerr = line_error(clean, ref)
    seam = seam_score(clean, ref, line_tol)
    if max_err > tol:
        why.append(f"max error {max_err:.3g} > {tol:.3g}")
    if lerr > line_tol:
        why.append(f"line error {lerr:.3g} > {line_tol:.3g}")
    if seam > seam_k:
        why.append(f"seam score {seam:.1f} > {seam_k}")
    return Verdict(not why, max_err, lerr, seam, bad, tol, why)
