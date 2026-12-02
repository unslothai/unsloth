# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Per-row fp8 Linears reading one activation, run as one Linear over their concatenated rows (exact: per-row scales;
only the GEMM's accumulation order may change). Each part's weight is a row view of the merged codes, so in-place
writes reach both. int8 is not merged: its compiled block rounded differently."""

from __future__ import annotations

from typing import Any, Optional

MERGED_QUANT_LINEARS_ENV = "UNSLOTH_DIFFUSION_MERGED_QUANT_LINEARS"
_KIND = "Float8Tensor"
_OFF = ("0", "off", "false", "no")
_FORCE = ("1", "on", "true", "yes", "force")
# Auto: Blackwell only (major >= 10): L4 (sm_89) rounded the wider GEMM differently, LPIPS 0.0698 -> 0.0735.
_AUTO_MIN_MAJOR = 10


def _mode() -> str:
    import os

    v = (os.environ.get(MERGED_QUANT_LINEARS_ENV) or "").strip().lower()
    if v in _OFF:
        return "off"
    return "force" if v in _FORCE else "auto"


def disabled() -> bool:
    return _mode() == "off"


def card_ok(index: Any) -> bool:
    mode = _mode()
    if mode == "off":
        return False
    if mode == "force":
        return True
    try:
        import torch

        from .rocm_bf16 import is_rocm_torch

        if is_rocm_torch(torch):
            return False
        return torch.cuda.get_device_capability(index)[0] >= _AUTO_MIN_MAJOR
    except Exception:  # noqa: BLE001
        return False


class MergedLinears:
    __slots__ = ("parts", "module", "views", "splits", "payloads")

    def __init__(self, parts: tuple, module: Any, views: tuple, splits: tuple) -> None:
        self.parts = parts
        self.module = module
        self.views = views
        self.splits = splits
        # the views' codes / scales: an in-place ``param.data`` swap keeps the Parameter but not these
        self.payloads = tuple((v.qdata, v.scale) for v in views)


def _row_weight(lin: Any) -> Optional[tuple]:
    import torch

    w = lin._parameters.get("weight")
    if not isinstance(w, torch.nn.Parameter) or type(w).__name__ != _KIND:
        return None
    if getattr(w, "act_quant_kwargs", None) is None:
        return None
    qdata, scale = getattr(w, "qdata", None), getattr(w, "scale", None)
    if qdata is None or scale is None or qdata.dim() != 2 or not qdata.is_contiguous():
        return None
    n = qdata.shape[0]
    if scale.numel() != n or scale.shape[0] != n:
        return None
    flatten = getattr(w, "__tensor_flatten__", None)
    if flatten is None:
        return None
    names, ctx = flatten()
    for name in names:
        t = getattr(w, name)
        if not torch.is_tensor(t) or t.dim() == 0 or t.shape[0] != n:
            return None
    return type(w).__name__, tuple(names), ctx


def _plain(lin: Any) -> bool:
    import torch

    if type(lin) is not torch.nn.Linear:
        return False
    d = lin.__dict__
    if "forward" in d or d.get("_forward_hooks") or d.get("_forward_pre_hooks"):
        return False
    if "_diffusers_hook" in d or "_hf_hook" in d:
        return False
    return lin._parameters.get("bias") is None


def _key(lin: Any) -> Optional[tuple]:
    if not _plain(lin):
        return None
    rw = _row_weight(lin)
    if rw is None:
        return None
    w = lin.weight
    return (
        rw[0],
        rw[1],
        repr(rw[2]),
        int(lin.in_features),
        str(w.qdata.device),
        str(w.dtype),
    )


def candidate(lin: Any) -> bool:
    return _key(lin) is not None


def mergeable(linears: tuple) -> bool:
    keys = [_key(m) for m in linears]
    return len(keys) > 1 and keys[0] is not None and all(k == keys[0] for k in keys)


def merge(linears: tuple) -> Optional[MergedLinears]:
    """One Linear over the parts' rows, each weight rebound to its slice; None (nothing changed) if unmergeable."""
    import torch

    if disabled() or not mergeable(linears):
        return None
    ws = [m.weight for m in linears]
    cls = type(ws[0])
    names, ctx = ws[0].__tensor_flatten__()
    with torch.no_grad():
        inner = {name: torch.cat([getattr(w, name) for w in ws], 0) for name in names}
        rows = int(inner[names[0]].shape[0])
        k = int(ws[0].shape[1])
        merged_w = cls.__tensor_unflatten__(inner, ctx, torch.Size((rows, k)), None)
        views, splits, start = [], [], 0
        for w in ws:
            n = int(w.shape[0])
            part = {name: inner[name][start : start + n] for name in names}
            views.append(cls.__tensor_unflatten__(part, ctx, torch.Size((n, k)), None))
            splits.append(n)
            start += n
    module = torch.nn.Linear.__new__(torch.nn.Linear)
    torch.nn.Module.__init__(module)
    module.in_features = int(linears[0].in_features)
    module.out_features = rows
    module.weight = torch.nn.Parameter(merged_w, requires_grad = False)
    module.register_parameter("bias", None)
    params = []
    for lin, view in zip(linears, views):
        p = torch.nn.Parameter(view, requires_grad = False)
        lin.weight = p
        params.append(p)
    return MergedLinears(tuple(linears), module, tuple(params), tuple(splits))


def live(rec: Any, linears: tuple, device: Any) -> bool:
    """Whether ``rec`` still covers ``linears`` on ``device``. Traced: attribute reads and identity checks only."""
    import torch

    if rec is None or len(rec.parts) != len(linears):
        return False
    eager = not torch.compiler.is_compiling()
    for part, lin, view, (qdata, scale) in zip(rec.parts, linears, rec.views, rec.payloads):
        if part is not lin or lin.weight is not view or not _plain(lin):
            return False
        # eager only: a traced read would not guard the inner tensors; ``retire_merged_linears`` drops such graphs
        if eager and (view.qdata is not qdata or view.scale is not scale):
            return False
    return rec.module.weight.device == device


def run(rec: MergedLinears, x: Any) -> list:
    import torch
    return list(torch.split(rec.module(x), rec.splits, dim = -1))
