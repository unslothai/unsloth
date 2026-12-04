# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Per-row fp8 Linears on one activation as one GEMM: exact up to accumulation order (per-row scales).
Parts' weights are views of the merged codes (in-place writes reach both). int8 is not merged: it rounded differently."""

from __future__ import annotations

from typing import Any, Optional
from .diffusion_compiling import is_compiling as _thread_compiling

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
        # ``param.data`` swaps keep the Parameter but not these snapshotted codes / scales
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
    """Traced: attribute reads and identity checks only."""

    if rec is None or len(rec.parts) != len(linears):
        return False
    eager = not _thread_compiling()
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


# Shared act quant without the merge (cards where the wider GEMM rounds differently, sm_89): the parts' activation is
# quantized once and each part runs its own GEMM (the same quant op and GEMM kernels as the per-Linear path: eager is
# bit-identical; compiled, Inductor fuses the one quant differently, L4 LPIPS vs bf16 0.0713 -> 0.0655, paired 95% CI of
# the change [-0.018, +0.005] over 16 prompts).
SHARED_FP8_ACT_QUANT_ENV = "UNSLOTH_DIFFUSION_SHARED_FP8_ACT_QUANT"


def shared_disabled() -> bool:
    import os
    return (os.environ.get(SHARED_FP8_ACT_QUANT_ENV) or "").strip().lower() in _OFF


class SharedQuant:
    __slots__ = ("parts", "weights", "modules", "payloads")

    def __init__(self, parts: tuple, weights: tuple, modules: tuple) -> None:
        self.parts = parts
        # the Parameters the parts held at share time (a replaced weight retires the group)
        self.weights = weights
        # per part: a Linear over the same codes / scales with no activation quant (it takes the shared Float8Tensor)
        self.modules = modules
        self.payloads = tuple((w.qdata, w.scale) for w in weights)


def _quantize_fn() -> Any:
    """torchao's own activation quantizer, as its Float8Tensor linear calls it; None on a torchao without it."""
    try:
        from torchao.quantization.quantize_.workflows.float8 import float8_tensor as f8t
    except Exception:  # noqa: BLE001
        return None
    fn = getattr(f8t, "_choose_quant_func_and_quantize_tensor", None)
    return fn if callable(fn) else None


def _no_act_view(w: Any) -> Optional[Any]:
    """``w`` as a Float8Tensor over the same qdata / scale with ``act_quant_kwargs`` None, else None."""
    import torch

    names, ctx = w.__tensor_flatten__()
    if not isinstance(ctx, dict) or ctx.get("act_quant_kwargs") is None:
        return None
    inner = {name: getattr(w, name) for name in names}
    view = type(w).__tensor_unflatten__(inner, {**ctx, "act_quant_kwargs": None}, w.shape, None)
    if view.qdata is not w.qdata or view.scale is not w.scale:
        return None
    module = torch.nn.Linear.__new__(torch.nn.Linear)
    torch.nn.Module.__init__(module)
    module.in_features = int(w.shape[1])
    module.out_features = int(w.shape[0])
    module.weight = torch.nn.Parameter(view, requires_grad = False)
    module.register_parameter("bias", None)
    return module


def share(linears: tuple) -> Optional[SharedQuant]:
    """One act quant for ``linears`` (per-row fp8, same quant kwargs and input width), each keeping its own GEMM."""
    if shared_disabled() or not mergeable(linears) or _quantize_fn() is None:
        return None
    modules = []
    for lin in linears:
        module = _no_act_view(lin.weight)
        if module is None:
            return None
        modules.append(module)
    return SharedQuant(tuple(linears), tuple(lin.weight for lin in linears), tuple(modules))


def shared_live(rec: Any, linears: tuple, device: Any) -> bool:
    """Traced: attribute reads and identity checks only."""
    if rec is None or len(rec.parts) != len(linears):
        return False
    eager = not _thread_compiling()
    for part, lin, w, (qdata, scale) in zip(rec.parts, linears, rec.weights, rec.payloads):
        if part is not lin or lin.weight is not w or not _plain(lin):
            return False
        # eager only, as ``live``: a ``param.data`` swap leaves the Parameter but new payloads
        if eager and (w.qdata is not qdata or w.scale is not scale):
            return False
    return rec.weights[0].qdata.device == device


def shared_run(rec: SharedQuant, x: Any) -> list:
    xq = _quantize_fn()(x, rec.weights[0].act_quant_kwargs)
    return [module(xq) for module in rec.modules]
