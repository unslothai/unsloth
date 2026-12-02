# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Quantized Linears that read one activation, run as ONE Linear over their rows concatenated.

A torchao dynamic-activation Linear (``Float8Tensor`` per-row fp8, ``Int8Tensor`` per-row int8, plain or ConvRot)
quantizes its own input on every call. Q / K / V (and on FLUX.3 the MLP input) read the same normalized activation,
so each block quantized it three or four times, wrote three or four fp8 / int8 copies, and ran three or four GEMMs
(on a ConvRot int8 Linear also three or four rotations). Here the weights of such a group become one weight whose rows
are the parts' rows in order: one rotation, one act quant, one GEMM; each part's output is a column slice of it.

Exact, not approximate: the per-row activation scale depends only on the input row, the per-row weight scale only on
the output row, so every output element is the same quantized dot product it was; int8 accumulates in int32. On a B200
the merged fp8 and ConvRot int8 outputs were bit-identical to the separate GEMMs, eager and compiled (plain W8A8 int8
is left alone: compiled, its dequant epilogue fused differently, 1 bf16 ulp apart).

Memory is unchanged: each part's weight becomes a row slice (a view) of the merged codes and scales, so in-place
writes (the LoRA quant merge) reach the merged weight too. Callers check per call that every part still is the module
the group was built from and still holds the view (``live``); a replaced module or weight runs the stock path.
Kill switch ``UNSLOTH_DIFFUSION_MERGED_QUANT_LINEARS=0`` (no group is built, every Linear runs on its own)."""

from __future__ import annotations

from typing import Any, Optional

MERGED_QUANT_LINEARS_ENV = "UNSLOTH_DIFFUSION_MERGED_QUANT_LINEARS"
# torchao weight classes whose dynamic act quant is per row and whose weight scale is per output row
_KINDS = ("Float8Tensor", "Int8Tensor")
_OFF = ("0", "off", "false", "no")


def disabled() -> bool:
    import os
    return (os.environ.get(MERGED_QUANT_LINEARS_ENV) or "").strip().lower() in _OFF


class MergedLinears:
    """``parts`` (the Linears, in row order), the merged ``module`` (same class as the parts, not registered in the
    module tree) and the ``views`` each part's weight was rebound to. ``splits``: output widths, in order."""

    __slots__ = ("parts", "module", "views", "splits")

    def __init__(self, parts: tuple, module: Any, views: tuple, splits: tuple) -> None:
        self.parts = parts
        self.module = module
        self.views = views
        self.splits = splits


def _row_weight(lin: Any) -> Optional[tuple]:
    """``(class name, inner tensor names, flatten ctx)`` of a per-row dynamic-activation torchao weight, else None."""
    import torch

    w = lin._parameters.get("weight")
    if not isinstance(w, torch.nn.Parameter) or type(w).__name__ not in _KINDS:
        return None
    if getattr(w, "act_quant_kwargs", None) is None:  # weight-only: nothing to share
        return None
    for attr in ("act_pre_scale", "act_quant_scale", "act_quant_zero_point"):
        if getattr(w, attr, None) is not None:
            return None
    zero = getattr(w, "zero_point", None)  # symmetric int8 carries an all-zero one
    if zero is not None and bool(torch.count_nonzero(zero)):
        return None
    qdata, scale = getattr(w, "qdata", None), getattr(w, "scale", None)
    if qdata is None or scale is None or qdata.dim() != 2 or not qdata.is_contiguous():
        return None
    n = qdata.shape[0]
    if scale.numel() != n or scale.shape[0] != n:  # per output row only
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
    """A Linear whose forward is its class's (plain ``nn.Linear`` or ConvRot), with no hook, override or offload."""
    import torch

    from .diffusion_convrot import is_rotated_linear

    if not isinstance(lin, torch.nn.Linear):
        return False
    if type(lin) is not torch.nn.Linear and not is_rotated_linear(lin):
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
    # int8 only under ConvRot: there the merged output is bit-identical compiled too; a plain W8A8 group compiled its
    # per-column dequant into a different fused kernel (1 bf16 ulp apart on sm_100)
    if rw[0] == "Int8Tensor" and not getattr(lin, "convrot_groupsize", 0):
        return None
    w = lin.weight
    return (
        type(lin),
        int(getattr(lin, "convrot_groupsize", 0) or 0),
        rw[0],
        rw[1],
        repr(rw[2]),
        int(lin.in_features),
        str(w.qdata.device),
        str(w.dtype),
    )


def candidate(lin: Any) -> bool:
    """``lin`` could join a merged group."""
    return _key(lin) is not None


def mergeable(linears: tuple) -> bool:
    keys = [_key(m) for m in linears]
    return len(keys) > 1 and keys[0] is not None and all(k == keys[0] for k in keys)


def merge(linears: tuple) -> Optional[MergedLinears]:
    """One Linear over ``linears``' rows; rebinds each part's weight to its row slice. None (nothing changed) when the
    parts are not all per-row dynamic-activation torchao Linears of one kind, class, group, width and device."""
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
    first = linears[0]
    module = type(first).__new__(type(first))
    torch.nn.Module.__init__(module)
    module.in_features = int(first.in_features)
    module.out_features = rows
    module.weight = torch.nn.Parameter(merged_w, requires_grad = False)
    module.register_parameter("bias", None)
    if hasattr(first, "convrot_groupsize"):
        module.convrot_groupsize = int(first.convrot_groupsize)
    params = []
    for lin, view in zip(linears, views):
        p = torch.nn.Parameter(view, requires_grad = False)
        lin.weight = p
        params.append(p)
    return MergedLinears(tuple(linears), module, tuple(params), tuple(splits))


def live(rec: Any, linears: tuple, device: Any) -> bool:
    """``rec`` still covers exactly ``linears`` (same modules holding the same weights, none hooked since) on
    ``device``. Traced: attribute reads and identity checks only."""
    if rec is None or len(rec.parts) != len(linears):
        return False
    for part, lin, view in zip(rec.parts, linears, rec.views):
        if part is not lin or lin.weight is not view:
            return False
        d = lin.__dict__
        if "forward" in d or d.get("_forward_hooks") or d.get("_forward_pre_hooks"):
            return False
    return rec.module.weight.device == device


def run(rec: MergedLinears, x: Any) -> list:
    """``[part(x) for part in rec.parts]`` as one Linear: column slices of its output."""
    import torch
    return list(torch.split(rec.module(x), rec.splits, dim = -1))
