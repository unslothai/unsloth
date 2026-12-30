# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""DoRA under tensor parallelism: the row norms of W + s * B @ A from this rank's slices.

q / k / v / gate / up hold whole rows, so their norms are local and the magnitude is cut like lora_B. o / down hold
a slice of every row: their squared norms add up over the tp ranks, and the magnitude stays replicated."""

import functools
import sys

import torch
import torch.nn.functional as F


def _tpn():
    # Its only caller; Dynamo does not trace a circular import.
    return sys.modules[__package__ + ".tp_native"]


def magnitudes(proj):
    return proj._modules.get("lora_magnitude_vector") or {}


def is_dora(proj, adapter):
    return adapter in magnitudes(proj)


def refusal(path, proj, base):
    """Why this DoRA projection cannot be cut, or None."""
    from peft.tuners.lora.dora import DoraLinearLayer

    layers = magnitudes(proj)
    if not len(layers):
        return None
    tpn = _tpn()
    advice = "use plain LoRA (use_dora = False), or train DoRA with DDP or FSDP2"
    weight = base._parameters.get("weight")
    if (
        weight is None
        or tpn._is_gguf_linear(base)
        or tpn._packed4_kind(base) is not None
        or not (tpn._is_params4bit(weight) or weight.dtype in _FLOATS)
        or base.__dict__.get("_unsloth_tp_grouped")
    ):
        return (
            f"Unsloth: tensor parallelism supports DoRA on bitsandbytes 4-bit and on 16-bit weights, and '{path}' "
            f"holds others. Load with load_in_4bit = True, or {advice}."
        )
    for name, layer in layers.items():
        if type(layer) is not DoraLinearLayer or getattr(layer, "fan_in_fan_out", False):
            return f"Unsloth: tensor parallelism does not support {type(layer).__name__} ({path}); {advice}."
        dropout = proj.lora_dropout[name] if "lora_dropout" in proj._modules else None
        if getattr(dropout, "p", 0) > 0:
            return (
                f"Unsloth: tensor parallelism supports DoRA without lora_dropout only ({path}). Set "
                f"lora_dropout = 0, or {advice}."
            )
    return None


_FLOATS = (torch.float16, torch.bfloat16, torch.float32)


_PENDING = "_unsloth_tp_dora_pending"


def _pending(layer):
    return bool(layer.__dict__.get(_PENDING)) and bool(torch.isnan(layer.weight).all())


def guard_init():
    """PEFT's DoRA init reads whole weight rows; on a sharded_loading slice the magnitude waits for shard()."""
    from peft import PeftModel
    from peft.tuners.lora.dora import DoraLinearLayer

    update, save = DoraLinearLayer.update_layer, PeftModel.save_pretrained
    if getattr(update, "_unsloth_tp_load_guard", False):
        return

    @functools.wraps(update)
    def update_layer(self, *args, **kwargs):
        base = kwargs.get("base_layer", args[0] if args else None)
        params = getattr(base, "_parameters", None) or {}
        if all(_tpn()._preloaded(p) is None for p in params.values()):
            return update(self, *args, **kwargs)
        weight, B = params.get("weight"), kwargs["lora_B"]
        if weight is None or not (_tpn()._is_params4bit(weight) or weight.dtype in _FLOATS):
            raise ValueError(
                "Unsloth: tensor parallelism supports DoRA on bitsandbytes 4-bit and on 16-bit weights. Load with "
                "load_in_4bit = True, or use plain LoRA (use_dora = False)."
            )
        # NaN: not computed yet. A loaded adapter replaces it.
        dtype = torch.float32 if B.dtype in _FLOATS else B.dtype
        full = torch.full((B.shape[0],), float("nan"), device=weight.device, dtype=dtype)
        self.weight = torch.nn.Parameter(full, requires_grad=True)
        self.__dict__[_PENDING] = True

    update_layer.__dict__.update(getattr(update, "__dict__", {}))
    update_layer._unsloth_tp_load_guard = True
    DoraLinearLayer.update_layer = update_layer

    @functools.wraps(save)
    def save_pretrained(self, *args, **kwargs):
        if any(_pending(module) for module in self.modules()):
            raise RuntimeError(
                "Unsloth: this DoRA adapter cannot be saved yet. The model was loaded in slices, and tensor parallel "
                "computes the DoRA magnitudes when it takes the model over. Create the adapter with Unsloth's "
                "get_peft_model, or save it after the trainer was created."
            )
        return save(self, *args, **kwargs)

    PeftModel.save_pretrained = save_pretrained


def shard(proj, style, parts, mesh, rank, tp):
    """Cuts the magnitudes of a projection whose weight and LoRA factors are already cut."""
    tpn = _tpn()
    if len(magnitudes(proj)):
        # A first import inside a non-reentrant checkpoint saves tensors that the recompute does not.
        from ..kernels import dora  # noqa: F401

        proj.__dict__["_unsloth_tp_dora_group"] = mesh.get_group()
    for adapter, layer in magnitudes(proj).items():
        full, pending = layer.weight, _pending(layer)
        layer.__dict__.pop(_PENDING, None)
        if style != tpn.COLWISE:
            tpn._set_dtensor(layer, "weight", full, mesh, "replicate")
        else:
            tpn._set_dtensor(layer, "weight", full, mesh, "shard", parts, 0, rank, tp)
        if pending:
            with torch.no_grad():
                value = _norm(proj, adapter, style, torch.float32, mesh.get_group())
                layer.weight._local_tensor.copy_(value)


def _raw(t):
    if not _tpn()._is_dtensor(t):
        return t
    # Eager: the local tensor itself, as the norm cache is keyed on it.
    return t.to_local() if torch.compiler.is_compiling() else t._local_tensor


def _local_norm(base, A, B, scaling, dtype, rows=None):
    from ..kernels import dora

    weight = base._parameters["weight"]
    if _tpn()._is_params4bit(weight):
        shape = (B.shape[0], A.shape[1])
        half = dtype if dtype in dora._HALF else None
        norm = dora._peek_cached_norm(shape, half, B.device, A, B, base, scaling, dtype)
        if norm is not None:
            return norm
        probe = A.new_empty((1, A.shape[1]))
        norm = dora._traced_nf4_norm(base, probe, A, B, scaling, dtype)
        if norm is not None:
            return norm
        W = dora._traced_base_weight(base, probe)
        if W is None:
            from peft.utils.integrations import dequantize_bnb_weight

            # Not dequantize_module_weight: on the CPU it replaces the parameter, and the layout on it is lost.
            W = dequantize_bnb_weight(weight)
        if W.dtype in dora._HALF:
            W = W.to(dtype) if half is not None else W
            return dora._dora_weight_norm(W, A, B, base, scaling, dtype)
    else:
        W = _raw(weight)
        W = W if rows is None else _tpn()._kv_rows(W, rows)
        if W.dtype in dora._HALF:
            W = W.to(dtype) if dtype in dora._HALF else W
            # No base layer: its weight is a DTensor, so the cache is keyed on the local tensor.
            return dora._dora_weight_norm(W, A, B, None, scaling, dtype)
    update = B.float() @ A.float()
    return torch.linalg.vector_norm(W.float() + scaling * update, dim=1).to(dtype)


def _norm(
    proj,
    adapter,
    style,
    dtype,
    group=None,
):
    """Norm of this rank's output rows of the whole weight. A collective for o / down."""
    tpn = _tpn()
    base = tpn._weight(proj)[1]
    A, B = _raw(proj.lora_A[adapter].weight), _raw(proj.lora_B[adapter].weight)
    rows = proj.__dict__.get("_unsloth_tp_kv_rows")
    if rows is not None:
        B = tpn._kv_rows(B, rows)
    if style != tpn.ROWWISE:
        return _local_norm(base, A, B, proj.scaling[adapter], dtype, rows)
    # Summed in float32 and rounded once, as on one GPU.
    local = _local_norm(base, A, B, proj.scaling[adapter], torch.float32)
    # Never cached: offload_layers = "auto" can move the weights of one rank alone, whose sum would find no partner.
    return tpn._all_reduce(local.square(), group).sqrt().to(dtype)


def add(proj, adapter, out, x, A, B, scaling, bias):
    """PEFT's DoRA update on this rank's part; `out` is the base output, `bias` the part of it to leave unscaled."""
    from ..kernels.dora import _pad_mm_copy

    style = proj._unsloth_tp_style
    with torch.no_grad():
        norm = _norm(proj, adapter, style, x.dtype, proj.__dict__.get("_unsloth_tp_dora_group"))
    magnitude = _tpn()._local(magnitudes(proj)[adapter].weight)
    rows = proj.__dict__.get("_unsloth_tp_kv_rows")
    if rows is not None:
        magnitude = _tpn()._kv_rows(magnitude, rows)
    scale = (magnitude / norm).view(1, -1)
    base = _pad_mm_copy(out if bias is None else out - bias.to(out.dtype))
    update = _pad_mm_copy(F.linear(F.linear(x, A), B))
    return out + ((scale - 1) * base + scale * update * scaling)
