# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Another LoRA takes the tensors of one that leaves; shapes, names and addresses stay, so compiled code and recorded graphs stay valid."""

from __future__ import annotations

import copy
import math
import os
from typing import Any, Optional

SLOT_ENV = "UNSLOTH_DIFFUSION_LORA_SLOT"
_SHOWN_ATTR = "_unsloth_lora_slot_names"
_CHANGES_ATTR = "_unsloth_lora_changes"
_DIFFUSERS_CHANGES = ("_transformer_norm_layers", "_overwritten_params")
SCALES_ATTR = "_unsloth_pinned_lora_scales"
SIDE_ATTR = "_unsloth_pinned_lora_side"


class NoFit(ValueError):
    """The new LoRA needs a reload; nothing was written."""


def enabled() -> bool:
    return (os.environ.get(SLOT_ENV) or "").strip().lower() not in ("0", "off", "false", "no")


def count(pipe: Any) -> int:
    from .diffusion_lora_files import kron_names
    from .diffusion_lora_quant_merge import merged

    held = getattr(pipe, "__dict__", {})
    if (
        not enabled()
        or not held.get("_unsloth_loras_baked")
        or not held.get(SCALES_ATTR)
        or held.get(SIDE_ATTR)
        or merged(pipe)
        or kron_names(pipe)
        or _changed(pipe)
    ):
        return 0
    return len(held.get("_unsloth_loras") or ())


def shown(pipe: Any, name: str) -> str:
    return (getattr(pipe, "__dict__", {}).get(_SHOWN_ATTR) or {}).get(name, name)


def _layers(root: Any) -> dict:
    return {
        n.replace("_orig_mod.", "").removesuffix(".inner"): m
        for n, m in root.named_modules()
        # own attributes only: PadToMinM hands out those of its inner layer
        if "lora_A" in m._modules and isinstance(m.__dict__.get("scaling"), dict)
    }


def _plain(layer: Any, name: str) -> bool:
    return (
        name in layer.lora_B
        and not (getattr(layer, "use_dora", None) or {}).get(name)
        and not (getattr(layer, "lora_bias", None) or {}).get(name)
        and layer.lora_B[name].bias is None
    )


def _empty_copy(root: Any) -> Any:
    """The denoiser as its class builds it, each weight a zero expanded to its shape: PEFT loads no factor onto meta weights."""
    import torch

    root = getattr(root, "_orig_mod", root)
    with torch.device("meta"):
        out = type(root).from_config(root.config)
    for m in out.modules():
        for name, value in list(m._parameters.items()):
            if value is not None:
                zero = torch.zeros((), dtype = value.dtype).expand(value.shape)
                m._parameters[name] = torch.nn.Parameter(zero, requires_grad = False)
    return out


def _read(pipe: Any, path: str, family: Optional[str]) -> dict:
    import torch

    from . import diffusion_lora_files as lora_files
    from .diffusion_lora import _TEXT_ENCODER_KEY_RE
    from .diffusion_transformer_quant import denoiser_modules

    if any(_TEXT_ENCODER_KEY_RE.match(k) for k in lora_files._source_keys(path)):
        raise NoFit("it also changes the text encoder")
    bare = copy.copy(pipe)
    for name, value in list(vars(pipe).items()):
        if isinstance(value, torch.nn.Module):
            object.__setattr__(bare, name, None)
    roots = {}
    for attr, root in denoiser_modules(pipe):
        roots[attr] = _empty_copy(root)
        object.__setattr__(bare, attr, roots[attr])
    before = set(vars(bare))
    lora_files.load_adapter(bare, path, "new", family)
    lora_files.set_adapter_weights(bare, ["new"], [1.0])
    if set(vars(bare)) - before:
        raise NoFit("it holds more than LoRA factors")
    out = {}
    for attr, root in roots.items():
        out[attr] = {}
        for name, layer in _layers(root).items():
            if "new" not in layer.lora_A or not _plain(layer, "new"):
                raise NoFit(f"{name} is no plain LoRA layer")
            a, b = layer.lora_A["new"].weight.detach(), layer.lora_B["new"].weight.detach()
            rank = layer.r["new"]
            rslora = (getattr(layer, "use_rslora", None) or {}).get("new")
            out[attr][name] = (a, b, (layer.lora_alpha["new"], math.sqrt(rank) if rslora else rank))
    if not any(out.values()):
        raise NoFit("no layer of this model")
    return out


def _padded(value: Any, like: Any, dim: int) -> Any:
    import torch

    out = torch.zeros(like.shape, dtype = like.dtype)
    out.narrow(dim, 0, value.shape[dim]).copy_(value)
    return out


def _fitted(live: dict, new: dict, slot: str) -> list:
    mine = {name: layer for name, layer in live.items() if slot in layer.lora_A}
    if set(new) - set(mine):
        raise NoFit("it changes layers that the loaded one does not")
    out = []
    for name, layer in mine.items():
        if not _plain(layer, slot):
            raise NoFit(f"{name} is no plain LoRA layer")
        old_a, old_b = layer.lora_A[slot].weight, layer.lora_B[slot].weight
        if old_a.is_meta or old_b.is_meta:
            raise NoFit(f"{name} is not in memory")
        a, b, base = new.get(name) or (old_a[:0], old_b[:, :0], (1.0, 1))
        if a.shape[0] > old_a.shape[0]:
            raise NoFit(f"its rank is {a.shape[0]}, the loaded one has {old_a.shape[0]}")
        if a.shape[1:] != old_a.shape[1:] or (b.shape[0], *b.shape[2:]) != (
            old_b.shape[0],
            *old_b.shape[2:],
        ):
            raise NoFit(f"{name} has another shape")
        out.append((layer, _padded(a, old_a, 0), _padded(b, old_b, 1), base, a.shape[0]))
    return out


def _changed(pipe: Any) -> bool:
    from .diffusion_transformer_quant import denoiser_modules
    return bool(vars(pipe).get(_CHANGES_ATTR)) or any(
        getattr(root, attr, None)
        for _name, root in denoiser_modules(pipe)
        for attr in _DIFFUSERS_CHANGES
    )


def plan(
    pipe: Any, files: dict, slots: list, weights: dict, family: Optional[str], check: Any
) -> list:
    from . import diffusion_int8_lora_columns as columns
    from .diffusion_transformer_quant import denoiser_modules

    if _changed(pipe):
        raise NoFit("a loaded one also changes norms or biases")
    live = {attr: _layers(root) for attr, root in denoiser_modules(pipe)}
    free, out = list(slots), []
    for path in files:
        check()
        new, why = _read(pipe, path, family), NoFit("no LoRA of the loaded set leaves")
        for slot in free:
            try:
                fitted = {attr: _fitted(live[attr], new[attr], slot) for attr in live}
            except NoFit as exc:
                why = exc
                continue
            out.append((slot, fitted))
            free.remove(slot)
            weights = {**weights, slot: files[path]}
            break
        else:
            raise why
    for attr, root in denoiser_modules(pipe):
        new = {
            (id(layer), slot): (a, b, float(alpha / div), rank)
            for slot, fitted in out
            for layer, a, b, (alpha, div), rank in fitted[attr]
        }
        if not columns.can_take(root, new, weights):
            raise NoFit("the loaded one has too few INT8 columns")
    return out


def _sync() -> None:
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _put_layers(put: Any, rows: list) -> dict:
    out = {}
    for slot, layer, a, b, base, used in rows:
        put(layer.lora_A[slot].weight, a)
        put(layer.lora_B[slot].weight, b)
        rslora = (getattr(layer, "use_rslora", None) or {}).get(slot)
        rank = layer.r[slot]
        alpha, div = base
        layer.lora_alpha[slot] = float(alpha / div) * (math.sqrt(rank) if rslora else rank)
        out[id(layer), slot] = base, used
    return out


def write(pipe: Any, planned: list, weights: dict) -> dict:
    import torch

    from . import diffusion_int8_lora_columns as columns
    from .diffusion_transformer_quant import denoiser_modules
    from .video_lora_diffs import every_copy

    bases: dict = {}
    # inference mode: host copies rebuilt during a render are inference tensors, read-only outside it
    with torch.inference_mode():
        _sync()
        for attr, root in denoiser_modules(pipe):
            swapped = _put_layers(
                every_copy(root), [(slot, *row) for slot, fitted in planned for row in fitted[attr]]
            )
            bases.update({key: base for key, (base, _rows) in swapped.items()})
            columns.refit(root, {key: rows for key, (_base, rows) in swapped.items()}, weights)
        _sync()
    return bases


def write_copy(source: Any, twin: Any, planned: list, weights: dict) -> bool:
    """What ``write`` put into the denoiser, for its copy on another card; strengths follow by themselves. False: nothing written."""
    import torch

    from . import diffusion_int8_lora_columns as columns
    from .video_lora_diffs import every_copy

    names, theirs = {id(m): n for n, m in _layers(source).items()}, _layers(twin)
    rows = []
    for slot, fitted in planned:
        for layer, *new in (row for part in fitted.values() for row in part):
            mine = theirs.get(names.get(id(layer)))
            if mine is None or slot not in mine.lora_A:
                return False
            if any(
                getattr(mine, side)[slot].weight.shape != getattr(layer, side)[slot].weight.shape
                for side in ("lora_A", "lora_B")
            ):
                return False
            rows.append((slot, mine, *new))
    if [g.width for g in columns._groups(source)] != [g.width for g in columns._groups(twin)]:
        new = {
            (id(mine), slot): (a, b, float(alpha / div), rank)
            for slot, mine, a, b, (alpha, div), rank in rows
        }
        if not columns.can_take(twin, new, weights):
            return False
    with torch.inference_mode():
        _sync()
        swapped = _put_layers(every_copy(twin), rows)
        columns.refit(twin, {key: rank for key, (_base, rank) in swapped.items()}, weights)
        _sync()
    return True
