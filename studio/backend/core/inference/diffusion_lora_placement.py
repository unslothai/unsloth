# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Holds back diffusers' rebuild of the offload groups on a LoRA change: it would put every resident block in RAM.

The groups keep the base weights only (``_narrow``), the adapters stay on the card. Without room there they stream
in the groups of their blocks (``_stream_along``).
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import os
from typing import Any, Iterator

from loggers import get_logger

from .diffusion_lora_memory import KEPT_ATTR

logger = get_logger(__name__)

KEEP_ENV = "UNSLOTH_DIFFUSION_LORA_KEEP_PLACEMENT"
STATE_ATTR = "_unsloth_lora_placement"
WHOLE_ATTR = "_unsloth_whole_modules"  # a narrowed group's modules, for readers that match blocks
_REAPPLY = "_maybe_remove_and_reapply_group_offloading"
_held: contextvars.ContextVar = contextvars.ContextVar("lora_placement_held", default = frozenset())


def enabled() -> bool:
    return (os.environ.get(KEEP_ENV) or "").strip().lower() not in ("0", "off", "false", "no")


def group_modules(group: Any) -> list:
    return getattr(group, WHOLE_ATTR, None) or getattr(group, "modules", None) or []


def _hold_reapply() -> Any:
    from diffusers.hooks import group_offloading as go
    from diffusers.loaders import peft as peft_loader

    stock = getattr(go, _REAPPLY)
    if not hasattr(stock, "_unsloth_stock"):
        original = stock

        @functools.wraps(original)
        def reapply(module: Any) -> None:
            if id(module) not in _held.get():
                original(module)

        reapply._unsloth_stock = original
        setattr(go, _REAPPLY, reapply)
        stock = reapply
    if hasattr(peft_loader, _REAPPLY):
        setattr(peft_loader, _REAPPLY, stock)
    return stock._unsloth_stock


def _tensors(module: Any) -> list:
    return [*module.parameters(), *module.buffers()]


def _by_block(module: Any) -> bool:
    from diffusers.hooks import group_offloading as go

    hook = go._get_top_level_group_offload_hook(module)
    kind = getattr(getattr(hook, "config", None), "offload_type", None)
    return getattr(kind, "value", kind) == "block_level"


def _narrow(group: Any, base: dict) -> None:
    from .diffusion_offload_prefetch import _group_tensors
    if WHOLE_ATTR not in group.__dict__:
        tensors = [t for t in _group_tensors(group) if id(t) in base]
        group.__dict__[WHOLE_ATTR] = list(group.modules)
        group._unsloth_whole_tensors = (group.parameters, group.buffers)
        group.modules, group.parameters, group.buffers = [], tensors, []


def _widen(group: Any) -> None:
    whole = group.__dict__.pop(WHOLE_ATTR, None)
    if whole is not None:
        group.modules = whole
        group.parameters, group.buffers = group.__dict__.pop("_unsloth_whole_tensors")


def _host_copies(group: Any) -> list:
    from .diffusion_memory import TOP_GROUP_HOST_ATTR
    maps = (getattr(group, "cpu_param_dict", None), getattr(group, TOP_GROUP_HOST_ATTR, None))
    return [m for m in maps if isinstance(m, dict) and m]


def _streams_along(groups: list) -> bool:
    """A block still on the card, or with no copies to add to, needs the rebuild."""
    from .diffusion_offload_prefetch import _group_tensors
    return all(
        not getattr(g, "_unsloth_resident", False)
        and (_host_copies(g) or getattr(g, "stream", None) is None or not _group_tensors(g))
        for g in groups
    )


def _stream_along(module: Any, groups: list, base: dict, new: list) -> None:
    """The adapters move with the block they belong to, so the block's own copies and prefetch stay."""
    from .diffusion_offload_prefetch import _BG_PIN_ATTR, _group_tensors, _pin_or_pageable

    outside = {id(t): t for t in new}
    for group in groups:
        _widen(group)
        pinner = getattr(group, _BG_PIN_ATTR, None)
        if pinner is not None:
            pinner.wait(group)
        # A paused pass pins the block's own weights later.
        waits = pinner is not None and pinner.pace.paused
        copies = _host_copies(group)
        for t in _group_tensors(group):
            if id(t) in base:
                continue
            outside.pop(id(t), None)
            t.data = t.data.to(group.offload_device)
            for copy in copies:
                if waits or next(iter(copy.values())).is_pinned():
                    t.data = _pin_or_pageable(t.data)
                copy[t] = (
                    t.data
                )  # the same memory: a LoKr strength is written into the layer's tensor
    # an embedder's group holds the layer the adapter now wraps, not the adapter: a few MiB, they stay on the card
    for t in outside.values():
        t.data = t.data.to(groups[0].onload_device)
    _resize_prefetch(module)


def _forget_adapters(module: Any, groups: list, base: dict) -> None:
    for group in groups:
        for copy in _host_copies(group):
            for t in [t for t in copy if id(t) not in base]:
                del copy[t]
        _narrow(group, base)  # a restore must not price and move the adapters that came since
    _resize_prefetch(module)


def _resize_prefetch(module: Any) -> None:
    from .diffusion_offload_prefetch import (
        _group_nbytes,
        bump_placement_epoch,
        module_prefetcher,
    )

    pf = module_prefetcher(module)
    if pf is None:
        return
    nbytes = {gid: _group_nbytes(g) for gid, g in pf.by_id.items()}
    if nbytes == pf.nbytes:
        return
    grown = max(nbytes.values()) - max(pf.nbytes.values())
    pf.nbytes = nbytes
    pf.window += (pf.depth + 1) * grown
    if hasattr(pf, "_unsloth_base_window"):
        pf._unsloth_base_window += (pf._unsloth_base_depth + 1) * grown
    pf.disable_slots()  # carved for the tensors a block had before
    bump_placement_epoch()


def _dora_under_a_block_hook(module: Any, groups: list) -> bool:
    """DoRA reads the base weight outside the base layer's forward, where a hook on that layer has it off the card."""
    leaders = {id(g.offload_leader) for g in groups}
    return any(
        len(getattr(m, "lora_magnitude_vector", None) or ()) and id(m.base_layer) in leaders
        for m in module.modules()
    )


def _streamed(pipe: Any) -> dict:
    import torch

    from .diffusion_memory import _offload_groups
    from .diffusion_tp2 import is_installed as tp_installed

    components = getattr(pipe, "components", None)
    if not isinstance(components, dict) or tp_installed(getattr(pipe, "transformer", None)):
        return {}
    out: dict = {}
    for module in components.values():
        groups = _offload_groups(module) if isinstance(module, torch.nn.Module) else []
        if groups:
            out[id(module)] = (module, groups)
    cards = {str(g.onload_device) for _m, groups in out.values() for g in groups}
    disk = any(getattr(g, "offload_to_disk_path", None) for _m, gs in out.values() for g in gs)
    return {} if len(cards) != 1 or disk else out


@contextlib.contextmanager
def keep_placement(pipe: Any, **request: Any) -> Iterator[None]:
    """``request``: what ``price_kept_lora`` has to know about a render."""
    streamed: dict = {}
    state = pipe.__dict__.get(STATE_ATTR)
    # adapters that were there when the blocks were placed are in the groups: only a rebuild takes them out
    placed_with = state is None and getattr(pipe, "_unsloth_loras", None)
    if enabled() and not _held.get() and not placed_with:
        try:
            streamed = _streamed(pipe)
            stock = _hold_reapply() if streamed else None
        except Exception as exc:  # noqa: BLE001 - the stock rebuild is correct, only slow
            logger.warning("diffusion.lora: the placement is rebuilt for this LoRA (%s)", exc)
            streamed = {}
    if not streamed:
        yield
        return
    from .diffusion_lora_files import _lora_components

    if state is None:
        roots = {id(m): m for m in (*_lora_components(pipe), *(m for m, _g in streamed.values()))}
        state = {"base": {id(t): t for m in roots.values() for t in _tensors(m)}, "roots": roots}
        pipe.__dict__[STATE_ATTR] = state
    token = _held.set(frozenset(streamed))
    try:
        yield
    finally:
        _held.reset(token)
        _settle(pipe, state, streamed, stock, request)


def _settle(pipe: Any, state: dict, streamed: dict, stock: Any, request: dict) -> None:
    pipe.__dict__.pop(KEPT_ATTR, None)
    added = {}
    for key, module in state["roots"].items():
        new = [t for t in _tensors(module) if id(t) not in state["base"]]
        if new:
            added[key] = new
    for key in state.pop("along", ()):
        if key in streamed:
            _forget_adapters(*streamed[key], state["base"])
    restore = state.pop("restore", None)
    # groups diffusers built around an adapter hold its copies until they are built again
    again = state.pop("stock", ())
    by_stock: list = []
    try:
        if restore is not None:
            restore()
        for key, (module, groups) in streamed.items():
            if key in again or (
                key in added and (not _by_block(module) or _dora_under_a_block_hook(module, groups))
            ):
                by_stock.append(key)
            elif key not in added:
                for group in groups:
                    _widen(group)
        moves = {key: new for key, new in added.items() if key not in by_stock}
        for key in moves.keys() & streamed.keys():
            for group in streamed[key][1]:
                _narrow(group, state["base"])
        if moves and not _make_room(pipe, state, moves, request):
            along = moves.keys() & streamed.keys()
            if all(_streams_along(streamed[key][1]) for key in along):
                for key in along:
                    _stream_along(*streamed[key], state["base"], moves[key])
                state["along"] = along
            else:
                by_stock = list(streamed)
        else:
            for key in moves.keys() & streamed.keys():
                for t in moves[key]:
                    t.data = t.data.to(streamed[key][1][0].onload_device)
    except Exception as exc:  # noqa: BLE001
        logger.warning("diffusion.lora: the placement is rebuilt for this LoRA (%s)", exc)
        by_stock = list(streamed)
    state["stock"] = frozenset(by_stock)
    for key in by_stock:
        module, groups = streamed[key]
        for group in groups:
            _widen(group)
        stock(module)
    if len(by_stock) == len(streamed):
        state.pop("restore", None)  # it names groups the rebuild replaced
        pipe.__dict__.pop(KEPT_ATTR, None)
    if not added:
        pipe.__dict__.pop(STATE_ATTR, None)


def _make_room(pipe: Any, state: dict, moves: dict, request: dict) -> bool:
    from .diffusion_lora_memory import price_kept_lora
    from .diffusion_memory import (
        _HOST_DROPPED_ATTR,
        _PINNED_COPY_ATTR,
        _offload_groups,
        _storage_nbytes,
        release_resident_groups,
    )

    dropped = [
        g
        for m in pipe.components.values()
        if hasattr(m, "_unsloth_resident_room")
        for g in _offload_groups(m)
        if getattr(g, _HOST_DROPPED_ATTR, None)
    ]
    held = sum(sum(_storage_nbytes(t)) for new in moves.values() for t in new)
    pricing = price_kept_lora(pipe, [state["roots"][key] for key in moves], **request)
    need = -(-held // (1 << 20)) + pricing.mib
    parts = []
    for only in (True, False):
        part = release_resident_groups(pipe, need, logger, denoisers_only = only, reason = "the LoRA")
        if part is not None:
            parts.append(part)
            need -= int(getattr(part, "released_mib", 0))
        if need <= 0:
            break
    copied = [g for g in dropped if not getattr(g, _HOST_DROPPED_ATTR, None)]

    def restore() -> None:
        for part in reversed(parts):
            part()
        # the RAM copy made to stream a block goes again where the load had kept none
        for g in copied:
            if getattr(g, "_unsloth_resident", False) and g.cpu_param_dict:
                setattr(g, _HOST_DROPPED_ATTR, list(g.cpu_param_dict))
                setattr(g, _PINNED_COPY_ATTR, False)
                g.cpu_param_dict.clear()

    state["restore"] = restore
    if need <= 0:
        setattr(pipe, KEPT_ATTR, pricing)
    else:
        logger.info(
            "diffusion.lora: %d MiB short of keeping the LoRA on the card, it streams", need
        )
    return need <= 0
