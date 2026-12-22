# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Lend part of a resident MiniMax-H3-Image model's GPU memory to the prompt enhancer, then take it back.

Whole members move: encoder layers first (idle until the next encode), then DiT blocks, last ones first, then the encoder's
embedding and vision tower, then the denoiser's other parts (a 12 GB card needs those too). Tensors keep their identity and only their storage is swapped, as block streaming does every
step, so the int8 routes stay valid. The VAE never moves: its tile graphs record addresses. The caller holds the
generation lock from ``lend`` until ``take_back`` returns."""

from __future__ import annotations

import gc
import time
from typing import Any, Callable, Optional

from loggers import get_logger

logger = get_logger(__name__)

_HOST_ATTR = "_unsloth_h3_lend_host"


def _map(tensor: Any, fn: Callable) -> Any:
    """``tensor`` rebuilt over ``fn`` of each plain tensor inside it (a wrapper subclass keeps its type)."""
    from .diffusion_offload_prefetch import _inner

    inner = _inner(tensor)
    if not inner:
        return fn(tensor)
    _names, ctx = tensor.__tensor_flatten__()
    return type(tensor).__tensor_unflatten__(
        {name: _map(x, fn) for name, x in inner}, ctx, tensor.size(), tensor.stride()
    )


def _tensors(module: Any) -> list:
    seen, out = set(), []
    for owner in module.modules():
        for table in (owner._parameters, owner._buffers):
            for tensor in table.values():
                if tensor is not None and id(tensor) not in seen:
                    seen.add(id(tensor))
                    out.append(tensor)
    return out


def _leaves(module: Any) -> list:
    from .diffusion_offload_prefetch import _plain_leaves
    return [leaf for tensor in _tensors(module) for leaf in _plain_leaves(tensor)]


def _bytes_on(module: Any, device_type: str) -> int:
    seen: dict = {}
    for leaf in _leaves(module):
        if leaf.device.type != device_type:
            return 0  # streamed or parked: already on the host between renders
        storage = leaf.untyped_storage()
        seen[storage.data_ptr()] = storage.nbytes()
    return sum(seen.values())


def _parked(module: Any) -> bool:
    from .diffusion_minimax_h3_image import PARKED_ATTR
    return any(PARKED_ATTR in sub.__dict__ for sub in module.modules())


def lendable(pipe: Any, device_type: str) -> list:
    """(label, module, bytes) of every member wholly on the device, in the order it is lent."""
    encoder = getattr(getattr(pipe, "text_encoder", None), "model", None)
    language = getattr(encoder, "language_model", None)
    dit = getattr(pipe, "transformer", None)
    order = [("te", m) for m in reversed(list(getattr(language, "layers", None) or ()))]
    order += [("dit", m) for m in reversed(list(getattr(dit, "transformer_blocks", None) or ()))]
    order += [
        ("te_embed", getattr(language, "embed_tokens", None)),
        ("te_vision", getattr(encoder, "visual", None)),
    ]
    order += [
        ("dit_rest", m)
        for name, m in (dit.named_children() if dit is not None else ())
        if name != "transformer_blocks"
    ]
    out = []
    for label, module in order:
        if module is None or _parked(module):
            continue
        size = _bytes_on(module, device_type)
        if size:
            out.append((label, module, size))
    return out


class Loan:
    """``keep_host``: the pinned host copies stay for the next prompt, which then only swaps pointers on the way out."""

    def __init__(self, pipe: Any, device: Any, *, keep_host: bool, free_bytes: Callable) -> None:
        import torch

        self.pipe = pipe
        self.device = torch.device(device)
        self.keep_host = keep_host
        self.free_bytes = free_bytes
        self.members: list = []
        self.stats: dict = {}

    def _host_of(self, tensor: Any) -> Any:
        import torch

        if not self.keep_host:
            return _map(tensor.detach(), lambda x: x.to("cpu"))
        store = self.pipe.__dict__.setdefault(_HOST_ATTR, {})
        held = store.get(id(tensor))
        if held is None:

            def pinned(x: Any) -> Any:
                host = torch.empty(x.shape, dtype = x.dtype, pin_memory = self.device.type == "cuda")
                return host.copy_(x)

            held = store[id(tensor)] = (tensor, _map(tensor.detach(), pinned))
        return _map(held[1], lambda x: x)

    def _swap(self, tensor: Any, source: Any) -> None:
        from .diffusion_minimax_h3_image import _point
        if not _point(tensor, source):
            raise RuntimeError(
                "a weight of the image model cannot be moved (torch refused the swap)"
            )

    def lend(self, need_bytes: int) -> int:
        """Move members to the host until ``need_bytes`` are free; returns the free bytes reached."""
        start = time.perf_counter()
        self._empty()
        free = first = self.free_bytes()
        self.stats["free_before_mib"] = free >> 20
        moved = 0
        try:
            for label, module, size in (
                lendable(self.pipe, self.device.type) if free < need_bytes else ()
            ):
                if first + moved >= need_bytes:
                    self._empty()
                    free = self.free_bytes()
                    if free >= need_bytes:
                        break
                    first = free - moved
                self.members.append((label, module))
                for tensor in _tensors(module):
                    self._swap(tensor, self._host_of(tensor))
                moved += size
            self._empty()
            free = self.free_bytes()
        except BaseException:
            self.take_back()
            raise
        labels = [label for label, _m in self.members]
        self.stats.update(
            lend_s = round(time.perf_counter() - start, 3),
            lent_mib = moved >> 20,
            free_mib = free >> 20,
            lent = {label: labels.count(label) for label in dict.fromkeys(labels)},
        )
        return free

    def take_back(self) -> None:
        start = time.perf_counter()
        members, self.members = self.members, []
        for position, (label, module) in enumerate(reversed(members)):
            try:
                for tensor in _tensors(module):
                    self._swap(
                        tensor,
                        _map(tensor.detach(), lambda x: x.to(self.device, non_blocking = True)),
                    )
            except BaseException:
                self.members = members[: len(members) - position]  # a retry finishes the rest
                raise
        self._sync()
        self.stats["take_back_s"] = round(time.perf_counter() - start, 3)

    def _sync(self) -> None:
        import torch
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _empty(self) -> None:
        from .diffusion_minimax_h3_image import _empty_cache

        self._sync()
        gc.collect()
        _empty_cache()
