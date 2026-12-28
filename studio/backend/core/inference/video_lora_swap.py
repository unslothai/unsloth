# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
from typing import Any, Callable, Iterable, Optional

from loggers import get_logger

from . import video_gguf_lora, video_lora, video_lora_diffs
from .diffusion_load_stop import raise_if_load_stopped

logger = get_logger(__name__)

SWAP_ENV = "UNSLOTH_VIDEO_LORA_SWAP"


class NoFit(ValueError):
    """The model has to load again for this selection; nothing was written."""


def packed(state: Any) -> bool:
    """LTX and Wan GGUFs keep their LoRAs beside the packed layers, as MiniMax-H3 keeps them beside its own."""
    return video_gguf_lora.supported(getattr(state, "family", None), getattr(state, "kind", None))


def offered(state: Any) -> bool:
    pipe = getattr(state, "pipe", None)
    return (
        (os.environ.get(SWAP_ENV) or "").strip().lower() not in ("0", "off", "false", "no")
        and (getattr(getattr(state, "family", None), "name", None) == "minimax-h3" or packed(state))
        and video_lora.strength_in_place(pipe)
    )


def _held(module: Any) -> dict:
    """A PadToMinM hands out the attributes of the layer inside it; only ``_modules`` tells them apart."""
    return {
        name: layer
        for name, layer in module.named_modules()
        if video_lora.SIDE_BRANCH_ADAPTER in layer._modules.get("lora_B", ())
    }


def _plan(module: Any, deltas: dict, label: str) -> tuple[dict, int, int]:
    held = _held(module)
    outside = sorted(set(deltas) - set(held))
    if outside:
        raise NoFit(f"it adapts {label} layers that the loaded one does not ({outside[0]})")
    more = new = 0
    for name, layer in held.items():
        a = layer.lora_A[video_lora.SIDE_BRANCH_ADAPTER]
        b = layer.lora_B[video_lora.SIDE_BRANCH_ADAPTER]
        if a.weight.is_meta or b.weight.is_meta or layer.merged:
            raise NoFit(f"{name} is not in memory")
        built = getattr(layer, video_lora.SIDE_BRANCH_DTYPE_ATTR, b.weight.dtype)
        if not a.weight.dtype == b.weight.dtype == built:
            raise NoFit(f"{name} was cast since the load")
        rank, old = sum(int(t[0].shape[0]) for t in deltas.get(name, ())) or 1, a.weight.shape[0]
        row = sum(p.numel() // old * p.element_size() for p in (*a.parameters(), b.weight))
        more += (rank - old) * row
        new += rank * row * (rank != old)
    return held, more, new


def _refresh_sizes(module: Any, residency: Any) -> None:
    from . import video_minimax_h3_residency as h3
    from .diffusion_offload_prefetch import _group_nbytes, module_prefetcher

    top, blocks = h3.h3_offload_groups(module)
    top_bytes = h3.group_payload_bytes(top) if top is not None else 0
    block_bytes = [h3.group_payload_bytes(g) for g in blocks]
    if residency is not None:
        residency.top_bytes, residency.block_bytes = top_bytes, block_bytes
    prefetcher = module_prefetcher(module)
    if prefetcher is not None:
        prefetcher.nbytes = {id(g): _group_nbytes(g) for g in prefetcher.groups}
        prefetcher.window = h3.h3_stream_prefetch_window(top_bytes, block_bytes)


def _refresh_packed_sizes(module: Any) -> None:
    from .diffusion_lora_placement import _resize_prefetch
    from .diffusion_memory import _group_nbytes, _offload_groups

    for group in _offload_groups(module):
        if getattr(group, "_unsloth_resident_bytes", 0):
            tied = getattr(group, "_unsloth_tied_groups", None) or ()
            group._unsloth_resident_bytes = sum(map(_group_nbytes, (group, *tied)))
    _resize_prefetch(module)


def _width(layer: Any) -> int:
    a = layer.lora_A[video_lora.SIDE_BRANCH_ADAPTER]
    return int(a.weight.shape[1]) + (a.bias is not None)


def _put(put: Any, layer: Any, a: Any, b: Any, *, idle: bool) -> None:
    adapter = video_lora.SIDE_BRANCH_ADAPTER
    la, lb, rank = layer.lora_A[adapter], layer.lora_B[adapter], int(a.shape[0])
    if la.bias is not None:
        a, bias = a[:, :-1], a[:, -1]
        put(la.bias, bias)
    put(la.weight, a)
    put(lb.weight, b)
    la.out_features = lb.in_features = layer.r[adapter] = layer.lora_alpha[adapter] = rank
    # torch before 2.12 skips a compiled block's size checks while these dicts look untouched, so rewrite them.
    for params in (la._parameters, lb._parameters):
        for name, param in list(params.items()):
            params[name] = None
            params[name] = param
    layer.__dict__["idle"] = idle


def prepare(
    module: Any,
    files: Iterable[tuple[str, float]],
    *,
    family: Optional[str],
    component: str,
    label: str = "denoiser",
    residency: Any = None,
    fits: Optional[Callable[[int], bool]] = None,
) -> Callable[[], int]:
    """Checks all, returns the function that writes; LoRA layers stay off until that one has returned."""
    import torch

    from .diffusion_cuda_graph import empty_cache_synced
    from .diffusion_memory import trim_host_heap_after_load
    from .diffusion_offload_prefetch import module_prefetcher
    from .diffusion_small_host import host_ram_mib
    from .video_minimax_h3_residency import (
        H3_REBUILD_KEEP_MIB,
        _compact_headroom_bytes,
        _host_empty_cache,
    )

    adapter = video_lora.SIDE_BRANCH_ADAPTER
    files, beside = list(files), family in video_gguf_lora.FAMILIES
    if family in video_gguf_lora.WAN_FAMILIES and (
        hasattr(module, video_lora_diffs.ORIGINALS_ATTR) or video_lora_diffs.read(files)
    ):
        raise NoFit("one of them also changes biases or norms")
    deltas = video_lora._side_branch_deltas(
        module, files, label = label, family = family, as_stored = True
    )
    held, more, grown = _plan(module, deltas, label)
    if getattr(module_prefetcher(module), "slot_of", None):
        raise NoFit("a recorded step holds the streamed blocks at fixed sizes")
    if (more > 0 or beside) and fits is not None and not fits(more):
        raise NoFit(
            f"with {more >> 20} MiB more than the loaded one it does not fit, or a load places the model better"
        )
    if grown:
        _compact_headroom_bytes(grown, getattr(residency, "host_yield", None), logger)
        free = host_ram_mib()[1]
        if free is not None and free - (grown >> 20) < H3_REBUILD_KEEP_MIB:
            raise NoFit(f"it needs {grown >> 20} MiB of RAM, {free} MiB are free")
    raise_if_load_stopped()

    def write() -> int:
        put = video_lora_diffs.every_place(module)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        if beside:
            new = (
                (m, *video_gguf_lora.factors(terms, held[m].lora_B[adapter].weight.dtype))
                for m, terms in deltas.items()
            )
        else:
            new = video_lora._layer_factors(module, deltas, family, component)
        for name, a, b in new:
            _put(put, held.pop(name), a, b, idle = False)
        for layer in held.values():
            a, b = torch.zeros(1, _width(layer)), torch.zeros(layer.out_features, 1)
            _put(put, layer, a, b, idle = True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            empty_cache_synced(torch)  # the old LoRA's card memory, as a load gives it back
        if beside:
            _refresh_packed_sizes(module)
        else:
            _refresh_sizes(module, residency)
        _host_empty_cache()
        trim_host_heap_after_load(logger)
        setattr(module, video_lora.SIDE_BRANCH_ATTR, len(deltas))
        video_lora.skip_side_branch_(module, off = False)
        return len(deltas)

    return write
