# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Reference edit: the VAE waits in pinned host memory between its reference encode and its decode.

An edit on a resident, hookless transformer that the activation guard finds short would otherwise hook the transformer
and stream part of it. Those hooks make the next text-to-image recompile, and the streaming can free that render's
CUDA graph memory. The VAE is idle for the whole denoise, so this request frees its weights instead. It parks after
``prepare_latents`` (the pipeline's only encode: the references, or their cached latents) and returns before the
next ``prepare_latents`` (a later chunk) or ``decode``, and at the end of the request. ``vae.encode`` is left alone
on purpose: an override there keys the reference latent cache and would make every edit re-encode. The host copy is
exact and its storage layout is kept, so pixels cannot change. Kill switch: UNSLOTH_DIFFUSION_EDIT_VAE_PARK=0."""

from __future__ import annotations

import os
import time
from dataclasses import replace
from typing import Any, Callable, Optional

from . import decode_layers

PARK_ENV = "UNSLOTH_DIFFUSION_EDIT_VAE_PARK"
LAYER = "edit_vae_park"
# One dict on the VAE (host copies, last freed MiB, off): never a scalar ``_unsloth_*`` attribute or an ``encode``
# override, which key the reference latent cache (diffusion_reference_cache._overrides) and would make it miss.
_STATE_ATTR = "_unsloth_vae_park"
# A park that frees less than this share of the VAE (something else holds its storage) gives no credit again.
_MIN_FREED_SHARE = 0.9

STATS = {
    "armed": 0,
    "parks": 0,
    "unparks": 0,
    "park_s": 0.0,
    "unpark_s": 0.0,
    "short_frees": 0,
    "host_copies": 0,
}


def disabled() -> bool:
    return (os.environ.get(PARK_ENV) or "").strip().lower() in ("0", "off", "false", "no")


def _slots(vae: Any) -> list:
    """``(module, kind, name, tensor)`` for every parameter and buffer slot; a tensor shared by two slots repeats."""
    out = []
    for module in vae.modules():
        for kind in ("_parameters", "_buffers"):
            for name, tensor in (getattr(module, kind, None) or {}).items():
                if tensor is not None:
                    out.append((module, kind, name, tensor))
    return out


def _state(vae: Any, create: bool = False) -> dict:
    own = getattr(vae, "__dict__", None)
    if own is None:
        return {}
    state = own.get(_STATE_ATTR)
    if state is None:
        state = {}
        if create:
            own[_STATE_ATTR] = state
    return state


def _plain(tensor: Any) -> bool:
    import torch
    return type(tensor) in (torch.Tensor, torch.nn.Parameter)


def parkable_mib(vae: Any, device: Any) -> int:
    """MiB the park frees from a CUDA ``device``, else 0 (see ``_parkable_bytes``)."""
    if vae is None or disabled() or _state(vae).get("off"):
        return 0
    try:
        import torch

        if torch.device(device).type != "cuda":
            return 0
        from .diffusion_vae_oom import _hooked

        if _hooked(vae):
            return 0
        total = _parkable_bytes(vae, device)
    except Exception:  # noqa: BLE001 - unreadable: no park
        return 0
    mib = total >> 20
    freed = _state(vae).get("freed")
    return min(mib, int(freed)) if freed is not None else mib


def _parkable_bytes(vae: Any, device: Any) -> int:
    """Bytes of ``vae``'s tensors when every one is a plain tensor on ``device`` that exactly covers its own storage
    (any memory format, so an ``empty_strided`` copy reproduces it), each storage owned by one tensor; else 0."""
    import torch

    dev = torch.device(device)
    owner: dict = {}
    total = 0
    for _module, _kind, _name, tensor in _slots(vae):
        if not _plain(tensor) or tensor.device.type != dev.type:
            return 0
        if dev.index is not None and tensor.device.index != dev.index:
            return 0
        storage = tensor.untyped_storage()
        key = storage.data_ptr()
        if key in owner:
            if owner[key] is not tensor:
                return 0  # two tensors over one storage: separate copies would split them
            continue
        if (
            tensor.storage_offset() != 0
            or storage.nbytes() != tensor.numel() * tensor.element_size()
        ):
            return 0
        owner[key] = tensor
        total += int(storage.nbytes())
    return total


def credited_memory(card: Any, mib: int) -> Any:
    """``card`` with ``mib`` more free, capped at the total."""
    free = getattr(card, "free_mib", None)
    if free is None or mib <= 0:
        return card
    free = int(free) + int(mib)
    total = getattr(card, "total_mib", None)
    if total is not None:
        free = min(free, int(total))
    return replace(card, free_mib = free)


def credit_fits(verdict_kwargs: dict, mib: int) -> bool:
    """The guard admits the request with ``mib`` credited for the denoise, and the VAE's own phases (the VAE on the
    card, no denoise activations) fit without the credit: priced as a text-to-image request of the same size."""
    from .diffusion_memory import (
        ACTIVATION_REFUSE,
        image_activation_verdict,
    )

    card = verdict_kwargs.get("device_memory")
    if mib <= 0 or card is None or getattr(card, "free_mib", None) is None:
        return False
    plain = {k: v for k, v in verdict_kwargs.items() if k != "logger"}
    plain.update(allow_oversized = False, env_override = False)
    credited = {**plain, "device_memory": credited_memory(card, mib)}
    if image_activation_verdict(**credited).action == ACTIVATION_REFUSE:
        return False
    vae_phase = {
        **plain,
        "condition_pixels": 0,
        "conditioned_denoise_mib": None,
        "controlnet": False,
    }
    return image_activation_verdict(**vae_phase).action != ACTIVATION_REFUSE


def _host_copies(vae: Any) -> Optional[dict]:
    """Pinned host copies keyed by storage pointer, made once per VAE and refreshed when a tensor changed."""
    import torch

    cache = _state(vae, create = True).setdefault("host", {})
    live = {}
    for _module, _kind, _name, tensor in _slots(vae):
        key = tensor.untyped_storage().data_ptr()
        if key in live:
            continue
        entry = cache.get(id(tensor))
        if (
            entry is None
            or entry[1] != tensor._version
            or entry[0].size() != tensor.size()
            or entry[0].stride() != tensor.stride()
            or entry[0].dtype != tensor.dtype
        ):
            host = torch.empty_strided(
                tensor.size(),
                tensor.stride(),
                dtype = tensor.dtype,
                device = "cpu",
                pin_memory = torch.cuda.is_available(),
            )
            host.copy_(tensor.detach())
            STATS["host_copies"] += 1
            entry = (host, tensor._version)
        live[key] = (tensor, entry)
    cache.clear()
    for tensor, entry in live.values():
        cache[id(tensor)] = entry
    return {key: entry[0] for key, (tensor, entry) in live.items()}


class _Park:
    def __init__(self, vae: Any, device: Any, logger: Any) -> None:
        import torch

        self.vae = vae
        self.device = torch.device(device)
        self.logger = logger
        self.parked: Optional[list] = None  # [(tensor, host copy)] while parked

    def park(self) -> None:
        if self.parked is not None:
            return
        import torch

        t0 = time.perf_counter()
        cuda = self.device.type == "cuda"
        before = torch.cuda.memory_allocated(self.device) if cuda else 0
        with torch.no_grad():
            hosts = _host_copies(self.vae)
            done: dict = {}
            parked = []
            for _module, _kind, _name, tensor in _slots(self.vae):
                if id(tensor) in done:
                    continue
                key = tensor.untyped_storage().data_ptr()
                host = hosts[key]
                done[id(tensor)] = True
                parked.append((tensor, host))
                tensor.data = host
        self.parked = parked
        want = sum(int(h.untyped_storage().nbytes()) for _t, h in parked) >> 20
        freed = (max(0, before - torch.cuda.memory_allocated(self.device)) >> 20) if cuda else want
        _state(self.vae, create = True)["freed"] = freed
        if want and freed < _MIN_FREED_SHARE * want:
            STATS["short_frees"] += 1
            # something else holds the VAE's storage: no credit for it again on this load
            _state(self.vae, create = True)["off"] = True
        STATS["parks"] += 1
        STATS["park_s"] += time.perf_counter() - t0
        if self.logger is not None:
            self.logger.info(
                "diffusion.memory: the VAE (%d MiB) waits on the host through this edit's denoise (%d MiB freed)",
                want,
                freed,
            )

    def unpark(self) -> None:
        parked = self.parked
        if not parked:
            self.parked = None
            return
        import torch

        t0 = time.perf_counter()
        with torch.no_grad():
            while parked:
                tensor, host = parked[0]
                # only a tensor still holding the host copy: an OOM recovery that moved the VAE since owns it
                if tensor.device.type == "cpu" and tensor.data_ptr() == host.data_ptr():
                    # a failed allocation or copy raises with this tensor still pending, so a retry can return it
                    dev = torch.empty_strided(
                        host.size(), host.stride(), dtype = host.dtype, device = self.device
                    )
                    dev.copy_(host, non_blocking = True)
                    tensor.data = dev
                parked.pop(0)
        self.parked = None
        STATS["unparks"] += 1
        STATS["unpark_s"] += time.perf_counter() - t0


def finish_pending(vae: Any) -> None:
    """Return the tensors a failed VAE return left on the host. Every request calls it before its placement checks,
    so no render runs on a VAE split across devices; it raises again while the card still has no room."""
    leftover = _state(vae).get("pending") if vae is not None else None
    if leftover is None:
        return
    leftover.unpark()
    _state(vae).pop("pending", None)


def arm(
    pipe: Any,
    vae: Any,
    device: Any,
    logger: Any = None,
) -> Optional[Callable[[], None]]:
    """Wrap ``pipe.prepare_latents`` (back first, park after it) and ``vae.decode`` (back first). Returns the
    restore that brings the VAE back and drops the wrappers, or None when nothing was armed."""
    if pipe is None or vae is None or not callable(getattr(pipe, "prepare_latents", None)):
        return None
    if not callable(getattr(vae, "decode", None)):
        return None
    finish_pending(vae)
    state = _Park(vae, device, logger)

    def make_prepare(inner: Callable, _layer: Any) -> Callable:
        def prepare_latents(*args: Any, **kwargs: Any) -> Any:
            state.unpark()
            out = inner(*args, **kwargs)
            state.park()
            return out

        return prepare_latents

    def make_back(inner: Callable, _layer: Any) -> Callable:
        def back_first(*args: Any, **kwargs: Any) -> Any:
            state.unpark()
            return inner(*args, **kwargs)

        return back_first

    layers = [decode_layers.wrap(pipe, "prepare_latents", LAYER, make_prepare)]
    try:
        layers.append(decode_layers.wrap(vae, "decode", LAYER, make_back))
    except Exception:
        for layer in reversed(layers):
            decode_layers.unwrap(layer)
        raise
    STATS["armed"] += 1

    def restore() -> None:
        try:
            state.unpark()
        except BaseException:
            # the tensors not yet returned stay pending on the VAE: the next request returns them before it runs
            _state(vae, create = True)["pending"] = state
            raise
        finally:
            for layer in reversed(layers):
                decode_layers.unwrap(layer)

    return restore


__all__ = [
    "LAYER",
    "PARK_ENV",
    "STATS",
    "arm",
    "credit_fits",
    "credited_memory",
    "disabled",
    "finish_pending",
    "parkable_mib",
]
