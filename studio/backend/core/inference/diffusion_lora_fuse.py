# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Folds an unchanged LoRA set into a resident dense denoiser's weights, and restores them bit-exactly before a change.

PEFT runs every adapted layer as ``base(x) + B(A(x)) * scale``: two extra GEMMs per layer on every step. Once the
same set renders twice, the second render folds ``B @ A * scale`` into the base weights (fp32 add, one rounding to the
weight dtype) and marks each layer merged, so PEFT's forward runs the base layer alone. The original weights are kept
on the card when it has ample room (a restore is then a device copy), else in host chunks (pinned on a discrete card,
only while the host keeps its RAM reserve), and copied back
before any change, so the weights-only fast path (``set_adapters``) runs on exactly the weights it would have seen
unfused. Opt in per load (``lora_fuse="on"``) or install-wide with UNSLOTH_DIFFUSION_LORA_FUSE=1: rounding the merged weight to bf16 lands further from an fp32
reference than PEFT's unfolded branch, and the restore copy costs a full set of adapted weights."""

from __future__ import annotations

import os
from typing import Any, Optional

from .diffusion_manual_cast import lora_compute_dtype

LORA_FUSE_ENV = "UNSLOTH_DIFFUSION_LORA_FUSE"
BACKUP_ENV = "UNSLOTH_DIFFUSION_LORA_FUSE_BACKUP"
HOST_GUARD_ENV = "UNSLOTH_DIFFUSION_LORA_FUSE_HOST_GUARD"
POW2_PACK_ENV = "UNSLOTH_DIFFUSION_LORA_FUSE_POW2_PACK"
_DEVICE_BACKUP_MIN_FREE = 8 << 30
_FUSED_ATTR = "_unsloth_lora_fused"
_ALIGN = 64
_CHUNK = 64 << 20  # a power of two: no rounding waste in the pinned host allocator
_PINNED_CHUNK = 512 << 20


LORA_FUSE_CHOICES = ("auto", "on", "off")
SOURCE_PER_LOAD = "per_load"
SOURCE_ENV = "env"
SOURCE_DEFAULT = "default"


def normalize_lora_fuse(value: Any) -> Optional[str]:
    """ "on" / "off", or None for auto (unset, "", "auto"); anything else raises."""
    if value is None:
        return None
    if isinstance(value, bool):
        return "on" if value else "off"
    text = str(value).strip().lower()
    if text in ("", "auto"):
        return None
    if text in ("on", "off"):
        return text
    raise ValueError(f"lora_fuse must be one of {', '.join(LORA_FUSE_CHOICES)}; got {value!r}")


def resolve(request: Any = None) -> tuple[bool, str]:
    """(fold allowed, source): per-load beats the env switch, which beats the default (off)."""
    choice = normalize_lora_fuse(request)
    if choice is not None:
        return choice == "on", SOURCE_PER_LOAD
    raw = (os.environ.get(LORA_FUSE_ENV) or "").strip().lower()
    if raw not in ("", "auto"):
        return raw in ("1", "on", "true", "yes"), SOURCE_ENV
    return False, SOURCE_DEFAULT


def enabled(request: Any = None) -> bool:
    """Off by default: measured on L4 and A100-40, PEFT's unfolded path is closer to an fp32 reference."""
    return resolve(request)[0]


def fused(pipe: Any) -> bool:
    return bool(getattr(pipe, _FUSED_ATTR, None))


def _moves_with_hooks(module: Any) -> bool:
    for sub in module.modules():
        if getattr(sub, "_hf_hook", None) is not None:
            return True
        hooks = getattr(getattr(sub, "_diffusers_hook", None), "hooks", None) or {}
        if any("offload" in str(key) for key in hooks):
            return True
    return False


def _on_card(module: Any) -> bool:
    devices = {t.device for t in (*module.parameters(), *module.buffers())}
    return len(devices) == 1 and next(iter(devices)).type not in ("cpu", "meta")


def group_fold_opted_in(request: Any = None) -> bool:
    return enabled(request)


def denoisers_resident(
    offload_policy: Any,
    memory_mode: Any,
    denoisers: list,
    request: Any = None,
) -> bool:
    """Folded weights must not move: group offload qualifies only if opted in and every denoiser is whole on the
    card, unhooked."""
    from .diffusion_memory import OFFLOAD_GROUP, OFFLOAD_NONE, keeps_denoiser_streamed

    if offload_policy == OFFLOAD_NONE:
        return True
    if offload_policy != OFFLOAD_GROUP or not denoisers or not group_fold_opted_in(request):
        return False
    if keeps_denoiser_streamed(memory_mode):
        return False
    return all(not _moves_with_hooks(m) and _on_card(m) for m in denoisers)


def _lora_layers(module: Any) -> list:
    return [
        m
        for m in module.modules()
        if hasattr(m, "lora_A")
        and hasattr(m, "get_base_layer")
        and callable(getattr(m, "get_delta_weight", None))
    ]


def _plan(denoisers: list) -> Optional[list]:
    """(layer, active adapters, base weight) per adapted layer, or None when any layer cannot fold exactly."""
    import torch

    plan = []
    for denoiser in denoisers:
        for layer in _lora_layers(denoiser):
            if getattr(layer, "merged", False) or getattr(layer, "disable_adapters", False):
                return None
            active = [
                a for a in (getattr(layer, "active_adapters", None) or ()) if a in layer.lora_A
            ]
            if not active:
                continue
            if any(
                (getattr(layer, "use_dora", {}) or {}).get(a)
                or (getattr(layer, "lora_bias", {}) or {}).get(a)
                for a in active
            ):
                return None  # DoRA / LoRA bias change more than the weight
            base = layer.get_base_layer()
            if lora_compute_dtype(base) is not None:
                return None  # manual cast: folding into bf16 storage would round the fp32 update
            weight = getattr(base, "weight", None)
            if (
                not isinstance(weight, torch.Tensor)
                or type(weight.data) is not torch.Tensor  # quantised / GGUF / torchao subclasses
                or not weight.is_floating_point()
                or weight.device.type == "meta"
            ):
                return None
            plan.append((layer, active, weight))
    return plan or None


def _delta_fp32(layer: Any, adapter: str) -> Any:
    """scale * (B @ A) in fp32 to skip PEFT's bf16 rounding; layout rules stay PEFT's."""
    import torch

    mods = [
        m
        for m in (layer.lora_A[adapter], layer.lora_B[adapter])
        if getattr(m, "weight", None) is not None
    ]
    saved = [m.weight.data for m in mods]
    try:
        for m in mods:
            m.weight.data = m.weight.data.float()
        with torch.no_grad():
            return layer.get_delta_weight(adapter).float()
    finally:
        for m, w in zip(mods, saved):
            m.weight.data = w


def fuse(
    pipe: Any,
    denoisers: list,
    logger: Any = None,
) -> bool:
    """Fold the active adapters into ``denoisers``' weights; True when they are folded (now or already)."""
    if fused(pipe):
        return True
    plan = _plan(denoisers)
    if plan is None:
        return False
    import torch

    from .lora_rounding import round_merged

    device = plan[0][2].device
    if any(w.device != device for _l, _a, w in plan):
        return False
    nbytes_list = [-(-w.numel() * w.element_size() // _ALIGN) * _ALIGN for _l, _a, w in plan]
    places, sizes = _layout(nbytes_list, pow2 = False)
    total = sum(sizes)
    on_device = _backup_on_device(device, total)
    pin = False if on_device else _host_backup_pinned(device)
    if pin and _pow2_pack_enabled():
        # pinned allocator rounds every block up to a power of two: charge what it really holds
        places, sizes = _layout(nbytes_list, pow2 = True)
        total = sum(sizes)
    if not on_device and not _host_backup_fits(total):
        if logger is not None:
            logger.info(
                "diffusion.lora_fuse: a %d MiB host backup would cut into the host RAM reserve, staying unfused",
                total >> 20,
            )
        return False
    try:
        if on_device:
            chunks = [torch.empty(n, dtype = torch.uint8, device = device) for n in sizes]
        else:
            chunks = [torch.empty(n, dtype = torch.uint8, pin_memory = pin) for n in sizes]
    except Exception:  # noqa: BLE001 - no room for the backup: stay unfused
        return False
    entries = []
    try:
        names = {
            id(m): n.replace("_orig_mod.", "") for d in denoisers for n, m in d.named_modules()
        }
        for (layer, active, weight), (ci, off) in zip(plan, places):
            nbytes = weight.numel() * weight.element_size()
            backup = chunks[ci][off : off + nbytes].view(weight.dtype).view(weight.shape)
            backup.copy_(weight.detach())
            delta = None
            for adapter in active:
                d = _delta_fp32(layer, adapter)
                delta = d if delta is None else delta + d
            with torch.no_grad():
                # W + scale * (B @ A) in fp32, rounded to the weight dtype once
                merged = weight.float() + delta
                weight.copy_(round_merged(merged, weight, weight.dtype, names[id(layer)]))
            layer.merged_adapters = list(active)
            entries.append((layer, weight, backup))
        _sync(device)
    except Exception as exc:  # noqa: BLE001 - put back what was folded, stay unfused
        _restore(entries)
        if logger is not None:
            logger.warning("diffusion.lora_fuse: fold failed, staying unfused: %s", exc)
        return False
    setattr(pipe, _FUSED_ATTR, {"entries": entries, "chunks": chunks})
    if logger is not None:
        logger.info(
            "diffusion.lora_fuse: folded the unchanged LoRA set into %d layers (%d MiB kept on the %s to restore)",
            len(entries),
            total >> 20,
            "card" if on_device else "host",
        )
    return True


def _pow2_pack_enabled() -> bool:
    return (os.environ.get(POW2_PACK_ENV) or "").strip().lower() not in ("0", "off", "false", "no")


def _layout(nbytes_list: list, pow2: bool) -> tuple:
    """(chunk, offset) per weight and chunk sizes. ``pow2``: largest-first into power-of-two chunks (pinned memory)."""
    places, sizes = [None] * len(nbytes_list), []
    if not pow2:
        used = _CHUNK
        for i, nbytes in enumerate(nbytes_list):
            if nbytes > _CHUNK:
                places[i] = (len(sizes), 0)
                sizes.append(nbytes)
                used = _CHUNK
                continue
            if used + nbytes > _CHUNK:
                sizes.append(_CHUNK)
                used = 0
            places[i] = (len(sizes) - 1, used)
            used += nbytes
        return places, sizes
    used = []
    for i in sorted(range(len(nbytes_list)), key = lambda j: -nbytes_list[j]):
        nbytes = nbytes_list[i]
        ci = next((c for c in range(len(sizes)) if used[c] + nbytes <= sizes[c]), None)
        if ci is None:
            ci = len(sizes)
            sizes.append(max(_PINNED_CHUNK, 1 << (nbytes - 1).bit_length()))
            used.append(0)
        places[i] = (ci, used[ci])
        used[ci] += nbytes
    return places, [1 << (u - 1).bit_length() for u in used]


def _restore(entries: list) -> None:
    import torch
    with torch.no_grad():
        for layer, weight, backup in entries:
            weight.copy_(backup)
            layer.merged_adapters = []
    if entries:
        _sync(entries[0][1].device)


def _backup_on_device(device: Any, nbytes: int) -> bool:
    """Keep the backup beside the weights (a restore is then a device copy, not a host upload) only when the card keeps
    max(8 GiB, a quarter of it) free after it; UNSLOTH_DIFFUSION_LORA_FUSE_BACKUP=host / device forces either."""
    mode = (os.environ.get(BACKUP_ENV) or "auto").strip().lower()
    if device.type != "cuda" or mode == "host":
        return False
    if mode == "device":
        return True
    try:
        import torch
        free, total = torch.cuda.mem_get_info(device)
    except Exception:  # noqa: BLE001 - unreadable: the host
        return False
    return int(free) - int(nbytes) >= max(_DEVICE_BACKUP_MIN_FREE, int(total) // 4)


def _host_guard_enabled() -> bool:
    return (os.environ.get(HOST_GUARD_ENV) or "").strip().lower() not in ("0", "off", "false", "no")


def _host_backup_pinned(device: Any) -> bool:
    """Pinned only on a discrete card: an integrated GPU's memory is this RAM (host_pinning)."""
    if device.type != "cuda":
        return False
    if not _host_guard_enabled():
        return True
    from .host_pinning import host_pinning_allowed

    return host_pinning_allowed(device)


def _host_backup_fits(nbytes: int) -> bool:
    """Leaves the small-host reserve of RAM free; an unreadable host keeps the allocation."""
    if not _host_guard_enabled():
        return True
    try:
        from .diffusion_small_host import host_ram_mib, host_reserve_mib
        total_mib, available_mib = host_ram_mib()
    except Exception:  # noqa: BLE001 - unreadable: keep the allocation
        return True
    if available_mib is None:
        return True
    return int(nbytes) + (host_reserve_mib(total_mib) << 20) <= int(available_mib) << 20


def _sync(device: Any) -> None:
    if device.type == "cuda":
        import torch
        torch.cuda.synchronize(device)


def unfuse(pipe: Any) -> bool:
    """Copy the original weights back (bit-exact) and run the adapters unfused again; True when anything was folded."""
    state = getattr(pipe, _FUSED_ATTR, None)
    if not state:
        return False
    try:
        _restore(state["entries"])
    finally:
        setattr(pipe, _FUSED_ATTR, None)
    return True
