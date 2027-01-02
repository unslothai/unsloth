# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

from dataclasses import replace
from typing import Any, Callable, Optional

_MIB_PER_GB = 1000.0**3 / 2**20
# Their loaders do not convert the weights, or have a RAM rule of their own.
_OWN_RULE = ("flux.3", "minimax-h3-image", "ideogram-4")
# Their GGUF loads skip the check, as the loaders of diffusion.load_pipeline do.
_GGUF_UNCHECKED = ("anima", "krea-2")
# The smallest download that also edits pictures.
_SMALL_MODEL = "black-forest-labs/FLUX.2-klein-4B"
# The families that may leave PyTorch, with their largest Q4_K_M file: an offer knows no file yet. Not Qwen-Image: with a
# 16 GB card the engine left under 2 GB of RAM, in a PC with 16 GB and with 24 GB.
_Q4_MIB = {
    "flux.1": 7103,
    "flux.1-kontext": 7103,
    "flux.2-klein": 5635,
    "z-image": 3671,
}
_Q4_KLEIN_4B_MIB = 2483
_KLEIN_9B_Q8_ENCODER_MIB = 8306
_DESKTOP_MIB = 1024
# RAM above the weights that the engine keeps there, with Studio itself: 1,527 MiB for FLUX.2 klein 9B, 1,563 for FLUX.1.
_ENGINE_RAM_MIB = 1536


def converts_in_ram(target: Any) -> bool:
    # First: an install without PyTorch asks too.
    if getattr(target, "backend", None) != "rocm":
        return False
    import torch

    from .host_pinning import rocm_is_integrated

    return getattr(target, "dtype", None) in (
        torch.float16,
        torch.float32,
    ) and not rocm_is_integrated(getattr(target, "torch_device", None))


def _checked(fam: Any, gguf: bool) -> bool:
    from .diffusion_engine_router import native_gguf_only

    name = str(getattr(fam, "name", "") or "")
    if name.startswith(_OWN_RULE) or getattr(fam, "denoiser_attr", "transformer") != "transformer":
        return False
    return not gguf or not (name in _GGUF_UNCHECKED or native_gguf_only(fam, "gguf"))


def _replaced(fam: Any, base: str, target: Any, text_encoder_quant: Optional[str]) -> set:
    from .diffusion_precision import resolve_te_quant_request
    from .diffusion_te_prequant import te_prequant_sources_for_base

    mode, _ = resolve_te_quant_request(text_encoder_quant, getattr(fam, "te_quant_auto", None))
    return set(te_prequant_sources_for_base(fam, base, te_quant_mode = mode, target = target))


def _replaceable(fam: Any, target: Any, text_encoder_quant: Optional[str]) -> set:
    """As _replaced where RAM is short: the INT8 encoder is picked by the RAM that is free right now."""
    from .diffusion_precision import te_quant_is_auto
    from .diffusion_te_prequant import _fp16_family_target, _te_int8_switch

    auto = te_quant_is_auto(text_encoder_quant) and _te_int8_switch(fam) is not False
    return {"text_encoder"} if auto and _fp16_family_target(fam, target) else set()


def _refusal(stored: dict, dtype: Any, total: Optional[int], room: Optional[int]) -> Optional[str]:
    from .diffusion_small_host import decide_small_host
    return decide_small_host(
        stored,
        dtype,
        device = "rocm",
        host_total_mib = total,
        host_available_mib = room,
        refuse_when_ineligible = True,
    ).refuse


def table_refusal(
    fam: Any,
    base: str,
    target: Any,
    *,
    gguf: bool,
    total_mib: Optional[int],
    room_mib: Optional[int],
    text_encoder_quant: Optional[str] = None,
) -> Optional[str]:
    import torch

    from .diffusion_auto_policy import family_bf16_components_gb
    from .diffusion_fp16_guard import fp16_promotes_to_fp32
    from .diffusion_small_host import StoredComponent

    table = family_bf16_components_gb(fam, base)
    if not table or not converts_in_ram(target) or not _checked(fam, gguf):
        return None
    left_out = _replaceable(fam, target, text_encoder_quant) | ({"transformer"} if gguf else set())
    stored = {
        name: StoredComponent(name, int(gb * _MIB_PER_GB), "bfloat16")
        for name, gb in zip(("transformer", "text_encoder"), table)
        if name not in left_out
    }
    dtype = torch.float32 if fp16_promotes_to_fp32(fam) else target.dtype
    return _refusal(stored, dtype, total_mib, room_mib)


def engine_draws(
    fam: Any,
    base: str,
    target: Any,
    gguf_mib: Optional[int] = None,
) -> bool:
    """Whether the engine without PyTorch takes a GGUF that PyTorch refuses on this PC.

    By the RAM of the PC, not the free RAM: the same file then gets the same engine at every load. The denoiser has to
    fit the card. What the card gives up between encoding, steps and decode waits in RAM: the larger of text encoder and
    denoiser, or both where the card cannot hold the encoder."""
    from utils.host_memory import ram_for_a_load_mib

    from . import diffusion_memory as memory
    from .diffusion_families import family_sd_cpp_supported, sd_cpp_text_encoders_for
    from .diffusion_small_host import _capped, _host_ram_limit_mib
    from .mac_native_route import (
        _ENGINE_COMPUTE_MIB,
        _ENGINE_GPU_MARGIN_MIB,
        _windows_encoder_mib,
        radeon_engine_allowed,
    )

    if fam is None or fam.name not in _Q4_MIB or not converts_in_ram(target):
        return False
    if not family_sd_cpp_supported(fam):
        return False
    total = _capped(memory._host_ram_capacity_mib(), _host_ram_limit_mib())
    asked = {"gguf": True, "total_mib": total, "room_mib": ram_for_a_load_mib(total)}
    if table_refusal(fam, base, target, **asked) is None or not radeon_engine_allowed():
        return False
    if gguf_mib is None:
        klein_4b = fam.name == "flux.2-klein" and "9b" not in base.lower()
        gguf_mib = _Q4_KLEIN_4B_MIB if klein_4b else _Q4_MIB[fam.name]
    card = memory.snapshot_device_memory(target).total_mib
    encoder = _windows_encoder_mib(fam, base)
    if sd_cpp_text_encoders_for(fam, base)[0][1] == "Qwen3-8B-Q8_0.gguf":
        encoder = _KLEIN_9B_Q8_ENCODER_MIB
    if not card or encoder is None:
        return False
    on_card = card - _DESKTOP_MIB - _ENGINE_COMPUTE_MIB - _ENGINE_GPU_MARGIN_MIB
    kept = max(gguf_mib, encoder) if encoder <= on_card else gguf_mib + encoder
    return gguf_mib <= on_card and kept + _ENGINE_RAM_MIB <= asked["room_mib"]


def refusal_before_download(
    fam: Any,
    base: str,
    target: Any,
    *,
    gguf: bool,
    outgoing_mib: int,
    converted: Callable[[str], tuple],
    text_encoder_quant: Optional[str] = None,
    hf_token: Optional[str] = None,
    allow_hub: bool = True,
) -> Optional[str]:
    import torch
    from utils.hf_cache_settings import active_hf_hub_cache
    from utils.host_memory import ram_for_a_load_mib

    from .diffusion_auto_policy import family_bf16_components_gb
    from .diffusion_comfy_components import TEXT_ENCODER_COMPONENTS
    from .diffusion_component_sizes import component_sizes
    from .diffusion_families import detect_family, prefer_ungated_mirror
    from .diffusion_small_host import (
        INT8_DENOISER_NAMES,
        StoredComponent,
        dtype_of_tag,
        host_ram_mib,
        small_host_components,
    )

    if not converts_in_ram(target) or not _checked(fam, gguf):
        return None
    total, free = host_ram_mib()
    room = ram_for_a_load_mib(total, (free or 0) + outgoing_mib)
    asked = {"gguf": gguf, "text_encoder_quant": text_encoder_quant}
    if (
        family_bf16_components_gb(fam, base)
        and table_refusal(fam, base, target, total_mib = total, room_mib = room, **asked) is None
    ):
        return None
    fetched = prefer_ungated_mirror(base, hf_token) or base
    sizes = component_sizes(
        fetched,
        components = (*(() if gguf else INT8_DENOISER_NAMES), *TEXT_ENCODER_COMPONENTS),
        allow_hub = allow_hub,
        cache_dir = active_hf_hub_cache(),
        token = hf_token,
    )
    stored = {
        name: StoredComponent(
            name,
            size.stored_bytes >> 20,
            dtype_of_tag(max(size.bytes_by_dtype, key = lambda row: row[1])[0]),
        )
        for name, size in (sizes.components if sizes else {}).items()
        if size.bytes_by_dtype
    }
    supplied = _replaced(fam, base, target, text_encoder_quant) | set(converted(fetched))
    refusal = _refusal(small_host_components(stored, supplied), target.dtype, total, room)
    if refusal is None:
        return None

    def gguf_loads(fam: Any, base: str, target: Any) -> bool:
        ram = {"gguf": True, "total_mib": total, "room_mib": room}
        return table_refusal(fam, base, target, **ram) is None or engine_draws(fam, base, target)

    if not gguf and gguf_loads(fam, base, target):
        return refusal
    small = replace(target, dtype = torch.float16)
    if not gguf_loads(detect_family(_SMALL_MODEL), _SMALL_MODEL, small):
        return refusal
    return refusal.replace("pick a smaller or GGUF model", "pick FLUX.2 klein 4B as GGUF")
