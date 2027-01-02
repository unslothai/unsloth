# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The one rule for which builds of an image or video model this PC is offered, best first."""

from __future__ import annotations

import re
from contextlib import nullcontext
from functools import lru_cache
from typing import Any, NamedTuple, Optional

FAST_FP8 = "fast_fp8"
GGUF = "gguf"
FULL = "full"
CONVERTED = "converted"

_NOT_IN_LEAF = re.compile(r"-(?:gguf|fp8|diffusers)$", re.I)
_EIGHT_BIT = ("int8", "fp8", "mxfp8")
_CARDS = ("cuda", "rocm", "xpu")
_DESKTOP_MIB = 1024
_MIB_PER_GB = 1000.0**3 / 2**20
# Installed RAM less this, not the free RAM of the moment: the order must not change between two calls.
_RAM_IN_USE_MIB = 6656
# Q4_K_M and UD-Q4_K_XL files of our repositories: 0.29 to 0.38 of the 16-bit denoiser, most 0.31 to 0.33.
_GGUF_SHARE = 0.33
# The GGUF leads only where it reads at most this part of what the first build reads.
_GGUF_READS_AT_MOST = 2 / 3
_GGUF_GB = {"minimax-h3-image": 13.6}
# Without a measured peak of its own, a model takes that of the model it was made from.
_SAME_DENOISER = {"flux.1-kontext": "flux.1", "qwen-image-layered": "qwen-image"}
# Denoiser files that keep many layers in 16 bits, far above the planner's 0.55 of the 16-bit size.
_HOSTED_GB = {"qwen-image": 34.1, "flux.1": 15.2, "minimax-h3-image": 20.3}
# 16-bit GB of the modulation layers that diffusion_adaln_precompute runs once per picture: no step reads them.
_ONCE_PER_PICTURE_GB = {"qwen-image": 13.6, "flux.1": 6.5}
# Our GGUF repositories that no list of models shows.
_UNLISTED_GGUFS = (
    "unsloth/FLUX.2-dev-GGUF",
    "unsloth/FLUX.2-klein-base-9B-GGUF",
    "unsloth/FLUX.2-klein-base-4B-GGUF",
    "unsloth/Qwen-Image-Edit-GGUF",
    "unsloth/Qwen-Image-Edit-2509-GGUF",
    "unsloth/LTX-2-GGUF",
)
# Their 16-bit pipelines cannot be placed without a card.
_FULL_NEEDS_A_CARD = frozenset({"minimax-h3", "minimax-h3-image"})


class _Model(NamedTuple):
    family: Any
    video: bool
    base: str
    gguf: Optional[str]
    ids: tuple[str, ...]


def _leaf(repo: str) -> str:
    leaf = repo.rsplit("/", 1)[-1].lower()
    while (short := _NOT_IN_LEAF.sub("", leaf)) != leaf:
        leaf = short
    return leaf


@lru_cache(maxsize = 1)
def _models() -> tuple[_Model, ...]:
    from . import diffusion_families as images
    from . import video_families as videos
    from .media_catalog import _IMAGE_GGUFS

    found: dict[str, _Model] = {}

    def add(
        family: Any, video: bool, base: Optional[str], ggufs: dict[str, str], *ids: str
    ) -> None:
        if family is None or not base or base.lower() in found:
            return
        gguf = ggufs.get(_leaf(base))
        names = tuple(dict.fromkeys(x.lower() for x in (base, *ids, gguf) if x))
        found[base.lower()] = _Model(family, video, base, gguf, names)

    unlisted = {_leaf(repo): repo for repo in _UNLISTED_GGUFS}
    ggufs = unlisted | {_leaf(repo): repo for repo in _IMAGE_GGUFS}
    for vendor, mirror in images._MIRROR_PAIRS:
        add(images.detect_family(vendor), False, vendor, ggufs, mirror)
    for fam in images._FAMILIES:
        if images.family_selectable(fam):
            add(fam, False, fam.base_repo, ggufs)
    ggufs = unlisted | {_leaf(f.gguf_repo): f.gguf_repo for f in videos._FAMILIES if f.gguf_repo}
    for vendor, mirror in images._VIDEO_MIRROR_PAIRS:
        add(videos.detect_video_family(vendor), True, vendor, ggufs, mirror)
    for fam in videos._FAMILIES:
        add(fam, True, fam.base_repo, ggufs)
    return tuple(found.values())


def offered_ggufs(video: bool) -> tuple[str, ...]:
    """Every GGUF repository that a model is offered with, also where the installed diffusers lacks its pipeline."""
    from . import video_families as videos
    from .media_catalog import _IMAGE_GGUFS

    listed = [f.gguf_repo for f in videos._FAMILIES if f.gguf_repo] if video else _IMAGE_GGUFS
    offered = [m.gguf for m in _models() if m.gguf and m.video is video]
    return tuple(dict.fromkeys([*offered, *listed]))


def _hosted(model: _Model, scheme: str) -> bool:
    """A file made from another base is refused by its header, so a family row counts for the family's own base."""
    base, fam = model.base.lower(), model.family
    if any(row[0].lower() == base and row[1] == scheme for row in fam.prequant_variant_repos):
        return True
    return base == fam.base_repo.lower() and any(row[0] == scheme for row in fam.prequant_repos)


def _empty_card(target: Any) -> Any:
    from dataclasses import replace

    from .diffusion_memory import snapshot_device_memory

    memory = snapshot_device_memory(target)
    total = memory.total_mib
    return replace(memory, free_mib = total and max(0, total - _DESKTOP_MIB))


def _video_auto_build(model: _Model, target: Any, scheme: Optional[str]) -> Optional[str]:
    """As _video_planned_auto_denoiser_scheme decides, on an empty card: sizes come from the family, never the Hub."""
    from . import video

    fam = model.family

    def resident(of: Optional[str], plan_out: Optional[list] = None) -> bool:
        return video._video_seed_stays_resident(
            fam,
            target = target,
            scheme = of,
            memory_mode = None,
            text_encoder_quant = fam.te_quant_auto,
            base_repo = fam.base_repo,
            device_memory_reader = lambda: _empty_card(target),
            plan_out = plan_out,
        )

    if scheme is None:
        streamed = video._video_rocm_hosted_scheme(fam, "auto", target, offload_auto = True)
        return FAST_FP8 if streamed and _hosted(model, streamed) and not resident(None) else None
    if video._auto_seed_yields_to_resident_bf16(scheme, None, fam, target) and resident(None):
        return None
    plans: list = []
    if _hosted(model, scheme) and (
        resident(scheme, plans)
        or video._video_native_hosted_scheme(fam, scheme, target) is not None
        or (
            plans and video._video_torchao_seed_placement(fam, scheme, target, plans[0]) is not None
        )
    ):
        return FAST_FP8
    return CONVERTED


def _image_auto_build(model: _Model, target: Any, scheme: str) -> Optional[str]:
    """As _pipeline_planned_denoiser_scheme decides, on an empty card."""
    from . import diffusion

    fam, base = model.family, model.base
    if getattr(fam, "denoiser_attr", "transformer") != "transformer":
        return None
    hosted = _hosted(model, scheme)
    if not hosted and diffusion._pipeline_quant_uncompilable_reason(
        target, fam, None, model_kind = "pipeline", scheme = scheme
    ):
        return None
    if diffusion._auto_keeps_bf16_reason(fam, base = base, target = target) is not None:
        plan = diffusion.get_diffusion_backend()._bf16_table_plan(
            target,
            fam,
            base,
            None,
            False,
            kind = "pipeline",
            repo_id = base,
            device_memory_override = _empty_card(target),
        )
        if diffusion._auto_quant_eager_reason(fam, plan, base = base, target = target) is not None:
            return None
    return FAST_FP8 if hosted else CONVERTED


def _ltx25_request(model: _Model) -> dict:
    """Our INT8 text encoder by name: left to Auto, the load's checks ask the Hub for it."""
    from .video_ltx25 import ltx25_te_quant_scheme

    encoder = ltx25_te_quant_scheme(None)
    return {"text_encoder_quant": encoder and str(encoder), "base": model.base}


def _auto_build(model: _Model, target: Any) -> Optional[str]:
    """FAST_FP8 if Auto fetches an 8-bit file, CONVERTED if it converts the 16-bit one, None if it runs 16 bits."""
    from . import diffusion_transformer_quant as tq

    name = getattr(model.family, "name", None)
    if name == "minimax-h3":
        from .video import _h3_load_schemes
        return FAST_FP8 if _h3_load_schemes(model.family, target)[1] in _EIGHT_BIT else None
    if name == "minimax-h3-image":
        from .diffusion_minimax_h3_image import planned_dit_scheme
        return FAST_FP8 if planned_dit_scheme(None, target.device) in _EIGHT_BIT else None
    if getattr(target, "backend", None) == "rocm":
        if model.video:
            return _video_auto_build(model, target, None)
        fast = tq.rdna_auto_w8a8_reason(target, name) is not None and _hosted(model, "int8")
        return FAST_FP8 if fast else None
    if tq.dense_quant_host_capable(target):
        scheme = next(iter(tq.auto_scheme_candidates_cached(target, name)), None)
        if scheme not in _EIGHT_BIT:
            return None
        build = _video_auto_build if model.video else _image_auto_build
        return build(model, target, scheme)
    if model.video:
        from . import video

        fam = model.family
        stored = video._ltx25_lowram_target(fam, target, kind = "pipeline", **_ltx25_request(model))
        if stored is not target:
            fast = video._ltx25_lowram_hosted_dit(
                fam, stored, transformer_quant = None, base = model.base
            )
        else:
            fast = video._video_fp16_card_hosted_int8(fam, target)
        return FAST_FP8 if fast else None
    from . import diffusion_fp16_hosted_int8 as hosted

    if tq.turing_auto_int8_reason(target, name, base = model.base) is not None:
        fast = (
            _hosted(model, "int8")
            and hosted._official_hub_base(model.family, model.base)
            and hosted.fp16_card_hosted_int8_reason(model.family, "int8", target) is not None
        )
        return FAST_FP8 if fast else CONVERTED
    if name not in hosted.FP16_CARD_HOSTED_INT8_AUTO_FAMILIES:
        return None
    reason = hosted.small_host_hosted_int8_reason(
        model.family, target, base = model.base, whole_pc = True
    )
    return FAST_FP8 if reason is not None else None


def _native_gguf(model: _Model) -> bool:
    if model.video:
        from .video_families import ltx_pick_version
        from .video_sd_cpp import native_family_names

        # As refuse_without_torch: the native engine reads LTX-2.3 and LTX-2.5, not LTX-2.
        if (ltx_pick_version(model.base) or ("",))[0] == "2.0":
            return False
        return model.family.name in (*native_family_names(), "minimax-h3")
    from .diffusion_families import family_sd_cpp_supported
    return family_sd_cpp_supported(model.family)


def _full_refused_on_cpu(model: _Model) -> bool:
    """As the loads do: refuse_cpu_dense_image_pick and refuse_cpu_dense_video_pick."""
    if not model.video:
        return _native_gguf(model)
    from .video import CPU_GGUF_ONLY_VIDEO_REPOS

    return (model.gguf or "").lower() in CPU_GGUF_ONLY_VIDEO_REPOS


def _full_is_refused(model: _Model, target: Any) -> bool:
    """As the loads do: the device can run it, and it comes from us or from a repository that a family names."""
    from .diffusion_families import pipeline_device_refused

    if pipeline_device_refused(model.family, getattr(target, "device", None)):
        return True
    if model.video:
        from .video import _is_trusted_video_repo
        return not _is_trusted_video_repo(model.base)
    from .diffusion import _is_trusted_diffusion_repo

    return not _is_trusted_diffusion_repo(model.base)


def _full_is_one_file(model: _Model) -> bool:
    from .video_families import ltx_pick_version
    from .video_ltx25 import is_ltx25_single_file_base

    if is_ltx25_single_file_base(model.base):
        return True
    return (ltx_pick_version(model.base) or ("",))[0] == "2.3"


def _full_cannot_load(model: _Model, target: Any) -> bool:
    if not model.video:
        return False
    from .video import h3_fp16_host_shortfall, ltx25_fp16_host_shortfall
    from .video_fp16_host import fp16_video_host_shortfall

    fam = model.family
    return bool(
        h3_fp16_host_shortfall(fam, target, model_kind = "pipeline")
        or ltx25_fp16_host_shortfall(fam, target, model_kind = "pipeline", **_ltx25_request(model))
        # "none": the weights alone decide; Auto would look the encoder up on the Hub.
        or fp16_video_host_shortfall(
            fam,
            target,
            model_kind = "single_file" if _full_is_one_file(model) else "pipeline",
            base = model.base,
            text_encoder_quant = "none",
        )
    )


def _on_a_vulkan_card(model: _Model) -> bool:
    """MiniMax-H3 GGUFs use a card that only the native engine can reach."""
    if getattr(model.family, "name", None) != "minimax-h3":
        return False
    from .diffusion_engine_router import image_gguf_vulkan_only
    from .video import _h3_vulkan_card

    if not image_gguf_vulkan_only("cpu"):
        return False
    card = _h3_vulkan_card()
    return card is None or card.renders


def _is_gtx_10(target: Any) -> bool:
    """Its GGUF comes first: a GTX 1080 Ti drew Z-Image-Turbo from the GGUF in 70 s and from the full model in 307 s."""
    from .diffusion_transformer_quant import _target_capability
    return getattr(target, "backend", None) == "cuda" and _target_capability(target) == (6, 1)


def _on_its_card(target: Any) -> Any:
    from .diffusion_device import diffusion_device_scope
    return diffusion_device_scope(target.ordinal)


def _first_denoiser_mib(model: _Model, target: Any, auto: Optional[str]) -> Optional[float]:
    from .diffusion_auto_policy import estimate_dense_quant, family_bf16_components_gb

    fam = model.family
    parts = fam.bf16_components_gb if model.video else family_bf16_components_gb(fam, model.base)
    if not parts:
        return None
    import torch

    # LTX-2.5 on a card without bf16 takes about 40 GB of RAM for its 24 GB file: the 16-bit size stays the bar.
    if auto is None or (model.video and target.dtype is torch.float16):
        return parts[0] * _MIB_PER_GB
    if model.video:
        from .video_families import video_family_prequant_resident_gb
        in_8_bits = video_family_prequant_resident_gb(fam, "int8") or parts[0] * 0.55
    else:
        in_8_bits = estimate_dense_quant(fam, "int8", base_repo = model.base)
        in_8_bits = in_8_bits and in_8_bits.steady_transformer_mib / _MIB_PER_GB
    if auto == FAST_FP8:
        in_8_bits = _HOSTED_GB.get(fam.name, in_8_bits)
    if not in_8_bits:
        return None
    # As _inplace_int8_streams: converted weights stream only from page-locked RAM, else the load keeps 16 bits.
    # A video load writes them to a file of its own instead and streams that.
    in_8_bits *= _MIB_PER_GB
    if auto == CONVERTED and not model.video and in_8_bits > _lockable_mib():
        if not _stays_on_the_card(_memory_plan(model, target, in_8_bits)):
            return parts[0] * _MIB_PER_GB
    return in_8_bits


def _once_per_picture_mib(family: Any) -> float:
    name = getattr(family, "name", None) or ""
    return _MIB_PER_GB * next(
        (
            gb
            for of, gb in _ONCE_PER_PICTURE_GB.items()
            if name in (of, f"{of}-edit") or _SAME_DENOISER.get(name) == of
        ),
        0.0,
    )


def _lockable_mib(held_mib: int = 0) -> int:
    from . import diffusion_memory as memory
    total = memory._host_ram_capacity_mib() or 0
    return max(0, total - _RAM_IN_USE_MIB - held_mib - memory._pin_reserve_mib(total))


def _memory_plan(model: _Model, target: Any, denoiser_mib: float) -> Any:
    from . import diffusion_memory as memory
    from .diffusion_auto_policy import family_bf16_components_gb

    fam, card = model.family, _empty_card(target)
    parts = fam.bf16_components_gb if model.video else family_bf16_components_gb(fam, model.base)
    encoders, other = (int(gb * _MIB_PER_GB) for gb in parts[1:3])
    denoiser = int(denoiser_mib)
    if model.video:
        width, height = fam.resolution_presets[0]
        return memory.plan_diffusion_memory(
            target = target,
            device_memory = card,
            model_dense_mib = denoiser + encoders + other,
            companion_dense_mib = encoders + other,
            text_encoder_dense_mib = encoders,
            runtime_headroom_mib = memory.estimate_video_runtime_mib(
                width = width, height = height, num_frames = fam.default_num_frames
            ),
        )
    from .diffusion import get_diffusion_backend

    return get_diffusion_backend()._plan_memory(
        target,
        None,
        model.base,
        fam,
        None,
        False,
        kind = "pipeline",
        repo_id = model.base,
        transformer_resident_override_mib = denoiser,
        companion_override_mib = encoders + other,
        text_encoder_override_mib = encoders,
        device_memory_override = card,
    )


def _stays_on_the_card(plan: Any) -> bool:
    from . import diffusion_memory as memory
    return memory.plan_keeps_transformer_resident(plan) or memory._model_offload_fits_quantised(
        plan
    )


def _disk_mib_per_step(
    model: _Model,
    target: Any,
    denoiser_mib: float,
    held_mib: float = 0.0,
) -> int:
    """What a denoise pass reads from the disk: the streamed part that neither page-locked RAM nor the page cache holds.
    ``held_mib``: RAM that the once-per-picture layers keep, see diffusion_adaln_precompute._to_host."""
    from . import diffusion_memory as memory

    fam, denoiser = model.family, int(denoiser_mib)
    plan = _memory_plan(model, target, denoiser)
    if _stays_on_the_card(plan):
        return 0
    # As refine_memory_plan_for_components: parts that fit the card one by one are moved there whole, once per picture.
    budget = plan.estimates.get("safe_device_budget_mib") or 0
    if (
        plan.offload_policy == memory.OFFLOAD_MODEL
        and max(denoiser, plan.estimates["text_encoder_dense_mib"]) <= budget
    ):
        return 0
    measured = _SAME_DENOISER.get(fam.name, fam.name)
    streamed = None if model.video else memory.streamed_denoiser_mib(plan, measured, "default")
    streamed = denoiser if streamed is None else int(streamed)
    held = int(held_mib)
    lockable = _lockable_mib(held)
    if streamed <= lockable:
        return 0
    # A video denoiser that cannot be locked whole gets no locked RAM; an image one gets it on Linux.
    locked = lockable if not model.video and memory._partial_denoiser_pin_supported() else 0
    total = memory._host_ram_capacity_mib() or 0
    streamed -= locked
    return streamed if streamed > total - _RAM_IN_USE_MIB - held - locked else 0


def _h3_renders(target: Any) -> bool:
    """The load accepts smaller cards, on which every usual clip is then refused."""
    from .video_minimax_h3 import h3_card_renders_default_clip

    card = _empty_card(target)
    if card.is_unified or not card.total_mib:
        return True
    return h3_card_renders_default_clip(
        card.total_mib / 1024, card.free_mib / _MIB_PER_GB, rocm = target.backend == "rocm"
    )


def _windows_refuses(
    model: _Model,
    target: Any,
    auto: Optional[str],
    *,
    gguf: bool = False,
) -> bool:
    from . import diffusion_windows_room as windows_room

    if not windows_room.asked_about("pipeline", {"repo_id": model.base}):
        return False
    card = _empty_card(target)
    if card.backend != "cuda" or card.memory_kind != "discrete_vram" or not card.total_mib:
        return False
    build = "gguf" if gguf else _image_build(model, target, auto)
    return windows_room.answer(model.base, build, card.total_mib)[0] is not None


def _image_build(model: _Model, target: Any, auto: Optional[str]) -> Optional[str]:
    from . import diffusion_transformer_quant as tq
    if auto and tq.dense_quant_host_capable(target):
        return next(iter(tq.auto_scheme_candidates_cached(target, model.family.name)), None)
    return "int8" if auto == FAST_FP8 else None


def _small_host_image_cannot_load(model: _Model, target: Any, auto: Optional[str]) -> bool:
    import torch

    from . import diffusion_memory as memory
    from . import diffusion_small_host as small_host
    from .diffusion_auto_policy import family_bf16_components_gb
    from .diffusion_fp16_guard import fp16_promotes_to_fp32
    from utils.host_memory import ram_for_a_load_mib

    fam = model.family
    if auto == FAST_FP8 or getattr(fam, "denoiser_attr", "transformer") != "transformer":
        return False
    if not small_host.download_first_enabled():
        return False
    dtype = getattr(target, "dtype", None)
    if dtype is torch.float16 and fp16_promotes_to_fp32(fam):
        dtype = torch.float32
    if small_host.small_host_ineligible(dtype, device = getattr(target, "backend", "")) is not None:
        return False
    parts = family_bf16_components_gb(fam, model.base)
    total = small_host._capped(memory._host_ram_capacity_mib(), small_host._host_ram_limit_mib())
    if not parts or not total:
        return False
    denoiser = small_host.StoredComponent("transformer", int(parts[0] * _MIB_PER_GB), "bfloat16")
    return (
        small_host.decide_small_host(
            {"transformer": denoiser},
            dtype,
            device = target.backend,
            host_total_mib = total,
            host_available_mib = ram_for_a_load_mib(total),
            spill_free_mib = small_host.spill_capacity_mib(),
        ).refuse
        is not None
    )


def _radeon_cannot_load(model: _Model, target: Any, *, gguf: bool) -> bool:
    from . import diffusion_memory as memory
    from . import diffusion_rocm_host_ram as rocm_ram
    from . import diffusion_small_host as small_host
    from utils.host_memory import ram_for_a_load_mib

    total = small_host._capped(memory._host_ram_capacity_mib(), small_host._host_ram_limit_mib())
    room = ram_for_a_load_mib(total)
    refusal = rocm_ram.table_refusal(
        model.family, model.base, target, gguf = gguf, total_mib = total, room_mib = room
    )
    return refusal is not None and not (
        gguf and rocm_ram.engine_draws(model.family, model.base, target)
    )


def _only_the_gguf_loads(model: _Model, target: Any, auto: Optional[str]) -> bool:
    """By the refusals of a load that do not change with the programs that run now."""
    if model.video:
        return False
    if getattr(target, "backend", None) == "rocm":
        return _radeon_cannot_load(model, target, gguf = False) and not _radeon_cannot_load(
            model, target, gguf = True
        )
    refused = _windows_refuses(model, target, auto) or _small_host_image_cannot_load(
        model, target, auto
    )
    return refused and not _windows_refuses(model, target, auto, gguf = True)


def _gguf_suits_the_ram(model: _Model, target: Any, auto: Optional[str]) -> bool:
    from . import diffusion_memory as memory

    name = getattr(model.family, "name", None)
    if not model.gguf:
        return False
    if name == "minimax-h3-image":
        from .diffusion_minimax_h3_image import ram_refusal
        if ram_refusal(target) is not None:
            return True
    if name == "minimax-h3":
        from .video import _h3_host_shortfall
        if _h3_host_shortfall(model.family, target, whole_pc = True) is not None:
            return True
        return auto == FAST_FP8 and not _h3_renders(target)
    if getattr(target, "backend", None) != "cuda":
        return getattr(target, "backend", None) == "rocm" and _only_the_gguf_loads(
            model, target, auto
        )
    if not memory._host_ram_capacity_mib() or _empty_card(target).is_unified:
        return False
    if _only_the_gguf_loads(model, target, auto):
        return True
    first = _first_denoiser_mib(model, target, auto)
    if not first:
        return False
    once = _once_per_picture_mib(model.family)
    read = _disk_mib_per_step(model, target, first - once, once)
    if not read:
        return False
    from .diffusion_auto_policy import family_bf16_components_gb

    parts = (
        model.family.bf16_components_gb
        if model.video
        else family_bf16_components_gb(model.family, model.base)
    )
    gguf = memory.estimate_gguf_resident_mib(
        _GGUF_GB.get(name, parts[0] * _GGUF_SHARE) * _MIB_PER_GB - once * _GGUF_SHARE
    )
    return _disk_mib_per_step(model, target, gguf, once * _GGUF_SHARE) <= read * _GGUF_READS_AT_MOST


def _order(
    model: _Model,
    target: Any,
    auto: Optional[str],
    short_of_ram: bool = False,
) -> list[str]:
    from .diffusion_engine_router import cpu_gguf_rule_enabled

    gguf = [GGUF] if model.gguf else []
    name = getattr(model.family, "name", None)
    if target is None:
        return gguf if _native_gguf(model) else []
    backend = getattr(target, "backend", None)
    if backend not in _CARDS:
        refused = name in _FULL_NEEDS_A_CARD or (
            backend == "cpu" and cpu_gguf_rule_enabled() and _full_refused_on_cpu(model)
        )
        return gguf + ([] if refused else [FULL])
    if auto == FAST_FP8:
        gguf_first = _is_gtx_10(target) or short_of_ram
        return [*gguf, FAST_FP8, FULL] if gguf_first else [FAST_FP8, *gguf, FULL]
    gguf_first = _is_gtx_10(target) or _full_cannot_load(model, target) or short_of_ram
    return [*gguf, FULL] if gguf_first else [FULL, *gguf]


def media_offers(target: Any, *, native_gpu: bool = False) -> list[dict]:
    """Models with the same offers share a row. ``target`` is None without PyTorch, where ``native_gpu`` tells whether the native engine has a card."""
    from .media_plan import media_plan_scope
    with media_plan_scope():
        return _offer_rows(target, native_gpu)


def _offer_rows(target: Any, native_gpu: bool) -> list[dict]:
    no_card = not native_gpu if target is None else getattr(target, "backend", None) == "cpu"
    rows: dict[tuple, dict] = {}
    for model in _models():
        try:
            on_a_card = getattr(target, "backend", None) in _CARDS
            with _on_its_card(target) if on_a_card else nullcontext():
                auto = _auto_build(model, target) if on_a_card else None
                short_of_ram = on_a_card and _gguf_suits_the_ram(model, target, auto)
                offers = _order(model, target, auto, short_of_ram)
                refused = on_a_card and GGUF not in offers and _full_cannot_load(model, target)
                if FULL in offers and _full_is_refused(model, target):
                    offers, auto = [kind for kind in offers if kind == GGUF], None
        except Exception:  # noqa: BLE001 -- a model without an answer keeps the list's own order
            continue
        # Without the RAM for the converted weights an image load keeps 16 bits.
        in_8_bits = auto == CONVERTED and (model.video or not short_of_ram)
        needs_card = model.video and no_card and not (target and _on_a_vulkan_card(model))
        weigh_engines = (
            offers[:1] == [GGUF] and not model.video and _native_gguf(model) and _is_gtx_10(target)
        )
        row = rows.setdefault(
            (*offers, needs_card, in_8_bits, weigh_engines, refused),
            {
                "offers": offers,
                "needs_card": needs_card,
                "full_in_8_bits": in_8_bits,
                "weigh_engines": weigh_engines,
                "refused": refused,
                "models": [],
            },
        )
        row["models"].extend(model.ids)
    return list(rows.values())
