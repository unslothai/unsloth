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
# What the screen and other programs usually hold of a card.
_DESKTOP_MIB = 1024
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

    ggufs = {_leaf(repo): repo for repo in _IMAGE_GGUFS}
    for vendor, mirror in images._MIRROR_PAIRS:
        add(images.detect_family(vendor), False, vendor, ggufs, mirror)
    for fam in images._FAMILIES:
        if images.family_selectable(fam):
            add(fam, False, fam.base_repo, ggufs)
    ggufs = {_leaf(fam.gguf_repo): fam.gguf_repo for fam in videos._FAMILIES if fam.gguf_repo}
    for vendor, mirror in images._VIDEO_MIRROR_PAIRS:
        add(videos.detect_video_family(vendor), True, vendor, ggufs, mirror)
    for fam in videos._FAMILIES:
        add(fam, True, fam.base_repo, ggufs)
    return tuple(found.values())


def _hosted(model: _Model, scheme: str) -> bool:
    """A file made from another base is refused by its header, so a family row counts for the family's own base."""
    base, fam = model.base.lower(), model.family
    if any(row[0].lower() == base and row[1] == scheme for row in fam.prequant_variant_repos):
        return True
    return base == fam.base_repo.lower() and any(row[0] == scheme for row in fam.prequant_repos)


def _empty_card(target: Any) -> Any:
    """The card without a model on it, so an answer does not change with what else is loaded."""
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


def _auto_build(model: _Model, target: Any) -> Optional[str]:
    """FAST_FP8 where Auto fetches an INT8 or FP8 model, CONVERTED where it fetches the 16-bit one and
    turns it into 8 bits, None where it runs 16 bits. Reads recorded probes only."""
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
        from .video import _video_fp16_card_hosted_int8
        return FAST_FP8 if _video_fp16_card_hosted_int8(model.family, target) else None
    if tq.turing_auto_int8_reason(target, name, base = model.base) is not None:
        return FAST_FP8 if _hosted(model, "int8") else CONVERTED
    from . import diffusion_fp16_hosted_int8 as hosted

    if name not in hosted.FP16_CARD_HOSTED_INT8_AUTO_FAMILIES:
        return None
    reason = hosted.small_host_hosted_int8_reason(model.family, target, base = model.base)
    return FAST_FP8 if reason is not None else None


def _native_gguf(model: _Model) -> bool:
    if model.video:
        from .video_sd_cpp import native_family_names
        return model.family.name in (*native_family_names(), "minimax-h3")
    from .diffusion_families import family_sd_cpp_supported
    return family_sd_cpp_supported(model.family)


def _full_refused_on_cpu(model: _Model) -> bool:
    """As the loads do: refuse_cpu_dense_image_pick and refuse_cpu_dense_video_pick."""
    if not model.video:
        return _native_gguf(model)
    from .video import CPU_GGUF_ONLY_VIDEO_REPOS

    return (model.gguf or "").lower() in CPU_GGUF_ONLY_VIDEO_REPOS


def _full_cannot_load(model: _Model, target: Any) -> bool:
    if not model.video:
        return False
    from .video import h3_fp16_host_shortfall
    return h3_fp16_host_shortfall(model.family, target, model_kind = "pipeline") is not None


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
    """Its GGUF comes first: a GTX 1080 Ti drew Z-Image-Turbo from the Q4_K_M in 70 s, or 84 s with sd.cpp, and from the full model in 307 s."""
    from .diffusion_transformer_quant import _target_capability
    return getattr(target, "backend", None) == "cuda" and _target_capability(target) == (6, 1)


def _on_its_card(target: Any) -> Any:
    """Memory is read from the current card."""
    from .diffusion_device import diffusion_device_scope
    return diffusion_device_scope(target.ordinal)


def _order(model: _Model, target: Any, auto: Optional[str]) -> list[str]:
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
        return [*gguf, FAST_FP8, FULL] if _is_gtx_10(target) else [FAST_FP8, *gguf, FULL]
    gguf_first = (_is_gtx_10(target) and name != "wan2.2-ti2v-5b") or _full_cannot_load(
        model, target
    )
    return [*gguf, FULL] if gguf_first else [FULL, *gguf]


def media_offers(target: Any, *, native_gpu: bool = False) -> list[dict]:
    """Models with the same offers share a row. ``target`` is None without PyTorch, where ``native_gpu`` tells whether the native engine has a card."""
    no_card = not native_gpu if target is None else getattr(target, "backend", None) == "cpu"
    rows: dict[tuple, dict] = {}
    for model in _models():
        try:
            on_a_card = getattr(target, "backend", None) in _CARDS
            with _on_its_card(target) if on_a_card else nullcontext():
                auto = _auto_build(model, target) if on_a_card else None
                offers = _order(model, target, auto)
        except Exception:  # noqa: BLE001 -- a model without an answer keeps the list's own order
            continue
        needs_card = model.video and no_card and not (target and _on_a_vulkan_card(model))
        # Both engines draw about as fast there: the page starts with the one that downloads far less.
        weigh_engines = (
            offers[:1] == [GGUF] and not model.video and _native_gguf(model) and _is_gtx_10(target)
        )
        row = rows.setdefault(
            (*offers, needs_card, auto == CONVERTED, weigh_engines),
            {
                "offers": offers,
                "needs_card": needs_card,
                "full_in_8_bits": auto == CONVERTED,
                "weigh_engines": weigh_engines,
                "models": [],
            },
        )
        row["models"].extend(model.ids)
    return list(rows.values())
