# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The one rule for which builds of an image or video model this PC is offered, best first."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any, NamedTuple, Optional

FAST_FP8 = "fast_fp8"
GGUF = "gguf"
FULL = "full"

_NOT_IN_LEAF = re.compile(r"-(?:gguf|fp8|diffusers)$", re.I)
_EIGHT_BIT = ("int8", "fp8", "mxfp8")
_CARDS = ("cuda", "rocm", "xpu")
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


def _hosted_eight_bit(model: _Model) -> bool:
    base = model.base.lower()
    variants = (row[1] for row in model.family.prequant_variant_repos if row[0].lower() == base)
    return any(
        s in _EIGHT_BIT for s in (*(row[0] for row in model.family.prequant_repos), *variants)
    )


def _runs_fast_fp8(model: _Model, target: Any) -> bool:
    """Whether Auto runs this model in INT8 or FP8 on this card; reads recorded probes only."""
    from . import diffusion_transformer_quant as tq

    name = getattr(model.family, "name", None)
    if name == "minimax-h3":
        from .video import _h3_load_schemes
        return _h3_load_schemes(model.family, target)[1] in _EIGHT_BIT
    if name == "minimax-h3-image":
        from .diffusion_device import diffusion_device_scope
        from .diffusion_minimax_h3_image import planned_dit_scheme
        with diffusion_device_scope(target.ordinal):
            return planned_dit_scheme(None, target.device) in _EIGHT_BIT
    if getattr(target, "backend", None) == "rocm":
        return not model.video and tq.rdna_auto_w8a8_reason(target, name) is not None
    if tq.dense_quant_host_capable(target):
        if model.video and not _hosted_eight_bit(model):
            return False
        return any(s in _EIGHT_BIT for s in tq.auto_scheme_candidates_cached(target, name))
    if model.video:
        from .video import _video_fp16_card_hosted_int8
        return _video_fp16_card_hosted_int8(model.family, target)
    if tq.turing_auto_int8_reason(target, name, base = model.base) is not None:
        return True
    from . import diffusion_fp16_hosted_int8 as hosted

    return (
        name in hosted.FP16_CARD_HOSTED_INT8_AUTO_FAMILIES
        and hosted.small_host_hosted_int8_reason(model.family, target, base = model.base) is not None
    )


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


def _order(model: _Model, target: Any) -> list[str]:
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
    if _runs_fast_fp8(model, target):
        return [FAST_FP8, *gguf, FULL]
    return [*gguf, FULL] if _full_cannot_load(model, target) else [FULL, *gguf]


def media_offers(target: Any, *, native_gpu: bool = False) -> list[dict]:
    """Models with the same offers share a row. ``target`` is None without PyTorch, where ``native_gpu`` tells whether the native engine has a card."""
    no_card = not native_gpu if target is None else getattr(target, "backend", None) == "cpu"
    rows: dict[tuple, dict] = {}
    for model in _models():
        try:
            offers = _order(model, target)
        except Exception:  # noqa: BLE001 -- a model without an answer keeps the list's own order
            continue
        needs_card = model.video and no_card and not (target and _on_a_vulkan_card(model))
        row = rows.setdefault(
            (*offers, needs_card), {"offers": offers, "needs_card": needs_card, "models": []}
        )
        row["models"].extend(model.ids)
    return list(rows.values())
