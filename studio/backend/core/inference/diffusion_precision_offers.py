# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Which explicit precisions a model has a file or a path for: the refusal, the plan and the status ask here."""

from __future__ import annotations

from typing import Any, NamedTuple, Optional

from .diffusion_auto_policy import precision_fallback_allowed
from .diffusion_precision import (
    TE_QUANT_FP8,
    TE_QUANT_FP8_DYNAMIC,
    TE_QUANT_INT8,
    TE_QUANT_MODES,
    TE_QUANT_NVFP4,
    effective_te_quant,
    te_quant_supported,
    te_quant_unsupported_reason,
)

H3_VIDEO = "minimax-h3"
H3_IMAGE = "minimax-h3-image"

TE_LABELS = {
    TE_QUANT_FP8: "FP8 (storage)",
    TE_QUANT_FP8_DYNAMIC: "FP8 (compute)",
    TE_QUANT_INT8: "INT8",
    TE_QUANT_NVFP4: "NVFP4",
}


class Refusal(NamedTuple):
    reason: str
    remedy: str


def _name(fam: Any) -> str:
    return str(getattr(fam, "name", "") or "").strip().lower()


def _label(fam: Any) -> str:
    return str(getattr(fam, "label", None) or getattr(fam, "name", None) or "this model")


def te_loads_its_own_file(fam: Any, model_kind: Optional[str]) -> bool:
    """MiniMax-H3 and LTX-2.5 read a published encoder file themselves, so no cast or card check applies."""
    name = _name(fam)
    return name == "ltx-2.5" or (name in (H3_VIDEO, H3_IMAGE) and model_kind != "gguf")


def te_family_refusal(
    fam: Any,
    mode: Optional[str],
    *,
    model_kind: Optional[str],
    base: Optional[str] = None,
) -> Optional[Refusal]:
    """Why no card can run this model's text encoder at ``mode``. Reads no network and no GPU."""
    if fam is None or mode is None:
        return None
    name = _name(fam)
    label = TE_LABELS.get(mode, str(mode).upper())
    if name.startswith("cosmos3"):
        from .video_cosmos3 import load_request_refusal
        reason = load_request_refusal(name, "pipeline", mode)
        return Refusal(reason.rstrip("."), "leave it unset (Default)") if reason else None
    if name == "ltx-2.5":
        from .video_ltx25 import ltx25_te_quant_scheme
        try:
            ltx25_te_quant_scheme(mode)
        except ValueError as exc:
            return Refusal(str(exc).rstrip("."), "leave it unset (Default)")
        return None
    if name in (H3_VIDEO, H3_IMAGE) and model_kind != "gguf":
        if mode != TE_QUANT_INT8:
            return Refusal(
                f"{_label(fam)} has no {label} text encoder, only INT8",
                "choose INT8 or leave it unset (Default); Dense (bf16) downloads the full 16-bit encoder",
            )
        if name == H3_VIDEO:
            from .diffusion_te_prequant import te_base_equivalent
            if base and not te_base_equivalent(fam.base_repo, base):
                return Refusal(
                    f"the published INT8 text encoder belongs to {fam.base_repo}, not to this copy of the model",
                    "leave it unset (Default) to load the encoder this model brings",
                )
        return None
    if name == "hidream-i1" and mode in (TE_QUANT_FP8_DYNAMIC, TE_QUANT_NVFP4):
        return Refusal(
            f"HiDream-I1's Llama text encoder has no {label} form, so its text encoders would load at mixed "
            "precisions",
            "choose FP8 (storage) or INT8, or leave it unset (Default)",
        )
    return None


def _te_host_refusal(fam: Any, mode: str, base: Optional[str], target: Any) -> Optional[str]:
    """What the load's own check says about this card, without a Hub request or a torchao import."""
    from .diffusion_te_prequant import te_prequant_sources_for_base

    effective = effective_te_quant(mode, _name(fam))
    if te_quant_supported(target, effective, probe = False):
        return None
    if mode in (TE_QUANT_INT8, TE_QUANT_FP8):
        extra: dict[str, Any] = {}
        if _name(fam) == "hidream-i1":
            from .diffusion_hidream import HIDREAM_LLAMA_REPO
            extra = {
                "components": ("text_encoder_4",),
                "standalone_component_bases": {"text_encoder_4": HIDREAM_LLAMA_REPO},
            }
        if te_prequant_sources_for_base(
            fam, str(base or fam.base_repo), te_quant_mode = mode, target = target, **extra
        ):
            return None
    return te_quant_unsupported_reason(effective)


def text_encoder_options(
    fam: Any,
    *,
    model_kind: Optional[str],
    base: Optional[str] = None,
    target: Any = None,
) -> Optional[dict[str, Optional[str]]]:
    """Each explicit choice -> why it is not offered, or None. Never raises; ``target`` None judges the model only."""
    if fam is None:
        return None
    from .diffusion_nvfp4_flag import nvfp4_blocked
    from .diffusion_precision import int8_te_becomes_fp8

    options: dict[str, Optional[str]] = {mode: None for mode in TE_QUANT_MODES}
    if precision_fallback_allowed():
        return options
    # sd.cpp runs a MiniMax-H3 GGUF with the encoder file that comes with it.
    own_encoder = _name(fam) in (H3_VIDEO, H3_IMAGE) and model_kind == "gguf"
    for mode in TE_QUANT_MODES:
        try:
            refusal = te_family_refusal(fam, mode, model_kind = model_kind, base = base)
            if refusal is not None:
                options[mode] = refusal.reason
            elif te_loads_its_own_file(fam, model_kind) or nvfp4_blocked(mode):
                continue
            elif mode == TE_QUANT_INT8 and int8_te_becomes_fp8(_name(fam)) and not own_encoder:
                options[mode] = (
                    f"{_label(fam)} has no INT8 text encoder; an INT8 request runs FP8 (storage) instead"
                )
            elif target is not None:
                options[mode] = _te_host_refusal(fam, mode, base, target)
        except Exception:  # noqa: BLE001 -- an unanswerable lookup rules nothing out
            options[mode] = None
    return options


def text_encoder_options_on_card(
    fam: Any, gpu_ordinal: Optional[int], **kwargs: Any
) -> Optional[dict[str, Optional[str]]]:
    """The card checks read torch's current device."""
    from .diffusion_device import diffusion_device_scope
    with diffusion_device_scope(gpu_ordinal if kwargs.get("target") is not None else None):
        return text_encoder_options(fam, **kwargs)


def transformer_refusal(
    fam: Any,
    scheme: str,
    *,
    model_kind: Optional[str],
    base: Optional[str] = None,
    task: Optional[str] = None,
    target: Any = None,
) -> Optional[str]:
    """Why a full pipeline cannot take this transformer precision, as far as the model and the kind of card tell."""
    if fam is None or model_kind != "pipeline" or precision_fallback_allowed():
        return None
    name = _name(fam)
    if getattr(fam, "modular_workflow", None):
        from .video_families import video_family_prequant_available, video_family_prequant_schemes

        if video_family_prequant_available(fam, scheme, task = task, base_repo = base):
            return None
        hosted = video_family_prequant_schemes(fam, task = task)
        return (
            f"{_label(fam)} has no {scheme.upper()} transformer: only {' and '.join(s.upper() for s in hosted)} "
            f"{'is' if len(hosted) == 1 else 'are'} published"
        )
    if name == H3_IMAGE:
        from .diffusion_minimax_h3_image import QUANT_SCHEMES
        if scheme in QUANT_SCHEMES:
            return None
        return f"{_label(fam)} runs {' or '.join(s.upper() for s in QUANT_SCHEMES)} transformer weights only"
    attr = getattr(fam, "denoiser_attr", "transformer")
    if attr != "transformer":
        return f"{_label(fam)} has a {attr}, and Studio's low precisions cover transformers only"
    if target is None:
        return None
    from . import diffusion_transformer_quant as tq
    from .video_families import VideoFamily

    video = isinstance(fam, VideoFamily)
    # The load's own order: a native path where torchao is closed, then torchao.
    if tq.native_quant_host(target) and scheme in tq.NATIVE_QUANT_SCHEMES:
        runs = tq.native_quant_scheme(target, scheme, family = name)
    elif not video and tq.fp16_card_native_host(target, scheme):
        runs = tq.fp16_card_native_scheme(target, scheme, family = name)
    else:
        # A few video models read a hosted INT8 pair on a card without bf16; the load judges that.
        runs = tq.dense_transformer_supported(target) or (video and scheme == tq.TQ_INT8)
        return None if runs else tq.dense_transformer_unsupported_reason(target)
    return None if runs else f"{scheme.upper()} does not run on this device for {_label(fam)}"
