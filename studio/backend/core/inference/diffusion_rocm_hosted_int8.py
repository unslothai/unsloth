# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""An explicit int8 image pick on a ROCm RDNA card reads the family's hosted int8 ConvRot DiT as native W8A8 Linears.

CUDA seeds that file as torchao tensors. ROCm has no torchao path (``native_quant_host``), so the planner kept the dense
bf16 shards and the loader quantised them at load into the native W8A8 ConvRot build. The hosted file holds exactly
that build (same layers, same g256 rotation, per-row int8 codes and float32 scales), so the same Linears are read from
it instead (``diffusion_native_hosted.load_native_from_hosted``, which refuses any file that is not that build).

Only a load whose runtime build would be W8A8 qualifies, since the hosted file is W8A8 only: an explicit int8 request on
the compiled RDNA tier (``rdna_explicit_int8_reason``) for a family whose explicit or AUTO table measured W8A8
(``rdna_explicit_w8a8`` / ``rdna_auto_w8a8``), or with ``UNSLOTH_NATIVE_INT8_ACT=1``; off Linux, with no compiled tier,
the eager RDNA Triton W8A8 tier (``rdna_eager_w8a8_reason``), which reads only this file and never quantises at load. AUTO
reads it where its own row picks W8A8 on the compiled tier (FLUX.3 Klein, Z-Image, Qwen-Image-2.1 / Turbo;
``UNSLOTH_ROCM_IMAGE_HOSTED_INT8_AUTO=0`` keeps Qwen-Image-2.1 on the at-load build); weight-only families keep the
dense shards. Only measured archs take the route (``rocm_hosted_int8_archs_for``); other cards keep the at-load build.
Kill switch ``UNSLOTH_ROCM_IMAGE_HOSTED_INT8=0``; ``UNSLOTH_NATIVE_INT8_ACT=0`` also keeps the old path. Torch-free at
import."""

from __future__ import annotations

import os
from typing import Any, Optional

ROCM_IMAGE_HOSTED_INT8_ENV = "UNSLOTH_ROCM_IMAGE_HOSTED_INT8"
# ``0`` keeps arch-free rdna_auto_w8a8 families (Qwen-Image-2.1 / Turbo) on the dense at-load AUTO build.
ROCM_IMAGE_HOSTED_INT8_AUTO_ENV = "UNSLOTH_ROCM_IMAGE_HOSTED_INT8_AUTO"
# ``0``: RDNA4 cards quantise Qwen-Image-2.1's dense shards at load.
ROCM_QWEN21_DISCRETE_HOSTED_INT8_ENV = "UNSLOTH_ROCM_QWEN21_DISCRETE_HOSTED_INT8"

# Shared hosted W8A8 base arch (gfx1151); MiniMax-H3 video and FLUX.3 / Z-Image / Krea-2 read this directly.
ROCM_IMAGE_HOSTED_INT8_ARCHS = frozenset({"gfx1151"})
# Families also measured on RDNA4 cards (gfx1200: RX 9060 XT, gfx1201: R9700).
_QWEN21_FAMILY_NAME = "qwen-image-2.1"
ROCM_HOSTED_INT8_EXTRA_ARCHS: dict[str, frozenset[str]] = {
    _QWEN21_FAMILY_NAME: frozenset({"gfx1200", "gfx1201"}),
    # Not the 32 GB gfx1201 (R9700): the first image after a start took 39.5 s, 30.6 s with bf16.
    "flux.3-klein": frozenset({"gfx1200"}),
}
# RX 9070 / 9070 XT (16 GB): the bf16 DiT cannot stay on the card, so AUTO would build the slower weight-only int8.
# Measured on an R9700 held to 16 GB, not on an RX 9070.
ROCM_HOSTED_INT8_SMALL_CARD_ARCHS: dict[str, frozenset[str]] = {
    "flux.3-klein": frozenset({"gfx1201"}),
}
ROCM_HOSTED_INT8_SMALL_CARD_GIB = 20
# An int8 the user picked, any memory size: the weight-only build runs at bf16 speed on the R9700 (6.9 s per image,
# 4.9 s with the hosted file). AUTO keeps bf16 there for its faster first image.
ROCM_HOSTED_INT8_PICKED_ARCHS: dict[str, frozenset[str]] = {
    "flux.3-klein": frozenset({"gfx1201"}),
}


def rocm_image_hosted_int8_enabled() -> bool:
    raw = (os.environ.get(ROCM_IMAGE_HOSTED_INT8_ENV) or "").strip().lower()
    return raw not in ("0", "off", "false", "no")


def rocm_image_hosted_int8_auto_enabled() -> bool:
    raw = (os.environ.get(ROCM_IMAGE_HOSTED_INT8_AUTO_ENV) or "").strip().lower()
    return raw not in ("0", "off", "false", "no")


def rocm_qwen21_discrete_hosted_int8_enabled() -> bool:
    raw = (os.environ.get(ROCM_QWEN21_DISCRETE_HOSTED_INT8_ENV) or "").strip().lower()
    return raw not in ("0", "off", "false", "no")


def rocm_hosted_int8_archs_for(family_name: Optional[str] = None) -> frozenset[str]:
    name = str(family_name or "").strip().lower()
    if name == _QWEN21_FAMILY_NAME and not rocm_qwen21_discrete_hosted_int8_enabled():
        return ROCM_IMAGE_HOSTED_INT8_ARCHS
    return ROCM_IMAGE_HOSTED_INT8_ARCHS | ROCM_HOSTED_INT8_EXTRA_ARCHS.get(name, frozenset())


def rocm_hosted_int8_card_measured(
    torch: Any,
    arch: str,
    ordinal: Optional[int],
    family_name: Optional[str],
    *,
    picked: bool = False,
) -> bool:
    """Whether card ``ordinal`` (current device when None) of ``arch`` is measured for the family's hosted file; a
    small-card arch also needs that card's own memory. ``picked``: the user chose int8. May raise what torch raises."""
    if arch in rocm_hosted_int8_archs_for(family_name):
        return True
    name = str(family_name or "").strip().lower()
    if picked and arch in ROCM_HOSTED_INT8_PICKED_ARCHS.get(name, frozenset()):
        return True
    if arch not in ROCM_HOSTED_INT8_SMALL_CARD_ARCHS.get(name, frozenset()):
        return False
    index = torch.cuda.current_device() if ordinal is None else ordinal
    total = int(torch.cuda.get_device_properties(index).total_memory)
    return 0 < total < ROCM_HOSTED_INT8_SMALL_CARD_GIB * 2**30


def _target_arch_measured(target: Any, family_name: Optional[str] = None) -> bool:
    """Whether ``target``'s own card (its ordinal, not the current device) is measured, an int8 the user picked
    included: AUTO asks ``rdna_auto_w8a8_reason`` first. Never raises."""
    try:
        import torch

        from .rocm_bf16 import _device_gfx_arch

        ordinal = getattr(target, "ordinal", None)
        return rocm_hosted_int8_card_measured(
            torch, _device_gfx_arch(torch, ordinal), ordinal, family_name, picked = True
        )
    except Exception:  # noqa: BLE001 - an unreadable card keeps the dense shards
        return False


def _hosted_convrot_file(fam: Any) -> Optional[str]:
    profile = getattr(fam, "profile", None)
    spec = getattr(profile, "int8_convrot", None) if profile is not None else None
    if (
        spec is None
        or not getattr(spec, "filename", None)
        or int(getattr(spec, "group", 0) or 0) <= 0
    ):
        return None
    return str(spec.filename)


def rocm_image_hosted_int8_family_ok(fam: Any) -> bool:
    try:
        from .diffusion_native_quant import int8_rotation_group
        from .diffusion_transformer_quant import int8_convrot_enabled
        return (
            fam is not None
            and _hosted_convrot_file(fam) is not None
            and int8_convrot_enabled(getattr(fam, "name", None))
            and int(int8_rotation_group() or 0) > 0
        )
    except Exception:  # noqa: BLE001
        return False


def _is_convrot_safetensors(name: Any) -> bool:
    # The torchao-layout ConvRot build only: not a plain / pickled int8 file, nor its alternate-layout twin.
    return str(name or "").lower().endswith("-convrot.safetensors")


def rocm_convrot_source(source: Any) -> Any:
    """``source`` narrowed to its int8 ConvRot safetensors names, or None; shared by planner and
    loader so a plain-only mirror cannot split them. Never raises."""
    try:
        if getattr(source, "kind", None) != "repo":
            return None
        from .diffusion_prequant import PrequantSource, candidate_filenames_of

        names = [n for n in candidate_filenames_of(source) if _is_convrot_safetensors(n)]
        if not names:
            return None
        declared = tuple(n for n in (getattr(source, "declared_filenames", ()) or ()) if n in names)
        return PrequantSource(
            kind = "repo",
            location = str(source.location),
            filename = names[0],
            fallback_filenames = tuple(names[1:]),
            declared_filenames = declared,
        )
    except Exception:  # noqa: BLE001 - unanswerable keeps the dense shards
        return None


def rocm_native_read_scope(target: Any, scheme: Optional[str]) -> Any:
    """``native_convrot_read`` for an int8 seed on a ROCm card (no torchao dense path: the hosted file is read by the
    native reader), inactive for every other target or scheme. Never raises."""
    from .diffusion_prequant import native_convrot_read

    try:
        from .diffusion_transformer_quant import (
            TQ_INT8,
            dense_transformer_supported,
            normalize_transformer_quant,
        )
        active = (
            target is not None
            and getattr(target, "device", None) == "cuda"
            and normalize_transformer_quant(scheme) == TQ_INT8
            and not dense_transformer_supported(target)
        )
    except Exception:  # noqa: BLE001 - unanswerable keeps the torchao answer
        active = False
    return native_convrot_read(active)


def _compile_answer_known(target: Any) -> bool:
    try:
        from .diffusion_rocm_compile import rocm_block_compile_known
        return rocm_block_compile_known(getattr(target, "ordinal", None)) is not None
    except Exception:  # noqa: BLE001
        return False


def rocm_image_hosted_int8_reason(fam: Any, requested: Optional[str], target: Any) -> Optional[str]:
    """Reason an explicit int8 request on this ROCm RDNA card reads the hosted ConvRot DiT as native
    W8A8, else None; callers still need a resident compiling-tier pipeline. Never raises."""
    try:
        if fam is None or not rocm_image_hosted_int8_enabled():
            return None
        from .diffusion_transformer_quant import (
            TQ_INT8,
            native_int8_act,
            normalize_transformer_quant,
            rdna_auto_w8a8_reason,
            rdna_eager_w8a8_reason,
            rdna_explicit_int8_reason,
            rdna_explicit_w8a8_reason,
        )

        if normalize_transformer_quant(requested) != TQ_INT8:
            return None
        name = getattr(fam, "name", None)
        if not rocm_image_hosted_int8_family_ok(fam):
            return None
        # An unprobed card tries the eager tier first: asking the compiled one would run the compile probe on an
        # eager load (speed_mode eager). Linux never takes the eager tier, so it still asks the compiled one.
        known = _compile_answer_known(target)
        compiled = known and rdna_explicit_int8_reason(target, name) is not None
        eager = None if compiled else rdna_eager_w8a8_reason(target, name)
        if eager is None and not known:
            compiled = rdna_explicit_int8_reason(target, name) is not None
        if not compiled and eager is None:
            return None
        if not _target_arch_measured(target, name):
            return None
        if not compiled:
            return eager
        return (
            rdna_explicit_w8a8_reason(target, name)
            or rdna_auto_w8a8_reason(target, name)
            or ("UNSLOTH_NATIVE_INT8_ACT=1 runs int8 W8A8" if native_int8_act(target) else None)
        )
    except Exception:  # noqa: BLE001 - unanswerable keeps the dense shards
        return None


def load_rocm_hosted_transformer(
    fam: Any,
    transformer_cls: Any,
    base_repo: str,
    source: Any,
    *,
    hf_token: Optional[str] = None,
    cache_dir: Optional[str] = None,
    local_files_only: bool = False,
    logger: Any = None,
    compute_dtype: Any = None,
    config_source: Optional[str] = None,
    tag: str = "diffusion.rocm_hosted_int8",
) -> Any:
    """The native W8A8 denoiser read from ``source``'s hosted int8 ConvRot file, or None (the caller restores the
    dense shards). ``compute_dtype``: see ``load_native_from_hosted`` (float16 on an fp16-only CUDA card).
    ``config_source``: where the transformer config is read (default ``base_repo``). Raises only an allocation
    failure."""
    try:
        from .diffusion_families import pinned_revision_kwargs
        from .diffusion_native_cache import native_spec
        from .diffusion_native_hosted import load_native_from_hosted
        from .diffusion_prequant import _resolve_checkpoint_path
        from .diffusion_transformer_quant import TQ_INT8

        convrot = rocm_convrot_source(source)
        if convrot is None:
            if logger is not None:
                logger.info(
                    "%s: %s offers no int8 ConvRot safetensors build",
                    tag,
                    getattr(source, "location", None),
                )
            return None
        from .diffusion_prequant import native_convrot_read

        with native_convrot_read():
            path = _resolve_checkpoint_path(
                convrot,
                hf_token,
                cache_dir,
                local_files_only = local_files_only,
                scheme = TQ_INT8,
                logger = logger,
            )
        base_name = os.path.basename(str(path or "")).lower()
        if not _is_convrot_safetensors(base_name):
            if path is not None and logger is not None:
                logger.info(
                    "%s: %s is not an int8 ConvRot safetensors build",
                    tag,
                    base_name,
                )
            return None
        name = getattr(fam, "name", None)
        module = load_native_from_hosted(
            path,
            transformer_cls,
            config_source or base_repo,
            spec = native_spec(TQ_INT8, name, act_int8 = True),
            family = name,
            component = "transformer",
            config_kwargs = {
                "token": hf_token,
                "cache_dir": cache_dir,
                "local_files_only": local_files_only,
                **(
                    {}
                    if config_source and os.path.isdir(str(config_source))
                    else pinned_revision_kwargs(config_source or base_repo)
                ),
            },
            base = base_repo,
            logger = logger,
            tag = tag,
            keep_fp32 = True,
            compute_dtype = compute_dtype,
        )
        if module is None:
            return None
        try:
            module._unsloth_prequant_path = str(path)
        except Exception:  # noqa: BLE001 - the artifact label only
            pass
        return module
    except Exception as exc:  # noqa: BLE001 - a hosted problem keeps the dense build
        from .diffusion_native_hosted import raise_if_allocation_failure

        raise_if_allocation_failure(exc)
        if logger is not None:
            logger.warning("%s: hosted read skipped (%s)", tag, exc)
        return None
